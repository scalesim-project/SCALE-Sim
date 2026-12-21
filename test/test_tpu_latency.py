"""
The TPU latency part: bypass (analytical) mode, StableHLO (.mlir) input and the
per-operator latency models.

The StableHLO tests need the optional packages in requirements-tpu.txt. Without them
they are skipped, except where SCALESIM_REQUIRED_FEATURES lists "tpu" (the CI job).
"""

import contextlib
import csv
import importlib.util
import io
import os
import pickle
import subprocess
import sys

import pytest

import sim_harness as harness
from scalesim.scale_sim import scalesim
from sim_cases import INVARIANT_CASES

WS_CALC_CASES = [c for c in INVARIANT_CASES if c.name in ("ws-CALC-gemm", "ws-CALC-conv")]


def need_tpu_packages():
    missing = [name for name in ("jax", "jaxlib", "sklearn")
               if importlib.util.find_spec(name) is None]
    harness.require_feature("tpu", not missing, "pip install -r requirements-tpu.txt "
                            f"(missing: {', '.join(missing)})")


@pytest.mark.parametrize("case", WS_CALC_CASES, ids=[c.name for c in WS_CALC_CASES])
def test_bypass_mode_matches_the_simulator(case, simulate, tmp_path):
    """Bypass mode's closed-form cycle count equals the cycle-accurate Total Cycles.

    It models the weight-stationary dataflow without memory stalls, so it is compared on
    WS cases in CALC mode, for conv and GEMM layers with partial folds.
    """
    simulated = simulate(case).records("COMPUTE_REPORT.csv")
    config_path = tmp_path / "config.cfg"
    with open(config_path, "w", encoding="utf-8") as handle:
        case.effective_config().write(handle)
    with contextlib.redirect_stdout(io.StringIO()):
        sim = scalesim(save_disk_space=True, verbose=False, config=str(config_path),
                       topology=str(harness.REPO_ROOT / case.topology),
                       layout=str(harness.REPO_ROOT / case.layout),
                       input_type_gemm=case.gemm, bypass_compute=True)
        sim.run_scale(top_path=str(tmp_path / "out"))
    bypass = harness.read_report(tmp_path / "out" / case.name / "COMPUTE_REPORT.csv").records()
    assert [row["Total Cycles"] for row in bypass] == [row["Total Cycles"] for row in simulated]
    assert all(row["Stall Cycles"] == 0 for row in bypass)


def run_stablehlo(tmp_path, extra_args=()):
    command = [sys.executable, "-m", "scalesim.scale", "-c", "configs/tpuv4.cfg",
               "-t", "test/data/cnn_relu_pool.mlir", "-p", str(tmp_path / "out"), *extra_args]
    completed = subprocess.run(command, cwd=harness.REPO_ROOT, capture_output=True, text=True,
                               timeout=900, check=False,
                               env={**os.environ, "TQDM_DISABLE": "1"})
    output = (completed.stdout + completed.stderr).strip().splitlines()
    assert completed.returncode == 0, (f"exit code {completed.returncode}; last output:\n"
                                       + "\n".join(output[-25:]))
    reports = list((tmp_path / "out").glob("*/TIME_REPORT.csv"))
    assert len(reports) == 1, f"expected one unified TIME_REPORT.csv, found {reports}"
    with open(reports[0], newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return completed.stdout, rows


@pytest.mark.parametrize("mode", ["bypass", "cycle-accurate"])
def test_stablehlo_model_gets_layer_and_operator_latencies(tmp_path, mode):
    """A StableHLO model gives one time report covering its layers and other operators.

    The test model is convolution -> ReLU -> max pooling -> dense. The convolution and the
    dense layer are simulated; ReLU (stablehlo.maximum) gets its time from the operator
    latency model, which is how activations are supported (issue #150, asked for by
    nuaaceieyty). Max pooling (stablehlo.reduce_window) has no latency model yet: it must
    be listed, and reported as not modeled rather than silently left out.
    """
    need_tpu_packages()
    stdout, rows = run_stablehlo(tmp_path, ["-b"] if mode == "bypass" else [])
    ops = {row["stablehlo"].split(" ")[0]: row for row in rows if row["OpID"] != "TOTAL"}
    total = rows[-1]
    assert total["OpID"] == "TOTAL"

    assert ops["convolution"]["layer"] == "0" and float(ops["convolution"]["single_op_us"]) > 0
    assert ops["dot_general"]["layer"] == "1" and float(ops["dot_general"]["single_op_us"]) > 0
    assert ops["maximum"]["layer"] == "N/A" and float(ops["maximum"]["single_op_us"]) > 0

    assert ops["reduce_window"]["single_op_us"] == ""
    assert "no latency model for 1 operator(s)" in stdout and "reduce_window x1" in stdout

    listed = sum(float(row["single_op_us"]) for row in rows[:-1] if row["single_op_us"])
    assert float(total["single_op_us"]) == pytest.approx(listed, rel=1e-6)
    assert float(total["tuned_us"]) > 0


@pytest.mark.parametrize("generation", ["tpuv4", "tpuv6e"])
def test_shipped_operator_latency_models_load(generation):
    """Every shipped operator model loads; a model that cannot load is an error."""
    need_tpu_packages()
    from scalesim.stablehlo_converter import NonComputeLatencyPredictor
    predictor = NonComputeLatencyPredictor(generation=generation, verbose=False)
    model_dir = harness.REPO_ROOT / "scalesim/latency_model/ml_model" / generation
    assert sorted(predictor.models) == sorted(p.stem for p in model_dir.glob("*.pkl"))
    assert {"maximum", "logistic", "tanh", "add", "reduce"} <= set(predictor.models)


def test_unloadable_operator_model_is_an_error(tmp_path):
    """A model file that cannot be loaded stops the run with instructions.

    The models only load with the scikit-learn version they were saved with. Skipping a
    failed model would report its operators with no latency and a total that is too low.
    """
    from scalesim.stablehlo_converter import NonComputeLatencyPredictor
    with open(tmp_path / "add.pkl", "wb") as handle:
        handle.write(pickle.dumps({"model": None})[:-4])  # truncated pickle
    with pytest.raises(RuntimeError) as failure:
        NonComputeLatencyPredictor(model_dir=str(tmp_path), verbose=False)
    assert "1 of 1 operator latency models" in str(failure.value)
    assert "scikit-learn==1.7.2" in str(failure.value)
