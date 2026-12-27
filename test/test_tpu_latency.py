"""
The TPU latency part: bypass (analytical) mode, StableHLO (.mlir) input and the
per-operator latency models.

The operator latency models are NumPy files and need no extra packages. Reading a
StableHLO file needs the optional packages in requirements-tpu.txt (jax, jaxlib); without
them those tests are skipped, except where SCALESIM_REQUIRED_FEATURES lists "tpu" (the CI
job).
"""

import contextlib
import csv
import importlib.util
import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import sim_harness as harness
from scalesim.latency_model.calibration.bypass_compute import closed_form_cycles
from scalesim.latency_model.op_model import OpLatencyModel, load_models
from scalesim.scale_sim import scalesim
from scalesim.topology_utils import topologies
from sim_cases import INVARIANT_CASES

WS_CALC_CASES = [c for c in INVARIANT_CASES
                 if c.name in ("ws-CALC-gemm", "ws-CALC-conv", "ws-CALC-depthwise")]
MODEL_ROOT = harness.REPO_ROOT / "scalesim/latency_model/ml_model"
GENERATIONS = ["tpuv4", "tpuv6e"]


def need_tpu_packages():
    missing = [name for name in ("jax", "jaxlib")
               if importlib.util.find_spec(name) is None]
    harness.require_feature("tpu", not missing, "pip install -r requirements-tpu.txt "
                            f"(missing: {', '.join(missing)})")


def load_predictor(**kwargs):
    with contextlib.redirect_stdout(io.StringIO()):  # hides the "jax not installed" note
        from scalesim.stablehlo_converter import NonComputeLatencyPredictor
    return NonComputeLatencyPredictor(verbose=False, **kwargs)


@pytest.mark.parametrize("case", WS_CALC_CASES, ids=[c.name for c in WS_CALC_CASES])
def test_bypass_mode_matches_the_simulator(case, simulate, tmp_path):
    """Bypass mode's closed-form cycle count equals the cycle-accurate Total Cycles.

    It models the weight-stationary dataflow without memory stalls, so it is compared on
    WS cases in CALC mode, for conv, depth-wise and GEMM layers with partial folds.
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


def run_stablehlo(tmp_path, extra_args=(), model="test/data/cnn_relu_pool.mlir"):
    command = [sys.executable, "-m", "scalesim.scale", "-c", "configs/tpuv4.cfg",
               "-t", str(model), "-p", str(tmp_path / "out"), *extra_args]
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


def convolution(name, operands, shapes, stride=(1, 1), pad=(0, 0), groups=1, layout="NCHW"):
    """One convolution in StableHLO. `shapes` are given in the order of PyTorch (NCHW for the
    input and the output, OIHW for the filter) and written in the given layout."""
    dims = {1: "0", 2: "0, 1"}[len(stride)]
    images, filters = f"b, f, {dims}", f"o, i, {dims}"
    if layout == "NHWC":                                # the usual layout of JAX models
        shapes = [(s[0], *s[2:], s[1]) if i != 1 else (*s[2:], s[1], s[0])
                  for i, s in enumerate(shapes)]
        images, filters = f"b, {dims}, f", f"{dims}, i, o"
    types = ["tensor<" + "x".join(str(d) for d in shape) + "xf32>" for shape in shapes]
    padding = ", ".join(f"[{p}, {p}]" for p in pad)
    return (f"    %{name} = stablehlo.convolution({operands}) "
            f"dim_numbers = [{images}]x[{filters}]->[{images}], "
            f"window = {{stride = {list(stride)}, pad = [{padding}]}} "
            f"{{batch_group_count = 1 : i64, feature_group_count = {groups} : i64}} "
            f": ({types[0]}, {types[1]}) -> {types[2]}\n"), types


def write_model(path, layers, layout, dense=False):
    """A StableHLO model of convolutions that follow each other, optionally with a dense layer."""
    body, arguments, previous = "", [], "%image"
    for index, layer in enumerate(layers):
        text, types = convolution(f"c{index}", f"{previous}, %w{index}", layout=layout, **layer)
        body, previous = body + text, f"%c{index}"
        arguments += [f"%image: {types[0]}"] * (index == 0) + [f"%w{index}: {types[1]}"]
    result = types[2]
    if dense:
        size = int(np.prod(layers[-1]["shapes"][2]))
        body += f"    %flat = stablehlo.reshape {previous} : ({result}) -> tensor<1x{size}xf32>\n"
        body += (f"    %fc = stablehlo.dot_general %flat, %wd, contracting_dims = [1] x [0] : "
                 f"(tensor<1x{size}xf32>, tensor<{size}x10xf32>) -> tensor<1x10xf32>\n")
        arguments.append(f"%wd: tensor<{size}x10xf32>")
        previous, result = "%fc", "tensor<1x10xf32>"
    path.write_text("module @model {\n  func.func public @main(" + ", ".join(arguments)
                    + f") -> {result} {{\n{body}    return {previous} : {result}\n  }}\n}}\n",
                    encoding="utf-8")
    return path


# The start of MobileNet: a convolution, a depth-wise and a 1x1 convolution
MOBILENET_BLOCK = (
    {"shapes": [(1, 3, 32, 32), (8, 3, 3, 3), (1, 8, 16, 16)], "stride": (2, 2), "pad": (1, 1)},
    {"shapes": [(1, 8, 16, 16), (8, 1, 3, 3), (1, 8, 8, 8)], "stride": (2, 2), "pad": (1, 1),
     "groups": 8},
    {"shapes": [(1, 8, 8, 8), (12, 8, 1, 1), (1, 12, 8, 8)]},
)


@pytest.mark.parametrize("mode", ["bypass", "cycle-accurate"])
@pytest.mark.parametrize("dense", [False, True], ids=["conv-format", "gemm-format"])
@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_stablehlo_model_with_a_depthwise_convolution(tmp_path, layout, dense, mode):
    """A depth-wise convolution of a StableHLO model is one layer, whose channels run one after
    the other (issue #9, requested by AnandS09).

    A model with a dense layer is converted to GEMMs, any other one to convolutions. The
    converter reads the stride and the position of the dimensions from the file.
    """
    need_tpu_packages()
    model = write_model(tmp_path / "block.mlir", MOBILENET_BLOCK, layout, dense)
    _, times = run_stablehlo(tmp_path, ["-b"] if mode == "bypass" else [], model)

    rows = (tmp_path / "out" / "block_converted_topology.csv").read_text().splitlines()[1:]
    if dense:                                           # name, M, N, K, channels
        assert rows == ["conv_0,256,8,27,1,", "DP_conv_1,64,1,9,8,", "conv_2,64,12,8,1,",
                        "gemm_4,1,10,768,1,"]
    else:
        assert rows == ["conv_0, 33, 33, 3, 3, 3, 8, 2,", "DP_conv_1, 17, 17, 3, 3, 8, 1, 2,",
                        "conv_2, 8, 8, 1, 1, 8, 12, 1,"]

    (report,) = (tmp_path / "out").glob("*/COMPUTE_REPORT.csv")
    cycles = [row["Total Cycles"] - row["Stall Cycles"]
              for row in harness.read_report(report).records()]
    expected = [closed_form_cycles(256, 8, 27), 8 * closed_form_cycles(64, 1, 9),
                closed_form_cycles(64, 12, 8)]
    assert cycles[:3] == expected and len(cycles) == 3 + dense
    layers = [row["layer"] for row in times[:-1] if row["layer"] != "N/A"]  # the last is TOTAL
    assert layers == [str(index) for index in range(3 + dense)]


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("layer, expected", [
    # Depth-wise with two filters per channel
    ({"shapes": [(1, 5, 11, 9), (10, 1, 3, 3), (1, 10, 9, 7)], "groups": 5},
     "DP_conv_0, 11, 9, 3, 3, 5, 2, 1,"),
    # 1-D depth-wise: a column of width 1
    ({"shapes": [(1, 8, 64), (8, 1, 5), (1, 8, 32)], "stride": (2,), "pad": (2,), "groups": 8},
     "DP_conv_0, 67, 1, 5, 1, 8, 1, 2,"),
    # Groups of two channels, and two different strides: one row of a convolution file cannot
    # describe these, so they become GEMMs (M, N, K, number of GEMMs)
    ({"shapes": [(1, 8, 16, 16), (12, 2, 3, 3), (1, 12, 14, 14)], "groups": 4},
     "DP_conv_0,196,3,18,4,"),
    ({"shapes": [(1, 8, 16, 16), (6, 8, 3, 3), (1, 6, 7, 14)], "stride": (2, 1)},
     "conv_0,98,6,72,1,"),
], ids=["two-filters", "1d", "grouped", "two-strides"])
def test_stablehlo_convolutions(tmp_path, layer, expected, layout):
    """Every kind of convolution becomes one row with the work of the operation."""
    need_tpu_packages()
    from scalesim.stablehlo_converter import convert_stablehlo_to_topology
    model = write_model(tmp_path / "one.mlir", (layer,), layout)
    csv_file, input_type = convert_stablehlo_to_topology(str(model), str(tmp_path / "one.csv"))
    with open(csv_file, encoding="utf-8") as handle:
        rows = handle.read().splitlines()[1:]
    assert rows == [expected]

    topology = topologies()
    topology.load_arrays(csv_file, mnk_inputs=(input_type == "gemm"))
    topology.topo_calc_hyperparams()
    _, filters, outputs = layer["shapes"]
    assert topology.get_layer_mac_ops(0) == np.prod(outputs) * np.prod(filters[1:])


@pytest.mark.parametrize("generation", GENERATIONS)
def test_shipped_operator_latency_models_load(generation):
    """Every shipped operator model loads, with NumPy alone (no scikit-learn, no jax)."""
    predictor = load_predictor(generation=generation)
    shipped = sorted(p.stem for p in (MODEL_ROOT / generation).glob("*.npz"))
    assert len(shipped) == 25
    assert sorted(predictor.models) == shipped
    assert {"maximum", "logistic", "tanh", "add", "reduce"} <= set(predictor.models)
    assert not list((MODEL_ROOT / generation).glob("*.pkl")), (
        "operator models are shipped as .npz; a .pkl only loads with the scikit-learn "
        "version that wrote it")


@pytest.mark.parametrize("generation", GENERATIONS)
def test_operator_latency_models_reproduce_the_fitted_models(generation):
    """The NumPy models predict what the fitted scikit-learn models predicted.

    The models were fitted with scikit-learn 1.7.2 and then exported to NumPy arrays, so
    that using them does not depend on a scikit-learn version. The reference file holds
    the original models' predictions for a set of shapes; every operator of every
    generation has to reproduce them.
    """
    with open(harness.REPO_ROOT / "test/data/tpu_op_model_reference.json",
              encoding="utf-8") as handle:
        reference = json.load(handle)
    predictor = load_predictor(generation=generation)
    expected = reference["predictions"][generation]
    assert sorted(expected) == sorted(predictor.models)

    wrong = []
    for op_name, values in expected.items():
        for shape, want in zip(reference["shapes"], values):
            got = predictor.predict_shape_latency(op_name, shape)
            if got != pytest.approx(want, rel=1e-12, abs=1e-12):
                wrong.append(f"{op_name} {tuple(shape)}: expected {want!r} us, got {got!r} us")
    assert not wrong, f"{len(wrong)} prediction(s) differ:\n" + "\n".join(wrong[:20])


def small_tree_model():
    """Two trees over features (a, b):

        tree 0: a <= 2 ? 10 : (b <= 5 ? 20 : 30)      a missing -> right
        tree 1: b <= 1 ? 1 : 2                        b missing -> left
    """
    nodes = {
        "feature":            [0, 0, 1, 0, 0, 1, 0, 0],
        "threshold":          [2.0, 0, 5.0, 0, 0, 1.0, 0, 0],
        "missing_go_to_left": [False, False, False, False, False, True, False, False],
        "left":               [1, 1, 3, 3, 4, 6, 6, 7],
        "right":              [2, 1, 4, 3, 4, 7, 6, 7],
        "is_leaf":            [False, True, False, True, True, False, True, True],
        "value":              [0, 10.0, 0, 20.0, 30.0, 0, 1.0, 2.0],
    }
    return OpLatencyModel("toy", ["a", "b"], baseline=100.0, tree_start=[0, 5, 8], nodes=nodes,
                          metadata={"note": "hand made"})


def test_operator_model_follows_its_trees(tmp_path):
    """Prediction = baseline + one leaf per tree; the file round trip changes nothing."""
    model = small_tree_model()
    rows = [[1, 0], [2, 9], [3, 5], [3, 6], [np.nan, 0], [0, np.nan], [3, np.inf]]
    want = [111, 112, 122, 132, 121, 111, 132]
    assert model.predict(rows).tolist() == want
    assert model.predict([3, 6]).tolist() == [132]

    model.save(tmp_path / "toy.npz")
    loaded = OpLatencyModel.load(tmp_path / "toy.npz")
    assert loaded.predict(rows).tolist() == want
    assert (loaded.op_name, loaded.features, loaded.metadata) == (
        "toy", ["a", "b"], {"note": "hand made"})
    assert (loaded.num_trees, loaded.num_nodes) == (2, 8)

    with pytest.raises(ValueError, match="expected 2 features per row"):
        model.predict([[1, 2, 3]])


def test_constant_operator_model(tmp_path):
    """A model with no trees predicts its constant (the reshape model is one)."""
    OpLatencyModel("reshape", ["d0"], baseline=7.5).save(tmp_path / "reshape.npz")
    model = load_models(tmp_path)["reshape"]
    assert model.num_trees == 0
    assert model.predict([[1], [1000]]).tolist() == [7.5, 7.5]

    shipped = OpLatencyModel.load(MODEL_ROOT / "tpuv4" / "reshape.npz")
    assert shipped.num_trees == 0 and shipped.baseline == pytest.approx(7.102018)


def test_unreadable_operator_model_is_an_error(tmp_path):
    """A model file that cannot be read stops the run.

    Skipping it would report its operators with no latency and a total that is too low.
    """
    small_tree_model().save(tmp_path / "add.npz")
    whole = (tmp_path / "add.npz").read_bytes()
    (tmp_path / "tanh.npz").write_bytes(whole[:len(whole) // 2])  # cut-off file
    with pytest.raises(RuntimeError) as failure:
        load_predictor(model_dir=str(tmp_path))
    assert "1 of 2 operator latency models" in str(failure.value)
    assert "tanh.npz" in str(failure.value)


def test_pickled_operator_models_are_an_error_with_instructions(tmp_path):
    """A folder of old scikit-learn pickles is not skipped: the error says how to convert."""
    (tmp_path / "add.pkl").write_bytes(b"old scikit-learn pickle")
    with pytest.raises(RuntimeError) as failure:
        load_predictor(model_dir=str(tmp_path))
    assert "add.pkl" in str(failure.value)
    assert "op_calibration.py export" in str(failure.value)


def test_export_from_the_installed_scikit_learn(tmp_path):
    """Models fitted with whatever scikit-learn is installed export to the same predictions.

    Fitting new models is the one step that uses scikit-learn. This runs wherever it is
    installed (the CI test jobs install the latest release), so a scikit-learn change that
    breaks the export is caught here, not by someone fitting models for a new TPU.
    """
    ensemble = pytest.importorskip("sklearn.ensemble")
    dummy = pytest.importorskip("sklearn.dummy")
    rng = np.random.default_rng(0)
    features = ["d0", "d1", "d2", "size", "log2_size"]
    dims = rng.integers(1, 4096, size=(600, 3)).astype(float)
    size = dims.prod(axis=1)
    rows = np.column_stack([dims, size, np.log2(size)])
    latency = 3.0 + 1e-6 * size + 0.01 * dims[:, 0] + rng.normal(0, 0.05, 600)

    fitted = ensemble.HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.06, early_stopping="auto",
        random_state=42).fit(rows, latency)
    exported = OpLatencyModel.from_sklearn(fitted, features, "add", {"rows": 600})
    exported.save(tmp_path / "add.npz")
    probe = np.column_stack([rows[:200, :3] * 1.7, rows[:200, 3] * 4.9, rows[:200, 4] + 2.3])
    for sample in (rows, probe):
        assert np.array_equal(OpLatencyModel.load(tmp_path / "add.npz").predict(sample),
                              fitted.predict(sample))

    constant = dummy.DummyRegressor(strategy="median").fit(rows, latency)
    exported = OpLatencyModel.from_sklearn(constant, features, "reshape")
    assert np.array_equal(exported.predict(rows), constant.predict(rows))

    with pytest.raises(TypeError, match="cannot convert a RandomForestRegressor"):
        OpLatencyModel.from_sklearn(ensemble.RandomForestRegressor(), features, "add")
