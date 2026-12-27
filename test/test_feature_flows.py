"""
End-to-end runs of the flows that need external tools:

- Ramulator: SCALE-Sim DRAM traces -> Ramulator -> per-request latencies -> SCALE-Sim.
  Needs the built submodule (see README_ramulator.md).
- Accelergy: SCALE-Sim reports -> action counts -> Accelergy energy estimate.
  Needs accelergy and the Aladdin plug-in (see README_accelergy.md).

Without the tool a test is skipped, except where SCALESIM_REQUIRED_FEATURES lists the
feature ("ramulator", "accelergy"), as the CI jobs do.
"""

import os
import shutil
import subprocess
import sys

import pytest

import sim_harness as harness

REPO = harness.REPO_ROOT
RAMULATOR = REPO / "submodules" / "ramulator" / "ramulator"


def environment(**extra):
    """The test's Python first on PATH (for python3 and accelergy), scalesim importable."""
    env = {**os.environ, "TQDM_DISABLE": "1", "PYTHONPATH": str(REPO),
           "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")}
    env.update(extra)
    return env


def run(command, cwd, env, what):
    completed = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True,
                               timeout=1800, check=False)
    output = (completed.stdout + completed.stderr).strip().splitlines()
    assert completed.returncode == 0, (f"{what} failed with exit code {completed.returncode}; "
                                       "last output:\n" + "\n".join(output[-25:]))
    return completed


def compute_report(folder):
    return harness.read_report(folder / "COMPUTE_REPORT.csv").records()


# ---- Ramulator -----------------------------------------------------------------------------

@pytest.mark.parametrize("workload", ["conv_small", "conv_depthwise"])
def test_ramulator_flow(tmp_path, workload):
    """The four steps of README_ramulator.md on a small three-layer workload.

    Ramulator's DRAM latencies are far above the ideal one cycle, so the second SCALE-Sim
    run must stall more and take longer in every layer, with the same work done.
    """
    harness.require_feature("ramulator", RAMULATOR.is_file(),
                            "the Ramulator submodule built with SCALE-Sim's patch "
                            "(README_ramulator.md, step 1c)")
    env = environment()
    topology = REPO / f"test/data/{workload}.csv"
    base = (REPO / "test/data/base.cfg").read_text()
    base = base.replace("run_name = base", "run_name = dramflow")
    base = base.replace("InterfaceBandwidth: CALC", "InterfaceBandwidth: USER")
    (tmp_path / "ideal.cfg").write_text(base)
    (tmp_path / "ramulator.cfg").write_text(
        base.replace("UseRamulatorTrace: False", "UseRamulatorTrace: True"))
    # The scripts look for ./submodules/ramulator and write to ./results.
    os.symlink(REPO / "submodules", tmp_path / "submodules")
    python = sys.executable

    run([python, "-m", "scalesim.scale", "-c", "ideal.cfg", "-t", str(topology),
         "-p", "./results/", "-s", "Y"], tmp_path, env, "SCALE-Sim with ideal DRAM")
    run([python, str(REPO / "scripts/dram_sim.py"), "-run_name", "dramflow"], tmp_path, env,
        "scripts/dram_sim.py (Ramulator)")
    stats = sorted(p.name for p in (tmp_path / "results").glob("DDR4_*.stats"))
    assert stats == ["DDR4_0.stats", "DDR4_1.stats", "DDR4_2.stats"], stats
    run([python, str(REPO / "scripts/dram_latency.py")], tmp_path, env,
        "scripts/dram_latency.py")
    latency_files = sorted(p.name for p in (tmp_path / "results").glob("_*File*.npy"))
    assert len(latency_files) == 9, latency_files
    run([python, "-m", "scalesim.scale", "-c", "ramulator.cfg", "-t", str(topology),
         "-p", "./results_ramulator/"], tmp_path, env, "SCALE-Sim with Ramulator latencies")

    ideal = compute_report(tmp_path / "results" / "dramflow")
    slowed = compute_report(tmp_path / "results_ramulator" / "dramflow")
    assert len(slowed) == len(ideal) == 3
    for before, after in zip(ideal, slowed):
        layer = after["LayerID"]
        assert after["Total Cycles"] > before["Total Cycles"], (layer, before, after)
        assert after["Stall Cycles"] > before["Stall Cycles"], (layer, before, after)
        assert 0 <= after["Stall Cycles"] <= after["Total Cycles"], (layer, after)
        # Same work in more cycles: utilization drops by exactly the ratio of the cycles.
        work_before = before["Overall Util %"] * before["Total Cycles"]
        work_after = after["Overall Util %"] * after["Total Cycles"]
        assert abs(work_after - work_before) <= 1e-6 * work_before, (layer, before, after)


# ---- Accelergy -----------------------------------------------------------------------------

ONE_LAYER = ("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, Channels, "
             "Num Filter, Strides,\nconv_a, 14, 14, 3, 3, 6, 10, 1,\n")
TWO_LAYERS = ONE_LAYER + "conv_b, 13, 13, 3, 3, 4, 7, 2,\n"


def accelergy_config(dataflow):
    text = (REPO / "rundir-accelergy/scale.cfg").read_text()
    for key, value in (("run_name =", "run_name = energy"), ("ArrayHeight:", "ArrayHeight: 8"),
                       ("ArrayWidth:", "ArrayWidth: 8"), ("IfmapSramSzkB:", "IfmapSramSzkB: 4"),
                       ("FilterSramSzkB:", "FilterSramSzkB: 4"),
                       ("OfmapSramSzkB:", "OfmapSramSzkB: 4"),
                       ("Dataflow :", f"Dataflow : {dataflow}")):
        lines = [value if line.startswith(key) else line for line in text.splitlines()]
        assert lines != text.splitlines() or value in text, f"no '{key}' line in scale.cfg"
        text = "\n".join(lines) + "\n"
    return text


def run_accelergy_flow(tmp_path, name, topology_text, dataflow="os"):
    """rundir-accelergy/run_all.sh in a private copy; returns {component: energy}."""
    work = tmp_path / name
    shutil.copytree(REPO / "rundir-accelergy", work / "rundir-accelergy",
                    ignore=shutil.ignore_patterns("accelergy_output", "output",
                                                  "tutorial_results", "__pycache__"))
    shutil.copy(REPO / "scale.py", work / "scale.py")
    (work / "topology.csv").write_text(topology_text)
    (work / "scale.cfg").write_text(accelergy_config(dataflow))
    (work / "home").mkdir()  # Accelergy keeps its config in ~/.config: use a fresh one
    run(["bash", "./run_all.sh", "-c", str(work / "scale.cfg"), "-t", str(work / "topology.csv"),
         "-p", str(work / "scalesim_log"), "-o", str(work / "out"), "-i", "conv"],
        work / "rundir-accelergy", environment(HOME=str(work / "home")), "run_all.sh")
    # run_all.sh does not stop when one of its steps fails: check what it produced.
    simulated = work / "out" / "scale_sim_output_energy"
    for required in ("COMPUTE_REPORT.csv", "DETAILED_ACCESS_REPORT.csv", "REPEAT_CYCLE.csv",
                     "action_count.yaml"):
        assert (simulated / required).is_file(), f"run_all.sh did not produce {required}"
    estimate = work / "out" / "accelergy_output_energy" / "energy_estimation.yaml"
    assert estimate.is_file(), "Accelergy did not write energy_estimation.yaml"
    import yaml  # pylint: disable=import-outside-toplevel  (installed with Accelergy)
    with open(estimate, encoding="utf-8") as handle:
        components = yaml.safe_load(handle)["energy_estimation"]["components"]
    return {entry["name"]: float(entry["energy"]) for entry in components}


def need_accelergy():
    harness.require_feature("accelergy", shutil.which("accelergy", path=environment()["PATH"])
                            is not None, "accelergy and accelergy-aladdin-plug-in installed "
                            "(README_accelergy.md)")


def test_accelergy_flow(tmp_path):
    """run_all.sh estimates energy for every part of the accelerator, on an 8x8 array."""
    need_accelergy()
    energy = run_accelergy_flow(tmp_path, "two", TWO_LAYERS)
    prefix = "systolic_array."
    memories = [prefix + name for name in ("ifmap_glb", "weights_glb", "psum_glb",
                                           "ifmap_dram", "weights_dram", "psum_dram")]
    assert all(energy.get(name, 0) > 0 for name in memories), {n: energy.get(n) for n in memories}
    for part in ("mac", "ifmap_spad", "weights_spad", "psum_spad"):
        per_pe = [energy.get(f"{prefix}PE[{index}].{part}") for index in range(8 * 8)]
        assert all(value is not None and value >= 0 for value in per_pe), (part, per_pe[:4])
    assert all(energy[f"{prefix}PE[{index}].mac"] > 0 for index in range(8 * 8))
    assert len(energy) == len(memories) + 4 * 8 * 8


def test_accelergy_energy_grows_with_the_workload(tmp_path):
    """Adding a layer adds energy in the MACs and in every memory."""
    need_accelergy()
    one = run_accelergy_flow(tmp_path, "one", ONE_LAYER)
    two = run_accelergy_flow(tmp_path, "two", TWO_LAYERS)
    assert sum(two.values()) > sum(one.values())
    for name in ("systolic_array.PE[0].mac", "systolic_array.ifmap_glb",
                 "systolic_array.weights_glb", "systolic_array.psum_glb"):
        assert two[name] > one[name], (name, one[name], two[name])


def test_accelergy_energy_of_a_depthwise_layer(tmp_path):
    """A depth-wise layer needs the MAC and DRAM energy of its channels as separate layers.

    (The energy of the SRAMs depends on which addresses follow each other, and on the time from
    the first to the last access of a layer, so it is not the same.)
    """
    need_accelergy()
    header = ONE_LAYER.split("\n", maxsplit=1)[0] + "\n"
    channel = "11, 9, 3, 3, 1, 2, 1,\n"
    layer = run_accelergy_flow(tmp_path, "layer", header + "DP_conv, 11, 9, 3, 3, 4, 2, 1,\n")
    channels = run_accelergy_flow(tmp_path, "channels", header + "".join(
        f"channel_{index}, {channel}" for index in range(4)))
    assert set(layer) == set(channels)
    for name, energy in channels.items():
        assert layer[name] > 0 or energy == 0, name
        if not name.endswith("_glb"):
            assert layer[name] == pytest.approx(energy, rel=1e-6), name


# ---- Accelergy inputs from the simulator (no Accelergy needed) ----------------------------

def test_repeat_analysis_runs_only_for_accelergy_configs(tmp_path):
    """REPEAT_CYCLE.csv is written when the config sets the Accelergy parameters, and
    only then: the analysis is several times slower than the simulation itself."""
    (tmp_path / "topology.csv").write_text(ONE_LAYER)
    plain = harness.SimCase("plain", "test/data/base.cfg", str(tmp_path / "topology.csv"))
    result = harness.run_case(plain, tmp_path)
    assert not (result.out_dir / "REPEAT_CYCLE.csv").exists()

    (tmp_path / "energy.cfg").write_text(accelergy_config("ws"))
    with_parameters = harness.SimCase("energy", str(tmp_path / "energy.cfg"),
                                      str(tmp_path / "topology.csv"))
    result = harness.run_case(with_parameters, tmp_path)
    rows = harness.read_report(result.out_dir / "REPEAT_CYCLE.csv").records()
    assert len(rows) == 1 and rows[0]["layer_num"] == 0
    assert all(value >= 0 for value in rows[0].values())
    counts = result.records("DETAILED_ACCESS_REPORT.csv")[0]
    assert all(counts[f"{operand} {action} Count"] > 0
               for operand in ("IFMAP", "Filter", "OFMAP") for action in ("Write", "Read"))
