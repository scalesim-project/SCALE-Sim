"""
Several layers at the same time (scalesim(jobs=...), or -j on the command line), requested by
V-Run-P in issue #101. The number of jobs must not change any output.
"""

import os
import pickle
import re
import subprocess
import sys

import pytest

import sim_harness as harness
from scalesim import scale, simulator as simulator_module
from scalesim.scale_sim import scalesim
from sim_cases import INVARIANT_CASES

ENV = {**os.environ, "TQDM_DISABLE": "1"}
GEMM = harness.REPO_ROOT / "test/data/gemm_small.csv"


def output_files(folder):
    return {str(path.relative_to(folder)): path.read_bytes()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def run_cli(config, topology, out_dir, *options):
    return subprocess.run([sys.executable, "-m", "scalesim.scale", "-c", str(config), "-t",
                           str(topology), "-p", str(out_dir), *options], cwd=out_dir.parent,
                          capture_output=True, text=True, timeout=600, check=False,
                          env={**ENV, "PYTHONPATH": str(harness.REPO_ROOT)})


@pytest.mark.parametrize("case", INVARIANT_CASES, ids=lambda case: case.name)
def test_reports_and_traces_are_the_same(tmp_path, case):
    """Every report and trace is byte-identical to the one of a run with one job."""
    one, three = (harness.run_case(case, tmp_path / str(jobs), jobs=jobs) for jobs in (1, 3))
    assert len(one.layer_dirs()) > 1, "the case needs several layers"
    assert output_files(one.out_dir) == output_files(three.out_dir)


@pytest.mark.parametrize("traces", ["Y", "N"])
def test_command_line_prints_the_same(tmp_path, traces):
    """-j changes neither the printed text nor REPEAT_CYCLE.csv, which all layers add to."""
    config = harness.REPO_ROOT / "rundir-accelergy/scale.cfg"       # has Accelergy parameters
    runs = [run_cli(config, GEMM, tmp_path / jobs, "-j", jobs, "-s", traces)
            for jobs in ("1", "3")]
    assert [run.returncode for run in runs] == [0, 0], runs[1].stderr[-2000:]
    assert runs[0].stdout == runs[1].stdout and "Running Layer 1" in runs[0].stdout
    files = output_files(tmp_path / "1")
    assert files == output_files(tmp_path / "3")
    assert any(name.endswith("REPEAT_CYCLE.csv") for name in files)


def test_only_report_data_is_sent_between_processes(tmp_path):
    """The matrices of a finished layer take no memory, but would be sent in full size.

    For the layer of issue #69, they are larger than 2 GB.
    """
    sim = scalesim(verbose=False, config=str(harness.REPO_ROOT / "test/data/base.cfg"),
                   topology=str(GEMM))
    sim.run_scale(top_path=str(tmp_path))
    layer = sim.runner.single_layer_sim_object_list[0]
    other = sim.runner.create_layer(0)
    assert len(pickle.dumps(layer.get_report_data())) < 5000
    other.set_report_data(pickle.loads(pickle.dumps(layer.get_report_data())))
    for items in ("get_compute_report_items", "get_bandwidth_report_items",
                  "get_detail_report_items", "get_sparse_report_items"):
        assert getattr(other, items)() == getattr(layer, items)()


@pytest.mark.parametrize("dataflow", ["ws", "is", "os"])
def test_the_estimated_cycles_order_the_layers(tmp_path, dataflow):
    """The longest layers start first. Their cycles are estimated before the simulation."""
    case = harness.SimCase(name=dataflow, config="test/data/base.cfg",
                           topology="test/data/conv_small.csv", gemm=False,
                           overrides=(("architecture_presets", "Dataflow", dataflow),))
    config = tmp_path / "config.cfg"
    with open(config, "w", encoding="utf-8") as handle:
        case.effective_config().write(handle)
    sim = scalesim(verbose=False, config=str(config),
                   topology=str(harness.REPO_ROOT / case.topology))
    sim.run_scale(top_path=str(tmp_path))
    layers = sim.runner.single_layer_sim_object_list
    simulated = [layer.total_cycles - layer.stall_cycles for layer in layers]
    estimated = [sim.runner.estimate_cycles(layer.layer_id) for layer in layers]
    assert len(set(simulated)) > 1, "the case needs layers of different lengths"
    assert sorted(range(len(layers)), key=simulated.__getitem__) == \
        sorted(range(len(layers)), key=estimated.__getitem__), (simulated, estimated)


def test_an_error_in_a_layer_stops_the_run(tmp_path):
    """An error in another process ends the run like any other error."""
    config = tmp_path / "dram.cfg"
    text = (harness.REPO_ROOT / "test/data/base.cfg").read_text()
    text = text.replace("InterfaceBandwidth: CALC", "InterfaceBandwidth: USER")
    text = text.replace("UseRamulatorTrace: False", "UseRamulatorTrace: True")
    config.write_text(text)     # reads latency files, and there are none
    run = run_cli(config, GEMM, tmp_path / "out", "-j", "2")
    assert run.returncode != 0
    assert "FileNotFoundError" in run.stderr
    assert not list((tmp_path / "out").rglob("*_REPORT.csv"))


def killed_process(_layer_id):
    os._exit(1)     # what the operating system does to a process without enough memory


def test_a_killed_process_is_reported(tmp_path, monkeypatch):
    """The run does not hang if a process is killed, and says what may have happened."""
    monkeypatch.setattr(simulator_module, "run_layer_in_worker", killed_process)
    sim = scalesim(verbose=False, config=str(harness.REPO_ROOT / "test/data/base.cfg"),
                   topology=str(GEMM), jobs=2)
    with pytest.raises(RuntimeError, match="lack of memory"):
        sim.run_scale(top_path=str(tmp_path))


@pytest.mark.parametrize("option, jobs", [([], 1), (["-j", "3"], 3), (["--jobs", "2"], 2),
                                          (["-j", "0"], os.cpu_count())],
                         ids=["default", "j", "jobs", "all-cores"])
def test_jobs_option(monkeypatch, option, jobs):
    """One layer at a time is the default, and 0 stands for all CPU cores."""
    used = {}

    class Stop(Exception):
        """Ends the command line before the simulation."""

    def fake_scalesim(**arguments):
        used.update(arguments)
        raise Stop

    monkeypatch.setattr(scale, "scalesim", fake_scalesim)
    with pytest.raises(Stop):
        scale.main(["-t", str(GEMM), *option])
    assert used["jobs"] == jobs


def test_negative_number_of_jobs_is_an_error(capsys):
    """A wrong value ends with a message, not with a traceback."""
    with pytest.raises(SystemExit):
        scale.main(["-j", "-1"])
    assert re.search("-j takes a number of layers", capsys.readouterr().err)
