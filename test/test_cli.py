"""
The command-line entry points, run the way users run them.
"""

import os
import shutil
import subprocess
import sys

import pytest

import sim_harness as harness

ENV = {**os.environ, "TQDM_DISABLE": "1"}


def write_config(tmp_path):
    config = tmp_path / "cli.cfg"
    config.write_text((harness.REPO_ROOT / "test/data/base.cfg").read_text()
                      .replace("run_name = base", "run_name = cli"))
    return config


def run(command, cwd):
    completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=600,
                               check=False, env=ENV)
    output = (completed.stdout + completed.stderr).strip().splitlines()
    assert completed.returncode == 0, (f"exit code {completed.returncode}; last output:\n"
                                       + "\n".join(output[-25:]))
    return completed


def missing_reports(out_dir):
    return [name for name in harness.REPORT_NAMES if not (out_dir / "cli" / name).is_file()]


@pytest.mark.parametrize("launcher", [["-m", "scalesim.scale"], ["scale.py"],
                                      ["scalesim/scale.py"]],
                         ids=["module", "root-script", "package-script"])
@pytest.mark.parametrize("input_type", ["conv", "gemm"])
def test_command_line_run(tmp_path, launcher, input_type):
    """python3 -m scalesim.scale, python3 scale.py and python3 scalesim/scale.py all work.

    Without -i, the input type is recognized: the reports are those of a run with -i.
    """
    outputs = []
    for name, extra_args in (("auto", []), ("given", ["-i", input_type])):
        command = [sys.executable, *launcher, "-c", str(write_config(tmp_path)),
                   "-t", str(harness.REPO_ROOT / f"test/data/{input_type}_small.csv"),
                   "-p", str(tmp_path / name), *extra_args]
        completed = run(command, harness.REPO_ROOT)
        assert "SCALE SIM Run Complete" in completed.stdout
        assert not missing_reports(tmp_path / name), "reports not written"
        outputs.append([(tmp_path / name / "cli" / report).read_bytes()
                        for report in harness.REPORT_NAMES])
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("extra_args, saved", [([], False), (["-s", "N"], False),
                                               (["-s", "Y"], True), (["-s", "y"], True)],
                         ids=["default", "N", "Y", "y"])
def test_traces_are_saved_only_on_request(tmp_path, extra_args, saved):
    """The layer trace folders are written with -s Y only; the reports always."""
    command = [sys.executable, "-m", "scalesim.scale", "-c", str(write_config(tmp_path)),
               "-t", str(harness.REPO_ROOT / "test/data/gemm_small.csv"),
               "-p", str(tmp_path / "out"), *extra_args]
    completed = run(command, harness.REPO_ROOT)
    assert not missing_reports(tmp_path / "out")
    assert bool(harness.layer_dirs(tmp_path / "out" / "cli")) == saved
    assert ("Traces were not saved" in completed.stdout) != saved
    if saved:
        assert (tmp_path / "out" / "cli" / "layer0" / "IFMAP_SRAM_TRACE.csv").is_file()


def test_run_without_a_topology_file(tmp_path):
    """The default topology is a GEMM file with one layer."""
    command = [sys.executable, "-m", "scalesim.scale", "-c", str(write_config(tmp_path)),
               "-p", str(tmp_path / "out")]
    completed = run(command, harness.REPO_ROOT)
    assert "topologies/GEMM_mnk/" in completed.stdout
    assert len((tmp_path / "out/cli/COMPUTE_REPORT.csv").read_text().splitlines()) == 2


# Runs a script the way "python3 <script>" does, in an interpreter where the installed
# scalesim package cannot be found: only the checkout next to the script is available.
UNINSTALLED_LAUNCHER = """
import runpy, sys
installed = sys.argv[1]
sys.meta_path[:] = [f for f in sys.meta_path if "__editable__" not in type(f).__module__
                    and "__editable__" not in getattr(f, "__module__", "")]
sys.path[:] = [p for p in sys.path if p and p.rstrip("/") != installed]
script = sys.argv[2]
sys.argv = sys.argv[2:]
sys.path.insert(0, script.rsplit("/", 1)[0])
try:
    runpy.run_path(script, run_name="__main__")
finally:
    import scalesim
    print("SCALESIM_FROM", scalesim.__file__)
"""


def test_script_runs_in_a_checkout_that_is_not_installed(tmp_path):
    """python3 scalesim/scale.py works straight from a checkout (issue #170).

    Reported by saahm: after setting up the environment, the provided run scripts failed
    with "ModuleNotFoundError: No module named 'scalesim'".
    """
    checkout = tmp_path / "checkout"
    shutil.copytree(harness.REPO_ROOT / "scalesim", checkout / "scalesim",
                    ignore=shutil.ignore_patterns("__pycache__", "*.npz", "calibration"))
    script = checkout / "scalesim" / "scale.py"
    command = [sys.executable, "-c", UNINSTALLED_LAUNCHER, str(harness.REPO_ROOT), str(script),
               "-c", str(write_config(tmp_path)),
               "-t", str(harness.REPO_ROOT / "test/data/gemm_small.csv"), "-i", "gemm",
               "-p", str(tmp_path / "out")]
    completed = run(command, tmp_path)
    used = completed.stdout.strip().splitlines()[-1]
    assert used == f"SCALESIM_FROM {checkout / 'scalesim' / '__init__.py'}", used
    assert not missing_reports(tmp_path / "out")


def test_missing_input_file_gives_a_nonzero_exit_code(tmp_path):
    """A missing topology file is an error for scripts too, not exit code 0."""
    command = [sys.executable, "-m", "scalesim.scale", "-c", str(write_config(tmp_path)),
               "-t", str(tmp_path / "no_such_topology.csv"), "-p", str(tmp_path / "out")]
    completed = subprocess.run(command, cwd=harness.REPO_ROOT, capture_output=True, text=True,
                               timeout=600, check=False, env=ENV)
    assert completed.returncode != 0
    assert "Topology file not found" in completed.stdout
