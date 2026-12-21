"""
The command-line entry point, run the way users run it: python -m scalesim.scale.
"""

import os
import subprocess
import sys

import pytest

import sim_harness as harness


@pytest.mark.parametrize("topology, extra_args", [
    ("test/data/conv_small.csv", []),
    ("test/data/gemm_small.csv", ["-i", "gemm"]),
], ids=["conv", "gemm"])
def test_command_line_run(tmp_path, topology, extra_args):
    config = tmp_path / "cli.cfg"
    config.write_text((harness.REPO_ROOT / "test/data/base.cfg").read_text()
                      .replace("run_name = base", "run_name = cli"))
    command = [sys.executable, "-m", "scalesim.scale", "-c", str(config),
               "-t", str(harness.REPO_ROOT / topology), "-p", str(tmp_path / "out")]
    command += extra_args
    completed = subprocess.run(command, cwd=harness.REPO_ROOT, capture_output=True, text=True,
                               timeout=600, check=False,
                               env={**os.environ, "TQDM_DISABLE": "1"})
    output = (completed.stdout + completed.stderr).strip().splitlines()
    assert completed.returncode == 0, (f"exit code {completed.returncode}; last output:\n"
                                       + "\n".join(output[-25:]))
    assert "SCALE SIM Run Complete" in completed.stdout
    missing = [name for name in harness.REPORT_NAMES
               if not (tmp_path / "out" / "cli" / name).is_file()]
    assert not missing, f"reports not written: {missing}"
