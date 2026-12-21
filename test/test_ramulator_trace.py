"""
Simulation with per-request DRAM latencies (UseRamulatorTrace), using made-up latency
files, so no Ramulator build is needed. The full Ramulator flow is in test_feature_flows.py.
"""

import os
import subprocess
import sys

import numpy as np

import sim_harness as harness

ENV = {**os.environ, "TQDM_DISABLE": "1"}


def run_cli(config, topology, cwd, out_dir):
    command = [sys.executable, "-m", "scalesim.scale", "-c", str(config), "-t", str(topology),
               "-p", str(out_dir)]
    completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=600,
                               check=False, env={**ENV, "PYTHONPATH": str(harness.REPO_ROOT)})
    output = (completed.stdout + completed.stderr).strip().splitlines()
    assert completed.returncode == 0, (f"exit code {completed.returncode}; last output:\n"
                                       + "\n".join(output[-25:]))


def write_config(path, ramulator):
    text = (harness.REPO_ROOT / "test/data/base.cfg").read_text()
    text = text.replace("run_name = base", "run_name = dram")
    text = text.replace("InterfaceBandwidth: CALC", "InterfaceBandwidth: USER")
    text = text.replace("UseRamulatorTrace: False", f"UseRamulatorTrace: {ramulator}")
    path.write_text(text)
    return path


def test_run_with_dram_latency_trace(tmp_path):
    """A USER-mode run with a DRAM latency trace completes, and is never faster (issue #171).

    Reported by saahm: the Ramulator flow stopped in read_port.service_reads with
    "ValueError: setting an array element with a sequence".
    """
    topology = harness.REPO_ROOT / "test/data/conv_small.csv"
    num_layers = 3
    # The simulator reads <cwd>/results/_<operand>File<layer>.npy: one latency per request.
    (tmp_path / "results").mkdir()
    for operand in ("ifmap", "filter", "ofmap"):
        for layer in range(num_layers):
            latencies = 5.0 + 10.0 * (np.arange(200_000) % 7)
            np.save(tmp_path / "results" / f"_{operand}File{layer}.npy", latencies)

    run_cli(write_config(tmp_path / "plain.cfg", False), topology, tmp_path, tmp_path / "plain")
    run_cli(write_config(tmp_path / "dram.cfg", True), topology, tmp_path, tmp_path / "dram")

    plain = harness.read_report(tmp_path / "plain" / "dram" / "COMPUTE_REPORT.csv").records()
    slow = harness.read_report(tmp_path / "dram" / "dram" / "COMPUTE_REPORT.csv").records()
    assert len(slow) == num_layers
    for before, after in zip(plain, slow):
        layer = after["LayerID"]
        assert 0 <= after["Stall Cycles"] <= after["Total Cycles"], f"layer {layer}: {after}"
        assert after["Total Cycles"] >= before["Total Cycles"], (
            f"layer {layer}: {after['Total Cycles']} cycles with 5-65 cycle DRAM latencies, "
            f"{before['Total Cycles']} with the default 1-cycle latency")
    assert sum(r["Total Cycles"] for r in slow) > sum(r["Total Cycles"] for r in plain)
