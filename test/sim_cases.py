"""
The simulator runs used by the test suite. To test a new scenario, add a SimCase here:
INVARIANT_CASES get the general correctness checks in test_invariants.py, and
GOLDEN_CASES are compared file by file with stored outputs in test_golden.py.
"""

from sim_harness import SimCase

BASE_CONFIG = "test/data/base.cfg"

WORKLOADS = {  # name -> (topology, uses the M, N, K format)
    "conv": ("test/data/conv_small.csv", False),
    "gemm": ("test/data/gemm_small.csv", True),
    "depthwise": ("test/data/conv_depthwise.csv", False),
}


def _variant(dataflow, bandwidth_mode, workload, extra=(), name=None):
    topology, gemm = WORKLOADS[workload]
    return SimCase(
        name=name or f"{dataflow}-{bandwidth_mode}-{workload}",
        config=BASE_CONFIG,
        topology=topology,
        gemm=gemm,
        overrides=(("architecture_presets", "Dataflow", dataflow),
                   ("run_presets", "InterfaceBandwidth", bandwidth_mode)) + tuple(extra),
    )


# Every dataflow x bandwidth mode x workload type, on small multi-layer workloads.
MATRIX_CASES = [_variant(dataflow, mode, workload)
                for dataflow in ("ws", "is", "os")
                for mode in ("CALC", "USER")
                for workload in ("conv", "gemm", "depthwise")]

# Row-wise N:M sparsity with ELLPACK-block compression.
SPARSITY = (("run_presets", "InterfaceBandwidth", "USER"),
            ("sparsity", "SparsitySupport", "true"),
            ("sparsity", "OptimizedMapping", "true"))

# Custom on-chip layouts for ifmap and filter (SRAM banks and bank conflicts), with a
# different layout for each layer. One SRAM line holds IfmapSRAMBankBandwidth (16) ifmap
# words or FilterSRAMBankBandwidth (8) filter words, as set in base.cfg.
CUSTOM_LAYOUTS = (("architecture_presets", "Dataflow", "os"),
                  ("run_presets", "InterfaceBandwidth", "USER"),
                  ("layout", "IfmapCustomLayout", "True"),
                  ("layout", "FilterCustomLayout", "True"),
                  # All the operands fit in these SRAMs. They do not fit in the 1 kB of base.cfg.
                  ("architecture_presets", "IfmapSramSzkB", "16"),
                  ("architecture_presets", "FilterSramSzkB", "16"))
SMALL_SRAMS = (("architecture_presets", "IfmapSramSzkB", "1"),
               ("architecture_presets", "FilterSramSzkB", "1"))

FEATURE_CASES = [
    SimCase(name="sparse-ws-USER-conv", config=BASE_CONFIG,
            topology="test/data/conv_sparse.csv", overrides=SPARSITY),
    SimCase(name="sparse-ws-USER-depthwise", config=BASE_CONFIG,
            topology="test/data/conv_depthwise.csv", overrides=SPARSITY),
    SimCase(name="layout-os-USER-conv", config=BASE_CONFIG,
            topology="test/data/conv_layout.csv", layout="test/data/layout_small.csv",
            overrides=CUSTOM_LAYOUTS),
    SimCase(name="layout-os-USER-depthwise", config=BASE_CONFIG,
            topology="test/data/conv_depthwise.csv", layout="test/data/layout_depthwise.csv",
            overrides=CUSTOM_LAYOUTS),
    # An IfmapOffset other than 0 moves all the IFMAP addresses of the layout.
    SimCase(name="layout-ws-USER-conv-small-sram", config=BASE_CONFIG,
            topology="test/data/conv_layout.csv", layout="test/data/layout_small.csv",
            overrides=CUSTOM_LAYOUTS + SMALL_SRAMS + (
                ("architecture_presets", "Dataflow", "ws"),
                ("architecture_presets", "IfmapOffset", "5000"))),
    SimCase(name="layout-is-USER-depthwise-small-sram", config=BASE_CONFIG,
            topology="test/data/conv_depthwise.csv", layout="test/data/layout_depthwise.csv",
            overrides=CUSTOM_LAYOUTS + SMALL_SRAMS + (
                ("architecture_presets", "Dataflow", "is"),)),
    # TPU time model: TIME_REPORT in microseconds instead of cycles.
    _variant("ws", "CALC", "conv", name="tpuv6e-ws-CALC-conv",
             extra=(("run_presets", "TimeLinearModel", "TPUv6e"),)),
]

INVARIANT_CASES = MATRIX_CASES + FEATURE_CASES


def _golden(name, folder, gemm=False):
    return SimCase(name=name, config=f"{folder}/config.cfg", topology=f"{folder}/topology.csv",
                   gemm=gemm, golden_dir=folder)


# Stored outputs that every change is compared against, value by value. Each folder
# holds its inputs (config.cfg, topology.csv) next to the expected outputs.
GOLDEN_CASES = [
    _golden("calc_ws_conv", "test/general/golden_trace_calc"),
    _golden("user_ws_gemm", "test/general/golden_trace_user_ws", gemm=True),
    _golden("user_is_gemm", "test/general/golden_trace_user_is", gemm=True),
    _golden("user_os_gemm", "test/general/golden_trace_user_os", gemm=True),
    _golden("sparsity_ws_conv", "test/sparsity/golden_trace"),
]
