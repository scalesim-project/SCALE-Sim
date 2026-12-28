"""
Helpers for the SCALE-Sim test suite (see test/README.md).

They build a config in a temporary folder (tracked files are never edited), run the
simulator in-process, read its CSV reports and traces, and compare outputs with
stored golden copies. Every comparison returns plain-text problem descriptions, so
a failing test says exactly what differs instead of only that something differs.
"""

from __future__ import annotations

import configparser
import contextlib
import csv
import dataclasses
import filecmp
import io
import math
import os
import re
import shutil
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

# The simulator always loads a layout file; this is the CLI's default (scalesim/scale.py).
DEFAULT_LAYOUT = "layouts/conv_nets/test.csv"

REPORT_NAMES = (
    "COMPUTE_REPORT.csv",
    "BANDWIDTH_REPORT.csv",
    "DETAILED_ACCESS_REPORT.csv",
    "TIME_REPORT.csv",
)
SPARSE_REPORT_NAME = "SPARSE_REPORT.csv"

# Relative tolerance for non-integer report values (utilization, bandwidth).
# Float noise between Python/NumPy versions is around 1e-15; real changes are far larger.
REL_TOL = 1e-9

# How many differences a failure message lists before summarizing the rest.
MAX_LISTED = 25


# --------------------------------------------------------------------------------------
# Cases and runs
# --------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class SimCase:
    """One simulator run: a config file plus overrides, and a workload."""

    name: str  # test id and output folder name
    config: str  # config file, relative to the repo root
    topology: str  # topology CSV, relative to the repo root
    gemm: bool = False  # topology is in M, N, K format (the CLI's "-i gemm")
    layout: str = DEFAULT_LAYOUT
    overrides: tuple = ()  # ((section, key, value), ...) applied on top of `config`
    golden_dir: str | None = None  # stored golden outputs, relative to the repo root

    def __str__(self):
        return self.name

    def effective_config(self) -> configparser.ConfigParser:
        """The config this case runs with: `config` plus `overrides`, run_name = case name."""
        parser = configparser.ConfigParser()
        if not parser.read(REPO_ROOT / self.config):
            raise FileNotFoundError(f"config file not found: {self.config}")
        for section, key, value in self.overrides:
            if not parser.has_section(section):
                parser.add_section(section)
            parser.set(section, key, str(value))
        parser.set("general", "run_name", self.name)
        return parser

    def setting(self, section: str, key: str, default: str | None = None) -> str | None:
        parser = self.effective_config()
        if parser.has_option(section, key):
            return parser.get(section, key).strip()
        return default

    @property
    def bandwidth_mode(self) -> str:
        return self.setting("run_presets", "InterfaceBandwidth").upper()

    @property
    def sparse(self) -> bool:
        return (self.setting("sparsity", "SparsitySupport", "false") or "").lower() == "true"

    @property
    def custom_layout(self) -> bool:
        return any((self.setting("layout", key, "false") or "").lower() == "true"
                   for key in ("IfmapCustomLayout", "FilterCustomLayout"))

    @property
    def time_model(self) -> str:
        return self.setting("run_presets", "TimeLinearModel", "None")

    @property
    def array_dims(self) -> tuple[int, int]:
        return (int(self.setting("architecture_presets", "ArrayHeight")),
                int(self.setting("architecture_presets", "ArrayWidth")))


class SimulationError(Exception):
    """The simulator crashed, exited early, or did not write its reports."""

    def __init__(self, case: SimCase, reason: str, log: str):
        tail = "\n".join(log.strip().splitlines()[-20:])
        message = f"Simulating case '{case.name}' failed: {reason.rstrip()}"
        if tail:
            message += f"\n--- last lines the simulator printed ---\n{tail}"
        super().__init__(message)


@dataclasses.dataclass
class SimResult:
    """The outputs of one finished run."""

    case: SimCase
    out_dir: Path  # folder with the *_REPORT.csv files and layer*/ traces
    log: str  # everything the simulator printed

    def report(self, name: str) -> "Report":
        return read_report(self.out_dir / name)

    def records(self, name: str) -> list[dict]:
        return self.report(name).records()

    def layer_dirs(self) -> list[Path]:
        return layer_dirs(self.out_dir)


def expected_reports(case: SimCase) -> list[str]:
    return list(REPORT_NAMES) + ([SPARSE_REPORT_NAME] if case.sparse else [])


def run_case(case: SimCase, work_root: Path, save_traces: bool = True,
             jobs: int = 1) -> SimResult:
    """Run `case` in-process; outputs go to work_root/<case name>/."""
    from scalesim.scale_sim import scalesim  # pylint: disable=import-outside-toplevel

    work = Path(work_root) / case.name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    config_path = work / "config.cfg"
    with open(config_path, "w", encoding="utf-8") as handle:
        case.effective_config().write(handle)
    outputs = work / "outputs"

    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            sim = scalesim(save_disk_space=not save_traces,
                           verbose=False,
                           config=str(config_path),
                           topology=str(REPO_ROOT / case.topology),
                           layout=str(REPO_ROOT / case.layout),
                           input_type_gemm=case.gemm,
                           jobs=jobs)
            sim.run_scale(top_path=str(outputs))
    except SystemExit as exc:  # scalesim calls exit() when an input file is missing
        raise SimulationError(case, f"the simulator called exit({exc.code!r})",
                              log.getvalue()) from None
    except Exception as exc:  # pylint: disable=broad-except
        raise SimulationError(case, "".join(traceback.format_exception(exc)),
                              log.getvalue()) from exc

    result = SimResult(case=case, out_dir=outputs / case.name, log=log.getvalue())
    missing = [name for name in expected_reports(case)
               if not (result.out_dir / name).is_file()]
    if missing:
        raise SimulationError(case, f"the run finished but these reports are missing: "
                                    f"{', '.join(missing)}", log.getvalue())
    return result


# --------------------------------------------------------------------------------------
# Reading outputs
# --------------------------------------------------------------------------------------

def parse_value(text: str):
    """'12' -> 12, '1.5' -> 1.5, anything else stays a string."""
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


@dataclasses.dataclass
class Report:
    """A parsed *_REPORT.csv file."""

    path: Path
    header: list[str]
    rows: list[list[str]]  # raw cell text

    @property
    def name(self) -> str:
        return self.path.name

    def records(self) -> list[dict]:
        return [{col: parse_value(cell) for col, cell in zip(self.header, row)}
                for row in self.rows]


def read_report(path) -> Report:
    """Read a SCALE-Sim report CSV (cells are padded with spaces; lines end with a comma)."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as handle:
        lines = [[cell.strip() for cell in row] for row in csv.reader(handle)]
    lines = [row for row in lines if any(row)]
    for row in lines:
        while row and row[-1] == "":
            row.pop()
    if not lines:
        raise ValueError(f"{path} is empty")
    return Report(path=path, header=lines[0], rows=lines[1:])


def layer_dirs(out_dir: Path) -> list[Path]:
    """layer0, layer1, ... in numeric order."""
    dirs = [p for p in Path(out_dir).glob("layer*") if p.is_dir() and p.name[5:].isdigit()]
    return sorted(dirs, key=lambda p: int(p.name[5:]))


def load_trace(path) -> np.ndarray:
    """A trace CSV as a 2-D float array (column 0 is the cycle, -1 marks an empty slot)."""
    try:
        return pd.read_csv(path, header=None, dtype=np.float64).to_numpy()
    except pd.errors.EmptyDataError:
        return np.empty((0, 0))


def is_report(relpath: str) -> bool:
    return "/" not in relpath and relpath.endswith("_REPORT.csv")


def is_trace(relpath: str) -> bool:
    return re.fullmatch(r"layer\d+/[A-Z_]+_TRACE\.csv", relpath) is not None


def output_files(folder) -> list[str]:
    """Report and trace files under `folder`, as sorted paths relative to it.

    Other files in a golden folder (its config.cfg and topology.csv inputs) are ignored.
    """
    folder = Path(folder)
    rels = (p.relative_to(folder).as_posix() for p in folder.rglob("*.csv"))
    return sorted(r for r in rels if is_report(r) or is_trace(r))


# --------------------------------------------------------------------------------------
# Comparing reports
# --------------------------------------------------------------------------------------

def values_match(golden: str, new: str, rel_tol: float = REL_TOL) -> bool:
    """Whole numbers (cycles, counts) must match exactly; fractions within rel_tol."""
    if golden == new:
        return True
    g, n = parse_value(golden), parse_value(new)
    if isinstance(g, str) or isinstance(n, str):
        return False
    if math.isnan(g) or math.isnan(n):
        return math.isnan(g) and math.isnan(n)
    if float(g).is_integer() and float(n).is_integer():
        return float(g) == float(n)
    return math.isclose(g, n, rel_tol=rel_tol, abs_tol=1e-12)


def _change(golden: str, new: str) -> str:
    g, n = parse_value(golden), parse_value(new)
    if isinstance(g, str) or isinstance(n, str):
        return ""
    delta = n - g
    text = f"{delta:+.6g}"
    if g != 0:
        text += f" ({100 * delta / abs(g):+.3g}%)"
    return text


def compare_reports(golden: Report, new: Report, rel_tol: float = REL_TOL) -> list[str]:
    """Differences between two reports, as readable lines (empty when they match)."""
    if golden.header != new.header:
        missing = [c for c in golden.header if c not in new.header]
        extra = [c for c in new.header if c not in golden.header]
        if missing or extra:
            return [f"columns differ: missing {missing}, unexpected {extra}"]
        return ["columns are in a different order:",
                f"  golden: {golden.header}",
                f"  new:    {new.header}"]

    problems = []
    if len(golden.rows) != len(new.rows):
        problems.append(f"golden has {len(golden.rows)} rows (layers), "
                        f"new output has {len(new.rows)}")
    width = len(golden.header)
    diffs = []
    for index, (grow, nrow) in enumerate(zip(golden.rows, new.rows)):
        if len(nrow) != width:
            problems.append(f"row {index} has {len(nrow)} values but there are {width} columns")
            continue
        layer = grow[0] if golden.header[0] == "LayerID" else str(index)
        for column, g, n in zip(golden.header, grow, nrow):
            if not values_match(g, n, rel_tol):
                diffs.append((layer, column, g, n))

    if diffs:
        col_w = max(len("column"), *(len(d[1]) for d in diffs[:MAX_LISTED]))
        val_w = max(len("golden"), *(max(len(d[2]), len(d[3])) for d in diffs[:MAX_LISTED]))
        problems.append(f"{len(diffs)} value(s) differ:")
        problems.append(f"  {'layer':<6} {'column':<{col_w}}  {'golden':>{val_w}}  "
                        f"{'new':>{val_w}}  change")
        for layer, column, g, n in diffs[:MAX_LISTED]:
            problems.append(f"  {layer:<6} {column:<{col_w}}  {g:>{val_w}}  {n:>{val_w}}  "
                            f"{_change(g, n)}")
        if len(diffs) > MAX_LISTED:
            problems.append(f"  ... and {len(diffs) - MAX_LISTED} more")
    return problems


# --------------------------------------------------------------------------------------
# Comparing traces
# --------------------------------------------------------------------------------------

def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _row_preview(row: np.ndarray, focus: int, span: int = 8) -> str:
    """The cycle plus the values around column `focus`."""
    start = max(1, min(focus - 2, row.size - span))
    stop = min(row.size, start + span)
    cells = ", ".join(_fmt(v) for v in row[start:stop])
    more = ", ..." if stop < row.size else ""
    return f"cycle {_fmt(row[0])} | columns {start}-{stop - 1}: {cells}{more}"


def _first_text_difference(golden_path: Path, new_path: Path) -> str:
    with open(golden_path, encoding="utf-8") as g_handle, \
            open(new_path, encoding="utf-8") as n_handle:
        for number, (g_line, n_line) in enumerate(zip(g_handle, n_handle), start=1):
            if g_line != n_line:
                return (f"line {number}: golden {g_line.strip()[:80]!r}, "
                        f"new {n_line.strip()[:80]!r}")
    return "one file has extra trailing text"


def compare_traces(golden_path, new_path) -> list[str]:
    """Differences between two trace CSVs (empty when the files are identical)."""
    golden_path, new_path = Path(golden_path), Path(new_path)
    if filecmp.cmp(golden_path, new_path, shallow=False):
        return []

    golden, new = load_trace(golden_path), load_trace(new_path)
    problems = []
    if golden.shape != new.shape:
        problems.append(f"size: golden {golden.shape[0]:,} rows x {golden.shape[1]} columns, "
                        f"new {new.shape[0]:,} rows x {new.shape[1]} columns")
    rows, cols = min(golden.shape[0], new.shape[0]), min(golden.shape[1], new.shape[1])
    if rows and cols:
        unequal = golden[:rows, :cols] != new[:rows, :cols]
        bad_rows = np.flatnonzero(unequal.any(axis=1))
        if bad_rows.size:
            first = int(bad_rows[0])
            bad_cols = np.flatnonzero(unequal[first])
            shown = ", ".join(str(c) for c in bad_cols[:10])
            if bad_cols.size > 10:
                shown += f", ... ({bad_cols.size} columns)"
            focus = int(bad_cols[0]) if bad_cols[0] > 0 else (int(bad_cols[1])
                                                              if bad_cols.size > 1 else 1)
            where = (" (only the cycle: same addresses, serviced at a different cycle)"
                     if bad_cols.tolist() == [0] else " (column 0 is the cycle)")
            problems.append(f"first difference at row {first:,} (line {first + 1:,} of the "
                            f"file), in column(s) {shown}{where}")
            problems.append(f"  golden: {_row_preview(golden[first], focus)}")
            problems.append(f"  new:    {_row_preview(new[first], focus)}")
            problems.append(f"  {bad_rows.size:,} of the {rows:,} rows present in both files "
                            f"differ")
    if not problems:
        problems.append("same values, but the text differs: "
                        + _first_text_difference(golden_path, new_path))
    return problems


# --------------------------------------------------------------------------------------
# Golden files
# --------------------------------------------------------------------------------------

def compare_output_file(golden_path, new_path) -> list[str]:
    """Compare one output file with its golden copy (report or trace)."""
    golden_path, new_path = Path(golden_path), Path(new_path)
    if not new_path.is_file():
        return [f"the new run did not produce {new_path.name}"]
    if golden_path.name.endswith("_REPORT.csv"):
        return compare_reports(read_report(golden_path), read_report(new_path))
    return compare_traces(golden_path, new_path)


def update_golden_file(golden_path, new_path) -> str | None:
    """Make the golden copy match the new output. Returns what was done, or None."""
    golden_path, new_path = Path(golden_path), Path(new_path)
    if not new_path.is_file():
        if golden_path.is_file():
            golden_path.unlink()
            return "removed (no longer produced)"
        return None
    if golden_path.is_file() and not compare_output_file(golden_path, new_path):
        return None  # equal (reports may differ only by float noise; keep the old file)
    action = "updated" if golden_path.is_file() else "added"
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(new_path, golden_path)
    return action


# --------------------------------------------------------------------------------------
# Topology
# --------------------------------------------------------------------------------------

@dataclasses.dataclass
class Layer:
    """One simulated layer of a topology."""

    name: str
    macs: int


def _ofmap_dim(ifmap: int, filt: int, stride: int) -> int:
    # Same convention as scalesim/topology_utils.py.
    return int(math.ceil((ifmap - filt + stride) / stride))


def topology_layers(case: SimCase) -> list[Layer]:
    """The layers SCALE-Sim simulates for this topology, with their MAC counts.

    Parsed here directly from the CSV (not through scalesim), following the same file
    rules: one header line, values separated by commas, each line ending with a comma,
    and in depth-wise layers (name contains "DP") each filter covers a single channel.
    """
    layers = []
    with open(REPO_ROOT / case.topology, encoding="utf-8") as handle:
        lines = [line.strip() for line in handle]
    for line in lines[1:]:
        if not line:
            continue
        cells = [cell.strip() for cell in line.split(",")[:-1]]
        name = cells[0]
        if case.gemm:
            m, n, k = (int(v) for v in cells[1:4])
            layers.append(Layer(name, m * n * k))
            continue
        ifmap_h, ifmap_w, filt_h, filt_w, channels, filters, stride = (int(v) for v in cells[1:8])
        ofmap_px = _ofmap_dim(ifmap_h, filt_h, stride) * _ofmap_dim(ifmap_w, filt_w, stride)
        # The number of filters of a depth-wise layer is the one per channel, so its MAC
        # count has the same formula
        layers.append(Layer(name, ofmap_px * filt_h * filt_w * channels * filters))
    return layers


def stored_weights(window: int, filters: int, channels: int = 1, ratio=(1, 1),
                   block_size: int | None = None, seed: int = 40) -> set[int]:
    """The weights that sparsity keeps, as their addresses from the start of the filter operand.

    Calculated here from the definition (not through scalesim). A filter has `window` weights.
    In layer-wise sparsity, it keeps the first N of every M weights, with `ratio` = (N, M). In
    row-wise sparsity (with `block_size`), each filter has its own random N, up to half of the
    block. `channels` is for depth-wise layers: the filters of each channel have the same pattern.
    """
    kept, block = [ratio[0]] * filters, ratio[1]
    if block_size:
        random = np.random.RandomState(seed)
        kept, block = [random.randint(1, block_size // 2 + 1) for _ in range(filters)], block_size
    return {(channel * filters + filter_id) * window + weight
            for channel in range(channels) for filter_id in range(filters)
            for weight in range(window) if weight % block < kept[filter_id]}


def _csv_rows(path) -> tuple[str, list[str]]:
    """Header line and non-empty data lines of a topology or layout CSV."""
    with open(REPO_ROOT / path, encoding="utf-8") as handle:
        lines = [line.rstrip("\n") for line in handle]
    return lines[0], [line for line in lines[1:] if line.strip()]


def single_layer_case(case: SimCase, index: int, folder) -> SimCase:
    """`case` reduced to its layer `index`: that topology row and, with a custom layout,
    that layout row. The files are written to `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    changes = {}
    files = [("topology", case.topology)]
    if case.custom_layout:
        files.append(("layout", case.layout))
    for field, source in files:
        header, rows = _csv_rows(source)
        target = folder / f"{field}.csv"
        target.write_text(f"{header}\n{rows[index]}\n", encoding="utf-8")
        changes[field] = str(target)
    return dataclasses.replace(case, **changes)


# --------------------------------------------------------------------------------------
# Optional features
# --------------------------------------------------------------------------------------

def require_feature(feature: str, available: bool, how_to_get_it: str) -> None:
    """Skip a test whose optional prerequisite is missing, unless CI requires the feature.

    SCALESIM_REQUIRED_FEATURES is a comma-separated list (for example "tpu,accelergy"). For
    the features listed there a missing prerequisite is a failure, so a CI job that is meant
    to test a feature cannot pass by skipping it.
    """
    if available:
        return
    import pytest  # pylint: disable=import-outside-toplevel
    required = [f.strip() for f in os.environ.get("SCALESIM_REQUIRED_FEATURES", "").split(",")]
    message = f"the '{feature}' tests need {how_to_get_it}"
    if feature in required:
        pytest.fail(f"SCALESIM_REQUIRED_FEATURES lists '{feature}', but {message}", pytrace=False)
    pytest.skip(message)

