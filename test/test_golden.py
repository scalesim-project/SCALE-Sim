"""
Golden regression: each case in sim_cases.GOLDEN_CASES is compared, file by file and
value by value, with the outputs stored in its golden folder.

Reports must match exactly for whole numbers (cycles, counts) and within a relative
1e-9 for fractions. Traces must match exactly; a failure shows the first row that
differs.

The golden files are the maintainers' reference. A pull request does not change them:
when a change is meant to alter the output, a maintainer reviews the difference and
updates the files with --update-golden (see test/README.md).
"""

import pytest

import sim_harness as harness
from sim_cases import GOLDEN_CASES

HOW_TO_DEBUG = (
    "To inspect the new output, rerun\n"
    "    pytest test/test_golden.py -k {name} --keep-outputs sim-outputs\n"
    "and compare sim-outputs/{name}/outputs/{name}/ with {golden}/.\n"
    "In CI, download the run's failed-outputs artifact instead.\n"
    "Do not change the golden files in your pull request. If your change is meant to change\n"
    "the simulator's output, explain why in the pull request: the maintainers review the\n"
    "difference and update the golden files themselves (see test/README.md).")


def _file_params():
    params = []
    for case in GOLDEN_CASES:
        for rel in harness.output_files(harness.REPO_ROOT / case.golden_dir):
            params.append(pytest.param(case, rel, id=f"{case.name}/{rel}"))
    return params


@pytest.mark.parametrize("case, relpath", _file_params())
def test_output_matches_golden(case, relpath, simulate, update_golden, record_property):
    """One stored output file, compared with the same file from a fresh run."""
    result = simulate(case)
    golden = harness.REPO_ROOT / case.golden_dir / relpath
    new = result.out_dir / relpath
    if update_golden:
        action = harness.update_golden_file(golden, new)
        if action:
            record_property("golden_update", f"{action}: {case.golden_dir}/{relpath}")
        return
    problems = harness.compare_output_file(golden, new)
    if problems:
        body = "\n".join(f"  {line}" for line in problems)
        pytest.fail(f"{relpath} differs from the golden copy in {case.golden_dir}/\n{body}\n\n"
                    + HOW_TO_DEBUG.format(name=case.name, golden=case.golden_dir),
                    pytrace=False)


@pytest.mark.parametrize("case", GOLDEN_CASES, ids=[c.name for c in GOLDEN_CASES])
def test_no_output_without_golden_copy(case, simulate, update_golden, record_property):
    """Every file the run writes has a golden copy (a new report must be added on purpose)."""
    result = simulate(case)
    golden_dir = harness.REPO_ROOT / case.golden_dir
    extra = [rel for rel in harness.output_files(result.out_dir)
             if not (golden_dir / rel).is_file()]
    if update_golden:
        for rel in extra:
            action = harness.update_golden_file(golden_dir / rel, result.out_dir / rel)
            record_property("golden_update", f"{action}: {case.golden_dir}/{rel}")
        return
    if extra:
        pytest.fail(f"The run wrote files that have no golden copy in {case.golden_dir}/: "
                    f"{', '.join(extra)}\n"
                    "If the new file is intended, say so in the pull request: the "
                    "maintainers add its golden copy (see test/README.md).", pytrace=False)
