"""
Shared pytest setup for the SCALE-Sim test suite (see test/README.md).

- Each simulator case runs once per test session and its result is shared by every
  check that uses it (with pytest-xdist, all checks of a case run on the same worker).
- --update-golden (for maintainers) rewrites golden files that differ from the new output.
- --keep-outputs DIR copies the outputs of every case with a failing check into DIR.
- In GitHub Actions, a summary of failures and their reasons is added to the run page.
"""

import html
import os
import platform
import shutil
from pathlib import Path

import pytest

import sim_harness as harness

CASE_WORK_DIRS = pytest.StashKey[dict]()


def pytest_addoption(parser):
    group = parser.getgroup("scalesim", "SCALE-Sim tests")
    group.addoption("--update-golden", action="store_true", default=False,
                    help="For maintainers: rewrite golden files that differ from the new "
                         "output, to accept a reviewed output change. Pull requests from forks "
                         "must not change golden files (see test/README.md).")
    group.addoption("--keep-outputs", metavar="DIR", default=None,
                    help="Copy the inputs and outputs of each case with a failing check into "
                         "DIR, for debugging.")


def pytest_configure(config):
    config.stash[CASE_WORK_DIRS] = {}


def case_of(item):
    """The SimCase a test item runs, if it is parametrized with one."""
    callspec = getattr(item, "callspec", None)
    case = callspec.params.get("case") if callspec else None
    return case if isinstance(case, harness.SimCase) else None


def pytest_collection_modifyitems(config, items):
    # Keep all checks of one case on one xdist worker so the case is simulated once.
    if not config.pluginmanager.hasplugin("xdist"):
        return
    for item in items:
        case = case_of(item)
        if case is not None:
            item.add_marker(pytest.mark.xdist_group(case.name))


@pytest.fixture(scope="session")
def update_golden(request):
    return request.config.getoption("--update-golden")


@pytest.fixture(scope="session")
def simulate(request, tmp_path_factory):
    """simulate(case) -> SimResult, running each case at most once per session."""
    root = tmp_path_factory.mktemp("sim")
    results = {}

    def _simulate(case):
        if case.name not in results:
            request.config.stash[CASE_WORK_DIRS][case.name] = root / case.name
            try:
                results[case.name] = harness.run_case(case, root)
            except harness.SimulationError as exc:
                results[case.name] = exc
        result = results[case.name]
        if isinstance(result, harness.SimulationError):
            pytest.fail(str(result), pytrace=False)
        return result

    return _simulate


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):  # pylint: disable=unused-argument
    outcome = yield
    report = outcome.get_result()
    keep = item.config.getoption("--keep-outputs")
    case = case_of(item)
    if not (keep and case and report.failed):
        return
    source = item.config.stash[CASE_WORK_DIRS].get(case.name)
    target = Path(keep) / case.name
    if source and source.exists() and not target.exists():
        shutil.copytree(source, target)


# ---- GitHub Actions run summary ------------------------------------------------------

def _failure_text(report) -> str:
    longrepr = report.longrepr
    crash = getattr(longrepr, "reprcrash", None)
    text = crash.message if crash is not None else str(longrepr)
    return text.strip()


def pytest_terminal_summary(terminalreporter, exitstatus, config):  # pylint: disable=unused-argument
    if config.getoption("--update-golden") and not hasattr(config, "workerinput"):
        changes = sorted(value for key in ("passed", "failed", "error")
                         for report in terminalreporter.stats.get(key, [])
                         for name, value in getattr(report, "user_properties", [])
                         if name == "golden_update")
        terminalreporter.section("golden files changed by --update-golden")
        for change in changes:
            terminalreporter.write_line(change)
        if not changes:
            terminalreporter.write_line("none: every golden file already matched the output")
    _write_github_summary(terminalreporter, config)


def _write_github_summary(terminalreporter, config):
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path or hasattr(config, "workerinput"):
        return
    stats = terminalreporter.stats
    failures = [r for key in ("failed", "error") for r in stats.get(key, [])
                if getattr(r, "when", "call") in ("setup", "call", "teardown")]
    counts = ", ".join(f"{len(stats[key])} {key}" for key in
                       ("passed", "failed", "error", "skipped", "xfailed", "xpassed")
                       if stats.get(key))
    status = "all checks passed" if not failures else f"{len(failures)} check(s) failed"
    lines = [f"## SCALE-Sim tests on Python {platform.python_version()}: {status}",
             "", counts or "no tests ran", ""]
    if failures:
        lines += ["| Failed check | Reason (first line) |", "| --- | --- |"]
        for report in failures[:60]:
            first_line = _failure_text(report).splitlines()[0] if _failure_text(report) else ""
            lines.append(f"| `{report.nodeid}` | {html.escape(first_line[:200])} |")
        lines += ["", "<details><summary>Full failure messages</summary>", ""]
        for report in failures[:60]:
            message = "\n".join(_failure_text(report).splitlines()[:60])
            lines += [f"**`{report.nodeid}`**", "", "```", message, "```", ""]
        lines += ["</details>", "",
                  "To reproduce a failure locally: `pytest \"<failed check>\"`. "
                  "The outputs of failing cases are attached to this run as an artifact."]
    with open(summary_path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
