"""The CI-fit message of tests/executor_budget.py names the numbers to update (#347)."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from .module_loader import load_module_at

EXECUTE_NOTEBOOK = Path(__file__).resolve().parent.parent / "tools" / "execute_notebook.py"


def read_constants(path: Path, names: tuple[str, ...]) -> SimpleNamespace:
    """The literal values of the module-level assignments ``names`` in ``path``, read from its
    source without executing it. Raises ``ValueError`` for a name that is not assigned at module
    level or whose value is not a literal; the last module-level assignment of a name wins, as it
    would when the module runs."""
    found: dict[str, object] = {}
    for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id in names:
                try:
                    found[target.id] = ast.literal_eval(value)
                except ValueError as error:
                    raise ValueError(f"{target.id} in {path} is not a literal: {error}") from error
    missing = [name for name in names if name not in found]
    if missing:
        raise ValueError(f"{', '.join(missing)} not assigned at module level in {path}")
    return SimpleNamespace(**found)


# START_WAIT and START_ATTEMPTS are all hang_guard needs; reading them as literals avoids running
# the whole of tools/execute_notebook.py (its imports and module-level setup) for two numbers.
execute_notebook = read_constants(EXECUTE_NOTEBOOK, ("START_WAIT", "START_ATTEMPTS"))
executor_budget = load_module_at(
    Path(__file__).with_name("executor_budget.py"), "executor_budget_for_message"
)


def test_the_fit_message_names_the_reserve_and_the_job_timeout_to_update():
    message = executor_budget.fit_problem("tests/x.py", 900, job_seconds=1200)
    assert "tests/x.py" in message
    assert f"SUITE_SECONDS {executor_budget.SUITE_SECONDS} s" in message
    assert "update MEASURED_JOB_SECONDS and SUITE_SECONDS together" in message
    assert f"{900 + executor_budget.SUITE_SECONDS} s exceeds" in message
    assert "(1200 s)" in message
    assert "tests/executor_budget.py" in message and ".github/workflows/ci.yml" in message


def test_the_reserve_covers_the_recorded_measurement_constant():
    # MEASURED_JOB_SECONDS: the longest whole Tests job, as measured or estimated in the module
    # docstring (#117, #810); a reserve below the measurement would let the largest guard fire
    # after the job is killed.
    measured = executor_budget.MEASURED_JOB_SECONDS
    assert executor_budget.SUITE_SECONDS >= measured
    doc = " ".join(executor_budget.__doc__.split())
    assert f" to {measured} s (``MEASURED_JOB_SECONDS``)" in doc


def test_the_reserve_and_the_largest_guard_fit_the_job_as_read_from_ci_yml():
    job = executor_budget.ci_test_job_seconds()
    largest = max(executor_budget.every_guard(execute_notebook).values())
    assert executor_budget.fits_in_the_ci_test_job(largest, job)
    # both sides of the boundary: a guard that uses exactly what is left fits, one more second not
    room = job - executor_budget.SUITE_SECONDS
    assert executor_budget.fits_in_the_ci_test_job(room, job)
    assert not executor_budget.fits_in_the_ci_test_job(room + 1, job)
    assert executor_budget.fit_problem("tests/x.py", room, job) is None
    assert executor_budget.fit_problem("tests/x.py", room + 1, job) is not None


def test_fit_checks_read_the_job_only_when_no_budget_is_supplied(monkeypatch):
    calls = []

    def job_seconds():
        calls.append(None)
        return executor_budget.SUITE_SECONDS + 10

    monkeypatch.setattr(executor_budget, "ci_test_job_seconds", job_seconds)
    assert executor_budget.fits_in_the_ci_test_job(10)
    assert executor_budget.fit_problem("tests/x.py", 11) is not None
    assert len(calls) == 2
    assert executor_budget.fits_in_the_ci_test_job(10, executor_budget.SUITE_SECONDS + 10)
    assert executor_budget.fit_problem("tests/x.py", 11, executor_budget.SUITE_SECONDS + 10)
    assert len(calls) == 2


def test_the_fit_message_uses_the_current_module_and_workflow_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(executor_budget, "REPO", tmp_path)
    monkeypatch.setattr(executor_budget, "__file__", str(tmp_path / "checks" / "reserve.py"))
    monkeypatch.setattr(executor_budget, "CI_WORKFLOW", tmp_path / "workflows" / "checks.yml")
    monkeypatch.setattr(executor_budget, "EXECUTOR_TOOL", tmp_path / "tools" / "runner.py")
    message = executor_budget.fit_problem("tests/x.py", 900, job_seconds=1200)
    assert "checks/reserve.py" in message
    assert "workflows/checks.yml" in message
    assert "tools/runner.py" in message
    assert "tests/executor_budget.py" not in message
    assert ".github/workflows/ci.yml" not in message


# The Linux and Windows budgets have equal figures, so each is checked only in its own part of the
# docstring. The Windows part starts at this marker, which occurs once.
WINDOWS_SECTION = "also runs in the manual Windows soak"


def split_budget_doc(doc: str) -> tuple[str, str]:
    """The normalized docstring ``doc`` as (Linux part, Windows part), split at the one marker."""
    assert doc.count(WINDOWS_SECTION) == 1
    linux, windows = doc.split(WINDOWS_SECTION)
    return linux, WINDOWS_SECTION + windows


def the_budget_doc_parts() -> tuple[str, str]:
    return split_budget_doc(" ".join(executor_budget.__doc__.split()))


def assert_linux_figures(linux: str) -> None:
    job = executor_budget.ci_test_job_seconds()
    reserve = executor_budget.SUITE_SECONDS
    largest = max(executor_budget.every_guard(execute_notebook).values())
    margin = round((reserve / executor_budget.MEASURED_JOB_SECONDS - 1) * 100)
    assert f"plus about {margin}%, {reserve} s" in linux
    assert f"({job // 60}, {job} s)" in linux
    assert f"what is left, {job - reserve} s" in linux
    assert f"the largest ({largest}) leaves {job - reserve - largest} s" in linux


def assert_windows_figures(windows: str) -> None:
    measured = executor_budget.WINDOWS_MEASURED_JOB_SECONDS
    bound = executor_budget.WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS
    reserve = executor_budget.WINDOWS_SUITE_SECONDS
    job = executor_budget.windows_soak_job_seconds()
    largest = max(executor_budget.every_guard(execute_notebook).values())
    assert f"``timeout-minutes`` ({job // 60}, {job} s). Its reserve" in windows
    assert "``WINDOWS_SUITE_SECONDS``, is provisional" in windows
    assert f"uses the same {reserve} s reserve as the CI ``Tests`` job" in windows
    assert "holds it independently until Windows is measured" in windows
    assert f"``WINDOWS_MEASURED_JOB_SECONDS`` is {measured} s, historical" in windows
    assert "job 142766718639 of run 46682278680" in windows
    assert f"it took {measured} s including setup with pytest itself at 1305 s" in windows
    assert "job 155945760173 in run 50540081877 selected 18287 tests" in windows
    assert f"hit the {bound} s job limit (``WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS``)" in windows
    assert "92% the last reported percentage" in windows
    assert "a lower bound on its completion time" in windows
    assert "The job has no completed duration" in windows
    assert f"what is left there, {job - reserve} s" in windows
    assert f"the largest ({largest}) leaves {job - reserve - largest} s" in windows
    assert "replace both Windows figures together" in windows


def test_the_docstring_figures_are_the_ones_the_numbers_give():
    # every figure the module docstring derives is recomputed here, so changing the reserve, the
    # job timeout or a guard without updating the prose fails
    linux, _ = the_budget_doc_parts()
    assert_linux_figures(linux)


def test_a_wrong_figure_on_one_platform_fails_that_platforms_check_only():
    """The Linux and Windows budgets are equal, so a figure that is right for one must not hide
    one that is wrong for the other. Each side is corrupted alone and the other stays correct."""
    linux, windows = the_budget_doc_parts()
    assert_linux_figures(linux)
    assert_windows_figures(windows)
    job = executor_budget.ci_test_job_seconds()
    windows_job = executor_budget.windows_soak_job_seconds()
    largest = max(executor_budget.every_guard(execute_notebook).values())
    left = job - executor_budget.SUITE_SECONDS - largest
    windows_left = windows_job - executor_budget.WINDOWS_SUITE_SECONDS - largest
    for old, new in (
        (f"({job // 60}, {job} s)", f"({job // 60 + 1}, {job + 60} s)"),
        (
            f"the largest ({largest}) leaves {left} s",
            f"the largest ({largest}) leaves {left + 1} s",
        ),
    ):
        assert old in linux
        with pytest.raises(AssertionError):
            assert_linux_figures(linux.replace(old, new))
        assert_windows_figures(windows)
    for old, new in (
        (
            f"``timeout-minutes`` ({windows_job // 60}, {windows_job} s). Its reserve",
            f"``timeout-minutes`` ({windows_job // 60 + 1}, {windows_job + 60} s). Its reserve",
        ),
        (
            f"the largest ({largest}) leaves {windows_left} s",
            f"the largest ({largest}) leaves {windows_left + 1} s",
        ),
    ):
        assert old in windows
        with pytest.raises(AssertionError):
            assert_windows_figures(windows.replace(old, new))
        assert_linux_figures(linux)


def test_the_budget_docstring_has_one_windows_section_marker():
    doc = " ".join(executor_budget.__doc__.split())
    assert doc.count(WINDOWS_SECTION) == 1
    with pytest.raises(AssertionError):
        split_budget_doc(doc.replace(WINDOWS_SECTION, "something else"))
    with pytest.raises(AssertionError):
        split_budget_doc(doc + " " + WINDOWS_SECTION)


def test_the_constant_reader_refuses_a_missing_or_non_literal_constant(tmp_path):
    source = tmp_path / "tool.py"
    source.write_text("START_WAIT = 180\nSTART_ATTEMPTS = {'a': 2}\n", encoding="utf-8")
    read = read_constants(source, ("START_WAIT", "START_ATTEMPTS"))
    assert (read.START_WAIT, read.START_ATTEMPTS) == (180, {"a": 2})
    source.write_text("START_WAIT = 180\n", encoding="utf-8")
    with pytest.raises(ValueError, match="START_ATTEMPTS not assigned"):
        read_constants(source, ("START_WAIT", "START_ATTEMPTS"))
    source.write_text("def f():\n    START_WAIT = 1\nSTART_ATTEMPTS = {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="START_WAIT not assigned"):
        read_constants(source, ("START_WAIT", "START_ATTEMPTS"))
    source.write_text("START_WAIT = 90 + 90\nSTART_ATTEMPTS = {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="START_WAIT .* is not a literal"):
        read_constants(source, ("START_WAIT", "START_ATTEMPTS"))
    source.write_text("START_WAIT = 1\nSTART_ATTEMPTS = dict(a=2)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="START_ATTEMPTS .* is not a literal"):
        read_constants(source, ("START_WAIT", "START_ATTEMPTS"))


def test_the_constants_read_from_the_tool_are_the_ones_it_runs_with():
    assert execute_notebook.START_WAIT == 180
    assert set(execute_notebook.START_ATTEMPTS) == {
        executor_budget.SLOW_START,
        executor_budget.QUICK_START,
    }


def test_every_hang_guard_fits_in_the_windows_soak_job():
    """#117: the manual Windows soak runs the same suite, guards included, so each guard and the
    Windows reserve must fit its job too, or a hang there kills the job before the guard names it.
    Read from .github/workflows/windows-soak.yml, not copied."""
    job = executor_budget.windows_soak_job_seconds()
    for user, guard in executor_budget.every_guard(execute_notebook).items():
        assert executor_budget.fits_in_the_windows_soak_job(guard, job), (
            executor_budget.windows_soak_fit_problem(user, guard, job)
        )
    # both sides of the boundary
    room = job - executor_budget.WINDOWS_SUITE_SECONDS
    assert executor_budget.fits_in_the_windows_soak_job(room, job)
    assert not executor_budget.fits_in_the_windows_soak_job(room + 1, job)


def test_the_windows_soak_check_fails_at_a_shorter_30_minute_limit():
    """A negative control. At a 30 minute limit, shorter than the 40 minute limit that timed out,
    the largest guard does not fit, so the check is not vacuous."""
    largest = max(executor_budget.every_guard(execute_notebook).values())
    assert not executor_budget.fits_in_the_windows_soak_job(largest, 30 * 60)


def test_the_windows_fit_message_names_the_windows_reserve_and_workflow():
    message = executor_budget.windows_soak_fit_problem("tests/x.py", 900, job_seconds=1200)
    assert "tests/x.py" in message
    assert f"WINDOWS_SUITE_SECONDS {executor_budget.WINDOWS_SUITE_SECONDS} s" in message
    assert "update WINDOWS_MEASURED_JOB_SECONDS and WINDOWS_SUITE_SECONDS together" in message
    assert f"{900 + executor_budget.WINDOWS_SUITE_SECONDS} s exceeds" in message
    assert "Windows soak 'soak' job's" in message and "(1200 s)" in message
    assert ".github/workflows/windows-soak.yml" in message
    assert ".github/workflows/ci.yml" not in message


def test_the_windows_soak_check_fails_at_the_40_minutes_that_timed_out():
    """Job 155945760173 in run 50540081877 (#328) hit its 40 minute job limit. The run went on
    with job 2. At that limit even the smallest guard does not fit the reserve, let alone the
    largest, so the check is not vacuous."""
    guards = executor_budget.every_guard(execute_notebook)
    limit = 40 * 60
    assert limit == executor_budget.WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS
    assert executor_budget.windows_soak_job_seconds() > limit
    for user, guard in guards.items():
        assert not executor_budget.fits_in_the_windows_soak_job(guard, limit), user
        assert executor_budget.windows_soak_fit_problem(user, guard, limit) is not None
    assert not executor_budget.fits_in_the_windows_soak_job(0, limit)


def test_the_windows_reserve_and_job_exceed_the_observed_lower_bound():
    """The timed-out job needed more than its 2400 s limit, a lower bound and not a duration. The
    reserve is a provisional planning amount above it, and the job leaves room for it plus the
    largest guard. Neither is a measurement."""
    bound = executor_budget.WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS
    reserve = executor_budget.WINDOWS_SUITE_SECONDS
    job = executor_budget.windows_soak_job_seconds()
    largest = max(executor_budget.every_guard(execute_notebook).values())
    assert reserve > bound
    assert job > bound
    assert bound + largest < job
    assert reserve + largest <= job
    # the provisional allowance is pinned at 4030 s, 1630 s above the 2400 s lower bound, and the
    # historical measurement of the smaller suite is below that bound
    assert reserve == 4030
    assert executor_budget.WINDOWS_MEASURED_JOB_SECONDS == 1391
    assert executor_budget.WINDOWS_MEASURED_JOB_SECONDS < bound
    assert job == 80 * 60


def test_the_windows_figures_and_the_docstring_agree():
    _, windows = the_budget_doc_parts()
    measured = executor_budget.WINDOWS_MEASURED_JOB_SECONDS
    assert executor_budget.WINDOWS_SUITE_SECONDS >= measured
    assert_windows_figures(windows)


def test_every_job_that_runs_the_suite_has_a_reserve():
    """A workflow job that runs pytest without a reserve here would have no check that its
    timeout leaves room for the hang guards (the gap #117 found in windows-soak.yml)."""
    workflows = executor_budget.CI_WORKFLOW.parent
    runs_pytest = {}
    for workflow in sorted(workflows.glob("*.yml")):
        text = workflow.read_text(encoding="utf-8")
        jobs = text.split("\njobs:\n", 1)[1] if "\njobs:\n" in text else ""
        for match in re.finditer(
            r"^  ([\w-]+):\n(.*?)(?=^  \S|\Z)", jobs, re.DOTALL | re.MULTILINE
        ):
            steps = [
                line for line in match.group(2).splitlines() if not line.lstrip().startswith("#")
            ]
            if re.search(r"(^|[\s|;&(])(python -m )?pytest(\s|$)", "\n".join(steps), re.MULTILINE):
                runs_pytest[workflow.name] = match.group(1)
    assert runs_pytest == executor_budget.SUITE_JOBS
    assert (
        executor_budget.SUITE_JOBS[executor_budget.CI_WORKFLOW.name] == executor_budget.CI_TEST_JOB
    )
    assert (
        executor_budget.SUITE_JOBS[executor_budget.WINDOWS_SOAK_WORKFLOW.name]
        == executor_budget.WINDOWS_SOAK_JOB
    )
