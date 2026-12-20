"""The CI-fit message of tests/executor_budget.py names the numbers to update (#347)."""

from __future__ import annotations

import ast
import re
from decimal import Decimal
from itertools import combinations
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


# What every place that tells a maintainer what to change must also say, in its own words. This
# file restates the figures as literals and arithmetic on purpose (see "Maintenance" below), so a
# recalibration that stops at the constants and the workflow fails here.
MAINTENANCE_FACTS = ("test_executor_budget.py", "literals", "arithmetic", "silence")


def assert_maintenance_note(text: str, where: str) -> None:
    """``text`` tells a maintainer to update this file's literals and arithmetic too, from the new
    evidence, and not to edit a test only to silence a failure."""
    for fact in MAINTENANCE_FACTS:
        assert fact in text, (where, fact)


def test_the_fit_message_names_the_reserve_and_the_job_timeout_to_update():
    message = executor_budget.fit_problem("tests/x.py", 900, job_seconds=1200)
    assert "tests/x.py" in message
    assert f"SUITE_SECONDS {executor_budget.SUITE_SECONDS} s" in message
    assert "update MEASURED_JOB_SECONDS and SUITE_SECONDS together" in message
    assert f"{900 + executor_budget.SUITE_SECONDS} s exceeds" in message
    assert "(1200 s)" in message
    assert "tests/executor_budget.py" in message and ".github/workflows/ci.yml" in message
    # the Linux instruction stays Linux only
    assert "the literals and arithmetic that tests/test_executor_budget.py checks" in message
    assert "the Linux paragraph of docs/development.md" in message
    assert "WINDOWS" not in message and "windows-soak.yml" not in message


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
    assert "checks/test_executor_budget.py" in message
    assert "tests/executor_budget.py" not in message
    assert ".github/workflows/ci.yml" not in message


# The Linux and Windows budgets are independent, so each is checked against its own constants and
# only in its own part of the docstring. The Windows part starts at this marker, which occurs once.
WINDOWS_SECTION = "also runs in the manual Windows soak"


def split_budget_doc(doc: str) -> tuple[str, str]:
    """The normalized docstring ``doc`` as (Linux part, Windows part), split at the one marker."""
    assert doc.count(WINDOWS_SECTION) == 1
    linux, windows = doc.split(WINDOWS_SECTION)
    return linux, WINDOWS_SECTION + windows


def the_budget_doc_parts() -> tuple[str, str]:
    return split_budget_doc(" ".join(executor_budget.__doc__.split()))


# The slowest of the ten complete Windows jobs that the Windows budget is calibrated on (#328).
SLOWEST_JOB_URL = (
    "https://github.com/Jev-Engineering/cookbook/actions/runs/50594516904/job/156115503451"
)
SLOWEST_JOB_SHA = "9454b17d268016a63983510c8928a5e28b50ac40"
# Other intervals of that job. The prose records them, the budget does not use them, and each one
# has a role of its own, so they are pinned to it and not merely allowed anywhere.
FASTEST_JOB_SECONDS = 2022
STEP_SPAN_SECONDS = 3550
PYTEST_STEP_SECONDS = 3470
PYTEST_REPORT_SECONDS = Decimal("3465.16")
UNCOUNTED_SECONDS = (STEP_SPAN_SECONDS, PYTEST_STEP_SECONDS, PYTEST_REPORT_SECONDS)
NUMBER = r"(\d+(?:\.\d+)?)"
SECONDS = re.compile(NUMBER + r" s\b")

# Each of these makes a correct Windows text wrong when added to it. The step span is the figure
# that was once taken for the job duration, and 4030 is the Linux reserve.
STALE_SENTENCES = (
    "The suite reserve is provisional.",
    "``WINDOWS_MEASURED_JOB_SECONDS`` is 3550 s.",
    "``WINDOWS_MEASURED_JOB_SECONDS`` was 2636 s.",
    "``WINDOWS_SUITE_SECONDS`` is 4030 s.",
    "``WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS`` is 2400 s.",
    "A lower bound of 2400 s applies.",
    "The slowest job took 3550 s from job start to completion.",
    "The suite reserve is 4030 s.",
    "The py3.14 test shards can also use `pytest-xdist` and other flags.",
)


def claim_pattern(template: str) -> re.Pattern[str]:
    """The pattern for a claim template, with each ``{}`` standing for one number."""
    return re.compile(NUMBER.join(re.escape(part) for part in template.split("{}")))


def assert_claims(text: str, claims) -> None:
    """Every claim, a (template, figures) pair, is stated in ``text`` once and with those figures.
    All occurrences of its wording count, so a right figure elsewhere cannot hide a wrong one."""
    for template, values in claims:
        found = [match.groups() for match in claim_pattern(template).finditer(text)]
        assert found == [tuple(str(value) for value in values)], (template, values, found)


def label_figures(text: str, name: str) -> list[str]:
    """Every figure that ``text`` gives for the constant ``name`` ("is", "was" or "=" and then a
    number or None), whatever words follow it."""
    return re.findall(rf"`+{name}`+\s+(?:is|was|are|=|equals)\s+(\d+|None)", text)


def wrong_texts(text: str, claims):
    """``text`` with each figure of each claim moved one down and one up, in place and as a second
    statement beside the right one, and with each pair of different single figures swapped. Every
    one of them states something wrong."""
    for template, values in claims:
        phrase = template.format(*values)
        assert text.count(phrase) == 1, phrase
        for index in range(len(values)):
            for delta in (-1, 1):
                moved = list(values)
                moved[index] += delta
                wrong = template.format(*moved)
                yield text.replace(phrase, wrong)
                yield f"{text} {wrong}"
    singles = [(template, values[0]) for template, values in claims if len(values) == 1]
    for (one, first), (two, second) in combinations(singles, 2):
        if first != second:
            yield (
                text.replace(one.format(first), "\0")
                .replace(two.format(second), two.format(first))
                .replace("\0", one.format(second))
            )


def wrong_label_texts(text: str, labels: dict[str, str]):
    """``text`` with each constant's figure moved, given a second time, repeated or removed."""
    for name, figure in labels.items():
        right = f"``{name}`` is {figure}"
        assert text.count(right) == 1, right
        yield text.replace(right, "")
        yield f"{text} {right}."
        for value in ("2400",) if figure == "None" else (int(figure) - 1, int(figure) + 1):
            yield text.replace(right, f"``{name}`` is {value}")
            yield f"{text} ``{name}`` is {value} s."
            yield f"{text} ``{name}`` was {value} s."


def assert_rejected(check, texts, n) -> None:
    """``check(text, n)`` raises AssertionError for every one of ``texts``."""
    for text in texts:
        with pytest.raises(AssertionError):
            check(text, n)


def with_added(text: str, sentences) -> list[str]:
    """One text for each sentence, ``text`` with that sentence added."""
    return [f"{text} {sentence}" for sentence in sentences]


def replaced(text: str, old: str, new: str) -> str:
    """``text`` with ``old``, which it must contain, replaced by ``new``."""
    assert old in text, old
    return text.replace(old, new)


# Maintenance. Some figures below are typed here and not derived, so that changing a constant, a
# workflow limit or START_WAIT cannot pass by agreeing with itself. They are the literal pairs and
# the largest guard in test_the_budget_figures_are_literals_and_the_windows_bound_is_retired, the
# job limits, the largest guard and the allowance, sum and free-time triples in
# test_each_budget_is_computed_from_the_timeout_of_its_own_job, and the job limit in
# test_the_windows_figures_satisfy_the_budget_contract. After a fresh measurement (a new batch of
# complete Windows jobs, or green Linux test shards), a new reserve, a new timeout-minutes or a
# new largest guard, change the platform's constants and docstring in executor_budget.py, its
# passage in docs/development.md, the workflow comment and these figures together, per platform
# and only from the new evidence. Never edit a figure here only to silence a failure.
def budget_numbers(job: int, reserve: int, measured: int) -> SimpleNamespace:
    """The figures that follow from one platform's job limit, reserve and measurement."""
    largest = max(executor_budget.every_guard(execute_notebook).values())
    return SimpleNamespace(
        job=job,
        reserve=reserve,
        measured=measured,
        largest=largest,
        margin=job - measured - largest,
        variation=reserve - measured,
        percent=round((reserve / measured - 1) * 100),
        allowance=job - reserve,
        total=reserve + largest,
        free=job - reserve - largest,
    )


def windows_numbers() -> SimpleNamespace:
    return budget_numbers(
        executor_budget.windows_soak_job_seconds(),
        executor_budget.WINDOWS_SUITE_SECONDS,
        executor_budget.WINDOWS_MEASURED_JOB_SECONDS,
    )


def linux_numbers() -> SimpleNamespace:
    return budget_numbers(
        executor_budget.ci_test_job_seconds(),
        executor_budget.SUITE_SECONDS,
        executor_budget.MEASURED_JOB_SECONDS,
    )


def windows_labels(n) -> dict[str, str]:
    """The figure each Windows constant has, as the prose writes it."""
    return {
        "WINDOWS_MEASURED_JOB_SECONDS": str(n.measured),
        "WINDOWS_SUITE_SECONDS": str(n.reserve),
        "WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS": "None",
    }


def assert_windows_text(text: str, claims, facts, n, *, module: bool) -> None:
    """The statements of Windows prose, the module's (``module``) or the guide's. Its claims, its
    evidence, each constant's figure (once in the module, never another in the guide), each
    uncounted interval once in the module and nowhere in the guide, no number of seconds that
    nothing here derives, and no provisional label or lower bound."""
    assert_claims(text, claims)
    for fact in facts:
        assert fact in text, fact
    for name, figure in windows_labels(n).items():
        found = label_figures(text, name)
        assert (found == [figure]) if module else set(found) <= {figure}, (name, found)
    uncounted = [str(value) for value in UNCOUNTED_SECONDS] if module else []
    for figure in uncounted:
        assert len(re.findall(rf"(?<![\d.]){re.escape(figure)}(?!\d)", text)) == 1, figure
    derived = {str(value) for name, value in vars(n).items() if name != "percent"}
    unexpected = set(SECONDS.findall(text)) - derived - set(uncounted)
    assert not unexpected, f"figures nothing derives: {sorted(unexpected)}"
    lower = text.lower()
    for stale in ("provisional", "lower bound", "lower-bound", "can also"):
        assert stale not in lower, stale
    assert text.count("LOWER_BOUND") == int(module)


def linux_doc_claims(n):
    return [
        ("plus about {}%, {} s", (n.percent, n.reserve)),
        ("({}, {} s)", (n.job // 60, n.job)),
        ("what is left, {} s", (n.allowance,)),
        ("the largest ({}) leaves {} s", (n.largest, n.free)),
    ]


def windows_doc_claims(n):
    return [
        ("``timeout-minutes`` ({}, {} s)", (n.job // 60, n.job)),
        ("which took {} to {} s", (FASTEST_JOB_SECONDS, n.measured)),
        ("spanned {} s", (STEP_SPAN_SECONDS,)),
        ("spent {} s", (PYTEST_STEP_SECONDS,)),
        ("{} s in pytest itself", (PYTEST_REPORT_SECONDS,)),
        ("With the largest guard ({})", (n.largest,)),
        ("{} - {} - {} = {} s", (n.job, n.measured, n.largest, n.margin)),
        ("{} s, is ordinary variation", (n.variation,)),
        ("The other {} s stay free", (n.free,)),
        ("reserve, {} s, is the allowance", (n.allowance,)),
        ("plus the largest guard ({}) is {} s and leaves {} s", (n.largest, n.total, n.free)),
    ]


# Short labels that both Windows passages state, not whole sentences. The source job link and
# commit are checked with the other references.
SHARED_FACTS = (
    "2026-12-20",
    "windows-latest",
    "Python 3.14.11",
    "ten consecutive complete successful jobs",
    "includes setup, cleanup and reporting",
    "may take longer",
    "need not be equal",
    "155945760173",
    "155945760340",
    "50540081877",
    "40-minute limit",
    "92% and 93%",
    "history and not measurements",
)
DOC_FACTS = (
    *SHARED_FACTS,
    "none of those three is counted",
    "rounding the first up",
    "still accepts an explicit bound",
)


def assert_linux_figures(linux: str, n) -> None:
    assert_claims(linux, linux_doc_claims(n))


def assert_windows_figures(windows: str, n) -> None:
    assert_windows_text(windows, windows_doc_claims(n), DOC_FACTS, n, module=True)


def surface(text: str, check, claims, n) -> SimpleNamespace:
    """One platform's prose, its check, the claims that check makes and the figures it uses."""
    return SimpleNamespace(text=text, check=check, claims=claims, n=n)


def assert_checks_are_exact(linux: SimpleNamespace, windows: SimpleNamespace) -> None:
    """Each text passes its own check and fails it when a figure of its claims is moved down or up,
    repeated beside the right one or swapped with another. The other platform's text does not pass
    it, since each budget is judged by its own constants."""
    for one in (linux, windows):
        one.check(one.text, one.n)
        assert_rejected(one.check, wrong_texts(one.text, one.claims), one.n)
    assert_rejected(linux.check, [windows.text], linux.n)
    assert_rejected(windows.check, [linux.text], windows.n)


def test_the_docstring_figures_are_the_ones_the_numbers_give():
    # every figure the module docstring derives is recomputed here, so changing the reserve, the
    # job timeout or a guard without updating the prose fails
    linux, windows = the_budget_doc_parts()
    assert_linux_figures(linux, linux_numbers())
    assert_windows_figures(windows, windows_numbers())


def test_a_wrong_figure_on_one_platform_fails_that_platforms_check_only():
    """Each budget is checked against its own constants, so a wrong figure on one platform fails
    that platform's check and the right figure written elsewhere does not hide it."""
    linux, windows = the_budget_doc_parts()
    ln, wn = linux_numbers(), windows_numbers()
    assert_checks_are_exact(
        surface(linux, assert_linux_figures, linux_doc_claims(ln), ln),
        surface(windows, assert_windows_figures, windows_doc_claims(wn), wn),
    )


def test_stale_windows_labels_bounds_and_measurements_fail_the_module_check():
    """A renewed provisional label, a stale or repeated measurement, a wrong figure for a named
    constant or a bound sentence in the Windows part fails, and the Linux part does not mask it."""
    _, windows = the_budget_doc_parts()
    n, other = windows_numbers(), linux_numbers()
    assert_windows_figures(windows, n)
    assert_rejected(assert_windows_figures, with_added(windows, STALE_SENTENCES), n)
    assert_rejected(assert_windows_figures, wrong_label_texts(windows, windows_labels(n)), n)
    # the Linux figure given as the Windows one
    linux_figures = [
        replaced(windows, f"``{name}`` is {right}", f"``{name}`` is {wrong}")
        for name, right, wrong in (
            ("WINDOWS_MEASURED_JOB_SECONDS", n.measured, other.measured),
            ("WINDOWS_SUITE_SECONDS", n.reserve, other.reserve),
        )
    ]
    assert_rejected(assert_windows_figures, linux_figures, n)


def test_a_second_stale_measurement_before_the_guard_test_reference_is_rejected():
    """Regression. A second ``WINDOWS_MEASURED_JOB_SECONDS`` statement of 3550 s (the step span)
    inserted before the reference to the fit test left the correct statement in place and passed
    while the figure was allowed elsewhere. A label is checked wherever it appears."""
    _, windows = the_budget_doc_parts()
    n = windows_numbers()
    anchor = "``test_every_hang_guard_fits_in_the_windows_soak_job``"
    assert windows.count(anchor) == 1
    assert STEP_SPAN_SECONDS != n.measured
    stale = [
        replaced(windows, anchor, f"``WINDOWS_MEASURED_JOB_SECONDS`` is {figure} s. {anchor}")
        for figure in (STEP_SPAN_SECONDS, n.measured)
    ]
    assert_rejected(assert_windows_figures, stale, n)


def test_the_step_pytest_and_report_figures_cannot_be_swapped():
    """The step span, the pytest step and the pytest report are three different intervals. Each
    stays with its own role, so moving a figure to another role fails."""
    _, windows = the_budget_doc_parts()
    n = windows_numbers()
    roles = [
        claim
        for claim in windows_doc_claims(n)
        if claim[1] in {(value,) for value in UNCOUNTED_SECONDS}
    ]
    assert len(roles) == 3
    rotated = windows
    for (template, (value,)), (_, (next_value,)) in zip(roles, roles[1:] + roles[:1], strict=True):
        rotated = rotated.replace(template.format(value), template.format(next_value))
    assert rotated != windows
    assert_rejected(assert_windows_figures, [rotated], n)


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


def test_the_windows_fit_message_names_the_windows_reserve_and_constants_to_replace():
    reserve = executor_budget.WINDOWS_SUITE_SECONDS
    message = executor_budget.windows_soak_fit_problem("tests/x.py", 900, job_seconds=1200)
    assert message.startswith(
        f"tests/x.py: hang guard 900 s + WINDOWS_SUITE_SECONDS {reserve} s = {900 + reserve} s "
        "exceeds the Windows soak 'soak' job's timeout-minutes (1200 s). "
    )
    # both the measurement and the reserve are to change, together, and the message says where
    assert (
        "Re-measure a complete Windows soak job and update WINDOWS_MEASURED_JOB_SECONDS and "
        "WINDOWS_SUITE_SECONDS together (and the measurement in the module docstring) in "
        "tests/executor_budget.py, or raise timeout-minutes in "
        ".github/workflows/windows-soak.yml"
    ) in message
    keep = "do not shorten the guard below what tools/execute_notebook.py may legitimately take"
    assert keep in message
    # then the tests, the guide passage and the soak job's comments, which state the same figures
    assert "the literals and arithmetic that tests/test_executor_budget.py checks" in message
    assert (
        "the Windows passage of docs/development.md and the comments of the soak job in "
        ".github/workflows/windows-soak.yml"
    ) in message
    # the retired bound has no instruction left, and the Linux names stay out of it
    for stale in ("LOWER_BOUND", "once measured", "None", "and set"):
        assert stale not in message, stale
    assert ".github/workflows/ci.yml" not in message
    linux = executor_budget.fit_problem("tests/x.py", 900, job_seconds=1200)
    assert "WINDOWS" not in linux


def test_both_fit_messages_tell_a_maintainer_to_update_these_tests_too():
    """Regression. The fit message once ended after naming the constants and the workflow, so a
    maintainer who followed it left the literals and arithmetic of this file failing. Each message
    now says to update them, from the new evidence, and the old text is rejected."""
    problems = (executor_budget.fit_problem, executor_budget.windows_soak_fit_problem)
    for problem in problems:
        message = problem("tests/x.py", 900, job_seconds=1200)
        assert_maintenance_note(message, problem.__name__)
        assert "docs/development.md" in message and "new evidence" in message
        incomplete = message.split(" Then update", 1)[0]
        assert incomplete != message and incomplete.endswith("may legitimately take.")
        with pytest.raises(AssertionError):
            assert_maintenance_note(incomplete, problem.__name__)


# The limit of the workflow before #848, which killed two jobs of run 50540081877 (#328). This is a
# recorded fact about that run, not a copy of any current figure.
TIMED_OUT_JOB_SECONDS = 40 * 60


def assert_no_guard_fits_the_windows_limit(limit: int) -> None:
    """At a job limit of ``limit`` seconds no guard fits next to the reserve, the largest and even
    one of nothing included, and each failure has a message."""
    guards = executor_budget.every_guard(execute_notebook)
    for user, guard in {**guards, "largest": max(guards.values())}.items():
        assert not executor_budget.fits_in_the_windows_soak_job(guard, limit), user
        assert executor_budget.windows_soak_fit_problem(user, guard, limit) is not None
    assert not executor_budget.fits_in_the_windows_soak_job(0, limit)


def test_the_windows_soak_check_fails_at_30_minutes_for_every_guard_including_the_largest():
    """The old negative control. At 30 minutes no guard fits next to the reserve."""
    assert_no_guard_fits_the_windows_limit(30 * 60)


def test_the_windows_soak_check_fails_at_the_40_minutes_that_timed_out():
    """At the limit that killed the jobs even the smallest guard does not fit the reserve, so the
    check is not vacuous."""
    assert executor_budget.windows_soak_job_seconds() > TIMED_OUT_JOB_SECONDS
    assert_no_guard_fits_the_windows_limit(TIMED_OUT_JOB_SECONDS)


def test_the_windows_figures_satisfy_the_budget_contract():
    """The constants and the workflow pass the logic a future measurement will go through, and the
    job limit is exactly as tight as the figures say. The bound is retired, so none is passed."""
    n = windows_numbers()
    assert executor_budget.WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS is None
    figures = {"measured": n.measured, "reserve": n.reserve, "job": n.job, "largest": n.largest}
    assert executor_budget.windows_budget_problem(**figures) is None
    assert (
        executor_budget.windows_budget_problem(
            **figures, lower_bound=executor_budget.WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS
        )
        is None
    )
    # exactly full fits and one second less does not, and the message names what to change
    assert executor_budget.windows_budget_problem(**{**figures, "job": n.total}) is None
    short = executor_budget.windows_budget_problem(**{**figures, "job": n.total - 1})
    assert short is not None and "exceeds" in short
    assert "WINDOWS_MEASURED_JOB_SECONDS and WINDOWS_SUITE_SECONDS" in short
    assert f"{n.total} s exceeds" in short and f"({n.total - 1} s)" in short
    assert_maintenance_note(short, "windows_budget_problem")
    # a reserve that does not exceed the measurement has no margin, one second more has
    no_margin = executor_budget.windows_budget_problem(**{**figures, "reserve": n.measured})
    assert no_margin is not None and "must exceed" in no_margin
    assert executor_budget.windows_budget_problem(**{**figures, "reserve": n.measured + 1}) is None
    # the workflow's own limit, 80 minutes, is what the figures are checked against. It is typed
    # on purpose (see "Maintenance" above), so raising timeout-minutes means editing it here too.
    assert n.job == 80 * 60
    _, windows = the_budget_doc_parts()
    assert_windows_figures(windows, n)


def test_a_new_windows_measurement_above_the_old_limit_passes_and_bad_figures_fail():
    """The helper still takes an explicit bound, exercised here with a synthetic one (the timed-out
    limit, as an example). A measurement above it, a reserve above it and a job sized for it are
    valid. The figures are made up and derived from the measurement, and none is a current one."""
    largest = max(executor_budget.every_guard(execute_notebook).values())
    bound = TIMED_OUT_JOB_SECONDS
    measured = 2700
    reserve = -(-measured * 122 // 100)
    job = ((reserve + largest) // 60 + 1) * 60
    good = {"measured": measured, "reserve": reserve, "job": job, "largest": largest}

    def problem(**changes):
        return executor_budget.windows_budget_problem(**{**good, **changes}, lower_bound=bound)

    assert problem() is None
    assert executor_budget.windows_budget_problem(**good) is None  # bound retired
    assert executor_budget.fits_in_the_windows_soak_job(largest, job, reserve)
    # the job may be exactly full, one second less is a fit failure
    assert problem(job=reserve + largest) is None
    assert "exceeds" in problem(job=reserve + largest - 1)
    assert not executor_budget.fits_in_the_windows_soak_job(largest, job - 600, reserve)
    # a reserve at or below the measurement has no margin, as does a nonpositive figure
    for bad in (measured, measured - 1, 0, -1):
        assert "must exceed" in problem(reserve=bad)
    assert "positive" in problem(measured=0, reserve=reserve)
    # a reserve that covers the measurement but not an explicit bound, which matters only when a
    # bound is given
    low = {"measured": bound - 1000, "reserve": bound}
    assert "must exceed the explicit lower bound" in problem(**low)
    assert "must exceed the explicit lower bound" in problem(**{**low, "reserve": bound - 1})
    assert problem(**{**low, "reserve": bound + 1}) is None
    assert executor_budget.windows_budget_problem(**{**good, **low}) is None
    # the old 40 minute limit fails for the new reserve too
    assert problem(job=TIMED_OUT_JOB_SECONDS) is not None


def the_guide_parts() -> tuple[str, str]:
    """The Windows soak passage of docs/development.md, one line per paragraph, as (the Windows
    statements, the one paragraph that gives the independent Linux arithmetic)."""
    guide = (executor_budget.REPO / "docs" / "development.md").read_text(encoding="utf-8")
    assert guide.count("A fourth workflow") == 1 and guide.count("Dispatch it") == 1
    passage = guide[guide.index("A fourth workflow") : guide.index("Dispatch it")]
    paragraphs = [" ".join(paragraph.split()) for paragraph in passage.split("\n\n")]
    linux = [paragraph for paragraph in paragraphs if paragraph.startswith("The Linux budget")]
    assert len(linux) == 1
    return " ".join(paragraph for paragraph in paragraphs if paragraph not in linux), linux[0]


def windows_guide_claims(n):
    return [
        ("stopped after {} minutes ({} s)", (n.job // 60, n.job)),
        ("It took {} s", (n.measured,)),
        ("the ten took {} to {} s", (FASTEST_JOB_SECONDS, n.measured)),
        ("hang guard is {} s", (n.largest,)),
        ("{} - {} - {} = {} s", (n.job, n.measured, n.largest, n.margin)),
        ("{} s, is ordinary variation", (n.variation,)),
        ("suite reserve is {} s", (n.reserve,)),
        ("reserve leaves {} s", (n.allowance,)),
        ("guard of {} s is {} s, so {} s", (n.largest, n.total, n.free)),
    ]


def linux_guide_claims(n):
    return [
        ("Its {}-minute timeout", (n.job // 60,)),
        ("Its {} s measurement and {} s reserve", (n.measured, n.reserve)),
        ("They leave {} s", (n.allowance,)),
        ("guard of {} s, a sum of {} s that leaves {} s", (n.largest, n.total, n.free)),
    ]


GUIDE_FACTS = (
    *SHARED_FACTS,
    "Run 50594516904 is the one batch of ten",
    f"[job 4]({SLOWEST_JOB_URL})",
    "only duration used",
    "editable mode",
    "with `pytest-xdist` in one `pip` command",
    "`pytest -n logical` with at most four workers on one of two shards",
)
LINUX_GUIDE_FACTS = (
    "applies to each `test` shard",
    "conservative whole-suite estimate",
    "not a current shard timing",
)


def assert_windows_guide(windows: str, n) -> None:
    assert_windows_text(windows, windows_guide_claims(n), GUIDE_FACTS, n, module=False)


def assert_linux_guide(paragraph: str, n) -> None:
    assert_claims(paragraph, linux_guide_claims(n))
    for fact in LINUX_GUIDE_FACTS:
        assert fact in paragraph, fact
    assert "`Tests` job" not in paragraph  # the `Tests` checks are the aggregates
    allowed = {str(getattr(n, name)) for name in ("measured", "reserve", "allowance", "largest")}
    allowed |= {str(n.total), str(n.free)}
    assert set(SECONDS.findall(paragraph)) <= allowed, paragraph


def test_the_development_guide_states_the_windows_figures():
    windows, linux = the_guide_parts()
    assert_windows_guide(windows, windows_numbers())
    assert_linux_guide(linux, linux_numbers())


def test_a_wrong_figure_in_the_guide_fails_that_platforms_check_only():
    """Each budget is checked against its own constants, so a wrong figure on one platform fails
    that platform's check and the right figure written elsewhere does not hide it."""
    windows, linux = the_guide_parts()
    wn, ln = windows_numbers(), linux_numbers()
    assert_checks_are_exact(
        surface(linux, assert_linux_guide, linux_guide_claims(ln), ln),
        surface(windows, assert_windows_guide, windows_guide_claims(wn), wn),
    )


def test_stale_windows_labels_bounds_and_measurements_fail_the_guide_check():
    """The provisional label, the retired bound, an old or diagnostic measurement and the Linux
    reserve as the Windows one are caught in the guide, whatever else the passage says."""
    windows, linux = the_guide_parts()
    n, other = windows_numbers(), linux_numbers()
    assert_windows_guide(windows, n)
    assert_linux_guide(linux, other)
    assert_rejected(assert_windows_guide, with_added(windows, STALE_SENTENCES), n)
    # the Linux figures given as the Windows ones, and the Windows ones as the Linux ones
    linux_figures = [
        replaced(windows, old, new)
        for old, new in (
            (f"It took {n.measured} s", f"It took {other.measured} s"),
            (f"reserve is {n.reserve} s", f"reserve is {other.reserve} s"),
            (f"is {n.total} s, so {n.free} s", f"is {other.total} s, so {other.free} s"),
        )
    ]
    assert_rejected(assert_windows_guide, linux_figures, n)
    windows_figures = [
        replaced(linux, old, new)
        for old, new in (
            (f"Its {other.measured} s", f"Its {n.measured} s"),
            (f"{other.reserve} s reserve", f"{n.reserve} s reserve"),
            ("each `test` shard", "the `Tests` job"),
        )
    ]
    assert_rejected(assert_linux_guide, windows_figures, other)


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


def test_the_budget_figures_are_literals_and_the_windows_bound_is_retired():
    names = (
        *("MEASURED_JOB_SECONDS", "SUITE_SECONDS"),
        *("WINDOWS_MEASURED_JOB_SECONDS", "WINDOWS_SUITE_SECONDS"),
        "WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS",
    )
    source_path = Path(executor_budget.__file__)
    literal = read_constants(source_path, names)
    # each platform's pair is set on its own evidence, whatever the other's is. The pairs are typed
    # on purpose (see "Maintenance" above) and change with a new measurement, from its evidence.
    assert (literal.MEASURED_JOB_SECONDS, literal.SUITE_SECONDS) == (3300, 4030)
    assert (literal.WINDOWS_MEASURED_JOB_SECONDS, literal.WINDOWS_SUITE_SECONDS) == (3553, 3914)
    assert literal.WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS is None
    for name in names:
        assert getattr(executor_budget, name) == getattr(literal, name), name
    assert "provisional" not in source_path.read_text(encoding="utf-8").lower()


def test_the_windows_reserve_follows_the_split_the_prose_describes():
    """The prose says the room left after the measurement and the largest guard is split in two,
    the first half rounded up. A new calibration changes the prose and this check together."""
    n = windows_numbers()
    assert n.variation == -(-n.margin // 2)
    assert n.free == n.margin - n.variation
    assert 0 <= n.variation - n.free <= 1


def test_each_budget_is_computed_from_the_timeout_of_its_own_job():
    assert (executor_budget.CI_TEST_JOB, executor_budget.WINDOWS_SOAK_JOB) == ("test", "soak")
    ci = executor_budget.job_timeout_seconds(executor_budget.CI_WORKFLOW, "test")
    soak = executor_budget.job_timeout_seconds(executor_budget.WINDOWS_SOAK_WORKFLOW, "soak")
    assert executor_budget.ci_test_job_seconds() == ci == 80 * 60
    assert executor_budget.windows_soak_job_seconds() == soak == 80 * 60
    # the limits and figures here are typed on purpose, see "Maintenance" above, and each platform's
    # change is made on its own
    linux, windows = linux_numbers(), windows_numbers()
    assert linux.largest == windows.largest == 525
    assert (linux.allowance, linux.total, linux.free) == (770, 4555, 245)
    assert (windows.margin, windows.allowance, windows.total, windows.free) == (722, 886, 4439, 361)
    # the Linux job is the sharded `test`, so its timeout applies to each shard
    ci_text = executor_budget.CI_WORKFLOW.read_text(encoding="utf-8")
    assert "\n  test:\n    name: Tests shard " in ci_text


def test_the_job_timeouts_are_read_from_the_named_job_and_not_a_neighbour(tmp_path):
    ci = tmp_path / "ci.yml"
    ci.write_text(
        "jobs:\n  plan:\n    timeout-minutes: 5\n  test:\n    timeout-minutes: 80\n"
        "  tests-complete:\n    needs: test\n    timeout-minutes: 7\n",
        encoding="utf-8",
    )
    assert executor_budget.ci_test_job_seconds(ci) == 80 * 60
    assert executor_budget.job_timeout_seconds(ci, "plan") == 5 * 60
    assert executor_budget.job_timeout_seconds(ci, "tests-complete") == 7 * 60
    soak = tmp_path / "windows-soak.yml"
    soak.write_text(
        "jobs:\n  plan:\n    timeout-minutes: 5\n  soak:\n    timeout-minutes: 90\n",
        encoding="utf-8",
    )
    assert executor_budget.windows_soak_job_seconds(soak) == 90 * 60
    with pytest.raises(ValueError, match="no job 'test'"):
        executor_budget.ci_test_job_seconds(soak)
    soak.write_text("jobs:\n  soak:\n    runs-on: windows-latest\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has no timeout-minutes"):
        executor_budget.windows_soak_job_seconds(soak)


def test_changing_one_reserve_leaves_the_other_budget_alone(monkeypatch):
    job = executor_budget.windows_soak_job_seconds()
    linux_reserve = executor_budget.SUITE_SECONDS
    windows_reserve = executor_budget.WINDOWS_SUITE_SECONDS
    guard = 500
    assert executor_budget.fit_problem("tests/x.py", guard, job) is None
    assert executor_budget.windows_soak_fit_problem("tests/x.py", guard, job) is None
    monkeypatch.setattr(executor_budget, "SUITE_SECONDS", job)
    assert executor_budget.fit_problem("tests/x.py", guard, job) is not None
    assert executor_budget.windows_soak_fit_problem("tests/x.py", guard, job) is None
    monkeypatch.setattr(executor_budget, "SUITE_SECONDS", linux_reserve)
    monkeypatch.setattr(executor_budget, "WINDOWS_SUITE_SECONDS", job)
    assert executor_budget.fit_problem("tests/x.py", guard, job) is None
    assert executor_budget.windows_soak_fit_problem("tests/x.py", guard, job) is not None
    monkeypatch.setattr(executor_budget, "WINDOWS_SUITE_SECONDS", windows_reserve)
    # exactly full fits and one second less does not, for each budget by its own reserve
    for fits, reserve in (
        (executor_budget.fits_in_the_ci_test_job, linux_reserve),
        (executor_budget.fits_in_the_windows_soak_job, windows_reserve),
    ):
        assert fits(job - reserve, job)
        assert not fits(job - reserve + 1, job)
        assert not fits(job - reserve, job - 1)


def assert_cross_references(windows_doc: str, windows_guide: str) -> None:
    """The names, paths and links that the Windows prose points at exist and agree."""
    root = executor_budget.REPO
    tests = re.findall(r"``(test_\w+)``", windows_doc)
    assert len(tests) == 3 and all(callable(globals().get(name)) for name in tests), tests
    for name in re.findall(r"``((?:windows_|WINDOWS_)\w+|SUITE_JOBS)``", windows_doc):
        assert hasattr(executor_budget, name), name
    workflow = executor_budget.WINDOWS_SOAK_WORKFLOW.relative_to(root).as_posix()
    assert executor_budget.WINDOWS_SOAK_WORKFLOW.is_file()
    assert f"(``{workflow}``, ``{executor_budget.WINDOWS_SOAK_JOB}``)" in windows_doc
    assert f"(`{workflow}`)" in windows_guide
    for path in ("tests/executor_budget.py", "tests/test_executor_budget.py"):
        assert (root / path).is_file(), path
        assert f"`{path}`" in windows_guide, path
    assert f"({SLOWEST_JOB_URL})" in windows_doc
    assert f"]({SLOWEST_JOB_URL})" in windows_guide
    for text in (windows_doc, windows_guide):
        assert SLOWEST_JOB_SHA in text


def test_the_windows_prose_points_at_things_that_exist_and_agree():
    _, doc = the_budget_doc_parts()
    guide, _ = the_guide_parts()
    assert_cross_references(doc, guide)
    for old, new in (
        ("``windows_budget_problem``", "``windows_budget_issue``"),
        ("``windows_soak_fit_problem``", "``windows_fit_problem``"),
        ("``SUITE_JOBS``", "``WINDOWS_SUITE_JOBS``"),
        ("``test_every_hang_guard_fits_in_the_windows_soak_job``", "``test_renamed``"),
        ("``test_the_windows_figures_satisfy_the_budget_contract``", "``test_renamed``"),
        ("``test_every_job_that_runs_the_suite_has_a_reserve``", "``test_renamed``"),
        ("windows-soak.yml", "windows-soaks.yml"),
        ("``soak``)", "``plan``)"),
        ("156115503451", "156115503452"),
        (SLOWEST_JOB_SHA, SLOWEST_JOB_SHA[:-1] + "1"),
    ):
        with pytest.raises(AssertionError):
            assert_cross_references(replaced(doc, old, new), guide)
    for old, new in (
        ("`tests/test_executor_budget.py`", "`tests/test_executor_budgets.py`"),
        ("`tests/executor_budget.py`", "`tests/executor_budgets.py`"),
        ("windows-soak.yml", "windows-soaks.yml"),
        ("156115503451", "156115503452"),
        (SLOWEST_JOB_SHA, SLOWEST_JOB_SHA[:-1] + "1"),
    ):
        with pytest.raises(AssertionError):
            assert_cross_references(doc, replaced(guide, old, new))


def soak_job_comments() -> str:
    """The comment lines inside the soak job of windows-soak.yml, joined into one line."""
    text = executor_budget.WINDOWS_SOAK_WORKFLOW.read_text(encoding="utf-8")
    soak = executor_budget.WINDOWS_SOAK_JOB
    job = re.search(rf"^  {soak}:\n(.*?)(?=^  \S|\Z)", text, re.DOTALL | re.MULTILINE)
    assert job is not None
    return " ".join(
        line.strip().lstrip("#").strip()
        for line in job.group(1).splitlines()
        if line.lstrip().startswith("#")
    )


def workflow_comment_claims(n):
    return [
        ("Room for the {} s suite reserve (WINDOWS_SUITE_SECONDS)", (n.reserve,)),
        ("ten complete jobs, {} s, plus {} s for variation", (n.measured, n.variation)),
    ]


WORKFLOW_FACTS = (
    "no guarantee",
    "editable install of the dev, ml and live extras",
    "py3.14 `test` shards of ci.yml",
    "Those shards also install pytest-xdist in the same pip command",
    "pytest -n logical with at most four workers on one of two shards",
    "This job runs plain pytest",
)


def assert_workflow_comment(comment: str, n) -> None:
    assert_claims(comment, workflow_comment_claims(n))
    for fact in WORKFLOW_FACTS:
        assert fact in comment, fact
    allowed = {str(value) for value in (n.reserve, n.measured, n.variation)}
    assert set(SECONDS.findall(comment)) <= allowed, comment
    assert "provisional" not in comment.lower()
    assert "the same install" not in comment.lower()
    assert "can also" not in comment.lower()


def test_the_windows_soak_comments_state_the_current_figures_and_the_unchanged_install():
    comment, n = soak_job_comments(), windows_numbers()
    assert_workflow_comment(comment, n)
    assert_rejected(assert_workflow_comment, wrong_texts(comment, workflow_comment_claims(n)), n)
    stale = (*STALE_SENTENCES, "The same install as the py3.14 leg of `Tests`.")
    assert_rejected(assert_workflow_comment, with_added(comment, stale), n)


def test_every_place_that_says_what_to_recalibrate_also_names_these_tests():
    """The module docstring (each platform's part), the development guide (each platform's
    paragraph) and the soak job's comments all say that a recalibration also updates the literals
    and arithmetic of this file, from new evidence. Dropping any of the words fails, and the Linux
    instruction does not name the Windows budget."""
    linux_doc, windows_doc = the_budget_doc_parts()
    windows_guide, linux_guide = the_guide_parts()
    places = {
        "module, Linux part": linux_doc,
        "module, Windows part": windows_doc,
        "guide, Windows passage": windows_guide,
        "guide, Linux paragraph": linux_guide,
        "soak job comments": soak_job_comments(),
    }
    for where, text in places.items():
        assert_maintenance_note(text, where)
        for fact in MAINTENANCE_FACTS:
            with pytest.raises(AssertionError):
                assert_maintenance_note(text.replace(fact, ""), where)
    for text in (linux_doc, linux_guide):
        assert "WINDOWS_" not in text and "windows-soak" not in text
