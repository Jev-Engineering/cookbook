"""How long a test may wait for tools/execute_notebook.py in a subprocess (#328, #117).

A test that runs the tool in a subprocess gives ``subprocess.run`` a ``timeout`` so that a hang is
a named test failure, with the tool's output attached, not a stalled suite. That timeout has to be
longer than anything the tool may legitimately do, or a slow start on a busy machine fails the
test with ``TimeoutExpired`` whatever it asserts (the fixed 90, 180 and 240 seconds this replaces
were all shorter than one 180 second start wait), and shorter than the CI job that runs the suite,
or the job is killed first and the failure is not named at all.

The arithmetic, for a run that has nothing wrong with its notebook (seconds):

    font-cache warm-up      30   a cold build takes about one; the tool's own cap, WARM_TIMEOUT
                                 (300), is a hang, not an expectation
    silent kernel          360   START_WAIT (180) x 2 starts, the slow failure
    quick-exit kernels      60   15 x 4 starts; a kernel that exits before replying costs about
                                 2 (measured), so this is generous for the three that can fail
    the cell(s)           0-45   what the notebook itself is given, per user
    slack                   30
    ----------------------------------------------------------------------------------------
    total             480-525

The job running the suite (``.github/workflows/ci.yml``, ``test``) is killed at its
``timeout-minutes`` (80, 4800 s). ``SUITE_SECONDS`` is the room reserved for everything else in
that job. On 2026-11-24, 40 green ``Tests`` jobs of ``main`` took 609 to 1104 s. By 2026-12-16
the same job had outgrown the 35 minutes it had then: of the 100 latest ``ci.yml`` runs at 17:30
UTC that day, from 2026-12-15 on, 24 ``Tests`` jobs had been killed at that limit before pytest
finished (more were killed later in those same runs), on ``main`` and on pull requests alike,
while the green ones took 779 to 2046 s. Under a longer limit, PR #810's green jobs at 88acb60
(2026-12-16, ``main`` 1abeb4e plus this change) took 2882 s (job 153655856795, py3.10; pytest
itself 2840 s) and 1845 s (job 153655857052, py3.14) on the same suite, so runner speed alone
makes a factor of about 1.5. Recipes 82, 99 and 100 were published next. Recipe 82 was measured
in CI: at 1eb0f11 the py3.14 job spent 902 s in the three fixture-contract tests
(``tests/test_fixture_force_byte_contract.py``, ``tests/test_fixture_provenance_overwrite.py``
and ``tests/test_fixture_overwrite_contract.py``) against 869 s without it, and 6 s in its own
tests, about 60 s at the slower runner's speed. Recipes 99 and 100 were timed on a development
machine, where those three tests take about 1.25 times less than on the slow runner (1121 s
against 1401 s): 239 s and 24 s with their own tests, so about 300 and 30 s there. That gives an
estimated whole job, rounded up, of up to 3300 s (``MEASURED_JOB_SECONDS``). The reserve is that
plus about 22%, 4030 s, so no guard here may exceed what is left, 770 s; the largest (525) leaves
245 s. The three fixture-contract tests run over every published recipe, and their share grows
with what each recipe's fixture builder does (on the slow job they took 1401 s in all, recipe
73's own tests 66 s), so re-measure from green jobs as recipes land.
When the suite grows past the reserve,
raise ``MEASURED_JOB_SECONDS`` and ``SUITE_SECONDS`` from a new measurement and, if a guard then no
longer fits, the job's ``timeout-minutes``: never shorten a guard below what the tool may
legitimately take.
``test_every_hang_guard_fits_in_the_ci_test_job`` in tests/test_new_recipe.py checks this against
the file, not a copy of the number, and its failure message (``fit_problem``) names both numbers.
Changing ``MEASURED_JOB_SECONDS``, ``SUITE_SECONDS``, the ``test`` job's ``timeout-minutes`` or the
largest guard (for example through ``START_WAIT``) also means updating the literals and arithmetic
that tests/test_executor_budget.py restates for Linux, and the Linux paragraph of
docs/development.md. Take the figures from a fresh measurement of green jobs and never edit a test
only to silence a failure.

The same suite, guards included, also runs in the manual Windows soak
(``.github/workflows/windows-soak.yml``, ``soak``), killed at its ``timeout-minutes`` (80, 4800 s).
The Windows figures are independent of the Linux ones above, so a change to either does not
require a change to the other and they need not be equal.
``WINDOWS_MEASURED_JOB_SECONDS`` is 3553 s. It is the slowest of ten consecutive complete
successful jobs on ``main`` 9454b17d268016a63983510c8928a5e28b50ac40 (2026-12-20, hosted
``windows-latest``, Python 3.14.11), which took 2022 to 3553 s. The slowest is job 4, job
156115503451 of run 50594516904
(https://github.com/Jev-Engineering/cookbook/actions/runs/50594516904/job/156115503451).
Each duration is the outer time from job start to completion, so it includes setup, cleanup and
reporting. Job 4 also spanned 3550 s from its first to its last step, spent 3470 s in the pytest
step and 3465.16 s in pytest itself, and none of those three is counted. Jobs 155945760173 and
155945760340 of run 50540081877 hit the 40-minute limit on 2026-12-19 at 92% and 93% and never
completed, so they are history and not measurements.
``WINDOWS_SUITE_SECONDS`` is 3914 s. With the largest guard (525), the room left after the
measurement is 4800 - 3553 - 525 = 722 s. The reserve splits it into two equal parts, rounding
the first up if it is odd. The first, 361 s, is ordinary variation between jobs and is added to
the measurement. The other 361 s stay free after the largest guard. This is a choice informed by
ten runs, and a job may take longer.
The job limit minus the reserve, 886 s, is the allowance for one guard. The reserve plus the largest
guard (525) is 4439 s and leaves 361 s of the job. The first figure is what any one guard may use
and the second is what remains once the largest guard has fired.
``WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS`` is None. ``windows_budget_problem`` still accepts an
explicit bound, which its tests exercise with a synthetic one.
When the suite grows past the reserve, take a new batch of complete jobs, change
``WINDOWS_MEASURED_JOB_SECONDS`` and ``WINDOWS_SUITE_SECONDS`` together and raise
``timeout-minutes`` if a guard no longer fits.
A new measurement, reserve, job limit or largest guard (for example through ``START_WAIT``) also
means updating the literals and arithmetic that tests/test_executor_budget.py restates for Windows,
the Windows passage of docs/development.md and the comments of the soak job in the workflow. The
tests restate the figures on purpose, so that no constant, limit or guard changes unnoticed. Take
the new figures from the new evidence and never edit a test only to silence a failure.
``test_every_hang_guard_fits_in_the_windows_soak_job`` in
tests/test_executor_budget.py checks the fit (``windows_soak_fit_problem``),
``test_the_windows_figures_satisfy_the_budget_contract`` checks the figures
(``windows_budget_problem``), and
``test_every_job_that_runs_the_suite_has_a_reserve`` fails for a workflow job that runs pytest
without one (``SUITE_JOBS``).
This models one guard firing in a job, with the rest of the suite covered by the reserve. It
does not guarantee that the job survives several guarded subprocesses hanging in the same run,
since the four users share the kernel start path. The constant checks do not measure the
current suite duration, so re-measure when the suite grows.

This is a plain module (not a test file), loaded by path like the other helpers in tests/.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CI_WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"
EXECUTOR_TOOL = REPO / "tools" / "execute_notebook.py"
CI_TEST_JOB = "test"

SLOW_START = "Kernel didn't respond"
QUICK_START = "Kernel died before replying"

WARM_UP_SECONDS = 30
QUICK_START_SECONDS = 15
SLACK_SECONDS = 30
MEASURED_JOB_SECONDS = 3300  # estimated whole job: the green job above plus recipes 82, 99, 100
SUITE_SECONDS = 4030  # MEASURED_JOB_SECONDS 3300 s, plus about 22%

WINDOWS_SOAK_WORKFLOW = REPO / ".github" / "workflows" / "windows-soak.yml"
WINDOWS_SOAK_JOB = "soak"
# The slowest of ten complete jobs, job 4 (156115503451) at main 9454b17 on 2026-12-20, outer time.
WINDOWS_MEASURED_JOB_SECONDS = 3553
# Retired from sizing. windows_budget_problem still takes an explicit bound, exercised by tests.
WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS: int | None = None
# WINDOWS_MEASURED_JOB_SECONDS plus 361 s of variation, independent of SUITE_SECONDS.
WINDOWS_SUITE_SECONDS = 3914

# Every workflow job that runs the suite, by workflow file name, with the reserve that covers it.
SUITE_JOBS = {"ci.yml": CI_TEST_JOB, "windows-soak.yml": WINDOWS_SOAK_JOB}

# What the notebooks the four users run need for their cells, on top of the start-up.
NO_CELLS = 0  # tests/test_new_recipe.py: a dead kernel, a cell that loops for 3 seconds
NETGUARD_CELLS = 30  # tests/test_notebook_ci_netguard.py: cells that try (and fail) the network
TEMPLATE_CELLS = 45  # tests/test_notebook_ci_fresh.py: the whole template notebook (about 5)


def hang_guard(executor, cell_seconds: int = NO_CELLS) -> int:
    """The ``timeout`` for running ``executor`` (the loaded tools/execute_notebook.py module) in a
    subprocess on a notebook whose cells need up to ``cell_seconds``."""
    silent = executor.START_WAIT * executor.START_ATTEMPTS[SLOW_START]
    quick = QUICK_START_SECONDS * executor.START_ATTEMPTS[QUICK_START]
    return WARM_UP_SECONDS + silent + quick + cell_seconds + SLACK_SECONDS


def job_timeout_seconds(workflow: Path, job_name: str) -> int:
    """``timeout-minutes`` of the job ``job_name`` in ``workflow``, in seconds."""
    text = workflow.read_text(encoding="utf-8")
    job = re.search(
        rf"^  {re.escape(job_name)}:\n(.*?)(?=^  \S|\Z)", text, re.DOTALL | re.MULTILINE
    )
    if job is None:
        raise ValueError(f"no job {job_name!r} in {workflow}")
    minutes = re.search(r"^    timeout-minutes:\s*(\d+)\s*$", job.group(1), re.MULTILINE)
    if minutes is None:
        raise ValueError(f"job {job_name!r} in {workflow} has no timeout-minutes")
    return int(minutes.group(1)) * 60


def ci_test_job_seconds(workflow: Path | None = None) -> int:
    """``timeout-minutes`` of the job that runs the suite, in seconds, read from ci.yml."""
    return job_timeout_seconds(CI_WORKFLOW if workflow is None else workflow, CI_TEST_JOB)


def windows_soak_job_seconds(workflow: Path | None = None) -> int:
    """``timeout-minutes`` of the Windows soak job, in seconds, read from windows-soak.yml."""
    return job_timeout_seconds(
        WINDOWS_SOAK_WORKFLOW if workflow is None else workflow, WINDOWS_SOAK_JOB
    )


def fits_in_the_ci_test_job(guard: int, job_seconds: int | None = None) -> bool:
    """Whether a hang guard of ``guard`` seconds can fire before the job is killed, given that the
    rest of the suite (``SUITE_SECONDS``) has run in the same job."""
    return fit_problem("", guard, job_seconds) is None


def fit_problem(user: str, guard: int, job_seconds: int | None = None) -> str | None:
    """None if the guard fits; otherwise the failure message, naming the numbers to update."""
    job = ci_test_job_seconds() if job_seconds is None else job_seconds
    return _fit_problem(
        user,
        guard,
        job,
        reserve=SUITE_SECONDS,
        where=f"the CI {CI_TEST_JOB!r} job's",
        measured="the Tests job duration",
        names="MEASURED_JOB_SECONDS and SUITE_SECONDS",
        workflow=CI_WORKFLOW,
        stated_in="the Linux paragraph of docs/development.md",
    )


def fits_in_the_windows_soak_job(
    guard: int, job_seconds: int | None = None, reserve: int | None = None
) -> bool:
    """Whether a hang guard of ``guard`` seconds can fire before the Windows soak job is killed,
    given that the rest of the suite (``reserve``, by default ``WINDOWS_SUITE_SECONDS``) has run
    in the same job."""
    return windows_soak_fit_problem("", guard, job_seconds, reserve) is None


def windows_soak_fit_problem(
    user: str, guard: int, job_seconds: int | None = None, reserve: int | None = None
) -> str | None:
    """None if the guard fits the Windows soak job; otherwise the failure message."""
    job = windows_soak_job_seconds() if job_seconds is None else job_seconds
    return _fit_problem(
        user,
        guard,
        job,
        reserve=WINDOWS_SUITE_SECONDS if reserve is None else reserve,
        reserve_name="WINDOWS_SUITE_SECONDS",
        where=f"the Windows soak {WINDOWS_SOAK_JOB!r} job's",
        measured="a complete Windows soak job",
        names="WINDOWS_MEASURED_JOB_SECONDS and WINDOWS_SUITE_SECONDS",
        workflow=WINDOWS_SOAK_WORKFLOW,
        stated_in=(
            "the Windows passage of docs/development.md and the comments of the soak job in "
            f"{WINDOWS_SOAK_WORKFLOW.relative_to(REPO).as_posix()}"
        ),
    )


def windows_budget_problem(
    *, measured: int, reserve: int, job: int, largest: int, lower_bound: int | None = None
) -> str | None:
    """None if the Windows figures are consistent, otherwise the failure message. The reserve must
    exceed the measurement and, if an explicit ``lower_bound`` is given, that bound, and must fit
    the job with ``largest``. The measurement is not compared with the bound."""
    if measured <= 0 or reserve <= measured:
        return (
            f"WINDOWS_SUITE_SECONDS {reserve} s must exceed a positive "
            f"WINDOWS_MEASURED_JOB_SECONDS ({measured} s)."
        )
    if lower_bound is not None and reserve <= lower_bound:
        return (
            f"WINDOWS_SUITE_SECONDS {reserve} s must exceed "
            f"the explicit lower bound ({lower_bound} s)."
        )
    return windows_soak_fit_problem("Windows figures", largest, job, reserve)


def _fit_problem(
    user: str,
    guard: int,
    job: int,
    *,
    reserve: int,
    where: str,
    measured: str,
    names: str,
    workflow: Path,
    stated_in: str,
    reserve_name: str = "SUITE_SECONDS",
) -> str | None:
    total = guard + reserve
    if total <= job:
        return None
    budget_path = Path(__file__).resolve().relative_to(REPO).as_posix()
    tests_path = Path(budget_path).with_name("test_executor_budget.py").as_posix()
    workflow_path = workflow.relative_to(REPO).as_posix()
    executor_path = EXECUTOR_TOOL.relative_to(REPO).as_posix()
    return (
        f"{user}: hang guard {guard} s + {reserve_name} {reserve} s = "
        f"{total} s exceeds {where} timeout-minutes "
        f"({job} s). Re-measure {measured} and update {names} together "
        f"(and the measurement in the module docstring) in "
        f"{budget_path}, or raise timeout-minutes in {workflow_path}; do not "
        f"shorten the guard below what {executor_path} may legitimately take. "
        f"Then update the literals and arithmetic that {tests_path} checks and {stated_in}, "
        f"from the new evidence, and do not edit a test only to silence this failure."
    )


def every_guard(executor) -> dict[str, int]:
    """Every hang guard that follows from ``executor``, by the user it is for."""
    return {
        "tests/test_new_recipe.py": hang_guard(executor, NO_CELLS),
        "tests/test_notebook_ci_netguard.py": hang_guard(executor, NETGUARD_CELLS),
        "tests/test_notebook_ci_fresh.py": hang_guard(executor, TEMPLATE_CELLS),
        # The template-sized guard also fits the two cells of this probe. Its interceptor fails the
        # first start at once, so a successful retry spends at most (slow starts - 1) real waits of
        # START_WAIT, (quick starts - 1) quick losses and two cells of at most 120 s each, which
        # is 30 + 180 + 3 x 15 + 2 x 120 + 30 = 525 s under the figures above. A terminal quick
        # failure or an injected exhaustion runs no cell and waits for no real start.
        "tests/test_style_notebook_display.py": hang_guard(executor, TEMPLATE_CELLS),
    }
