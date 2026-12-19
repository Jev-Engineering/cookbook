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

The same suite, guards included, also runs in the manual Windows soak
(``.github/workflows/windows-soak.yml``, ``soak``), killed at its ``timeout-minutes`` (80, 4800 s).
Its reserve, ``WINDOWS_SUITE_SECONDS``, is provisional. As a provisional allowance the manual job
uses the same 4030 s reserve as the CI ``Tests`` job and holds it independently until Windows is
measured. No Windows measurement supports it yet. ``WINDOWS_MEASURED_JOB_SECONDS`` is 1391 s,
historical and from a smaller suite. It is ``Soak run 1``, job 142766718639 of run 46682278680 on
``main`` c85c35b (2026-12-01), and it took 1391 s including setup with pytest itself at 1305 s.
It ended with one failed test, so it ran everything, and the other nine jobs of that run were
cancelled. On 2026-12-19 at ``main`` 26b2e1d, job 155945760173 in run 50540081877 selected 18287
tests and hit the 2400 s job limit (``WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS``), with 92% the last
reported percentage. That is a lower bound on its completion time. The job has no completed
duration. The reserve is above that bound, so no guard may exceed what is left there, 770 s, and
the largest (525) leaves 245 s. Once a complete current Windows result exists, replace both
Windows figures together from it.
``test_every_hang_guard_fits_in_the_windows_soak_job`` in
tests/test_executor_budget.py checks it (``windows_soak_fit_problem``), and
``test_every_job_that_runs_the_suite_has_a_reserve`` fails for a workflow job that runs pytest
without one (``SUITE_JOBS``).
This models one guard firing in a job, with the rest of the suite covered by the reserve. It
does not guarantee that the job survives multiple guarded subprocesses hanging in the same run;
the three users share the kernel start path. The constant checks below do not measure current
suite duration: re-measure when the suite grows.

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
WINDOWS_MEASURED_JOB_SECONDS = 1391  # historical, smaller suite, job 142766718639 (2026-12-01)
WINDOWS_TIMEOUT_LOWER_BOUND_SECONDS = 2400  # job 155945760173 hit this limit at 92%, a lower bound
WINDOWS_SUITE_SECONDS = 4030  # provisional allowance, independent of SUITE_SECONDS

# Every workflow job that runs the suite, by workflow file name, with the reserve that covers it.
SUITE_JOBS = {"ci.yml": CI_TEST_JOB, "windows-soak.yml": WINDOWS_SOAK_JOB}

# What the notebooks the three users run need for their cells, on top of the start-up.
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
    )


def fits_in_the_windows_soak_job(guard: int, job_seconds: int | None = None) -> bool:
    """Whether a hang guard of ``guard`` seconds can fire before the Windows soak job is killed,
    given that the rest of the suite (``WINDOWS_SUITE_SECONDS``) has run in the same job."""
    return windows_soak_fit_problem("", guard, job_seconds) is None


def windows_soak_fit_problem(user: str, guard: int, job_seconds: int | None = None) -> str | None:
    """None if the guard fits the Windows soak job; otherwise the failure message."""
    job = windows_soak_job_seconds() if job_seconds is None else job_seconds
    return _fit_problem(
        user,
        guard,
        job,
        reserve=WINDOWS_SUITE_SECONDS,
        reserve_name="WINDOWS_SUITE_SECONDS",
        where=f"the Windows soak {WINDOWS_SOAK_JOB!r} job's",
        measured="a complete Windows soak job",
        names="WINDOWS_MEASURED_JOB_SECONDS and WINDOWS_SUITE_SECONDS",
        workflow=WINDOWS_SOAK_WORKFLOW,
    )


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
    reserve_name: str = "SUITE_SECONDS",
) -> str | None:
    total = guard + reserve
    if total <= job:
        return None
    budget_path = Path(__file__).resolve().relative_to(REPO).as_posix()
    workflow_path = workflow.relative_to(REPO).as_posix()
    executor_path = EXECUTOR_TOOL.relative_to(REPO).as_posix()
    return (
        f"{user}: hang guard {guard} s + {reserve_name} {reserve} s = "
        f"{total} s exceeds {where} timeout-minutes "
        f"({job} s). Re-measure {measured} and update {names} together "
        f"(and the measurement in the module docstring) in "
        f"{budget_path}, or raise timeout-minutes in {workflow_path}; do not "
        f"shorten the guard below what {executor_path} may legitimately take."
    )


def every_guard(executor) -> dict[str, int]:
    """Every hang guard that follows from ``executor``, by the user it is for."""
    return {
        "tests/test_new_recipe.py": hang_guard(executor, NO_CELLS),
        "tests/test_notebook_ci_netguard.py": hang_guard(executor, NETGUARD_CELLS),
        "tests/test_notebook_ci_fresh.py": hang_guard(executor, TEMPLATE_CELLS),
    }
