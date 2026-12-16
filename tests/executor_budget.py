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
``timeout-minutes`` (70, 4200 s). ``SUITE_SECONDS`` is the room reserved for everything else in
that job. On 2026-11-24, 40 green ``Tests`` jobs of ``main`` took 609 to 1104 s. By 2026-12-16
the same job had outgrown the 35 minutes it had then: on the 100 latest ``ci.yml`` runs, 2026-12-15
to 2026-12-16, 24 ``Tests`` jobs were killed at that limit before pytest finished, on ``main`` and
on pull requests alike, while the green ones took 779 to 2046 s. The killed jobs set the
measurement, as an estimate. The killed jobs 153611773758 (py3.10) and 153611773444 (py3.14), of
PR #810, took 56 and 59 s from job start to pytest's session header, then 2047 and 1973 s to the
test file ``recipes/61-screenshot-error-state-recognition/tests/test_quantity_words.py`` (the
py3.10 job was killed in recipe 62's tests just after it). Two complete runs (jobs 153639663806,
py3.10, and 153003837876, py3.14) took 1339 and 1340 s to the same file, then 452 and 445 s to
pytest's summary line and about 3 s more. The killed runners were about 1.5 times slower all the
way to that file, so their remaining tests are scaled by the same ratio (691 and 655 s), which
puts those jobs at about 2797 and 2689 s in all. Since then recipe 74 was published: the three
fixture-contract tests (``tests/test_fixture_force_byte_contract.py``,
``tests/test_fixture_provenance_overwrite.py`` and ``tests/test_fixture_overwrite_contract.py``)
took 1346 s of the py3.10 job for the 17 recipes that then held image assets, about 80 s each, and
recipe 74 is the 18th. That gives an estimated whole job of up to 2880 s
(``MEASURED_JOB_SECONDS``). The reserve is that plus about 22%, 3515 s, so no guard here may exceed
what is left, 685 s; the largest (525) leaves 160 s. Runner speed varies a lot (the same suite took
about 1830 s on one runner and an estimated 2800 s on another), and each recipe with image assets adds
to the three fixture-contract tests, so re-measure from green jobs once they run under the longer
limit. When the suite grows past the reserve,
raise ``MEASURED_JOB_SECONDS`` and ``SUITE_SECONDS`` from a new measurement and, if a guard then no
longer fits, the job's ``timeout-minutes``: never shorten a guard below what the tool may
legitimately take.
``test_every_hang_guard_fits_in_the_ci_test_job`` in tests/test_new_recipe.py checks this against
the file, not a copy of the number, and its failure message (``fit_problem``) names both numbers.

The same suite, guards included, also runs in the manual Windows soak
(``.github/workflows/windows-soak.yml``, ``soak``), killed at its ``timeout-minutes`` (40, 2400 s).
Its reserve, ``WINDOWS_SUITE_SECONDS``, comes from the one soak job that has run the whole suite:
run 46682278680 on ``main`` c85c35b (2026-12-01), ``Soak run 1``, job 142766718639, which
took 1391 s (``WINDOWS_MEASURED_JOB_SECONDS``) with pytest itself at 1305 s; it ended with one
failed test, so it ran everything, and the other nine jobs of that run were cancelled. The
reserve is that plus about 22%, 1700 s, so no guard may exceed what is left there, 700 s; the
largest (525) leaves 175 s. One run is a thin measurement: re-measure from a complete soak and
update both numbers together. ``test_every_hang_guard_fits_in_the_windows_soak_job`` in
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
MEASURED_JOB_SECONDS = 2880  # estimated whole job, from the killed jobs measured above (#810)
SUITE_SECONDS = 3515  # MEASURED_JOB_SECONDS 2880 s, plus about 22%

WINDOWS_SOAK_WORKFLOW = REPO / ".github" / "workflows" / "windows-soak.yml"
WINDOWS_SOAK_JOB = "soak"
WINDOWS_MEASURED_JOB_SECONDS = 1391  # the one complete soak job above (142766718639)
WINDOWS_SUITE_SECONDS = 1700  # WINDOWS_MEASURED_JOB_SECONDS 1391 s, plus about 22%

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
