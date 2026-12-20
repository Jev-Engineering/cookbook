"""A cell ending with a returned Figure renders a PNG in a plain ipykernel session."""

import atexit
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
import nbformat
import pytest
from nbclient import NotebookClient

from jev_cookbook import style

REPO = Path(__file__).resolve().parent.parent


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_executor():
    tool = REPO / "tools" / "execute_notebook.py"
    return _load_by_path("execute_notebook_for_display_test", tool)


executor = _load_executor()

# How long the probe subprocess below may run before it is a hang: the guard registered for this
# file in tests/executor_budget.py (the template-sized one), loaded by path like the other users.
_BUDGET = _load_by_path(
    "executor_budget_for_display", Path(__file__).with_name("executor_budget.py")
)
EXECUTE_TIMEOUT = _BUDGET.hang_guard(executor, _BUDGET.TEMPLATE_CELLS)
CELL_TIMEOUT = 120  # seconds one cell may run, as given to NotebookClient in _run
THIS_FILE = Path(__file__).resolve().relative_to(REPO).as_posix()

SETUP = "from jev_cookbook.style import apply_style, plot_answer_probabilities\napply_style()"
WITHOUT_SETUP = "from jev_cookbook.style import plot_answer_probabilities"
CHART = 'plot_answer_probabilities({"billing": 0.2, "bug": 0.7, "feature": 0.1})'
HEADER = (
    "from jev_cookbook.style import run_header, show_answer\n"
    'run_header(7, "T", "synthetic", n_examples=3)'
)


@pytest.fixture
def kernel_name(tmp_path, monkeypatch):
    """A kernelspec that runs this session's interpreter, not whichever spec is found first."""
    spec = tmp_path / "kernels" / "jevtest"
    spec.mkdir(parents=True)
    argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    (spec / "kernel.json").write_text(
        json.dumps({"argv": argv, "display_name": "jevtest", "language": "python"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("JUPYTER_PATH", str(tmp_path))
    return "jevtest"


_UNKNOWN = object()


def _hook_of_a_cleared_client(client):
    """The exit hook of ``client`` if its manager has been cleared, otherwise None. Only these two
    optional lookups are guarded: a missing or unreadable attribute (a descriptor that raises)
    reads as "not cleared", so the hook stays armed."""
    try:
        hook = getattr(client, "_cleanup_kernel", None)
        if hook is not None and getattr(client, "km", _UNKNOWN) is None:
            return hook
    except Exception:
        pass
    return None


def _execute(client):
    """Run ``client``. nbclient registers its exit-time cleanup before the kernel starts. When an
    attempt fails after that cleanup already ran and cleared the client's manager, the hook can only
    assert at interpreter exit, so it is dropped, for this client alone. A manager that is still
    present, an unreadable manager or a missing hook leaves every registration as it is. The
    original exception always propagates unchanged."""
    try:
        return client.execute()
    except BaseException:
        hook = _hook_of_a_cleared_client(client)
        if hook is not None:
            atexit.unregister(hook)
        raise


def _run(first_cell, second_cell, kernel_name, tmp_path):
    # Starting the kernel is retried (never a cell) by the executor's own helper, so this file has
    # the executor's budgets and cannot drift from them: under load a kernel can lose a TCP port
    # race or exit before it answers, which nbclient reports as a start-up RuntimeError (#328).
    def attempt():
        nb = nbformat.v4.new_notebook()
        nb.cells = [
            nbformat.v4.new_code_cell(first_cell),
            nbformat.v4.new_code_cell(second_cell),
        ]
        client = NotebookClient(
            nb,
            kernel_name=kernel_name,
            timeout=CELL_TIMEOUT,
            startup_timeout=executor.START_WAIT,
            resources={"metadata": {"path": str(tmp_path)}},
        )
        _execute(client)
        return nb.cells[1].outputs

    return executor.retry_failed_starts(attempt, kernel_name)


@pytest.mark.parametrize("message", sorted(executor.START_ATTEMPTS))
def test_the_kernel_start_budgets_are_the_executors(message, kernel_name, tmp_path, monkeypatch):
    """This file starts its own kernels, so its retries must be the executor's, not a copy: a start
    that fails with each of the executor's two messages is tried exactly as often as the executor
    tries it, and then fails."""
    budget = executor.START_ATTEMPTS[message]
    failure = f"{message} to kernel_info"
    starts = []

    def fail(self, *args, **kwargs):
        starts.append(1)
        raise RuntimeError(failure)

    monkeypatch.setattr(NotebookClient, "execute", fail)
    with pytest.raises(executor.KernelStartError, match=f"{budget} start attempts failed"):
        _run("1", "2", kernel_name, tmp_path)
    assert len(starts) == budget

    starts.clear()

    def fail_all_but_the_last(self, *args, **kwargs):
        starts.append(1)
        if len(starts) < budget:
            raise RuntimeError(failure)

    monkeypatch.setattr(NotebookClient, "execute", fail_all_but_the_last)
    assert _run("1", "2", kernel_name, tmp_path) == []  # no kernel ran, so the cell has no output
    assert len(starts) == budget


# --- a failed kernel start leaves no exit-time cleanup of its own behind ------------------------


class _Client:
    """A stand-in for a client whose attempt fails with ``error``, with the state given."""

    def __init__(self, error, **state):
        self.error = error
        self.__dict__.update(state)

    def execute(self):
        raise self.error

    def _cleanup_kernel(self):
        raise AssertionError("never called: exit hooks are only recorded here")


class _ClientWithoutHook:
    def __init__(self, error, **state):
        self.error = error
        self.__dict__.update(state)

    def execute(self):
        raise self.error


class _ExitHooks:
    """The exit-time registrations of a test, kept apart from the real ones: ``live`` is what is
    still registered, ``dropped`` is every hook ``atexit.unregister`` was asked to remove."""

    def __init__(self):
        self.live = []
        self.dropped = []

    def unregister(self, func):
        self.dropped.append(func)
        self.live[:] = [hook for hook in self.live if hook != func]


@pytest.fixture
def exit_hooks(monkeypatch):
    hooks = _ExitHooks()
    monkeypatch.setattr(atexit, "unregister", hooks.unregister)
    return hooks


def test_a_failed_client_with_a_cleared_manager_drops_only_its_own_exit_hook(exit_hooks):
    error = RuntimeError("Kernel didn't respond to kernel_info")
    other = _Client(RuntimeError("other"), km=executor.AsyncKernelManager())
    failed = _Client(error, km=None)
    exit_hooks.live = [other._cleanup_kernel, failed._cleanup_kernel]
    with pytest.raises(RuntimeError) as raised:
        _execute(failed)
    assert raised.value is error
    assert exit_hooks.dropped == [failed._cleanup_kernel]
    assert exit_hooks.live == [other._cleanup_kernel]


@pytest.mark.parametrize("state", ["live", "missing"])
def test_a_failed_client_that_may_still_own_a_kernel_keeps_its_exit_hook(state, exit_hooks):
    error = RuntimeError("Kernel didn't respond to kernel_info")
    manager = {"km": executor.AsyncKernelManager()} if state == "live" else {}
    failed = _Client(error, **manager)
    exit_hooks.live = [failed._cleanup_kernel]
    with pytest.raises(RuntimeError) as raised:
        _execute(failed)
    assert raised.value is error
    assert exit_hooks.dropped == []
    assert exit_hooks.live == [failed._cleanup_kernel]


def test_a_missing_cleanup_hook_surfaces_the_original_exception(exit_hooks):
    error = RuntimeError("Kernel died before replying to kernel_info")
    bystander = _Client(RuntimeError("other"), km=None)
    exit_hooks.live = [bystander._cleanup_kernel]
    with pytest.raises(RuntimeError) as raised:
        _execute(_ClientWithoutHook(error, km=None))
    assert raised.value is error
    assert exit_hooks.dropped == []
    assert exit_hooks.live == [bystander._cleanup_kernel]


class _ClientWithAnUnreadableManager(_Client):
    @property
    def km(self):
        raise OSError("the manager cannot be read")


class _ClientWithAnUnreadableHook(_ClientWithoutHook):
    @property
    def _cleanup_kernel(self):
        raise ValueError("the hook cannot be read")


@pytest.mark.parametrize(
    "client_class", [_ClientWithAnUnreadableManager, _ClientWithAnUnreadableHook]
)
def test_an_unreadable_attribute_keeps_the_hook_and_the_original_exception(
    client_class, exit_hooks
):
    error = RuntimeError("Kernel died before replying to kernel_info")
    bystander = _Client(RuntimeError("other"), km=None)
    exit_hooks.live = [bystander._cleanup_kernel]
    with pytest.raises(RuntimeError) as raised:
        _execute(client_class(error, km=None))
    assert raised.value is error
    assert exit_hooks.dropped == []
    assert exit_hooks.live == [bystander._cleanup_kernel]


def test_a_client_that_succeeds_drops_nothing(exit_hooks):
    client = _Client(RuntimeError("unused"), km=None)
    client.execute = lambda: "done"
    assert _execute(client) == "done"
    assert exit_hooks.dropped == []


@pytest.mark.parametrize("message", sorted(executor.START_ATTEMPTS))
def test_each_failed_attempt_drops_only_its_own_hook_and_the_budget_is_unchanged(
    message, kernel_name, tmp_path, monkeypatch, exit_hooks
):
    budget = executor.START_ATTEMPTS[message]
    failure = f"{message} to kernel_info"
    other = NotebookClient(nbformat.v4.new_notebook())
    exit_hooks.live = [other._cleanup_kernel]
    clients, errors = [], []

    def fail(self, *args, **kwargs):
        clients.append(self)
        exit_hooks.live.append(self._cleanup_kernel)  # registered before the start
        self.km = None  # the failed start has cleaned up and cleared it
        errors.append(RuntimeError(failure))
        raise errors[-1]

    monkeypatch.setattr(NotebookClient, "execute", fail)
    expected = f"{budget} start attempts failed"
    with pytest.raises(executor.KernelStartError, match=expected) as raised:
        _run("1", "2", kernel_name, tmp_path)
    assert len(clients) == budget
    assert raised.value.__cause__ is errors[-1]
    assert exit_hooks.dropped == [client._cleanup_kernel for client in clients]
    assert exit_hooks.live == [other._cleanup_kernel]


def test_attempts_whose_manager_may_be_live_keep_their_hooks_across_retries(
    kernel_name, tmp_path, monkeypatch, exit_hooks
):
    message = "Kernel died before replying"
    budget = executor.START_ATTEMPTS[message]
    states = ["live", "cleared", "cleared"]
    assert len(states) == budget - 1  # the last attempt of the budget succeeds
    other = NotebookClient(nbformat.v4.new_notebook())
    exit_hooks.live = [other._cleanup_kernel]
    clients = []

    def fail_then_succeed(self, *args, **kwargs):
        if len(clients) == len(states):
            clients.append(self)
            return
        clients.append(self)
        exit_hooks.live.append(self._cleanup_kernel)
        self.km = executor.AsyncKernelManager() if states[len(clients) - 1] == "live" else None
        raise RuntimeError(f"{message} to kernel_info")

    monkeypatch.setattr(NotebookClient, "execute", fail_then_succeed)
    assert _run("1", "2", kernel_name, tmp_path) == []
    assert len(clients) == budget
    assert exit_hooks.dropped == [client._cleanup_kernel for client in clients[1:3]]
    assert exit_hooks.live == [other._cleanup_kernel, clients[0]._cleanup_kernel]


# A disposable interpreter runs the helper against a real kernel launch that is made to fail at
# AsyncKernelClient.wait_for_ready, after nbclient has registered its exit hook and started the
# kernel. The failures are the first readiness waits, one for each message of the plan, and nothing
# else, so the launches are bounded by the executor's own budget. Every other wait is the real one,
# and the probe records which start failure (``executor.start_failure``) each wait that failed had,
# injected or real, so a real "Kernel died before replying" that follows the injected one is counted
# as the retry it is. Registrations are tracked through wrappers that delegate to the real
# ``atexit``. The child reports on stdout and exits normally, so any exit-time error from a leftover
# hook lands on the stderr the parent reads. A kernel is a child process that inherits that stderr,
# and the interrupt that ends a deliberately failed start makes it print a KeyboardInterrupt
# traceback or a weakref diagnostic of its own. As in tests/test_new_recipe.py
# (RUN_APART_FROM_ITS_KERNELS), the kernels therefore get a log file of their own, so the parent's
# stderr is the probe interpreter's alone. The log is kept, read leniently and shown when a check
# fails. It is not asserted on. The launched kernels are recorded too, to check that each one was
# reaped when the probe finished. The probe's own stdout and stderr go to files, not pipes (see
# ``_run_probe``).
PROBE = """
import atexit
import importlib.util
import json
import sys
from pathlib import Path

import jupyter_client.provisioning.local_provisioner as provisioner
from jupyter_client.asynchronous.client import AsyncKernelClient

test_file, kernel_name, work, plan, kernel_log_path = sys.argv[1:6]
plan = json.loads(plan)
kernel_log = open(kernel_log_path, "wb")
launch = provisioner.launch_kernel
launched = []


def launch_with_a_stderr_of_its_own(cmd, **kwargs):
    kwargs["stderr"] = kernel_log
    launched.append(launch(cmd, **kwargs))
    return launched[-1]


provisioner.launch_kernel = launch_with_a_stderr_of_its_own
spec = importlib.util.spec_from_file_location("display_tests_in_the_probe", test_file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

tracked = []
real_register, real_unregister = atexit.register, atexit.unregister


def register(func, *args, **kwargs):
    tracked.append(func)
    return real_register(func, *args, **kwargs)


def unregister(func):
    tracked[:] = [hook for hook in tracked if hook != func]
    return real_unregister(func)


def clients_hooks():
    return [h for h in tracked if isinstance(getattr(h, "__self__", None), module.NotebookClient)]


atexit.register, atexit.unregister = register, unregister

real_wait = AsyncKernelClient.wait_for_ready
hooks_at_wait = []
failed_waits = []


async def lose_the_planned(self, *args, **kwargs):
    hooks_at_wait.append(len(clients_hooks()))
    try:
        if len(hooks_at_wait) <= len(plan):
            raise RuntimeError(plan[len(hooks_at_wait) - 1])
        return await real_wait(self, *args, **kwargs)
    except RuntimeError as error:
        failed_waits.append(module.executor.start_failure(error))
        raise


AsyncKernelClient.wait_for_ready = lose_the_planned

report = {}
try:
    outputs = module._run("a=35", "print(a+7)", kernel_name, Path(work))
    report["text"] = "".join(o.text for o in outputs if o.output_type == "stream")
except module.executor.KernelStartError as error:
    report["error"] = str(error)
    report["cause"] = [type(error.__cause__).__name__, str(error.__cause__)]
report["waits"] = len(hooks_at_wait)
report["hooks_at_wait"] = hooks_at_wait
report["failed_waits"] = failed_waits
report["hooks_left"] = len(clients_hooks())
report["unreaped"] = [n for n, process in enumerate(launched) if process.poll() is None]
kernel_log.close()
print(json.dumps(report))
"""


def _read(path):
    """A diagnostic file as text, with universal newlines and undecodable bytes replaced."""
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def _run_probe(scenario, tmp_path, source, arguments):
    """Run ``source`` as a script in a subprocess guarded by ``EXECUTE_TIMEOUT``, with ``arguments``
    and then the path of the kernels' log. Returns its exit status, stdout, stderr and that log.
    The three are files of their own, not pipes, so that a kernel that outlives the probe cannot
    hold a capture pipe open. ``subprocess.run`` still kills and reaps the probe itself on a
    timeout. Each kernel is left to Jupyter's own parent poller. A timeout is an ``AssertionError``
    that names the scenario and carries everything the probe and its kernels wrote."""
    probe = tmp_path / "probe" / "probe.py"
    probe.parent.mkdir(exist_ok=True)
    probe.write_text(source, encoding="utf-8")
    stdout, stderr = tmp_path / "probe.out", tmp_path / "probe.err"
    kernel_log = tmp_path / "kernels.log"
    env = {**os.environ, "JUPYTER_PATH": str(tmp_path), "PYTHONIOENCODING": "utf-8"}
    timed_out, returncode = None, None
    with stdout.open("wb") as out, stderr.open("wb") as err:
        try:
            returncode = subprocess.run(
                [sys.executable, str(probe), *arguments, str(kernel_log)],
                cwd=probe.parent,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                timeout=EXECUTE_TIMEOUT,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired as error:
            timed_out = error
    output, errors, kernels = _read(stdout), _read(stderr), _read(kernel_log)
    if timed_out is not None:
        raise AssertionError(
            f"{scenario}: the probe did not finish within {EXECUTE_TIMEOUT} s\n"
            f"probe stdout:\n{output}\nprobe stderr:\n{errors}\nkernels' stderr:\n{kernels}"
        ) from timed_out
    return returncode, output, errors, kernels


@pytest.mark.parametrize("scenario", ["retry", "exhaust", "retry-after-a-quick-loss"])
def test_a_failed_kernel_start_leaves_no_exit_time_error(scenario, kernel_name, tmp_path):
    message = "Kernel didn't respond"
    quick = _BUDGET.QUICK_START
    budget = executor.START_ATTEMPTS[message]
    assert budget > 1  # a single failure is followed by a retry
    # The start failures made on purpose, one per readiness wait from the first. The real start that
    # follows the last of them may fail again for real, which the probe records.
    plan = {
        "retry": [message],
        "exhaust": [message] * budget,
        "retry-after-a-quick-loss": [message, quick],
    }[scenario]
    work = tmp_path / "work"
    work.mkdir()
    arguments = [
        str(Path(__file__).resolve()),
        kernel_name,
        str(work),
        json.dumps([f"{kind} to kernel_info" for kind in plan]),
    ]
    returncode, stdout, stderr, kernels = _run_probe(scenario, tmp_path, PROBE, arguments)
    detail = (scenario, returncode, stdout, stderr, "kernels' stderr:", kernels)
    assert returncode == 0, detail
    report = json.loads(stdout.strip().splitlines()[-1])
    failed = report["failed_waits"]
    assert failed[: len(plan)] == plan, detail
    assert None not in failed, detail  # an unclassified failure would not have been retried
    if scenario == "exhaust":
        assert failed == plan, detail  # every wait was injected, so no real wait and no cell
        waits, retries = budget, budget - 1
    else:
        # A real start after the injected failures that fails again is counted as the failure it is.
        # One that uses up its kind's budget is a named failure, not a pass and not a KeyError.
        assert "error" not in report, ("the retry did not start a kernel", report, detail)
        waits, retries = len(failed) + 1, len(failed)
        for kind, kind_budget in executor.START_ATTEMPTS.items():
            assert failed.count(kind) < kind_budget, detail
    # Each readiness wait saw exactly one registered client hook, its own: the failure came after
    # the registration, and an earlier failed client's hook was gone before the next attempt.
    assert report["waits"] == waits, detail
    assert report["hooks_at_wait"] == [1] * waits, detail
    assert report["hooks_left"] == 0, detail
    assert report["unreaped"] == [], detail  # every kernel the probe launched was waited for
    if scenario == "exhaust":
        assert report["cause"] == ["RuntimeError", f"{message} to kernel_info"], detail
        assert f"{budget} start attempts failed" in report["error"], detail
    else:
        assert report["text"] == "42\n", detail
    for text in ("Exception ignored", "AssertionError", "Traceback", "atexit"):
        assert text not in stderr, detail
    assert stderr.count("starting a fresh one") == retries, detail


def _worst_case_seconds():
    """The longest a probe that ends in a started kernel may legitimately run, from the budgets
    themselves. Its first start fails at once, so at most (slow starts - 1) real waits, (quick
    starts - 1) quick losses and two cells follow, after the set-up and with the slack."""
    slow = executor.START_ATTEMPTS[_BUDGET.SLOW_START]
    quick = executor.START_ATTEMPTS[_BUDGET.QUICK_START]
    return (
        _BUDGET.WARM_UP_SECONDS
        + executor.START_WAIT * (slow - 1)
        + _BUDGET.QUICK_START_SECONDS * (quick - 1)
        + 2 * CELL_TIMEOUT
        + _BUDGET.SLACK_SECONDS
    )


def test_the_probe_timeout_is_the_registered_guard_and_fits_both_jobs():
    assert _BUDGET.every_guard(executor)[THIS_FILE] == EXECUTE_TIMEOUT
    assert EXECUTE_TIMEOUT >= _worst_case_seconds()
    assert EXECUTE_TIMEOUT > executor.START_WAIT  # the single wait the probe used to be given
    linux_problem = _BUDGET.fit_problem(THIS_FILE, EXECUTE_TIMEOUT)
    assert _BUDGET.fits_in_the_ci_test_job(EXECUTE_TIMEOUT), linux_problem
    windows_problem = _BUDGET.windows_soak_fit_problem(THIS_FILE, EXECUTE_TIMEOUT)
    assert _BUDGET.fits_in_the_windows_soak_job(EXECUTE_TIMEOUT), windows_problem


# A probe that writes to its stdout, its stderr and the kernels' log and then hangs.
HANGING_PROBE = """
import sys
import time

sys.stdout.write("marker from the probe's stdout\\n")
sys.stdout.flush()
sys.stderr.write("marker from the probe's stderr\\n")
sys.stderr.flush()
with open(sys.argv[-1], "wb") as log:
    log.write(b"marker from the kernels' log \\xff\\n")
time.sleep(60)
"""


def test_a_timed_out_probe_is_a_named_failure_with_what_it_and_its_kernels_wrote(
    tmp_path, monkeypatch
):
    """The real ``subprocess.run`` call of the helper is spied on: it must be given the registered
    guard, which covers the worst case (the earlier 180 s does not). Only to keep this control
    short, the call itself is then made with a few seconds."""
    real_run, given = subprocess.run, []

    def run_briefly(*args, **kwargs):
        given.append(kwargs["timeout"])
        return real_run(*args, **{**kwargs, "timeout": 5})

    monkeypatch.setattr(subprocess, "run", run_briefly)
    with pytest.raises(AssertionError) as raised:
        _run_probe("simulated", tmp_path, HANGING_PROBE, [])
    assert given == [EXECUTE_TIMEOUT]
    assert given[0] >= _worst_case_seconds() > executor.START_WAIT
    assert isinstance(raised.value.__cause__, subprocess.TimeoutExpired)
    message = str(raised.value)
    for text in (
        "simulated",
        f"within {EXECUTE_TIMEOUT} s",
        "marker from the probe's stdout",
        "marker from the probe's stderr",
        "marker from the kernels' log \ufffd",  # the byte that is not UTF-8 is replaced
    ):
        assert text in message


def test_a_returned_figure_renders_a_png_after_apply_style(kernel_name, tmp_path):
    outputs = _run(SETUP, CHART, kernel_name, tmp_path)
    assert [o.output_type for o in outputs] == ["execute_result"]
    assert outputs[0].data["image/png"].startswith("iVBORw0KGgo")  # PNG signature, base64


def test_negative_control_without_apply_style_shows_no_image(kernel_name, tmp_path):
    outputs = _run(WITHOUT_SETUP, CHART, kernel_name, tmp_path)
    assert [set(o.data) for o in outputs] == [{"text/plain"}]


def test_a_cell_ending_with_run_header_has_no_echoed_output(kernel_name, tmp_path):
    outputs = _run(SETUP, HEADER, kernel_name, tmp_path)
    assert [o.output_type for o in outputs] == ["stream"]


def test_apply_style_does_nothing_outside_ipython():
    import IPython

    assert IPython.get_ipython() is None  # a plain pytest process
    with matplotlib.rc_context():
        style.apply_style()


def test_apply_style_registers_one_png_formatter_and_twice_is_harmless(monkeypatch):
    import IPython
    from IPython.core.formatters import DisplayFormatter
    from matplotlib.figure import Figure

    display = DisplayFormatter()
    shell = type("Shell", (), {"display_formatter": display})()
    monkeypatch.setattr(IPython, "get_ipython", lambda: shell)
    assert display.formatters["image/png"].type_printers == {}
    with matplotlib.rc_context():
        style.apply_style()
        style.apply_style()
    assert list(display.formatters["image/png"].type_printers) == [Figure]
    data, _ = display.format(style.plot_answer_probabilities({"a": 0.4, "b": 0.6}))
    assert data["image/png"][:4] == b"\x89PNG"


# --- #232: a figure that is not the cell's result is still shown, exactly once ---------------

PRINT_AFTER = CHART + '\nprint("printed after the chart")'


def _images(outputs):
    return [o for o in outputs if "image/png" in getattr(o, "data", {})]


def test_a_print_after_the_chart_no_longer_drops_the_figure(kernel_name, tmp_path):
    # The recipe 32 instance: the figure vanished because a print followed the plot call.
    outputs = _run(SETUP, PRINT_AFTER, kernel_name, tmp_path)
    assert [o.output_type for o in outputs] == ["stream", "display_data"]
    assert outputs[0].text == "printed after the chart\n"
    assert outputs[1].data["image/png"].startswith("iVBORw0KGgo")


def test_a_chart_that_is_the_cell_result_is_not_shown_twice(kernel_name, tmp_path):
    outputs = _run(SETUP, CHART + "\n" + CHART, kernel_name, tmp_path)
    # two charts: the first shown at the end of the cell, the second as the cell's result
    assert len(_images(outputs)) == 2
    outputs = _run(SETUP, "x = 1\n" + CHART, kernel_name, tmp_path)
    assert len(_images(outputs)) == 1


def test_an_unassigned_chart_survives_garbage_collection_before_the_end_of_the_cell(
    kernel_name, tmp_path
):
    cell = CHART + '\nimport gc\ngc.collect()\nprint("done")'
    outputs = _run(SETUP, cell, kernel_name, tmp_path)
    assert len(_images(outputs)) == 1


def test_an_explicitly_displayed_chart_is_not_shown_again(kernel_name, tmp_path):
    cell = "from IPython.display import display\ndisplay(" + CHART + ')\nprint("done")'
    outputs = _run(SETUP, cell, kernel_name, tmp_path)
    assert [o.output_type for o in outputs] == ["display_data", "stream"]


def test_negative_control_without_apply_style_a_print_after_still_drops_it(kernel_name, tmp_path):
    outputs = _run(WITHOUT_SETUP, PRINT_AFTER, kernel_name, tmp_path)
    assert _images(outputs) == []


def test_a_chart_from_an_earlier_cell_is_not_shown_in_a_later_one(kernel_name, tmp_path):
    outputs = _run(
        SETUP + "\nfig = " + CHART + "\nprint('setup')", "print('next')", kernel_name, tmp_path
    )
    assert [o.output_type for o in outputs] == ["stream"]


def test_registering_twice_installs_one_end_of_cell_hook(monkeypatch):
    import IPython
    from IPython.core.events import EventManager, available_events
    from IPython.core.formatters import DisplayFormatter

    events = EventManager(None, available_events)
    shell = type("Shell", (), {"display_formatter": DisplayFormatter(), "events": events})()
    monkeypatch.setattr(IPython, "get_ipython", lambda: shell)
    monkeypatch.setattr(style, "_DISPLAY_ACTIVE", False)
    with matplotlib.rc_context():
        style.apply_style()
        style.apply_style()
    assert events.callbacks["post_run_cell"].count(style._show_unshown) == 1
    assert events.callbacks["pre_execute"].count(style._forget_unshown) == 1
    assert events.callbacks["post_execute"].count(style._close_result_figure) == 1


# --- the inline backend also displays figures: still exactly one image per figure -------------

PYPLOT_AX = (
    "import matplotlib.pyplot as plt\nfig, ax = plt.subplots()\n"
    'plot_answer_probabilities({"billing": 0.2, "bug": 0.7, "feature": 0.1}, ax=ax)'
)


def test_a_pyplot_figure_drawn_through_ax_is_shown_once_with_a_print(kernel_name, tmp_path):
    # The inline backend displays a pyplot-managed figure itself; the end-of-cell hook must not.
    outputs = _run(SETUP, PYPLOT_AX + '\nprint("done")', kernel_name, tmp_path)
    assert len(_images(outputs)) == 1


def test_a_pyplot_figure_drawn_through_ax_is_shown_once_when_the_cell_ends_with_it(
    kernel_name, tmp_path
):
    outputs = _run(SETUP, PYPLOT_AX + "\nfig", kernel_name, tmp_path)
    assert len(_images(outputs)) == 1


def test_a_chart_that_is_the_cell_result_is_shown_once_after_matplotlib_inline(
    kernel_name, tmp_path
):
    # %matplotlib inline replaces the Figure formatter; the skip must not live only in it.
    outputs = _run(SETUP, "%matplotlib inline\n" + CHART, kernel_name, tmp_path)
    assert [o.output_type for o in outputs] == ["execute_result"]
    outputs = _run(SETUP, "%matplotlib inline\n" + PRINT_AFTER, kernel_name, tmp_path)
    assert len(_images(outputs)) == 1


def test_a_pyplot_figure_with_ax_is_shown_once_after_matplotlib_inline(kernel_name, tmp_path):
    cell = "%matplotlib inline\n" + PYPLOT_AX
    assert len(_images(_run(SETUP, cell + '\nprint("done")', kernel_name, tmp_path))) == 1
    assert len(_images(_run(SETUP, cell + "\nfig", kernel_name, tmp_path))) == 1


def test_a_trailing_semicolon_still_shows_the_chart(kernel_name, tmp_path):
    outputs = _run(SETUP, CHART + ";", kernel_name, tmp_path)
    assert [o.output_type for o in outputs] == ["display_data"]


DISPLAY_CHART = "from IPython.display import display\ndisplay(" + CHART + ")"


def test_display_of_a_chart_is_shown_once_after_matplotlib_inline_in_an_earlier_cell(
    kernel_name, tmp_path
):
    first = SETUP + "\n%matplotlib inline"
    outputs = _run(first, DISPLAY_CHART + '\nprint("done")', kernel_name, tmp_path)
    assert [o.output_type for o in outputs] == ["display_data", "stream"]
    assert len(_images(_run(first, DISPLAY_CHART, kernel_name, tmp_path))) == 1


def test_display_of_a_chart_is_shown_once_after_matplotlib_inline_in_the_same_cell(
    kernel_name, tmp_path
):
    cell = "%matplotlib inline\n" + DISPLAY_CHART
    assert len(_images(_run(SETUP, cell + '\nprint("done")', kernel_name, tmp_path))) == 1
    assert len(_images(_run(SETUP, cell, kernel_name, tmp_path))) == 1
