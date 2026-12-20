"""The CI network guard (tools/netguard/sitecustomize.py) and a notebook that tries the network.

Nothing here reaches a network: with the guard on, every non-loopback attempt fails before a packet
is sent, and the one test that needs a reachable address uses loopback.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import nbformat
import pytest

REPO = Path(__file__).resolve().parent.parent
GUARD_DIR = REPO / "tools" / "netguard"
EXECUTE = REPO / "tools" / "execute_notebook.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# How long to wait for the tool before calling it a hang: longer than its permitted starts (a
# silent kernel's 180 seconds on each of 2), shorter than the CI job (tests/executor_budget.py).
_BUDGET = _load("executor_budget_for_netguard", Path(__file__).with_name("executor_budget.py"))
EXECUTE_TIMEOUT = _BUDGET.hang_guard(
    _load("execute_notebook_for_netguard", EXECUTE), _BUDGET.NETGUARD_CELLS
)
# Built from parts so no key-shaped literal is committed.
PLACEHOLDER_KEY = "-".join(["placeholder", "credential", "z" * 10])


def guarded_env(**extra):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(GUARD_DIR)
    env.update(extra)
    return env


def run_python(code, **extra):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=guarded_env(**extra),
        timeout=60,
        check=False,
    )


def test_guard_is_loaded_by_pythonpath_alone():
    result = run_python("import socket, sys; print(socket.socket.connect.__module__)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "sitecustomize"


@pytest.mark.parametrize(
    "attempt",
    [
        "socket.create_connection(('192.0.2.1', 80), timeout=5)",
        "socket.socket().connect(('192.0.2.1', 80))",
        "socket.socket().connect_ex(('192.0.2.1', 80))",
        "socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('192.0.2.1', 53))",
        "socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', 0, ('192.0.2.1', 53))",
        "socket.socket(socket.AF_INET6).connect(('2001:db8::1', 80, 0, 0))",
        "socket.getaddrinfo('api.typesafe.ai', 443)",
        "socket.gethostbyname('api.typesafe.ai')",
        "socket.gethostbyname_ex('api.typesafe.ai')",
        "socket.gethostbyaddr('192.0.2.1')",
        "urllib.request.urlopen('https://api.typesafe.ai/', timeout=5)",
        "urllib.request.urlopen('http://192.0.2.1/', timeout=5)",
    ],
)
def test_outbound_attempts_fail_at_once_with_a_clear_error(attempt):
    code = "import socket, time, urllib.request\n" + _MEASURE.format(attempt=attempt)
    result = run_python(code)
    assert result.returncode == 0, result.stderr
    assert_prompt_refusal(result.stdout)


# The measured path. The CPU timer starts before the monotonic one. On catching the refusal (or on
# unexpected success) the wall interval ends first, before the CPU read, any formatting or any
# printing. The child prints raw wall and CPU seconds, never a URL or a secret.
_MEASURE = textwrap.dedent(
    """\
    cpu_start, start = time.process_time(), time.monotonic()
    try:
        {attempt}
    except OSError as error:
        wall = time.monotonic() - start
        cpu = time.process_time() - cpu_start
        print("blocked", type(error).__name__, "network access is blocked" in str(error))
    else:
        wall = time.monotonic() - start
        cpu = time.process_time() - cpu_start
        print("REACHED")
    print("seconds", repr(wall), repr(cpu))
    """
)


def _parse(stdout):
    first, second = stdout.splitlines()
    _, wall, cpu = second.split()
    return first, float(wall), float(cpu)


def raw_intervals(stdout):
    _, wall, cpu = _parse(stdout)
    return wall, cpu


def assert_prompt_refusal(stdout):
    first, wall, cpu = _parse(stdout)
    assert first.startswith("blocked"), stdout
    # urllib wraps the OSError in a URLError whose text names the guard.
    # The other attempts raise the guard's own error.
    assert first.endswith("True"), stdout
    # The limit is the rounded wall time. CPU time is a diagnostic only and never decides.
    assert round(wall, 1) < 3, (
        f"the refusal must be immediate, not a timeout. Raw intervals were wall {wall!r} s "
        f"and cpu {cpu!r} s"
    )


class _FakeClock:
    """In-memory stand-in for the time module. Time moves only when a simulated step says so."""

    def __init__(self):
        self.wall = 0.0
        self.cpu = 0.0

    def monotonic(self):
        return self.wall

    def process_time(self):
        return self.cpu


def _simulated_stdout(refusal_wall, refusal_cpu=0.0, format_wall=0.0, print_wall=0.0, refuses=True):
    clock = _FakeClock()
    lines = []

    class Refused(OSError):
        def __str__(self):
            clock.wall += format_wall
            return "network access is blocked"

    def attempt():
        clock.wall += refusal_wall
        clock.cpu += refusal_cpu
        if refuses:
            raise Refused()

    def fake_print(*args):
        clock.wall += print_wall
        lines.append(" ".join(str(arg) for arg in args))

    namespace = {"time": clock, "attempt": attempt, "print": fake_print}
    exec(compile(_MEASURE.format(attempt="attempt()"), "<measure>", "exec"), namespace)
    return "\n".join(lines)


@pytest.mark.parametrize(
    ("format_wall", "print_wall"), [(5.0, 0.0), (0.0, 5.0)], ids=["formatting", "printing"]
)
def test_slow_formatting_or_printing_alone_cannot_fail_a_prompt_refusal(format_wall, print_wall):
    # Either overhead on its own is far over the limit, so leaking into the timer would fail.
    stdout = _simulated_stdout(0.01, 0.01, format_wall, print_wall)
    assert raw_intervals(stdout) == (0.01, 0.01)
    assert_prompt_refusal(stdout)


@pytest.mark.parametrize("refusal_wall", [2.96, 3.0, 30.0])
def test_a_delayed_refusal_fails_even_with_negligible_cpu_use(refusal_wall):
    stdout = _simulated_stdout(refusal_wall, refusal_cpu=0.01)
    assert raw_intervals(stdout) == (refusal_wall, 0.01)
    expected = f"wall {refusal_wall!r} s and cpu 0.01 s"
    with pytest.raises(AssertionError, match=re.escape(expected)):
        assert_prompt_refusal(stdout)


def test_the_limit_is_the_rounded_wall_time():
    assert_prompt_refusal(_simulated_stdout(2.94))


def test_an_extra_output_line_is_rejected():
    with pytest.raises(ValueError):
        assert_prompt_refusal(_simulated_stdout(0.01) + "\nextra diagnostic")


def test_unexpected_success_still_fails():
    with pytest.raises(AssertionError):
        assert_prompt_refusal(_simulated_stdout(0.0, refuses=False))


def test_loopback_and_unix_sockets_still_work():
    code = """
        import socket
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        client = socket.create_connection(server.getsockname(), timeout=5)
        peer, _ = server.accept()
        client.sendall(b"ping")
        print(peer.recv(4).decode(), socket.gethostbyname("localhost"))
        print(socket.getaddrinfo("127.0.0.1", 80)[0][0].name)
    """
    result = run_python(code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[0] == "ping"


def test_loopback_predicate():
    # Read the pure helper without installing the guard into this test process: run the source
    # up to the final install() call.
    source = (GUARD_DIR / "sitecustomize.py").read_text(encoding="utf-8")
    namespace = {"__name__": "guard_helpers"}
    exec(compile(source.rsplit("\ninstall()", 1)[0], str(GUARD_DIR), "exec"), namespace)
    is_loopback = namespace["_is_loopback"]
    for host in ("127.0.0.1", "127.9.9.9", "::1", "localhost", "LOCALHOST", None, "", b"127.0.0.1"):
        assert is_loopback(host), host
    for host in ("192.0.2.1", "8.8.8.8", "2001:db8::1", "api.typesafe.ai", "0.0.0.0", 7):
        assert not is_loopback(host), host


def make_recipe(tmp_path, *cells):
    folder = tmp_path / "recipe"
    folder.mkdir()
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(textwrap.dedent(c)) for c in cells]
    nbformat.write(nb, folder / "notebook.ipynb")
    return folder


def execute(folder, env):
    return subprocess.run(
        [sys.executable, str(EXECUTE), str(folder)],
        capture_output=True,
        text=True,
        env=env,
        timeout=EXECUTE_TIMEOUT,
        check=False,
    )


def test_notebook_that_calls_the_typesafe_api_fails_with_the_guard(tmp_path):
    folder = make_recipe(
        tmp_path,
        "import urllib.request",
        "urllib.request.urlopen('https://api.typesafe.ai/v1/system-one', timeout=5)",
    )
    before = (folder / "notebook.ipynb").read_bytes()
    result = execute(folder, guarded_env())
    assert result.returncode == 1, result.stdout + result.stderr
    assert "network access is blocked" in result.stderr
    assert (folder / "notebook.ipynb").read_bytes() == before


def test_notebook_that_clears_the_live_switch_still_cannot_reach_out(tmp_path):
    # The executor strips JEV_COOKBOOK_* and TYPESAFE_* from the kernel, so a cell that sets them
    # itself is the only way to ask for the live path; the guard must still hold.
    folder = make_recipe(
        tmp_path,
        "import os, socket",
        f"""
        os.environ["JEV_COOKBOOK_LIVE"] = "1"
        os.environ["TYPESAFE_API_KEY"] = "{PLACEHOLDER_KEY}"
        os.environ["TYPESAFE_BASE_URL"] = "https://api.typesafe.ai"
        socket.create_connection(("api.typesafe.ai", 443), timeout=5)
        """,
    )
    result = execute(folder, guarded_env(JEV_COOKBOOK_LIVE="1", TYPESAFE_API_KEY=PLACEHOLDER_KEY))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "network access is blocked" in result.stderr


def test_offline_notebook_runs_clean_under_the_guard(tmp_path):
    folder = make_recipe(tmp_path, "print('offline')")
    result = execute(folder, guarded_env())
    assert result.returncode == 0, result.stdout + result.stderr
    nb = json.loads((folder / "notebook.ipynb").read_text(encoding="utf-8"))
    assert nb["cells"][0]["outputs"][0]["text"] == ["offline\n"]


_CONFTEST = _load("_netguard_conftest", Path(__file__).with_name("conftest.py"))


@pytest.fixture
def live_extra():
    if None in _CONFTEST.import_live_modules().values():
        pytest.skip(_CONFTEST.LIVE_EXTRA_SKIP)


@pytest.mark.live_sdk
@pytest.mark.usefixtures("live_extra")
def test_live_backend_call_is_blocked_with_the_sdk_installed(tmp_path):
    folder = make_recipe(
        tmp_path,
        f"""
        import os
        os.environ["JEV_COOKBOOK_LIVE"] = "1"
        os.environ["JEV_COOKBOOK_LIVE_MODEL"] = "jev-probe"
        os.environ["TYPESAFE_API_KEY"] = "{PLACEHOLDER_KEY}"
        from jev_cookbook import Noul, get_backend
        backend = get_backend(fixtures={{}})
        try:
            backend.decide("a state", {{"q": Noul(instructions="This is a statement.")}})
        except Exception as error:
            print(type(error).__name__)
            raise
        """,
    )
    result = execute(folder, guarded_env())
    assert result.returncode == 1, result.stdout + result.stderr
    assert "LiveCallError" in result.stderr or "network access is blocked" in result.stderr
