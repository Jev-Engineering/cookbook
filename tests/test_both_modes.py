"""Both modes, proven without a key or network (#918, criterion 2 and 3).

The default path runs in a child process that cannot open a socket and cannot import the SDK. It is
given a clearly fake key, with the live switch on, to show that a key and a switch alone send
nothing. The child's output must match the committed scripted baseline byte for byte and must not
contain the key. The documented live example runs in process against the fake service in
``tests/lab_answers.py``: no real request is made.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from jev_cookbook.labs.__main__ import main
from tests.test_lab_run import DUMMY, FakeService, sdk_for_fake_clients  # noqa: F401  (autouse)

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "fixtures" / "lab_scenarios_baseline50.json"
PINNED = "jev-1.13.0"

# The child blocks every outbound socket and makes the SDK unimportable before the CLI starts.
BLOCK = """
import socket, sys
def _blocked(*args, **kwargs):
    raise OSError("network is blocked in this check")
socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked
for name in ("typesafe_sdk", "httpx2"):
    sys.modules[name] = None
"""
LAUNCHER = BLOCK + "from jev_cookbook.labs.__main__ import main\nmain(sys.argv[1:])\n"


def run_code(code, env_extra=None, *, key=True):
    import os

    env = {k: v for k, v in os.environ.items() if not k.startswith(("TYPESAFE_", "JEV_COOKBOOK_"))}
    env["PYTHONPATH"] = str(ROOT / "src")
    if key:
        env["TYPESAFE_API_KEY"] = DUMMY
        env["JEV_COOKBOOK_LIVE"] = "1"
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=240
    )


def test_the_child_really_cannot_open_a_socket_or_import_the_sdk():
    probe = (
        BLOCK
        + """
for attempt in (lambda: socket.create_connection(("198.51.100.7", 443)),):
    try:
        attempt()
    except OSError as error:
        print("blocked:", error)
try:
    import typesafe_sdk
except ImportError:
    print("sdk: missing")
"""
    )
    result = run_code(probe)
    assert result.returncode == 0, result.stderr[-800:]
    assert "blocked: network is blocked in this check" in result.stdout
    assert "sdk: missing" in result.stdout


def run_child(argv, env_extra=None, *, key=True):
    import os

    env = {k: v for k, v in os.environ.items() if not k.startswith(("TYPESAFE_", "JEV_COOKBOOK_"))}
    env["PYTHONPATH"] = str(ROOT / "src")
    if key:
        env["TYPESAFE_API_KEY"] = DUMMY
        env["JEV_COOKBOOK_LIVE"] = "1"
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-c", LAUNCHER, *argv],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        timeout=240,
    )


def test_the_full_scripted_comparison_needs_no_sdk_network_or_key_and_matches_the_baseline():
    result = run_child(["--all", "--compare", "--json"])
    assert result.returncode == 0, result.stderr[-800:]
    assert result.stdout == BASELINE.read_text("utf-8")
    assert DUMMY not in result.stdout and DUMMY not in result.stderr


def test_without_a_key_the_scripted_comparison_is_the_same():
    result = run_child(["--all", "--compare", "--json"], key=False)
    assert result.returncode == 0, result.stderr[-800:]
    assert result.stdout == BASELINE.read_text("utf-8")


def test_the_documented_preview_sends_nothing_even_with_a_key_and_the_switch_on():
    argv = [
        "cafe_cart",
        "--compare",
        "--preview",
        "--live",
        "--model",
        PINNED,
        "--max-requests",
        "6",
    ]
    result = run_child(argv)
    assert result.returncode == 0, result.stderr[-800:]
    assert "no request is sent by this preview" in result.stdout
    assert "Attempt cap for the whole selection: 6" in result.stdout
    assert DUMMY not in result.stdout + result.stderr


def test_the_documented_live_example_runs_with_a_fake_service(capsys, monkeypatch):
    # The example from docs/live.md: one lab, an explicit model and cap, the switch and the key.
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    service = FakeService()
    main(
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "8", "--json"], client=service
    )
    out = capsys.readouterr().out
    (report,) = json.loads(out)
    assert report["mode"] == "live"
    assert report["live"]["model_requested"] == PINNED
    assert report["live"]["attempts"] == len(service.calls) <= 8
    assert DUMMY not in out


def test_the_live_example_refuses_to_run_without_the_switch(capsys, monkeypatch):
    monkeypatch.delenv("JEV_COOKBOOK_LIVE", raising=False)
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    with pytest.raises(SystemExit) as exc:
        main(
            ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "8"], client=FakeService()
        )
    assert exc.value.code == 2
    assert DUMMY not in capsys.readouterr().err


def test_a_live_selection_reports_live_mode_with_its_ledger(monkeypatch):
    from jev_cookbook.labs.catalog import LABS
    from jev_cookbook.labs.run import LiveRun, LiveSettings, Scenario, run_selection

    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    lab = next(lab for lab in LABS if lab.slug == "cafe_cart")
    service = FakeService()
    live = LiveRun("918d-mode", LiveSettings(model=PINNED, max_requests=8), client=service)
    try:
        report = run_selection([Scenario(lab)], live=live)
    finally:
        live.close()
    assert report.mode == "live"
    assert report.complete and report.ledger is not None
    assert report.results[0].live is not None
    assert report.ledger["requested_model"] == PINNED


@pytest.mark.parametrize(
    "options",
    [{"max_requests": 0}, {"max_requests": True}, {"max_retries": -1}, {"max_requests": 2.5}],
    ids=["zero-cap", "bool-cap", "negative-retries", "fractional-cap"],
)
def test_invalid_live_options_are_refused_before_any_client_exists(options):
    # The guard itself, called directly: the CLI and run layers also refuse, but this is the one
    # place every entry point depends on, so it must refuse on its own.
    from jev_cookbook.live import validate_live_options

    with pytest.raises((ValueError, TypeError)):
        validate_live_options(PINNED, **options)


DOCUMENTED = {
    "offline": ["cafe_cart", "--compare"],
    "preview": [
        "cafe_cart",
        "--compare",
        "--preview",
        "--live",
        "--model",
        PINNED,
        "--max-requests",
        "6",
    ],
    "live": ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "8", "--trace"],
}


def test_the_documented_commands_are_the_ones_tested_here():
    # docs/live.md shows these exact commands; each is run below, so the page cannot drift.
    text = (ROOT / "docs" / "live.md").read_text("utf-8")
    for argv in DOCUMENTED.values():
        command = "python -m jev_cookbook.labs " + " ".join(argv)
        assert command in text, command


def test_the_documented_live_command_runs_with_a_fake_service(capsys, monkeypatch):
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    service = FakeService()
    main(DOCUMENTED["live"], client=service)
    out = capsys.readouterr().out
    assert "live" in out.lower() and service.calls
    assert DUMMY not in out


def test_the_documented_offline_command_sends_nothing_with_a_key_set(capsys, monkeypatch):
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    service = FakeService()
    main(DOCUMENTED["offline"], client=service)
    assert service.calls == []
    assert DUMMY not in capsys.readouterr().out


def test_the_coverage_table_names_tests_that_exist():
    text = (ROOT / "docs" / "live.md").read_text("utf-8")
    section = text.split("## Verified coverage\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| ") and "`tests/" in line]
    assert len(rows) == 11, len(rows)
    for line in rows:
        references = re.findall(r"`(tests/[\w/]+\.py)::(\w+)`", line)
        assert references, line
        for path, name in references:
            source = (ROOT / path).read_text("utf-8")
            assert re.search(rf"^def {re.escape(name)}\(", source, re.M), f"{path}::{name}"
