"""The optional live pass in the café and the workbook: offline by default, explicit live, and
the early stops both notebooks must describe. Everything here is offline. Live behaviour goes
through a counting fake client, injected where the live backend is built, and the key is a dummy
assembled at run time. No network, no real key.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import cafe_cart, switchback
from jev_cookbook.labs import run as run_module
from jev_cookbook.labs.catalog import LABS, Lab
from jev_cookbook.labs.exercise import LiveComparison
from jev_cookbook.labs.run import Scenario, SelectionError
from jev_cookbook.live import LiveConfigError
from tests.test_lab_run import FakeService

ROOT = Path(__file__).resolve().parents[1]
CAFE = ROOT / "labs" / "cafe_cart" / "notebook.ipynb"
WORKBOOK = ROOT / "labs" / "notebook.ipynb"
DUMMY = "-".join(["dummy", "not", "a", "key", "0123456789"])
MODEL = "jev-1.14.0"
LAB = {lab.slug: lab for lab in LABS}


@pytest.fixture(autouse=True)
def sdk_for_fake_clients(monkeypatch):
    """An explicit live run needs the SDK importable, even with a fake client (as in test_lab_run)."""
    if importlib.util.find_spec("typesafe_sdk") is None:
        stub = types.ModuleType("typesafe_sdk")

        class RetryPolicy:
            def __init__(self, **options):
                self.options = options

        class TypeSafeClient:
            def __init__(self, **options):
                raise AssertionError("tests inject a fake client; no SDK client is built")

        class Image:
            def __init__(self, data):
                self.data = data

        stub.RetryPolicy, stub.TypeSafeClient, stub.Image = RetryPolicy, TypeSafeClient, Image
        monkeypatch.setitem(sys.modules, "typesafe_sdk", stub)


@pytest.fixture
def env(monkeypatch):
    """Ambient state a learner might have: a key and the live switch in the environment."""
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    monkeypatch.setattr(run_module, "_RUNS", {})
    return monkeypatch


@pytest.fixture
def fake(env):
    """One counting fake client, injected wherever a live run builds its backend."""
    service = FakeService()
    real = run_module.LiveBackend

    def build(model, *, client=None, **options):
        return real(model, client=service, **options)

    env.setattr(run_module, "LiveBackend", build)
    return service


def notebook_cells(path: Path) -> list[dict]:
    return json.loads(path.read_text("utf-8"))["cells"]


def execute(path, namespace, *, replace=None):
    """Run every code cell in order, as Run All does, in one namespace. Returns each cell's text.

    ``replace`` maps an exact line to another (for the learner's switch); each must occur once.
    """
    texts = {}
    for cell in notebook_cells(path):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        for old, new in (replace or {}).items():
            if old in source:
                assert source.count(old) == 1, old
                source = source.replace(old, new)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(source, cell["id"], "exec"), namespace)  # noqa: S102
        texts[cell["id"]] = buffer.getvalue()
    return texts


def everything_printed(texts) -> str:
    return "\n".join(texts.values())


# -- the helper itself ------------------------------------------------------------------------


def test_offline_comparison_sends_nothing_even_with_a_key_and_the_switch(fake):
    check = LiveComparison(
        "cafe-test", [Scenario(LAB["cafe_cart"], True)], live=False, model=MODEL, max_requests=3
    )
    pass_ = check.run()
    assert fake.calls == []
    assert pass_.live is False and pass_.live_run is None
    assert pass_.mode_line.startswith("Mode: OFFLINE")
    assert run_module._RUNS == {}


def test_a_bad_setting_is_refused_before_anything_can_be_sent(fake):
    with pytest.raises(ValueError):
        LiveComparison(
            "cafe-test", [Scenario(LAB["cafe_cart"], True)], live=False, model=MODEL, max_requests=0
        )
    with pytest.raises(ValueError):
        LiveComparison(
            "cafe-test", [Scenario(LAB["cafe_cart"], True)], live=True, model="", max_requests=3
        )
    assert fake.calls == []


def test_live_without_the_switch_or_the_key_sends_nothing(fake, monkeypatch):
    monkeypatch.delenv("JEV_COOKBOOK_LIVE")
    check = LiveComparison(
        "cafe-test", [Scenario(LAB["cafe_cart"], True)], live=True, model=MODEL, max_requests=3
    )
    with pytest.raises(LiveConfigError):
        check.run()
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.delenv("TYPESAFE_API_KEY")
    with pytest.raises(LiveConfigError):
        check.run()
    assert fake.calls == []


def test_a_model_that_cannot_take_the_box_is_refused_in_the_preview(fake):
    check = LiveComparison(
        "wb-test",
        [Scenario(LAB["switchback"], True)],
        live=True,
        model="jev-1.13.0",
        max_requests=30,
        images=True,
    )
    with pytest.raises(SelectionError, match="Box"):
        check.preview()
    assert fake.calls == []


def test_rerunning_the_comparison_continues_the_cap_and_a_stop_is_returned(fake):
    check = LiveComparison(
        "cafe-test", [Scenario(LAB["cafe_cart"], True)], live=True, model=MODEL, max_requests=4
    )
    first = check.run()
    assert first.report.complete and len(fake.calls) == 3
    second = check.run()
    assert len(fake.calls) == 4  # only one attempt was left
    assert second.stop is not None and second.stop.reason == "budget exhausted"
    third = check.run()
    assert len(fake.calls) == 4 and third.stop.attempts == 0
    assert "Attempts 4 of 4" in third.text()


def test_a_changed_cap_for_the_same_run_name_is_refused(fake):
    LiveComparison(
        "cafe-test", [Scenario(LAB["cafe_cart"], True)], live=True, model=MODEL, max_requests=4
    ).run()
    other = LiveComparison(
        "cafe-test", [Scenario(LAB["cafe_cart"], True)], live=True, model=MODEL, max_requests=9
    )
    with pytest.raises(Exception, match="different settings"):
        other.run()
    assert len(fake.calls) == 3


# -- the café notebook ------------------------------------------------------------------------


def test_cafe_offline_run_all_with_a_key_and_the_switch_sends_nothing(fake):
    texts = execute(CAFE, {})
    assert fake.calls == []
    assert run_module._RUNS == {}
    assert "Mode: OFFLINE" in texts["cafe-live-run"]
    assert "scripted, from the lesson" in texts["cafe-live-run"]
    assert DUMMY not in everything_printed(texts)


def test_cafe_explicit_live_adds_a_source_labelled_row_and_stays_within_the_cap(fake):
    texts = execute(CAFE, {}, replace={"LIVE = False": "LIVE = True"})
    run_text = texts["cafe-live-run"]
    assert "Mode: LIVE. Jev model jev-1.14.0" in run_text
    assert "Jev live, jev-1.14.0" in run_text
    assert len(fake.calls) <= 6
    assert "ask (1.00)" in run_text  # the scripted row is still there, unchanged
    assert DUMMY not in everything_printed(texts)


def test_cafe_rerunning_the_live_cell_does_not_refill_the_cap(fake):
    namespace: dict = {}
    execute(
        CAFE,
        namespace,
        replace={"LIVE = False": "LIVE = True", "MAX_REQUESTS = 6": "MAX_REQUESTS = 4"},
    )
    assert len(fake.calls) == 3
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(
            compile(
                "".join(
                    next(c for c in notebook_cells(CAFE) if c["id"] == "cafe-live-run")["source"]
                ),
                "rerun",
                "exec",
            ),
            namespace,
        )
    assert len(fake.calls) == 4
    assert "STOPPED (budget exhausted)" in buffer.getvalue()
    assert "Nothing after the stop was sent." in buffer.getvalue()


def test_cafe_returning_to_offline_after_a_live_run_is_the_lesson_again(fake):
    namespace: dict = {}
    execute(CAFE, namespace, replace={"LIVE = False": "LIVE = True"})
    sent = len(fake.calls)
    texts = execute(CAFE, namespace, replace={"LIVE = True": "LIVE = False"})
    assert len(fake.calls) == sent
    assert "Mode: OFFLINE" in texts["cafe-live-run"]
    assert "Jev live" not in texts["cafe-live-run"]
    assert "The reset matches the first reveal." in texts["cafe-reset"]


def test_cafe_a_clarification_before_any_cart_is_described_not_raised(env, monkeypatch):
    def early(state, questions, rng):
        return (
            {"drink": "ask", "size": "regular"}
            if "order" in state
            else {"cup": "Blue", "size": "regular"}
        )

    real_run = cafe_cart.run
    stopped = real_run(challenge=True, backend=ScriptedBackend(early))
    assert stopped["outcome"] == "Clarify the original order"
    original_run = cafe_cart.run

    def fake_run(*, challenge=False, backend=None):
        return stopped if challenge else original_run(challenge=challenge, backend=backend)

    monkeypatch.setattr(cafe_cart, "run", fake_run)
    texts = execute(CAFE, {})
    printed = everything_printed(texts)
    assert "The lab stopped before the correction, so there is no resize to score." in printed
    assert "none: the lab stopped before a correction was read" in printed
    assert "no price yet" in printed
    assert "Traceback" not in printed


# -- the workbook -----------------------------------------------------------------------------


def test_workbook_offline_run_all_with_a_key_and_the_switch_sends_nothing(fake):
    texts = execute(WORKBOOK, {})
    assert fake.calls == []
    assert run_module._RUNS == {}
    assert "Mode: OFFLINE" in texts["wb-live-run"]
    assert "0 correct in 0 attempts. 5 unanswered." in texts["run-28"]
    assert DUMMY not in everything_printed(texts)


def test_workbook_live_pass_is_capped_redacted_and_leaves_the_scoring_alone(fake):
    offline = execute(WORKBOOK, {})
    namespace: dict = {}
    texts = execute(WORKBOOK, namespace, replace={"LIVE = False": "LIVE = True"})
    assert "Mode: LIVE. Jev model jev-1.14.0" in texts["wb-live-run"]
    assert 0 < len(fake.calls) <= 30
    assert "not run" not in texts["wb-live-compare"]
    # A valid different live answer never changes the scripted scoring above it.
    assert texts["run-28"] == offline["run-28"]
    assert DUMMY not in everything_printed(texts)


def test_workbook_reset_to_offline_shows_the_lesson_and_sends_nothing_more(fake):
    namespace: dict = {}
    execute(WORKBOOK, namespace, replace={"LIVE = False": "LIVE = True"})
    sent = len(fake.calls)
    texts = execute(WORKBOOK, namespace, replace={"LIVE = True": "LIVE = False"})
    assert len(fake.calls) == sent
    assert "not run" in texts["wb-live-compare"]


def test_workbook_an_incompatible_model_is_refused_before_any_send(fake):
    with pytest.raises(SelectionError):
        execute(
            WORKBOOK,
            {},
            replace={"LIVE = False": "LIVE = True", 'MODEL = "jev-1.14.0"': 'MODEL = "jev-1.13.0"'},
        )
    assert fake.calls == []


def _workbook_early(monkeypatch):
    """Early stops in the workbook's own evidence, one for each KeyError the cells used to raise."""
    evidence = {
        ("ocr_check", True): {
            "mode": "scripted",
            "calls": 1,
            "trace": [],
            "outcome": "Review plate visibility",
            "details": {"candidate": "4821"},
        },
        ("contact_tournament", True): {
            "mode": "scripted",
            "calls": 2,
            "trace": [],
            "outcome": "Review the final",
            "details": {"finalists": [3, 7], "candidate": 7},
        },
    }
    original = Lab.run

    def fake_run(self, *, challenge=False, backend=None):
        return evidence.get((self.slug, challenge)) or original(
            self, challenge=challenge, backend=backend
        )

    monkeypatch.setattr(Lab, "run", fake_run)


def test_workbook_early_stops_in_the_drawer_and_key_cells_are_described(monkeypatch):
    _workbook_early(monkeypatch)
    texts = execute(WORKBOOK, {})
    assert "The drawer check did not reach a box: Review plate visibility" in texts["run-18"]
    assert "Review the final" in texts["run-21"]
    assert "No coordinates were released on this path" in texts["run-21"]
    assert "released" in texts["run-28"]


def test_workbook_early_stop_before_the_correction_is_described(monkeypatch):
    original_run = cafe_cart.run
    stopped = {
        "mode": "scripted",
        "calls": 1,
        "trace": [],
        "outcome": "Clarify the original order",
        "details": {"cup": "Gold", "cart": {}, "total_cents": None},
    }

    def fake_run(*, challenge=False, backend=None):
        return stopped if challenge else original_run(challenge=challenge, backend=backend)

    monkeypatch.setattr(cafe_cart, "run", fake_run)
    texts = execute(WORKBOOK, {})
    assert "The café stopped before it read a correction" in texts["run-03"]


def test_workbook_early_stop_before_the_switchback_proposal_is_described(monkeypatch):
    original_switchback = switchback.run

    def early(*, challenge=False, backend=None):
        if challenge:
            return {
                "mode": "scripted",
                "calls": 1,
                "trace": [],
                "outcome": "Review the box",
                "details": {"candidate": "seal"},
            }
        return original_switchback(challenge=challenge, backend=backend)

    monkeypatch.setattr(switchback, "run", early)
    texts = execute(WORKBOOK, {})
    assert "the lab stopped before a tile, a proposed box and readings existed" in texts["run-26"]
    assert "observed nothing: the lab stopped first" in texts["run-28"]
    assert "Traceback" not in everything_printed(texts)


def test_a_failure_that_repeats_the_key_is_redacted_in_the_cell_output(env, monkeypatch):
    service = FakeService(RuntimeError(f"the service echoed {DUMMY}"))
    real = run_module.LiveBackend
    monkeypatch.setattr(
        run_module,
        "LiveBackend",
        lambda model, *, client=None, **options: real(model, client=service, **options),
    )
    texts = execute(CAFE, {}, replace={"LIVE = False": "LIVE = True"})
    assert "STOPPED" in texts["cafe-live-run"]
    assert "the service echoed" in texts["cafe-live-run"]
    assert DUMMY not in everything_printed(texts)
    assert DUMMY not in CAFE.read_text("utf-8") and DUMMY not in WORKBOOK.read_text("utf-8")


def test_the_committed_notebooks_keep_the_offline_outputs_and_no_key(fake):
    for path in (CAFE, WORKBOOK):
        text = path.read_text("utf-8")
        assert DUMMY not in text
        cells = notebook_cells(path)
        live_outputs = [
            o
            for c in cells
            if c["id"].startswith(("cafe-live", "wb-live"))
            for o in c.get("outputs", [])
        ]
        streams = "".join("".join(o.get("text", [])) for o in live_outputs)
        assert "Mode: OFFLINE" in streams
        assert "Mode: LIVE" not in streams
        assert not any(o.get("output_type") == "error" for c in cells for o in c.get("outputs", []))
