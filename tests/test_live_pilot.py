"""The optional live pass in the café and the workbook: offline by default, explicit live, and
the early stops both notebooks must describe. Everything here is offline. Live behaviour goes
through a counting fake client, injected where the live backend is built, and the key is a dummy
assembled at run time. No network, no real key.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import pytest

from jev_cookbook import ChoiceAnswer, Provenance, ScriptedBackend
from jev_cookbook.labs import cafe_cart, exercise, switchback
from jev_cookbook.labs import run as run_module
from jev_cookbook.labs.catalog import LABS, Lab
from jev_cookbook.labs.exercise import LiveComparison
from jev_cookbook.labs.run import Scenario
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
    """Ambient state a learner might have: a key and the live switch in the environment.

    Also clears the process state the helper keeps per run name, as a fresh kernel would.
    """
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    monkeypatch.setattr(run_module, "_RUNS", {})
    monkeypatch.setattr(exercise, "_SHOWN", {})
    monkeypatch.setattr(exercise, "_KEPT", {})
    return monkeypatch


class DrinkAskService(FakeService):
    """Answers 'ask' to the café's drink question, so the lab clarifies the original order."""

    def system_one(self, **kwargs):
        resp = super().system_one(**kwargs)
        if "drink" in kwargs["questions"]:
            body = ChoiceAnswer.from_probabilities(
                {"chai": 0.01, "cocoa": 0.01, "ask": 0.98}, Provenance.synthetic()
            ).to_dict()
            del body["provenance"]
            resp._body["answers"]["drink"] = body
        return resp


class OtherModelService(FakeService):
    """Answers as if the service had served another model than the one requested."""

    def system_one(self, **kwargs):
        resp = super().system_one(**kwargs)
        resp._body["model"] = "jev-9.9.9"
        return resp


@pytest.fixture
def fake(env):
    """One counting fake client, injected wherever a live run builds its backend."""
    service = FakeService()
    real = run_module.LiveBackend

    def build(model, *, client=None, **options):
        return real(model, client=service, **options)

    env.setattr(run_module, "LiveBackend", build)
    return service


def use_service(env, service):
    real = run_module.LiveBackend

    def build(model, *, client=None, **options):
        return real(model, client=service, **options)

    env.setattr(run_module, "LiveBackend", build)
    return service


def notebook_cells(path: Path) -> list[dict]:
    return json.loads(path.read_text("utf-8"))["cells"]


def execute(path, namespace, *, replace=None, only=None):
    """Run code cells in order, as Run All does, in one namespace. Returns each cell's printed text.

    ``replace`` maps an exact fragment to another (for the learner's switch); each must occur once.
    ``only`` runs just the named cells, in notebook order, as a learner who re-runs them would.
    """
    texts = {}
    for cell in notebook_cells(path):
        if cell["cell_type"] != "code":
            continue
        if only is not None and cell["id"] not in only:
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


def cafe_check():
    return LiveComparison("cafe-test", [Scenario(LAB["cafe_cart"], True)])


def wb_check():
    return LiveComparison("wb-test", [Scenario(LAB["switchback"], True)], images=True)


# -- the helper itself ------------------------------------------------------------------------


def test_offline_comparison_sends_nothing_even_with_a_key_and_the_switch(fake):
    check = cafe_check()
    result = check.run(live=False, model=MODEL, max_requests=3)
    assert fake.calls == []
    assert result.status == "offline" and result.live_run is None
    assert result.text().startswith("Mode: OFFLINE")
    assert run_module._RUNS == {}


def test_a_bad_setting_is_refused_before_anything_can_be_sent(fake):
    check = cafe_check()
    assert check.run(live=True, model=MODEL, max_requests=0).status == "refused"
    assert check.run(live=True, model="", max_requests=3).status == "refused"
    assert "Refused" in check.preview(live=True, model=MODEL, max_requests=0)
    assert fake.calls == []


def test_a_model_that_looks_like_a_key_is_refused_and_never_shown(fake):
    check = cafe_check()
    text = check.preview(live=True, model=DUMMY, max_requests=3)
    result = check.run(live=True, model=DUMMY, max_requests=3)
    assert "pinned model name" in text and DUMMY not in text
    assert result.status == "refused" and DUMMY not in result.text()
    assert fake.calls == []


def test_live_without_the_switch_or_the_key_sends_nothing(fake, monkeypatch):
    check = cafe_check()
    check.preview(live=True, model=MODEL, max_requests=3)
    monkeypatch.delenv("JEV_COOKBOOK_LIVE")
    assert check.run(live=True, model=MODEL, max_requests=3).status == "refused"
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.delenv("TYPESAFE_API_KEY")
    assert check.run(live=True, model=MODEL, max_requests=3).status == "refused"
    assert fake.calls == []


def test_a_model_that_cannot_take_the_box_is_refused_in_the_preview(fake):
    check = wb_check()
    text = check.preview(live=True, model="jev-1.13.0", max_requests=30)
    assert "Refused" in text and "Box" in text
    assert check.run(live=True, model="jev-1.13.0", max_requests=30).status == "refused"
    assert fake.calls == []


def test_rerunning_the_comparison_continues_the_cap_and_a_stop_is_returned(fake):
    check = cafe_check()
    check.preview(live=True, model=MODEL, max_requests=2)
    first = check.run(live=True, model=MODEL, max_requests=2)
    assert first.stop is not None and first.stop.reason == "budget exhausted"
    assert len(fake.calls) == 2
    text = check.preview(live=True, model=MODEL, max_requests=2)
    assert "2 of 2 attempts spent, 0 left" in text
    second = check.run(live=True, model=MODEL, max_requests=2)
    assert len(fake.calls) == 2  # nothing left, so nothing is sent and the cap is not refilled
    assert second.stop is not None and second.stop.reason == "budget exhausted"


def test_a_changed_cap_for_the_same_run_name_is_refused(fake):
    check = cafe_check()
    check.preview(live=True, model=MODEL, max_requests=4)
    assert check.run(live=True, model=MODEL, max_requests=4).status == "live"
    assert len(fake.calls) == 3
    text = check.preview(live=True, model=MODEL, max_requests=9)
    assert "started with model" in text and "cap 4" in text
    result = check.run(live=True, model=MODEL, max_requests=9)
    assert result.status == "refused" and "Nothing was sent" in result.text()
    assert len(fake.calls) == 3


def test_lowering_the_cap_without_a_matching_preview_sends_nothing(fake):
    check = cafe_check()
    check.preview(live=True, model=MODEL, max_requests=6)
    check.run(live=True, model=MODEL, max_requests=6)
    sent = len(fake.calls)
    # The cell shows a lower cap than the last preview, so the run is refused before any send.
    assert check.run(live=True, model=MODEL, max_requests=1).status == "refused"
    assert len(fake.calls) == sent
    # A preview of the lower cap is accepted as a preview, but the run still cannot go past the run's cap.
    check.preview(live=True, model=MODEL, max_requests=1)
    assert check.run(live=True, model=MODEL, max_requests=1).status == "refused"
    assert len(fake.calls) == sent


def test_raising_the_cap_or_changing_the_model_is_refused_and_says_what_to_restore(fake):
    check = cafe_check()
    check.preview(live=True, model=MODEL, max_requests=6)
    check.run(live=True, model=MODEL, max_requests=6)
    sent = len(fake.calls)
    raised = check.preview(live=True, model=MODEL, max_requests=12)
    assert "cap 6" in raised and "restart the kernel" in raised
    assert check.run(live=True, model=MODEL, max_requests=12).status == "refused"
    other = "jev-1.13.0"
    changed = check.preview(live=True, model=other, max_requests=6)
    assert f"model {MODEL}" in changed
    assert check.run(live=True, model=other, max_requests=6).status == "refused"
    assert len(fake.calls) == sent


def test_a_run_without_a_preview_of_the_same_values_sends_nothing(fake):
    check = cafe_check()
    assert check.run(live=True, model=MODEL, max_requests=6).status == "refused"
    check.preview(live=True, model=MODEL, max_requests=6)
    assert check.run(live=True, model=MODEL, max_requests=5).status == "refused"
    assert fake.calls == []


def test_the_switch_turned_off_after_a_live_run_sends_nothing_without_a_preview(fake):
    check = cafe_check()
    check.preview(live=True, model=MODEL, max_requests=6)
    check.run(live=True, model=MODEL, max_requests=6)
    sent = len(fake.calls)
    result = check.run(live=False, model=MODEL, max_requests=1)
    assert result.status == "offline" and len(fake.calls) == sent


def test_an_interrupt_keeps_the_finished_labs_and_reports_what_happened(env):
    service = use_service(env, FakeService(None, None, None, KeyboardInterrupt()))
    check = LiveComparison(
        "pilot-interrupt",
        [Scenario(LAB["cafe_cart"], True), Scenario(LAB["date_anchor"], True)],
    )
    check.preview(live=True, model=MODEL, max_requests=10)
    result = check.run(live=True, model=MODEL, max_requests=10)
    assert result.status == "interrupted"
    assert len(service.calls) == 4
    assert result.evidence("cafe_cart/challenge") is not None
    assert result.evidence("date_anchor/challenge") is None
    assert "Interrupted." in result.text() and "not reached in this run" in result.text()
    # Running again continues the cap: the café is not sent again, only the unfinished lab is.
    check.preview(live=True, model=MODEL, max_requests=10)
    again = check.run(live=True, model=MODEL, max_requests=10)
    assert again.status == "live"
    assert len(service.calls) == 5
    assert again.evidence("cafe_cart/challenge") is not None
    assert again.evidence("date_anchor/challenge") is not None


def test_a_second_run_keeps_results_already_paid_for_and_names_the_returned_model(env):
    service = use_service(env, OtherModelService())
    check = LiveComparison("pilot-model", [Scenario(LAB["cafe_cart"], True)])
    check.preview(live=True, model=MODEL, max_requests=3)
    first = check.run(live=True, model=MODEL, max_requests=3)
    assert "requested jev-1.14.0, returned jev-9.9.9" in first.source("cafe_cart/challenge")
    check.preview(live=True, model=MODEL, max_requests=3)
    second = check.run(live=True, model=MODEL, max_requests=3)
    assert len(service.calls) == 3
    assert second.evidence("cafe_cart/challenge") is not None
    assert "kept from an earlier run" in second.source("cafe_cart/challenge")


def test_the_requests_changing_after_the_preview_is_refused(fake, monkeypatch):
    """An edit that changes the requests after the preview sends nothing: the run compares them."""
    check = cafe_check()
    check.preview(live=True, model=MODEL, max_requests=6)
    monkeypatch.setitem(cafe_cart.BASE_CENTS, "tea", 200)  # a drink option the preview never showed
    result = check.run(live=True, model=MODEL, max_requests=6)
    assert result.status == "refused" and "changed since the preview" in result.text()
    assert fake.calls == []


# -- the café notebook ------------------------------------------------------------------------


def test_cafe_offline_run_all_with_a_key_and_the_switch_sends_nothing(fake):
    texts = execute(CAFE, {})
    assert fake.calls == []
    assert run_module._RUNS == {}
    assert "Mode: OFFLINE" in texts["cafe-live-run"]
    assert "scripted, from the lesson" in texts["cafe-live-table"]
    assert "Jev live: not run (LIVE is False)" in texts["cafe-live-table"]
    assert DUMMY not in everything_printed(texts)


def test_cafe_explicit_live_adds_a_source_labelled_row_and_stays_within_the_cap(fake):
    texts = execute(CAFE, {}, replace={"LIVE = False": "LIVE = True"})
    assert "Mode: LIVE. Run 'cafe-pilot'" in texts["cafe-live-run"]
    assert "Jev live, requested jev-1.14.0, returned jev-1.14.0" in texts["cafe-live-table"]
    assert len(fake.calls) <= 6
    assert "ask (1.00)" in texts["cafe-live-table"]  # the scripted row is still there, unchanged
    assert DUMMY not in everything_printed(texts)


def test_cafe_rerunning_the_live_cell_does_not_refill_the_cap(fake):
    namespace: dict = {}
    switch = {"LIVE = False": "LIVE = True", "MAX_REQUESTS = 6": "MAX_REQUESTS = 4"}
    execute(CAFE, namespace, replace=switch)
    assert len(fake.calls) == 3
    texts = execute(CAFE, namespace, replace=switch, only={"cafe-live-run", "cafe-live-table"})
    assert len(fake.calls) == 3  # the café is already paid for, so it is kept, not sent again
    assert "kept from an earlier run" in texts["cafe-live-table"]


def test_cafe_returning_to_offline_after_a_live_run_is_the_lesson_again(fake):
    namespace: dict = {}
    execute(CAFE, namespace, replace={"LIVE = False": "LIVE = True"})
    sent = len(fake.calls)
    texts = execute(CAFE, namespace, replace={"LIVE = True": "LIVE = False"})
    assert len(fake.calls) == sent
    assert "Mode: OFFLINE" in texts["cafe-live-run"]
    assert "Jev live" not in texts["cafe-live-table"].replace("Jev live: not run", "")
    assert "The reset matches the first reveal." in texts["cafe-reset"]


def test_cafe_switch_off_with_only_the_switch_and_run_cells_sends_nothing(fake):
    namespace: dict = {}
    switch = {"LIVE = False": "LIVE = True"}
    execute(CAFE, namespace, replace=switch)
    sent = len(fake.calls)
    texts = execute(
        CAFE,
        namespace,
        replace={"LIVE = True": "LIVE = False"},
        only={"cafe-live-switch", "cafe-live-run"},
    )
    assert len(fake.calls) == sent
    assert "Mode: OFFLINE" in texts["cafe-live-run"]


def test_cafe_a_clarification_before_any_cart_is_described_not_raised(env, monkeypatch):
    def early(state, questions, rng):
        return (
            {"drink": "ask", "size": "regular"}
            if "order" in state
            else {"cup": "Blue", "size": "regular"}
        )

    stopped = cafe_cart.run(challenge=True, backend=ScriptedBackend(early))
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


def test_cafe_live_clarification_before_any_cart_is_described_through_the_real_lab(env):
    use_service(env, DrinkAskService())
    texts = execute(CAFE, {}, replace={"LIVE = False": "LIVE = True"})
    table = texts["cafe-live-table"]
    assert "not asked" in table and "no price yet" in table
    assert "Traceback" not in everything_printed(texts)


def test_cafe_a_default_case_that_stops_before_a_price_is_described(monkeypatch):
    stopped = {
        "mode": "scripted",
        "calls": 1,
        "trace": [],
        "outcome": "Clarify the original order",
        "details": {"cup": "Gold", "cart": {}, "total_cents": None},
    }
    original_run = cafe_cart.run

    def fake_run(*, challenge=False, backend=None):
        return original_run(challenge=challenge, backend=backend) if challenge else stopped

    monkeypatch.setattr(cafe_cart, "run", fake_run)
    texts = execute(CAFE, {})
    assert "The default case stopped before a price" in texts["cafe-feedback"]
    assert "Traceback" not in everything_printed(texts)


def test_a_live_stop_in_the_café_is_printed_once(env):
    service = use_service(env, FakeService(None, None))
    texts = execute(
        CAFE, {}, replace={"LIVE = False": "LIVE = True", "MAX_REQUESTS = 6": "MAX_REQUESTS = 2"}
    )
    assert len(service.calls) == 2
    assert texts["cafe-live-run"].count("The live run stopped in") == 1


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
    texts = execute(WORKBOOK, {}, replace={"LIVE = False": "LIVE = True"})
    assert "Mode: LIVE. Run 'workbook'" in texts["wb-live-run"]
    assert 0 < len(fake.calls) <= 30
    assert "LIVE is False" not in texts["wb-live-compare"]
    assert texts["run-28"] == offline["run-28"]
    assert DUMMY not in everything_printed(texts)


def test_workbook_reset_to_offline_shows_the_lesson_and_sends_nothing_more(fake):
    namespace: dict = {}
    execute(WORKBOOK, namespace, replace={"LIVE = False": "LIVE = True"})
    sent = len(fake.calls)
    texts = execute(WORKBOOK, namespace, replace={"LIVE = True": "LIVE = False"})
    assert len(fake.calls) == sent
    assert "LIVE is False" in texts["wb-live-compare"]


def test_workbook_an_incompatible_model_is_refused_before_any_send(fake):
    texts = execute(
        WORKBOOK,
        {},
        replace={"LIVE = False": "LIVE = True", 'MODEL = "jev-1.14.0"': 'MODEL = "jev-1.13.0"'},
    )
    assert "Refused" in texts["wb-live-preview"]
    assert "Refused" in texts["wb-live-run"]
    assert fake.calls == []


def test_workbook_a_cap_stop_through_the_real_labs_is_described(env):
    use_service(env, FakeService())
    texts = execute(
        WORKBOOK,
        {},
        replace={"LIVE = False": "LIVE = True", "MAX_REQUESTS = 30": "MAX_REQUESTS = 2"},
    )
    assert "STOPPED" not in texts["wb-live-run"]
    assert "The live run stopped in" in texts["wb-live-run"]
    assert "not reached" in texts["wb-live-compare"]
    assert "Traceback" not in everything_printed(texts)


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
    original = Lab.run
    stopped = {
        "mode": "scripted",
        "calls": 1,
        "trace": [],
        "outcome": "Clarify the original order",
        "details": {"cup": "Gold", "cart": {}, "total_cents": None},
    }

    def fake_run(self, *, challenge=False, backend=None):
        if self.slug == "cafe_cart" and challenge:
            return stopped
        return original(self, challenge=challenge, backend=backend)

    monkeypatch.setattr(Lab, "run", fake_run)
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


def live_value_function():
    """The workbook's live_value, read from its cell so the tests run the notebook's own code."""
    cell = next(c for c in notebook_cells(WORKBOOK) if c["id"] == "wb-live-compare")
    tree = ast.parse("".join(cell["source"]))
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "live_value"
    )
    namespace: dict = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "live_value", "exec"), namespace)  # noqa: S102
    return namespace["live_value"]


def test_live_value_says_not_reached_when_the_lab_did_not_get_there():
    assert live_value_function()("booked", None) is None
    assert live_value_function()("released", None) is None


def test_live_value_is_none_without_readings_instead_of_false():
    value = live_value_function()
    assert value("removed", {"details": {}}) is None
    assert value("removed", {"details": {"readings": [[0.9]]}}) is None
    assert value("removed", {"details": {"readings": [[0.9, 0.1], [0.12, 0.1]]}}) is True


def test_live_value_reads_bounds_and_pickup_with_get():
    value = live_value_function()
    assert value("released", {"details": {}}) is False
    assert value("released", {"details": {"bounds": [1, 2, 3, 4]}}) is True
    assert value("booked", {"details": {}}) is False
    assert value("visits", {"details": {}}) == 0


# -- the workbook and café text, and the lab CI switch rule -------------------------------------


def test_the_notebooks_say_what_is_sent_and_what_a_restart_does():
    for path in (CAFE, WORKBOOK):
        text = path.read_text("utf-8")
        assert "Restarting the kernel starts a new cap" in text
        assert "sends again" in text
    workbook = WORKBOOK.read_text("utf-8")
    assert "Three of them draw" in workbook and "Two of them" not in workbook


def test_a_saved_notebook_with_the_switch_on_is_refused_by_lab_ci(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import lab_ci

    def notebook(source):
        path = tmp_path / "nb.ipynb"
        path.write_text(
            json.dumps(
                {
                    "cells": [
                        {
                            "cell_type": "code",
                            "source": source,
                            "outputs": [],
                            "metadata": {},
                            "execution_count": None,
                            "id": "x",
                        }
                    ],
                    "metadata": {},
                    "nbformat": 4,
                    "nbformat_minor": 5,
                }
            ),
            "utf-8",
        )
        return path

    assert lab_ci.live_switch_problems(notebook(["LIVE = False  # offline\n"]), "nb") == []
    assert lab_ci.live_switch_problems(notebook(["LIVE = True\n"]), "nb")
    assert lab_ci.live_switch_problems(notebook(["LIVE = False\nLIVE = True\n"]), "nb")
    assert lab_ci.live_switch_problems(notebook(["print('no switch')\n"]), "nb") == []
    assert lab_ci.live_switch_problems(WORKBOOK, "labs/notebook.ipynb") == []
    assert lab_ci.live_switch_problems(CAFE, "labs/cafe_cart/notebook.ipynb") == []


# -- secrets -----------------------------------------------------------------------------------


def test_a_failure_that_repeats_the_key_is_redacted_in_the_cell_output(env):
    use_service(env, FakeService(RuntimeError(f"the service echoed {DUMMY}")))
    texts = execute(CAFE, {}, replace={"LIVE = False": "LIVE = True"})
    assert "The live run stopped in" in texts["cafe-live-run"]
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


def test_a_preview_past_the_labs_bound_shows_no_bound(monkeypatch):
    """The bound is for the unedited lab. Four cups make more requests than it, so none is shown."""
    monkeypatch.setattr(cafe_cart, "CUPS", ("Blue", "Gold", "Red", "Green"))
    text = cafe_check().preview(live=False, model=MODEL, max_requests=6)
    assert "No bound is shown." in text
    assert "Upper bound: 3" not in text and "at most 3 decisions" not in text
