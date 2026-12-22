"""Only fully specified lighting commands with compatible settings get a preview."""

from __future__ import annotations

import json

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.smart_lights import run


def answers(**overrides):
    fields = {"intent": "command", "room": "studio", "device": "lamp", "action": "off"}
    return ScriptedBackend(lambda *_: {**fields, **overrides})


def test_preview_uses_one_batched_decision():
    report = run()
    assert report["outcome"] == "Preview hall pendant at 50%"
    assert report["details"]["preview"] == {
        "room": "hall",
        "device": "pendant",
        "brightness_pct": 50,
    }
    assert report["calls"] == len(report["trace"]) == 1
    assert set(report["trace"][0]["questions"]) == {"intent", "room", "device", "action"}
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_three_pairwise_valid_fields_can_form_an_unsupported_command():
    report = run(challenge=True)
    assert report["calls"] == 1
    assert report["outcome"] == "Reject unsupported combination"
    assert report["details"] == {"field": "combination", "preview": None}
    assert run(backend=answers(device="pendant"))["details"]["preview"]["brightness_pct"] == 0
    assert run(backend=answers(action="half"))["details"]["preview"]["brightness_pct"] == 50


def test_injected_command_changes_the_preview():
    report = run(backend=answers(action={"on": 8, "off": 2}))
    assert report["details"]["preview"] == {
        "room": "studio",
        "device": "lamp",
        "brightness_pct": 100,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [("room", {"hall": 1, "studio": 1}), ("device", "unclear"), ("action", {"on": 7, "off": 3})],
)
def test_uncertain_command_asks_instead_of_guessing(field, value):
    report = run(backend=answers(**{field: value}))
    assert report["outcome"] == "Ask for clarification"
    assert report["details"] == {"field": field, "preview": None}


def test_question_ignores_all_the_speculative_fields():
    report = run(backend=answers(intent="other", room="unclear"))
    assert report["outcome"] == "Skip unsupported request"
    assert report["details"] == {"field": "intent", "preview": None}


def test_unknown_device_and_missing_inventory_entry_cannot_act():
    device = run(backend=answers(device="unsupported"))
    assert device["details"] == {"field": "device", "preview": None}
    hall_lamp = run(backend=answers(room="hall"))
    assert hall_lamp["details"] == {"field": "combination", "preview": None}
