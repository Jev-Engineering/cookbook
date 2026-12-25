"""Only fully specified lighting commands with compatible settings get a preview."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.smart_lights import run
from tests.lab_answers import fixed, route_run
from tests.lab_checks import run_learner_path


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


ANSWER_TERMS = ("Reject unsupported", "Preview studio", "Preview hall", "50%", "reject")
PREDICTION_OPTIONS = ("preview", "reject")
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "smart_lights" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"preview"', "Not yet."),
    ("right", '"reject"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_smart_lights_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["smart-reveal"]


def test_smart_lights_default_feedback_and_reset(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "default", guess="None")["outputs"]
    assert "Typed answers, identical before and after: True" in outputs["smart-feedback"]
    assert (
        "Outcome: Reject unsupported combination -> Preview studio pendant at 50%"
        in outputs["smart-feedback"]
    )
    assert (
        "Only the table changed: 'half' is now listed for the studio pendant"
        in outputs["smart-feedback"]
    )
    assert "The reset matches the first reveal." in outputs["smart-reset"]


@pytest.mark.parametrize(
    "old,new,expected",
    [
        (
            'STUDIO_PENDANT = ("on", "off", "half")',
            'STUDIO_PENDANT = ("on", "off")',
            [
                "Outcome: Reject unsupported combination -> Reject unsupported combination",
                "The table is unchanged, so the studio pendant still refuses the setting.",
            ],
        )
    ],
)
def test_smart_lights_edited_case_0(tmp_path, old, new, expected):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess="None", edits={old: new})[
        "outputs"
    ]
    for line in expected:
        assert line in outputs["smart-feedback"]


# -- live route with alternate typed answers (#915) -------------------------------------------
# One request asks all four fields. Python keeps the 0.8 bar for each field, the early stops for
# unclear or unrelated requests, and the support table. Nothing here switches a light.


COMMAND = {"command": 0.97, "other": 0.03}
HALL = {"hall": 0.98, "studio": 0.02}
PENDANT = {"pendant": 0.97, "lamp": 0.03}
HALF = {"half": 0.99, "on": 0.01}


def light_fields(**overrides):
    """The four typed fields for the default request: a hall pendant set to half."""
    fields = {"intent": COMMAND, "room": HALL, "device": PENDANT, "action": HALF}
    fields.update(overrides)
    return fixed(**fields)


def test_live_hall_pendant_half_previews_at_fifty_percent_in_one_request(typed_live):
    evidence, live, service = route_run("smart_lights", light_fields())
    assert evidence["outcome"] == "Preview hall pendant at 50%"
    assert evidence["details"]["preview"] == {
        "room": "hall",
        "device": "pendant",
        "brightness_pct": 50,
    }
    assert evidence["calls"] == len(service.calls) == live["attempts"] == 1


def test_live_studio_pendant_cannot_dim_so_the_combination_is_rejected(typed_live):
    evidence, _, service = route_run(
        "smart_lights", light_fields(room={"studio": 0.98, "hall": 0.02}), challenge=True
    )
    assert evidence["outcome"] == "Reject unsupported combination"
    assert evidence["details"] == {"field": "combination", "preview": None}
    assert evidence["calls"] == len(service.calls) == 1


def test_live_unexpected_on_for_the_studio_pendant_is_previewed(typed_live):
    fields = {
        "intent": COMMAND,
        "room": {"studio": 0.98, "hall": 0.02},
        "device": PENDANT,
        "action": {"on": 0.97, "half": 0.03},
    }
    evidence, _, _ = route_run("smart_lights", fixed(**fields), challenge=True)
    assert evidence["outcome"] == "Preview studio pendant at 100%"


@pytest.mark.parametrize(
    ("room", "outcome", "asked"),
    [
        ({"hall": 0.70, "studio": 0.30}, "Ask for clarification", "room"),  # low confidence
        ({"hall": 0.79, "studio": 0.21}, "Ask for clarification", "room"),  # just below the bar
        ({"hall": 0.80, "studio": 0.20}, "Preview hall pendant at 50%", None),  # at the bar
    ],
    ids=["low_confidence", "just_below_0.8", "at_0.8_passes"],
)
def test_live_per_field_bar_is_inclusive_at_08(typed_live, room, outcome, asked):
    evidence, _, _ = route_run("smart_lights", light_fields(room=room))
    assert evidence["outcome"] == outcome
    if asked is None:
        assert "field" not in evidence["details"]
    else:
        assert evidence["details"] == {"field": asked, "preview": None}


def test_live_tied_device_asks_for_the_fixture_and_makes_no_preview(typed_live):
    evidence, _, service = route_run(
        "smart_lights", light_fields(device={"pendant": 0.5, "lamp": 0.5})
    )
    assert evidence["outcome"] == "Ask for clarification"
    assert evidence["details"] == {"field": "device", "preview": None}
    assert evidence["calls"] == len(service.calls) == 1


def test_live_other_request_is_skipped_at_the_first_field(typed_live):
    evidence, _, service = route_run(
        "smart_lights", light_fields(intent={"other": 0.90, "command": 0.10})
    )
    assert evidence["outcome"] == "Skip unsupported request"
    assert evidence["details"] == {"field": "intent", "preview": None}
    assert evidence["calls"] == len(service.calls) == 1


def test_live_unclear_request_is_an_empty_result_that_asks(typed_live):
    evidence, _, service = route_run(
        "smart_lights", light_fields(intent={"unclear": 0.95, "command": 0.05})
    )
    assert evidence["outcome"] == "Ask for clarification"
    assert evidence["details"] == {"field": "intent", "preview": None}
    assert evidence["calls"] == len(service.calls) == 1
