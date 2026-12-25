"""Examples of conservative repair at the line and block boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import outline_reflow
from jev_cookbook.labs.outline_reflow import recover, run
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import live_lab, route_run
from tests.lab_checks import run_learner_path


def test_clear_wrap_feeds_the_second_pass_and_rendering():
    report = run()
    assert report["outcome"] == "Render the field note"
    assert report["calls"] == len(report["trace"]) == 11
    assert report["trace"][7]["state"] == {
        "previous": "Bird count",
        "block": "Look for herons near the jetty.",
        "following": "What to pack",
    }
    assert report["details"] == {
        "markdown": (
            "# Harbor survey\n\n## Bird count\n\nLook for herons near the jetty."
            "\n\n## What to pack\n\n- Pocket guide\n- Warm socks"
        ),
        "outline": ["Harbor survey", "Bird count", "What to pack"],
        "review_lines": [],
    }
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_ambiguous_wrap_keeps_both_fragments_and_marks_second_line():
    report = run(challenge=True)
    assert report["outcome"] == "Review the marked lines"
    assert report["calls"] == 12
    assert report["details"]["review_lines"] == [4]
    assert "Morning watch\n\nCove at dawn" in report["details"]["markdown"]


def test_injected_role_tie_keeps_text_and_removes_heading_markup():
    def script(state, questions, rng):
        if "join" in questions:
            return {"join": 0.01}
        if state["block"] == "Bird count":
            return {"role": {"section": 1, "item": 1}}
        return {"role": "text"}

    details = run(backend=ScriptedBackend(script))["details"]
    assert details["outline"] == []
    assert details["review_lines"] == [2]
    assert details["markdown"].startswith("Harbor survey\n\nBird count\n\nLook for herons\n\nnear")


def test_three_line_join_stops_at_blank_line_and_preserves_source_line_numbers():
    def script(state, questions, rng):
        if "join" in questions:
            return {"join": 0.8}
        if state["block"] == "Fourth":
            return {"role": {"section": 6, "text": 4}}
        return {"role": "text"}

    report = recover(Trial(None, script), "First\nsecond\nthird\n  \nFourth")
    assert report["calls"] == 4
    assert report["details"]["markdown"] == "First second third\n\nFourth"
    assert report["details"]["review_lines"] == [5]


def test_empty_input_needs_no_decisions():
    report = recover(Trial(None, lambda *_: {}), "\n  \n")
    assert report["calls"] == 0
    assert report["details"] == {"markdown": "", "outline": [], "review_lines": []}


ANSWER_TERMS = ("eleven", "twelve", "Render the field note", "Review the marked lines", "[4]")
PREDICTION_OPTIONS = ("ten", "eleven", "twelve")
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "outline_reflow" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"twelve"', "Not yet."),
    ("right", '"eleven"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_outline_reflow_learner_path_runs_offline_for_each_prediction(
    tmp_path, name, guess, message
):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["outline-reveal"]


def test_outline_reflow_default_feedback_and_reset(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "default", guess="None")["outputs"]
    assert "Join decisions: 5 -> 5" in outputs["outline-feedback"]
    assert "Block decisions: 7 -> 6" in outputs["outline-feedback"]
    assert "Calls: 12 -> 11" in outputs["outline-feedback"]
    assert "Review lines: [4] -> []" in outputs["outline-feedback"]
    assert (
        "The join removed 1 block, so the second pass made 1 decision fewer."
        in outputs["outline-feedback"]
    )
    assert "The reset matches the first reveal." in outputs["outline-reset"]


@pytest.mark.parametrize(
    "old,new,expected",
    [
        (
            "PAIR_JOIN = 0.8",
            "PAIR_JOIN = 0.5",
            [
                "Calls: 12 -> 12",
                "Review lines: [4] -> [4]",
                "The join did not change the number of blocks, so the calls stay the same.",
            ],
        )
    ],
)
def test_outline_reflow_edited_case_0(tmp_path, old, new, expected):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess="None", edits={old: new})[
        "outputs"
    ]
    for line in expected:
        assert line in outputs["outline-feedback"]


@pytest.mark.parametrize(
    "old,new,expected",
    [
        (
            "PAIR_JOIN = 0.8",
            "PAIR_JOIN = 0.9",
            [
                "Calls: 12 -> 11",
                "Review lines: [4] -> []",
                "The join removed 1 block, so the second pass made 1 decision fewer.",
            ],
        )
    ],
)
def test_outline_reflow_edited_case_1(tmp_path, old, new, expected):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess="None", edits={old: new})[
        "outputs"
    ]
    for line in expected:
        assert line in outputs["outline-feedback"]


def test_pair_join_keyword_moves_only_the_challenge_pair():
    assert outline_reflow.run(pair_join=0.5) == outline_reflow.run()
    assert outline_reflow.run(challenge=True, pair_join=0.5) == outline_reflow.run(challenge=True)
    joined = outline_reflow.run(challenge=True, pair_join=0.8)
    assert joined["calls"] == 11
    assert joined["details"]["review_lines"] == []


# -- live route with alternate typed answers (#915) -------------------------------------------
# One join question per pair of non-blank neighbours, then one role per block. Python keeps the
# 0.8 join and role rules, the 0.2 review band and the Markdown rendering.


HARBOR_ROLES = {
    "Harbor survey": {"title": 0.97, "text": 0.03},
    "Bird count": {"section": 0.97, "text": 0.03},
    "What to pack": {"section": 0.97, "text": 0.03},
    "Pocket guide": {"item": 0.97, "text": 0.03},
    "Warm socks": {"item": 0.97, "text": 0.03},
}
TEXT = {"text": 0.97, "item": 0.03}
WRAP = {("Look for herons", "near the jetty."): 0.98}


def outline_typed(joins=WRAP, roles=HARBOR_ROLES, join_default=0.03):
    def respond(state, questions):
        if "join" in questions:
            return {"join": joins.get((state["first"], state["second"]), join_default)}
        return {"role": roles.get(state["block"], TEXT)}

    return respond


def test_live_default_renders_the_field_note_in_eleven_requests(typed_live):
    evidence, live, service = route_run("outline_reflow", outline_typed())
    assert evidence["outcome"] == "Render the field note"
    assert evidence["details"]["review_lines"] == []
    assert evidence["details"]["outline"] == ["Harbor survey", "Bird count", "What to pack"]
    assert evidence["calls"] == len(service.calls) == live["attempts"] == 11


def test_live_uncertain_wrap_is_kept_apart_and_marked_for_review(typed_live):
    evidence, _, service = route_run(
        "outline_reflow",
        outline_typed(joins={("Morning watch", "Cove at dawn"): 0.5}),
        challenge=True,
    )
    assert evidence["outcome"] == "Review the marked lines"
    assert evidence["details"]["review_lines"] == [4]
    assert "Morning watch\n\nCove at dawn" in evidence["details"]["markdown"]
    assert evidence["calls"] == len(service.calls) == 12


def test_live_unexpected_section_role_adds_a_heading(typed_live):
    roles = {**HARBOR_ROLES, "Pocket guide": {"section": 0.90, "text": 0.10}}
    evidence, _, _ = route_run("outline_reflow", outline_typed(roles=roles))
    assert evidence["outcome"] == "Render the field note"
    assert "## Pocket guide" in evidence["details"]["markdown"]
    assert evidence["details"]["outline"] == [
        "Harbor survey",
        "Bird count",
        "What to pack",
        "Pocket guide",
    ]


def test_live_low_confidence_role_falls_back_to_text_and_is_listed(typed_live):
    roles = {**HARBOR_ROLES, "Warm socks": {"item": 0.60, "text": 0.40}}
    evidence, _, _ = route_run("outline_reflow", outline_typed(roles=roles))
    assert evidence["outcome"] == "Review the marked lines"
    assert evidence["details"]["review_lines"] == [8]
    assert "- Warm socks" not in evidence["details"]["markdown"]


@pytest.mark.parametrize(
    ("join", "outcome", "requests"),
    [
        (0.80, "Render the field note", 11),  # at 0.8 the wrap is joined
        (0.20, "Render the field note", 12),  # at 0.2 it is not joined and not sent to review
    ],
    ids=["at_0.8_joins", "at_0.2_splits_without_review"],
)
def test_live_join_thresholds_are_inclusive_at_08_and_exclusive_at_02(
    typed_live, join, outcome, requests
):
    evidence, _, service = route_run(
        "outline_reflow", outline_typed(joins={("Look for herons", "near the jetty."): join})
    )
    assert evidence["outcome"] == outcome
    assert evidence["details"]["review_lines"] == []
    assert evidence["calls"] == len(service.calls) == requests


def test_live_blank_text_makes_no_request(typed_live):
    def must_not_send(state, questions):
        raise AssertionError("a blank field note must not reach the model")

    evidence, service = live_lab(
        "outline_reflow", must_not_send, lambda backend: recover(Trial(backend, None), "")
    )
    assert evidence["calls"] == 0 and service.calls == []
    assert evidence["details"]["outline"] == [] and evidence["details"]["markdown"] == ""
