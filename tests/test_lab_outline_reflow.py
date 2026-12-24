"""Examples of conservative repair at the line and block boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import outline_reflow
from jev_cookbook.labs.outline_reflow import recover, run
from jev_cookbook.labs.trial import Trial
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
