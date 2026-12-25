"""Behavioral checks for the incremental SQLite index."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import facet_index
from jev_cookbook.labs.facet_index import create_index, refillable_writing, refresh, run
from jev_cookbook.labs.trial import Trial
from tests.lab_checks import run_learner_path


def test_replay_costs_no_decisions_and_filter_combines_shelf_with_tag():
    report = run()
    assert report["calls"] == 3
    for request in report["trace"]:
        assert set(request["questions"]) == {"shelf", "refillable", "erasable"}
        assert set(request["state"]) == {"listing"}
    assert report["details"] == {
        "initial": ["A", "B", "C"],
        "refreshed": [],
        "matches": ["A", "B"],
        "tags": {"A": ["refillable"], "B": ["refillable"], "C": ["refillable"]},
        "review": [],
    }


def test_only_replacement_is_reclassified_and_old_tag_disappears():
    report = run(challenge=True)
    assert report["calls"] == 4
    assert report["details"]["refreshed"] == ["A"]
    assert report["details"]["matches"] == ["B"]
    assert report["details"]["tags"]["A"] == ["erasable"]


def test_uncertain_replacement_and_tied_shelf_go_to_review_without_tags():
    def script(state, questions, rng):
        if "erasable" in state["listing"]:
            return {"shelf": "writing", "refillable": 0.5, "erasable": 0.98}
        if "Fountain" in state["listing"]:
            return {"shelf": {"writing": 1, "paper": 1}, "refillable": 0.9, "erasable": 0.1}
        return {"shelf": "writing", "refillable": 0.8, "erasable": 0.2}

    result = run(challenge=True, backend=ScriptedBackend(script))
    assert result["calls"] == 4
    assert result["details"]["review"] == ["A", "B"]
    assert result["details"]["matches"] == ["C"]
    assert result["details"]["tags"] == {"A": [], "B": [], "C": ["refillable"]}


def test_policy_bump_invalidates_even_identical_listings():
    def script(state, questions, rng):
        return {"shelf": "writing", "refillable": 0.99, "erasable": 0.9}

    trial = Trial(None, script)
    with closing(sqlite3.connect(":memory:")) as db:
        create_index(db)
        feed = {"X'1": "Refillable pencil"}
        assert refresh(db, trial, feed) == ["X'1"]
        assert refresh(db, trial, feed, policy="v2") == ["X'1"]
        assert refresh(db, trial, feed, policy="v2") == []
        assert refillable_writing(db) == ["X'1"]
        assert trial.calls == 2


def test_tag_write_failure_rolls_back_the_whole_product():
    def script(state, questions, rng):
        return {"shelf": "writing", "refillable": 0.95, "erasable": 0.05}

    trial = Trial(None, script)
    with closing(sqlite3.connect(":memory:")) as db:
        create_index(db)
        refresh(db, trial, {"P": "Fine pen"})
        db.execute(
            "CREATE TRIGGER stop_write BEFORE INSERT ON tags "
            "BEGIN SELECT RAISE(ABORT, 'write failed'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="write failed"):
            refresh(db, trial, {"P": "Fine pen in red"})
        assert refillable_writing(db) == ["P"]
        assert refresh(db, trial, {"P": "Fine pen"}) == []
        assert trial.calls == 2


ANSWER_TERMS = ("Found 2", "A, B, C", "6", "4", "all")
PREDICTION_OPTIONS = ("none", "one", "all")
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "facet_index" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"none"', "Not yet."),
    ("right", '"all"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_facet_index_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["facet-reveal"]


def test_facet_index_default_feedback_and_reset(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "default", guess="None")["outputs"]
    assert "default: calls 3 -> 6, judged again A, B, C" in outputs["facet-feedback"]
    assert "challenge: calls 4 -> 6, judged again A, B, C" in outputs["facet-feedback"]
    assert (
        "Why: the policy differs from the stored rows, so every row is judged again."
        in outputs["facet-feedback"]
    )
    assert "The reset matches the first reveal." in outputs["facet-reset"]


@pytest.mark.parametrize(
    "old,new,expected",
    [
        (
            'POLICY = "v2"',
            'POLICY = "v1"',
            [
                "default: calls 3 -> 3, judged again none",
                "challenge: calls 4 -> 4, judged again A",
                "Why: the policy matches the stored rows, so only a changed listing is judged again.",
            ],
        )
    ],
)
def test_facet_index_edited_case_0(tmp_path, old, new, expected):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess="None", edits={old: new})[
        "outputs"
    ]
    for line in expected:
        assert line in outputs["facet-feedback"]


@pytest.mark.parametrize(
    "old,new,expected",
    [
        (
            'POLICY = "v2"',
            'POLICY = "v3"',
            [
                "default: calls 3 -> 6, judged again A, B, C",
                "Why: the policy differs from the stored rows, so every row is judged again.",
            ],
        )
    ],
)
def test_facet_index_edited_case_1(tmp_path, old, new, expected):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess="None", edits={old: new})[
        "outputs"
    ]
    for line in expected:
        assert line in outputs["facet-feedback"]


def test_policy_keyword_is_only_for_the_second_import():
    assert facet_index.run(policy="v1") == facet_index.run()
    assert facet_index.run(policy="v2")["calls"] == 6
    assert facet_index.run(challenge=True, policy="v2")["calls"] == 6
    assert facet_index.run(policy="v2")["details"]["initial"] == ["A", "B", "C"]
