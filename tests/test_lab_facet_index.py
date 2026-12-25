"""Behavioral checks for the incremental SQLite index."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import facet_index
from jev_cookbook.labs.facet_index import create_index, refillable_writing, refresh, run
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import route_run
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


# -- live route with alternate typed answers (#915) -------------------------------------------
# One request per SKU whose listing or policy changed. Python keeps the 0.8 shelf rule, the
# 0.2 to 0.8 band that sends a tag to review, and the SQL that counts the matches.


WRITING_A = ({"writing": 0.99, "other": 0.01}, 0.97, 0.02)
WRITING_B = ({"writing": 0.95, "other": 0.05}, 0.91, 0.05)
PAPER_C = ({"paper": 0.97, "other": 0.03}, 0.92, 0.03)
ERASABLE_PEN = ({"writing": 0.98, "other": 0.02}, 0.04, 0.96)


def facet_typed(table):
    """Typed answers keyed by the first word of each listing (the lab's listings are distinct)."""

    def respond(state, questions):
        shelf, refillable, erasable = table[state["listing"].split()[0]]
        return {"shelf": shelf, "refillable": refillable, "erasable": erasable}

    return respond


DEFAULT_TABLE = {"Refillable": WRITING_A, "Fountain": WRITING_B, "Pocket": PAPER_C}


def test_live_default_finds_two_refillable_writing_tools_in_three_requests(typed_live):
    evidence, live, service = route_run("facet_index", facet_typed(DEFAULT_TABLE))
    assert evidence["outcome"] == "Found 2 refillable writing tools"
    assert evidence["details"]["matches"] == ["A", "B"]
    assert evidence["details"]["refreshed"] == [] and evidence["details"]["review"] == []
    assert evidence["calls"] == len(service.calls) == live["attempts"] == 3


def test_live_replacement_is_refreshed_and_drops_out_of_matches(typed_live):
    table = {**DEFAULT_TABLE, "Single-use": ERASABLE_PEN}
    evidence, _, service = route_run("facet_index", facet_typed(table), challenge=True)
    assert evidence["outcome"] == "Found 1 refillable writing tool"
    assert evidence["details"]["refreshed"] == ["A"]
    assert evidence["details"]["tags"]["A"] == ["erasable"]
    assert evidence["calls"] == len(service.calls) == 4


def test_live_unexpected_writing_shelf_for_a_paper_notebook_is_counted(typed_live):
    # Python counts the shelf and tag Jev returned; it does not check the product itself.
    table = {**DEFAULT_TABLE, "Pocket": ({"writing": 0.97, "other": 0.03}, 0.92, 0.03)}
    evidence, _, _ = route_run("facet_index", facet_typed(table))
    assert evidence["outcome"] == "Found 3 refillable writing tools"
    assert evidence["details"]["matches"] == ["A", "B", "C"]


def test_live_low_confidence_shelf_goes_to_review_and_the_outcome_says_so(typed_live):
    table = {**DEFAULT_TABLE, "Refillable": ({"writing": 0.60, "other": 0.40}, 0.97, 0.02)}
    evidence, _, service = route_run("facet_index", facet_typed(table))
    assert evidence["outcome"] == "Found 1 refillable writing tool; 1 item waits for review"
    assert evidence["details"]["review"] == ["A"]
    assert evidence["details"]["tags"]["A"] == []
    assert evidence["calls"] == len(service.calls) == 3


def test_live_tag_inside_the_band_sends_the_whole_item_to_review(typed_live):
    table = {**DEFAULT_TABLE, "Refillable": (WRITING_A[0], 0.50, 0.02)}
    evidence, _, _ = route_run("facet_index", facet_typed(table))
    assert evidence["details"]["review"] == ["A"]
    assert evidence["details"]["matches"] == ["B"]


def test_live_every_item_in_review_says_nothing_was_resolved(typed_live):
    # The case that said "Found 0" before: every answer is uncertain, so every item waits.
    uncertain = ({"writing": 0.60, "other": 0.40}, 0.97, 0.02)
    evidence, _, service = route_run(
        "facet_index",
        facet_typed({"Refillable": uncertain, "Fountain": uncertain, "Pocket": uncertain}),
    )
    assert evidence["details"]["matches"] == []
    assert evidence["details"]["review"] == ["A", "B", "C"]
    assert evidence["outcome"] == "Found 0 refillable writing tools; 3 items wait for review"
    assert evidence["calls"] == len(service.calls) == 3


def test_live_clean_empty_result_is_zero_without_review(typed_live):
    other = ({"writing": 0.02, "other": 0.98}, 0.97, 0.02)
    evidence, _, service = route_run(
        "facet_index", facet_typed({"Refillable": other, "Fountain": other, "Pocket": other})
    )
    assert evidence["outcome"] == "Found 0 refillable writing tools"
    assert evidence["details"]["review"] == []
    assert evidence["calls"] == len(service.calls) == 3


def test_the_guide_keeps_the_bump_advice_and_the_expected_result_of_try_it():
    # Both lines were lost in the #932 rewrite of the guide and restored in the #910 follow-up.
    guide = " ".join((ROOT / "labs" / "facet_index.md").read_text("utf-8").split())
    try_it = guide.split("## Try it ", 1)[1].split(" ## ", 1)[0]
    assert "Bump this version when you want to apply revised rules to unchanged listings." in guide
    assert "Both runs now make six calls." in try_it
