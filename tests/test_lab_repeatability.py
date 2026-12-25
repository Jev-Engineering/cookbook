"""Test the experiment, the pair counts and the independent labels."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.repeatability import run, summarize
from tests.lab_checks import run_learner_path


def test_experiment_repeats_exactly_the_same_public_requests():
    result = run()
    assert result == run()
    assert result["calls"] == len(result["trace"]) == 6
    for index in (0, 1):
        repeats = result["trace"][index::2]
        assert set(repeats[0]["state"]) == {"notice"}
        assert all(r["state"] == repeats[0]["state"] for r in repeats)
        assert all(r["questions"] == repeats[0]["questions"] for r in repeats)
        assert len({r["result"]["answers"]["bring_gear"]["noul"] for r in repeats}) == 3


def test_stricter_policy_eliminates_disagreement_but_costs_five_correct_answers():
    baseline = run()
    strict = run(challenge=True)
    assert baseline["trace"] == strict["trace"]
    assert baseline["outcome"] == "2/12 pairs disagree, 8/12 decisions correct"
    assert strict["outcome"] == "0/12 pairs disagree, 3/12 decisions correct"
    assert baseline["details"]["disagreement_rate"] == 2 / 12
    assert strict["details"]["accuracy"] == 3 / 12
    assert baseline["details"]["groups"]["Thu gear"] == {
        "gold": False,
        "decisions": [True, True, True],
        "flips": 0,
        "pairs": 3,
        "correct": 0,
    }


def test_count_all_unordered_pairs_and_treat_cutoff_equality_as_negative():
    values = [0.5, 0.2, 0.8, 0.7]
    outcome = summarize(values, gold=True, cutoff=0.5)
    assert outcome["decisions"] == [False, False, True, True]
    assert (outcome["flips"], outcome["pairs"], outcome["correct"]) == (4, 6, 2)
    assert summarize([0.8, 0.5, 0.7, 0.2], gold=False, cutoff=0.5)["flips"] == 4


def test_injected_backend_supplies_every_repeat_for_both_questions():
    def script(state, questions, rng):
        changed = "Friday" in state["notice"]
        return {"schedule": "moved" if changed else "unchanged", "bring_gear": float(changed)}

    result = run(challenge=True, backend=ScriptedBackend(script))
    assert result["outcome"] == "0/12 pairs disagree, 12/12 decisions correct"
    assert result["details"]["accuracy"] == 1
    assert result["calls"] == 6


@pytest.mark.parametrize(
    ("values", "cutoff"),
    [([], 0.5), ([1], 0.5), ([1, -0.01], 0.5), ([0, float("nan")], 0.5), ([0, 1], 1.1)],
)
def test_reject_invalid_experiments(values, cutoff):
    with pytest.raises(ValueError):
        summarize(values, gold=False, cutoff=cutoff)


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file and checks the notebook before its prediction cell against them.
ANSWER_TERMS = ("8 of 12", "3 of 12", "0 of 12", "2 of 12", "7 of 12", "fall")
PREDICTION_OPTIONS = ("rise", "fall", "stay")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "repeatability" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"rise"', "Not yet. Count the decisions that match the answer key"),
    ("right", '"fall"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["repeat-reveal"]
    assert "default      0.50          2 of 12          8 of 12" in outputs["repeat-reveal"]
    assert "challenge    0.75          0 of 12          3 of 12" in outputs["repeat-reveal"]
    assert "0.60          2 of 12          7 of 12" in outputs["repeat-sweep"]
    assert "The reset matches the first reveal." in outputs["repeat-reset"]


def test_the_learner_path_takes_an_edited_cutoff_as_its_control(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess="None",
        edits={"CHALLENGE_CUTOFF = 0.60": "CHALLENGE_CUTOFF = 0.65"},
    )["outputs"]
    feedback = outputs["repeat-feedback"]
    assert "Cutoff 0.65: 2 of 12 pairs disagree, 5 of 12 correct." in feedback
    assert "Default cutoff 0.50: 2 of 12 pairs disagree, 8 of 12 correct." in feedback
    assert "Fri gear      decisions [False, True, True]  answer key yes" in feedback
    assert "default cutoff: 0.5 | challenge cutoff: 0.75" in outputs["repeat-reset"]


def test_cutoff_keyword_default_changes_nothing_and_an_explicit_value_only_rescores():
    assert run() == run(cutoff=0.50)
    assert run(challenge=True) == run(challenge=True, cutoff=0.75)
    rescored = run(challenge=True, cutoff=0.60)
    assert rescored["details"]["cutoff"] == 0.60
    assert rescored["trace"] == run(challenge=True)["trace"]
    assert rescored["outcome"] == "2/12 pairs disagree, 7/12 decisions correct"


def test_cutoff_keyword_at_the_tie_counts_equality_as_no():
    tied = run(cutoff=0.65)
    assert tied["details"]["cutoff"] == 0.65
    assert tied["details"]["groups"]["Fri gear"]["decisions"] == [False, True, True]


def test_the_learner_path_with_a_0_65_cutoff_matches_the_scripted_arithmetic(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "sixty_five",
        guess="None",
        edits={"CHALLENGE_CUTOFF = 0.60": "CHALLENGE_CUTOFF = 0.65"},
    )["outputs"]
    assert "Cutoff 0.65: 2 of 12 pairs disagree, 5 of 12 correct." in outputs["repeat-feedback"]


def test_the_learner_path_at_the_shipped_0_60_cutoff_reports_2_of_12_and_7_of_12(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "shipped", guess="None")["outputs"]
    assert "Cutoff 0.60: 2 of 12 pairs disagree, 7 of 12 correct." in outputs["repeat-feedback"]
