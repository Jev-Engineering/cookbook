"""Check each learner skill separately over a changing transcript."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.teach_back import check_explanation, run
from jev_cookbook.labs.trial import Trial
from tests.lab_checks import run_learner_path


def test_confirmed_point_leaves_the_request_but_its_explanation_stays():
    report = run()
    assert report["outcome"] == "Both steps covered"
    assert report["calls"] == 4
    assert report["details"] == {
        "first_pass_on": {"order": 1, "even": 3},
        "confirmed_on": {"order": 2, "even": 4},
        "pending": [],
    }
    first, second, third, last = report["trace"]
    assert set(first["questions"]) == set(second["questions"]) == {"order", "even"}
    assert set(third["questions"]) == set(last["questions"]) == {"even"}
    assert first["questions"]["order"]["type"] == "score"
    assert last["state"]["explanation"].startswith(second["state"]["explanation"])


def test_one_optimistic_answer_would_have_hidden_the_mistake():
    report = run(challenge=True)
    assert report["calls"] == 4
    assert report["outcome"] == "Ask how to handle an even count"
    assert report["details"] == {
        "first_pass_on": {"order": 1, "even": 3},
        "confirmed_on": {"order": 2},
        "pending": ["even"],
    }
    scores = [step["result"]["answers"]["even"]["score"] for step in report["trace"]]
    assert scores == pytest.approx([0.1, 1.0, 1.9, 0.2])


def test_scores_exactly_at_the_threshold_confirm_after_two_updates_and_end_requests():
    backend = ScriptedBackend(lambda state, questions, rng: dict.fromkeys(questions, [0, 1, 3]))
    report = run(challenge=True, backend=backend)
    assert report["calls"] == 2
    assert report["outcome"] == "Both steps covered"
    assert report["details"]["confirmed_on"] == {"order": 2, "even": 2}


def test_a_miss_resets_only_its_own_streak_and_blank_chunks_never_count():
    def script(state, questions, rng):
        missed = state["explanation"].endswith("Wait.")
        return {name: [0, 1, 0] if missed and name == "order" else [0, 0, 1] for name in questions}

    trial = Trial(None, script)
    report = check_explanation(trial, ["First.", "  ", "Wait.", "Next."])
    assert report["calls"] == 3
    assert report["details"]["confirmed_on"] == {"even": 2}
    assert report["details"]["pending"] == ["order"]
    assert report["trace"][-1]["state"] == {"explanation": "First. Wait. Next."}


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file, and checks the notebook before its prediction cell against them.
ANSWER_TERMS = ("Both steps covered", "Ask how to handle an even count")
PREDICTION_OPTIONS = ("1", "2", "3", "4")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "teach_back" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"3"', "Not yet. Find the line"),
    ("right", '"4"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["teach-reveal"]
    assert "The reset matches the first reveal." in outputs["teach-reset"]


def test_one_passing_score_stops_both_sessions_after_three_calls():
    for challenge in (False, True):
        report = run(challenge=challenge, required_passes=1)
        assert report["calls"] == 3
        assert report["outcome"] == "Both steps covered"
        assert report["details"]["confirmed_on"] == {"order": 1, "even": 3}
    assert run(challenge=True, required_passes=2) == run(challenge=True)


def test_the_edited_passes_in_the_notebook_leave_line_four_unjudged(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess="None",
        edits={"REQUIRED_PASSES = 2": "REQUIRED_PASSES = 1"},
    )["outputs"]
    assert "Default: 3 calls, Both steps covered" in outputs["teach-feedback"]
    assert "Challenge: 3 calls, Both steps covered" in outputs["teach-feedback"]
    assert "Never judged: For 2, 4, 8, 10 I'd pick 4." in outputs["teach-feedback"]


def test_the_one_pass_stop_comes_after_the_line_that_checks_off_the_last_point():
    report = run(challenge=True)
    assert report["details"]["first_pass_on"] == {"order": 1, "even": 3}
    assert run(challenge=True, required_passes=1)["calls"] + 1 == 4
    scores = [step["result"]["answers"]["even"]["score"] for step in report["trace"]]
    assert scores == pytest.approx([0.1, 1.0, 1.9, 0.2])


def test_the_shipped_two_pass_notebook_reveals_four_calls_and_the_one_pass_stop(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "shipped", guess="None")["outputs"]
    assert (
        "Score for 'even' on each call: [0.1, 1.0, 1.9, 0.2] | pass mark: 1.75"
        in outputs["teach-reveal"]
    )
    assert "Never judged with one pass: For 2, 4, 8, 10 I'd pick 4." in outputs["teach-reveal"]
