"""A commentary menu includes only approved lines the producer can fit."""

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.quiet_cues import choose_cue, run
from jev_cookbook.labs.trial import Trial
from tests.lab_checks import run_learner_path


def test_default_plays_prepared_words_and_preserves_the_chant():
    report = run()
    assert report["calls"] == 2
    assert report["details"]["timeout"] == {
        "cue": "comeback",
        "reason": "line selected",
        "text": "Riverside scored ten unanswered points to draw level.",
    }
    assert report["details"]["chant"] == {
        "cue": "silence",
        "reason": "crowd selected",
        "text": "",
    }
    timeout, chant = report["trace"]
    assert timeout["questions"]["cue"]["type"] == "choice"
    assert set(timeout["questions"]["cue"]["criteria"]) == {"comeback", "score", "silence"}
    assert set(chant["questions"]["cue"]["criteria"]) == {"score", "silence"}


def test_challenge_skips_the_timeout_and_still_offers_a_real_choice_for_the_chant():
    report = run(challenge=True)
    assert report["calls"] == 1
    assert report["trace"][0]["state"]["event"] == "The crowd starts chanting Riverside's name."
    assert report["details"]["timeout"] == {
        "cue": "silence",
        "reason": "no line fits",
        "text": "",
    }
    assert report["details"]["chant"]["reason"] == "crowd selected"


def test_injected_answer_selects_another_line():
    backend = ScriptedBackend(lambda state, questions, rng: {"cue": "score"})
    report = run(backend=backend)
    assert report["outcome"] == "Timeout -> score / Chant -> score"
    assert report["details"]["timeout"]["text"] == "All square at forty."


@pytest.mark.parametrize(
    "weights", [{"score": 1, "silence": 1}, {"score": 4, "other": 3, "silence": 3}]
)
def test_a_tie_or_plurality_keeps_the_microphone_off(weights):
    trial = Trial(None, lambda state, questions, rng: {"cue": weights})
    decision = choose_cue(trial, "Timeout", 2, {"score": "Tied again.", "other": "Overtime."})
    assert decision == {"cue": "silence", "reason": "no majority", "text": ""}


def test_a_line_exactly_at_the_limit_can_compete_with_silence():
    trial = Trial(None, lambda state, questions, rng: {"cue": "score"})
    lines = {
        "score": "All square at forty.",
        "blank": " ",
        "other": "Back from a ten-point deficit.",
    }
    decision = choose_cue(trial, "Timeout", 4, lines)
    assert decision["cue"] == "score"
    assert set(trial.trace[0]["questions"]["cue"]["criteria"]) == {"score", "silence"}


def test_cannot_shadow_the_silence_option():
    trial = Trial(None, lambda state, questions, rng: {})
    with pytest.raises(ValueError, match="reserved"):
        choose_cue(trial, "Timeout", 2, {"silence": "Speak up."})
    assert trial.calls == 0


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file, and checks the notebook before its prediction cell against them.
ANSWER_TERMS = ("silence", "no line fits", "Timeout -> score", "Timeout -> comeback")
PREDICTION_OPTIONS = ("comeback", "score", "silence")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "quiet_cues" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"score"', "Not yet. Count the words"),
    ("right", '"silence"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["cue-reveal"]
    assert "The reset matches the first reveal." in outputs["cue-reset"]


def test_a_four_word_limit_restores_the_second_call_and_three_words_do_not():
    widened = run(challenge=True, short_limit=4)
    assert widened["calls"] == 2
    assert widened["outcome"] == "Timeout -> score / Chant -> silence"
    assert widened["details"]["timeout"]["text"] == "All square at forty."
    assert run(challenge=True, short_limit=3) == run(challenge=True)


def test_the_edited_limit_in_the_notebook_changes_only_the_challenge(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess="None",
        edits={"SHORT_LIMIT = 4": "SHORT_LIMIT = 3"},
    )["outputs"]
    assert "Timeout: silence (no line fits)" in outputs["cue-feedback"]
    assert "Calls: 1, before the edit: 1" in outputs["cue-feedback"]
    assert "Challenge limit: 3 words" in outputs["cue-reveal"]


def test_the_shipped_four_word_limit_offers_score_and_two_calls_in_the_notebook(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "shipped", guess="None")["outputs"]
    assert "Score offered in the timeout: True" in outputs["cue-feedback"]
    assert "Timeout: score (line selected)" in outputs["cue-feedback"]
    assert "Calls: 2, before the edit: 1" in outputs["cue-feedback"]
    assert "score: 4 words" in outputs["cue-reveal"]
    assert "comeback: 8 words" in outputs["cue-reveal"]
