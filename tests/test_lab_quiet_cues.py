"""A commentary menu includes only approved lines the producer can fit."""

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.quiet_cues import choose_cue, run
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import live_lab, route_run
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


# -- live route with alternate typed answers (#915) -------------------------------------------
# One request per break that has a fitting line. Python keeps the word count, the 50% majority
# rule and the crowd sound; a break with no fitting line makes no request.


CHANT = {"score": 0.05, "silence": 0.95}


def cue_typed(timeout):
    """The timeout gets ``timeout``; the chant gets the crowd (only the score line fits there)."""

    def respond(state, questions):
        if state["event"].startswith("A timeout"):
            return {"cue": timeout}
        return {"cue": CHANT}

    return respond


def test_live_default_timeout_plays_the_comeback_in_two_requests(typed_live):
    evidence, live, service = route_run(
        "quiet_cues", cue_typed({"comeback": 0.80, "score": 0.15, "silence": 0.05})
    )
    assert evidence["outcome"] == "Timeout -> comeback / Chant -> silence"
    assert evidence["details"]["timeout"]["reason"] == "line selected"
    assert evidence["details"]["chant"]["reason"] == "crowd selected"
    assert evidence["calls"] == len(service.calls) == live["attempts"] == 2


def test_live_challenge_with_no_fitting_line_makes_no_timeout_request(typed_live):
    evidence, _, service = route_run(
        "quiet_cues", cue_typed({"comeback": 0.80, "score": 0.15, "silence": 0.05}), challenge=True
    )
    assert evidence["outcome"] == "Timeout -> silence / Chant -> silence"
    assert evidence["details"]["timeout"] == {
        "cue": "silence",
        "reason": "no line fits",
        "text": "",
    }
    assert evidence["calls"] == len(service.calls) == 1


def test_live_unexpected_fitting_line_is_played_as_the_choice(typed_live):
    evidence, _, _ = route_run(
        "quiet_cues", cue_typed({"comeback": 0.10, "score": 0.80, "silence": 0.10})
    )
    assert evidence["outcome"] == "Timeout -> score / Chant -> silence"
    assert evidence["details"]["timeout"]["text"] == "All square at forty."


@pytest.mark.parametrize(
    ("comeback", "reason", "cue"),
    [(0.50, "no majority", "silence"), (0.51, "line selected", "comeback")],
    ids=["at_half_is_no_majority", "just_over_half_plays_the_line"],
)
def test_live_majority_is_strictly_more_than_half(typed_live, comeback, reason, cue):
    rest = (1.0 - comeback) / 2
    evidence, _, _ = route_run(
        "quiet_cues", cue_typed({"comeback": comeback, "score": rest, "silence": rest})
    )
    assert evidence["details"]["timeout"]["reason"] == reason
    assert evidence["details"]["timeout"]["cue"] == cue


def test_live_near_tie_between_line_and_score_plays_the_crowd(typed_live):
    evidence, _, service = route_run(
        "quiet_cues", cue_typed({"comeback": 0.45, "score": 0.45, "silence": 0.10})
    )
    assert evidence["outcome"] == "Timeout -> silence / Chant -> silence"
    assert evidence["details"]["timeout"]["reason"] == "no majority"
    assert evidence["calls"] == len(service.calls) == 2


def test_live_break_with_no_lines_at_all_makes_no_request(typed_live):
    def must_not_send(state, questions):
        raise AssertionError("a break with no lines must not reach the model")

    evidence, service = live_lab(
        "quiet_cues",
        must_not_send,
        lambda backend: choose_cue(Trial(backend, None), "A timeout.", 8, {}),
    )
    assert evidence == {"cue": "silence", "reason": "no line fits", "text": ""}
    assert service.calls == []
