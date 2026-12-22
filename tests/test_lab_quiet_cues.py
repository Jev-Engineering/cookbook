"""A commentary menu includes only approved lines the producer can fit."""

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.quiet_cues import choose_cue, run
from jev_cookbook.labs.trial import Trial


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
