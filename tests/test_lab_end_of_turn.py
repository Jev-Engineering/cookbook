"""Simulated arrivals, timeouts and answers never use a microphone or a wall clock."""

from __future__ import annotations

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.end_of_turn import Partial, listen, run
from jev_cookbook.labs.trial import Trial


def test_fast_final_reply_still_needs_a_pause():
    report = run()
    assert report["calls"] == 3
    assert report["trace"][0]["questions"]["finished"]["type"] == "noul"
    assert report["details"] == {
        "transcript": "Send a message to Sarah saying I have the map",
        "end_ms": 640,
        "cut_off": False,
        "reason": "complete request",
        "ignored_at_ms": [520],
        "silence_only_end_ms": 1200,
        "silence_only_cut_off": False,
    }


def test_stale_high_reply_cannot_end_a_turn_during_the_pause_before_sarah():
    report = run(challenge=True)
    assert report["calls"] == 3
    assert report["trace"][0]["result"]["answers"]["finished"]["noul"] == 0.9
    result = report["details"]
    assert result["silence_only_cut_off"] and result["silence_only_end_ms"] == 900
    assert result["ignored_at_ms"] == [520]
    assert result["end_ms"] == 1640
    assert not result["cut_off"]
    assert "Sarah" in result["transcript"]


def test_uncertain_answers_use_ordinary_silence_and_can_miss_the_recipient():
    backend = ScriptedBackend(lambda state, questions, rng: {"finished": 0.5})
    report = run(challenge=True, backend=backend)
    assert report["calls"] == 2
    result = report["details"]
    assert result["cut_off"] and result["transcript"] == "Send a message to"
    assert result["end_ms"] == 900
    assert result["reason"] == "silence"


@pytest.mark.parametrize(
    ("probability", "delay_ms", "reason", "end_ms"),
    [
        (0.85, 0, "complete request", 240),
        (0.95, 570, "complete request", 570),
        (0.99, 801, "silence", 800),
        (0.3, 30, "silence", 800),
        (0.1, 30, "extended silence", 1800),
    ],
)
def test_final_deadline_uses_both_answer_and_delivery_time(probability, delay_ms, reason, end_ms):
    trial = Trial(None, lambda state, questions, rng: {"finished": probability})
    report = listen(trial, [Partial(0, "Play music", delay_ms)])
    assert report["details"]["end_ms"] == end_ms
    assert report["details"]["reason"] == reason


def test_new_words_win_a_tie_with_the_previous_reply_and_timeout():
    trial = Trial(None, lambda state, questions, rng: {"finished": 0.95})
    report = listen(trial, [Partial(0, "Play music", 800), Partial(800, "Play music softly", 50)])
    assert report["details"]["ignored_at_ms"] == [800]
    assert report["details"]["end_ms"] == 1040
    assert report["details"]["transcript"] == "Play music softly"


def test_out_of_order_words_rejected_before_the_first_call():
    trial = Trial(None, lambda state, questions, rng: {})
    with pytest.raises(ValueError, match="increase"):
        listen(trial, [Partial(20, "Play music", 30), Partial(10, "Play", 60)])
    assert trial.calls == 0
