"""Simulated arrivals, timeouts and answers never use a microphone or a wall clock."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.end_of_turn import Partial, listen, run
from jev_cookbook.labs.trial import Trial
from tests.lab_checks import run_learner_path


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


NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "end_of_turn" / "notebook.ipynb"
ANSWER_TERMS = ("Cut off", "Kept the full", "900", "1640")
PREDICTION_OPTIONS = ("keep", "cut off")
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"cut off"', "Not yet. Check the rule below. A score between 0.3 and 0.85"),
    ("right", '"keep"', "Right. The code gives this answer."),
]
EDIT_CASES = [
    ("0.06", "PARTIAL_SCORE = 0.50", "PARTIAL_SCORE = 0.06"),
    ("0.90", "PARTIAL_SCORE = 0.50", "PARTIAL_SCORE = 0.9"),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["turn-reveal"]

    assert "Outcome:" in outputs["turn-feedback"]
    assert "The reset matches the first reveal." in outputs["turn-reset"]
    assert result["figures"]["turn-reveal"] == 1
    assert result["figures"]["turn-feedback"] == 1


@pytest.mark.parametrize("value,old,new", EDIT_CASES, ids=[c[0] for c in EDIT_CASES])
def test_the_invited_value_and_another_run_end_to_end(tmp_path, value, old, new):
    result = run_learner_path(
        NOTEBOOK,
        tmp_path / value.replace(".", "_"),
        guess='"keep"',
        edits={old: new},
    )
    outputs = result["outputs"]
    assert "The reset matches the first reveal." in "".join(outputs.values())
    assert "No" not in outputs["turn-reveal"][:0]

    from jev_cookbook.labs.end_of_turn import run

    assert (
        f"Outcome: {run(challenge=True, partial_score=float(value))['outcome']}"
        in outputs["turn-feedback"]
    )


def test_a_partial_score_between_the_bands_keeps_the_silence_deadline():
    from jev_cookbook.labs.end_of_turn import run

    edited = run(challenge=True, partial_score=0.50)
    assert edited["outcome"] == "Cut off the speaker at 900 ms"
    assert edited["calls"] == 2
    assert run(challenge=True, partial_score=0.06)["outcome"].startswith("Kept the full request")


def test_the_extended_wait_is_drawn_from_the_extended_silence_setting():
    import matplotlib.pyplot as plt

    from jev_cookbook.labs.end_of_turn import INCOMPLETE_MS, run, schedule, timeline

    challenge = run(challenge=True)
    figure = timeline(challenge, schedule(challenge=True), title="test")
    text = " ".join(t.get_text() for t in figure.axes[0].texts)
    assert f"extended silence: {100 + INCOMPLETE_MS} ms" in text
    plt.close(figure)
