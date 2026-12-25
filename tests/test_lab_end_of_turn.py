"""Simulated arrivals, timeouts and answers never use a microphone or a wall clock."""

from __future__ import annotations

import importlib.util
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
# The shipped control value and its feedback: a learner-path run must show these exact lines.
SHIPPED_LINES = [
    "revision 1 'Send a message to': score 0.06 → extended silence, deadline 1900 ms",
    "revision 0 'Send a message': score 0.90 → reply ignored, sets no deadline",
    "revision 0: reply ignored",
    "Partial score 0.50: between the bands, so the silence timer stands",
    "Outcome: Cut off the speaker at 900 ms",
    "Judgments made: 2 · final deadline: 900 ms",
]
FIGURE_COUNTS = {"turn-reveal": 1, "turn-feedback": 1}
EDIT_CASES = [
    ("0.06", "PARTIAL_SCORE = 0.50", "PARTIAL_SCORE = 0.06"),
    ("0.90", "PARTIAL_SCORE = 0.50", "PARTIAL_SCORE = 0.9"),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["turn-reveal"]
    shown = "\n".join(outputs.values())
    for line in SHIPPED_LINES:
        assert line in shown, line
    for cell_id, count in FIGURE_COUNTS.items():
        assert result["figures"][cell_id] == count, cell_id
    assert "The reset matches the first reveal." in outputs["turn-reset"]


@pytest.mark.parametrize("value,old,new", EDIT_CASES, ids=[c[0] for c in EDIT_CASES])
def test_the_invited_value_runs_end_to_end(tmp_path, value, old, new):
    result = run_learner_path(
        NOTEBOOK, tmp_path / value.replace(".", "_"), guess="None", edits={old: new}
    )
    outputs = result["outputs"]
    assert "The reset matches the first reveal." in outputs["turn-reset"]
    assert result["figures"]["turn-feedback"] == 1

    from jev_cookbook.labs.end_of_turn import reply_status, run, schedule

    score = float(value)
    result = run(challenge=True, partial_score=score)
    updates = schedule(challenge=True)
    assert f"Outcome: {result['outcome']}" in outputs["turn-feedback"]
    assert (
        f"Judgments made: {result['calls']} · final deadline: {result['details']['end_ms']} ms"
        in outputs["turn-feedback"]
    )
    assert f"revision 0: reply {reply_status(result, updates[0])}" in outputs["turn-feedback"]


_spec = importlib.util.spec_from_file_location(
    "_style_assertions", Path(__file__).with_name("_style_assertions.py")
)
_style = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_style)


def _assert_inside_axes(axis):
    """Every label of a plot sits inside its own axes, not just inside the figure."""
    inside = axis.get_window_extent()
    for artist in axis.texts:
        if artist.get_text():
            box = artist.get_window_extent()
            assert (
                inside.x0 <= box.x0
                and box.x1 <= inside.x1
                and inside.y0 <= box.y0
                and box.y1 <= inside.y1
            ), f"{artist.get_text()!r} lies outside its axes"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def _timeline(score):
    from jev_cookbook.labs.end_of_turn import run, schedule, timeline

    return timeline(run(challenge=True, partial_score=score), schedule(challenge=True), title="t")


@pytest.mark.parametrize("score", [0.06, 0.5, 0.9])
def test_the_timeline_has_no_overlapping_or_cut_off_text_at_every_score(score):
    figure = _timeline(score)
    _style.assert_no_overlapping_text(figure)
    _assert_inside_axes(figure.axes[0])


@pytest.mark.parametrize(
    "score,expected",
    [
        (
            0.06,
            [
                "speech 0",
                "speech 1",
                "speech 2",
                "reply 0: ignored",
                "reply 1: 0.06",
                "reply 2: 0.96",
                "extended silence: 1900 ms",
                "complete request: 1640 ms",
                "final deadline 1640 ms",
            ],
        ),
        (
            0.5,
            [
                "speech 0",
                "speech 1",
                "speech 2: not reached",
                "reply 0: ignored",
                "reply 1: 0.50",
                "final deadline 900 ms",
            ],
        ),
        (
            0.9,
            [
                "speech 0",
                "speech 1",
                "speech 2: not reached",
                "reply 0: not reached",
                "reply 1: 0.90",
                "complete request: 340 ms",
                "final deadline 340 ms",
            ],
        ),
    ],
)
def test_the_timeline_labels_each_reply_and_deadline_exactly(score, expected):
    texts = sorted(t.get_text() for t in _timeline(score).axes[0].texts if t.get_text())
    assert texts == sorted(expected)
