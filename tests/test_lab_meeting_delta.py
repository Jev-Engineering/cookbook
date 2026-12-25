"""Coverage for overlapping meeting windows and bounded context."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import meeting_delta
from jev_cookbook.labs.meeting_delta import Turn, collect, run
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import live_lab, route_run
from tests.lab_checks import run_learner_path


def test_replays_are_free_but_identical_replies_from_different_turns_count():
    report = run()
    assert report["calls"] == 4
    assert report["details"] == {"commitments": [2, 4], "review": [], "duplicates": 3}
    states = [row["state"] for row in report["trace"]]
    assert [state["current"]["seq"] for state in states] == [1, 2, 3, 4]
    assert [[turn["seq"] for turn in s["context"]] for s in states] == [[], [1], [1, 2], [2, 3]]
    assert states[1]["current"]["text"] == states[3]["current"]["text"] == "I will."


def test_tentative_reply_needs_review_once_despite_replay():
    report = run(challenge=True)
    assert report["calls"] == 4
    assert report["details"] == {"commitments": [2], "review": [4], "duplicates": 3}


def test_backend_controls_extraction_at_both_boundaries():
    def script(state, questions, rng):
        assert set(questions) == {"commitment"}
        return {"commitment": {1: 0.85, 2: 0.15, 3: 0.84, 4: 0.16}[state["current"]["seq"]]}

    report = run(backend=ScriptedBackend(script))
    assert report["calls"] == 4
    assert report["details"] == {"commitments": [1], "review": [3, 4], "duplicates": 3}


@pytest.mark.parametrize(
    ("later", "reason"),
    [
        (Turn(3, "Ari", "I cannot."), "changed"),
        (Turn(3, "Dee", "I can."), "changed"),
        (Turn(2, "Ari", "Wait a second."), "out of order"),
    ],
)
def test_conflicting_replay_or_late_arrival_requires_rebuild(later, reason):
    trial = Trial(None, lambda state, questions, rng: {"commitment": 0.96})
    first = Turn(3, "Ari", "I can.")
    with pytest.raises(ValueError, match=reason):
        collect(trial, [[first], [first, later]])
    assert trial.calls == 1


def test_empty_windows_do_no_work():
    report = collect(Trial(None, lambda *_: pytest.fail("unexpected decision")), [[], []])
    assert report["calls"] == 0
    assert report["details"] == {"commitments": [], "review": [], "duplicates": 0}


ANSWER_TERMS = ("Captured", "[2, 4]", "[2, 3, 4]", "five", "zero")
PREDICTION_OPTIONS = ("zero", "one", "two")
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "meeting_delta" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"two"', "Not yet."),
    ("right", '"zero"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_meeting_delta_learner_path_runs_offline_for_each_prediction(
    tmp_path, name, guess, message
):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["meeting-reveal"]


def test_meeting_delta_default_feedback_and_reset(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "default", guess="None")["outputs"]
    assert "Repeats skipped: 3 -> 5" in outputs["meeting-feedback"]
    assert "Calls: 4 -> 4" in outputs["meeting-feedback"]
    assert "Commitments unchanged: [2, 4]" in outputs["meeting-feedback"]
    assert "The reset matches the first reveal." in outputs["meeting-reset"]


@pytest.mark.parametrize(
    "old,new,expected",
    [
        (
            "REPLAY_LAST = 2",
            "REPLAY_LAST = 1",
            [
                "Replayed turn numbers: [4]",
                "Repeats skipped: 3 -> 4",
                "Calls: 4 -> 4",
                "Why: each replayed turn number was already judged",
            ],
        )
    ],
    ids=["replay-last-2-to-1"],
)
def test_meeting_delta_edited_case_0(tmp_path, old, new, expected):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess="None", edits={old: new})[
        "outputs"
    ]
    for line in expected:
        assert line in outputs["meeting-feedback"]


@pytest.mark.parametrize(
    "old,new,expected",
    [
        (
            "REPLAY_LAST = 2",
            "REPLAY_LAST = 0",
            [
                "Replayed turn numbers: none",
                "Repeats skipped: 3 -> 3",
                "Calls: 4 -> 4",
                "No window was replayed, so the repeat count stays at the shipped value",
            ],
        )
    ],
)
def test_meeting_delta_edited_case_1(tmp_path, old, new, expected):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess="None", edits={old: new})[
        "outputs"
    ]
    for line in expected:
        assert line in outputs["meeting-feedback"]


def test_replay_keyword_adds_one_window_and_zero_leaves_the_run_alone():
    assert meeting_delta.run(replay_last=0) == meeting_delta.run()
    replayed = meeting_delta.run(replay_last=2)
    assert replayed["calls"] == 4
    assert replayed["details"]["duplicates"] == 5
    assert replayed["details"]["commitments"] == [2, 4]


# -- live route with alternate typed answers (#915) -------------------------------------------
# One request per distinct turn. Python keeps the 0.85 commitment line, the 0.15 review band, and
# the rule that a replayed turn costs no request.


def meeting_typed(by_text, default=0.03):
    """A commitment probability for each turn, by its text; other turns get ``default``."""

    def respond(state, questions):
        return {"commitment": by_text.get(state["current"]["text"], default)}

    return respond


def test_live_default_captures_two_commitments_in_four_requests(typed_live):
    evidence, live, service = route_run("meeting_delta", meeting_typed({"I will.": 0.95}))
    assert evidence["outcome"] == "Captured 2 commitments"
    assert evidence["details"]["commitments"] == [2, 4]
    assert evidence["details"]["review"] == [] and evidence["details"]["duplicates"] == 3
    assert evidence["calls"] == len(service.calls) == live["attempts"] == 4


def test_live_tentative_reply_goes_to_review_and_is_not_captured(typed_live):
    evidence, _, service = route_run(
        "meeting_delta",
        meeting_typed({"I will.": 0.95, "I might have time.": 0.42}),
        challenge=True,
    )
    assert evidence["details"]["commitments"] == [2]
    assert evidence["details"]["review"] == [4]
    assert evidence["calls"] == len(service.calls) == 4


def test_live_unexpected_commitment_on_a_question_is_captured(typed_live):
    # Python trusts the probability for the turn. Turn 1 is a question; Jev's 0.90 captures it.
    evidence, _, _ = route_run(
        "meeting_delta",
        meeting_typed({"Who will draft the exhibit caption?": 0.90, "I will.": 0.95}),
    )
    assert evidence["details"]["commitments"] == [1, 2, 4]


@pytest.mark.parametrize(
    ("probability", "commitments", "review"),
    [(0.85, [2, 4], []), (0.849, [], [2, 4])],
    ids=["at_0.85_is_a_commitment", "just_below_0.85_is_review"],
)
def test_live_commitment_threshold_is_inclusive_at_085(
    typed_live, probability, commitments, review
):
    evidence, _, _ = route_run("meeting_delta", meeting_typed({"I will.": probability}))
    assert evidence["details"]["commitments"] == commitments
    assert evidence["details"]["review"] == review


def test_live_uncertain_replies_are_all_review_and_none_captured(typed_live):
    evidence, _, service = route_run("meeting_delta", meeting_typed({"I will.": 0.5}))
    assert evidence["details"]["commitments"] == []
    assert evidence["details"]["review"] == [2, 4]
    assert evidence["calls"] == len(service.calls) == 4


def test_live_no_commitments_at_all_is_an_empty_result_with_four_requests(typed_live):
    evidence, _, service = route_run("meeting_delta", meeting_typed({}))
    assert evidence["details"]["commitments"] == [] and evidence["details"]["review"] == []
    assert evidence["calls"] == len(service.calls) == 4


def test_live_replayed_window_costs_no_extra_request(typed_live):
    evidence, service = live_lab(
        "meeting_delta", meeting_typed({"I will.": 0.95}), run, replay_last=2
    )
    assert evidence["details"]["commitments"] == [2, 4]
    assert evidence["details"]["duplicates"] == 5
    assert evidence["calls"] == len(service.calls) == 4


def test_live_a_commitment_at_exactly_015_is_ignored_not_reviewed(typed_live):
    evidence, _, _ = route_run("meeting_delta", meeting_typed({"I will.": 0.15}))
    assert evidence["details"]["commitments"] == []
    assert evidence["details"]["review"] == []
