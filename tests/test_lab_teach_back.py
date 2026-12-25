"""Check each learner skill separately over a changing transcript."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.teach_back import check_explanation, run
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import live_lab, route_run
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


# -- live route with alternate typed answers (#915) -------------------------------------------
# One request per non-blank chunk, judging the explanation so far. Python keeps the pass mark
# (1.75 on a 0 to 2 scale), the run of passes each point needs and the stopping rule.


# Typed "even" levels for each line the learner adds: relative weights, normalised to a distribution.
DEFAULT_EVEN = [
    ("I sort the numbers from smallest to largest.", [9, 1, 0]),
    ("An even count leaves two in the middle.", [1, 8, 1]),
    ("I average those two.", [0, 1, 9]),
    ("For 2, 4, 8, 10 I get 6.", [0, 1, 9]),
]
CHALLENGE_EVEN = [
    ("I sort the numbers from smallest to largest.", [9, 1, 0]),
    ("An even count leaves two in the middle.", [1, 8, 1]),
    ("Do I average those two?", [0, 1, 9]),
    ("For 2, 4, 8, 10 I'd pick 4.", [8, 2, 0]),
]


def normal(weights):
    total = sum(weights)
    return [w / total for w in weights]


def teach_typed(even_for):
    """The order point is always clearly explained; the even point follows ``even_for(text)``."""

    def respond(state, questions):
        specs = {"order": normal([0, 2, 8])}
        if "even" in questions:
            specs["even"] = normal(even_for(state["explanation"]))
        return {name: specs[name] for name in questions}

    return respond


def even_from(table, fallback=(0, 1, 9)):
    def even_for(text):
        for suffix, weights in table:
            if text.endswith(suffix):
                return weights
        return list(fallback)

    return even_for


def test_live_default_both_points_covered_after_four_requests(typed_live):
    evidence, live, service = route_run("teach_back", teach_typed(even_from(DEFAULT_EVEN)))
    assert evidence["outcome"] == "Both steps covered"
    assert evidence["details"]["first_pass_on"] == {"order": 1, "even": 3}
    assert evidence["details"]["confirmed_on"] == {"order": 2, "even": 4}
    assert evidence["calls"] == len(service.calls) == live["attempts"] == 4


def test_live_challenge_leaves_the_even_point_open_and_asks(typed_live):
    evidence, _, service = route_run(
        "teach_back", teach_typed(even_from(CHALLENGE_EVEN)), challenge=True
    )
    assert evidence["outcome"] == "Ask how to handle an even count"
    assert evidence["details"]["pending"] == ["even"]
    assert evidence["details"]["confirmed_on"] == {"order": 2}
    assert evidence["calls"] == len(service.calls) == 4


def test_live_unexpected_pass_on_a_wrong_answer_is_accepted_as_reasoning(typed_live):
    # The levels cover correctness as well as clarity, and Python has no separate check, so a wrong
    # answer that is scored as clearly explained passes.
    table = [*CHALLENGE_EVEN[:3], ("For 2, 4, 8, 10 I'd pick 4.", [0, 0, 1])]
    evidence, _, _ = route_run("teach_back", teach_typed(even_from(table)), challenge=True)
    assert evidence["outcome"] == "Both steps covered"
    assert evidence["details"]["confirmed_on"] == {"order": 2, "even": 4}


def test_live_low_confidence_everywhere_never_clears_a_point(typed_live):
    evidence, _, service = route_run("teach_back", teach_typed(lambda text: [0.4, 0.3, 0.3]))
    assert evidence["outcome"] == "Ask how to handle an even count"
    assert evidence["details"]["first_pass_on"] == {"order": 1}
    assert evidence["details"]["confirmed_on"] == {"order": 2}
    assert evidence["calls"] == len(service.calls) == 4


@pytest.mark.parametrize(
    ("levels", "outcome", "calls"),
    [
        ([0.0, 0.25, 0.75], "Both steps covered", 2),  # score 1.75: passes, then stops early
        ([0.0, 0.26, 0.74], "Ask how to handle an even count", 4),  # score 1.74: never passes
    ],
    ids=["at_pass_mark_stops_after_two", "just_under_pass_mark_keeps_asking"],
)
def test_live_pass_mark_is_inclusive_and_stops_once_both_points_are_checked(
    typed_live, levels, outcome, calls
):
    evidence, _, service = route_run("teach_back", teach_typed(lambda text: levels))
    assert evidence["outcome"] == outcome
    assert evidence["calls"] == len(service.calls) == calls


def test_live_blank_explanation_makes_no_request(typed_live):
    def must_not_send(state, questions):
        raise AssertionError("a blank explanation must not reach the model")

    evidence, service = live_lab(
        "teach_back",
        must_not_send,
        lambda backend: check_explanation(Trial(backend, None), ["", "   "]),
    )
    assert evidence["calls"] == 0 and service.calls == []
    assert evidence["outcome"] == "Ask how to arrange the numbers"
    assert evidence["details"]["pending"] == ["order", "even"]


def test_live_a_failed_line_resets_the_run_so_one_later_pass_does_not_confirm(typed_live):
    # even: pass, fail, pass, fail. The second pass must not count as a run of two.
    table = [
        ("I sort the numbers from smallest to largest.", [0, 0, 1]),
        ("An even count leaves two in the middle.", [0, 1, 0]),
        ("I average those two.", [0, 0, 1]),
        ("For 2, 4, 8, 10 I get 6.", [0, 1, 0]),
    ]
    evidence, _, _ = route_run("teach_back", teach_typed(even_from(table)))
    assert evidence["details"]["first_pass_on"]["even"] == 1
    assert "even" not in evidence["details"]["confirmed_on"]
    assert evidence["details"]["pending"] == ["even"]
