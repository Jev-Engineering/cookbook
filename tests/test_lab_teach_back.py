"""Check each learner skill separately over a changing transcript."""

from __future__ import annotations

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.teach_back import check_explanation, run
from jev_cookbook.labs.trial import Trial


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
