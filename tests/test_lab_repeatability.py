"""Test the experiment, the pair counts and the independent labels."""

from __future__ import annotations

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.repeatability import run, summarize


def test_experiment_repeats_exactly_the_same_public_requests():
    result = run()
    assert result == run()
    assert result["calls"] == len(result["trace"]) == 6
    for index in (0, 1):
        repeats = result["trace"][index::2]
        assert set(repeats[0]["state"]) == {"notice"}
        assert all(r["state"] == repeats[0]["state"] for r in repeats)
        assert all(r["questions"] == repeats[0]["questions"] for r in repeats)
        assert len({r["result"]["answers"]["bring_gear"]["noul"] for r in repeats}) == 3


def test_stricter_policy_eliminates_disagreement_but_costs_five_correct_answers():
    baseline = run()
    strict = run(challenge=True)
    assert baseline["trace"] == strict["trace"]
    assert baseline["outcome"] == "2/12 pairs disagree, 8/12 decisions correct"
    assert strict["outcome"] == "0/12 pairs disagree, 3/12 decisions correct"
    assert baseline["details"]["disagreement_rate"] == 2 / 12
    assert strict["details"]["accuracy"] == 3 / 12
    assert baseline["details"]["groups"]["Thu gear"] == {
        "gold": False,
        "decisions": [True, True, True],
        "flips": 0,
        "pairs": 3,
        "correct": 0,
    }


def test_count_all_unordered_pairs_and_treat_cutoff_equality_as_negative():
    values = [0.5, 0.2, 0.8, 0.7]
    outcome = summarize(values, gold=True, cutoff=0.5)
    assert outcome["decisions"] == [False, False, True, True]
    assert (outcome["flips"], outcome["pairs"], outcome["correct"]) == (4, 6, 2)
    assert summarize([0.8, 0.5, 0.7, 0.2], gold=False, cutoff=0.5)["flips"] == 4


def test_injected_backend_supplies_every_repeat_for_both_questions():
    def script(state, questions, rng):
        changed = "Friday" in state["notice"]
        return {"schedule": "moved" if changed else "unchanged", "bring_gear": float(changed)}

    result = run(challenge=True, backend=ScriptedBackend(script))
    assert result["outcome"] == "0/12 pairs disagree, 12/12 decisions correct"
    assert result["details"]["accuracy"] == 1
    assert result["calls"] == 6


@pytest.mark.parametrize(
    ("values", "cutoff"),
    [([], 0.5), ([1], 0.5), ([1, -0.01], 0.5), ([0, float("nan")], 0.5), ([0, 1], 1.1)],
)
def test_reject_invalid_experiments(values, cutoff):
    with pytest.raises(ValueError):
        summarize(values, gold=False, cutoff=cutoff)
