"""Exercise condition scope, uncertain judgments and the raw counterfactual."""

from __future__ import annotations

from itertools import product

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.reading_load import replay, run


def test_only_introduced_ideas_are_judged_and_the_budget_is_inclusive():
    result = run()
    assert result["calls"] == 4
    assert [len(step["questions"]) for step in result["trace"]] == [1, 2, 3, 4]
    assert result["trace"][0]["state"] == {"clauses": ["If the ferry is running,"]}
    assert result["outcome"] == "Split the game rule"
    assert result["details"]["budget"] == 2
    assert result["details"]["over_budget"] == [3]
    history = result["details"]["history"]
    assert [len(step["checked"]) for step in history] == [1, 2, 3, 1]
    assert all(not step["restored"] for step in history)


def test_premature_release_hides_the_only_breach_until_replay():
    result = run(challenge=True)
    assert result["outcome"] == "Review the dropped condition"
    history = result["details"]["history"]
    assert [len(step["proposed"]) for step in history] == [1, 2, 2, 1]
    assert history[2]["restored"] == ["ferry"]
    assert history[2]["checked"] == ["ferry", "island", "pawn"]
    assert history[3]["checked"] == ["timer"]
    assert result["details"]["over_budget"] == [3]


def test_injected_judgments_can_move_an_unguarded_idea_to_background():
    def script(state, questions, rng):
        clause = len(state["clauses"])
        active = [{"ferry"}, {"ferry", "island"}, {"ferry", "pawn"}, {"timer"}][clause - 1]
        return {name: "active" if name in active else "background" for name in questions}

    result = run(challenge=True, backend=ScriptedBackend(script))
    assert result["outcome"] == "Rule fits the budget"
    assert result["details"]["over_budget"] == []


@pytest.mark.parametrize("uncertain", ["unknown", {"active": 1, "background": 1}])
def test_ambiguity_cannot_clear_the_rule_even_if_known_ideas_fit(uncertain):
    def script(state, questions, rng):
        labels = dict.fromkeys(questions, "background")
        if len(state["clauses"]) <= 3:
            labels["ferry"] = "active"
        if len(state["clauses"]) == 3:
            labels["pawn"] = uncertain
        return labels

    result = run(backend=ScriptedBackend(script))
    assert result["outcome"] == "Review uncertain ideas"
    assert result["details"]["history"][2]["unknown"] == ["pawn"]
    assert result["details"]["over_budget"] == []


def test_two_overlapping_lifetimes_preserve_the_union_for_every_release_pattern():
    for labels in product(("active", "background", "unknown"), repeat=4):
        rows = [{"a": label, "b": "background"} for label in labels]
        result = replay(rows, required={"a": (1, 3), "b": (2, 4)}, budget=1)
        checked = [step["checked"] for step in result["history"]]
        last = ["a", "b"] if labels[-1] == "active" else ["b"]
        assert checked == [["a"], ["a", "b"], ["a", "b"], last]
        assert result["over_budget"] == ([2, 3, 4] if len(last) == 2 else [2, 3])


@pytest.mark.parametrize("span", [(0, 1), (2, 1), (1, 3), (1, 1.5), (True, 2)])
def test_invalid_scope_cannot_silently_shorten_a_lifetime(span):
    with pytest.raises(ValueError, match="Invalid clause range"):
        replay([{"a": "active"}] * 2, required={"a": span}, budget=1)


def test_missing_judgment_is_a_contract_failure():
    with pytest.raises(ValueError, match="Missing required judgment at clause 2"):
        replay([{"a": "active"}, {}], required={"a": (1, 2)}, budget=2)
