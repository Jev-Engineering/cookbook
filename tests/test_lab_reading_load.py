"""Exercise condition scope, uncertain judgments and the raw counterfactual."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import reading_load
from jev_cookbook.labs.reading_load import replay, run
from tests.lab_checks import run_learner_path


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


# Notebook checks (#909): the prediction, the budget control, the feedback and the reset.
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "reading_load" / "notebook.ipynb"
ANSWER_TERMS = ("Split the game rule", "Review the dropped condition", "Rule fits the budget")
PREDICTION_OPTIONS = ("kept", "dropped")


def test_notebook_default_budget_matches_the_keyword_default():
    assert reading_load.run(budget=2) == reading_load.run()


def test_the_typed_requirement_in_the_notebook_matches_the_lab():
    # The notebook prints "ferry, clauses 1 to 3" as typed text. The lab must agree with it.
    for challenge in (False, True):
        history = reading_load.run(challenge=challenge)["details"]["history"]
        assert all("ferry" in history[number]["checked"] for number in range(3))
        assert "ferry" not in history[3]["checked"]


@pytest.mark.parametrize(
    "guess,message",
    [
        ("None", "No prediction yet"),
        ('"dropped"', "Not yet. Compare what the reader proposed at clause 3"),
        ('"kept"', "Right. The code gives this answer."),
    ],
    ids=["blank", "wrong", "right"],
)
def test_notebook_learner_path_for_each_prediction(tmp_path, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "run", guess=guess)["outputs"]
    assert message in outputs["rl-reveal"]
    assert "Split the game rule" in outputs["rl-reveal"]
    assert "Editor's requirement: ferry, clauses 1 to 3" in outputs["rl-input"]


@pytest.mark.parametrize(
    "budget,lines",
    [
        (
            "2",
            [
                "The default outcome is 'Split the game rule'.",
                "The challenge outcome is 'Review the dropped condition'.",
                "The challenge still exceeds the budget.",
            ],
        ),
        (
            "3",
            [
                "The default outcome is 'Rule fits the budget'.",
                "The challenge outcome is 'Review the dropped condition'.",
                "Neither run exceeds the budget now.",
            ],
        ),
        (
            "4",
            [
                "The default outcome is 'Rule fits the budget'.",
                "The challenge outcome is 'Review the dropped condition'.",
                "Neither run exceeds the budget now.",
            ],
        ),
    ],
    ids=["original-2", "shipped-3", "invited-4"],
)
def test_notebook_each_budget_feedback_follows_the_computed_result(tmp_path, budget, lines):
    outputs = run_learner_path(
        NOTEBOOK, tmp_path / budget, guess='"kept"', edits={"BUDGET = 3": f"BUDGET = {budget}"}
    )["outputs"]
    for line in lines:
        assert line in outputs["rl-feedback"]
    assert "The reset matches the first reveal." in outputs["rl-reset"]
