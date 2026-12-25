"""Exercise condition scope, uncertain judgments and the raw counterfactual."""

from __future__ import annotations

import itertools
from itertools import product
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import reading_load
from jev_cookbook.labs.reading_load import read_clauses, replay, run
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import enable_live, live_lab, route_capped, route_run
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


# Live route (#915 part 2): typed judgments for each idea at each clause. A judgment is a
# probability for active, background and unknown. The scripted challenge is a scripted control.

DEFAULT_ACTIVE = [{"ferry"}, {"ferry", "island"}, {"ferry", "island", "pawn"}, {"timer"}]
CHALLENGE_ACTIVE = [{"ferry"}, {"ferry", "island"}, {"island", "pawn"}, {"timer"}]


def judge(active_by_clause, **overrides):
    """Typed judgments. ``active_by_clause`` gives the ideas judged active at each clause.

    ``overrides`` maps ``"<clause>:<idea>"`` to a full probability dict over the three labels.
    """

    def respond(state, questions):
        clause = len(state["clauses"])
        out = {}
        for name in questions:
            key = f"{clause}:{name}"
            if key in overrides:
                out[name] = overrides[key]
            elif name in active_by_clause[clause - 1]:
                out[name] = {"active": 0.9, "background": 0.05, "unknown": 0.05}
            else:
                out[name] = {"active": 0.05, "background": 0.9, "unknown": 0.05}
        return out

    return respond


def test_live_route_matches_both_scripted_controls(monkeypatch):
    enable_live(monkeypatch)
    default, _, service = route_run("reading_load", judge(DEFAULT_ACTIVE))
    assert default["outcome"] == "Split the game rule"
    assert default["calls"] == len(service.calls) == 4
    challenge, _, service = route_run("reading_load", judge(CHALLENGE_ACTIVE), challenge=True)
    assert challenge["outcome"] == "Review the dropped condition"
    assert challenge["calls"] == len(service.calls) == 4
    assert challenge["details"]["history"][2]["restored"] == ["ferry"]


def test_unexpected_background_for_the_ferry_at_clause_two_is_a_dropped_condition(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = route_run(
        "reading_load",
        judge(DEFAULT_ACTIVE, **{"2:ferry": {"active": 0.05, "background": 0.9, "unknown": 0.05}}),
    )
    assert evidence["outcome"] == "Review the dropped condition"
    assert evidence["details"]["history"][1]["restored"] == ["ferry"]
    assert len(service.calls) == 4


def test_an_uncertain_ferry_is_a_review_item_not_a_dropped_condition(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = route_run(
        "reading_load",
        judge(DEFAULT_ACTIVE, **{"1:ferry": {"active": 0.5, "background": 0.25, "unknown": 0.25}}),
    )
    assert evidence["outcome"] == "Review uncertain ideas. Over budget once required ideas are kept"
    assert evidence["details"]["history"][0]["unknown"] == ["ferry"]
    assert len(service.calls) == 4


def test_a_dropped_condition_and_an_uncertain_idea_are_both_named(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = route_run(
        "reading_load",
        judge(
            CHALLENGE_ACTIVE,
            **{"4:timer": {"active": 0.3, "background": 0.3, "unknown": 0.4}},
        ),
        challenge=True,
    )
    assert evidence["outcome"] == (
        "Review the dropped condition. Uncertain ideas wait for review too"
    )
    assert evidence["details"]["history"][3]["unknown"] == ["timer"]


@pytest.mark.parametrize(
    ("probability", "label"),
    [(0.50, "unknown"), (0.51, "active")],
)
def test_majority_cutoff_is_strict_on_the_live_route(monkeypatch, probability, label):
    enable_live(monkeypatch)
    rest = (1 - probability) / 2
    spec = {"active": probability, "background": rest, "unknown": rest}
    evidence, _, service = route_run("reading_load", judge(DEFAULT_ACTIVE, **{"1:ferry": spec}))
    assert evidence["details"]["history"][0]["unknown"] == (["ferry"] if label == "unknown" else [])
    assert len(service.calls) == 4


def test_request_cap_stops_at_the_third_clause(monkeypatch):
    enable_live(monkeypatch)
    report, service = route_capped(
        "reading_load", judge(DEFAULT_ACTIVE), challenge=False, max_requests=2
    )
    assert report.stop is not None and report.stop.reason == "budget exhausted"
    assert report.stop.decisions == len(service.calls) == 2


def test_an_empty_passage_makes_no_request(monkeypatch):
    enable_live(monkeypatch)
    judgments, service = live_lab(
        "reading_load-empty",
        judge(DEFAULT_ACTIVE),
        lambda backend: read_clauses(Trial(backend, None), []),
    )
    assert judgments == [] and service.calls == []


# Every label mix for the four clauses (ferry, island, pawn, timer: 10 judgments, 3**10 mixes).
# Each outcome sentence is checked against what the replay itself shows.
ALL_IDEAS = [
    ("ferry", 1),
    ("island", 2),
    ("pawn", 3),
    ("timer", 4),
]
LABELS = ("active", "background", "unknown")


def _mixes():
    slots = [(clause, name) for name, first in ALL_IDEAS for clause in range(first, 5)]
    for combo in itertools.product(LABELS, repeat=len(slots)):
        judgments = [{} for _ in range(4)]
        for (clause, name), label in zip(slots, combo, strict=True):
            judgments[clause - 1][name] = label
        yield judgments


def test_every_label_mix_gets_an_outcome_that_matches_its_replay():
    from jev_cookbook.labs.reading_load import outcome_for, replay

    seen = set()
    for judgments in _mixes():
        details = replay(judgments, required={"ferry": (1, 3)}, budget=2)
        outcome = outcome_for(judgments, details)
        seen.add(outcome)
        dropped = any(judgments[c]["ferry"] == "background" for c in range(3))
        uncertain = any(label == "unknown" for row in judgments for label in row.values())
        # Independent of the lab's own replay: what the rule keeps at each clause.
        over = any(
            len(
                {n for n, label in row.items() if label == "active"}
                | ({"ferry"} if c < 3 else set())
            )
            > 2
            for c, row in enumerate(judgments)
        )
        assert bool(details["over_budget"]) == over
        assert ("Review the dropped condition" in outcome) == dropped
        assert ("Over budget once required ideas are kept" in outcome) == (
            uncertain and over and not dropped
        )
        assert ("Split the game rule" == outcome) == (not dropped and not uncertain and over)
        assert ("Rule fits the budget" == outcome) == (not dropped and not uncertain and not over)
        assert "judged active" not in outcome
    assert seen == {
        "Review the dropped condition",
        "Review the dropped condition. Uncertain ideas wait for review too",
        "Review uncertain ideas",
        "Review uncertain ideas. Over budget once required ideas are kept",
        "Split the game rule",
        "Rule fits the budget",
    }


def test_required_ferry_counts_toward_budget_even_when_judged_unknown():
    from jev_cookbook.labs.reading_load import outcome_for, replay

    # Clause 3: ferry unknown (kept by Python), island and pawn active. Two ideas are judged
    # active and the budget is two, but the rule keeps three.
    judgments = [
        {"ferry": "active"},
        {"ferry": "active", "island": "active"},
        {"ferry": "unknown", "island": "active", "pawn": "active"},
        {"timer": "active"},
    ]
    details = replay(judgments, required={"ferry": (1, 3)}, budget=2)
    assert details["over_budget"] == [3]
    assert outcome_for(judgments, details) == (
        "Review uncertain ideas. Over budget once required ideas are kept"
    )
