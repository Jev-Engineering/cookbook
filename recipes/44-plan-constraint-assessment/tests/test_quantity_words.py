"""Pins the quantities recipe 44's prose writes as words.

Each test re-derives one quantity from the committed fixtures or helpers, compares it with a
literal written by hand, and checks that the notebook or README prose still states it, so a
fixture or helper edit that changes the count fails here instead of leaving the prose wrong.
"""

import inspect
import itertools
import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import (
    pool_label_decisions,
    select_confidence_threshold,
    select_threshold,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _squash(text: str) -> str:
    return " ".join(text.split())


def notebook_prose() -> str:
    """Every markdown cell of the notebook, joined, with runs of whitespace collapsed."""
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"]
    return _squash("\n".join(cells))


def readme_prose() -> str:
    return _squash((RECIPE / "README.md").read_text(encoding="utf-8"))


def _assert_phrases(prose: str, phrases: list[str]) -> None:
    missing = [phrase for phrase in phrases if phrase not in prose]
    assert not missing, f"no longer stated: {missing}"


def _answers() -> dict:
    """Every stored answer, keyed by example id, replayed through the current questions."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    return {
        e.id: backend.decide(helpers.build_state(e.fields), questions) for e in load_inputs(RECIPE)
    }


def _noul(answer) -> dict[str, float]:
    return {c: answer[c].noul for c in helpers.CONSTRAINTS}


def test_every_plan_is_assessed_against_four_constraints():
    """The prose says the user states four constraints and one request asks four propositions."""
    assert len(helpers.CONSTRAINTS) == 4
    assert len(helpers.build_questions()) == 4
    for answer in _answers().values():
        assert len(_noul(answer)) == 4
    _assert_phrases(
        notebook_prose(),
        [
            "the user has stated four constraints",
            "Two of the four are comparisons of quantities",
            "All four propositions about one plan are asked together",
            "never asks the model to weigh the four against each other",
            "composes the four answers into exactly one of three outcomes",
            "one plan's four typed answers",
            "the same four question definitions",
            "(all four constraint propositions",
            "decisions, four per plan",
            "Four independent propositions describe the same plan",
            "They stay four separate",
            "any subset of the four at once",
            "so the same four serve every plan",
            "Two of the four are not judgments",
            "every plan keeps four independent propositions",
            "Jev supplies four probabilities",
            "composes the four into one outcome",
            "the same objective for all four",
            "from all four constraints' pooled",
            "every request here carries four independent propositions",
            "None of the four is saturated",
            "the same four business-tag decisions",
            "the same four gold constraint labels",
            "exactly one of the four constraints",
            "the lowest of the four constraints' own confidence",
        ],
    )
    _assert_phrases(
        readme_prose(),
        [
            "carries four of the user's own constraints",
            "all four together in one request",
            "weigh the four against each other",
            "Two of the four, budget and timeline",
            "so every plan keeps four independent propositions",
            "composes the four answers into exactly one of three outcomes",
        ],
    )


def test_three_constraints_remain_beside_any_one():
    """The prose says one violation counts however clean the other three constraints read."""
    others = [c for c in helpers.CONSTRAINTS if c != helpers.VENDOR]
    assert len(others) == 3
    _assert_phrases(
        notebook_prose(),
        [
            "holding the other three confidently clear",
            "confidently clear on three constraints",
        ],
    )
    assert "however clean the other three read" in readme_prose()


def test_two_of_the_constraints_are_checks_python_computes():
    """The prose says Python computes two of the checks and Jev judges the other two."""
    examples = load_inputs(RECIPE)
    for e in examples:
        computed = helpers.computed_checks(e.fields)
        assert len(computed) == 2
        assert len(helpers.build_state(e.fields)["computed_checks"]) == 2
    judged = [
        c for c in helpers.CONSTRAINTS if c not in helpers.computed_checks(examples[0].fields)
    ]
    assert len(judged) == 2
    _assert_phrases(
        notebook_prose(),
        [
            "Two of the four are comparisons of quantities",
            "and two checks Python computed",
            "Two of the four are not judgments",
            "so these two add no judgment of their own",
            "ask Jev about the other two",
            "The stored answers for these two are synthetic readbacks",
            "(two of them readbacks of comparisons",
            "since those two comparisons are Python's",
        ],
    )
    _assert_phrases(
        readme_prose(),
        [
            "Two of the four, budget and timeline",
            "Those two propositions are therefore pure readbacks",
            "Jev's own judgment is the other two",
        ],
    )


def test_the_composed_rule_has_three_outcomes():
    """The prose says the rule composes the answers into exactly one of three outcomes."""
    thresholds = dict.fromkeys(helpers.CONSTRAINTS, 0.5)
    outcomes = {
        helpers.decide(dict(zip(helpers.CONSTRAINTS, values, strict=True)), thresholds, 0.5).outcome
        for values in itertools.product((0.02, 0.5, 0.98), repeat=len(helpers.CONSTRAINTS))
    }
    assert len(outcomes) == 3
    assert "into exactly one of three outcomes" in notebook_prose()
    assert "into exactly one of three outcomes" in readme_prose()


def test_three_zero_request_baselines_two_of_which_always_answer():
    """The prose says three baselines cost no request, and two of them always answer."""
    baselines = [
        getattr(helpers, name)
        for name in dir(helpers)
        if name.endswith("_outcome") and name != "gold_outcome"
    ]
    assert len(baselines) == 3
    # A baseline that takes no argument cannot read a plan, so it cannot need a request.
    assert all(not inspect.signature(fn).parameters for fn in baselines)
    always_answer = [fn for fn in baselines if fn() != helpers.REVIEW]
    assert len(always_answer) == 2
    _assert_phrases(
        notebook_prose(),
        [
            "Three baselines with zero model requests",
            "All three cost zero model requests",
            "and all three are compared against the real rule",
            "against all three zero-request baselines",
            "three zero-request baselines, at their own coverage",
            "by one of the two zero-request baselines",
        ],
    )
    assert "the three zero-request baseline comparisons" in readme_prose()


def test_the_two_demo_answers_read_as_the_prose_says():
    """The notebook says the flagged demo plan's other three answers read low, and all four of
    the clean demo plan's answers do."""
    answers = _answers()
    flag = _noul(answers["d01-flag"])
    assert flag[helpers.BUDGET] > 0.9
    low_others = [c for c, p in flag.items() if c != helpers.BUDGET and p < 0.12]
    assert len(low_others) == 3
    clean_low = [c for c, p in _noul(answers["d02-clean"]).items() if p < 0.12]
    assert len(clean_low) == 4
    prose = notebook_prose()
    assert "the other three read low and confident" in prose
    assert "All four propositions read low and confident" in prose


def test_the_stateful_case_has_three_purchases_the_first_two_spending():
    """The notebook says three successive purchases run against one budget, and the third is
    over its limit because the first two already spent most of it."""
    sequence = sorted(
        (e for e in load_inputs(RECIPE) if e.split == "demo" and "-seq" in e.id),
        key=lambda e: e.id,
    )
    assert len(sequence) == 3
    checks = [helpers.budget_check(e.fields["cost"], e.fields["budget_limit"]) for e in sequence]
    assert checks == [helpers.BUDGET_WITHIN, helpers.BUDGET_WITHIN, helpers.BUDGET_OVER]
    spent = [e for e in sequence[:-1] if e.fields["cost"] > 0]
    assert len(spent) == 2
    prose = notebook_prose()
    assert "propose three successive purchases" in prose
    assert "because the first two already spent most of the budget" in prose


def test_two_confidently_wrong_test_answers_reject_clean_plans():
    """The README says two confidently wrong answers wrongly reject clean test plans."""
    answers = _answers()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    validation = [e for e in examples if e.split == "validation"]
    val_gold = {c: [labels[e.id][c] for e in validation] for c in helpers.CONSTRAINTS}
    val_noul = {c: [answers[e.id][c].noul for e in validation] for c in helpers.CONSTRAINTS}
    thresholds = {
        c: select_threshold(val_gold[c], val_noul[c], objective="f1") for c in helpers.CONSTRAINTS
    }
    correct, confidence, _keys = pool_label_decisions(
        [e.id for e in validation], list(helpers.CONSTRAINTS), val_gold, val_noul, thresholds
    )
    gate = select_confidence_threshold(correct, confidence, min_coverage=0.95)
    wrongly_rejected = [
        e.id
        for e in examples
        if e.split == "test"
        and helpers.decide(_noul(answers[e.id]), thresholds, gate).outcome == helpers.INELIGIBLE
        and helpers.gold_outcome(labels[e.id]) == helpers.ELIGIBLE
    ]
    assert len(wrongly_rejected) == 2
    assert "two confidently wrong answers wrongly reject clean plans" in readme_prose()
