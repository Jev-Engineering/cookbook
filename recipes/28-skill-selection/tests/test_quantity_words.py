"""Quantities the notebook and README state in words about this recipe's committed data and
structure, each re-derived from the fixtures, helpers or constants and checked against a
literal number, with the sentence that states it checked to still say so."""

import ast
import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _notebook_markdown():
    cells = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")


def _readme():
    return (RECIPE / "README.md").read_text("utf-8")


def _assert_phrases(notebook=(), readme=()):
    markdown = _notebook_markdown()
    for phrase in notebook:
        assert phrase in markdown, f"the notebook no longer says {phrase!r}"
    text = _readme()
    for phrase in readme:
        assert phrase in text, f"the README no longer says {phrase!r}"


def _judgments(task_examples, backend, questions):
    return [
        helpers.judgment_from_answer(
            e.fields["skill_id"],
            backend.decide(helpers.build_state(e.fields), questions)["relevance"],
        )
        for e in task_examples
    ]


def _frozen_margin_threshold(examples_by_task, backend, questions, labels):
    """The margin threshold the notebook freezes, selected on the `validation` pool."""
    validation = {t: exs for t, exs in examples_by_task.items() if exs[0].split == "validation"}
    judgments = {t: _judgments(exs, backend, questions) for t, exs in validation.items()}
    gold_best = {
        t: helpers.gold_best_skills({e.fields["skill_id"]: labels[e.id] for e in exs})
        for t, exs in validation.items()
    }
    safe, margin = helpers.pool_for_margin_selection(judgments, gold_best)
    return helpers.select_margin_threshold(safe, margin)


def _selections_by_task():
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    examples_by_task = helpers.group_by_task_id(load_inputs(RECIPE))
    threshold = _frozen_margin_threshold(examples_by_task, backend, questions, labels)
    return {
        task_id: helpers.select_skill(task_id, _judgments(exs, backend, questions), threshold)
        for task_id, exs in examples_by_task.items()
    }


def test_the_fixtures_hold_three_demo_tasks():
    """Three `demo` tasks are shown up close and never scored."""
    examples_by_task = helpers.group_by_task_id(load_inputs(RECIPE))
    demo_tasks = [t for t, exs in examples_by_task.items() if exs[0].split == "demo"]
    assert len(demo_tasks) == 3
    _assert_phrases(
        notebook=(
            "one relevance `Score` up close for three different tasks",
            "look at the typed answers for three tasks",
            "The three `demo` tasks shown earlier",
        ),
        readme=("three `demo` tasks (9 requests)",),
    )


def test_every_task_retrieves_three_candidate_skills():
    """Python retrieves three candidates for every task, so each task shown has three
    answers (one cell per candidate)."""
    assert helpers.CANDIDATES_PER_TASK == 3
    for task_id, exs in helpers.group_by_task_id(load_inputs(RECIPE)).items():
        assert len(exs) == 3, task_id
    _assert_phrases(
        notebook=(
            "Each task below retrieved three candidate skills",
            "the three cells show every candidate's answer",
        )
    )


def test_the_rule_has_two_review_checks_and_three_shapes():
    """`select_skill` sends a task to review for one of two separate reasons (the business
    cutoff, the margin), so the rule lands on three shapes, all three shown on the `demo`
    tasks."""
    selections = _selections_by_task()
    review_reasons = {s.reason for s in selections.values() if s.outcome == helpers.REVIEW}
    assert len(review_reasons) == 2
    demo_shapes = {(selections[t].outcome, selections[t].reason) for t in ("d01", "d02", "d03")}
    assert len(demo_shapes) == 3
    _assert_phrases(
        notebook=(
            "decides, with two separate checks",
            "then checks two things",
            "the three shapes this recipe's rule can land on",
            "hold the other two branches to",
        ),
        readme=(
            "the rule has two independent review branches",
            "either of two separate reasons",
        ),
    )


def test_the_tied_hard_case_has_two_equally_plausible_skills():
    """`v04` and `t04`, the hard case built for the margin check, each have exactly two
    candidates at the top gold level."""
    labels = load_labels(RECIPE)
    examples_by_task = helpers.group_by_task_id(load_inputs(RECIPE))
    tied = {}
    for task_id, exs in examples_by_task.items():
        if exs[0].split == "demo":
            continue
        best = helpers.gold_best_skills({e.fields["skill_id"]: labels[e.id] for e in exs})
        if len(best) > 1:
            tied[task_id] = len(best)
    assert tied["v04"] == 2
    assert tied["t04"] == 2
    _assert_phrases(
        notebook=(
            "two skills whose descriptions both plausibly fit the task",
            'the "two skills equally plausible" hard case',
        ),
        readme=("two skills whose descriptions are both genuinely plausible",),
    )


def test_the_ambiguous_demo_task_has_two_plausible_skills():
    """On the `demo` task `d02`, two candidates' stored answers clear the business cutoff and
    the third does not."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    exs = helpers.group_by_task_id(load_inputs(RECIPE))["d02"]
    plausible = [
        j for j in _judgments(exs, backend, questions) if j.level >= helpers.BUSINESS_CUTOFF
    ]
    assert len(plausible) == 2
    _assert_phrases(notebook=("two skills that are genuinely both plausible",))


def test_two_tests_delete_one_check_at_a_time():
    """`tests/test_helpers.py` holds two tests that each delete one check."""
    tree = ast.parse((RECIPE / "tests" / "test_helpers.py").read_text("utf-8"))
    names = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_deleting_")
    ]
    assert len(names) == 2
    _assert_phrases(notebook=("including two tests that delete one check at a time",))
