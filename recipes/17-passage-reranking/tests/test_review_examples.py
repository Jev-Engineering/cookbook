"""Run the notebook's review display on the default replay and the looser gate exercise."""

import json
from pathlib import Path

import pytest

from jev_cookbook import ReplayBackend, load_helpers
from jev_cookbook.evaluation import (
    exact_agreement,
    mean_absolute_error,
    score_level,
    select_confidence_threshold,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split

RECIPE = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "target, expected_gate, reviews",
    [(1.0, 0.56, (3, 2)), (0.90, 0.06, (0, 0))],
)
def test_review_example_follows_each_split(capsys, target, expected_gate, reviews):
    helpers = load_helpers(RECIPE)
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    questions = helpers.build_questions()
    backend = ReplayBackend.from_json(responses_path(RECIPE))

    def decide(example):
        return backend.decide(helpers.build_state(example.fields), questions)["relevance"]

    val_examples = select_split(examples, "validation")
    val_answers = [decide(e) for e in val_examples]
    val_gold = [labels[e.id] for e in val_examples]
    gate = select_confidence_threshold(
        [score_level(a) == g for a, g in zip(val_answers, val_gold, strict=True)],
        [a.confidence for a in val_answers],
        target_accuracy=target,
    )
    assert gate == pytest.approx(expected_gate)
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    cell = next(c for c in cells if c["id"] == "evaluation-rule")
    namespace = {
        "helpers": helpers,
        "examples": examples,
        "labels": labels,
        "decide": decide,
        "val_examples": val_examples,
        "val_answers": val_answers,
        "val_gold": val_gold,
        "gate": gate,
        "select_split": select_split,
        "exact_agreement": exact_agreement,
        "mean_absolute_error": mean_absolute_error,
        "selection": " [selection]",
        "check": " [check]",
    }
    exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
    blocks = capsys.readouterr().out.split("\ntest, ")
    for block, count, passage, suffix in zip(
        blocks, reviews, ("KB-103", "KB-211"), (" [selection] [check]", " [check]"), strict=True
    ):
        assert f"review: {count} of 20{suffix}" in block
        assert "mean absolute error:" in block
        if count:
            assert (
                f"e.g. {passage}: level 1 -> review (confidence below the threshold){suffix}"
                in block
            )
            assert "No passage" not in block
        else:
            assert f"No passage went to review.{suffix}" in block
            assert "e.g." not in block
