"""Exercise the notebook's review examples on the stored candidate judgments."""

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
from jev_cookbook.fixtures import load_inputs, load_labels, load_responses, select_split

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


@pytest.mark.parametrize(
    ("floor", "gate", "validation_reviews", "test_reviews"),
    [(0.8, 0.48, 4, 3), (0.96, 0.28, 1, 0), (1.0, 0.0, 0, 0)],
)
def test_evaluation_shows_a_real_review_only_when_that_split_has_one(
    floor, gate, validation_reviews, test_reviews, capsys
):
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    backend = ReplayBackend(load_responses(RECIPE))
    questions = helpers.build_questions()

    def decide(example):
        return backend.decide(helpers.build_state(example.fields), questions)["relevance"]

    val = select_split(examples, "validation")
    answers = [decide(e) for e in val]
    gold = [labels[e.id] for e in val]
    selected = select_confidence_threshold(
        [score_level(a) == g for a, g in zip(answers, gold, strict=True)],
        [a.confidence for a in answers],
        min_coverage=floor,
    )
    assert selected == pytest.approx(gate)

    scope = {
        "helpers": helpers,
        "examples": examples,
        "labels": labels,
        "select_split": select_split,
        "decide": decide,
        "val_examples": val,
        "val_answers": answers,
        "val_gold": gold,
        "GATE": selected,
        "exact_agreement": exact_agreement,
        "mean_absolute_error": mean_absolute_error,
        "selection": " (a selection step, not a reported result)",
        "check": " (a pipeline check, not a Jev result)",
    }
    cells = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    sources = {cell["id"]: "".join(cell["source"]) for cell in cells}
    for split, count in (("validation", validation_reviews), ("test", test_reviews)):
        name = f"evaluation-{split}"
        exec(compile(sources[name], name, "exec"), scope)
        output = capsys.readouterr().out
        suffix = (scope["selection"] if split == "validation" else "") + scope["check"]
        results = scope["val_results" if split == "validation" else "test_results"]
        reviews = [r for r in results if r.outcome == helpers.REVIEW]
        assert len(reviews) == count
        assert f"review: {count} of {len(results)}{suffix}" in output
        assert "mean absolute error:" in output
        if reviews:
            first = reviews[0]
            assert (
                f"e.g. {first.test_id}: level {first.level} -> review ({first.reason}){suffix}"
                in output
            )
            assert "No candidates" not in output
        else:
            assert "e.g." not in output
            assert f"No candidates sent to review.{suffix}" in output
