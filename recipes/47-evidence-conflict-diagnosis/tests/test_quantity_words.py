"""Pins the quantities recipe 47's prose writes as words.

Each test re-derives one quantity from the committed fixtures or helpers, compares it with a
literal written by hand, and checks that the notebook or README prose still states it, so a
fixture or helper edit that changes the count fails here instead of leaving the prose wrong.
"""

import inspect
import json
from datetime import date
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels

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


def _example(example_id: str):
    return next(e for e in load_inputs(RECIPE) if e.id == example_id)


def test_every_pair_is_two_excerpts():
    """The prose says each flagged pair is two source excerpts, so the entity case's two
    excerpts describe two different people."""
    for e in load_inputs(RECIPE):
        excerpts = [key for key in helpers.build_state(e.fields) if key.startswith("excerpt_")]
        assert len(excerpts) == 2
    _assert_phrases(
        notebook_prose(),
        [
            "has already flagged two source excerpts",
            "why do these two excerpts",
            "the same name, two different people",
            "the two excerpts describe two different people",
            "pair's two excerpts were generated",
        ],
    )
    assert "has already flagged two source excerpts" in readme_prose()


def test_every_pair_carries_two_raw_dates():
    """The notebook says each example carries two raw dates Python computes a relationship
    from."""
    for e in load_inputs(RECIPE):
        dates = [key for key in e.fields if key.startswith("as_of_")]
        assert len(dates) == 2
    _assert_phrases(
        notebook_prose(),
        ["and two raw dates", "computed from the two dates", "The two dates are eight days apart"],
    )


def test_the_entity_case_dates_are_eight_days_apart_and_one_excerpt_says_six_months():
    """The notebook says the entity case's dates are eight days apart and excerpt B says the
    person relocated six months ago."""
    fields = _example("demo-entity-01").fields
    gap = date.fromisoformat(fields["as_of_b"]) - date.fromisoformat(fields["as_of_a"])
    assert abs(gap.days) == 8
    assert helpers.compute_temporal_relationship(fields["as_of_a"], fields["as_of_b"]) == (
        helpers.SAME_PERIOD
    )
    assert "six months ago" in fields["excerpt_b"]
    prose = notebook_prose()
    assert "The two dates are eight days apart" in prose
    assert "relocated to Austin six months ago" in prose


def test_the_adversarial_case_estimates_about_five_million():
    """The notebook says the adversarial case's founder estimate is about five million."""
    excerpt = _example("demo-adversarial-01").fields["excerpt_a"]
    assert helpers._numbers_in(excerpt)[0] == 5
    assert "$5 million" in excerpt
    assert "about five million dollars" in notebook_prose()


def test_the_diagnosis_has_five_conflict_types_and_both_splits_cover_them():
    """The notebook says there are five explanations and both splits cover all five."""
    assert len(helpers.CONFLICT_TYPES) == 5
    assert len(helpers.build_questions()["conflict_type"].criteria) == 5
    labels = load_labels(RECIPE)
    for split in ("validation", "test"):
        covered = {labels[e.id] for e in load_inputs(RECIPE) if e.split == split}
        assert len(covered) == 5
    _assert_phrases(
        notebook_prose(),
        [
            "because the five explanations are exclusive",
            "Both splits cover all five conflict types",
            "balanced across all five conflict types",
            "on a pool balanced five ways",
        ],
    )


def test_the_structured_field_baseline_has_three_features():
    """The notebook says the structured-field baseline has three features; each one yields its
    own non-default answer over the committed fixtures, and none of them yields entity."""
    predicted = {helpers.structured_field_baseline(e.fields) for e in load_inputs(RECIPE)}
    from_features = predicted - {helpers.FACTUAL_DISAGREEMENT}
    assert from_features == {helpers.TIME, helpers.SCOPE, helpers.NOT_CONFLICTING}
    assert len(from_features) == 3
    prose = notebook_prose()
    assert "`structured_field_baseline`'s own three features" in prose
    assert "Its own three features cannot reach" in prose


def test_the_approximate_number_feature_compares_the_first_two_numbers():
    """The notebook says the approximate-number check reads a pair's first two numbers: the
    first number of each excerpt, and nothing after it."""
    base = {"as_of_a": "2024-01-01", "as_of_b": "2024-01-02", "subject_label": "x"}
    close_first = {
        **base,
        "excerpt_a": "About 100 units shipped, and 7 were returned.",
        "excerpt_b": "101 units shipped, and 900 were returned.",
    }
    far_first = {
        **base,
        "excerpt_a": "About 100 units shipped, and 7 were returned.",
        "excerpt_b": "900 units shipped, and 101 were returned.",
    }
    assert helpers.structured_field_baseline(close_first) == helpers.NOT_CONFLICTING
    assert helpers.structured_field_baseline(far_first) == helpers.FACTUAL_DISAGREEMENT
    compared = [helpers._numbers_in(close_first[k])[0] for k in ("excerpt_a", "excerpt_b")]
    assert len(compared) == 2
    assert "close enough in its first two numbers" in notebook_prose()


def test_two_baselines_are_built_from_the_fields_python_supplies():
    """The prose says two zero-request baselines are built from fields Python already supplies
    (the third, the majority class, reads only gold labels)."""
    from_fields = [
        name
        for name in dir(helpers)
        if name.endswith("_baseline")
        and next(iter(inspect.signature(getattr(helpers, name)).parameters)) == "fields"
    ]
    assert len(from_fields) == 2
    assert "two zero-request baselines built from fields Python already supplies" in (
        notebook_prose()
    )
    assert "and two zero-request baselines that show exactly" in readme_prose()
