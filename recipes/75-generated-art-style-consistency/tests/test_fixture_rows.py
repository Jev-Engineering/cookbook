"""The fixture rows: the gold levels committed in labels.jsonl are the ones derived from what each
row draws, and the hard cases the notebook names sit where the notebook says they do."""

import importlib.util
import json
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parent.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load("recipe75_build_fixtures_rows", RECIPE / "build_fixtures.py")
helpers = build.helpers
ROWS = {row[0]: row for row in build.ROWS}


def _labels():
    with open(RECIPE / "fixtures" / "labels.jsonl", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {row["id"]: row["label"] for row in rows}


def share(ident):
    return helpers.off_palette_share(build.draw(ROWS[ident], flat=True).image)


def test_thirteen_validation_and_thirteen_test_rows_and_one_demo():
    splits = [row[1] for row in build.ROWS]
    assert (splits.count("validation"), splits.count("test"), splits.count("demo")) == (13, 13, 1)


def test_committed_labels_are_the_levels_derived_from_the_drawing():
    labels = _labels()
    labelled = {ident for ident, row in ROWS.items() if row[1] != "demo"}
    assert set(labels) == labelled
    for ident in sorted(labelled):
        assert labels[ident] == build.gold_levels(ROWS[ident]), ident


@pytest.mark.parametrize(("ident", "under_half"), [("v04", True), ("v05", True), ("t12", False)])
def test_palette_boundary_rows_fall_on_the_stated_side_of_one_half(ident, under_half):
    value = share(ident)
    assert 0.45 < value < 0.55, (ident, value)
    assert (value < 0.5) is under_half, (ident, value)
    assert build.gold_levels(ROWS[ident])[helpers.PALETTE] == (2 if under_half else 1)


def levels(ident):
    gold = build.gold_levels(ROWS[ident])
    return tuple(gold[c] for c in helpers.CRITERIA)


@pytest.mark.parametrize(
    ("ident", "expected"),
    [
        ("v01", (3, 3, 3)),
        ("v02", (3, 3, 3)),
        ("t01", (3, 3, 3)),
        ("t02", (3, 3, 3)),
        ("v06", (0, 3, 3)),
        ("v09", (3, 0, 3)),
        ("v13", (3, 3, 0)),
        ("t11", (2, 2, 2)),
        ("v10", (3, 2, 3)),
        ("t06", (3, 2, 3)),
        ("v11", (3, 3, 2)),
        ("v12", (3, 3, 1)),
    ],
)
def test_the_hard_cases_have_the_levels_the_notebook_states(ident, expected):
    assert levels(ident) == expected


def test_the_all_consistent_rows_use_three_different_layouts():
    assert {ROWS[i][2] for i in ("v01", "v02", "t01", "t02")} == {"A", "B", "C"}


def test_faint_grain_is_drawn_and_still_counts_as_marked():
    for ident in ("v10", "t06"):
        marks = ROWS[ident][6]
        assert marks.count("f") == 1 and set(marks) == {".", "f"}
        assert build.gold_levels(ROWS[ident])[helpers.SURFACE] == 2
