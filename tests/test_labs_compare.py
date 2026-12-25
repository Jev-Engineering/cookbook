"""The 25 labs' scripted cases, through the CLI's comparison, and the notebooks' runs (#910).

The 50 scripted scenarios (25 labs, default and challenge) are the reference in
``tests/fixtures/lab_scenarios_baseline50.json``, a byte copy of what
``python -m jev_cookbook.labs --all --compare --json`` printed before the learner notebooks.
Each notebook calls the same ``run()`` for its default and challenge cases, so its results must
equal the matching rows: outcome, call count and details.
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from jev_cookbook.labs.__main__ import main
from jev_cookbook.labs.catalog import LABS

BASELINE = Path(__file__).resolve().parent / "fixtures" / "lab_scenarios_baseline50.json"


def compare_output() -> str:
    out = io.StringIO()
    with redirect_stdout(out):
        main(["--all", "--compare", "--json"])
    return out.getvalue()


@pytest.fixture(scope="module")
def rows() -> dict[tuple[str, str], dict]:
    data = json.loads(compare_output())
    return {(row["slug"], row["scenario"]): row for row in data}


def test_the_comparison_is_25_labs_with_two_scripted_scenarios_each(rows):
    data = json.loads(compare_output())
    assert len(data) == 50
    assert sorted({row["slug"] for row in data}) == sorted(lab.slug for lab in LABS)
    assert len({lab.slug for lab in LABS}) == 25
    for lab in LABS:
        assert sorted(s for (slug, s) in rows if slug == lab.slug) == ["challenge", "default"]
    assert {row["mode"] for row in data} == {"scripted"}
    assert all("trace" not in row for row in data)


def test_the_fifty_scripted_scenarios_are_byte_identical_to_the_baseline():
    assert compare_output() == BASELINE.read_text("utf-8")


@pytest.mark.parametrize("lab", LABS, ids=lambda lab: lab.slug)
@pytest.mark.parametrize("challenge", [False, True], ids=["default", "challenge"])
def test_a_notebook_run_matches_its_comparison_row(lab, challenge, rows):
    report = lab.run(challenge=challenge)
    row = rows[(lab.slug, "challenge" if challenge else "default")]
    assert report["outcome"] == row["outcome"]
    assert report["calls"] == row["calls"]
    assert report["details"] == row["details"]
