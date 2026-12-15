"""Quantities the notebook and README state in words, each re-derived from the committed
helpers, fixtures or fixture builder and held to the number the prose writes.

A number written as a word ("the three demo examples") is read by no numeral check, so each
test below derives the quantity from what the recipe actually holds, asserts the literal value,
and then asserts the prose still states that value in the same words.
"""

import importlib.util
import json
import re
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _flat(text):
    return re.sub(r"\s+", " ", text)


def _markdown():
    """Every markdown cell of the notebook, joined, with whitespace collapsed."""
    cells = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    return _flat(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def _readme():
    return _flat((RECIPE / "README.md").read_text("utf-8"))


def _build_fixtures():
    spec = importlib.util.spec_from_file_location(
        "recipe52_qw_builder", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_filter_question_has_two_options():
    assert len(helpers.build_questions()["keep"].criteria) == 2
    assert "The two options are exclusive" in _markdown()


def test_the_verdict_question_has_three_options():
    assert len(helpers.VERDICTS) == 3
    assert len(helpers.build_questions()["verdict"].criteria) == 3
    assert "whichever of the three options the verdict named" in _markdown()


def test_there_are_three_demo_examples():
    demo = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    assert len(demo) == 3
    assert "Applying the frozen threshold to the three demo examples" in _markdown()


def test_the_questions_split_into_two_requests():
    """Stage one (filter and rerank, together) and the verdict, which reads stage one's output."""
    groups = [set(helpers.stage_one_questions("full")), set(helpers.verdict_questions())]
    assert len(groups) == 2
    assert groups[0].isdisjoint(groups[1])
    assert groups[0] | groups[1] == set(helpers.build_questions())
    assert "the boundary between the two requests" in _markdown()


def test_the_hard_case_needs_two_facts():
    """The fixture builder's gold evidence for the demo claim d01 is two passages."""
    module = _build_fixtures()
    d01 = next(r for r in module.ROWS if r[0] == "d01")
    _verdict, evidence = d01[4]["gold"]
    assert evidence == ["d01-p2", "d01-p4"]
    assert len(evidence) == 2
    assert "the second of two facts a claim needs" in _readme()


def test_the_most_gold_evidence_a_claim_needs_is_two_passages():
    labels = load_labels(RECIPE)
    assert max(len(label["evidence"]) for label in labels.values()) == 2
    assert "a claim that only two passages show together" in _readme()
