"""Pins the quantities recipe 10's prose writes as words.

Each test re-derives one count from the committed helpers or fixtures, compares it with the
number written by hand, and checks that the notebook or the README still states it.
"""

import json
import re
from pathlib import Path

from jev_cookbook import NoulAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold, select_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
NOTEBOOK = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))


def _flat(text):
    return " ".join(text.split())


MARKDOWN = _flat(
    "\n".join("".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"] == "markdown")
)
CODE = ["".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"] == "code"]
README = _flat((RECIPE / "README.md").read_text(encoding="utf-8"))
BACKEND = get_backend(fixtures=responses_path(RECIPE))
QUESTIONS = helpers.build_questions()
(KEY,) = QUESTIONS
EXAMPLES = load_inputs(RECIPE)
LABELS = load_labels(RECIPE)


def _noul(example):
    return BACKEND.decide(helpers.build_state(example.fields), QUESTIONS)[KEY].noul


def _frozen():
    """The business threshold and the confidence gate, chosen on validation the way the
    notebook chooses them."""
    val = [e for e in EXAMPLES if e.split == "validation"]
    gold = [LABELS[e.id] for e in val]
    noul = [_noul(e) for e in val]
    threshold = select_threshold(gold, noul, objective="f1")
    raw_correct = [(n >= threshold) == g for n, g in zip(noul, gold, strict=True)]
    gate = select_confidence_threshold(raw_correct, noul_confidence(noul), min_coverage=0.80)
    return threshold, gate


def _up_close_ids():
    """The example ids the code cells of "One answer up close" look up."""
    ids, inside = [], False
    for cell in NOTEBOOK["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and source.startswith("## "):
            inside = source.startswith("## One answer up close")
        elif inside and cell["cell_type"] == "code":
            ids += re.findall(r'demo\["([^"]+)"\]|e\.id == "([^"]+)"', source)
    return [a or b for a, b in ids]


def test_four_answers_are_shown_up_close():
    assert len(_up_close_ids()) == 4
    assert "The notebook shows four typed answers up close" in MARKDOWN
    assert "look at four typed answers" in MARKDOWN
    assert "The notebook shows four typed answers up close" in README


def test_the_rule_decides_one_of_three_outcomes():
    threshold, gate = _frozen()
    outcomes = {
        helpers.check_relevance("P", NoulAnswer(p, Provenance.synthetic()), threshold, gate).outcome
        for p in (0.0, 0.5, 1.0)
    }
    assert len(outcomes) == 3
    assert "decides one of three outcomes for a pair" in MARKDOWN


def test_the_raw_business_decision_is_wrong_on_two_validation_pairs():
    threshold, _ = _frozen()
    val = [e for e in EXAMPLES if e.split == "validation"]
    wrong = [e for e in val if (_noul(e) >= threshold) != LABELS[e.id]]
    assert len(wrong) == 2
    assert "raw business decision is wrong on two pairs, not one" in MARKDOWN


def test_the_next_two_pairs_the_gate_would_exclude_were_right():
    threshold, gate = _frozen()
    val = [e for e in EXAMPLES if e.split == "validation"]
    at_the_gate = [e for e in val if round(noul_confidence([_noul(e)])[0], 2) == round(gate, 2)]
    assert len(at_the_gate) == 2
    assert all((_noul(e) >= threshold) == LABELS[e.id] for e in at_the_gate)
    assert "the next two pairs it would exclude" in MARKDOWN


def test_one_of_the_four_shown_pairs_goes_to_review_and_three_clear_the_gate():
    threshold, gate = _frozen()
    by_id = {e.id: e for e in EXAMPLES}
    ids = _up_close_ids()
    assert len(ids) == 4
    outcomes = [
        helpers.check_relevance(
            "P", NoulAnswer(_noul(by_id[i]), Provenance.synthetic()), threshold, gate
        ).outcome
        for i in ids
    ]
    assert outcomes.count(helpers.REVIEW) == 1
    assert len([o for o in outcomes if o != helpers.REVIEW]) == 3
    assert "from the four pairs decided just above" in MARKDOWN
    assert "the only one of the four that the gate actually routes to review" in MARKDOWN
    assert "the other three (including `v22-hard-wrong`) clear it" in MARKDOWN


def test_the_gate_grid_runs_from_zero_to_one_and_against_a_gate_of_zero():
    (grid,) = [c for c in CODE if "grid_answers" in c and "grid_ungated" in c]
    denominator, count = re.search(r"step / (\d+), .*for step in range\((\d+)\)", grid).groups()
    first, last = 0 / int(denominator), (int(count) - 1) / int(denominator)
    assert (first, last) == (0.0, 1.0)
    assert 'check_relevance("grid", a, threshold, 0.0)' in grid
    assert "values from zero to one with the frozen gate and with the gate set to zero" in MARKDOWN


def test_the_gate_excludes_three_test_pairs_the_raw_rule_had_right():
    threshold, gate = _frozen()
    reviewed = [e for e in EXAMPLES if e.split == "test" and noul_confidence([_noul(e)])[0] < gate]
    assert len(reviewed) == 4
    assert len([e for e in reviewed if (_noul(e) >= threshold) == LABELS[e.id]]) == 3
    assert "It also excludes three pairs the raw rule already had right" in MARKDOWN


def test_three_pairs_per_split_sit_close_to_an_even_split_with_mixed_gold_labels():
    threshold, _ = _frozen()
    for split in ("validation", "test"):
        close = [
            e
            for e in EXAMPLES
            if e.split == split
            and round(abs(_noul(e) - 0.5), 2) <= 0.10
            and (_noul(e) >= threshold) == LABELS[e.id]
        ]
        assert len(close) == 3, split
        assert len({LABELS[e.id] for e in close}) == 2, split
    assert "three pairs per split held close to an even split" in README
