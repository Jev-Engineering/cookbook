"""Pins the quantities recipe 84's notebook and README state in words.

Each test re-derives one quantity from the committed fixtures, helpers, notebook code or stored
answers, checks it against a number written here by hand, and checks that the prose still states
that number in the same words, so neither side can drift without a failing test.
"""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
EXAMPLES = load_inputs(RECIPE)
LABELS = load_labels(RECIPE)
QUESTIONS = helpers.build_questions()
CELLS = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]


def _normalize(text):
    return " ".join(text.replace("`", "").split())


NOTEBOOK = _normalize(
    "\n".join("".join(c["source"]) for c in CELLS if c["cell_type"] == "markdown")
)
README = _normalize((RECIPE / "README.md").read_text("utf-8"))


def code(cell_id):
    return "".join(next(c for c in CELLS if c.get("id") == cell_id)["source"])


def test_the_first_request_asks_two_questions_and_each_check_four():
    assert len(QUESTIONS["locate"]) == 2
    assert len(QUESTIONS["edges"]) == len(helpers.EDGES) == 4
    assert "asks two independent questions together" in NOTEBOOK
    assert "asks four Noul questions together, one per crop edge" in NOTEBOOK
    assert "The four edge questions go together in every later request" in NOTEBOOK
    assert "The four edge answers then say which way the rectangle has to grow" in NOTEBOOK
    assert "if any of the four edge answers is below the edge gate" in NOTEBOOK
    assert "one gate shared by all four edges" in NOTEBOOK
    assert "asks two independent questions together" in README
    assert "asks four independent Noul questions together, one per crop edge" in README
    assert "shared by the four edge answers" in README


def test_two_requests_worth_of_questions():
    assert list(QUESTIONS) == ["locate", "edges"]
    assert "Two requests' worth of questions." in NOTEBOOK


def test_five_propositions():
    nouls = [
        q for asked in QUESTIONS.values() for q in asked.values() if q.to_dict()["type"] == "noul"
    ]
    assert len(nouls) == 5
    assert "Each of the five Noul propositions" in NOTEBOOK
    assert "each of the five propositions true and false" in README


def test_the_retry_limit_size_limit_and_aspect():
    assert helpers.MAX_CHECKS == 3
    assert helpers.MAX_GROWTH == 3.0
    assert helpers.MAX_ASPECT == 4
    assert "at most three times, and never lets the rectangle grow past three times" in NOTEBOOK
    assert "when this was the third check (the retry limit)" in NOTEBOOK
    assert "more than three times its first width or height (the size limit)" in NOTEBOOK
    assert "never more than four times as long as it is wide" in NOTEBOOK
    assert "the retry limit (three edge checks)" in README
    assert "the size limit (three times the first rectangle's width or height)" in README


def test_two_gates_and_two_localization_reports():
    assert code("python-rule").count("select_confidence_threshold(") == 2
    assert code("evaluation").count("localization_report(") == 2
    assert "Two thresholds decide when an answer is acted on" in NOTEBOOK
    assert "Two [confidence gates](../../docs/glossary.md#confidence-gate), one for" in README
    assert "two localization reports over every test picture" in README


def test_twenty_nine_pictures():
    assert len(EXAMPLES) == 29
    by_split = {
        name: sum(e.split == name for e in EXAMPLES) for name in ("validation", "test", "demo")
    }
    assert by_split == {"validation": 12, "test": 16, "demo": 1}
    assert "Twenty-nine pictures are far too few" in NOTEBOOK


def test_a_fix_that_needs_two_checks():
    labels = LABELS
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    validation = [e for e in EXAMPLES if e.split == "validation"]
    checks = [helpers.verify(backend, e.fields["image"], 0.0, 0.0) for e in validation]
    gold = [labels[e.id] for e in validation]
    presence_gate = select_confidence_threshold(
        *helpers.presence_pool(checks, gold), target_accuracy=1.0
    )
    edge_gate = select_confidence_threshold(*helpers.edge_pool(checks, gold), target_accuracy=1.0)
    test = [e for e in EXAMPLES if e.split == "test"]
    fixed = [
        e.id
        for e in test
        if (
            found := helpers.verify(backend, e.fields["image"], presence_gate, edge_gate)
        ).result.kind
        == "located"
        and len(found.checks) == 2
    ]
    assert fixed
    assert "a fix that needs two checks" in NOTEBOOK
