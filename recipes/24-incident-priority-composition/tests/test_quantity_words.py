"""Quantities the notebook and README state in words, each re-derived from the committed fixtures
and helpers and pinned to its literal value, together with the sentence that states it."""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _flat(text):
    return " ".join(text.split())


def _notebook():
    return json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))


def _markdown():
    cells = _notebook()["cells"]
    return _flat(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def _code():
    return ["".join(c["source"]) for c in _notebook()["cells"] if c["cell_type"] == "code"]


def _readme():
    return _flat((RECIPE / "README.md").read_text(encoding="utf-8"))


def _examples():
    return {e.id: e for e in load_inputs(RECIPE)}


def _decisions():
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    decisions = {}
    for e in load_inputs(RECIPE):
        result = backend.decide(helpers.build_state(e.fields), questions)
        decisions[e.id] = (result["business_impact"], result["urgency"])
    return decisions


def _gold_priority(labels, example_id):
    label = labels[example_id]
    return helpers.PRIORITY_MATRIX[(label["impact"], label["urgency"])]


def _test_results():
    labels = load_labels(RECIPE)
    decisions = _decisions()
    val = select_split(load_inputs(RECIPE), "validation")
    threshold = select_confidence_threshold(
        [
            helpers.categorize(*decisions[e.id]).priority == _gold_priority(labels, e.id)
            for e in val
        ],
        [helpers.gate_confidence(*decisions[e.id]) for e in val],
        target_accuracy=1.0,
    )
    test = select_split(load_inputs(RECIPE), "test")
    return test, helpers.compose_split(test, decisions, threshold)


def test_jev_answers_two_independent_questions():
    assert len(helpers.build_questions()) == 2
    answers = _decisions()["d01-divergent"]
    assert len(answers) == 2
    markdown = _markdown()
    for phrase in (
        "answers two independent `Score` questions about it in a single request",
        "the same two question definitions",
        "Two questions go in one request",
        "a demo ticket where the two questions pull in different directions",
        "a demo ticket where the two questions agree instead",
        "why the two are asked as separate questions",
        "Independence does not mean the two answers usually disagree",
        "Jev supplies two independent judgments",
        "the *weaker* of two questions' confidence",
        "the minimum of the two",
    ):
        assert phrase in markdown, phrase
    readme = _readme()
    assert "Jev answers two independent `Score` questions" in readme
    assert "a ticket where the two questions disagree in direction" in readme


def test_each_rubric_has_four_levels():
    assert len(helpers.IMPACT_LEVELS) == 4
    assert len(helpers.URGENCY_LEVELS) == 4
    for question in helpers.build_questions().values():
        assert len(question.criteria) == 4
    markdown = _markdown()
    assert "Python builds each rubric's four levels" in markdown
    assert "each against its own four-level rubric" in markdown


def test_the_matrix_has_sixteen_cells():
    assert len(helpers.PRIORITY_MATRIX) == 16
    markdown = _markdown()
    assert "every one of its sixteen cells" in markdown
    assert "every one of the sixteen matrix cells" in markdown


def test_two_demo_tickets_are_shown():
    assert len([e for e in load_inputs(RECIPE) if e.split == "demo"]) == 2
    assert "look at two tickets that are shown but never scored" in _markdown()


def test_the_quoted_report_wording():
    examples = _examples()
    divergent = examples["d01-divergent"].fields["report"]
    assert "a sponsor call starting in three minutes" in divergent
    assert "no time left" in divergent
    assert "the outage began two minutes ago" in examples["d02-aligned"].fields["report"]
    stale = examples["t19-wrong"].fields["report"]
    assert "about one in twenty searches platform-wide" in stale
    mixed = examples["t09"].fields["report"]
    assert "has called it a priority" in mixed
    assert "nothing about the missing chart itself has gotten worse" in mixed
    markdown = _markdown()
    for phrase in (
        "a sponsor call starting in three minutes",
        "a hard deadline three minutes away",
        "the outage began two minutes ago",
        "about one in twenty searches platform-wide",
        "Its report mixes two kinds of signal",
    ):
        assert phrase in markdown, phrase


def test_the_test_split_errors_and_reviews():
    """Two test tickets get the wrong priority; besides the one of them the gate catches, two
    more tickets go to review."""
    labels = load_labels(RECIPE)
    decisions = _decisions()
    test, results = _test_results()
    wrong = [
        e.id
        for e in test
        if helpers.categorize(*decisions[e.id]).priority != _gold_priority(labels, e.id)
    ]
    assert len(wrong) == 2
    reviewed = [r.ticket_id for r in results if r.outcome == helpers.REVIEW]
    assert len([t for t in reviewed if t not in wrong]) == 2
    markdown = _markdown()
    assert "are the two `test` tickets the rule gets wrong" in markdown
    assert "The other two tickets sent to review" in markdown
