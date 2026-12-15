"""Quantities the notebook and README state in words, each re-derived from the committed fixtures
and helpers and pinned to its literal value, together with the sentence that states it."""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold, selective_curve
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


def _answers():
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    return {
        e.id: backend.decide(helpers.build_state(e.fields), questions)["adjudication"]
        for e in load_inputs(RECIPE)
        if helpers.settle(e.fields) is None
    }


def _called(split):
    return [e for e in select_split(load_inputs(RECIPE), split) if helpers.settle(e.fields) is None]


def _threshold():
    labels = load_labels(RECIPE)
    answers = _answers()
    called = _called("validation")
    return select_confidence_threshold(
        [answers[e.id].choice == labels[e.id] for e in called],
        [answers[e.id].confidence for e in called],
        target_accuracy=1.0,
    )


def test_there_are_four_options():
    """The notebook and README say Jev picks one of four fixed options, the even share of the
    four, and the other three choices besides `needs_review`."""
    assert len(helpers.OUTCOMES) == 4
    assert len(helpers.build_questions()["adjudication"].criteria) == 4
    assert len([o for o in helpers.OUTCOMES if o != helpers.NEEDS_REVIEW]) == 3
    markdown = _markdown()
    for phrase in (
        "which picks one of four fixed options",
        "the use case names exactly four outcomes",
        "it is one of the four options this use case names",
        "an even share of the four",
        "for any of the other three choices",
        "names one of Jev's own four `Choice` options",
    ):
        assert phrase in markdown, phrase
    assert "four options the use case names" in _readme()


def test_the_state_passes_on_three_things():
    state = helpers.build_state(_examples()["d01-settled"].fields)
    assert len(state) == 3
    assert "passes on three things" in _markdown()


def test_the_review_demo_hedges_between_one_name_and_anyone_else():
    response = _examples()["d02-review"].fields["response"]
    names = [w.strip(",") for w in response.split()[1:] if w[:1].isupper()]
    assert names == ["Lindqvist"]
    assert len(names) == 1
    assert "it hedges between one name and anyone else" in _markdown()


def test_two_conditions_send_a_response_to_review():
    """Two independent conditions send a response to review, kept apart as two different
    constants, and the notebook breaks the review outcome down by those two causes."""
    assert helpers.NEEDS_REVIEW != helpers.REVIEW
    threshold = _threshold()
    answers = _answers()
    reasons = set()
    for e in load_inputs(RECIPE):
        result = helpers.adjudicate(e.id, e.fields, answers.get(e.id), threshold)
        if result.outcome == helpers.REVIEW:
            reasons.add(result.reason)
    assert len(reasons) == 2
    markdown = _markdown()
    for phrase in (
        "two independent conditions each send it to **review**",
        "whichever of the two conditions caused it",
        "keep that distinction as two different constants",
        "whichever of the two conditions put it there",
        "by which of the two conditions sent it there",
        "separates the two causes of a `review` outcome",
    ):
        assert phrase in markdown, phrase


def test_two_of_the_eight_selection_responses_are_hedges_jev_sends_to_review():
    answers = _answers()
    called = _called("validation")
    assert len(called) == 8
    own_review = [e.id for e in called if answers[e.id].choice == helpers.NEEDS_REVIEW]
    assert len(own_review) == 2
    assert "Two of the eight responses that feed this selection" in _markdown()


def test_the_notebook_compares_two_baselines_and_three_methods():
    outputs = []
    for cell in _notebook()["cells"]:
        for output in cell.get("outputs", []):
            outputs.extend("".join(output.get("text", "")).splitlines())
    baselines = [
        line
        for line in outputs
        if line.strip().endswith("result)") and "baseline accuracy:" in line
    ]
    rule = [line for line in outputs if "this recipe's rule, agreement with gold:" in line]
    assert len(baselines) == 2
    assert len(baselines) + len(rule) == 3
    markdown = _markdown()
    assert "two trivial baselines the stored answers have to beat" in markdown
    assert "two baselines on the responses sent to Jev" in markdown
    assert "### Two baselines on the model-controlled rows" in markdown
    assert "for all three methods" in markdown


def test_no_match_support_on_test_is_three_settled_plus_three_called():
    labels = load_labels(RECIPE)
    test = select_split(load_inputs(RECIPE), "test")
    no_match = [e for e in test if labels[e.id] == helpers.NO_MATCH]
    settled = [e for e in no_match if helpers.settle(e.fields) is not None]
    called = [e for e in no_match if helpers.settle(e.fields) is None]
    assert (len(settled), len(called)) == (3, 3)
    markdown = _markdown()
    assert "is three responses the normaliser itself settled" in markdown
    assert "plus three sent to Jev" in markdown


def test_the_confident_wrong_answer_is_between_two_different_place_names():
    response = _examples()["t04-capital-wrong-confident"].fields["response"]
    accepted = helpers.candidate_set("capital")
    names = {response, *accepted}
    assert len(names) == 2
    assert "between two similarly grand-sounding fictional place names" in _markdown()


def test_the_two_lowest_sweep_rows_credit_the_hedges():
    labels = load_labels(RECIPE)
    answers = _answers()
    called = _called("validation")
    curve = selective_curve(
        [answers[e.id].choice == labels[e.id] for e in called],
        [answers[e.id].confidence for e in called],
    )
    hedge_top = max(answers[e.id].confidence for e in called if e.id.endswith("-hedge"))
    crediting = [t for t in curve.thresholds if t <= hedge_top]
    assert len(crediting) == 2
    assert sorted(crediting) == sorted(curve.thresholds)[:2]
    assert "its two lowest rows" in _markdown()


def test_there_are_two_demo_examples():
    assert len([e for e in load_inputs(RECIPE) if e.split == "demo"]) == 2
    assert "it excludes the two `demo` examples shown earlier" in _markdown()
