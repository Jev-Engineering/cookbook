"""Pins the quantities recipe 02's notebook and README state in words.

Each test re-derives one quantity from the committed fixtures, helpers or stored answers, checks
it against a number written here by hand, and checks that the prose still states that number in
the same words, so neither side can drift without a failing test.
"""

import inspect
import json
from pathlib import Path

from jev_cookbook import NoulAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold, select_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
EXAMPLES = {e.id: e for e in load_inputs(RECIPE)}
LABELS = load_labels(RECIPE)
BACKEND = get_backend(fixtures=responses_path(RECIPE))
QUESTIONS = helpers.build_questions()


def _normalize(text):
    return " ".join(text.replace("`", "").split())


def _notebook_prose():
    cells = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    return _normalize(
        "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    )


NOTEBOOK = _notebook_prose()
README = _normalize((RECIPE / "README.md").read_text("utf-8"))


def stored_noul(example_id):
    example = EXAMPLES[example_id]
    return BACKEND.decide(helpers.build_state(example.fields), QUESTIONS)["refund_requested"]


def split(name):
    return [e for e in EXAMPLES.values() if e.split == name]


def frozen_settings():
    """The business threshold and confidence gate the notebook freezes on validation."""
    val = split("validation")
    noul = [stored_noul(e.id).noul for e in val]
    gold = [LABELS[e.id] for e in val]
    threshold = select_threshold(gold, noul, objective="f1")
    raw_correct = [(n >= threshold) == g for n, g in zip(noul, gold, strict=True)]
    gate = select_confidence_threshold(raw_correct, noul_confidence(noul), min_coverage=0.7)
    return threshold, gate


def test_python_chooses_two_settings_on_validation():
    """The notebook and README say Python uses two things chosen on validation: route takes
    the business threshold and the confidence gate, and nothing else it chooses."""
    parameters = list(inspect.signature(helpers.route).parameters)
    assert parameters[:2] == ["ticket_id", "answer"]
    assert parameters[2:] == ["threshold", "min_confidence"]
    assert len(parameters[2:]) == 2
    assert "Python uses two things chosen on validation and then frozen" in NOTEBOOK
    assert "Python uses two things chosen on validation and then frozen" in README


def test_the_proposition_has_two_outcome_descriptions():
    """The notebook says the two outcome descriptions spell out what is and is not a request."""
    assert len(QUESTIONS["refund_requested"].criteria) == 2
    assert "the two outcome descriptions below spell that out" in NOTEBOOK


def test_route_has_three_outcomes():
    """The notebook says route decides one of three outcomes for a message."""
    grid = [NoulAnswer(step / 100, Provenance.synthetic()) for step in range(101)]
    outcomes = {helpers.route("x", a, 0.5, 0.2).outcome for a in grid}
    assert outcomes == {helpers.FLAGGED, helpers.REVIEW, helpers.NOT_FLAGGED}
    assert len(outcomes) == 3
    assert "decides one of three outcomes for a message" in NOTEBOOK


def test_there_are_two_demo_messages():
    """The notebook says the two demo messages above are not part of either scored split."""
    assert len(split("demo")) == 2
    assert all(e.id not in LABELS for e in split("demo"))
    assert "So do the two demo messages above" in NOTEBOOK


def test_the_gate_removes_two_of_the_three_threshold_alone_false_positives_on_test():
    """The notebook says route's flagged count on test already has two of the three wrong
    threshold-alone positives removed by the confidence gate."""
    threshold, gate = frozen_settings()
    false_positives = [
        e.id for e in split("test") if stored_noul(e.id).noul >= threshold and not LABELS[e.id]
    ]
    assert len(false_positives) == 3
    reviewed = [
        i
        for i in false_positives
        if helpers.route(i, stored_noul(i), threshold, gate).outcome == helpers.REVIEW
    ]
    assert len(reviewed) == 2
    assert "already has two of those three wrong messages" in NOTEBOOK


def test_five_stored_answers_are_wrong_three_of_them_caught_by_the_gate():
    """The README says five stored answers are wrong on purpose, one per split flagged anyway
    and three more inside the ambiguous cluster the gate catches."""
    threshold, gate = frozen_settings()
    scored = split("validation") + split("test")
    wrong = [e for e in scored if (stored_noul(e.id).noul >= threshold) != LABELS[e.id]]
    assert len(wrong) == 5
    outcomes = [helpers.route(e.id, stored_noul(e.id), threshold, gate).outcome for e in wrong]
    assert outcomes.count(helpers.REVIEW) == 3
    flagged = [e.split for e, o in zip(wrong, outcomes, strict=True) if o == helpers.FLAGGED]
    assert sorted(flagged) == ["test", "validation"]
    assert "probabilities, five of them wrong on purpose" in README
    assert "three more (v22 on validation, t18 and t22 on test)" in README


def test_eight_borderline_messages_and_one_more_sit_within_0_09_of_an_even_split():
    """The notebook says eight borderline messages (four per split, two true and two false in
    each) are held within 0.09 of an even split, and that one more, t18-conditional at 0.50,
    also sits in that band."""
    scored = split("validation") + split("test")
    in_band = [e for e in scored if abs(stored_noul(e.id).noul - 0.5) <= 0.09 + 1e-9]
    borderline = [e for e in in_band if e.id.endswith("-borderline")]
    assert len(borderline) == 8
    for name in ("validation", "test"):
        labels = [LABELS[e.id] for e in borderline if e.split == name]
        assert len(labels) == 4
        assert labels.count(True) == 2
        assert labels.count(False) == 2
    others = [e.id for e in in_band if not e.id.endswith("-borderline")]
    assert others == ["t18-conditional"]
    assert stored_noul("t18-conditional").noul == 0.5
    assert "one of eight borderline messages in this recipe's fixtures (four per split)" in NOTEBOOK
    assert "two true, two false per split" in NOTEBOOK
    assert (
        "One more message also sits in that band: t18-conditional, stored at exactly 0.50"
        in NOTEBOOK
    )
