"""Tests for recipe 71's helpers. They load the helpers by file path."""

import ast
import inspect
import json
import math
from pathlib import Path

import pytest

from jev_cookbook import Provenance, ReplayBackend, ScoreAnswer, load_helpers, replay_key
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import score_level, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
LEGEND = ["level 0", "level 1", "level 2", "level 3"]


def score(*probabilities):
    return ScoreAnswer.from_probabilities(list(probabilities), LEGEND, Provenance.synthetic())


def test_the_rubric_defines_four_named_levels_lowest_first():
    assert helpers.LEVEL_NAMES == ("wrong_build", "incomplete", "misaligned", "matches_golden")
    assert helpers.GOLDEN == 3
    assert helpers.TOLERANCE == 10
    assert helpers.LEVELS[0].startswith("The assembly is built wrong at its core")
    assert "arrow on it points left instead of right" in helpers.LEVELS[0]
    assert (
        "at least one of the four corner bolts or the green cable clip is missing"
        in (helpers.LEVELS[1])
    )
    assert "a loose object lies on the plate" in helpers.LEVELS[1]
    assert "one of its ends reaches past one of the two dark alignment marks" in helpers.LEVELS[2]
    assert helpers.LEVELS[3].startswith("The assembly matches the golden sample")


def test_each_level_stands_alone_without_naming_another_level():
    for text in helpers.LEVELS:
        lowered = text.lower()
        for word in ("level", "above", "below", "worse", "better", "previous", "next"):
            assert word not in lowered, (word, text)


def test_one_reference_image_per_level():
    assert [(r.level, r.path) for r in helpers.REFERENCES] == [
        (0, "assets/reference-reversed-bracket.png"),
        (1, "assets/reference-missing-bolt.png"),
        (2, "assets/reference-bracket-off-centre.png"),
        (3, "assets/reference-golden-sample.png"),
    ]
    # Each reference shows its own level, by the same rule that labels the queries.
    assert [helpers.gold_level(r.faults, r.offset) for r in helpers.REFERENCES] == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("faults", "offset", "level"),
    [
        ((), 0, 3),
        ((), 10, 3),
        ((), -10, 3),
        ((), 11, 2),
        ((), -26, 2),
        (("bolt_tl",), 0, 1),
        (("clip_missing",), 0, 1),
        (("loose_washer",), 0, 1),
        (("bolt_br",), 24, 1),
        (("bracket_reversed",), 0, 0),
        (("bracket_missing",), 0, 0),
        (("bracket_reversed", "bolt_tl"), 30, 0),
    ],
)
def test_gold_level_follows_the_rubric(faults, offset, level):
    assert helpers.gold_level(faults, offset) == level


def test_gold_level_refuses_an_unknown_fault_or_a_fractional_offset():
    with pytest.raises(ValueError, match="unknown faults"):
        helpers.gold_level(("bolt_centre",), 0)
    with pytest.raises(ValueError, match="whole number"):
        helpers.gold_level((), 10.5)


def test_the_question_carries_one_reference_per_level_in_its_criteria():
    questions = helpers.build_questions()
    assert list(questions) == ["conformity"]
    question = questions["conformity"]
    assert question.to_dict()["type"] == "score"
    assert question.instructions.startswith(
        "How closely does the assembly in the `query` image match the golden sample?"
    )
    assert "Compare the parts, not the photography" in question.instructions
    references = [reference for reference, _asset in helpers.reference_assets()]
    assert len(question.criteria) == 4
    for text, criterion, reference in zip(
        helpers.LEVELS, question.criteria, references, strict=True
    ):
        assert criterion == f"{text} Reference image of an assembly at this level: {reference}."
        assert sum(r in criterion for r in references) == 1


def test_the_state_holds_the_query_once_and_the_assets_hold_all_five_images():
    fields = {"capture": "A-1", "image": "assets/query-v01.png", "condition": "bench"}
    state, assets = helpers.build_request(fields)
    assert list(state) == ["query"]
    assert state["query"].startswith("image:sha256:")
    assert len(assets) == 5
    assert state["query"] in assets
    assert "A-1" not in json.dumps(state) and "bench" not in json.dumps(state)
    profile = image_request_profile(state, helpers.build_questions(), assets)
    assert (profile.copies, profile.distinct_assets, profile.state_copies) == (5, 5, 1)
    assert dict(profile.per_question) == {"conformity": 4}


def test_a_reference_image_cannot_be_submitted_as_a_query():
    fields = {"capture": "A-1", "image": "assets/reference-golden-sample.png"}
    with pytest.raises(ValueError, match="reference images"):
        helpers.build_request(fields)


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # The fixture validator cannot see question drift; this test can. One request per example.
    # The key covers every image's bytes, the references in the criteria included, so a changed
    # picture fails here.
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_the_labels_are_the_levels_the_rubric_gives_the_drawn_faults():
    labels = load_labels(RECIPE)
    assert labels["v01"] == 3 and labels["v11"] == 3 and labels["t11"] == 3
    assert labels["v12"] == 2 and labels["t12"] == 2 and labels["t04"] == 2
    assert labels["v08"] == 1 and labels["t13"] == 1 and labels["t16"] == 1
    assert labels["t10"] == 0 and labels["t14"] == 0
    assert "d01" not in labels
    assert len(labels) == 30


def test_every_scene_can_be_redrawn_from_its_manifest_entry():
    # A shared scene is rebuilt from the generator and parameters its entry records and compared
    # with the committed file. A function in build_fixtures.py is covered by the emitted test
    # that reruns that script and compares every fixture, manifest and image byte. A different
    # script requires extending that regeneration test and this coverage assertion together.
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert manifest["assets"], "the image recipe must have manifest entries"
    for entry in manifest["assets"]:
        module, separator, function = entry["generator"].partition(":")
        assert separator and function, "each entry must name a generator function"
        if module == "jev_cookbook.synthetic_images":
            assert si.check_reproducible(RECIPE, entry) in ("unchanged", "kept-committed-bytes")
        else:
            assert module == "build_fixtures.py", "extend the regeneration test for this script"
            script = RECIPE / module
            assert script.is_file(), "the declared generator script must exist"
            definitions = ast.parse(script.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef) and node.name == function for node in definitions
            )
            coverage = RECIPE / "tests" / "test_build_fixtures.py"
            assert coverage.is_file(), "custom scenes need the fixture/image regeneration test"
            checks = ast.parse(coverage.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef)
                and node.name == "test_the_generator_reproduces_the_committed_fixtures_and_images"
                for node in checks
            )


def test_the_threshold_is_the_lowest_confidence_that_keeps_every_cleared_answer_right():
    answers = [
        score(0.0, 0.0, 0.1, 0.9),  # confidence 0.9, right
        score(0.0, 0.0, 0.4, 0.6),  # confidence 0.6, wrong (gold 2)
        score(0.0, 0.0, 0.3, 0.7),  # confidence 0.7, right
    ]
    assert [round(a.confidence, 4) for a in answers] == [0.9, 0.6, 0.7]
    assert helpers.choose_threshold(answers, [3, 2, 3], target_accuracy=1.0) == pytest.approx(0.7)


def test_no_feasible_threshold_is_none():
    answers = [score(0.0, 0.0, 0.0, 1.0)]
    assert helpers.choose_threshold(answers, [2], target_accuracy=1.0) is None


def test_a_confident_golden_rating_passes():
    outcome = helpers.decide("A-1", score(0.0, 0.0, 0.1, 0.9), 0.5)
    assert (outcome.kind, outcome.level, outcome.reason) == ("pass", 3, "a confident golden match")


@pytest.mark.parametrize(
    ("probabilities", "level", "reason"),
    [
        ((0.9, 0.1, 0.0, 0.0), 0, "a confident wrong_build rating"),
        ((0.0, 0.9, 0.1, 0.0), 1, "a confident incomplete rating"),
        ((0.0, 0.0, 0.9, 0.1), 2, "a confident misaligned rating"),
    ],
)
def test_a_confident_rating_below_golden_is_an_inspection_candidate(probabilities, level, reason):
    outcome = helpers.decide("A-1", score(*probabilities), 0.5)
    assert (outcome.kind, outcome.level, outcome.reason) == ("inspect", level, reason)


def test_an_answer_below_the_threshold_is_a_review_with_the_contract_reason():
    answer = score(0.0, 0.0, 0.48, 0.52)
    outcome = helpers.decide("A-1", answer, 0.55)
    assert outcome.kind == "review"
    assert outcome.reason == "confidence below the threshold"
    assert outcome.level == 3
    assert outcome.confidence == answer.confidence


def test_the_threshold_itself_clears_the_gate():
    answer = score(0.0, 0.0, 0.1, 0.9)
    assert helpers.decide("A-1", answer, answer.confidence).kind == "pass"


def test_a_tie_goes_to_the_lower_level():
    outcome = helpers.decide("A-1", score(0.0, 0.0, 0.5, 0.5), 0.0)
    assert (outcome.kind, outcome.level) == ("inspect", 2)


def test_no_validated_threshold_sends_even_a_certain_answer_to_review():
    outcome = helpers.decide("A-1", score(0.0, 0.0, 0.0, 1.0), None)
    assert (outcome.kind, outcome.reason) == ("review", "no validated threshold")


def test_a_nan_confidence_is_a_review():
    class Odd:
        probabilities = {0: 0.0, 1: 0.0, 2: 0.0, 3: 1.0}
        confidence = math.nan

    assert helpers.decide("A-1", Odd(), 0.5).kind == "review"


def test_an_answer_with_other_levels_or_a_bad_threshold_raises():
    three = ScoreAnswer.from_probabilities([0.2, 0.3, 0.5], LEGEND[:3], Provenance.synthetic())
    with pytest.raises(ValueError, match="not this rubric's"):
        helpers.decide("A-1", three, 0.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.decide("A-1", score(0.0, 0.0, 0.0, 1.0), 1.5)


def test_inspection_candidates_are_the_confident_low_ratings_lowest_level_first():
    outcomes = [
        helpers.decide("A-1", score(0.0, 0.0, 0.9, 0.1), 0.5),  # inspect, level 2
        helpers.decide("A-2", score(0.0, 0.0, 0.1, 0.9), 0.5),  # pass
        helpers.decide("A-3", score(0.9, 0.1, 0.0, 0.0), 0.5),  # inspect, level 0
        helpers.decide("A-4", score(0.3, 0.4, 0.3, 0.0), 0.5),  # review
        helpers.decide("A-5", score(0.0, 0.9, 0.1, 0.0), 0.5),  # inspect, level 1
        helpers.decide("A-6", score(0.0, 0.0, 0.95, 0.05), 0.5),  # inspect, level 2
    ]
    assert [o.capture for o in helpers.inspection_candidates(outcomes)] == [
        "A-3",
        "A-5",
        "A-1",
        "A-6",
    ]


def test_only_reviews_reach_the_queue():
    outcomes = [
        helpers.decide("A-1", score(0.0, 0.0, 0.1, 0.9), 0.5),
        helpers.decide("A-2", score(0.3, 0.4, 0.3, 0.0), 0.5),
        helpers.decide("A-3", score(0.9, 0.1, 0.0, 0.0), 0.5),
    ]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("A-2",)
    (item,) = queue.pending()
    assert item.item == {"capture": "A-2", "level": "incomplete"}
    assert item.reason == "confidence below the threshold"


def test_the_contact_sheet_is_a_png():
    data = helpers.contact_sheet([("ref", "assets/reference-golden-sample.png")])
    assert data.startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="at least one picture"):
        helpers.contact_sheet([])


def stored_answers():
    """{example id: the stored Score answer}, read through the replay backend."""
    backend = ReplayBackend(json.loads(responses_path(RECIPE).read_text("utf-8")))
    questions = helpers.build_questions()
    found = {}
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        found[example.id] = backend.decide(state, questions, assets=assets)["conformity"]
    return found


def test_stored_answers_are_not_all_right():
    # A wrong answer anywhere is a weak guard: it would still pass even if the confidence gate
    # caught every mistake. Mirror the notebook's own threshold selection (the lowest confidence at
    # which every validation answer that clears it names the gold level) and require a wrong `test`
    # answer at or above it: a mistake the frozen rule acts on, which is what evaluating on `test`
    # exists to catch.
    answers = stored_answers()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    validation = [e for e in examples if e.split == "validation"]
    threshold = select_confidence_threshold(
        [score_level(answers[e.id]) == labels[e.id] for e in validation],
        [answers[e.id].confidence for e in validation],
        target_accuracy=1.0,
    )
    assert threshold == pytest.approx(0.55)
    test = [e for e in examples if e.split == "test"]
    wrong_and_confident = [
        e.id
        for e in test
        if score_level(answers[e.id]) != labels[e.id] and answers[e.id].confidence >= threshold
    ]
    # t13 is the loose washer that no reference image shows, passed at the golden level.
    assert wrong_and_confident == ["t13"]
    assert helpers.decide("A-2013", answers["t13"], threshold).kind == "pass"
    # and a wrong answer that the gate does catch, on the boundary between two levels
    assert helpers.decide("A-2011", answers["t11"], threshold).kind == "review"
    assert score_level(answers["t11"]) == 2 and labels["t11"] == 3


def test_the_notebook_selects_the_threshold_by_target_accuracy_not_min_coverage():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert source.count("helpers.choose_threshold(") == 1
    assert source.count("target_accuracy=1.0") == 1
    calibration = inspect.getsource(helpers.choose_threshold)
    assert calibration.count("select_confidence_threshold(") == 1
    assert "target_accuracy=target_accuracy" in calibration
    assert "min_coverage" not in source + calibration
