"""Tests for recipe 66's helpers. They load the helpers by file path."""

import hashlib
import importlib.util
import inspect
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import ChoiceAnswer, Provenance, get_backend, load_helpers, replay_key
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import IMAGE_LIMITS, image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

OPTIONS = ["resistor", "capacitor", "open_switch", "ground", "junction", "crossing", "unknown"]
SHEET = (1400, 1000)


def load_build_fixtures():
    spec = importlib.util.spec_from_file_location(
        "recipe66_build_fixtures", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answer(choice, top=0.5):
    """A Choice answer over the seven options whose top option is ``choice`` at probability
    ``top`` (at least 0.15, so it is the largest); the others share the rest equally."""
    others = (1 - top) / (len(OPTIONS) - 1)
    probabilities = {option: others for option in OPTIONS}
    probabilities[choice] = top
    return ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())


def stored_answers():
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    questions = helpers.build_questions()
    found = {}
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        found[example.id] = backend.decide(state, questions, assets=assets)["symbol"]
    return found


def frozen_threshold(answers):
    labels = load_labels(RECIPE)
    validation = [e for e in load_inputs(RECIPE) if e.split == "validation"]
    threshold, _ = helpers.choose_threshold(
        [answers[e.id] for e in validation],
        [labels[e.id] for e in validation],
        target_accuracy=1.0,
    )
    assert threshold is not None
    return threshold


# --- the legend and the question ---------------------------------------------------------------


def test_the_legend_is_six_symbols_and_the_options_add_unknown():
    assert [symbol.name for symbol in helpers.LEGEND] == OPTIONS[:6]
    assert list(helpers.OPTIONS) == OPTIONS
    assert [(s.name, s.family, s.layout, s.body) for s in helpers.LEGEND] == [
        ("resistor", "circuit", "inline", "zigzag"),
        ("capacitor", "circuit", "inline", "equal_plates"),
        ("open_switch", "circuit", "inline", "blade"),
        ("ground", "infrastructure", "stem", "bars"),
        ("junction", "wiring", "cross", "dot"),
        ("crossing", "wiring", "cross", "plain"),
    ]
    # The three families the use case names are all present.
    assert {s.family for s in helpers.LEGEND} == {"circuit", "wiring", "infrastructure"}
    # No two symbols share both parts, so a crop that shows both parts names at most one.
    assert len({tuple(s.parts().values()) for s in helpers.LEGEND}) == len(helpers.LEGEND)


def test_the_question_is_one_choice_with_word_criteria_and_no_image():
    questions = helpers.build_questions()
    assert list(questions) == ["symbol"]
    question = questions["symbol"]
    assert question.to_dict()["type"] == "choice"
    assert list(question.criteria) == OPTIONS
    for symbol in helpers.LEGEND:
        assert question.criteria[symbol.name] == symbol.criterion
    for text in [question.instructions, *question.criteria.values()]:
        assert "image:sha256:" not in text
    assert question.instructions.startswith(
        "Which predefined schematic symbol is shown in the `crop` image?"
    )
    assert question.criteria["unknown"].startswith("None of the symbols above")
    assert "not one of them" in question.criteria["unknown"]
    assert "cuts off the part" in question.criteria["unknown"]


def test_the_state_holds_the_crop_once_and_the_assets_hold_only_it():
    example = load_inputs(RECIPE)[0]
    state, assets = helpers.build_request(example.fields)
    assert list(state) == ["crop"]
    assert list(assets) == [state["crop"]]
    assert state["crop"].startswith("image:sha256:")


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # The fixture validator cannot see question drift; this test can. One request per example.
    # The key covers the crop's bytes, so a changed picture or a changed criterion fails here.
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


# --- the gold rule -----------------------------------------------------------------------------


def test_candidates_are_the_symbols_that_agree_with_every_visible_part():
    assert helpers.candidates({"layout": "inline", "body": "zigzag"}) == ["resistor"]
    assert helpers.candidates({"layout": "inline", "body": "loops"}) == []
    assert helpers.candidates({"layout": "inline", "body": None}) == [
        "resistor",
        "capacitor",
        "open_switch",
    ]
    assert helpers.candidates({"layout": "cross", "body": None}) == ["junction", "crossing"]
    assert helpers.candidates({"layout": "stem", "body": None}) == ["ground"]
    with pytest.raises(ValueError, match="exactly"):
        helpers.candidates({"layout": "inline"})
    with pytest.raises(ValueError, match="layout"):
        helpers.candidates({"layout": None, "body": "dot"})


def test_the_gold_label_is_the_one_candidate_or_unknown():
    assert helpers.gold_label({"layout": "cross", "body": "dot"}) == "junction"
    assert helpers.gold_label({"layout": "inline", "body": "triangle"}) == "unknown"
    assert helpers.gold_label({"layout": "cross", "body": None}) == "unknown"
    assert helpers.gold_label({"layout": "stem", "body": None}) == "ground"


# --- the crop ----------------------------------------------------------------------------------


def test_cut_crop_widens_the_window_and_brings_a_small_crop_up_to_the_minimum_side():
    sheet = Image.new("RGB", SHEET, "white")
    box = (600, 455, 840, 545)  # 240 x 90, an inline symbol's whole box
    assert helpers.crop_window(box, SHEET) == (540, 432, 900, 568)
    crop, transform = helpers.cut_crop(sheet, box)
    assert min(crop.size) == IMAGE_LIMITS["min_side"]
    assert crop.size[0] / crop.size[1] == pytest.approx(360 / 136, rel=0.01)
    assert helpers.visible_fraction(transform, box, SHEET) == 1.0
    assert helpers.body_is_visible(transform, (680, 470, 760, 530), SHEET)


def test_a_crop_window_is_clipped_to_the_sheet_and_a_box_off_the_sheet_raises():
    assert helpers.crop_window((0, 0, 100, 100), SHEET) == (0, 0, 125, 125)
    for box in ((-1, 0, 100, 100), (0, 0, 1401, 100), (10, 10, 10, 20)):
        with pytest.raises(ValueError, match="inside"):
            helpers.crop_window(box, SHEET)


def test_a_body_cut_by_the_crop_edge_is_not_visible():
    sheet = Image.new("RGB", SHEET, "white")
    _crop, transform = helpers.cut_crop(sheet, (500, 455, 740, 545))
    # The crop reaches x = 800 (740 + a quarter of 240), so a body from 780 to 820 is cut.
    assert not helpers.body_is_visible(transform, (780, 470, 820, 530), SHEET)
    assert 0 < helpers.visible_fraction(transform, (780, 470, 820, 530), SHEET) < 1


def test_every_saved_crop_is_inside_the_image_limits():
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    low, high = IMAGE_LIMITS["min_side"], IMAGE_LIMITS["max_side"]
    for entry in manifest["assets"]:
        assert low <= min(entry["width"], entry["height"])
        assert max(entry["width"], entry["height"]) <= high


# --- the rule ----------------------------------------------------------------------------------


def test_a_confident_symbol_is_delivered_and_a_less_confident_one_is_reviewed():
    shown = answer("resistor", top=0.8)  # confidence (0.8 - 1/7) / (1 - 1/7) = 0.7666...
    assert shown.confidence == pytest.approx(0.7666666666666667)
    delivered = helpers.decide_symbol("S-1", shown, 0.76)
    assert (delivered.kind, delivered.label, delivered.reason) == (
        "answered",
        "resistor",
        "confident answer",
    )
    reviewed = helpers.decide_symbol("S-1", shown, 0.77)
    assert (reviewed.kind, reviewed.label, reviewed.reason) == (
        "review",
        None,
        "confidence below the threshold",
    )
    assert reviewed.choice == "resistor"


def test_a_nan_confidence_is_a_review_not_a_delivery():
    shown = SimpleNamespace(choice="junction", confidence=float("nan"))
    for threshold in (0.0, 0.5, 1.0):
        found = helpers.decide_symbol("S-1", shown, threshold)
        assert (found.kind, found.reason) == ("review", "confidence below the threshold")
        assert found.label is None


def test_unknown_is_a_review_at_every_confidence_and_threshold():
    for top in (0.2, 0.5, 0.9, 0.999):
        for threshold in (None, 0.0, 0.5, 1.0):
            found = helpers.decide_symbol("S-1", answer("unknown", top=top), threshold)
            assert (found.kind, found.label, found.reason) == (
                "review",
                None,
                "the answer is unknown",
            )


def test_over_a_grid_the_outcome_is_a_review_exactly_below_the_threshold():
    for step in range(15, 100):
        shown = answer("ground", top=step / 100)
        for threshold in (0.0, 0.25, 0.5, 0.75, 1.0):
            found = helpers.decide_symbol("S-1", shown, threshold)
            if shown.confidence < threshold:
                assert (found.kind, found.reason) == ("review", "confidence below the threshold")
            else:
                assert found.kind == "answered" and found.label == "ground"


def test_an_option_outside_the_legend_list_or_a_threshold_outside_zero_to_one_raises():
    outside = ChoiceAnswer.from_probabilities(
        {"resistor": 0.1, "diode": 0.9}, Provenance.synthetic()
    )
    with pytest.raises(ValueError, match="diode"):
        helpers.decide_symbol("S-1", outside, 0.5)
    with pytest.raises(ValueError, match="threshold"):
        helpers.decide_symbol("S-1", answer("resistor", top=0.9), 1.1)
    with pytest.raises(ValueError, match="threshold"):
        helpers.decide_symbol("S-1", answer("resistor", top=0.9), -0.1)


def test_queue_reviews_queues_only_reviews_with_their_reasons():
    outcomes = [
        helpers.decide_symbol("S-1", answer("resistor", top=0.9), 0.5),  # delivered
        helpers.decide_symbol("S-2", answer("junction", top=0.3), 0.5),  # below the threshold
        helpers.decide_symbol("S-3", answer("unknown", top=0.95), 0.5),  # a deferral
    ]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("S-2", "S-3")
    assert [(i["id"], i["item"], i["reason"]) for i in queue.to_dicts()] == [
        (0, {"sheet": "S-2", "model_choice": "junction"}, "confidence below the threshold"),
        (1, {"sheet": "S-3", "model_choice": "unknown"}, "the answer is unknown"),
    ]


@pytest.mark.parametrize(
    ("answers", "labels", "candidates"),
    [
        ([answer("unknown", top=1.0)], ["unknown"], 0),
        ([answer("junction", top=1.0), answer("crossing", top=0.9)], ["crossing", "crossing"], 2),
    ],
)
def test_infeasible_calibration_withholds_even_perfectly_confident_answers(
    answers, labels, candidates
):
    threshold, count = helpers.choose_threshold(answers, labels, target_accuracy=1.0)
    assert threshold is None and count == candidates

    outcomes = [
        helpers.decide_symbol("symbol", answer("capacitor", top=1.0), threshold),
        helpers.decide_symbol("defer", answer("unknown", top=1.0), threshold),
    ]
    assert [o.label for o in outcomes] == [None, None]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("symbol", "defer")
    assert [i.reason for i in queue.pending()] == [
        "no validated threshold",
        "the answer is unknown",
    ]


def test_calibration_does_not_swallow_unrelated_input_errors():
    with pytest.raises(ValueError, match="zip"):
        helpers.choose_threshold([answer("unknown")], [], target_accuracy=1.0)


def test_the_review_queue_the_notebook_fills_from_test_holds_these_sheets_and_reasons():
    # Literals typed from the committed fixtures: with the threshold frozen on validation, six of
    # the sixteen test examples go to review and ten are delivered.
    answers = stored_answers()
    threshold = frozen_threshold(answers)
    test = [e for e in load_inputs(RECIPE) if e.split == "test"]
    outcomes = [helpers.decide_symbol(e.fields["sheet"], answers[e.id], threshold) for e in test]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("S-2007", "S-2009", "S-2010", "S-2011", "S-2012", "S-2016")
    by_sheet = {e.fields["sheet"]: answers[e.id] for e in test}
    assert tuple(item.item["sheet"] for item in queue.pending()) == routed.review_keys
    for item in queue.pending():
        original = by_sheet[item.item["sheet"]]
        assert item.item["model_choice"] == original.choice
        assert item.answer == original.to_dict()
    assert [i["reason"] for i in queue.to_dicts()] == [
        "confidence below the threshold",
        "the answer is unknown",
        "the answer is unknown",
        "the answer is unknown",
        "the answer is unknown",
        "confidence below the threshold",
    ]
    assert [o.label for o in outcomes if o.kind == "answered"] == [
        "resistor",
        "capacitor",
        "open_switch",
        "ground",
        "junction",
        "crossing",
        "capacitor",
        "resistor",
        "ground",
        "junction",
    ]


# --- the fixtures ------------------------------------------------------------------------------


def test_split_sizes_and_gold_labels_are_the_ones_the_notebook_reports():
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    assert Counter(e.split for e in examples) == {"validation": 14, "test": 16, "demo": 1}
    assert len(examples) == 31 and len(labels) == 30
    assert Counter(labels[e.id] for e in examples if e.split == "validation") == {
        "resistor": 1,
        "capacitor": 2,
        "open_switch": 2,
        "ground": 2,
        "junction": 1,
        "crossing": 1,
        "unknown": 5,
    }
    assert Counter(labels[e.id] for e in examples if e.split == "test") == {
        "resistor": 2,
        "capacitor": 1,
        "open_switch": 2,
        "ground": 2,
        "junction": 2,
        "crossing": 2,
        "unknown": 5,
    }


def test_the_hard_cases_are_present_with_the_gold_labels_the_notebook_names():
    labels = load_labels(RECIPE)
    module = load_build_fixtures()
    rows = {row[0]: row for row in module.ROWS}
    # a symbol that is not in the legend
    unlisted = ("v07", "t08", "v08", "t09", "v14", "t10")
    assert [rows[i][3] for i in unlisted] == ["battery"] * 2 + ["inductor"] * 2 + ["diode"] * 2
    assert [labels[i] for i in unlisted] == ["unknown"] * 6
    # a crop that cuts the body off (ground: through its bars), and one that cuts only a lead
    assert [labels[i] for i in ("v09", "v10", "t11", "t12")] == ["unknown"] * 4
    assert [labels[i] for i in ("v11", "t14")] == ["ground", "ground"]
    assert [labels[i] for i in ("v12", "t13")] == ["capacitor", "resistor"]
    assert all(rows[i][4] == "body" for i in ("v09", "v10", "t11", "t12", "v11", "t14"))
    assert all(rows[i][4] == "lead" for i in ("v12", "t13"))
    # two symbols that differ only slightly
    assert [labels[i] for i in ("v05", "t05", "t15", "v06", "t06", "t07")] == [
        "junction",
        "junction",
        "junction",
        "crossing",
        "crossing",
        "crossing",
    ]
    assert [labels[i] for i in ("v02", "t02", "v07", "t08")] == [
        "capacitor",
        "capacitor",
        "unknown",
        "unknown",
    ]


def test_every_crop_is_drawn_under_a_condition_and_some_are_turned():
    module = load_build_fixtures()
    conditions = Counter(row[5] for row in module.ROWS)
    assert set(conditions) == {"clean", "grid", "scan", "bold"}
    assert Counter(row[6] for row in module.ROWS) == {0: 19, 90: 12}
    assert {e.fields["condition"] for e in load_inputs(RECIPE)} == set(conditions)


def test_no_crop_has_the_bytes_of_another():
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((RECIPE / "assets").glob("*.png"))
    }
    assert len(hashes) == 31 and len(set(hashes.values())) == 31
    assert all(name.startswith("crop-") for name in hashes)


def test_the_gold_labels_follow_from_what_each_crop_shows():
    # The label of each example is derived from the shape that was drawn and from what the crop
    # shows of it, by gold_label; this recomputes it from ROWS and compares it with the
    # committed labels.
    module = load_build_fixtures()
    labels = load_labels(RECIPE)
    for row in module.ROWS:
        if row[1] != "demo":
            assert labels[row[0]] == helpers.gold_label(module.visible_of(row)), row[0]


# --- the request's images ----------------------------------------------------------------------


def test_every_request_carries_one_copy_of_one_image():
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        profile = image_request_profile(state, questions, assets)
        assert (profile.copies, profile.distinct_assets, profile.state_copies) == (1, 1, 1)
        assert sum(dict(profile.per_question).values()) == 0


def test_the_declared_budget_is_one_request_per_example_with_one_image_each():
    budget = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))
    main = budget["backends"]["main"]
    examples = load_inputs(RECIPE)
    assert main["requests"] == len(examples) == 31
    assert main["profile"] == {"images": 31, "distinct_images": 31}


# --- the stored answers ------------------------------------------------------------------------


def test_stored_answers_are_not_all_right():
    # A wrong answer anywhere is a weak guard: it would still pass even if a confidence gate caught
    # every mistake. Mirror the notebook's own threshold selection (the lowest confidence at which
    # every validation answer that is not `unknown` and clears it is right) and require a wrong
    # `test` answer at or above it: a mistake the frozen rule delivers, which is what evaluating
    # on `test` exists to catch.
    answers = stored_answers()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    validation = [e for e in examples if e.split == "validation"]
    pool = [
        (answers[e.id].choice == labels[e.id], answers[e.id].confidence)
        for e in validation
        if answers[e.id].choice != "unknown"
    ]
    threshold = select_confidence_threshold(
        [ok for ok, _ in pool], [c for _, c in pool], target_accuracy=1.0
    )
    test = [e for e in examples if e.split == "test"]
    wrong_and_confident = [
        e.id
        for e in test
        if answers[e.id].choice not in (labels[e.id], "unknown")
        and answers[e.id].confidence >= threshold
    ]
    assert wrong_and_confident == ["t08"]
    # and wrong answers that the gate does catch, on the close pair and on a slanted switch
    for ident, sheet in (("t07", "S-2007"), ("t16", "S-2016")):
        assert helpers.decide_symbol(sheet, answers[ident], threshold).kind == "review"
        assert answers[ident].choice != labels[ident]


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
