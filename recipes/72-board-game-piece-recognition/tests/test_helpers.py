"""Tests for recipe 72's helpers. They load the helpers by file path."""

import hashlib
import importlib.util
import inspect
import json
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import ChoiceAnswer, Provenance, get_backend, load_helpers, replay_key
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

OPTIONS = ["SEFA", "NOTUN", "DOMOX", "VIKAN", "BAKUM", "RAGOS", "unknown"]


def load_build_fixtures():
    spec = importlib.util.spec_from_file_location(
        "recipe72_build_fixtures", RECIPE / "build_fixtures.py"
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
        found[example.id] = backend.decide(state, questions, assets=assets)["piece"]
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


# --- the categories and the question -----------------------------------------------------------


def test_the_set_is_six_categories_and_the_options_add_unknown():
    assert [piece.name for piece in helpers.CATEGORIES] == OPTIONS[:6]
    assert list(helpers.OPTIONS) == OPTIONS
    assert [(p.name, p.form, p.colour, p.mark) for p in helpers.CATEGORIES] == [
        ("SEFA", "token", "red", "dot"),
        ("NOTUN", "token", "red", "ring"),
        ("DOMOX", "tile", "teal", "cross"),
        ("VIKAN", "figurine", "blue", "dot"),
        ("BAKUM", "card", "purple", "triangle"),
        ("RAGOS", "tile", "green", "bars"),
    ]


def test_exactly_one_pair_of_categories_differs_in_one_feature():
    pairs = []
    pieces = helpers.CATEGORIES
    for first in range(len(pieces)):
        for second in range(first + 1, len(pieces)):
            differing = [
                a
                for a in helpers.ATTRIBUTES
                if getattr(pieces[first], a) != getattr(pieces[second], a)
            ]
            if len(differing) == 1:
                pairs.append((pieces[first].name, pieces[second].name, differing[0]))
    assert pairs == [("SEFA", "NOTUN", "mark")]


def test_the_question_is_one_choice_with_a_reference_image_in_every_category_criterion():
    questions = helpers.build_questions()
    assert list(questions) == ["piece"]
    question = questions["piece"]
    assert question.to_dict()["type"] == "choice"
    assert list(question.criteria) == OPTIONS
    references = helpers.reference_assets()
    assert list(references) == OPTIONS[:6]
    for name, (reference, _asset) in references.items():
        assert question.criteria[name].count(reference) == 1
        assert reference.startswith("image:sha256:")
        assert (
            "only reference whose piece agrees with every visible feature"
            in question.criteria[name]
        )
    # The fallback option is words only, so it carries no copy of any image.
    assert "image:sha256:" not in question.criteria["unknown"]
    assert "image:sha256:" not in question.instructions
    assert question.instructions.startswith(
        "Which option is the game piece shown in the `photo` image?"
    )
    assert question.criteria["unknown"].startswith(
        "The photo cannot be matched to exactly one category above"
    )
    assert "every reference differs" in question.criteria["unknown"]
    assert "two or more references agree" in question.criteria["unknown"]


def test_the_state_holds_the_photo_once_and_the_assets_hold_it_with_the_six_references():
    example = load_inputs(RECIPE)[0]
    state, assets = helpers.build_request(example.fields)
    assert list(state) == ["photo"]
    assert state["photo"] in assets
    assert len(assets) == 7
    assert [ref for ref in assets if ref != state["photo"]] == [
        ref for ref, _ in helpers.reference_assets().values()
    ]


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # The fixture validator cannot see question drift; this test can. One request per example.
    # The key covers every image's bytes, the six references in the criteria included, so a
    # changed picture or a changed criterion fails here.
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_the_request_builder_accepts_a_reference_image_as_a_photo():
    # A real user may photograph the set's own reference picture; only the fixtures forbid it.
    reference = helpers.CATEGORIES[0].reference_path
    state, assets = helpers.build_request(
        {"image": reference, "capture": "P-0", "condition": "table"}
    )
    assert state["photo"] in assets
    assert len(assets) == 6


def test_reference_assets_returns_equal_but_independent_dicts_each_call():
    first, second = helpers.reference_assets(), helpers.reference_assets()
    assert first == second
    name = helpers.CATEGORIES[0].name
    first[name][1]["data_base64"] = "changed"
    first.pop(helpers.CATEGORIES[1].name)
    again = helpers.reference_assets()
    assert again == second
    assert list(again) == [piece.name for piece in helpers.CATEGORIES]


def test_reference_assets_follow_a_rewritten_reference_file(tmp_path, monkeypatch):
    shutil.copytree(RECIPE / "assets", tmp_path / "assets")
    monkeypatch.setattr(helpers, "ROOT", tmp_path)
    first = helpers.reference_assets()
    target = tmp_path / helpers.CATEGORIES[0].reference_path
    with Image.open(target) as picture:
        changed = picture.convert("RGB")
    changed.putpixel((0, 0), (1, 2, 3))
    changed.save(target)
    name = helpers.CATEGORIES[0].name
    assert helpers.reference_assets()[name][0] != first[name][0]


# --- the gold label ----------------------------------------------------------------------------


def test_candidates_are_the_categories_that_agree_with_every_visible_feature():
    full = {"form": "token", "colour": "red", "mark": "dot"}
    assert helpers.candidates(full) == ["SEFA"]
    assert helpers.candidates({**full, "mark": None}) == ["SEFA", "NOTUN"]
    assert helpers.candidates({**full, "form": None}) == ["SEFA"]
    assert helpers.candidates({"form": "token", "colour": "red", "mark": "cross"}) == []
    assert helpers.candidates({"form": None, "colour": "blue", "mark": "dot"}) == ["VIKAN"]
    assert helpers.candidates({"form": "tile", "colour": None, "mark": None}) == [
        "DOMOX",
        "RAGOS",
    ]
    with pytest.raises(ValueError, match="exactly"):
        helpers.candidates({"form": "token"})


def test_the_gold_label_is_the_category_or_unknown():
    assert helpers.gold_label({"form": "tile", "colour": "teal", "mark": "cross"}) == "DOMOX"
    # a piece the game does not have
    assert helpers.gold_label({"form": "token", "colour": "amber", "mark": "cross"}) == "unknown"
    # a near miss: DOMOX's form and colour with RAGOS's mark
    assert helpers.gold_label({"form": "tile", "colour": "teal", "mark": "bars"}) == "unknown"
    # a covered mark on the pair that differs only in its mark
    assert helpers.gold_label({"form": "token", "colour": "red", "mark": None}) == "unknown"
    # a covered mark that does not matter
    assert helpers.gold_label({"form": "card", "colour": "purple", "mark": None}) == "BAKUM"
    assert helpers.gold_label(None) == "unknown"


def test_hiding_a_feature_makes_a_category_unknown_only_when_another_shares_the_rest():
    # Re-derived by counting, not by calling candidates: hide one feature of a category and count
    # the categories that share the other two.
    for piece in helpers.CATEGORIES:
        for hidden in helpers.ATTRIBUTES:
            kept = [a for a in helpers.ATTRIBUTES if a != hidden]
            sharing = sum(
                all(getattr(other, a) == getattr(piece, a) for a in kept)
                for other in helpers.CATEGORIES
            )
            visible = {a: (None if a == hidden else getattr(piece, a)) for a in helpers.ATTRIBUTES}
            expected = piece.name if sharing == 1 else "unknown"
            assert helpers.gold_label(visible) == expected, (piece.name, hidden)


# --- the rule ----------------------------------------------------------------------------------


def test_a_confident_category_is_delivered_and_a_less_confident_one_is_reviewed():
    shown = answer("SEFA", top=0.8)  # confidence (0.8 - 1/7) / (1 - 1/7) = 0.7666...
    assert shown.confidence == pytest.approx(0.7666666666666667)
    delivered = helpers.decide_piece("P-1", shown, 0.76)
    assert (delivered.kind, delivered.label, delivered.reason) == (
        "answered",
        "SEFA",
        "confident answer",
    )
    reviewed = helpers.decide_piece("P-1", shown, 0.77)
    assert (reviewed.kind, reviewed.label, reviewed.reason) == (
        "review",
        None,
        "confidence below the threshold",
    )
    assert reviewed.choice == "SEFA"


def test_a_nan_confidence_is_a_review_not_a_delivery():
    shown = SimpleNamespace(choice="SEFA", confidence=float("nan"))
    for threshold in (0.0, 0.5, 1.0):
        found = helpers.decide_piece("P-1", shown, threshold)
        assert (found.kind, found.reason) == ("review", "confidence below the threshold")
        assert found.label is None


def test_unknown_is_a_review_at_every_confidence_and_threshold():
    for top in (0.2, 0.5, 0.9, 0.999):
        for threshold in (0.0, 0.5, 1.0):
            found = helpers.decide_piece("P-1", answer("unknown", top=top), threshold)
            assert (found.kind, found.label, found.reason) == (
                "review",
                None,
                "the answer is unknown",
            )


def test_over_a_grid_the_outcome_is_a_review_exactly_below_the_threshold():
    for step in range(15, 100):
        shown = answer("BAKUM", top=step / 100)
        for threshold in (0.0, 0.25, 0.5, 0.75, 1.0):
            found = helpers.decide_piece("P-1", shown, threshold)
            if shown.confidence < threshold:
                assert (found.kind, found.reason) == ("review", "confidence below the threshold")
            else:
                assert found.kind == "answered" and found.label == "BAKUM"


def test_an_option_outside_the_set_or_a_threshold_outside_zero_to_one_raises():
    outside = ChoiceAnswer.from_probabilities({"SEFA": 0.1, "ZZZZZ": 0.9}, Provenance.synthetic())
    with pytest.raises(ValueError, match="ZZZZZ"):
        helpers.decide_piece("P-1", outside, 0.5)
    with pytest.raises(ValueError, match="threshold"):
        helpers.decide_piece("P-1", answer("SEFA", top=0.9), 1.1)
    with pytest.raises(ValueError, match="threshold"):
        helpers.decide_piece("P-1", answer("SEFA", top=0.9), -0.1)


def test_queue_reviews_queues_only_reviews_with_their_reasons():
    outcomes = [
        helpers.decide_piece("P-1", answer("SEFA", top=0.9), 0.5),  # delivered
        helpers.decide_piece("P-2", answer("NOTUN", top=0.3), 0.5),  # below the threshold
        helpers.decide_piece("P-3", answer("unknown", top=0.95), 0.5),  # a deferral
        helpers.decide_piece("P-4", answer("RAGOS", top=0.9), 0.5),  # delivered
    ]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("P-2", "P-3")
    assert [(i["id"], i["item"], i["reason"]) for i in queue.to_dicts()] == [
        (0, {"capture": "P-2", "model_choice": "NOTUN"}, "confidence below the threshold"),
        (1, {"capture": "P-3", "model_choice": "unknown"}, "the answer is unknown"),
    ]


@pytest.mark.parametrize(
    ("answers", "labels", "candidates"),
    [
        ([answer("unknown", top=1.0)], ["unknown"], 0),
        ([answer("SEFA", top=1.0), answer("NOTUN", top=0.9)], ["NOTUN", "NOTUN"], 2),
    ],
)
def test_infeasible_calibration_withholds_even_perfectly_confident_answers(
    answers, labels, candidates
):
    threshold, count = helpers.choose_threshold(answers, labels, target_accuracy=1.0)
    assert threshold is None and count == candidates

    outcomes = [
        helpers.decide_piece("category", answer("SEFA", top=1.0), threshold),
        helpers.decide_piece("other", answer("DOMOX", top=1.0), threshold),
        helpers.decide_piece("defer", answer("unknown", top=1.0), threshold),
    ]
    assert [o.label for o in outcomes] == [None, None, None]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("category", "other", "defer")
    assert [i.reason for i in queue.pending()] == [
        "no validated threshold",
        "no validated threshold",
        "the answer is unknown",
    ]


def test_calibration_does_not_swallow_unrelated_input_errors():
    with pytest.raises(ValueError, match="zip"):
        helpers.choose_threshold([answer("unknown")], [], target_accuracy=1.0)


def test_the_review_queue_the_notebook_fills_from_test_holds_these_captures_and_reasons():
    # Literals typed from the committed fixtures: with the threshold frozen on validation, seven
    # of the fifteen test examples go to review and eight are delivered.
    answers = stored_answers()
    threshold = frozen_threshold(answers)
    test = [e for e in load_inputs(RECIPE) if e.split == "test"]
    outcomes = [helpers.decide_piece(e.fields["capture"], answers[e.id], threshold) for e in test]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == (
        "P-2006",
        "P-2007",
        "P-2009",
        "P-2010",
        "P-2011",
        "P-2012",
        "P-2013",
    )
    original = {e.fields["capture"]: answers[e.id].to_dict() for e in test}
    pending = queue.pending()
    assert tuple(i.item["capture"] for i in pending) == routed.review_keys
    for item in pending:
        assert item.answer == original[item.item["capture"]]
    assert [i["reason"] for i in queue.to_dicts()] == [
        "confidence below the threshold",
        "confidence below the threshold",
        "the answer is unknown",
        "confidence below the threshold",
        "the answer is unknown",
        "the answer is unknown",
        "confidence below the threshold",
    ]
    assert [o.label for o in outcomes if o.kind == "answered"] == [
        "SEFA",
        "NOTUN",
        "DOMOX",
        "VIKAN",
        "BAKUM",
        "SEFA",
        "BAKUM",
        "VIKAN",
    ]


# --- the fixtures ------------------------------------------------------------------------------


def test_split_sizes_and_gold_labels_are_the_ones_the_notebook_reports():
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    assert Counter(e.split for e in examples) == {"validation": 12, "test": 15, "demo": 1}
    assert len(examples) == 28 and len(labels) == 27
    assert Counter(labels[e.id] for e in examples if e.split == "validation") == {
        "SEFA": 2,
        "NOTUN": 2,
        "DOMOX": 2,
        "VIKAN": 1,
        "BAKUM": 1,
        "RAGOS": 1,
        "unknown": 3,
    }
    assert Counter(labels[e.id] for e in examples if e.split == "test") == {
        "SEFA": 2,
        "NOTUN": 2,
        "DOMOX": 1,
        "VIKAN": 2,
        "BAKUM": 2,
        "RAGOS": 1,
        "unknown": 5,
    }


def test_the_hard_cases_are_present_with_the_gold_labels_the_notebook_names():
    labels = load_labels(RECIPE)
    # a piece of no category: designs the game does not have, including a near miss of DOMOX
    assert [labels[i] for i in ("v09", "v10", "t09", "t10", "t11")] == ["unknown"] * 5
    # a covered mark on the pair that differs only in its mark
    assert [labels[i] for i in ("v11", "t12", "t13")] == ["unknown"] * 3
    # a partly covered piece whose hidden part does not matter: the category is still the answer
    assert [labels[i] for i in ("v05", "v12", "t14", "t15")] == ["BAKUM", "DOMOX", "BAKUM", "VIKAN"]
    # the two categories that differ in exactly one feature, each seen on its own
    assert [labels[i] for i in ("v01", "v02", "v07", "v08", "t01", "t02", "t07", "t08")] == [
        "SEFA",
        "NOTUN",
        "SEFA",
        "NOTUN",
        "SEFA",
        "NOTUN",
        "SEFA",
        "NOTUN",
    ]


def test_every_photo_is_drawn_under_a_condition_and_most_differ_from_the_reference():
    conditions = {e.id: e.fields["condition"] for e in load_inputs(RECIPE)}
    assert set(conditions.values()) == {"table", "dim", "noisy", "far", "board"}
    # The reference images are drawn in even light on a plain background, centred ("reference").
    # "table" keeps those conditions and only shifts the piece in the frame.
    assert Counter(conditions.values()) == {"board": 7, "table": 6, "dim": 5, "far": 5, "noisy": 5}


def test_no_photo_has_the_bytes_of_a_reference_or_of_another_photo():
    hashes = {}
    for path in sorted((RECIPE / "assets").glob("*.png")):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(hashes) == 34 and len(set(hashes.values())) == 34
    assert sum(name.startswith("reference-") for name in hashes) == 6
    assert sum(name.startswith("photo-") for name in hashes) == 28


def test_every_image_can_be_redrawn_from_its_manifest_entry():
    # Every entry names build_fixtures.py:draw_piece and the arguments that redraw it; the redrawn
    # pixels must be the committed pixels.
    module = load_build_fixtures()
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert len(manifest["assets"]) == 34
    for entry in manifest["assets"]:
        assert entry["generator"] == "build_fixtures.py:draw_piece"
        redrawn = module.draw_piece(**entry["parameters"])
        committed = (RECIPE / entry["path"]).read_bytes()
        assert si.png_pixels_equal(redrawn.png(), committed), entry["path"]


def test_every_image_is_at_least_280_pixels_on_each_side():
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert {(e["width"], e["height"]) for e in manifest["assets"]} == {(320, 360)}


def test_the_gold_labels_follow_from_the_drawn_designs():
    # The label of each example is derived from the design that was drawn, by gold_label; this
    # recomputes it from ROWS and compares it with the committed labels.
    module = load_build_fixtures()
    labels = load_labels(RECIPE)
    for row in module.ROWS:
        if row[1] != "demo":
            assert labels[row[0]] == helpers.gold_label(module.visible_of(row[3], row[4])), row[0]


# --- the request's images ----------------------------------------------------------------------


def test_every_request_carries_seven_copies_of_seven_distinct_images():
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        profile = image_request_profile(state, questions, assets)
        assert (profile.copies, profile.distinct_assets, profile.state_copies) == (7, 7, 1)
        assert dict(profile.per_question) == {"piece": 6}


def test_the_declared_budget_is_one_request_per_example_with_seven_images_each():
    budget = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))
    main = budget["backends"]["main"]
    examples = load_inputs(RECIPE)
    assert main["requests"] == len(examples) == 28
    assert main["profile"] == {"images": 7 * 28, "distinct_images": 7 * 28}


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
    # and wrong answers that the gate does catch, on gold `unknown` examples
    for example_id, wrong in (("t10", "VIKAN"), ("t13", "SEFA")):
        capture = f"P-20{example_id[1:]}"
        assert helpers.decide_piece(capture, answers[example_id], threshold).kind == "review"
        assert answers[example_id].choice == wrong and labels[example_id] == "unknown"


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
