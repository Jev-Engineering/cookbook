"""Tests for recipe 74's helpers. They load the helpers by file path."""

import hashlib
import importlib.util
import inspect
import json
import re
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

OPTIONS = ["KESAX", "NABAN", "LIPIX", "NOTUN", "RINER", "PRANIS", "no_match", "uncertain"]


def load_build_fixtures():
    spec = importlib.util.spec_from_file_location(
        "recipe74_build_fixtures", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answer(choice, top=0.5):
    """A Choice answer over the eight options whose top option is ``choice`` at probability
    ``top`` (at least 0.14, so it is the largest); the others share the rest equally."""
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
        found[example.id] = backend.decide(state, questions, assets=assets)["swatch"]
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


# --- the collection and the question ------------------------------------------------------------


def test_the_collection_is_six_swatches_and_the_options_add_the_two_outcomes():
    assert [swatch.name for swatch in helpers.COLLECTION] == OPTIONS[:6]
    assert list(helpers.OPTIONS) == OPTIONS
    assert [(s.name, s.material, s.colour, s.pattern, s.texture) for s in helpers.COLLECTION] == [
        ("KESAX", "textile", "sage", "stripe", "weave"),
        ("NABAN", "textile", "sage", "stripe", "fleck"),
        ("LIPIX", "paint", "clay", "plain", "smooth"),
        ("NOTUN", "paint", "slate", "plain", "smooth"),
        ("RINER", "flooring", "walnut", "plank", "grain"),
        ("PRANIS", "flooring", "oat", "plank", "grain"),
    ]


def test_three_pairs_of_swatches_differ_in_one_feature_and_only_one_in_a_hideable_feature():
    pairs = []
    collection = helpers.COLLECTION
    for first in range(len(collection)):
        for second in range(first + 1, len(collection)):
            differing = [
                a
                for a in helpers.APPEARANCE
                if getattr(collection[first], a) != getattr(collection[second], a)
            ]
            if len(differing) == 1:
                pairs.append((collection[first].name, collection[second].name, differing[0]))
    assert pairs == [
        ("KESAX", "NABAN", "texture"),
        ("LIPIX", "NOTUN", "colour"),
        ("RINER", "PRANIS", "colour"),
    ]
    # Light shifts the colour but hides nothing, so only the texture pair can become uncertain.
    assert set(helpers.HIDES.values()) == {"texture"}


def test_the_question_is_one_choice_with_a_reference_image_in_every_swatch_criterion():
    questions = helpers.build_questions()
    assert list(questions) == ["swatch"]
    question = questions["swatch"]
    assert question.to_dict()["type"] == "choice"
    assert list(question.criteria) == OPTIONS
    references = helpers.reference_assets()
    assert list(references) == OPTIONS[:6]
    for name, (reference, _asset) in references.items():
        assert question.criteria[name].count(reference) == 1
        assert reference.startswith("image:sha256:")
        assert "only reference that agrees with every visible feature" in question.criteria[name]
    # The two outcome options are words only, so they carry no copy of any image.
    for outcome in ("no_match", "uncertain"):
        assert "image:sha256:" not in question.criteria[outcome]
    assert "image:sha256:" not in question.instructions
    assert question.instructions.startswith(
        "Which option is the material sample shown in the `query` image?"
    )
    assert question.criteria["no_match"].startswith(
        "The material in the query is not any swatch above"
    )
    assert (
        "every reference differs in at least one visible feature" in question.criteria["no_match"]
    )
    assert question.criteria["uncertain"].startswith("What the query shows fits two or more")


def test_the_state_holds_the_query_once_and_the_assets_hold_it_with_the_six_references():
    example = load_inputs(RECIPE)[0]
    state, assets = helpers.build_request(example.fields)
    assert list(state) == ["query"]
    assert state["query"] in assets
    assert len(assets) == 7
    assert [ref for ref in assets if ref != state["query"]] == [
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


def test_the_request_builder_accepts_the_collection_image_as_a_query():
    # A real user may submit the collection's own picture; only the fixtures forbid it.
    reference = helpers.COLLECTION[0].reference_path
    state, assets = helpers.build_request(
        {"image": reference, "capture": "Q-0", "condition": "studio"}
    )
    assert state["query"] in assets
    assert len(assets) == 6


def test_reference_assets_returns_equal_but_independent_dicts_each_call():
    first, second = helpers.reference_assets(), helpers.reference_assets()
    assert first == second
    name = helpers.COLLECTION[0].name
    first[name][1]["data_base64"] = "changed"
    first.pop(helpers.COLLECTION[1].name)
    again = helpers.reference_assets()
    assert again == second
    assert list(again) == [swatch.name for swatch in helpers.COLLECTION]


def test_reference_assets_follow_a_rewritten_reference_file(tmp_path, monkeypatch):
    shutil.copytree(RECIPE / "assets", tmp_path / "assets")
    monkeypatch.setattr(helpers, "ROOT", tmp_path)
    first = helpers.reference_assets()
    target = tmp_path / helpers.COLLECTION[0].reference_path
    with Image.open(target) as picture:
        changed = picture.convert("RGB")
    changed.putpixel((0, 0), (1, 2, 3))
    changed.save(target)
    name = helpers.COLLECTION[0].name
    assert helpers.reference_assets()[name][0] != first[name][0]


# --- the gold label ----------------------------------------------------------------------------


def test_no_option_or_criterion_is_a_hex_or_rgb_value():
    # A colour reaches Jev only as the reference image's pixels. No option label, criterion or
    # instruction carries a colour as a number (CONTRIBUTING.md section 3, numeric representations).
    question = helpers.build_questions()["swatch"]
    texts = [*question.criteria, *question.criteria.values(), question.instructions]
    for text in texts:
        without_references = re.sub(r"image:sha256:[0-9a-f]{64}", "", text)
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b", without_references), text
        assert not re.search(r"\brgba?\s*\(", without_references, re.IGNORECASE), text
        assert not re.search(r"\d+\s*,\s*\d+\s*,\s*\d+", without_references), text


def test_soft_focus_hides_only_the_texture_and_light_hides_nothing():
    kesax = helpers.COLLECTION[0].appearance()
    for condition in ("studio", "warm", "cool", "dim", "table"):
        assert helpers.visible_features(kesax, condition) == kesax
    assert helpers.visible_features(kesax, "soft") == {**kesax, "texture": None}
    assert helpers.visible_features(None, "table") is None
    with pytest.raises(ValueError, match="unknown condition"):
        helpers.visible_features(kesax, "foggy")
    with pytest.raises(ValueError, match="appearance must name exactly"):
        helpers.visible_features({"colour": "sage"}, "studio")


def test_candidates_are_the_swatches_that_agree_with_every_visible_feature():
    full = {"colour": "sage", "pattern": "stripe", "texture": "weave"}
    assert helpers.candidates(full) == ["KESAX"]
    assert helpers.candidates({**full, "texture": None}) == ["KESAX", "NABAN"]
    assert helpers.candidates({**full, "colour": None}) == ["KESAX"]
    assert helpers.candidates({"colour": "sage", "pattern": "check", "texture": "weave"}) == []
    assert helpers.candidates({"colour": None, "pattern": "plank", "texture": "grain"}) == [
        "RINER",
        "PRANIS",
    ]
    assert helpers.candidates({"colour": "clay", "pattern": "plain", "texture": None}) == ["LIPIX"]
    with pytest.raises(ValueError):
        helpers.candidates({"colour": "sage"})


def test_the_gold_label_is_the_swatch_no_match_or_uncertain():
    assert (
        helpers.gold_label({"colour": "slate", "pattern": "plain", "texture": "smooth"}) == "NOTUN"
    )
    assert (
        helpers.gold_label({"colour": "rose", "pattern": "plain", "texture": "smooth"})
        == "no_match"
    )
    assert (
        helpers.gold_label({"colour": "walnut", "pattern": "plank", "texture": "fleck"})
        == "no_match"
    )
    assert (
        helpers.gold_label({"colour": "sage", "pattern": "stripe", "texture": None}) == "uncertain"
    )
    assert helpers.gold_label({"colour": "clay", "pattern": "plain", "texture": None}) == "LIPIX"
    assert helpers.gold_label(None) == "no_match"


def test_soft_focus_pictures_leave_no_cue_that_tells_the_close_pair_apart():
    """visible_features labels soft-focus KESAX and NABAN uncertain, so the pictures must not
    tell them apart either. Weave and fleck cover different amounts of the stripes, and blurring
    a textured card kept that difference as stripe contrast; soft focus is drawn without texture,
    so the two blur to the same pixels at every seed and shift. In sharp light the texture shows
    and the two pictures differ."""
    module = load_build_fixtures()

    def pixels(name, condition, seed):
        row = ("x", "test", "Q-0", name, condition, seed, ("uncertain", 50, name, 20))
        image = module.draw(row).image
        return (image() if callable(image) else image).tobytes()

    for seed in (22, 23, 43, 44, 7):
        assert pixels("KESAX", "soft", seed) == pixels("NABAN", "soft", seed)
        assert pixels("KESAX", "studio", seed) != pixels("NABAN", "studio", seed)


def test_soft_focus_makes_a_swatch_uncertain_only_when_another_swatch_shares_the_rest():
    # Only the close pair shares everything but the texture, so only they become uncertain when
    # the texture cannot be seen.
    for swatch in helpers.COLLECTION:
        visible = helpers.visible_features(swatch.appearance(), "soft")
        expected = "uncertain" if swatch.name in ("KESAX", "NABAN") else swatch.name
        assert helpers.gold_label(visible) == expected, swatch.name


# --- the rule ----------------------------------------------------------------------------------


def test_a_confident_swatch_or_no_match_is_delivered_and_a_less_confident_one_is_reviewed():
    for choice in ("KESAX", "no_match"):
        shown = answer(choice, top=0.8)  # confidence (0.8 - 1/8) / (1 - 1/8) = 0.7714...
        assert shown.confidence == pytest.approx(0.7714285714285714)
        delivered = helpers.decide_swatch("Q-1", shown, 0.77)
        assert (delivered.kind, delivered.label, delivered.reason) == (
            "answered",
            choice,
            "confident answer",
        )
        reviewed = helpers.decide_swatch("Q-1", shown, 0.78)
        assert (reviewed.kind, reviewed.label, reviewed.reason) == (
            "review",
            None,
            "confidence below the threshold",
        )
        assert reviewed.choice == choice


def test_a_nan_confidence_is_a_review_not_a_delivery():
    shown = SimpleNamespace(choice="KESAX", confidence=float("nan"))
    for threshold in (0.0, 0.5, 1.0):
        found = helpers.decide_swatch("Q-1", shown, threshold)
        assert (found.kind, found.reason) == ("review", "confidence below the threshold")
        assert found.label is None


def test_uncertain_is_a_review_at_every_confidence_and_threshold():
    for top in (0.2, 0.5, 0.9, 0.999):
        for threshold in (0.0, 0.5, 1.0):
            found = helpers.decide_swatch("Q-1", answer("uncertain", top=top), threshold)
            assert (found.kind, found.label, found.reason) == (
                "review",
                None,
                "the answer is uncertain",
            )


def test_over_a_grid_the_outcome_is_a_review_exactly_below_the_threshold():
    for step in range(14, 100):
        shown = answer("RINER", top=step / 100)
        for threshold in (0.0, 0.25, 0.5, 0.75, 1.0):
            found = helpers.decide_swatch("Q-1", shown, threshold)
            if shown.confidence < threshold:
                assert (found.kind, found.reason) == ("review", "confidence below the threshold")
            else:
                assert found.kind == "answered" and found.label == "RINER"


def test_an_option_outside_the_collection_list_or_a_threshold_outside_zero_to_one_raises():
    outside = ChoiceAnswer.from_probabilities({"KESAX": 0.1, "ZZZZZ": 0.9}, Provenance.synthetic())
    with pytest.raises(ValueError, match="ZZZZZ"):
        helpers.decide_swatch("Q-1", outside, 0.5)
    with pytest.raises(ValueError, match="threshold"):
        helpers.decide_swatch("Q-1", answer("KESAX", top=0.9), 1.1)
    with pytest.raises(ValueError, match="threshold"):
        helpers.decide_swatch("Q-1", answer("KESAX", top=0.9), -0.1)


def test_queue_reviews_queues_only_reviews_with_their_reasons():
    outcomes = [
        helpers.decide_swatch("Q-1", answer("KESAX", top=0.9), 0.5),  # delivered
        helpers.decide_swatch("Q-2", answer("NABAN", top=0.3), 0.5),  # below the threshold
        helpers.decide_swatch("Q-3", answer("uncertain", top=0.95), 0.5),  # a deferral
        helpers.decide_swatch("Q-4", answer("no_match", top=0.9), 0.5),  # delivered, no write
    ]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("Q-2", "Q-3")
    assert [(i["id"], i["item"], i["reason"]) for i in queue.to_dicts()] == [
        (0, {"capture": "Q-2", "model_choice": "NABAN"}, "confidence below the threshold"),
        (1, {"capture": "Q-3", "model_choice": "uncertain"}, "the answer is uncertain"),
    ]


@pytest.mark.parametrize(
    ("answers", "labels", "candidates"),
    [
        ([answer("uncertain", top=1.0)], ["uncertain"], 0),
        ([answer("KESAX", top=1.0), answer("NABAN", top=0.9)], ["NABAN", "NABAN"], 2),
    ],
)
def test_infeasible_calibration_withholds_even_perfectly_confident_answers(
    answers, labels, candidates
):
    threshold, count = helpers.choose_threshold(answers, labels, target_accuracy=1.0)
    assert threshold is None and count == candidates

    outcomes = [
        helpers.decide_swatch("swatch", answer("KESAX", top=1.0), threshold),
        helpers.decide_swatch("negative", answer("no_match", top=1.0), threshold),
        helpers.decide_swatch("defer", answer("uncertain", top=1.0), threshold),
    ]
    assert [o.label for o in outcomes] == [None, None, None]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("swatch", "negative", "defer")
    assert [i.reason for i in queue.pending()] == [
        "no validated threshold",
        "no validated threshold",
        "the answer is uncertain",
    ]


def test_calibration_does_not_swallow_unrelated_input_errors():
    with pytest.raises(ValueError, match="zip"):
        helpers.choose_threshold([answer("uncertain")], [], target_accuracy=1.0)


def test_the_review_queue_the_notebook_fills_from_test_holds_these_captures_and_reasons():
    # Literals typed from the committed fixtures: with the threshold frozen on validation, six of
    # the sixteen test examples go to review and ten are delivered.
    answers = stored_answers()
    threshold = frozen_threshold(answers)
    test = [e for e in load_inputs(RECIPE) if e.split == "test"]
    outcomes = [helpers.decide_swatch(e.fields["capture"], answers[e.id], threshold) for e in test]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("Q-2006", "Q-2007", "Q-2010", "Q-2012", "Q-2013", "Q-2014")
    assert [i["reason"] for i in queue.to_dicts()] == [
        "confidence below the threshold",
        "confidence below the threshold",
        "confidence below the threshold",
        "confidence below the threshold",
        "the answer is uncertain",
        "confidence below the threshold",
    ]
    assert [o.label for o in outcomes if o.kind == "answered"] == [
        "KESAX",
        "NABAN",
        "LIPIX",
        "NOTUN",
        "RINER",
        "KESAX",
        "RINER",
        "no_match",
        "NOTUN",
        "PRANIS",
    ]


# --- the fixtures ------------------------------------------------------------------------------


def test_split_sizes_and_gold_labels_are_the_ones_the_notebook_reports():
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    assert Counter(e.split for e in examples) == {"validation": 14, "test": 16, "demo": 1}
    assert len(examples) == 31 and len(labels) == 30
    assert Counter(labels[e.id] for e in examples if e.split == "validation") == {
        "KESAX": 2,
        "NABAN": 2,
        "LIPIX": 3,
        "NOTUN": 1,
        "RINER": 1,
        "PRANIS": 1,
        "no_match": 2,
        "uncertain": 2,
    }
    assert Counter(labels[e.id] for e in examples if e.split == "test") == {
        "KESAX": 2,
        "NABAN": 2,
        "LIPIX": 1,
        "NOTUN": 2,
        "RINER": 2,
        "PRANIS": 2,
        "no_match": 3,
        "uncertain": 2,
    }


def test_the_hard_cases_are_present_with_the_gold_labels_the_notebook_names():
    labels = load_labels(RECIPE)
    # a material the collection does not hold, near misses of two swatches, and a frame with no
    # sample card at all
    assert [labels[i] for i in ("v10", "v11", "t10", "t11", "t12")] == ["no_match"] * 5
    # soft focus hides the texture of the close pair, so either could be the material
    assert [labels[i] for i in ("v12", "v13", "t13", "t14")] == ["uncertain"] * 4
    # soft focus that does not matter: no other swatch shares the rest, so the swatch is the answer
    assert [labels[i] for i in ("v14", "t15")] == ["LIPIX", "NOTUN"]
    # the close pair, which differs only in texture, each seen on its own
    assert [labels[i] for i in ("v01", "v02", "v07", "v08", "t01", "t02", "t07", "t08")] == [
        "KESAX",
        "NABAN",
        "KESAX",
        "NABAN",
        "KESAX",
        "NABAN",
        "KESAX",
        "NABAN",
    ]


def test_the_same_swatch_appears_under_several_lights_with_the_same_gold_label():
    examples = {e.id: e for e in load_inputs(RECIPE)}
    labels = load_labels(RECIPE)
    lights = {}
    for ident, label in labels.items():
        condition = examples[ident].fields["condition"]
        if label in helpers.OPTIONS[:6] and condition in ("studio", "warm", "cool", "dim"):
            lights.setdefault(label, set()).add(condition)
    # every swatch is seen under at least two different lights, and the gold label is the swatch
    # under each of them
    assert all(len(seen) >= 2 for seen in lights.values()), lights
    assert sorted(lights) == sorted(helpers.OPTIONS[:6])


def test_every_query_is_drawn_under_a_condition_and_most_differ_from_the_reference():
    conditions = {e.id: e.fields["condition"] for e in load_inputs(RECIPE)}
    assert set(conditions.values()) == set(helpers.CONDITIONS)
    # The reference images are drawn in even white light on a plain background, centred
    # ("reference"). "studio" keeps that light and only shifts the card in the frame.
    assert Counter(conditions.values()) == {
        "studio": 6,
        "warm": 6,
        "cool": 4,
        "dim": 4,
        "table": 5,
        "soft": 6,
    }


def test_no_query_has_the_bytes_of_a_reference_or_of_another_query():
    hashes = {}
    for path in sorted((RECIPE / "assets").glob("*.png")):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(hashes) == 37 and len(set(hashes.values())) == 37
    assert sum(name.startswith("reference-") for name in hashes) == 6
    assert sum(name.startswith("query-") for name in hashes) == 31


def test_every_image_can_be_redrawn_from_its_manifest_entry():
    # Every entry names build_fixtures.py:draw_swatch and the arguments that redraw it; the redrawn
    # pixels must be the committed pixels.
    module = load_build_fixtures()
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert len(manifest["assets"]) == 37
    for entry in manifest["assets"]:
        assert entry["generator"] == "build_fixtures.py:draw_swatch"
        redrawn = module.draw_swatch(**entry["parameters"])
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
            assert labels[row[0]] == helpers.gold_label(module.visible_of(row)), row[0]


# --- the request's images ----------------------------------------------------------------------


def test_every_request_carries_seven_copies_of_seven_distinct_images():
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        profile = image_request_profile(state, questions, assets)
        assert (profile.copies, profile.distinct_assets, profile.state_copies) == (7, 7, 1)
        assert dict(profile.per_question) == {"swatch": 6}


def test_the_declared_budget_is_one_request_per_example_with_seven_images_each():
    budget = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))
    main = budget["backends"]["main"]
    examples = load_inputs(RECIPE)
    assert main["requests"] == len(examples) == 31
    assert main["profile"] == {"images": 7 * 31, "distinct_images": 7 * 31}


# --- the stored answers ------------------------------------------------------------------------


def test_stored_answers_are_not_all_right():
    # A wrong answer anywhere is a weak guard: it would still pass even if a confidence gate caught
    # every mistake. Mirror the notebook's own threshold selection (the lowest confidence at which
    # every validation answer that is not `uncertain` and clears it is right) and require a wrong
    # `test` answer at or above it: a mistake the frozen rule delivers, which is what evaluating
    # on `test` exists to catch.
    answers = stored_answers()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    validation = [e for e in examples if e.split == "validation"]
    pool = [
        (answers[e.id].choice == labels[e.id], answers[e.id].confidence)
        for e in validation
        if answers[e.id].choice != "uncertain"
    ]
    threshold = select_confidence_threshold(
        [ok for ok, _ in pool], [c for _, c in pool], target_accuracy=1.0
    )
    test = [e for e in examples if e.split == "test"]
    wrong_and_confident = [
        e.id
        for e in test
        if answers[e.id].choice not in (labels[e.id], "uncertain")
        and answers[e.id].confidence >= threshold
    ]
    assert wrong_and_confident == ["t08"]
    # and a wrong answer that the gate does catch, on a gold `uncertain` example
    assert helpers.decide_swatch("Q-2014", answers["t14"], threshold).kind == "review"
    assert answers["t14"].choice == "KESAX" and labels["t14"] == "uncertain"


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
