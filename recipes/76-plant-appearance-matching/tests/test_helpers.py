"""Tests for recipe 76's helpers. They load the helpers by file path."""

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

OPTIONS = ["RAGOS", "RIZOX", "GEBIM", "ROLAN", "unknown"]


def load_build_fixtures():
    spec = importlib.util.spec_from_file_location(
        "recipe76_build_fixtures", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answer(choice, top=0.5):
    """A Choice answer over the five options whose top option is ``choice`` at probability
    ``top`` (at least 0.21, so it is the largest); the others share the rest equally."""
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
        found[example.id] = backend.decide(state, questions, assets=assets)["group"]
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


# --- the groups and the question ---------------------------------------------------------------


def test_the_groups_are_four_and_the_options_add_unknown():
    assert [group.name for group in helpers.GROUPS] == OPTIONS[:4]
    assert list(helpers.OPTIONS) == OPTIONS
    assert [(g.name, g.leaf, g.colour, g.flower) for g in helpers.GROUPS] == [
        ("RAGOS", "round", "green", "pink"),
        ("RIZOX", "round", "green", "amber"),
        ("GEBIM", "spiky", "teal", "none"),
        ("ROLAN", "narrow", "purple", "amber"),
    ]


def test_exactly_one_pair_of_groups_differs_in_one_trait():
    pairs = []
    groups = helpers.GROUPS
    for first in range(len(groups)):
        for second in range(first + 1, len(groups)):
            differing = [
                t for t in helpers.TRAITS if getattr(groups[first], t) != getattr(groups[second], t)
            ]
            if len(differing) == 1:
                pairs.append((groups[first].name, groups[second].name, differing[0]))
    assert pairs == [("RAGOS", "RIZOX", "flower")]


def test_every_group_has_a_compact_and_a_tall_example_at_its_own_path():
    for group in helpers.GROUPS:
        assert group.example_paths == (
            f"assets/example-{group.name.lower()}-compact.png",
            f"assets/example-{group.name.lower()}-tall.png",
        )
    with pytest.raises(ValueError, match="size"):
        helpers.GROUPS[0].example_path("huge")


def test_the_question_is_one_choice_with_two_example_images_in_every_group_criterion():
    questions = helpers.build_questions()
    assert list(questions) == ["group"]
    question = questions["group"]
    assert question.to_dict()["type"] == "choice"
    assert list(question.criteria) == OPTIONS
    examples = helpers.example_assets()
    assert list(examples) == OPTIONS[:4]
    for name, pairs in examples.items():
        assert len(pairs) == 2
        for reference, _asset in pairs:
            assert question.criteria[name].count(reference) == 1
            assert reference.startswith("image:sha256:")
        assert (
            "only group whose examples agree with every visible trait" in (question.criteria[name])
        )
    # unknown is words only, so it carries no copy of any image.
    assert "image:sha256:" not in question.criteria["unknown"]
    assert "image:sha256:" not in question.instructions
    assert question.instructions.startswith(
        "Which option is the appearance group of the potted plant in the `query` image?"
    )
    assert question.criteria["unknown"].startswith("The plant in the query cannot be given one")
    assert "two or more groups still agree" in question.criteria["unknown"]


def test_the_state_holds_the_query_once_and_the_assets_hold_it_with_the_eight_examples():
    example = load_inputs(RECIPE)[0]
    state, assets = helpers.build_request(example.fields)
    assert list(state) == ["query"]
    assert state["query"] in assets
    assert len(assets) == 9
    assert [ref for ref in assets if ref != state["query"]] == [
        ref for pairs in helpers.example_assets().values() for ref, _ in pairs
    ]


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # The fixture validator cannot see question drift; this test can. One request per example.
    # The key covers every image's bytes, the eight examples in the criteria included, so a
    # changed picture or a changed criterion fails here.
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_the_request_builder_accepts_a_labeled_example_as_a_query():
    # A real user may submit a group's own example picture; only the fixtures forbid it.
    example = helpers.GROUPS[0].example_paths[0]
    state, assets = helpers.build_request(
        {"image": example, "capture": "P-0", "condition": "studio"}
    )
    assert state["query"] in assets
    assert len(assets) == 8


def test_example_assets_returns_equal_but_independent_dicts_each_call():
    first, second = helpers.example_assets(), helpers.example_assets()
    assert first == second
    name = helpers.GROUPS[0].name
    first[name][0][1]["data_base64"] = "changed"
    first.pop(helpers.GROUPS[1].name)
    again = helpers.example_assets()
    assert again == second
    assert list(again) == [group.name for group in helpers.GROUPS]


def test_example_assets_follow_a_rewritten_example_file(tmp_path, monkeypatch):
    shutil.copytree(RECIPE / "assets", tmp_path / "assets")
    monkeypatch.setattr(helpers, "ROOT", tmp_path)
    first = helpers.example_assets()
    target = tmp_path / helpers.GROUPS[0].example_paths[1]
    with Image.open(target) as picture:
        changed = picture.convert("RGB")
    changed.putpixel((0, 0), (1, 2, 3))
    changed.save(target)
    name = helpers.GROUPS[0].name
    again = helpers.example_assets()[name]
    assert again[0][0] == first[name][0][0]
    assert again[1][0] != first[name][1][0]


def test_two_examples_with_the_same_bytes_are_refused(tmp_path, monkeypatch):
    shutil.copytree(RECIPE / "assets", tmp_path / "assets")
    monkeypatch.setattr(helpers, "ROOT", tmp_path)
    shutil.copyfile(
        tmp_path / helpers.GROUPS[0].example_paths[0], tmp_path / helpers.GROUPS[1].example_paths[0]
    )
    with pytest.raises(ValueError, match="share one image"):
        helpers.example_assets()


# --- the gold label ----------------------------------------------------------------------------


def test_candidates_are_the_groups_that_agree_with_every_visible_trait():
    full = {"leaf": "round", "colour": "green", "flower": "pink"}
    assert helpers.candidates(full) == ["RAGOS"]
    assert helpers.candidates({**full, "flower": None}) == ["RAGOS", "RIZOX"]
    assert helpers.candidates({**full, "colour": None}) == ["RAGOS"]
    assert helpers.candidates({"leaf": "round", "colour": "green", "flower": "none"}) == []
    assert helpers.candidates({"leaf": None, "colour": "teal", "flower": "none"}) == ["GEBIM"]
    assert helpers.candidates({"leaf": None, "colour": None, "flower": "amber"}) == [
        "RIZOX",
        "ROLAN",
    ]
    with pytest.raises(ValueError, match="exactly"):
        helpers.candidates({"leaf": "round"})


def test_the_gold_label_is_the_group_or_unknown():
    assert helpers.gold_label({"leaf": "spiky", "colour": "teal", "flower": "none"}) == "GEBIM"
    assert helpers.gold_label({"leaf": "spiky", "colour": "purple", "flower": "pink"}) == "unknown"
    assert helpers.gold_label({"leaf": "round", "colour": "green", "flower": "none"}) == "unknown"
    assert helpers.gold_label({"leaf": "round", "colour": "green", "flower": None}) == "unknown"
    assert helpers.gold_label({"leaf": "narrow", "colour": "purple", "flower": None}) == "ROLAN"
    assert helpers.gold_label(None) == "unknown"


def test_hiding_a_trait_makes_a_group_unknown_only_when_another_group_shares_the_rest():
    # Re-derived by counting, not by calling candidates: hide one trait of a group and count the
    # groups that share the other two.
    for group in helpers.GROUPS:
        for hidden in helpers.TRAITS:
            kept = [t for t in helpers.TRAITS if t != hidden]
            sharing = sum(
                all(getattr(other, t) == getattr(group, t) for t in kept)
                for other in helpers.GROUPS
            )
            visible = {t: (None if t == hidden else getattr(group, t)) for t in helpers.TRAITS}
            expected = group.name if sharing == 1 else "unknown"
            assert helpers.gold_label(visible) == expected, (group.name, hidden)


# --- the rule ----------------------------------------------------------------------------------


def test_a_confident_group_is_delivered_and_a_less_confident_one_is_reviewed():
    shown = answer("RAGOS", top=0.8)  # confidence (0.8 - 1/5) / (1 - 1/5) = 0.75
    assert shown.confidence == pytest.approx(0.75)
    delivered = helpers.decide_group("P-1", shown, 0.74)
    assert (delivered.kind, delivered.label, delivered.reason) == (
        "answered",
        "RAGOS",
        "confident answer",
    )
    reviewed = helpers.decide_group("P-1", shown, 0.76)
    assert (reviewed.kind, reviewed.label, reviewed.reason) == (
        "review",
        None,
        "confidence below the threshold",
    )
    assert reviewed.choice == "RAGOS"


def test_a_nan_confidence_is_a_review_not_a_delivery():
    shown = SimpleNamespace(choice="RAGOS", confidence=float("nan"))
    for threshold in (0.0, 0.5, 1.0):
        found = helpers.decide_group("P-1", shown, threshold)
        assert (found.kind, found.reason) == ("review", "confidence below the threshold")
        assert found.label is None


def test_unknown_is_a_review_at_every_confidence_and_threshold():
    for top in (0.3, 0.5, 0.9, 0.999):
        for threshold in (None, 0.0, 0.5, 1.0):
            found = helpers.decide_group("P-1", answer("unknown", top=top), threshold)
            assert (found.kind, found.label, found.reason) == (
                "review",
                None,
                "the answer is unknown",
            )


def test_over_a_grid_the_outcome_is_a_review_exactly_below_the_threshold():
    for step in range(21, 100):
        shown = answer("ROLAN", top=step / 100)
        for threshold in (0.0, 0.25, 0.5, 0.75, 1.0):
            found = helpers.decide_group("P-1", shown, threshold)
            if shown.confidence < threshold:
                assert (found.kind, found.reason) == ("review", "confidence below the threshold")
            else:
                assert found.kind == "answered" and found.label == "ROLAN"


def test_an_option_outside_the_list_or_a_threshold_outside_zero_to_one_raises():
    outside = ChoiceAnswer.from_probabilities({"RAGOS": 0.1, "ZZZZZ": 0.9}, Provenance.synthetic())
    with pytest.raises(ValueError, match="ZZZZZ"):
        helpers.decide_group("P-1", outside, 0.5)
    with pytest.raises(ValueError, match="threshold"):
        helpers.decide_group("P-1", answer("RAGOS", top=0.9), 1.1)
    with pytest.raises(ValueError, match="threshold"):
        helpers.decide_group("P-1", answer("RAGOS", top=0.9), -0.1)


def test_queue_reviews_queues_only_reviews_with_their_reasons():
    outcomes = [
        helpers.decide_group("P-1", answer("RAGOS", top=0.9), 0.5),  # delivered
        helpers.decide_group("P-2", answer("RIZOX", top=0.3), 0.5),  # below the threshold
        helpers.decide_group("P-3", answer("unknown", top=0.95), 0.5),  # a deferral
        helpers.decide_group("P-4", answer("GEBIM", top=0.9), 0.5),  # delivered, nothing written
    ]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("P-2", "P-3")
    assert [(i["id"], i["item"], i["reason"]) for i in queue.to_dicts()] == [
        (0, {"capture": "P-2", "model_choice": "RIZOX"}, "confidence below the threshold"),
        (1, {"capture": "P-3", "model_choice": "unknown"}, "the answer is unknown"),
    ]


@pytest.mark.parametrize(
    ("answers", "labels", "candidates"),
    [
        ([answer("unknown", top=1.0)], ["unknown"], 0),
        ([answer("RAGOS", top=1.0), answer("RIZOX", top=0.9)], ["RIZOX", "RIZOX"], 2),
    ],
)
def test_infeasible_calibration_withholds_even_perfectly_confident_answers(
    answers, labels, candidates
):
    threshold, count = helpers.choose_threshold(answers, labels, target_accuracy=1.0)
    assert threshold is None and count == candidates

    outcomes = [
        helpers.decide_group("group", answer("RAGOS", top=1.0), threshold),
        helpers.decide_group("defer", answer("unknown", top=1.0), threshold),
    ]
    assert [o.label for o in outcomes] == [None, None]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("group", "defer")
    assert [i.reason for i in queue.pending()] == [
        "no validated threshold",
        "the answer is unknown",
    ]


def test_calibration_does_not_swallow_unrelated_input_errors():
    with pytest.raises(ValueError, match="zip"):
        helpers.choose_threshold([answer("unknown")], [], target_accuracy=1.0)


def test_the_review_queue_the_notebook_fills_from_test_holds_these_captures_and_reasons():
    # Literals typed from the committed fixtures: with the threshold frozen on validation, seven
    # of the sixteen test examples go to review and nine are delivered.
    answers = stored_answers()
    threshold = frozen_threshold(answers)
    test = [e for e in load_inputs(RECIPE) if e.split == "test"]
    outcomes = [helpers.decide_group(e.fields["capture"], answers[e.id], threshold) for e in test]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == (
        "P-2006",
        "P-2007",
        "P-2010",
        "P-2011",
        "P-2012",
        "P-2013",
        "P-2014",
    )
    assert [i["reason"] for i in queue.to_dicts()] == [
        "confidence below the threshold",
        "confidence below the threshold",
        "the answer is unknown",
        "the answer is unknown",
        "confidence below the threshold",
        "the answer is unknown",
        "confidence below the threshold",
    ]
    assert [o.label for o in outcomes if o.kind == "answered"] == [
        "RAGOS",
        "RIZOX",
        "GEBIM",
        "ROLAN",
        "GEBIM",
        "RAGOS",
        "ROLAN",
        "ROLAN",
        "GEBIM",
    ]


# --- the fixtures ------------------------------------------------------------------------------


def test_split_sizes_and_gold_labels_are_the_ones_the_notebook_reports():
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    assert Counter(e.split for e in examples) == {"validation": 14, "test": 16, "demo": 1}
    assert len(examples) == 31 and len(labels) == 30
    assert Counter(labels[e.id] for e in examples if e.split == "validation") == {
        "RAGOS": 3,
        "RIZOX": 2,
        "GEBIM": 3,
        "ROLAN": 2,
        "unknown": 4,
    }
    assert Counter(labels[e.id] for e in examples if e.split == "test") == {
        "RAGOS": 2,
        "RIZOX": 2,
        "GEBIM": 3,
        "ROLAN": 4,
        "unknown": 5,
    }


def test_the_hard_cases_are_present_with_the_gold_labels_the_notebook_names():
    labels = load_labels(RECIPE)
    # an appearance no group holds, a near miss of one group, and a pot with no plant
    assert [labels[i] for i in ("v10", "v11", "t10", "t11", "t12")] == ["unknown"] * 5
    # a hidden flower on the pair that differs only in its flower
    assert [labels[i] for i in ("v12", "v13", "t13", "t14")] == ["unknown"] * 4
    # a hidden flower that does not matter: the group is still the answer
    assert [labels[i] for i in ("v14", "t15")] == ["GEBIM", "ROLAN"]
    # the two groups that differ in exactly one trait, each seen on its own
    assert [labels[i] for i in ("v01", "v02", "v07", "v08", "t01", "t02", "t07", "t08")] == [
        "RAGOS",
        "RIZOX",
        "RAGOS",
        "RIZOX",
        "RAGOS",
        "RIZOX",
        "RAGOS",
        "RIZOX",
    ]


def test_every_query_is_drawn_under_a_condition_and_most_differ_from_the_examples():
    conditions = {e.id: e.fields["condition"] for e in load_inputs(RECIPE)}
    assert set(conditions.values()) == {"studio", "dim", "noisy", "far", "sill"}
    # The examples are drawn in even light on a plain background, centred ("reference").
    # "studio" keeps those conditions and only shifts the pot in the frame.
    assert Counter(conditions.values()) == {"studio": 8, "dim": 8, "sill": 6, "far": 5, "noisy": 4}


def test_no_query_has_the_bytes_of_an_example_or_of_another_query():
    hashes = {}
    for path in sorted((RECIPE / "assets").glob("*.png")):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(hashes) == 39 and len(set(hashes.values())) == 39
    assert sum(name.startswith("example-") for name in hashes) == 8
    assert sum(name.startswith("query-") for name in hashes) == 31


def test_every_image_can_be_redrawn_from_its_manifest_entry():
    # Every entry names build_fixtures.py:draw_plant and the arguments that redraw it; the
    # redrawn pixels must be the committed pixels.
    module = load_build_fixtures()
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert len(manifest["assets"]) == 39
    for entry in manifest["assets"]:
        assert entry["generator"] == "build_fixtures.py:draw_plant"
        redrawn = module.draw_plant(**entry["parameters"])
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


def test_every_request_carries_nine_copies_of_nine_distinct_images():
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        profile = image_request_profile(state, questions, assets)
        assert (profile.copies, profile.distinct_assets, profile.state_copies) == (9, 9, 1)
        assert dict(profile.per_question) == {"group": 8}


def test_the_declared_budget_is_one_request_per_example_with_nine_images_each():
    budget = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))
    main = budget["backends"]["main"]
    examples = load_inputs(RECIPE)
    assert main["requests"] == len(examples) == 31
    assert main["profile"] == {"images": 9 * 31, "distinct_images": 9 * 31}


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
    # and a wrong answer that the gate does catch, on a gold `unknown` example
    assert helpers.decide_group("P-2014", answers["t14"], threshold).kind == "review"
    assert answers["t14"].choice == "RAGOS" and labels["t14"] == "unknown"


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
