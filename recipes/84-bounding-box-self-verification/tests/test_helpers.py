"""Tests for recipe 84's helpers. They load the helpers by file path."""

import ast
import base64
import contextvars
import functools
import importlib.util
import io
import json
import re
import shutil
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import (
    AuditedBackend,
    BoxAnswer,
    NoulAnswer,
    Provenance,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import gold_box, image_reference

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def noul(p):
    return NoulAnswer(p, Provenance.synthetic())


def box_answer(box, confidence=0.8):
    return BoxAnswer(box, confidence, Provenance.synthetic())


def gold(box):
    return {"present": False} if box is None else {"present": True, "box": box}


def edges(left=0.06, top=0.06, right=0.06, bottom=0.06):
    """Four edge answers, as ``p`` of "continues past this edge"."""
    return {
        "continues_left": noul(left),
        "continues_top": noul(top),
        "continues_right": noul(right),
        "continues_bottom": noul(bottom),
    }


class Recorder:
    """Passes every request to the replay backend and keeps its replay key, in order."""

    def __init__(self, backend):
        self.backend = backend
        self.keys = []

    def decide(self, state, questions, *, assets=None):
        self.keys.append(replay_key(state, questions, assets=assets))
        return self.backend.decide(state, questions, assets=assets)


def replay():
    return get_backend(fixtures=responses_path(RECIPE), images=True)


def split(name):
    return [e for e in load_inputs(RECIPE) if e.split == name]


def run(examples, gates):
    backend = replay()
    return [helpers.verify(backend, e.fields["image"], *gates) for e in examples]


def frozen_gates():
    """Both gates, chosen on validation exactly as the notebook's python-rule cell chooses them."""
    labels = load_labels(RECIPE)
    validation = split("validation")
    checks = run(validation, (0.0, 0.0))
    gold_labels = [labels[e.id] for e in validation]
    presence_gate = select_confidence_threshold(
        *helpers.presence_pool(checks, gold_labels), target_accuracy=1.0
    )
    edge_gate = select_confidence_threshold(
        *helpers.edge_pool(checks, gold_labels), target_accuracy=1.0
    )
    return presence_gate, edge_gate


# -- questions -------------------------------------------------------------------------------


def test_questions_are_built_by_python():
    questions = helpers.build_questions()
    assert list(questions) == ["locate", "edges"]
    assert list(questions["locate"]) == ["present", "location"]
    assert list(questions["edges"]) == [f"continues_{edge}" for edge in helpers.EDGES]
    present = questions["locate"]["present"].to_dict()
    assert present["type"] == "noul"
    assert present["criteria"]["true"] == (
        "At least part of a green plank with a dark outline is visible in `picture`."
    )
    location = questions["locate"]["location"].to_dict()
    assert location["type"] == "box"
    assert "a blue plank or a green disc is not the target" in location["instructions"]
    for edge in helpers.EDGES:
        asked = questions["edges"][f"continues_{edge}"].to_dict()
        assert asked["type"] == "noul"
        # Worded so a high value is the condition Python acts on: this edge must move.
        assert asked["criteria"]["true"] == (
            f"The {edge} edge of `crop` cuts through the green plank with a dark outline."
        )
    with pytest.raises(ValueError):
        helpers.edge_question("middle")


# -- fixtures and images ---------------------------------------------------------------------


def test_every_replay_key_in_the_fixtures_matches_the_current_requests():
    # Each example lists the key of every request its check sends, in order: one to four.
    # Validation and the demo run with both gates at 0 and test with the frozen gates, as in the
    # notebook. The key covers the bytes of every crop, so a changed picture or cut fails here.
    gates = frozen_gates()
    for example in load_inputs(RECIPE):
        recorder = Recorder(replay())
        found = helpers.verify(
            recorder, example.fields["image"], *(gates if example.split == "test" else (0.0, 0.0))
        )
        assert tuple(recorder.keys) == tuple(example.replay_keys), example.id
        assert found.requests == len(recorder.keys)


def test_every_scene_can_be_redrawn_from_its_manifest_entry():
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert manifest["assets"], "the image recipe must have manifest entries"
    for entry in manifest["assets"]:
        module, separator, function = entry["generator"].partition(":")
        assert separator and function, "each entry must name a generator function"
        if module == "jev_cookbook.synthetic_images":
            assert si.check_reproducible(RECIPE, entry) in ("unchanged", "kept-committed-bytes")
        else:
            assert module == "build_fixtures.py", "extend the regeneration test for this script"
            definitions = ast.parse((RECIPE / module).read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef) and node.name == function for node in definitions
            )
            checks = ast.parse((RECIPE / "tests" / "test_build_fixtures.py").read_text()).body
            assert any(
                isinstance(node, ast.FunctionDef)
                and node.name == "test_the_generator_reproduces_the_committed_fixtures_and_images"
                for node in checks
            )


def test_a_picture_of_another_size_is_refused(tmp_path):
    path = tmp_path / "wrong.png"
    Image.new("RGB", (1200, 900), "white").save(path)
    with pytest.raises(ValueError):
        helpers.load_picture(str(path))


# -- the crop --------------------------------------------------------------------------------


def test_the_crop_is_padded_inside_the_picture_and_never_too_thin():
    for box in [
        (100, 100, 300, 200),
        (0, 0, 120, 60),
        (300, 300, 800, 310),
        (590, 10, 600, 870),
        (1000, 700, 1200, 880),
    ]:
        left, top, right, bottom = helpers.crop_window(box)
        assert 0 <= left <= box[0] and 0 <= top <= box[1]
        assert box[2] <= right <= 1200 and box[3] <= bottom <= 880
        width, height = right - left, bottom - top
        assert width <= helpers.MAX_ASPECT * height and height <= helpers.MAX_ASPECT * width


def test_the_crop_maps_back_to_the_picture_exactly():
    picture = Image.new("RGB", helpers.IMAGE_SIZE, "white")
    crop = helpers.cut_crop(picture, (400, 300, 640, 400))
    whole = {"left": 0.0, "top": 0.0, "right": 1.0, "bottom": 1.0}
    left, top, right, bottom = crop.bounds
    assert crop.transform.to_original(whole) == pytest.approx(
        {"left": left / 1200, "top": top / 880, "right": right / 1200, "bottom": bottom / 880}
    )
    assert min(crop.image.size) >= 280


# -- the presence rule -----------------------------------------------------------------------


def test_the_presence_rule():
    where = box_answer({"left": 0.25, "top": 0.25, "right": 0.5, "bottom": 0.5})
    unsure_no = helpers.locate_step(noul(0.3), where, 0.6)
    assert (unsure_no.kind, unsure_no.reason) == ("review", helpers.BELOW_GATE)
    unsure_yes = helpers.locate_step(noul(0.7), where, 0.6)
    assert (unsure_yes.kind, unsure_yes.reason) == ("review", helpers.BELOW_GATE)
    assert helpers.locate_step(noul(0.1), where, 0.6).kind == "absent"
    assert helpers.locate_step(noul(0.9), where, 0.6) == (300, 220, 600, 440)


def test_a_gate_outside_zero_to_one_is_an_error():
    where = box_answer({"left": 0.25, "top": 0.25, "right": 0.5, "bottom": 0.5})
    with pytest.raises(ValueError):
        helpers.locate_step(noul(0.9), where, 1.5)
    with pytest.raises(ValueError):
        helpers.edge_step((0, 0, 10, 10), (0, 0, 10, 10), edges(), 1, -0.1)


# -- the edge rule ---------------------------------------------------------------------------


def test_python_moves_only_the_continuing_edges_by_half_a_side():
    box = (400, 300, 600, 400)
    assert helpers.adjust(box, ("left",)) == (300, 300, 600, 400)
    assert helpers.adjust(box, ("top", "bottom")) == (400, 250, 600, 450)
    assert helpers.adjust((10, 20, 200, 300), ("left", "top")) == (0, 0, 200, 300)
    assert helpers.adjust((1100, 800, 1190, 870), ("right", "bottom")) == (1100, 800, 1200, 880)
    assert helpers.adjust(box, ()) == box


def test_the_edge_rule_in_order():
    box, first = (400, 300, 600, 400), (400, 300, 600, 400)
    gate = 0.8
    # 1. any unconfident edge answer is a review, even when another edge is confidently cut
    unsure = helpers.edge_step(box, first, edges(left=0.97, top=0.6), 1, gate)
    assert (unsure.kind, unsure.reason) == ("review", helpers.BELOW_GATE)
    # 2. nothing cut: the rectangle is final
    done = helpers.edge_step(box, first, edges(), 1, gate)
    assert done.kind == "located" and done.box == helpers.to_normalized(box)
    # 3. a continuing edge on the border cannot move
    border = helpers.edge_step((0, 300, 200, 400), (0, 300, 200, 400), edges(left=0.97), 1, gate)
    assert border.reason == "an edge on the picture's border cannot move"
    # 4. the retry limit
    limit = helpers.edge_step(box, first, edges(left=0.97), helpers.MAX_CHECKS, gate)
    assert limit.reason == "the retry limit is reached and an edge still cuts it"
    # 5. the size limit, against the first rectangle
    narrow = (500, 300, 600, 400)
    grown = (300, 300, 600, 400)  # three times the first width: one more move passes the limit
    size = helpers.edge_step(grown, narrow, edges(left=0.97), 2, gate)
    assert size.reason == "moving the edges would pass the size limit"
    # 6. otherwise the adjusted rectangle
    assert helpers.edge_step(box, first, edges(right=0.97), 1, gate) == (400, 300, 700, 400)


def test_the_edge_rule_holds_for_any_answer():
    # Whatever the four answers, the rule decides within MAX_CHECKS checks and never returns a
    # rectangle past the size limit or outside the picture.
    values = (0.03, 0.5, 0.97)
    first = (500, 400, 560, 430)
    for left in values:
        for top in values:
            for right in values:
                for bottom in values:
                    box = first
                    for check in range(1, helpers.MAX_CHECKS + 1):
                        verdict = helpers.edge_step(
                            box, first, edges(left, top, right, bottom), check, 0.8
                        )
                        if not isinstance(verdict, tuple):
                            break
                        assert helpers.within_size_limit(verdict, first)
                        assert 0 <= verdict[0] < verdict[2] <= 1200
                        assert 0 <= verdict[1] < verdict[3] <= 880
                        box = verdict
                    else:
                        pytest.fail("edge_step must decide by check MAX_CHECKS")


# -- gold and scoring ------------------------------------------------------------------------


def test_edge_gold_is_derived_from_the_gold_box_and_the_crop():
    target = helpers.to_normalized((400, 300, 600, 400))
    inside = helpers.edge_gold(gold(target), (380, 280, 620, 420))
    assert inside == dict.fromkeys(helpers.EDGES, False)
    cut = helpers.edge_gold(gold(target), (450, 280, 620, 350))
    assert cut == {"left": True, "top": False, "right": False, "bottom": True}
    within_tolerance = helpers.edge_gold(gold(target), (402, 300, 598, 400))
    assert within_tolerance == dict.fromkeys(helpers.EDGES, False)
    assert helpers.edge_gold(gold(None), (0, 0, 100, 100)) == dict.fromkeys(helpers.EDGES, False)
    missed = helpers.edge_gold(gold(target), (0, 0, 100, 100))
    assert missed == dict.fromkeys(helpers.EDGES, False)


def test_every_proposition_is_true_and_false_in_both_splits():
    # The guard on Noul gold coverage cannot discover these nested questions, so this test
    # checks what it would: each of the five propositions is seen true and false in validation
    # and in test, all 16 combinations of continuing edges occur, and flipping each one alone
    # changes what Python does in at least one row per split.
    gates = frozen_gates()
    labels = load_labels(RECIPE)
    combinations = set()
    for name, split_gates in (("validation", (0.0, 0.0)), ("test", gates)):
        examples = split(name)
        found = run(examples, split_gates)
        golds = [labels[e.id] for e in examples]
        presence = {gold_box(g) is not None for g in golds}
        assert presence == {True, False}, name
        rows = helpers.edge_rows(found, golds)
        for edge in helpers.EDGES:
            assert {truth for e, _a, truth in rows if e == edge} == {True, False}, (name, edge)
        combinations |= set(helpers.edge_combinations(found, golds))
        assert any(helpers.presence_decides(f, gates[0]) for f in found), name
        for edge in helpers.EDGES:
            assert any(helpers.edge_decides(f, gates[1])[edge] for f in found), (name, edge)
    assert len(combinations) == 16


# -- one picture, end to end -----------------------------------------------------------------


def test_the_check_stops_as_soon_as_a_rule_decides():
    gates = frozen_gates()
    examples = {e.id: e for e in load_inputs(RECIPE)}
    backend = replay()
    expected = {
        "t01": ("located", 2),
        "t02": ("located", 3),
        "t04": ("absent", 1),
        "t06": ("review", 1),
        "t08": ("review", 4),
        "t09": ("review", 3),
    }
    for example_id, (kind, requests) in expected.items():
        found = helpers.verify(backend, examples[example_id].fields["image"], *gates)
        assert (found.result.kind, found.requests) == (kind, requests), example_id


def test_reviews_go_to_the_queue_with_their_reason():
    gates = frozen_gates()
    test = split("test")
    checks = run(test, gates)
    routed = helpers.queue_reviews(ReviewQueue(), [e.id for e in test], checks)
    assert list(routed.review_keys) == ["t06", "t07", "t08", "t09"]
    reasons = {e.id: c.result.reason for e, c in zip(test, checks, strict=True)}
    assert reasons["t06"] == reasons["t07"] == "confidence below the threshold"
    assert reasons["t08"] == "the retry limit is reached and an edge still cuts it"
    assert reasons["t09"] == "moving the edges would pass the size limit"


def test_stored_answers_are_not_all_right():
    # Mirror the notebook's own threshold selection on validation and require a wrong test answer
    # at or above each frozen gate: a mistake the gate still lets through, which is what
    # evaluating on test exists to catch.
    labels = load_labels(RECIPE)
    validation = split("validation")
    val_checks = run(validation, (0.0, 0.0))
    val_gold = [labels[e.id] for e in validation]
    presence_gate = select_confidence_threshold(
        *helpers.presence_pool(val_checks, val_gold), target_accuracy=1.0
    )
    edge_gate = select_confidence_threshold(
        *helpers.edge_pool(val_checks, val_gold), target_accuracy=1.0
    )
    test = split("test")
    checks = run(test, (presence_gate, edge_gate))
    golds = [labels[e.id] for e in test]
    wrong_edges = [
        answer
        for _edge, answer, truth in helpers.edge_rows(checks, golds)
        if helpers.says_yes(answer) != truth and helpers.answer_confidence(answer) >= edge_gate
    ]
    assert wrong_edges, "expected at least one confidently wrong edge answer"
    wrong_presence = [
        c
        for c, g in zip(checks, golds, strict=True)
        if not helpers.presence_correct(c, g)
        and helpers.answer_confidence(c.present) >= presence_gate
    ]
    assert wrong_presence, "expected at least one confidently wrong presence answer"


# -- no first box: nothing is normalized, drawn or cropped -----------------------------------

VALID_BOX = {"left": 0.25, "top": 0.25, "right": 0.5, "bottom": 0.5}
DEMO_IMAGE = "assets/board-d01.png"


class FirstRequestOnly:
    """A stand-in for Jev that answers the first request with fixed replies, as plain objects so
    an unusable rectangle can be written, and fails the test on any later request."""

    def __init__(self, present, location):
        self.replies = {"present": present, "location": location}
        self.requests = []

    def decide(self, state, questions, *, assets=None):
        self.requests.append(tuple(questions))
        if "present" not in questions:
            raise AssertionError("a crop was requested although there is no first rectangle")
        return self.replies


@pytest.mark.parametrize(
    ("present", "location", "gates", "kind", "reason"),
    [
        # a confident no, with a rectangle the Box returned anyway
        (noul(0.05), box_answer(VALID_BOX), (0.5, 0.5), "absent", None),
        # exactly one half leans to neither side: not a yes, even with both gates at 0
        (noul(0.5), box_answer(VALID_BOX), (0.0, 0.0), "absent", None),
        # a yes below the presence gate
        (noul(0.6), box_answer(VALID_BOX), (0.5, 0.5), "review", "below"),
        # a confident yes with a rectangle that is not a box
        (noul(0.95), SimpleNamespace(box=dict(VALID_BOX, left=0.6)), (0.5, 0.5), "review", "box"),
        (noul(0.95), SimpleNamespace(box={"left": 0.1}), (0.5, 0.5), "review", "box"),
        (noul(0.95), SimpleNamespace(box=None), (0.5, 0.5), "review", "box"),
        (noul(0.95), None, (0.5, 0.5), "review", "box"),
    ],
)
def test_without_a_first_box_nothing_is_normalized_drawn_or_cropped(
    present, location, gates, kind, reason
):
    stub = FirstRequestOnly(present, location)
    found = helpers.verify(stub, DEMO_IMAGE, *gates)
    assert found.result.kind == kind
    if reason == "below":
        assert found.result.reason == helpers.BELOW_GATE
    if reason == "box":
        assert found.result.reason == "the rectangle is not a valid box"
    assert found.first is None and found.checks == []
    assert found.requests == 1 and len(stub.requests) == 1
    assert found.before == found.result.outcome
    assert len(found.profiles) == 1
    picture = helpers.load_picture(DEMO_IMAGE)
    assert helpers.annotation_boxes(found) == {}
    assert helpers.annotated_png(picture, found) is None
    line = helpers.first_rectangle_line(found)
    assert line.startswith("no first rectangle")
    assert "nothing is normalized, drawn or cropped" in line
    # The lower-level steps refuse a missing rectangle instead of guessing one.
    for step in (helpers.to_normalized, helpers.crop_window):
        with pytest.raises(ValueError, match="no rectangle"):
            step(None)
    with pytest.raises(ValueError, match="no rectangle"):
        helpers.cut_crop(picture, None)


def test_the_walk_through_draws_the_first_and_the_final_rectangle_when_there_is_a_first_box():
    found = helpers.verify(replay(), DEMO_IMAGE, 0.0, 0.0)
    picture = helpers.load_picture(DEMO_IMAGE)
    assert found.first is not None
    assert list(helpers.annotation_boxes(found)) == ["first", "final"]
    assert list(helpers.annotation_boxes(found, final=False)) == ["first"]
    assert helpers.first_rectangle_line(found) == (
        f"first rectangle, in pixels of the full picture: {found.first}"
    )
    for final in (True, False):
        data = helpers.annotated_png(picture, found, final=final)
        assert data.startswith(b"\x89PNG\r\n\x1a\n")


# -- request profiles ------------------------------------------------------------------------


def test_every_request_keeps_its_shared_image_profile_and_none_is_added():
    gates = frozen_gates()
    examples = load_inputs(RECIPE)
    audited = AuditedBackend(replay(), label="main")
    searches = [
        helpers.verify(audited, e.fields["image"], *(gates if e.split == "test" else (0.0, 0.0)))
        for e in examples
    ]
    rows = helpers.request_profiles([e.id for e in examples], searches)
    totals = helpers.profile_totals(rows)
    audit = audited.audit()
    budget = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    # 73 requests, each carrying one copy of one distinct image, counted from the requests alone.
    assert totals["requests"] == len(rows) == audit["decide_calls"] == budget["requests"] == 73
    assert totals["requests"] == sum(len(e.replay_keys) for e in examples)
    assert totals["copies"] == audit["profile_totals"]["images"] == budget["profile"]["images"]
    assert totals["distinct_images"] == audit["profile_totals"]["distinct_images"] == 73
    # The profile kept for each request is the one the audit counted for the same request.
    for call, (_ident, _stage, profile) in zip(audit["calls"], rows, strict=True):
        assert call["profile"] == {
            "images": profile.copies,
            "distinct_images": profile.distinct_assets,
        }
    for ident, stage, profile in rows:
        assert (profile.copies, profile.state_copies, profile.distinct_assets) == (1, 1, 1), ident
        assert profile.distinct_bytes == profile.expanded_bytes > 0
        assert stage == "locate" or stage in {f"check {n}" for n in range(1, 4)}
    assert totals["distinct_bytes"] == totals["expanded_bytes"]
    # The first request's bytes are the saved picture's file bytes, whatever the profile counts.
    for e, found in zip(examples, searches, strict=True):
        _state, assets = helpers.picture_request(e.fields["image"])
        (asset,) = assets.values()
        assert found.profiles[0].distinct_bytes == len(base64.b64decode(asset["data_base64"]))
    assert sum(stage == "locate" for _i, stage, _p in rows) == len(examples) == 29


def test_a_request_is_profiled_and_checked_before_it_is_decided():
    stub = FirstRequestOnly(noul(0.05), box_answer(VALID_BOX))
    profiles = []
    state, assets = helpers.picture_request(DEMO_IMAGE)
    helpers.image_decide(stub, state, helpers.build_questions()["locate"], assets, profiles)
    assert len(profiles) == 1 and profiles[0].copies == 1 and len(stub.requests) == 1
    helpers.image_decide(stub, state, helpers.build_questions()["locate"], assets)
    assert len(profiles) == 1 and len(stub.requests) == 2  # no sink given: nothing kept
    line = helpers.profile_line(state, helpers.build_questions()["locate"], assets)
    assert "uploaded" not in line and "would carry" in line


# -- edge gold: overlap and tolerance, and the answers written from it -----------------------


def test_edge_gold_needs_an_overlap_and_more_than_two_pixels():
    target = gold(helpers.to_normalized((400, 300, 600, 400)))
    assert helpers.EDGE_TOLERANCE == 2
    # Tolerance: a gold edge two pixels past a crop edge is rounding, three is a cut.
    assert helpers.edge_gold(target, (380, 280, 598, 420)) == dict.fromkeys(helpers.EDGES, False)
    cut = helpers.edge_gold(target, (380, 280, 597, 420))
    assert cut == {"left": False, "top": False, "right": True, "bottom": False}
    assert helpers.edge_gold(target, (403, 280, 620, 420))["left"] is True
    assert helpers.edge_gold(target, (402, 280, 620, 420))["left"] is False
    # Overlap: a crop that only touches the target, or lies beside it, is cut by no edge, though
    # the gold box reaches far past that crop's right edge.
    beside = helpers.edge_gold(target, (0, 0, 400, 880))
    assert beside == dict.fromkeys(helpers.EDGES, False)
    assert helpers.edge_gold(target, (0, 0, 401, 880))["right"] is True


def build_fixture_rows():
    spec = importlib.util.spec_from_file_location(
        "recipe84_build_fixtures_for_the_helpers_tests", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ROWS


def test_the_synthetic_edge_answers_follow_the_derived_gold_except_the_overrides():
    # build_fixtures.py answers every edge question from edge_gold unless a row overrides it, so
    # this agreement is by construction; the overrides are the only places it can fail, and they
    # are why the notebook's wrong and unconfident edge answers exist.
    rows = {row[0]: row for row in build_fixture_rows()}
    labels = load_labels(RECIPE)
    gates = frozen_gates()
    disagreements = set()
    for name, split_gates in (("validation", (0.0, 0.0)), ("test", gates)):
        examples = split(name)
        for example, found in zip(examples, run(examples, split_gates), strict=True):
            for number, check in enumerate(found.checks, start=1):
                truth = helpers.edge_gold(labels[example.id], check.crop.bounds)
                for edge in helpers.EDGES:
                    answer = check.answers[f"continues_{edge}"]
                    if helpers.says_yes(answer) != truth[edge]:
                        disagreements.add((example.id, number, edge))
    overridden = {(ident, *key) for ident, row in rows.items() for key in row[7]}
    assert disagreements and disagreements <= overridden


# -- the edge checks: gate clearance, outcomes and the limits --------------------------------


def test_every_outcome_of_an_edge_check_is_told_apart():
    box, first, gate = (400, 300, 600, 400), (400, 300, 600, 400), 0.8
    seen = {
        "accepted": helpers.edge_step(box, first, edges(), 1, gate),
        "adjusted": helpers.edge_step(box, first, edges(right=0.97), 1, gate),
        "gate": helpers.edge_step(box, first, edges(left=0.6), 1, gate),
        "border": helpers.edge_step((0, 300, 200, 400), first, edges(left=0.97), 1, gate),
        "retry": helpers.edge_step(box, first, edges(left=0.97), helpers.MAX_CHECKS, gate),
        "size": helpers.edge_step(
            (300, 300, 600, 400), (500, 300, 600, 400), edges(left=0.97), 2, gate
        ),
    }
    assert {name: helpers.edge_outcome(verdict) for name, verdict in seen.items()} == {
        name: name for name in helpers.OUTCOMES
    }
    # The border rule is exercised here, in these direct calls, and not by the replay.
    assert seen["border"].reason == helpers.BORDER


def test_one_unconfident_edge_answer_is_a_joint_review_unless_its_gate_is_left_out():
    box, gate = (400, 300, 600, 400), 0.8
    answers = edges(left=0.6, right=0.97)  # left is unconfident, right is confident and cut
    joint = helpers.edge_step(box, box, answers, 1, gate)
    assert (joint.kind, joint.reason) == ("review", helpers.BELOW_GATE)
    ungated = helpers.edge_step(box, box, answers, 1, gate, gated=("top", "right", "bottom"))
    assert ungated == (300, 300, 700, 400)  # left says yes at p = 0.6, so it moves too
    # Another unconfident edge still holds the review, so left's gate changes nothing there.
    two = edges(left=0.6, top=0.6)
    held = helpers.edge_step(box, box, two, 1, gate, gated=("top", "right", "bottom"))
    assert held == helpers.edge_step(box, box, two, 1, gate)
    nothing = helpers.edge_step(box, box, two, 1, gate, gated=())
    assert nothing == (300, 250, 600, 400)  # left and top both say yes at p = 0.6
    with pytest.raises(ValueError):
        helpers.edge_step(box, box, answers, 1, gate, gated=("middle",))
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            helpers.edge_step(box, box, answers, 1, gate, max_checks=bad)


def test_edge_clearance_is_reported_per_edge_jointly_and_apart_from_the_outcomes():
    gates = frozen_gates()
    found = run(split("test"), gates)
    clearance = helpers.edge_clearance(found, gates[1])
    rows = helpers.edge_rows(found, [load_labels(RECIPE)[e.id] for e in split("test")])
    individual = sum(helpers.confident(answer, gates[1]) for _edge, answer, _gold in rows)
    assert clearance["checks"] == 23 and len(rows) == 92
    assert sum(clearance["per_edge"].values()) == individual == 91
    assert clearance["per_edge"] == {"left": 22, "top": 23, "right": 23, "bottom": 23}
    # The rule needs all four edges to clear, so the joint figure is its own: 22 of 23 checks,
    # not the 91 of 92 answers.
    assert clearance["joint"] == 22
    outcomes = helpers.edge_outcomes(found, gates[1])
    assert outcomes == {
        "accepted": 10,
        "adjusted": 10,
        "gate": 1,
        "border": 0,
        "retry": 1,
        "size": 1,
    }
    assert sum(outcomes.values()) == clearance["checks"]
    assert clearance["joint"] == clearance["checks"] - outcomes["gate"]
    # The reviews the checks end in, and the presence review (t06), are what the pictures end in.
    finals = {e.id: f.result.kind for e, f in zip(split("test"), found, strict=True)}
    assert [i for i, kind in finals.items() if kind == "review"] == ["t06", "t07", "t08", "t09"]
    # The border rule never fires on the committed answers, in either split.
    validation = run(split("validation"), (0.0, 0.0))
    assert helpers.edge_outcomes(validation, gates[1])["border"] == 0


def test_the_first_t02_edge_check_replays_as_a_retry_limit_review_without_a_request():
    gates = frozen_gates()
    t02 = next(e for e in split("test") if e.id == "t02")
    recorder = Recorder(replay())
    found = helpers.verify(recorder, t02.fields["image"], *gates)
    sent = len(recorder.keys)
    check = found.checks[0]
    assert sent == 3 and helpers.continuing_edges(check.answers)
    verdict = helpers.edge_step(check.box, found.first, check.answers, 1, gates[1], max_checks=1)
    assert (verdict.kind, verdict.reason) == ("review", helpers.RETRY_LIMIT)
    assert helpers.edge_outcome(verdict) == "retry"
    assert len(recorder.keys) == sent  # the replay of one check sent nothing
    # The budget is unchanged: the recipe's own limit still adjusts this same check.
    assert helpers.MAX_CHECKS == 3
    assert isinstance(helpers.edge_step(check.box, found.first, check.answers, 1, gates[1]), tuple)


# -- gates on and off, each side of each Noul boundary ----------------------------------------


def test_each_gate_is_measured_on_and_off_for_each_side_with_the_real_rules():
    gates = frozen_gates()
    for name, split_gates in (("validation", (0.0, 0.0)), ("test", gates)):
        found = run(split(name), split_gates)
        presence = helpers.presence_gate_effect(found, gates[0])
        for side in helpers.SIDES:
            members = [f for f in found if helpers.side(f.present) == side]
            changed = sum(not helpers.confident(f.present, gates[0]) for f in members)
            assert presence[side] == (len(members), changed), (name, "presence", side)
        effect = helpers.edge_gate_effect(found, gates[1])
        for edge in helpers.EDGES:
            asked = f"continues_{edge}"
            for side in helpers.SIDES:
                total = changed = 0
                for f in found:
                    for check in f.checks:
                        answer = check.answers[asked]
                        if helpers.side(answer) != side:
                            continue
                        total += 1
                        others = all(
                            helpers.confident(check.answers[f"continues_{other}"], gates[1])
                            for other in helpers.EDGES
                            if other != edge
                        )
                        changed += (not helpers.confident(answer, gates[1])) and others
                assert effect[edge][side] == (total, changed), (name, edge, side)
    test = run(split("test"), gates)
    assert helpers.presence_gate_effect(test, gates[0]) == {"yes": (14, 1), "no": (2, 0)}
    effect = helpers.edge_gate_effect(test, gates[1])
    assert {edge: sum(n for n, _c in sides.values()) for edge, sides in effect.items()} == (
        dict.fromkeys(helpers.EDGES, 23)
    )
    changed = {edge: {side: c for side, (_n, c) in sides.items()} for edge, sides in effect.items()}
    assert changed["left"] == {"yes": 1, "no": 0}  # t07's left answer, p = 0.62
    assert all(changed[edge] == {"yes": 0, "no": 0} for edge in helpers.EDGES if edge != "left")


def test_the_notebook_selects_both_thresholds_by_target_accuracy_not_min_coverage():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert source.count("select_confidence_threshold(") == 2
    assert source.count("target_accuracy=1.0") == 2
    assert "min_coverage" not in source


# -- saved crops: stable bytes for the requests that carry a crop ----------------------------
# Python cuts every crop at run time, and the committed requests' crops are also saved once each
# under assets/crops/, named from their pixels. derived_asset finds the saved file by those
# pixels and keeps its bytes under the shared byte policy (si.select_png_bytes), so a replay key
# does not depend on which PNG encoder this environment has. These tests stay offline and small:
# they use one synthetic crop and a temporary folder as the recipe root, never the committed
# files, except where a test says it checks them.


def sample_crop(shade=(255, 255, 255)):
    """The crop ``cut_crop`` makes around a rectangle of a plain picture, with a patch of ``shade``."""
    picture = Image.new("RGB", helpers.IMAGE_SIZE, "white")
    picture.paste(shade, (430, 320, 600, 380))
    return helpers.cut_crop(picture, (400, 300, 640, 400)).image


def encoded(image, level):
    """``image`` as PNG bytes at another compression level: the same pixels, other bytes."""
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=level, optimize=False)
    return buffer.getvalue()


def save_evidence(root, image, data):
    path = root / helpers.crop_path(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def crop_request_key(data):
    """The replay key of the edge request that carries a crop with exactly these PNG bytes."""
    asset = {
        "type": "image",
        "format": "png",
        "data_base64": base64.b64encode(data).decode("ascii"),
    }
    reference = image_reference(asset)
    return replay_key(
        {"crop": reference}, helpers.build_questions()["edges"], assets={reference: asset}
    )


@pytest.fixture(params=(True, False), ids=("canonical", "noncanonical"))
def canonical(request, monkeypatch):
    """Run the test under each byte policy of docs/synthetic-images.md, whatever the machine is."""
    monkeypatch.setattr(si, "bytes_are_canonical", lambda: request.param)
    return request.param


@pytest.fixture
def crop_root(tmp_path, monkeypatch):
    """An empty recipe root for the helpers' crop lookup."""
    monkeypatch.setattr(helpers, "ROOT", tmp_path)
    return tmp_path


def test_the_saved_name_is_made_from_the_pixels_alone():
    plain, red = sample_crop(), sample_crop((200, 0, 0))
    assert helpers.crop_path(plain) == helpers.crop_path(plain.copy())
    assert helpers.crop_path(plain) != helpers.crop_path(red)
    pattern = rf"{re.escape(helpers.CROP_FOLDER)}/crop-\d+x\d+\.[0-9a-f]{{64}}\.png"
    assert re.fullmatch(pattern, helpers.crop_path(plain))
    assert helpers.crop_path(plain).startswith("assets/crops/")
    assert f"crop-{plain.width}x{plain.height}." in helpers.crop_path(plain)
    assert f"crop-{plain.width}x{plain.height}.{si.pixels_sha256(plain)}.png" in (
        helpers.crop_path(plain)
    )


def test_a_saved_crop_name_holds_no_long_token_for_the_hygiene_check():
    # The full digest is its own "." separated run, so the name carries no run of 32 or more
    # token characters that mixes the size prefix into the digest (tools/check_hygiene.py scores
    # such a run for entropy). Only the hexadecimal digest is long, and hex cannot reach the
    # entropy threshold.
    name = helpers.crop_path(sample_crop()).rpartition("/")[2]
    runs = re.findall(r"[A-Za-z0-9_+=-]{32,}", name)
    assert runs == [si.pixels_sha256(sample_crop())]
    assert re.fullmatch(r"[0-9a-f]{64}", runs[0])


def test_saved_bytes_equal_to_the_fresh_encoding_are_used_either_way(crop_root, canonical):
    image = sample_crop()
    fresh = si.encode_png(image)
    save_evidence(crop_root, image, fresh)
    asset = helpers.derived_asset(image)
    assert base64.b64decode(asset["data_base64"]) == fresh


def test_alternate_compression_of_the_same_pixels_follows_the_byte_policy(crop_root, canonical):
    image = sample_crop()
    fresh = si.encode_png(image)
    saved = encoded(image, 1)
    assert saved != fresh and si.png_pixels_equal(saved, fresh)
    save_evidence(crop_root, image, saved)
    if canonical:
        # The canonical encoder would have written other bytes: the file is not canonical evidence.
        with pytest.raises(si.RegenerationMismatch):
            helpers.derived_asset(image)
        return
    asset = helpers.derived_asset(image)
    assert base64.b64decode(asset["data_base64"]) == saved
    state, assets = helpers.single_image_request("crop", image)
    key = replay_key(state, helpers.build_questions()["edges"], assets=assets)
    # The request carries the saved bytes, so its replay key is the one the fixtures recorded,
    # and not the key of this encoder's own bytes for the same pixels.
    assert key == crop_request_key(saved)
    assert key != crop_request_key(fresh)


def other_pixels():
    return si.encode_png(sample_crop((200, 0, 0)))


def transparent():
    rgba = sample_crop().convert("RGBA")
    rgba.putalpha(0)  # the RGB of every pixel is the crop's, and none of it is visible
    return encoded(rgba, 9)


def sixteen_bit(image):
    """The same RGB as a 16-bit PNG: each sample's high byte is the 8-bit value, its low byte 0."""
    width, height = image.size
    raw, stride, body = image.convert("RGB").tobytes(), image.width * 3, bytearray()
    for y in range(height):
        row = bytearray(stride * 2)
        row[0::2] = raw[y * stride : (y + 1) * stride]
        body += b"\x00" + row

    def chunk(name, data):
        crc = struct.pack(">I", zlib.crc32(name + data))
        return struct.pack(">I", len(data)) + name + data + crc

    header = struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(body), 9))
        + chunk(b"IEND", b"")
    )


@pytest.mark.parametrize(
    "make_bad",
    (
        other_pixels,
        transparent,
        lambda: sixteen_bit(sample_crop()),
        lambda: si.encode_png(sample_crop())[:-20],
        lambda: b"not a png",
        lambda: b"",
    ),
    ids=("other pixels", "transparent", "16-bit", "truncated", "not a png", "empty"),
)
def test_wrong_transparent_or_corrupt_evidence_is_rejected_and_left_alone(
    crop_root, canonical, make_bad
):
    image = sample_crop()
    bad = make_bad()
    path = save_evidence(crop_root, image, bad)
    with pytest.raises(si.RegenerationMismatch):
        helpers.derived_asset(image)
    with pytest.raises(si.RegenerationMismatch):
        helpers.single_image_request("crop", image)
    assert path.read_bytes() == bad  # lookup repairs nothing


def test_oversized_or_non_file_evidence_is_refused(crop_root):
    image = sample_crop()
    path = save_evidence(crop_root, image, b"\x89PNG\r\n\x1a\n" + bytes(si.MAX_ASSET_BYTES))
    with pytest.raises(si.RegenerationMismatch, match="byte cap"):
        helpers.derived_asset(image)
    path.unlink()
    path.mkdir()
    with pytest.raises(si.RegenerationMismatch, match="regular file"):
        helpers.derived_asset(image)


def test_a_name_on_the_way_to_missing_evidence_that_cannot_be_examined_is_refused(
    tmp_path, monkeypatch
):
    recipe = tmp_path / "recipe"
    (recipe / "assets").mkdir(parents=True)
    monkeypatch.setattr(helpers, "ROOT", recipe)
    real_lstat, denied = Path.lstat, PermissionError("denied")

    def lstat_or_deny(self, *args, **kwargs):
        if self == recipe / "assets":
            raise denied
        return real_lstat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", lstat_or_deny)
    with pytest.raises(si.RegenerationMismatch, match="cannot be read") as caught:
        helpers.saved_crop(sample_crop())
    assert caught.value.__cause__ is denied


def test_saved_evidence_that_cannot_be_opened_after_a_successful_stat_is_refused(
    crop_root, monkeypatch
):
    image = sample_crop()
    file = save_evidence(crop_root, image, si.encode_png(image))
    real_open, target = Path.open, file.resolve()
    denied = PermissionError("denied")

    def open_or_deny(self, *args, **kwargs):
        if self == target:
            raise denied
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_or_deny)
    with pytest.raises(si.RegenerationMismatch, match="cannot be read") as caught:
        helpers.saved_crop(image)
    assert helpers.crop_path(image) in str(caught.value)
    assert caught.value.__cause__ is denied
    with pytest.raises(si.RegenerationMismatch):
        helpers.derived_asset(image)


def test_an_unseen_crop_is_encoded_fresh_and_nothing_is_written(crop_root, canonical):
    image, other = sample_crop(), sample_crop((200, 0, 0))
    assert not (crop_root / helpers.CROP_FOLDER).exists()
    asset = helpers.derived_asset(image)
    assert base64.b64decode(asset["data_base64"]) == si.encode_png(image)
    assert list(crop_root.iterdir()) == []
    # A file for other pixels is not evidence for this crop, whatever its bytes are.
    save_evidence(crop_root, other, b"not a png")
    before = sorted(p for p in crop_root.rglob("*"))
    assert base64.b64decode(helpers.derived_asset(image)["data_base64"]) == si.encode_png(image)
    assert sorted(p for p in crop_root.rglob("*")) == before


def refuse_dangling_links_on_planned_destinations(planned, folder):
    """Not a test itself. A test that has already seen symbolic links work here calls it."""
    module, canvases, cut = planned
    images = module.plan_images(module.ROWS, canvases, cut)
    earlier, board, crop = images[1], images[0], images[len(module.ROWS)]
    for overwrite in (False, True):
        root = folder / f"overwrite-{overwrite}"
        (root / "assets").mkdir(parents=True)
        missing_folder, missing_file = root / "missing-crops", root / "missing-board.png"
        (root / helpers.CROP_FOLDER).symlink_to(missing_folder, target_is_directory=True)
        (root / board[1]).symlink_to(missing_file)
        before = sorted(root.rglob("*"))
        # An earlier destination that is valid and missing must not be created either: a crop
        # under a link to a missing folder, then a link to a missing board.
        for batch in ([earlier, crop], [earlier, board]):
            with pytest.raises(si.RegenerationMismatch, match="missing"):
                module.write_plan(batch, overwrite, folder=root)
            assert not missing_folder.exists() and not missing_file.exists()
            assert sorted(root.rglob("*")) == before
            assert not (root / earlier[1]).exists()


def test_a_saved_crop_that_leaves_the_recipe_or_dangles_inside_it_is_refused(
    tmp_path, monkeypatch, planned
):
    recipe, outside = tmp_path / "recipe", tmp_path / "outside.png"
    recipe.mkdir()
    image = sample_crop()
    fresh = si.encode_png(image)
    outside.write_bytes(fresh)
    path = helpers.crop_path(image)
    link = recipe / path
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symbolic links are not available here")
    monkeypatch.setattr(helpers, "ROOT", recipe)
    with pytest.raises(ValueError, match="outside"):
        helpers.derived_asset(image)
    # The same setup, with a link that dangles outside the recipe, is refused as outside too.
    link.unlink()
    link.symlink_to(tmp_path / "nowhere-outside.png")
    with pytest.raises(ValueError, match="outside"):
        helpers.derived_asset(image)
    # A link that dangles inside the recipe is not taken for a crop with no saved file.
    link.unlink()
    link.symlink_to(recipe / "nowhere.png")
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.saved_crop(image)
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.derived_asset(image)
    assert link.is_symlink() and not link.exists()  # the lookup repairs nothing
    # A link on the crops folder above the file, to a folder that is not there, is refused too.
    link.unlink()
    link.parent.rmdir()
    link.parent.symlink_to(recipe / "missing-dir", target_is_directory=True)
    before = sorted(recipe.rglob("*"))
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.saved_crop(image)
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.derived_asset(image)
    assert link.parent.is_symlink() and not (recipe / "missing-dir").exists()
    assert sorted(recipe.rglob("*")) == before  # nothing was written and nothing fell back
    # So is a link on the assets folder itself.
    link.parent.unlink()
    (recipe / "assets").rmdir()
    (recipe / "assets").symlink_to(recipe / "missing-assets", target_is_directory=True)
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.saved_crop(image)
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.derived_asset(image)
    assert not (recipe / "missing-assets").exists()
    # A folder that is truly absent is still just a crop with no saved file.
    (recipe / "assets").unlink()
    assert helpers.saved_crop(image) is None
    assert list(recipe.iterdir()) == []
    # A link to a folder that exists is not a dangling link, and a file behind it is read.
    (recipe / "real").mkdir()
    (recipe / "assets").symlink_to(recipe / "real", target_is_directory=True)
    assert helpers.saved_crop(image) is None
    (recipe / "real" / "crops").mkdir()
    (recipe / "real" / "crops" / path.rpartition("/")[2]).write_bytes(fresh)
    assert helpers.saved_crop(image) == fresh
    assert base64.b64decode(helpers.derived_asset(image)["data_base64"]) == fresh
    # The builder's plan refuses a dangling link on a planned destination, creating nothing.
    refuse_dangling_links_on_planned_destinations(planned, tmp_path / "plans")


def test_planning_ignores_saved_evidence_so_regenerating_is_never_blocked(crop_root, canonical):
    image = sample_crop()
    save_evidence(crop_root, image, b"stale evidence")
    with pytest.raises(si.RegenerationMismatch):
        helpers.derived_asset(image)
    with helpers.planning({}):
        asset = helpers.derived_asset(image)
        with pytest.raises(RuntimeError):
            with helpers.planning({}):
                pass
    assert base64.b64decode(asset["data_base64"]) == si.encode_png(image)
    with pytest.raises(si.RegenerationMismatch):  # the lookup is back once planning ends
        helpers.derived_asset(image)


def test_planning_is_scoped_to_its_own_execution_context(crop_root):
    board = Image.new("RGB", helpers.IMAGE_SIZE, "white")
    other = Image.new("RGB", helpers.IMAGE_SIZE, "black")
    path = "assets/not-on-disk.png"

    def other_context():
        # nothing leaks in from the context that is planning
        with pytest.raises((OSError, ValueError)):
            helpers.load_picture(path)
        with helpers.planning({path: other}):  # and it can plan independently, not nested
            assert helpers.load_picture(path).getpixel((0, 0)) == (0, 0, 0)
        with pytest.raises((OSError, ValueError)):
            helpers.load_picture(path)

    with helpers.planning({path: board}):
        contextvars.Context().run(other_context)
        assert helpers.load_picture(path).getpixel((0, 0)) == (255, 255, 255)  # undisturbed
    with pytest.raises((OSError, ValueError)):
        helpers.load_picture(path)


def test_planning_restores_its_state_when_the_body_raises(crop_root):
    path = "assets/not-on-disk.png"
    board = Image.new("RGB", helpers.IMAGE_SIZE, "white")

    def failing():
        with helpers.planning({path: board}):
            raise KeyError("boom")

    with pytest.raises(KeyError):
        contextvars.Context().run(failing)
    with pytest.raises(KeyError):
        with helpers.planning({path: board}):
            raise KeyError("boom")
    with pytest.raises((OSError, ValueError)):  # not left planning in this context
        helpers.load_picture(path)
    with helpers.planning({path: board}):  # and a new plan is accepted
        assert helpers.load_picture(path).size == helpers.IMAGE_SIZE


def test_planning_serves_pictures_from_memory_and_reads_nothing(crop_root):
    board = Image.new("RGB", helpers.IMAGE_SIZE, "white")
    path = "assets/not-on-disk.png"
    with helpers.planning({path: board}):
        assert helpers.load_picture(path).size == helpers.IMAGE_SIZE
        state, assets = helpers.picture_request(path)
        (asset,) = assets.values()
        assert base64.b64decode(asset["data_base64"]) == si.encode_png(board)
        assert state == {"picture": next(iter(assets))}
    with pytest.raises((OSError, ValueError)):
        helpers.load_picture(path)
    assert list(crop_root.iterdir()) == []


# -- the fixture builder's plan: boards and the crops the checks actually cut ----------------


@functools.cache
def builder():
    """build_fixtures.py loaded once by path (the functions under test are plain Python)."""
    spec = importlib.util.spec_from_file_location(
        "recipe84_build_fixtures_for_the_crop_tests", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def planned():
    """``(builder, board canvases, crops cut)`` from one dry pass over every row."""
    module = builder()
    canvases = [module.draw(row) for row in module.ROWS]
    return module, canvases, module.cut_crops(module.ROWS, canvases)


def test_the_plan_keeps_every_request_and_adds_only_the_crops_they_carry(planned):
    module, canvases, cut = planned
    examples = load_inputs(RECIPE)
    requests = sum(len(e.replay_keys) for e in examples)
    boards = len(examples)
    assert (boards, requests) == (29, 73) and len(module.ROWS) == boards
    # One crop per edge check, so one per request beyond each picture's first.
    assert len(cut) == requests - boards == 44
    images = module.plan_images(module.ROWS, canvases, cut)
    paths = [path for _canvas, path, _description in images]
    assert len(paths) == len(set(paths)) == boards + len(cut)
    assert paths[:boards] == [module.image_path(row[0]) for row in module.ROWS]
    assert all(path.startswith(helpers.CROP_FOLDER + "/") for path in paths[boards:])
    # The budget the notebook declares is untouched by saving crops.
    declared = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    assert declared["requests"] == requests
    # Every row is still checked once per request; the plan only learns which crops that cuts.
    counts = {}
    for index, _check in cut:
        counts[index] = counts.get(index, 0) + 1
    for index, example in enumerate(examples):
        assert counts.get(index, 0) == len(example.replay_keys) - 1, example.id


def test_the_planned_crops_are_the_crops_the_committed_requests_cut(planned):
    module, _canvases, cut = planned
    gates = frozen_gates()
    replayed = {}
    for example in load_inputs(RECIPE):
        found = helpers.verify(
            replay(), example.fields["image"], *(gates if example.split == "test" else (0.0, 0.0))
        )
        replayed[example.id] = {helpers.crop_path(check.crop.image) for check in found.checks}
    planned_paths = {}
    for index, check in cut:
        ident = module.ROWS[index][0]
        planned_paths.setdefault(ident, set()).add(helpers.crop_path(check.crop.image))
    assert planned_paths == {ident: paths for ident, paths in replayed.items() if paths}


def test_no_saved_crop_is_shared_between_splits(planned):
    module, _canvases, cut = planned
    by_split = {}
    for index, check in cut:
        split_name = module.ROWS[index][1]
        by_split.setdefault(split_name, set()).add(helpers.crop_path(check.crop.image))
    assert set(by_split) == {"validation", "test", "demo"}
    for first in by_split:
        for second in by_split:
            if first < second:
                assert not by_split[first] & by_split[second], (first, second)


def test_every_planned_image_is_rebuilt_by_its_generator_from_its_stored_parameters(planned):
    module, canvases, cut = planned
    seen_crops = 0
    for canvas, path, _description in module.plan_images(module.ROWS, canvases, cut):
        name = canvas.generator.partition(":")[2]
        rebuilt = getattr(module, name)(**canvas.parameters)
        assert si.pixels_sha256(rebuilt.image) == si.pixels_sha256(canvas.image), path
        if name == "draw_crop":
            seen_crops += 1
            assert path == helpers.crop_path(rebuilt.image)
            assert len(canvas.parameters["box"]) == 4
    assert seen_crops == len(cut) == 44


def test_a_late_invalid_crop_writes_nothing_and_overwrite_replaces_the_stale_file(
    planned, tmp_path
):
    module, canvases, cut = planned
    shutil.copyfile(RECIPE / "build_fixtures.py", tmp_path / "build_fixtures.py")
    images = module.plan_images(module.ROWS, canvases, cut)
    last_canvas, last_path, _description = images[-1]
    stale = tmp_path / last_path
    stale.parent.mkdir(parents=True)
    stale.write_bytes(si.encode_png(sample_crop()))  # a valid PNG, of other pixels
    expected = {tmp_path / "build_fixtures.py", stale}
    with pytest.raises(si.RegenerationMismatch):
        module.write_plan(images, False, folder=tmp_path)
    # The 72 images before the invalid one were valid, and none was written.
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == expected
    assert stale.read_bytes() == si.encode_png(sample_crop())
    # The explicit regeneration is not blocked by the stale file.
    entries = module.write_plan(images, True, folder=tmp_path)
    assert len(entries) == len(images) == 73
    assert [entry["path"] for entry in entries] == sorted(entry["path"] for entry in entries)
    assert si.pixels_sha256(stale.read_bytes()) == si.pixels_sha256(last_canvas.image)
    generators = [entry["generator"] for entry in entries]
    assert generators.count("build_fixtures.py:draw_board") == 29
    assert generators.count("build_fixtures.py:draw_crop") == 44


def test_a_late_16_bit_crop_is_refused_before_any_earlier_png_is_written(
    planned, tmp_path, monkeypatch
):
    # On an encoder that is not canonical, si.write_assets keeps an existing file with the same
    # pixels in any format. derived_asset refuses a 16-bit one later, so the builder must refuse
    # it first, with no earlier missing board or crop written.
    module, canvases, cut = planned
    monkeypatch.setattr(si, "bytes_are_canonical", lambda: False)
    images = module.plan_images(module.ROWS, canvases, cut)
    last_canvas, last_path, _description = images[-1]
    target = tmp_path / last_path
    target.parent.mkdir(parents=True)
    bad = sixteen_bit(last_canvas.image)
    assert si.png_pixels_equal(bad, si.encode_png(last_canvas.image))
    target.write_bytes(bad)
    with pytest.raises(si.RegenerationMismatch):
        module.write_plan(images, False, folder=tmp_path)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [target]
    assert target.read_bytes() == bad
    # An explicit overwrite still replaces a regular file that has the wrong format.
    shutil.copyfile(RECIPE / "build_fixtures.py", tmp_path / "build_fixtures.py")
    entries = module.write_plan([images[0], images[-1]], True, folder=tmp_path)
    assert len(entries) == 2
    assert target.read_bytes() == si.encode_png(last_canvas.image)


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_folder_in_place_of_the_last_png_fails_before_an_earlier_png_is_installed(
    planned, tmp_path, overwrite
):
    module, canvases, cut = planned
    shutil.copyfile(RECIPE / "build_fixtures.py", tmp_path / "build_fixtures.py")
    images = module.plan_images(module.ROWS, canvases, cut)
    blocker = tmp_path / images[-1][1]
    blocker.mkdir(parents=True)
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(si.RegenerationMismatch, match="regular file"):
        module.write_plan(images, overwrite, folder=tmp_path)
    assert sorted(tmp_path.rglob("*")) == before  # no earlier missing PNG was installed
    assert blocker.is_dir()


def test_the_committed_crops_are_the_planned_ones_with_provenance_that_rebuilds_them(planned):
    # The one test of the committed crop files and their manifest entries.
    module, canvases, cut = planned
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    entries = {e["path"]: e for e in manifest["assets"] if e["path"].startswith("assets/crops/")}
    on_disk = {
        p.relative_to(RECIPE).as_posix() for p in (RECIPE / "assets" / "crops").glob("*.png")
    }
    expected = {
        path
        for _canvas, path, _description in module.plan_images(module.ROWS, canvases, cut)
        if path.startswith("assets/crops/")
    }
    assert set(entries) == on_disk == expected and len(expected) == 44
    for path, entry in entries.items():
        assert entry["generator"] == "build_fixtures.py:draw_crop"
        assert entry["attestations"]["synthetic"] is True
        rebuilt = module.draw_crop(**entry["parameters"])
        saved = (RECIPE / path).read_bytes()
        assert helpers.crop_path(rebuilt.image) == path
        # The saved bytes are the evidence: the rebuilt pixels, kept under the byte policy.
        assert si.select_png_bytes(rebuilt.png(), saved, label=path) == saved
        # And the lookup the notebook uses returns exactly those bytes.
        assert base64.b64decode(helpers.derived_asset(rebuilt.image)["data_base64"]) == saved
