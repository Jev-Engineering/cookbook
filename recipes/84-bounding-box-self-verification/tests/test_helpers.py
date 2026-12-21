"""Tests for recipe 84's helpers. They load the helpers by file path."""

import ast
import json
from pathlib import Path

import pytest
from PIL import Image

from jev_cookbook import BoxAnswer, NoulAnswer, Provenance, get_backend, load_helpers, replay_key
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import gold_box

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


def test_the_notebook_selects_both_thresholds_by_target_accuracy_not_min_coverage():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert source.count("select_confidence_threshold(") == 2
    assert source.count("target_accuracy=1.0") == 2
    assert "min_coverage" not in source
