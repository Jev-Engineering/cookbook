"""Contract tests written from the recipe's requirements, using literal synthetic rows and
public jev_cookbook types rather than this recipe's fixtures."""

from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from jev_cookbook import Choice, ChoiceAnswer, Provenance, load_helpers
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.synthetic_images import write_png

OPTIONS = ("combat", "menu", "map", "rewards", "uncertain")


def source_fields():
    return {
        "frames": [
            {"timestamp_seconds": 0.0, "path": "assets/f0.png", "marker": "first"},
            {"timestamp_seconds": 0.5, "path": "assets/f1.png", "marker": "omitted-one"},
            {"timestamp_seconds": 1.0, "path": "assets/f2.png", "marker": "middle"},
            {"timestamp_seconds": 1.5, "path": "assets/f3.png", "marker": "omitted-three"},
            {"timestamp_seconds": 2.0, "path": "assets/f4.png", "marker": "last"},
        ]
    }


def certain(option):
    return ChoiceAnswer.from_probabilities(
        {name: float(name == option) for name in OPTIONS}, Provenance.synthetic()
    )


def frames_answer(*options):
    return {f"phase_{i}": certain(option) for i, option in enumerate(options)}


@pytest.fixture(scope="module")
def recipe():
    return load_helpers(Path(__file__).resolve().parent.parent)


def test_independent_questions_are_one_choice_per_frame_with_exact_options(recipe):
    questions = recipe.build_questions(3)
    assert tuple(questions) == ("phase_0", "phase_1", "phase_2")
    for question in questions.values():
        assert isinstance(question, Choice)
        assert tuple(question.criteria) == OPTIONS


@pytest.mark.parametrize(
    ("gold", "prediction"),
    [
        ("map_to_combat", "map_to_combat"),
        ("combat_to_menu", "combat_to_menu"),
        ("unchanged", "unchanged"),
        ("indeterminate", "uncertain"),
    ],
)
def test_independent_gold_names_decode_without_timing(recipe, gold, prediction):
    label = {"transition": gold}
    before = deepcopy(label)
    assert recipe.decode_gold(label) == (gold, None)
    assert recipe.expected_prediction(label) == prediction
    assert label == before


def test_independent_two_phases_in_one_end_frame_never_become_history(recipe):
    fields = source_fields()
    outcome = recipe.route(fields, frames_answer("combat", "combat", "uncertain"), 0.0)
    assert outcome.prediction == "uncertain"
    assert outcome.accepted is False
    assert outcome.interval is None


def test_independent_no_change_is_accepted_with_the_sampled_window(recipe):
    fields = source_fields()
    before = deepcopy(fields)
    outcome = recipe.route(fields, frames_answer("map", "map", "map"), 1.0)
    assert outcome.prediction == "unchanged"
    assert outcome.accepted is True
    assert outcome.interval == (0.0, 2.0)
    assert fields == before


def test_independent_non_adjacent_jump_is_reviewed_even_when_certain(recipe):
    outcome = recipe.route(source_fields(), frames_answer("combat", "map", "map"), 0.0)
    assert outcome.prediction == "combat_to_map"
    assert outcome.accepted is False
    assert outcome.reason


def test_independent_review_keeps_full_and_sampled_evidence_detached(recipe):
    fields = source_fields()
    before = deepcopy(fields)
    reply = frames_answer("rewards", "rewards", "combat")
    outcome = recipe.route(fields, reply, 0.0)
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("synthetic-jump", outcome, reply, actions, reviews, fields=fields)
    assert actions.to_dicts() == []
    (record,) = reviews.to_dicts()
    assert record["reason"] == outcome.reason
    assert record["status"] == "pending"
    assert record["item"]["source_frames"] == before["frames"]
    assert [f["marker"] for f in record["item"]["sampled_frames"]] == ["first", "middle", "last"]
    assert [h["phase"] for h in record["item"]["phase_history"]] == ["rewards", "rewards", "combat"]
    fields["frames"][0]["marker"] = "mutated-after-log"
    assert reviews.to_dicts() == [record]


def test_independent_accepted_change_is_simulated_only(recipe):
    fields = source_fields()
    reply = frames_answer("combat", "rewards", "rewards")
    outcome = recipe.route(fields, reply, 0.5)
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("synthetic-win", outcome, reply, actions, reviews, fields=fields)
    assert reviews.to_dicts() == []
    (record,) = actions.to_dicts()
    assert record["executed"] is False
    assert record["payload"]["transition"] == "combat_to_rewards"
    assert record["answer"] == {name: value.to_dict() for name, value in reply.items()}


@pytest.fixture
def synthetic_image_root(tmp_path):
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    write_png(Image.new("RGB", (400, 320), "#dedede"), asset_dir / "plain.png")
    return tmp_path


def test_independent_request_preserves_original_frame_indices(recipe, synthetic_image_root):
    fields = source_fields()
    for frame in fields["frames"]:
        frame["path"] = "assets/plain.png"
    before = deepcopy(fields)
    state, questions, assets = recipe.build_request(fields, recipe_dir=synthetic_image_root)
    assert set(questions) == {"phase_0", "phase_1", "phase_2"}
    assert [row["frame_index"] for row in state["frames"]] == [0, 2, 4]
    assert len(assets) == 1
    assert fields == before


def test_independent_request_decodes_unsampled_source_images(recipe, synthetic_image_root):
    fields = source_fields()
    for frame in fields["frames"]:
        frame["path"] = "assets/plain.png"
    fields["frames"][1]["path"] = "assets/corrupt.png"
    (synthetic_image_root / "assets" / "corrupt.png").write_bytes(b"synthetic invalid PNG")
    with pytest.raises((ValueError, OSError)):
        recipe.build_request(fields, recipe_dir=synthetic_image_root)
