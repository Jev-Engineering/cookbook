"""Contract tests written from the recipe's requirements, using literal synthetic rows and
public jev_cookbook types rather than this recipe's fixtures."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import Choice, ChoiceAnswer, Provenance, load_helpers
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.synthetic_images import write_png

OPTIONS = ("preparation", "execution", "recovery", "unrecognized")


def source_fields():
    return {
        "frames": [
            {"timestamp_seconds": 0.0, "path": "assets/f0.png", "marker": "first"},
            {"timestamp_seconds": 0.25, "path": "assets/f1.png", "marker": "second"},
            {"timestamp_seconds": 0.5, "path": "assets/f2.png", "marker": "omitted-middle"},
            {"timestamp_seconds": 0.75, "path": "assets/f3.png", "marker": "fourth"},
            {"timestamp_seconds": 1.0, "path": "assets/f4.png", "marker": "last"},
        ]
    }


def certain_answer(option):
    return ChoiceAnswer.from_probabilities(
        {name: float(name == option) for name in OPTIONS}, Provenance.synthetic()
    )


def low_confidence_answer():
    return ChoiceAnswer.from_probabilities(
        {"preparation": 0.4, "execution": 0.2, "recovery": 0.2, "unrecognized": 0.2},
        Provenance.synthetic(),
    )


@pytest.fixture(scope="module")
def recipe():
    return load_helpers(Path(__file__).resolve().parent.parent)


def test_independent_question_has_exact_phase_options(recipe):
    questions = recipe.build_questions()
    assert set(questions) == {"phase"}
    assert isinstance(questions["phase"], Choice)
    assert tuple(questions["phase"].criteria) == OPTIONS


GOLD = {
    "preparation": "preparation",
    "execution": "execution",
    "recovery": "recovery",
    "unrecognized": "unrecognized",
    "indeterminate": "unrecognized",
}


@pytest.mark.parametrize(("gold", "option"), GOLD.items())
def test_independent_classification_gold_accepts_each_resolved_name(recipe, gold, option):
    label = {"transition": gold}
    before = deepcopy(label)
    assert recipe.decode_gold(label) == (gold, None)
    assert recipe.expected_choice(label) == option
    assert label == before


@pytest.mark.parametrize(
    "label",
    [
        None,
        "execution",
        ["execution"],
        {},
        {"transition": None},
        {"transition": True},
        {"transition": 1},
        {"transition": ""},
        {"transition": "EXECUTION"},
        {"transition": "foreign-option"},
        {"transition": "uncertain"},
        {"transition": "execution", "seconds": 0.75},
        {"transition": "recovery", "seconds": None},
        {"transition": "preparation", "extra": "ignored?"},
    ],
)
def test_independent_classification_gold_rejects_nonexact_labels(recipe, label):
    before = deepcopy(label)
    with pytest.raises((ValueError, TypeError)):
        recipe.decode_gold(label)
    assert label == before


@pytest.mark.parametrize(
    ("size", "indices"),
    [(2, [0, 1]), (3, [0, 1, 2]), (4, [0, 1, 2, 3]), (5, [0, 1, 3, 4])],
)
def test_independent_sampling_preserves_original_rows_and_endpoints(recipe, size, indices):
    fields = source_fields()
    fields["frames"] = fields["frames"][:size]
    before = deepcopy(fields)
    sampled = recipe.sample_frames(fields)
    assert len(sampled) == min(4, size)
    assert sampled == [fields["frames"][index] for index in indices]
    assert all(row is fields["frames"][index] for row, index in zip(sampled, indices, strict=True))
    assert fields == before


@pytest.mark.parametrize("bad_time", [-1.0, float("nan"), float("inf"), None, True, "0.5"])
def test_independent_invalid_unsampled_timestamp_is_rejected(recipe, bad_time):
    fields = source_fields()
    # Index 2 would not survive a five-to-four sample. Validation must see it first.
    fields["frames"][2]["timestamp_seconds"] = bad_time
    with pytest.raises(ValueError):
        recipe.sample_frames(fields)
    assert recipe.preflight_reason(fields)
    outcome = recipe.route(fields, certain_answer("execution"), 0.5)
    assert outcome.accepted is False
    assert outcome.reason


@pytest.mark.parametrize("bad_time", [0.25, 0.9])
def test_independent_duplicate_or_reversed_unsampled_times_are_rejected(recipe, bad_time):
    fields = source_fields()
    fields["frames"][2]["timestamp_seconds"] = bad_time
    before = deepcopy(fields)
    with pytest.raises(ValueError):
        recipe.sample_frames(fields)
    assert recipe.preflight_reason(fields)
    outcome = recipe.route(fields, certain_answer("recovery"), 0.0)
    assert outcome.accepted is False
    assert outcome.reason
    assert fields == before


def test_independent_sampled_gap_policy_checks_selected_not_only_adjacent_source_gaps(recipe):
    fields = source_fields()
    # Source gaps are all 0.4 seconds; the selected 0, 1, 3, 4 rows have a 0.8-second gap.
    for row, seconds in zip(fields["frames"], [0.0, 0.4, 0.8, 1.2, 1.6], strict=True):
        row["timestamp_seconds"] = seconds
    before = deepcopy(fields)
    assert recipe.preflight_reason(fields)
    assert recipe.route(fields, certain_answer("execution"), 0.0).accepted is False
    assert fields == before


def test_independent_selected_gaps_within_the_window_pass_preflight(recipe):
    fields = source_fields()
    before = deepcopy(fields)
    assert recipe.preflight_reason(fields) is None
    assert fields == before


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
def test_independent_unrecognized_always_reviews(recipe, threshold):
    fields = source_fields()
    before = deepcopy(fields)
    outcome = recipe.route(fields, certain_answer("unrecognized"), threshold)
    assert outcome.accepted is False
    assert outcome.reason
    assert fields == before


def test_independent_low_confidence_uses_contract_reason(recipe):
    fields = source_fields()
    before = deepcopy(fields)
    outcome = recipe.route(fields, low_confidence_answer(), 0.8)
    assert outcome.accepted is False
    assert outcome.reason == "confidence below the threshold"
    assert fields == before
    with pytest.raises((AttributeError, TypeError)):
        outcome.accepted = True
    assert outcome.accepted is False


@pytest.mark.parametrize(
    "bad_confidence", [None, True, "1.0", -0.1, 1.1, float("nan"), float("inf")]
)
def test_independent_bad_confidence_cannot_be_accepted(recipe, bad_confidence):
    answer = SimpleNamespace(choice="execution", confidence=bad_confidence)
    outcome = recipe.route(source_fields(), answer, 0.0)
    assert outcome.accepted is False
    assert outcome.reason


@pytest.mark.parametrize(
    "answer",
    [
        None,
        SimpleNamespace(confidence=1.0),
        SimpleNamespace(choice="execution"),
        SimpleNamespace(choice="foreign-option", confidence=1.0),
        SimpleNamespace(choice=None, confidence=1.0),
    ],
)
def test_independent_missing_or_foreign_answer_cannot_be_accepted(recipe, answer):
    fields = source_fields()
    before = deepcopy(fields)
    outcome = recipe.route(fields, answer, 0.0)
    assert outcome.accepted is False
    assert outcome.reason
    assert fields == before


def test_independent_foreign_typed_choice_cannot_be_accepted(recipe):
    answer = ChoiceAnswer.from_probabilities(
        {"foreign-option": 1.0, "another-option": 0.0}, Provenance.synthetic()
    )
    outcome = recipe.route(source_fields(), answer, 0.0)
    assert outcome.accepted is False
    assert outcome.reason


def test_independent_review_log_keeps_full_and_sampled_evidence_detached(recipe):
    fields = source_fields()
    before = deepcopy(fields)
    answer = low_confidence_answer()
    outcome = recipe.route(fields, answer, 0.8)
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("synthetic-low", outcome, answer, actions, reviews, fields=fields)
    assert fields == before
    assert actions.to_dicts() == []
    (record,) = reviews.to_dicts()
    assert record["reason"] == "confidence below the threshold" == outcome.reason
    assert record["answer"] == answer.to_dict()
    assert record["status"] == "pending"
    assert record["item"]["example"] == "synthetic-low"
    assert record["item"]["phase"] == outcome.prediction
    assert record["item"]["source_frames"] == before["frames"]
    assert record["item"]["sampled_frames"] == [before["frames"][i] for i in (0, 1, 3, 4)]
    fields["frames"][0]["marker"] = "mutated-after-log"
    assert reviews.to_dicts()[0] == record


def test_independent_invalid_sequence_log_retains_bad_source_evidence(recipe):
    fields = source_fields()
    fields["frames"][1]["timestamp_seconds"] = 0.0
    before = deepcopy(fields)
    answer = certain_answer("execution")
    outcome = recipe.route(fields, answer, 0.0)
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("synthetic-duplicate", outcome, answer, actions, reviews, fields=fields)
    assert fields == before
    assert actions.to_dicts() == []
    (record,) = reviews.to_dicts()
    assert record["reason"] == outcome.reason
    assert record["item"]["source_frames"] == before["frames"]
    assert record["item"]["sampled_frames"] == []


@pytest.mark.parametrize("option", ["preparation", "execution", "recovery"])
def test_independent_valid_confident_options_are_accepted_at_threshold(recipe, option):
    fields = source_fields()
    fields["frames"] = fields["frames"][:3]
    before = deepcopy(fields)
    answer = ChoiceAnswer.from_probabilities(
        {name: 0.625 if name == option else 0.125 for name in OPTIONS},
        Provenance.synthetic(),
    )
    assert answer.confidence == 0.5
    outcome = recipe.route(fields, answer, 0.5)
    assert outcome.accepted is True
    assert outcome.prediction == option
    assert outcome.interval == (0.0, 0.5)
    assert fields == before


def test_independent_accepted_log_is_simulated_and_detaches_evidence(recipe):
    fields = source_fields()
    fields["frames"] = fields["frames"][:3]
    before = deepcopy(fields)
    answer = certain_answer("execution")
    outcome = recipe.route(fields, answer, 0.5)
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("synthetic-accepted", outcome, answer, actions, reviews, fields=fields)
    assert fields == before
    assert reviews.to_dicts() == []
    (record,) = actions.to_dicts()
    assert record["kind"] == "annotate_phase"
    assert record["executed"] is False
    assert record["rule"] == outcome.reason
    assert record["answer"] == answer.to_dict()
    assert record["payload"]["example"] == "synthetic-accepted"
    assert record["payload"]["phase"] == "execution"
    assert record["payload"]["source_frames"] == before["frames"]
    assert record["payload"]["sampled_frames"] == before["frames"]
    assert record["payload"]["interval"] == [0.0, 0.5]
    fields["frames"][0]["marker"] = "mutated-after-log"
    assert actions.to_dicts()[0] == record


def phase_window(start, phase):
    fields = {
        "frames": [{"timestamp_seconds": start + t, "path": "assets/x.png"} for t in (0, 0.5)]
    }
    return fields, SimpleNamespace(
        prediction=phase, accepted=True, interval=(start, start + 0.5), reason="accepted"
    )


def test_independent_attempt_needs_three_accepted_phases_in_order(recipe):
    good = [
        phase_window(0, "preparation"),
        phase_window(1, "execution"),
        phase_window(2, "recovery"),
    ]
    assert recipe.compose_attempt("A", good).status == "complete"
    swapped = [
        phase_window(0, "recovery"),
        phase_window(1, "execution"),
        phase_window(2, "recovery"),
    ]
    result = recipe.compose_attempt("A", swapped)
    assert result.status != "complete"
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_attempt(result, actions, reviews)
    assert actions.to_dicts() == []
    assert len(reviews.to_dicts()) == 1


def image_fields():
    return {
        "frames": [
            {"timestamp_seconds": t, "path": "assets/plain.png"} for t in (0, 0.25, 0.5, 0.75, 1.0)
        ]
    }


@pytest.fixture
def synthetic_image_root(tmp_path):
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    write_png(Image.new("RGB", (320, 300), "#dedede"), asset_dir / "plain.png")
    return tmp_path


def test_independent_request_preserves_original_frame_indices(recipe, synthetic_image_root):
    fields = image_fields()
    before = deepcopy(fields)
    state, questions, assets = recipe.build_request(fields, recipe_dir=synthetic_image_root)
    assert set(questions) == {"phase"}
    assert [row["frame_index"] for row in state["frames"]] == [0, 1, 3, 4]
    assert [row["timestamp_seconds"] for row in state["frames"]] == [0.0, 0.25, 0.75, 1.0]
    assert len(assets) == 1
    references = [row["image"] for row in state["frames"]]
    assert set(references) == set(assets)
    assert fields == before


def test_independent_request_decodes_unsampled_source_images(recipe, synthetic_image_root):
    fields = image_fields()
    fields["frames"][2]["path"] = "assets/corrupt.png"
    (synthetic_image_root / "assets" / "corrupt.png").write_bytes(b"synthetic invalid PNG")
    before = deepcopy(fields)
    with pytest.raises((ValueError, OSError)):
        recipe.build_request(fields, recipe_dir=synthetic_image_root)
    assert fields == before
