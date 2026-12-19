"""Contract tests written from the recipe's requirements, using literal synthetic rows and
public jev_cookbook types rather than this recipe's fixtures."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import DecisionResult, Noul, NoulAnswer, Provenance, load_helpers
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.synthetic_images import write_png

QUESTIONS = ("intended_after", "intended_before", "other_change", "area_hidden")
INTENTS = ("open_export", "save_notifications", "tick_task")


def source_fields(times=(0.0, 1.0, 1.5, 2.0, 2.4)):
    markers = ["first", "omitted-one", "middle", "omitted-three", "last"]
    return {
        "action": {"id": "act-contract", "intent": "tick_task", "timestamp_seconds": 0.5},
        "frames": [
            {"timestamp_seconds": t, "path": "assets/plain.png", "marker": markers[i]}
            for i, t in enumerate(times)
        ],
    }


def answers(intended_after=0.95, intended_before=0.05, other_change=0.05, area_hidden=0.05):
    values = dict(
        intended_after=intended_after,
        intended_before=intended_before,
        other_change=other_change,
        area_hidden=area_hidden,
    )
    return DecisionResult(
        {name: NoulAnswer(noul=p, provenance=Provenance.synthetic()) for name, p in values.items()},
        "synthetic",
    )


@pytest.fixture(scope="module")
def recipe():
    return load_helpers(Path(__file__).resolve().parent.parent)


@pytest.fixture
def root(tmp_path):
    (tmp_path / "assets").mkdir()
    write_png(Image.new("RGB", (320, 300), "#dedede"), tmp_path / "assets" / "plain.png")
    return tmp_path


def verify(recipe, fields, result, threshold, root, **kwargs):
    return recipe.verify(fields, result, threshold, recipe_dir=root, **kwargs)


@pytest.mark.parametrize("intent", INTENTS)
def test_independent_questions_are_four_true_false_statements(recipe, intent):
    questions = recipe.build_questions(intent)
    assert tuple(questions) == QUESTIONS
    assert all(isinstance(question, Noul) for question in questions.values())
    assert all(set(question.criteria) == {"true", "false"} for question in questions.values())


GOLD = {
    "intended_change": "intended_change",
    "other_change": "other_change",
    "no_change": "no_change",
    "indeterminate": "uncertain",
}


@pytest.mark.parametrize(("gold", "outcome"), GOLD.items())
def test_independent_gold_accepts_each_resolved_name(recipe, gold, outcome):
    label = {"transition": gold}
    before = deepcopy(label)
    assert recipe.decode_gold(label) == (gold, None)
    assert recipe.expected_outcome(label) == outcome
    assert label == before


@pytest.mark.parametrize(
    "label",
    [
        None,
        "intended_change",
        {},
        {"transition": None},
        {"transition": True},
        {"transition": "INTENDED_CHANGE"},
        {"transition": "uncertain"},
        {"transition": "success"},
        {"transition": "intended_change", "seconds": 0.75},
        {"transition": "no_change", "extra": "ignored?"},
    ],
)
def test_independent_gold_rejects_nonexact_labels(recipe, label):
    before = deepcopy(label)
    with pytest.raises((ValueError, TypeError)):
        recipe.decode_gold(label)
    assert label == before


@pytest.mark.parametrize(
    ("size", "indices"), [(2, [0, 1]), (3, [0, 1, 2]), (4, [0, 1, 3]), (5, [0, 2, 4])]
)
def test_independent_sampling_preserves_original_rows_and_endpoints(recipe, size, indices):
    fields = source_fields()
    fields["frames"] = fields["frames"][:size]
    before = deepcopy(fields)
    sampled = recipe.sample_frames(fields)
    assert sampled == [fields["frames"][index] for index in indices]
    assert all(row is fields["frames"][index] for row, index in zip(sampled, indices, strict=True))
    assert fields == before


@pytest.mark.parametrize(
    "times",
    [
        (0.6, 1.0, 2.0),  # no screenshot before the action
        (0.0, 0.2, 1.0),  # two screenshots before the action
        (0.0, 0.5, 1.0),  # a screenshot at the action time is neither before nor after
        (0.0, 1.0, 2.6),  # the last screenshot is more than two seconds after the action
    ],
)
def test_independent_action_and_settle_rules_send_the_sequence_to_review(recipe, root, times):
    fields = source_fields(times)
    before = deepcopy(fields)
    assert recipe.preflight_reason(fields, root)
    outcome = verify(recipe, fields, answers(), 0.0, root)
    assert outcome.accepted is False
    assert outcome.reason
    assert fields == before


@pytest.mark.parametrize("bad_time", [-1.0, float("nan"), float("inf"), None, True, "1.0", 0.0])
def test_independent_invalid_unsampled_timestamp_is_rejected(recipe, root, bad_time):
    fields = source_fields()
    # Index 1 would not survive a five-to-three sample; validation must see it first.
    fields["frames"][1]["timestamp_seconds"] = bad_time
    with pytest.raises(ValueError):
        recipe.sample_frames(fields)
    outcome = verify(recipe, fields, answers(), 0.0, root)
    assert outcome.accepted is False
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("bad", outcome, answers(), actions, reviews, fields=fields, recipe_dir=root)
    assert actions.to_dicts() == []
    record = reviews.to_dicts()[0]
    assert record["reason"] == outcome.reason
    assert record["item"]["sampled_frames"] == []


@pytest.mark.parametrize(
    "action",
    [
        None,
        {},
        {"id": "act", "intent": "tick_task"},
        {"id": "", "intent": "tick_task", "timestamp_seconds": 0.5},
        {"id": "act", "intent": "delete_account", "timestamp_seconds": 0.5},
        {"id": "act", "intent": "tick_task", "timestamp_seconds": float("nan")},
        {"id": "act", "intent": "tick_task", "timestamp_seconds": 0.5, "extra": 1},
    ],
)
def test_independent_malformed_action_record_goes_to_review(recipe, root, action):
    fields = source_fields()
    fields["action"] = action
    outcome = verify(recipe, fields, answers(), 0.0, root)
    assert outcome.accepted is False
    assert outcome.reason
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("bad", outcome, answers(), actions, reviews, fields=fields, recipe_dir=root)
    assert actions.to_dicts() == []
    assert len(reviews.to_dicts()) == 1


@pytest.mark.parametrize(
    ("nouls", "outcome"),
    [
        ((0.95, 0.05, 0.05, 0.05), "intended_change"),
        ((0.95, 0.05, 0.90, 0.05), "intended_change"),
        ((0.95, 0.95, 0.05, 0.05), "no_change"),  # already visible before the action
        ((0.95, 0.95, 0.90, 0.05), "other_change"),
        ((0.05, 0.05, 0.90, 0.05), "other_change"),
        ((0.05, 0.05, 0.05, 0.05), "no_change"),
        ((0.95, 0.05, 0.05, 0.95), "uncertain"),
    ],
)
def test_independent_composition(recipe, nouls, outcome):
    assert recipe.compose(answers(*nouls)) == outcome


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
def test_independent_hidden_area_always_reviews(recipe, root, threshold):
    outcome = verify(recipe, source_fields(), answers(area_hidden=0.99), threshold, root)
    assert outcome.accepted is False
    assert outcome.reason == "the changed area is hidden"


def test_independent_gate_is_inclusive_and_uses_contract_reason(recipe, root):
    result = answers(intended_after=0.8)  # weakest certainty |2 * 0.8 - 1| = 0.6
    accepted = verify(recipe, source_fields(), result, 0.6, root)
    assert accepted.accepted is True
    assert accepted.prediction == "intended_change"
    reviewed = verify(recipe, source_fields(), result, 0.61, root)
    assert reviewed.accepted is False
    assert reviewed.reason == "confidence below the threshold"
    with pytest.raises((AttributeError, TypeError)):
        reviewed.accepted = True


def test_independent_exempt_question_changes_only_the_gate(recipe, root):
    result = answers(intended_after=0.8)
    assert verify(recipe, source_fields(), result, 0.7, root).accepted is False
    exempt = verify(recipe, source_fields(), result, 0.7, root, exempt=("intended_after",))
    assert exempt.accepted is True
    assert exempt.prediction == recipe.compose(result) == "intended_change"


@pytest.mark.parametrize("bad", [None, True, "0.9", -0.1, 1.1, float("nan"), float("inf")])
def test_independent_bad_noul_cannot_be_accepted(recipe, root, bad):
    result = dict(answers().answers)
    result["other_change"] = SimpleNamespace(noul=bad)
    outcome = verify(recipe, source_fields(), result, 0.0, root)
    assert outcome.accepted is False
    assert outcome.reason


@pytest.mark.parametrize("missing", [None, {}, {"intended_after": SimpleNamespace(noul=0.9)}])
def test_independent_missing_answers_cannot_be_accepted(recipe, root, missing):
    outcome = verify(recipe, source_fields(), missing, 0.0, root)
    assert outcome.accepted is False
    assert outcome.reason


def test_independent_exactly_undecided_statement_is_reviewed(recipe, root):
    outcome = verify(
        recipe,
        source_fields(),
        answers(intended_before=0.5),
        0.0,
        root,
        exempt=("intended_before",),
    )
    assert outcome.accepted is False


def test_independent_accepted_log_is_simulated_and_detaches_evidence(recipe, root):
    fields = source_fields()
    before = deepcopy(fields)
    result = answers()
    outcome = verify(recipe, fields, result, 0.5, root)
    assert outcome.accepted is True
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("ok", outcome, result, actions, reviews, fields=fields, recipe_dir=root)
    assert fields == before
    assert reviews.to_dicts() == []
    records = actions.to_dicts()
    assert len(records) == 1
    record = records[0]
    assert record["kind"] == "record_verification"
    assert record["executed"] is False
    assert record["rule"] == outcome.reason
    assert record["payload"]["verdict"] == "intended_change"
    assert record["payload"]["action"] == before["action"]
    assert record["payload"]["source_frames"] == before["frames"]
    assert [f["marker"] for f in record["payload"]["sampled_frames"]] == ["first", "middle", "last"]
    assert record["payload"]["unsampled_source_frames"] == 2
    assert record["payload"]["interval"] == [0.0, 2.4]
    fields["frames"][0]["marker"] = "mutated-after-log"
    fields["action"]["id"] = "mutated-after-log"
    assert actions.to_dicts() == records


def test_independent_review_log_keeps_the_action_and_frames(recipe, root):
    fields = source_fields()
    before = deepcopy(fields)
    result = answers(intended_after=0.6)
    outcome = verify(recipe, fields, result, 0.8, root)
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("low", outcome, result, actions, reviews, fields=fields, recipe_dir=root)
    assert actions.to_dicts() == []
    record = reviews.to_dicts()[0]
    assert record["reason"] == "confidence below the threshold"
    assert record["status"] == "pending"
    assert record["item"]["action"] == before["action"]
    assert record["item"]["source_frames"] == before["frames"]
    assert len(record["item"]["sampled_frames"]) == 3


def test_independent_request_keeps_frame_indices_and_writes_phases(recipe, root):
    fields = source_fields()
    before = deepcopy(fields)
    state, questions, assets = recipe.build_request(fields, recipe_dir=root)
    assert tuple(questions) == QUESTIONS
    assert [row["frame_index"] for row in state["frames"]] == [0, 2, 4]
    assert [row["phase"] for row in state["frames"]] == ["before", "after", "after"]
    assert len(assets) == 1
    text = repr(state)
    assert "act-contract" not in text and "tick_task" not in text and "marker" not in text
    assert fields == before


def test_independent_request_decodes_unsampled_source_images(recipe, root):
    fields = source_fields()
    fields["frames"][1]["path"] = "assets/corrupt.png"
    (root / "assets" / "corrupt.png").write_bytes(b"synthetic invalid PNG")
    before = deepcopy(fields)
    with pytest.raises((ValueError, OSError)):
        recipe.build_request(fields, recipe_dir=root)
    assert fields == before


def test_independent_prose_counts_are_pinned(recipe):
    # The README and notebook say: three verdicts plus `uncertain`, three invented screens
    # (one per intent) and at most three sampled frames.
    assert recipe.VERDICTS == ("intended_change", "other_change", "no_change")
    assert recipe.OUTCOMES == (*recipe.VERDICTS, "uncertain")
    assert tuple(recipe.INTENTS) == INTENTS
    assert recipe.MAX_FRAMES == 3
