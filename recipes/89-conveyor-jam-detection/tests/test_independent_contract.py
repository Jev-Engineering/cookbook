"""Contract tests written from the recipe's requirements, using literal synthetic rows and
public jev_cookbook types rather than this recipe's fixtures."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import (
    DecisionResult,
    Noul,
    NoulAnswer,
    Provenance,
    Score,
    ScoreAnswer,
    load_helpers,
)
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.synthetic_images import write_png

RUBRIC = ("hidden", "partly hidden", "visible, hard to read", "clearly visible")
THRESHOLDS = {"blocked": 0.6, "halted": 0.7}
# The shared confidence gate: the lower of the two confidences |2p - 1| must reach it.
GATE = 0.1
FINDINGS = {
    (False, False): "clear",
    (True, False): "blockage",
    (False, True): "halt",
    (True, True): "jam",
}


def source_fields():
    return {
        "frames": [
            {"timestamp_seconds": 0.0, "path": "assets/f0.png", "marker": "first"},
            {"timestamp_seconds": 1.0, "path": "assets/f1.png", "marker": "omitted-one"},
            {"timestamp_seconds": 2.0, "path": "assets/f2.png", "marker": "middle"},
            {"timestamp_seconds": 3.0, "path": "assets/f3.png", "marker": "omitted-three"},
            {"timestamp_seconds": 4.0, "path": "assets/f4.png", "marker": "last"},
        ]
    }


def answers(blocked=0.9, halted=0.9, level=3):
    """A synthetic result whose rubric answer puts all its weight on one level."""
    return DecisionResult(
        {
            "blocked": NoulAnswer(blocked, Provenance.synthetic()),
            "halted": NoulAnswer(halted, Provenance.synthetic()),
            "evidence": ScoreAnswer.from_probabilities(
                [float(i == level) for i in range(4)], RUBRIC, Provenance.synthetic()
            ),
        },
        "synthetic",
    )


@pytest.fixture(scope="module")
def recipe():
    return load_helpers(Path(__file__).resolve().parent.parent)


def test_independent_questions_are_two_propositions_and_a_four_level_rubric(recipe):
    questions = recipe.build_questions()
    assert list(questions) == ["blocked", "halted", "evidence"]
    assert isinstance(questions["blocked"], Noul)
    assert isinstance(questions["halted"], Noul)
    assert isinstance(questions["evidence"], Score)
    assert len(questions["evidence"].criteria) == 4


# ------------------------------------------------------------------------------------------------
# Gold
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("pair", "event"), FINDINGS.items())
@pytest.mark.parametrize("evidence", [2, 3])
def test_independent_gold_accepts_each_resolved_event(recipe, pair, event, evidence):
    label = {
        "blocked": pair[0],
        "halted": pair[1],
        "evidence": evidence,
        "event": {"transition": event},
    }
    before = deepcopy(label)
    assert recipe.decode_gold(label) == (event, None)
    assert recipe.expected_finding(label) == event
    assert label == before


@pytest.mark.parametrize("evidence", [0, 1])
def test_independent_indeterminate_gold_expects_review(recipe, evidence):
    label = {
        "blocked": False,
        "halted": False,
        "evidence": evidence,
        "event": {"transition": "indeterminate"},
    }
    assert recipe.decode_gold(label) == ("indeterminate", None)
    assert recipe.expected_finding(label) == "review"


@pytest.mark.parametrize(
    ("blocked", "halted", "evidence", "event"),
    [
        (True, True, 3, "clear"),
        (False, False, 2, "jam"),
        (True, False, 3, "halt"),
        (False, True, 2, "indeterminate"),
        (False, False, 1, "clear"),
        (True, True, 0, "jam"),
    ],
)
def test_independent_gold_event_must_agree_with_its_values(
    recipe, blocked, halted, evidence, event
):
    label = {
        "blocked": blocked,
        "halted": halted,
        "evidence": evidence,
        "event": {"transition": event},
    }
    with pytest.raises(ValueError):
        recipe.decode_gold(label)
    with pytest.raises(ValueError):
        recipe.expected_finding(label)


@pytest.mark.parametrize(
    "label",
    [
        None,
        "jam",
        ["jam"],
        {},
        {"transition": "jam"},
        {"blocked": True, "halted": True, "evidence": 3},
        {"blocked": True, "halted": True, "event": {"transition": "jam"}},
        {"blocked": True, "evidence": 3, "event": {"transition": "jam"}},
        {"blocked": 1, "halted": True, "evidence": 3, "event": {"transition": "jam"}},
        {"blocked": True, "halted": "yes", "evidence": 3, "event": {"transition": "jam"}},
        {"blocked": True, "halted": True, "evidence": False, "event": {"transition": "jam"}},
        {"blocked": True, "halted": True, "evidence": 3.0, "event": {"transition": "jam"}},
        {"blocked": True, "halted": True, "evidence": 5, "event": {"transition": "jam"}},
        {"blocked": True, "halted": True, "evidence": 3, "event": "jam"},
        {"blocked": True, "halted": True, "evidence": 3, "event": {"transition": None}},
        {"blocked": True, "halted": True, "evidence": 3, "event": {"transition": ""}},
        {"blocked": True, "halted": True, "evidence": 3, "event": {"transition": "JAM"}},
        {"blocked": True, "halted": True, "evidence": 3, "event": {"transition": "uncertain"}},
        {"blocked": True, "halted": True, "evidence": 3, "event": {"transition": "stalled"}},
        {
            "blocked": True,
            "halted": True,
            "evidence": 3,
            "event": {"transition": "jam", "seconds": 0.75},
        },
        {
            "blocked": True,
            "halted": True,
            "evidence": 3,
            "event": {"transition": "jam"},
            "extra": "ignored?",
        },
    ],
)
def test_independent_gold_rejects_nonexact_labels(recipe, label):
    before = deepcopy(label)
    with pytest.raises((ValueError, TypeError)):
        recipe.decode_gold(label)
    assert label == before


# ------------------------------------------------------------------------------------------------
# Sampling and preflight
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "indices"),
    [(2, [0, 1]), (3, [0, 1, 2]), (4, [0, 1, 3]), (5, [0, 2, 4])],
)
def test_independent_sampling_preserves_original_rows_and_endpoints(recipe, size, indices):
    fields = source_fields()
    fields["frames"] = fields["frames"][:size]
    before = deepcopy(fields)
    sampled = recipe.sample_frames(fields)
    assert len(sampled) == min(3, size)
    assert sampled == [fields["frames"][index] for index in indices]
    assert all(row is fields["frames"][index] for row, index in zip(sampled, indices, strict=True))
    assert fields == before


@pytest.mark.parametrize("bad_time", [-1.0, float("nan"), float("inf"), None, True, "1.0"])
def test_independent_invalid_unsampled_timestamp_is_rejected(recipe, bad_time):
    fields = source_fields()
    # Index 1 would not survive a five-to-three sample. Validation must see it first.
    fields["frames"][1]["timestamp_seconds"] = bad_time
    with pytest.raises(ValueError):
        recipe.sample_frames(fields)
    assert recipe.preflight_reason(fields)
    outcome = recipe.route(fields, answers(), THRESHOLDS, GATE)
    assert outcome.accepted is False
    assert outcome.finding == "review"
    assert outcome.reason


@pytest.mark.parametrize("bad_time", [0.0, 2.5])
def test_independent_duplicate_or_reversed_unsampled_times_are_rejected(recipe, bad_time):
    fields = source_fields()
    fields["frames"][1]["timestamp_seconds"] = bad_time
    before = deepcopy(fields)
    with pytest.raises(ValueError):
        recipe.sample_frames(fields)
    assert recipe.preflight_reason(fields)
    outcome = recipe.route(fields, answers(), {"blocked": 0.0, "halted": 0.0}, GATE)
    assert outcome.accepted is False
    assert outcome.reason
    assert fields == before


@pytest.mark.parametrize("size", [0, 1])
def test_independent_fewer_than_two_frames_go_to_review(recipe, size):
    fields = source_fields()
    fields["frames"] = fields["frames"][:size]
    assert recipe.preflight_reason(fields)
    assert recipe.route(fields, answers(), THRESHOLDS, GATE).accepted is False


def test_independent_sampled_gap_policy_checks_selected_not_only_adjacent_source_gaps(recipe):
    fields = source_fields()
    # Source gaps are all 1.1 seconds; the selected 0, 2, 4 rows have 2.2-second gaps.
    for row, seconds in zip(fields["frames"], [0.0, 1.1, 2.2, 3.3, 4.4], strict=True):
        row["timestamp_seconds"] = seconds
    before = deepcopy(fields)
    assert recipe.preflight_reason(fields)
    assert recipe.route(fields, answers(), {"blocked": 0.0, "halted": 0.0}, GATE).accepted is False
    assert fields == before


def test_independent_selected_gap_of_exactly_two_seconds_passes_preflight(recipe):
    fields = source_fields()
    before = deepcopy(fields)
    assert recipe.preflight_reason(fields) is None
    assert fields == before


def test_independent_preflight_runs_before_any_answer_is_read(recipe):
    class Unread:
        def __getitem__(self, name):
            pytest.fail(f"read {name!r} before validating the frames")

    fields = source_fields()
    fields["frames"][3]["timestamp_seconds"] = 1.0
    outcome = recipe.route(fields, Unread(), THRESHOLDS, GATE)
    assert outcome.accepted is False
    assert outcome.interval is None


# ------------------------------------------------------------------------------------------------
# Routing
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("pair", "finding"), FINDINGS.items())
def test_independent_each_finding_is_accepted_at_its_thresholds(recipe, pair, finding):
    fields = source_fields()
    fields["frames"] = fields["frames"][:3]
    before = deepcopy(fields)
    # A probability exactly at its threshold is a yes; one just below is a no.
    blocked = THRESHOLDS["blocked"] if pair[0] else THRESHOLDS["blocked"] - 0.01
    halted = THRESHOLDS["halted"] if pair[1] else THRESHOLDS["halted"] - 0.01
    outcome = recipe.route(fields, answers(blocked, halted, level=2), THRESHOLDS, GATE)
    assert outcome.accepted is True
    assert outcome.finding == finding
    assert outcome.tags == {"blocked": pair[0], "halted": pair[1]}
    assert outcome.interval == (0.0, 2.0)
    assert fields == before


@pytest.mark.parametrize("level", [0, 1])
def test_independent_a_lane_not_fully_visible_always_reviews(recipe, level):
    fields = source_fields()
    before = deepcopy(fields)
    for blocked, halted in FINDINGS:
        outcome = recipe.route(
            fields,
            answers(float(blocked), float(halted), level),
            {"blocked": 0.0, "halted": 0.0},
            GATE,
        )
        assert outcome.accepted is False
        assert outcome.finding == "review"
        assert outcome.reason == f"belt lane not fully visible (level {level})"
    assert fields == before


def test_independent_a_rubric_tie_is_read_as_the_lower_level(recipe):
    tied = DecisionResult(
        {
            "blocked": NoulAnswer(0.9, Provenance.synthetic()),
            "halted": NoulAnswer(0.9, Provenance.synthetic()),
            "evidence": ScoreAnswer.from_probabilities(
                [0.0, 0.5, 0.5, 0.0], RUBRIC, Provenance.synthetic()
            ),
        },
        "synthetic",
    )
    outcome = recipe.route(source_fields(), tied, THRESHOLDS, GATE)
    assert outcome.accepted is False
    assert outcome.reason == "belt lane not fully visible (level 1)"


@pytest.mark.parametrize(
    "thresholds",
    [
        {"blocked": float("nan"), "halted": 0.5},
        {"blocked": 0.5, "halted": float("inf")},
        {"blocked": True, "halted": 0.5},
        {"blocked": -0.1, "halted": 0.5},
        {"blocked": 0.5, "halted": 1.1},
        {"blocked": "0.5", "halted": 0.5},
        {"blocked": 0.5},
        {"blocked": 0.5, "halted": 0.5, "evidence": 2},
        0.5,
        None,
    ],
)
def test_independent_bad_thresholds_raise(recipe, thresholds):
    with pytest.raises(ValueError):
        recipe.route(source_fields(), answers(), thresholds, GATE)


@pytest.mark.parametrize("gate", [None, "0.2", True, False, float("nan"), float("inf"), -0.1, 1.1])
def test_independent_bad_gates_raise(recipe, gate):
    with pytest.raises(ValueError):
        recipe.route(source_fields(), answers(), THRESHOLDS, gate)
    fields = source_fields()
    fields["frames"] = fields["frames"][:1]  # frames that would go to review still raise
    with pytest.raises(ValueError):
        recipe.route(fields, None, THRESHOLDS, gate)


@pytest.mark.parametrize(("blocked", "halted"), [(0.95, 0.6), (0.6, 0.95), (0.05, 0.4)])
def test_independent_the_lower_confidence_must_clear_the_gate(recipe, blocked, halted):
    # One proposition is confident (0.9), the other is not (0.2): the gate of 0.5 sends it to a
    # person, whatever the confident one says.
    outcome = recipe.route(source_fields(), answers(blocked, halted), THRESHOLDS, 0.5)
    assert outcome.accepted is False
    assert outcome.finding == "review"
    assert outcome.reason == "confidence below the threshold"
    assert outcome.tags is None and outcome.interval is None


def test_independent_a_confidence_equal_to_the_gate_is_answered(recipe):
    # |2 * 0.75 - 1| and |2 * 0.25 - 1| are both exactly 0.5.
    outcome = recipe.route(source_fields(), answers(0.75, 0.25), THRESHOLDS, 0.5)
    assert outcome.accepted is True
    assert outcome.finding == "blockage"
    assert recipe.route(source_fields(), answers(0.75, 0.25), THRESHOLDS, 0.51).accepted is False


def test_independent_a_low_confidence_review_is_logged_with_its_reason(recipe):
    fields = source_fields()
    result = answers(0.5, 0.5)
    outcome = recipe.route(fields, result, THRESHOLDS, 0.5)
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("synthetic-unsure", outcome, result, actions, reviews, fields=fields)
    assert actions.to_dicts() == []
    (record,) = reviews.to_dicts()
    assert record["reason"] == "confidence below the threshold"
    assert record["item"]["finding"] == "review"
    assert record["answer"] == result.to_dict()


@pytest.mark.parametrize(
    "result",
    [
        None,
        {},
        {"blocked": NoulAnswer(0.9, Provenance.synthetic())},
        {
            "blocked": NoulAnswer(0.9, Provenance.synthetic()),
            "halted": NoulAnswer(0.9, Provenance.synthetic()),
        },
        {
            "blocked": SimpleNamespace(noul=None),
            "halted": NoulAnswer(0.9, Provenance.synthetic()),
            "evidence": answers()["evidence"],
        },
        {
            "blocked": SimpleNamespace(noul=float("nan")),
            "halted": NoulAnswer(0.9, Provenance.synthetic()),
            "evidence": answers()["evidence"],
        },
        {
            "blocked": NoulAnswer(0.9, Provenance.synthetic()),
            "halted": SimpleNamespace(noul=-0.1),
            "evidence": answers()["evidence"],
        },
        {
            "blocked": NoulAnswer(0.9, Provenance.synthetic()),
            "halted": SimpleNamespace(noul=False),
            "evidence": answers()["evidence"],
        },
        {
            "blocked": NoulAnswer(0.9, Provenance.synthetic()),
            "halted": NoulAnswer(0.9, Provenance.synthetic()),
            "evidence": NoulAnswer(0.9, Provenance.synthetic()),
        },
        # Evidence that is not a Score answer over exactly the four rubric levels.
        *(
            {
                "blocked": NoulAnswer(0.9, Provenance.synthetic()),
                "halted": NoulAnswer(0.9, Provenance.synthetic()),
                "evidence": evidence,
            }
            for evidence in (
                3,
                2.0,
                True,
                ScoreAnswer.from_probabilities([0.0, 0.0, 1.0], RUBRIC[:3], Provenance.synthetic()),
            )
        ),
    ],
)
def test_independent_missing_or_malformed_answer_cannot_be_accepted(recipe, result):
    fields = source_fields()
    before = deepcopy(fields)
    outcome = recipe.route(fields, result, {"blocked": 0.0, "halted": 0.0}, GATE)
    assert outcome.accepted is False
    assert outcome.finding == "review"
    assert outcome.reason == "missing or malformed answer"
    assert fields == before


def test_independent_outcome_is_frozen(recipe):
    outcome = recipe.route(source_fields(), answers(), THRESHOLDS, GATE)
    with pytest.raises((AttributeError, TypeError)):
        outcome.accepted = False
    with pytest.raises((AttributeError, TypeError)):
        outcome.finding = "clear"
    assert (outcome.accepted, outcome.finding) == (True, "jam")


# ------------------------------------------------------------------------------------------------
# Simulated side effects
# ------------------------------------------------------------------------------------------------


def test_independent_review_log_keeps_full_and_sampled_evidence_detached(recipe):
    fields = source_fields()
    before = deepcopy(fields)
    result = answers(level=1)
    outcome = recipe.route(fields, result, THRESHOLDS, GATE)
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("synthetic-hidden", outcome, result, actions, reviews, fields=fields)
    assert fields == before
    assert actions.to_dicts() == []
    records = reviews.to_dicts()
    assert len(records) == 1
    record = records[0]
    assert record["reason"] == "belt lane not fully visible (level 1)"
    assert record["reason"] == outcome.reason
    assert record["answer"] == result.to_dict()
    assert record["status"] == "pending"
    assert record["item"]["example"] == "synthetic-hidden"
    assert record["item"]["finding"] == "review"
    assert record["item"]["tags"] is None
    assert record["item"]["interval"] is None
    assert record["item"]["source_frames"] == before["frames"]
    assert record["item"]["sampled_frames"] == [
        {"timestamp_seconds": 0.0, "path": "assets/f0.png", "marker": "first"},
        {"timestamp_seconds": 2.0, "path": "assets/f2.png", "marker": "middle"},
        {"timestamp_seconds": 4.0, "path": "assets/f4.png", "marker": "last"},
    ]
    assert record["item"]["unsampled_source_frames"] == 2
    fields["frames"][0]["marker"] = "mutated-after-log"
    assert reviews.to_dicts() == records


def test_independent_invalid_sequence_log_retains_bad_source_evidence(recipe):
    fields = source_fields()
    fields["frames"][1]["timestamp_seconds"] = 0.0
    before = deepcopy(fields)
    result = answers()
    outcome = recipe.route(fields, result, THRESHOLDS, GATE)
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("synthetic-duplicate", outcome, result, actions, reviews, fields=fields)
    assert fields == before
    assert actions.to_dicts() == []
    records = reviews.to_dicts()
    assert len(records) == 1
    assert records[0]["reason"] == outcome.reason
    assert records[0]["item"]["source_frames"] == before["frames"]
    assert records[0]["item"]["sampled_frames"] == []
    assert records[0]["item"]["unsampled_source_frames"] is None


def test_independent_accepted_log_is_simulated_and_detaches_evidence(recipe):
    fields = source_fields()
    before = deepcopy(fields)
    result = answers(0.9, 0.1)
    outcome = recipe.route(fields, result, THRESHOLDS, GATE)
    assert outcome.accepted is True
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("synthetic-accepted", outcome, result, actions, reviews, fields=fields)
    assert fields == before
    assert reviews.to_dicts() == []
    records = actions.to_dicts()
    assert len(records) == 1
    record = records[0]
    assert record["kind"] == "flag_line"
    assert record["executed"] is False
    assert record["rule"] == outcome.reason
    assert record["answer"] == result.to_dict()
    payload = record["payload"]
    assert payload["example"] == "synthetic-accepted"
    assert payload["finding"] == "blockage"
    assert payload["tags"] == {"blocked": True, "halted": False}
    assert payload["interval"] == [0.0, 4.0]
    assert payload["source_frames"] == before["frames"]
    assert [row["marker"] for row in payload["sampled_frames"]] == ["first", "middle", "last"]
    assert payload["unsampled_source_frames"] == 2
    fields["frames"][0]["marker"] = "mutated-after-log"
    assert actions.to_dicts() == records


def test_independent_review_routes_only_to_the_queue(recipe):
    fields = source_fields()
    result = answers(level=0)
    outcome = recipe.route(fields, result, THRESHOLDS, GATE)
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_outcome("synthetic-dark", outcome, result, actions, reviews, fields=fields)
    assert actions.to_dicts() == []
    records = reviews.to_dicts()
    assert len(records) == 1
    assert records[0]["reason"] == outcome.reason
    assert records[0]["answer"] == result.to_dict()
    assert records[0]["status"] == "pending"


def test_independent_demo_helper_routes_a_demo_once(recipe):
    demo = SimpleNamespace(id="synthetic-demo", fields=source_fields())
    actions, reviews = ActionLog(), ReviewQueue()
    recipe.log_demos(demo, answers(0.1, 0.9), THRESHOLDS, GATE, actions, reviews)
    assert len(reviews) == 0
    (record,) = actions.to_dicts()
    assert record["payload"]["example"] == "synthetic-demo"
    assert record["payload"]["finding"] == "halt"


# ------------------------------------------------------------------------------------------------
# Requests built from synthetic images
# ------------------------------------------------------------------------------------------------


def image_fields():
    return {
        "frames": [
            {"timestamp_seconds": seconds, "path": "assets/plain.png"}
            for seconds in (0.0, 1.0, 2.0, 3.0, 4.0)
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
    assert list(questions) == ["blocked", "halted", "evidence"]
    assert set(state) == {"frames", "task"}
    assert [row["frame_index"] for row in state["frames"]] == [0, 2, 4]
    assert [row["timestamp_seconds"] for row in state["frames"]] == [0.0, 2.0, 4.0]
    assert len(assets) == 1
    references = [row["image"] for row in state["frames"]]
    assert len(set(references)) == 1
    assert set(references) == set(assets)
    assert fields == before


def test_independent_request_decodes_unsampled_source_images(recipe, synthetic_image_root):
    fields = image_fields()
    fields["frames"][1]["path"] = "assets/corrupt.png"
    (synthetic_image_root / "assets" / "corrupt.png").write_bytes(b"synthetic invalid PNG")
    before = deepcopy(fields)
    with pytest.raises((ValueError, OSError)):
        recipe.build_request(fields, recipe_dir=synthetic_image_root)
    assert fields == before


def test_independent_request_refuses_invalid_times_before_decoding(recipe, tmp_path):
    fields = image_fields()
    fields["frames"][2]["timestamp_seconds"] = 1.0
    # No image exists under tmp_path: the time check must fail first.
    with pytest.raises(ValueError, match="strictly increasing"):
        recipe.build_request(fields, recipe_dir=tmp_path)
