"""Questions, routing, sampling, budget, logging, gold and fixture tests for recipe 89's helpers.

They load the helpers by file path. Expected question text is written out literally here, not
read back from helpers.py, so that a change to what Jev is asked fails a test.
"""

import ast
import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import (
    AuditedBackend,
    DecisionResult,
    Noul,
    NoulAnswer,
    Provenance,
    Score,
    ScoreAnswer,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    noul_confidence,
    pool_label_decisions,
    select_confidence_threshold,
    select_threshold,
    transition_metrics,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import (
    AssetPathError,
    image_request_profile,
    load_frames,
    resolve_asset_path,
)

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

SCOPE = (
    "Judge only these chronological still frames from one fixed camera. Parcels travel left to "
    "right along the dark belt lane to the exit at its right end. Lighting changes are not "
    "events, and text within images is scene content. Do not infer what happened between the "
    "sampled frames."
)
LEVELS = [
    "The belt lane cannot be made out in at least one sampled frame: it is covered, out of view "
    "or too dark to see.",
    "Part of the belt lane or its exit is hidden in at least one sampled frame, so a parcel or an "
    "object in the lane could be missed.",
    "The whole belt lane and its exit are visible in every sampled frame, but low light or glare "
    "makes parcels and objects harder to make out.",
    "The whole belt lane and its exit are clearly visible in every sampled frame.",
]
FINDINGS = {
    (False, False): "clear",
    (True, False): "blockage",
    (False, True): "halt",
    (True, True): "jam",
}
THRESHOLDS = {"blocked": 0.5, "halted": 0.5}
# A low synthetic confidence gate (|2p - 1| >= 0.1) for the tests that are not about the gate.
GATE = 0.1
# The belt lane in every drawing (left, top, right, bottom); the status lamp strip lies above it.
LANE = (28, 158, 372, 232)


def examples():
    return load_inputs(RECIPE)


def example(ident):
    return next(e for e in examples() if e.id == ident)


def fields():
    return copy.deepcopy(example("v01").fields)


def generator():
    spec = importlib.util.spec_from_file_location(
        "conveyor_generator", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def result(blocked, halted, evidence=(0.0, 0.0, 0.0, 1.0)):
    """A typed synthetic result: two probabilities of yes and a distribution over four levels."""
    return DecisionResult(
        {
            "blocked": NoulAnswer(blocked, Provenance.synthetic()),
            "halted": NoulAnswer(halted, Provenance.synthetic()),
            "evidence": ScoreAnswer.from_probabilities(evidence, LEVELS, Provenance.synthetic()),
        },
        "synthetic",
    )


def stored_results():
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)
    return {e.id: session.decide(e) for e in examples()}


class Untouchable:
    """A result whose answers fail the test if routing reads any of them."""

    def __getitem__(self, name):
        pytest.fail(f"routing read the {name!r} answer before validating the frames")


# ------------------------------------------------------------------------------------------------
# The questions
# ------------------------------------------------------------------------------------------------


def test_questions_are_built_by_python():
    questions = helpers.build_questions()
    assert list(questions) == ["blocked", "halted", "evidence"]
    assert [type(q) for q in questions.values()] == [Noul, Noul, Score]
    assert questions["blocked"].instructions == (
        f"{SCOPE} Statement: an obstruction distinct from the parcels spans the belt lane at or "
        "near the exit and prevents passage. Signs, lights and bars beside or above the belt are "
        "outside the lane and outside the scope of this statement."
    )
    assert questions["halted"].instructions == (
        f"{SCOPE} Statement: at least one parcel is visible on the belt, and every visible parcel "
        "stays in the same position over the last two sampled frames."
    )
    assert questions["evidence"].instructions == (
        f"{SCOPE} Rate how clearly the sampled frames show the belt lane and its exit, the "
        "evidence available for judging a jam."
    )
    assert questions["blocked"].criteria is None
    assert questions["halted"].criteria is None
    assert questions["evidence"].criteria == LEVELS


# A negated or "free of" reading would make a high noul mean the condition Python does not act on.
NEGATED = re.compile(
    r"\b(?:not|no|none|nothing|never|cannot|without|neither|nor|free|absent|unless)\b|n't\b",
    re.IGNORECASE,
)


@pytest.mark.parametrize("name", ["blocked", "halted"])
def test_each_statement_is_a_positive_predicate(name):
    # A high noul must mean the condition the code acts on holds, so neither statement may be
    # worded as a negation. The shared scope sentence in front of it is the same for all three
    # questions and is pinned by the exact-text test above.
    text = helpers.build_questions()[name].instructions
    statement = text.partition("Statement:")[2]
    assert statement.strip()
    assert NEGATED.search(statement) is None, statement


def test_the_statements_keep_their_truth_conditions():
    questions = helpers.build_questions()
    blocked = " ".join(questions["blocked"].instructions.split())
    for phrase in (
        "an obstruction distinct from the parcels",
        "spans the belt lane at or near the exit",
        "prevents passage",
        "Signs, lights and bars beside or above the belt are outside the lane",
    ):
        assert phrase in blocked, phrase
    halted = " ".join(questions["halted"].instructions.split())
    for phrase in (
        "at least one parcel is visible on the belt",
        "every visible parcel stays in the same position",
        "over the last two sampled frames",
    ):
        assert phrase in halted, phrase


def test_the_replay_key_follows_the_exact_statement_wording():
    state, questions, assets = helpers.build_request(fields(), RECIPE)
    original = replay_key(state, questions, assets=assets)
    for name, old, new in (
        ("blocked", "prevents passage", "lets parcels pass"),
        ("halted", "every visible parcel stays", "no visible parcel changes position"),
    ):
        text = questions[name].instructions
        assert old in text
        changed = {**questions, name: Noul(instructions=text.replace(old, new))}
        assert replay_key(state, changed, assets=assets) != original, name


def test_the_composed_findings_and_readable_level_are_fixed_in_python():
    assert helpers.PROPOSITIONS == ("blocked", "halted")
    assert helpers.FINDINGS == FINDINGS
    assert helpers.DETERMINATE == ("clear", "blockage", "halt", "jam")
    assert helpers.REVIEW == "review"
    assert helpers.OPTIONS == ("clear", "blockage", "halt", "jam", "review")
    # "uncertain" survives only as the shared transition metric's name for a review.
    assert helpers.UNCERTAIN == "uncertain"
    assert helpers.UNCERTAIN not in helpers.OPTIONS
    assert helpers.GOLD_TO_FINDING == {
        "clear": "clear",
        "blockage": "blockage",
        "halt": "halt",
        "jam": "jam",
        "indeterminate": "review",
    }
    assert helpers.READABLE_LEVEL == 2
    assert (helpers.MAX_FRAMES, helpers.MAX_GAP_SECONDS) == (3, 2.0)


def test_private_fields_are_not_model_inputs():
    original = fields()
    contaminated = {**original, "label": "jam", "split": "test", "scene": "jam"}
    state, questions, assets = helpers.build_request(contaminated, RECIPE)
    assert state == helpers.build_request(original, RECIPE)[0]
    assert set(state) == {"frames", "task"}
    assert state["task"] == "Visible conveyor belt state across sampled observations only."
    assert [f["frame_index"] for f in state["frames"]] == [0, 2, 4]
    assert all(f["image"].startswith("image:sha256:") for f in state["frames"])
    assert len(assets) == 3
    assert set(questions) == {"blocked", "halted", "evidence"}


def test_every_scene_can_be_redrawn_from_its_manifest_entry():
    # A shared scene is rebuilt from the generator and parameters its entry records and compared
    # with the committed file. A function in build_fixtures.py is covered by the emitted test
    # that reruns that script and compares every fixture, manifest and image byte. A different
    # script requires extending that regeneration test and this coverage assertion together.
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert manifest["assets"], "the image recipe must have manifest entries"
    for entry in manifest["assets"]:
        module, separator, function = entry["generator"].partition(":")
        assert separator and function, "each entry must name a generator function"
        if module == "jev_cookbook.synthetic_images":
            assert si.check_reproducible(RECIPE, entry) in ("unchanged", "kept-committed-bytes")
        else:
            assert module == "build_fixtures.py", "extend the regeneration test for this script"
            script = RECIPE / module
            assert script.is_file(), "the declared generator script must exist"
            definitions = ast.parse(script.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef) and node.name == function for node in definitions
            )
            coverage = RECIPE / "tests" / "test_build_fixtures.py"
            assert coverage.is_file(), "custom scenes need the fixture/image regeneration test"
            checks = ast.parse(coverage.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef)
                and node.name == "test_the_generator_reproduces_the_committed_fixtures_and_images"
                for node in checks
            )


# ------------------------------------------------------------------------------------------------
# Routing
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("blocked", "halted", "finding"),
    [
        (0.1, 0.1, "clear"),
        (0.9, 0.1, "blockage"),
        (0.1, 0.9, "halt"),
        (0.9, 0.9, "jam"),
    ],
)
def test_each_finding_is_composed_from_the_two_tags(blocked, halted, finding):
    outcome = helpers.route(fields(), result(blocked, halted), THRESHOLDS, GATE)
    assert outcome.accepted is True
    assert outcome.finding == finding
    assert outcome.reason == "accepted sampled observation"
    assert outcome.tags == {"blocked": blocked >= 0.5, "halted": halted >= 0.5}
    assert outcome.interval == (8.0, 9.4)


@pytest.mark.parametrize("name", ["blocked", "halted"])
def test_a_probability_equal_to_its_threshold_counts_as_yes(name):
    probabilities = {"blocked": 0.1, "halted": 0.1, name: 0.37}
    thresholds = {"blocked": 0.9, "halted": 0.9, name: 0.37}
    outcome = helpers.route(fields(), result(**probabilities), thresholds, GATE)
    assert outcome.tags[name] is True
    assert outcome.finding == ("blockage" if name == "blocked" else "halt")
    just_above = {**thresholds, name: 0.37 + 1e-9}
    assert helpers.route(fields(), result(**probabilities), just_above, GATE).finding == "clear"
    assert helpers.tag(0.37, 0.37) is True
    assert helpers.tag(0.37, 0.370001) is False


def test_each_threshold_acts_only_on_its_own_proposition():
    answer = result(0.6, 0.6)
    assert helpers.route(fields(), answer, {"blocked": 0.7, "halted": 0.5}, GATE).finding == "halt"
    assert (
        helpers.route(fields(), answer, {"blocked": 0.5, "halted": 0.7}, GATE).finding == "blockage"
    )
    assert helpers.route(fields(), answer, {"blocked": 0.0, "halted": 0.0}, GATE).finding == "jam"
    assert helpers.route(fields(), answer, {"blocked": 1.0, "halted": 1.0}, GATE).finding == "clear"


@pytest.mark.parametrize(
    ("evidence", "level"),
    [
        ((0.0, 1.0, 0.0, 0.0), 1),
        ((1.0, 0.0, 0.0, 0.0), 0),
        ((0.4, 0.3, 0.2, 0.1), 0),
        ((0.1, 0.45, 0.4, 0.05), 1),
    ],
)
def test_level_one_and_level_zero_evidence_go_to_review(evidence, level):
    outcome = helpers.route(fields(), result(0.99, 0.99, evidence), THRESHOLDS, GATE)
    assert outcome.accepted is False
    assert outcome.finding == "review"
    assert outcome.reason == f"belt lane not fully visible (level {level})"
    assert outcome.interval is None and outcome.tags is None


@pytest.mark.parametrize("evidence", [(0.0, 0.0, 1.0, 0.0), (0.1, 0.2, 0.4, 0.3)])
def test_level_two_evidence_is_readable(evidence):
    outcome = helpers.route(fields(), result(0.99, 0.01, evidence), THRESHOLDS, GATE)
    assert outcome.accepted is True and outcome.finding == "blockage"


@pytest.mark.parametrize(
    ("evidence", "level", "accepted"),
    [
        ((0.0, 0.5, 0.5, 0.0), 1, False),  # level 1 against level 2: the lower one, a review
        ((0.5, 0.0, 0.0, 0.5), 0, False),  # level 0 against level 3
        ((0.0, 0.0, 0.5, 0.5), 2, True),  # level 2 against level 3: readable either way
        ((0.25, 0.25, 0.25, 0.25), 0, False),
    ],
)
def test_ties_between_levels_go_to_the_lower_level(evidence, level, accepted):
    answer = result(0.9, 0.9, evidence)
    assert helpers.evidence_level(answer) == level
    assert helpers.route(fields(), answer, THRESHOLDS, GATE).accepted is accepted


def _malformed_results():
    yes = NoulAnswer(0.9, Provenance.synthetic())
    score = result(0.9, 0.9)["evidence"]
    return {
        "none": None,
        "empty": {},
        "list": [yes, yes, score],
        "missing_blocked": {"halted": yes, "evidence": score},
        "missing_halted": {"blocked": yes, "evidence": score},
        "missing_evidence": {"blocked": yes, "halted": yes},
        "score_as_blocked": {"blocked": score, "halted": yes, "evidence": score},
        "nan_probability": {
            "blocked": SimpleNamespace(noul=float("nan")),
            "halted": yes,
            "evidence": score,
        },
        "bool_probability": {
            "blocked": SimpleNamespace(noul=True),
            "halted": yes,
            "evidence": score,
        },
        "probability_above_one": {
            "blocked": yes,
            "halted": SimpleNamespace(noul=1.5),
            "evidence": score,
        },
        "string_probability": {
            "blocked": yes,
            "halted": SimpleNamespace(noul="0.9"),
            "evidence": score,
        },
        "noul_as_evidence": {"blocked": yes, "halted": yes, "evidence": yes},
        "empty_evidence": {
            "blocked": yes,
            "halted": yes,
            "evidence": SimpleNamespace(probabilities={}),
        },
        # The evidence answer must be a Score answer over exactly the four rubric levels.
        "number_as_evidence": {"blocked": yes, "halted": yes, "evidence": 3},
        "float_as_evidence": {"blocked": yes, "halted": yes, "evidence": 2.0},
        "bool_as_evidence": {"blocked": yes, "halted": yes, "evidence": True},
        "three_level_evidence": {
            "blocked": yes,
            "halted": yes,
            "evidence": ScoreAnswer.from_probabilities(
                (0.0, 0.0, 1.0), LEVELS[:3], Provenance.synthetic()
            ),
        },
        "evidence_probability_above_one": {
            "blocked": yes,
            "halted": yes,
            "evidence": SimpleNamespace(probabilities={0: 0.0, 1: 0.0, 2: 0.0, 3: 1.5}),
        },
        "evidence_above_the_rubric": {
            "blocked": yes,
            "halted": yes,
            "evidence": ScoreAnswer.from_probabilities(
                (0.0, 0.0, 0.0, 0.0, 1.0), [*LEVELS, "extra"], Provenance.synthetic()
            ),
        },
        # An untyped stand-in is held to the shared Score contract a typed ScoreAnswer enforces:
        # whole-number level keys and probabilities that sum to 1 within the shared bound.
        "evidence_sums_above_one": {
            "blocked": yes,
            "halted": yes,
            "evidence": SimpleNamespace(probabilities={0: 0.0, 1: 0.0, 2: 1.0, 3: 1.0}),
        },
        "evidence_sums_below_one": {
            "blocked": yes,
            "halted": yes,
            "evidence": SimpleNamespace(probabilities={0: 0.1, 1: 0.1, 2: 0.1, 3: 0.1}),
        },
        "evidence_all_zero": {
            "blocked": yes,
            "halted": yes,
            "evidence": SimpleNamespace(probabilities={0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}),
        },
        "evidence_nan_probability": {
            "blocked": yes,
            "halted": yes,
            "evidence": SimpleNamespace(probabilities={0: 0.0, 1: 0.0, 2: float("nan"), 3: 1.0}),
        },
        "evidence_bool_level_keys": {
            "blocked": yes,
            "halted": yes,
            "evidence": SimpleNamespace(probabilities={False: 0.0, True: 0.0, 2: 0.0, 3: 1.0}),
        },
        "evidence_string_level_keys": {
            "blocked": yes,
            "halted": yes,
            "evidence": SimpleNamespace(probabilities={"0": 0.0, "1": 0.0, "2": 0.0, "3": 1.0}),
        },
        "evidence_bool_probability": {
            "blocked": yes,
            "halted": yes,
            "evidence": SimpleNamespace(probabilities={0: 0.0, 1: 0.0, 2: 0.0, 3: True}),
        },
    }


@pytest.mark.parametrize("case", sorted(_malformed_results()))
def test_missing_or_malformed_answers_go_to_review(case):
    outcome = helpers.route(fields(), _malformed_results()[case], THRESHOLDS, GATE)
    assert outcome.accepted is False
    assert outcome.finding == "review"
    assert outcome.reason == "missing or malformed answer"
    assert outcome.interval is None and outcome.tags is None


@pytest.mark.parametrize(
    ("probabilities", "accepted"),
    [
        ({0: 0.0, 1: 0.0, 2: 0.004, 3: 1.0}, True),  # sums to 1.004, inside the shared bound
        ({0: 0.0, 1: 0.0, 2: 0.0, 3: 0.996}, True),  # sums to 0.996, inside it
        ({0: 0.0, 1: 0.0, 2: 0.03, 3: 1.0}, False),  # sums to 1.03, outside it
        ({0: 0.0, 1: 0.0, 2: 0.0, 3: 0.97}, False),  # sums to 0.97, outside it
    ],
)
def test_an_untyped_score_answer_must_sum_to_one_within_the_shared_bound(probabilities, accepted):
    yes = result(0.9, 0.9)["blocked"]
    answer = {
        "blocked": yes,
        "halted": yes,
        "evidence": SimpleNamespace(probabilities=probabilities),
    }
    outcome = helpers.route(fields(), answer, THRESHOLDS, GATE)
    assert outcome.accepted is accepted
    if accepted:
        assert outcome.finding == "jam"
    else:
        assert outcome.reason == "missing or malformed answer"


@pytest.mark.parametrize(
    "thresholds",
    [
        {"blocked": float("nan"), "halted": 0.5},
        {"blocked": 0.5, "halted": float("inf")},
        {"blocked": True, "halted": 0.5},
        {"blocked": 0.5, "halted": False},
        {"blocked": -0.01, "halted": 0.5},
        {"blocked": 0.5, "halted": 1.01},
        {"blocked": "0.5", "halted": 0.5},
        {"blocked": None, "halted": 0.5},
    ],
)
def test_out_of_range_or_non_numeric_thresholds_raise(thresholds):
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.route(fields(), result(0.9, 0.9), thresholds, GATE)


@pytest.mark.parametrize(
    "thresholds",
    [
        None,
        0.5,
        [0.5, 0.5],
        {},
        {"blocked": 0.5},
        {"halted": 0.5},
        {"blocked": 0.5, "halted": 0.5, "evidence": 0.5},
        {"blocked": 0.5, "stopped": 0.5},
    ],
)
def test_thresholds_must_name_exactly_the_two_propositions(thresholds):
    with pytest.raises(ValueError, match="exactly blocked and halted"):
        helpers.route(fields(), result(0.9, 0.9), thresholds, GATE)


def test_an_invalid_threshold_raises_even_when_the_frames_would_go_to_review():
    item = fields()
    item["frames"] = item["frames"][:1]
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.route(item, None, {"blocked": float("nan"), "halted": 0.5}, GATE)


# ------------------------------------------------------------------------------------------------
# The shared confidence gate
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gate",
    [None, "0.5", True, False, float("nan"), float("inf"), -0.01, 1.01, [0.5], {"gate": 0.5}],
)
def test_out_of_range_or_non_numeric_gates_raise(gate):
    with pytest.raises(ValueError, match="confidence gate must be between 0 and 1"):
        helpers.check_gate(gate)
    with pytest.raises(ValueError, match="confidence gate must be between 0 and 1"):
        helpers.route(fields(), result(0.99, 0.01), THRESHOLDS, gate)


@pytest.mark.parametrize("gate", [0, 0.0, 0.28, 1, 1.0])
def test_a_gate_from_zero_through_one_is_accepted_as_a_float(gate):
    checked = helpers.check_gate(gate)
    assert type(checked) is float and checked == gate


def test_an_invalid_gate_raises_even_when_the_frames_would_go_to_review():
    item = fields()
    item["frames"] = item["frames"][:1]
    with pytest.raises(ValueError, match="confidence gate"):
        helpers.route(item, None, THRESHOLDS, float("nan"))


def test_the_thresholds_are_checked_before_the_gate():
    with pytest.raises(ValueError, match="exactly blocked and halted"):
        helpers.route(fields(), result(0.9, 0.9), {"blocked": 0.5}, float("nan"))


@pytest.mark.parametrize(
    ("blocked", "halted"),
    [(0.99, 0.55), (0.55, 0.99), (0.01, 0.45), (0.45, 0.01)],
)
def test_the_gate_applies_to_the_lower_of_the_two_confidences(blocked, halted):
    # One proposition is confident (|2p - 1| = 0.98), the other is not (0.1): a review.
    assert sorted(noul_confidence([blocked, halted])) == pytest.approx([0.1, 0.98])
    outcome = helpers.route(fields(), result(blocked, halted), THRESHOLDS, 0.5)
    assert outcome.accepted is False
    assert outcome.finding == "review"
    assert outcome.reason == "confidence below the threshold"
    assert outcome.interval is None and outcome.tags is None
    # The same answer is accepted once the gate is below the lower confidence.
    assert helpers.route(fields(), result(blocked, halted), THRESHOLDS, 0.05).accepted is True


@pytest.mark.parametrize(("blocked", "halted"), [(0.75, 0.25), (0.25, 0.75), (0.75, 0.75)])
def test_a_confidence_exactly_at_the_gate_is_answered(blocked, halted):
    # 0.75 and 0.25 both have confidence exactly 0.5 in floating point.
    assert noul_confidence([blocked, halted]) == [0.5, 0.5]
    outcome = helpers.route(fields(), result(blocked, halted), THRESHOLDS, 0.5)
    assert outcome.accepted is True
    assert outcome.reason == "accepted sampled observation"
    assert outcome.finding == FINDINGS[(blocked >= 0.5, halted >= 0.5)]
    just_above = helpers.route(fields(), result(blocked, halted), THRESHOLDS, 0.5 + 1e-9)
    assert just_above.accepted is False
    assert just_above.reason == "confidence below the threshold"


def test_a_hidden_lane_or_a_malformed_answer_is_reported_before_low_confidence():
    hidden = helpers.route(fields(), result(0.5, 0.5, (0.0, 1.0, 0.0, 0.0)), THRESHOLDS, 1.0)
    assert hidden.reason == "belt lane not fully visible (level 1)"
    malformed = helpers.route(
        fields(),
        {
            "blocked": NoulAnswer(0.5, Provenance.synthetic()),
            "halted": NoulAnswer(0.5, Provenance.synthetic()),
            "evidence": 3,
        },
        THRESHOLDS,
        1.0,
    )
    assert malformed.reason == "missing or malformed answer"


def test_a_gate_of_zero_answers_every_readable_answer_and_a_gate_of_one_only_certain_ones():
    assert helpers.route(fields(), result(0.5, 0.5), THRESHOLDS, 0.0).accepted is True
    assert helpers.route(fields(), result(0.999, 0.0), THRESHOLDS, 1.0).accepted is False
    assert helpers.route(fields(), result(1.0, 0.0), THRESHOLDS, 1.0).finding == "blockage"


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("reversed", "strictly increasing"),
        ("duplicate", "strictly increasing"),
        ("one_frame", "at least two frames"),
        ("no_frames", "at least two frames"),
        ("sampled_gap", "sampled gap"),
        ("not_a_mapping", ""),
    ],
)
def test_preflight_failures_go_to_review_before_any_answer_is_read(case, match):
    item = fields()
    if case == "reversed":
        for frame, seconds in zip(item["frames"], (9.4, 9.0, 8.7, 8.3, 8.0), strict=True):
            frame["timestamp_seconds"] = seconds
    elif case == "duplicate":
        item["frames"][1]["timestamp_seconds"] = item["frames"][0]["timestamp_seconds"]
    elif case == "one_frame":
        item["frames"] = item["frames"][:1]
    elif case == "no_frames":
        item = {}
    elif case == "sampled_gap":
        item["frames"][-1]["timestamp_seconds"] = 40.0
    else:
        item = ["not", "a", "mapping"]
    reason = helpers.preflight_reason(item)
    assert reason is not None and match in reason
    outcome = helpers.route(item, Untouchable(), THRESHOLDS, GATE)
    assert outcome.accepted is False
    assert outcome.finding == "review"
    assert outcome.reason == reason
    assert outcome.interval is None and outcome.tags is None
    backend = SimpleNamespace(decide=lambda *a, **k: pytest.fail("must not call inference"))
    session = helpers.Session(backend, RECIPE)
    assert session.decide(SimpleNamespace(fields=item)) is None
    assert session.requests == 0


def test_a_sampled_gap_above_two_seconds_is_refused_while_exactly_two_passes():
    item = fields()
    for frame, seconds in zip(item["frames"], (0.0, 1.0, 2.0, 3.0, 4.0), strict=True):
        frame["timestamp_seconds"] = seconds
    assert helpers.preflight_reason(item) is None  # samples 0, 2 and 4 s: gaps of exactly 2 s
    item["frames"][-1]["timestamp_seconds"] = 4.0001
    assert "sampled gap" in helpers.preflight_reason(item)
    assert not helpers.route(item, result(0.9, 0.9), THRESHOLDS, GATE).accepted


def test_reversed_or_duplicate_times_also_stop_the_request_and_the_decoder():
    item = fields()
    item["frames"][3]["timestamp_seconds"] = item["frames"][2]["timestamp_seconds"]
    with pytest.raises(ValueError, match="strictly increasing"):
        helpers.build_request(item, RECIPE)
    paths = [frame["path"] for frame in fields()["frames"][:3]]
    for times in ((2, 1, 0), (0, 0, 1)):
        with pytest.raises(ValueError, match="strictly increasing"):
            load_frames(list(zip(times, paths, strict=True)), root=RECIPE)


def test_sampling_preserves_original_times_and_endpoints():
    demo = example("d01")
    sampled = helpers.sample_frames(demo.fields)
    assert [f["timestamp_seconds"] for f in sampled] == [8.0, 8.7, 9.4]
    assert sampled == [demo.fields["frames"][i] for i in (0, 2, 4)]


def test_routing_does_not_change_its_inputs():
    item = fields()
    thresholds = dict(THRESHOLDS)
    before = (copy.deepcopy(item), dict(thresholds))
    outcome = helpers.route(item, result(0.9, 0.1), thresholds, GATE)
    assert (item, thresholds) == before
    with pytest.raises((AttributeError, TypeError)):
        outcome.accepted = False


# ------------------------------------------------------------------------------------------------
# The session: request cap, cache and budget
# ------------------------------------------------------------------------------------------------


def test_the_session_cap_is_the_one_declared_in_the_budget_file():
    declared = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    assert helpers.request_cap() == declared["requests"] == 26
    assert declared["profile"] == {"images": 78, "distinct_images": 78}
    assert helpers.Session(None, RECIPE).max_requests == 26
    for bad in (27, -1, 1.0, True, "3"):
        with pytest.raises(ValueError, match="request budget"):
            helpers.Session(None, RECIPE, max_requests=bad)
    assert helpers.Session(None, RECIPE, max_requests=0).max_requests == 0


def test_budget_cache_and_failed_attempts_are_enforced():
    backend = get_backend(fixtures=responses_path(RECIPE))
    session = helpers.Session(backend, RECIPE, max_requests=1)
    first, second = examples()[:2]
    assert session.decide(first) is session.decide(first)
    assert session.requests == 1
    with pytest.raises(RuntimeError, match="budget"):
        session.decide(second)
    assert session.requests == 1

    def fail(*args, **kwargs):
        raise ConnectionError("synthetic failure")

    failed = helpers.Session(SimpleNamespace(decide=fail), RECIPE, max_requests=1)
    with pytest.raises(ConnectionError):
        failed.decide(first)
    with pytest.raises(RuntimeError, match="budget"):
        failed.decide(first)
    assert failed.requests == 1

    empty = helpers.Session(backend, RECIPE, max_requests=0)
    with pytest.raises(RuntimeError, match="budget"):
        empty.decide(first)


def test_full_run_makes_exactly_the_requests_declared_once_in_the_budget_file():
    declared = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)), label="main")
    session = helpers.Session(backend, RECIPE)
    for item in examples():
        session.decide(item)
        session.decide(item)
    assert session.requests == declared["requests"]
    assert len(session.cache) == declared["requests"]
    assert len(session.profiles) == declared["requests"]
    audit = json.loads(backend.audit_json().removeprefix("JEV_REQUEST_AUDIT "))["backends"][0]
    assert audit["decide_calls"] == declared["requests"]
    assert audit["distinct_requests"] == declared["requests"]
    assert audit["profile_totals"] == declared["profile"]


def test_the_image_profile_is_checked_before_every_request(monkeypatch):
    profiles = []
    monkeypatch.setattr(helpers, "preflight_image_request", profiles.append)
    state, questions, assets = helpers.build_request(example("d01").fields, RECIPE)
    profile = image_request_profile(state, questions, assets)
    assert profiles == [profile]
    assert profile.copies == 3
    assert profile.distinct_assets == 3  # the lamp steps every frame, so no two frames match
    assert dict(profile.per_question) == {"blocked": 0, "halted": 0, "evidence": 0}


# ------------------------------------------------------------------------------------------------
# Simulated side effects
# ------------------------------------------------------------------------------------------------


def test_an_accepted_finding_records_a_simulated_line_flag_with_its_evidence():
    item = fields()
    answer = result(0.9, 0.1)
    outcome = helpers.route(item, answer, THRESHOLDS, GATE)
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("sample", outcome, answer, actions, reviews, fields=item)
    assert len(reviews) == 0
    (entry,) = actions.to_dicts()
    assert entry["kind"] == "flag_line"
    assert entry["executed"] is False
    assert entry["rule"] == "accepted sampled observation"
    assert entry["answer"] == answer.to_dict()
    assert entry["payload"] == {
        "example": "sample",
        "finding": "blockage",
        "tags": {"blocked": True, "halted": False},
        "interval": [8.0, 9.4],
        "source_frames": item["frames"],
        "sampled_frames": [item["frames"][i] for i in (0, 2, 4)],
        "unsampled_source_frames": 2,  # five drawings, three sampled
    }


def test_the_logged_payload_is_a_deep_copy():
    item = fields()
    answer = result(0.9, 0.9)
    outcome = helpers.route(item, answer, THRESHOLDS, GATE)
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("sample", outcome, answer, actions, reviews, fields=item)
    logged = actions.to_dicts()
    item["frames"][0]["timestamp_seconds"] = 0.0
    item["frames"][2]["path"] = "assets/changed.png"
    item["frames"].append({"timestamp_seconds": 99.0, "path": "assets/late.png"})
    outcome.tags["blocked"] = False
    assert actions.to_dicts() == logged
    assert logged[0]["payload"]["tags"] == {"blocked": True, "halted": True}


def test_a_review_keeps_the_reason_and_the_answer_and_flags_nothing():
    item = fields()
    answer = result(0.9, 0.9, (0.0, 1.0, 0.0, 0.0))
    outcome = helpers.route(item, answer, THRESHOLDS, GATE)
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("hidden", outcome, answer, actions, reviews, fields=item)
    assert len(actions) == 0
    (row,) = reviews.to_dicts()
    assert row["reason"] == "belt lane not fully visible (level 1)"
    assert row["answer"] == answer.to_dict()
    assert row["status"] == "pending"
    assert row["item"]["finding"] == "review"
    assert row["item"]["tags"] is None and row["item"]["interval"] is None
    assert row["item"]["unsampled_source_frames"] == 2


@pytest.mark.parametrize("times", [(9.4, 8.7, 8.0), (8.0, 8.0, 9.4)])
def test_reversed_or_duplicate_times_are_logged_for_review_with_the_bad_source(times):
    source = example("t01")
    item = {
        "frames": [
            {"timestamp_seconds": t, "path": f["path"]}
            for t, f in zip(times, source.fields["frames"][:3], strict=True)
        ]
    }
    actions, reviews = ActionLog(), ReviewQueue()
    outcome = helpers.route(item, None, THRESHOLDS, GATE)
    helpers.log_outcome("bad-times", outcome, None, actions, reviews, fields=item)
    assert len(actions) == 0
    (row,) = reviews.to_dicts()
    assert row["item"]["sampled_frames"] == []
    assert row["item"]["unsampled_source_frames"] is None
    assert row["item"]["source_frames"] == item["frames"]
    assert row["answer"] is None
    assert "strictly increasing" in row["reason"]


def test_fields_that_are_not_a_mapping_can_be_logged_for_review():
    actions, reviews = ActionLog(), ReviewQueue()
    item = ["not", "a", "mapping"]
    outcome = helpers.route(item, result(0.9, 0.9), THRESHOLDS, GATE)
    helpers.log_outcome("bad-fields", outcome, None, actions, reviews, fields=item)
    assert len(actions) == 0
    (row,) = reviews.to_dicts()
    assert row["item"]["source_frames"] is None
    assert row["item"]["sampled_frames"] == []


@pytest.mark.parametrize(
    ("blocked", "halted", "evidence", "flagged", "reason"),
    [
        (0.06, 0.3, (0.0, 0.0, 0.0, 1.0), "clear", None),
        (0.06, 0.95, (0.0, 0.0, 0.0, 1.0), "halt", None),
        (0.95, 0.95, (0.0, 0.0, 1.0, 0.0), "jam", None),
        (0.06, 0.52, (0.0, 0.0, 0.0, 1.0), None, "confidence below the threshold"),
        (0.95, 0.95, (0.0, 1.0, 0.0, 0.0), None, "belt lane not fully visible (level 1)"),
        (0.95, 0.95, (1.0, 0.0, 0.0, 0.0), None, "belt lane not fully visible (level 0)"),
    ],
)
def test_the_demo_routing_helper_flags_or_reviews(blocked, halted, evidence, flagged, reason):
    demo = example("d01")
    actions, reviews = ActionLog(), ReviewQueue()
    answer = result(blocked, halted, evidence)
    helpers.log_demos(demo, answer, THRESHOLDS, GATE, actions, reviews)
    if flagged is None:
        assert len(actions) == 0
        (row,) = reviews.to_dicts()
        assert row["item"]["example"] == "d01"
        assert row["item"]["finding"] == "review"
        assert row["reason"] == reason
    else:
        assert len(reviews) == 0
        (row,) = actions.to_dicts()
        assert row["payload"]["example"] == "d01"
        assert row["payload"]["finding"] == flagged
        assert row["payload"]["unsampled_source_frames"] == 2


def test_the_demo_routing_helper_handles_a_missing_live_answer():
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(example("d01"), None, THRESHOLDS, GATE, actions, reviews)
    assert len(actions) == 0
    (row,) = reviews.to_dicts()
    assert row["reason"] == "missing or malformed answer"


def test_the_demo_routing_helper_validates_the_gate_before_logging():
    actions, reviews = ActionLog(), ReviewQueue()
    with pytest.raises(ValueError, match="confidence gate"):
        helpers.log_demos(example("d01"), result(0.9, 0.9), THRESHOLDS, 1.5, actions, reviews)
    assert len(actions) == 0 and len(reviews) == 0


def test_the_stored_demo_answer_is_reviewed_below_the_frozen_gate():
    stored = stored_results()
    thresholds, gate = frozen_policy(stored, load_labels(RECIPE))
    demo = example("d01")
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(demo, stored["d01"], thresholds, gate, actions, reviews)
    assert len(actions) == 0
    (row,) = reviews.to_dicts()
    assert row["reason"] == "confidence below the threshold"
    assert row["item"]["finding"] == "review"
    assert row["answer"] == stored["d01"].to_dict()


# ------------------------------------------------------------------------------------------------
# Gold labels
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("blocked", "halted", "event"),
    [
        (False, False, "clear"),
        (True, False, "blockage"),
        (False, True, "halt"),
        (True, True, "jam"),
    ],
)
def test_gold_decodes_to_the_event_and_its_expected_finding(blocked, halted, event):
    label = {"blocked": blocked, "halted": halted, "evidence": 3, "event": {"transition": event}}
    before = copy.deepcopy(label)
    assert helpers.decode_gold(label) == (event, None)
    assert helpers.expected_finding(label) == event
    assert label == before


def test_indeterminate_gold_expects_a_review():
    label = {
        "blocked": False,
        "halted": False,
        "evidence": 0,
        "event": {"transition": "indeterminate"},
    }
    assert helpers.decode_gold(label) == ("indeterminate", None)
    assert helpers.expected_finding(label) == "review"


GOOD = {"blocked": True, "halted": False, "evidence": 3, "event": {"transition": "blockage"}}


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "blockage",
        [],
        {},
        {"event": {"transition": "blockage"}},
        {k: v for k, v in GOOD.items() if k != "evidence"},
        {**GOOD, "seconds": 8.7},
        {**GOOD, "blocked": 1},
        {**GOOD, "halted": None},
        {**GOOD, "halted": "false"},
        {**GOOD, "evidence": True},
        {**GOOD, "evidence": 2.0},
        {**GOOD, "evidence": 4},
        {**GOOD, "evidence": -1},
        {**GOOD, "event": "blockage"},
        {**GOOD, "event": {}},
        {**GOOD, "event": {"transition": "blockage", "seconds": 8.7}},
        {**GOOD, "event": {"transition": "blockage", "seconds": None}},
        {**GOOD, "event": {"transition": "uncertain"}},
        {**GOOD, "event": {"transition": "BLOCKAGE"}},
        {**GOOD, "event": {"transition": "stopped"}},
        {**GOOD, "event": {"transition": 1}},
    ],
)
def test_unknown_or_malformed_gold_is_not_silently_normalized(bad):
    before = copy.deepcopy(bad)
    with pytest.raises(ValueError):
        helpers.decode_gold(bad)
    with pytest.raises(ValueError):
        helpers.expected_finding(bad)
    assert bad == before


@pytest.mark.parametrize(
    ("blocked", "halted", "event"),
    [
        (True, False, "halt"),
        (False, True, "blockage"),
        (False, False, "jam"),
        (True, True, "clear"),
        (False, False, "indeterminate"),
    ],
)
@pytest.mark.parametrize("evidence", [2, 3])
def test_readable_gold_must_name_the_event_its_proposition_values_compose(
    blocked, halted, event, evidence
):
    label = {
        "blocked": blocked,
        "halted": halted,
        "evidence": evidence,
        "event": {"transition": event},
    }
    with pytest.raises(ValueError, match="event gold must be"):
        helpers.decode_gold(label)
    with pytest.raises(ValueError):
        helpers.expected_finding(label)


@pytest.mark.parametrize("event", ["clear", "blockage", "halt", "jam"])
@pytest.mark.parametrize("evidence", [0, 1])
def test_unreadable_gold_must_be_indeterminate(event, evidence):
    blocked, halted = next(pair for pair, name in FINDINGS.items() if name == event)
    label = {
        "blocked": blocked,
        "halted": halted,
        "evidence": evidence,
        "event": {"transition": event},
    }
    with pytest.raises(ValueError, match="indeterminate when the belt lane is not fully visible"):
        helpers.decode_gold(label)
    with pytest.raises(ValueError):
        helpers.expected_finding(label)


# ------------------------------------------------------------------------------------------------
# The committed fixtures
# ------------------------------------------------------------------------------------------------


def test_demo_examples_carry_no_labels_and_every_labelled_example_is_scored():
    labels = load_labels(RECIPE)
    for item in examples():
        if item.split == "demo":
            assert item.id not in labels
        else:
            assert item.split in ("validation", "test")
            assert item.id in labels
    assert set(labels) <= {e.id for e in examples()}


def test_every_committed_label_is_consistent():
    labels = load_labels(RECIPE)
    for ident, label in labels.items():
        event, seconds = helpers.decode_gold(label)
        assert seconds is None
        if label["evidence"] >= 2:
            assert event == FINDINGS[(label["blocked"], label["halted"])], ident
        else:
            assert event == "indeterminate", ident
            assert helpers.expected_finding(label) == "review"
    assert labels["t10"]["evidence"] == 1  # the stored answer reads this hidden exit as level 2


@pytest.mark.parametrize("split", ["validation", "test"])
def test_each_split_covers_both_answers_of_each_proposition_and_every_finding(split):
    labels = load_labels(RECIPE)
    rows = [labels[e.id] for e in examples() if e.split == split]
    readable = [label for label in rows if label["evidence"] >= 2]
    for name in ("blocked", "halted"):
        assert {label[name] for label in readable} == {True, False}, name
    assert {(label["blocked"], label["halted"]) for label in readable} == set(FINDINGS)
    assert any(label["event"]["transition"] == "indeterminate" for label in rows)


@pytest.mark.parametrize("split", ["validation", "test"])
def test_flipping_each_propositions_tag_changes_the_finding(split):
    # Each proposition must matter: on the split's accepted rows, forcing one tag the other way
    # while the other stays as it was composes a different finding.
    stored = stored_results()
    thresholds, gate = frozen_policy(stored, load_labels(RECIPE))
    flipped = {"blocked": 0, "halted": 0}
    for item in examples():
        if item.split != split:
            continue
        answer = stored[item.id]
        outcome = helpers.route(item.fields, answer, thresholds, gate)
        if not outcome.accepted:
            continue
        evidence = [answer["evidence"].probabilities[level] for level in range(4)]
        for name in ("blocked", "halted"):
            probabilities = {n: answer[n].noul for n in ("blocked", "halted")}
            probabilities[name] = 0.0 if outcome.tags[name] else 1.0
            # The forced answer is certain, so the lower confidence is still the one that
            # cleared the gate.
            other = helpers.route(
                item.fields, result(**probabilities, evidence=evidence), thresholds, gate
            )
            tags = {**outcome.tags, name: not outcome.tags[name]}
            assert other.accepted and other.tags == tags
            assert other.finding == FINDINGS[(tags["blocked"], tags["halted"])]
            assert other.finding != outcome.finding
            flipped[name] += 1
    assert flipped["blocked"] > 0 and flipped["halted"] > 0


def _lane(path):
    with Image.open(resolve_asset_path(path, root=RECIPE)) as image:
        return image.convert("RGB").crop(LANE).tobytes()


def test_short_halt_rows_stop_only_between_frames_that_are_never_compared():
    rows = [row for row in generator().ROWS if row[2] == "short_halt"]
    assert {row[1] for row in rows} == {"validation", "test", "demo"}
    labels = load_labels(RECIPE)
    for row in rows:
        item = example(row[0])
        source = item.fields["frames"]
        sampled = helpers.sample_frames(item.fields)
        lanes = [_lane(frame["path"]) for frame in source]
        # Source frames 1 and 2 show the parcels in the same place: the belt stood still there,
        # and frame 1 is never sent.
        assert lanes[1] == lanes[2], row[0]
        assert source[1] not in sampled
        # Every sampled frame shows the parcels somewhere new, the last two included.
        assert len({_lane(frame["path"]) for frame in sampled}) == 3, row[0]
        if row[0] in labels:
            assert labels[row[0]]["halted"] is False
            assert labels[row[0]]["event"] == {"transition": "clear"}
    # A real halt, by contrast, shows the same lane in its last two sampled frames.
    halt = helpers.sample_frames(example("t04").fields)
    assert _lane(halt[-2]["path"]) == _lane(halt[-1]["path"])


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    for item in examples():
        if helpers.preflight_reason(item.fields):
            assert item.replay_keys == ()
        else:
            state, questions, assets = helpers.build_request(item.fields, RECIPE)
            assert item.replay_keys == (replay_key(state, questions, assets=assets),)


def test_every_committed_response_replays_for_its_inputs_replay_key():
    raw = json.loads(responses_path(RECIPE).read_text("utf-8"))
    keys = [key for item in examples() for key in item.replay_keys]
    assert len(keys) == len(set(keys)) == 26
    assert set(raw) == set(keys)
    backend = get_backend(fixtures=responses_path(RECIPE))
    for item in examples():
        (key,) = item.replay_keys
        stored = DecisionResult.from_dict(raw[key])
        assert stored.source == "synthetic"
        assert set(stored.answers) == {"blocked", "halted", "evidence"}
        state, questions, assets = helpers.build_request(item.fields, RECIPE)
        assert backend.decide(state, questions, assets=assets).to_dict() == stored.to_dict()


def test_state_and_image_bytes_both_change_replay_identity(tmp_path):
    item = fields()
    state, questions, assets = helpers.build_request(item, RECIPE)
    original = replay_key(state, questions, assets=assets)
    changed_time = copy.deepcopy(item)
    changed_time["frames"][0]["timestamp_seconds"] = 7.9
    state2, questions2, assets2 = helpers.build_request(changed_time, RECIPE)
    assert replay_key(state2, questions2, assets=assets2) != original
    changed_pixels = copy.deepcopy(item)
    with Image.open(resolve_asset_path(item["frames"][0]["path"], root=RECIPE)) as image:
        image.putpixel((0, 0), (1, 2, 3))
        image.save(tmp_path / "frame.png")
    changed_pixels["frames"][0]["path"] = str(tmp_path / "frame.png")
    with pytest.raises(AssetPathError):
        helpers.build_request(changed_pixels, RECIPE)
    contained = tmp_path / "recipe"
    (contained / "assets").mkdir(parents=True)
    for frame in item["frames"]:
        (contained / frame["path"]).write_bytes(
            resolve_asset_path(frame["path"], root=RECIPE).read_bytes()
        )
    (contained / "assets" / "changed.png").write_bytes((tmp_path / "frame.png").read_bytes())
    changed_pixels["frames"][0]["path"] = "assets/changed.png"
    state3, questions3, assets3 = helpers.build_request(changed_pixels, contained)
    assert replay_key(state3, questions3, assets=assets3) != original


def test_no_decoded_image_content_is_shared_between_validation_and_test():
    hashes = {}
    for split in ("validation", "test"):
        hashes[split] = set()
        for item in examples():
            if item.split == split:
                for frame in item.fields["frames"]:
                    with Image.open(resolve_asset_path(frame["path"], root=RECIPE)) as image:
                        assert image.size == (400, 320)
                        hashes[split].add(hashlib.sha256(image.tobytes()).hexdigest())
    assert not hashes["validation"] & hashes["test"]


# ------------------------------------------------------------------------------------------------
# Stored answers against thresholds frozen on validation
# ------------------------------------------------------------------------------------------------


def readable_validation(stored):
    return [
        e
        for e in examples()
        if e.split == "validation"
        and helpers.evidence_level(stored[e.id]) >= helpers.READABLE_LEVEL
    ]


def frozen_policy(stored, labels):
    """The notebook's frozen policy, chosen on validation rows whose lane is readable: each
    proposition's threshold (the highest recall among thresholds at which every yes is right),
    then one confidence gate over the pooled (example, proposition) decisions at which every
    answered decision is right. Returns ``(thresholds, gate)``."""
    validation = readable_validation(stored)
    ids = [e.id for e in validation]
    gold_by_label = {name: [labels[i][name] for i in ids] for name in helpers.PROPOSITIONS}
    noul_by_label = {name: [stored[i][name].noul for i in ids] for name in helpers.PROPOSITIONS}
    thresholds = {
        name: select_threshold(
            gold_by_label[name],
            noul_by_label[name],
            objective="recall_at_precision",
            target=1.0,
        )
        for name in helpers.PROPOSITIONS
    }
    correct, confidence, _keys = pool_label_decisions(
        ids, list(helpers.PROPOSITIONS), gold_by_label, noul_by_label, thresholds
    )
    return thresholds, select_confidence_threshold(correct, confidence, target_accuracy=1.0)


def outcomes_for(split, stored, thresholds, gate):
    return {
        e.id: helpers.route(e.fields, stored[e.id], thresholds, gate)
        for e in examples()
        if e.split == split
    }


def test_the_frozen_policy_is_chosen_on_the_readable_validation_rows():
    stored = stored_results()
    labels = load_labels(RECIPE)
    assert [e.id for e in readable_validation(stored)] == [
        "v01", "v02", "v03", "v04", "v05", "v06", "v08", "v09", "v10", "v12", "v13"
    ]  # fmt: skip
    # The stored rubric levels agree with gold on every validation row.
    for e in examples():
        if e.split == "validation":
            readable = helpers.evidence_level(stored[e.id]) >= 2
            assert readable == (labels[e.id]["evidence"] >= 2), e.id
    thresholds, gate = frozen_policy(stored, labels)
    assert thresholds == {"blocked": 0.64, "halted": 0.72}
    # The gate is the confidence of the blocked threshold itself, |2 * 0.64 - 1|.
    assert gate == noul_confidence([0.64])[0] == pytest.approx(0.28)
    assert helpers.check_gate(gate) == gate


def test_stored_answers_are_not_all_right():
    # A wrong answer anywhere is a weak guard: it would still pass even if the confidence gate
    # caught every mistake. This mirrors the notebook's own selection exactly -- each
    # proposition's threshold chosen on readable validation rows at full precision, then the one
    # shared confidence gate chosen on the pooled (example, proposition) decisions -- and
    # requires `test` sequences whose composed finding is wrong although the lower of their two
    # confidences still clears that frozen gate.
    stored = stored_results()
    labels = load_labels(RECIPE)
    validation = readable_validation(stored)
    ids = [e.id for e in validation]
    gold_by_label = {name: [labels[i][name] for i in ids] for name in helpers.PROPOSITIONS}
    noul_by_label = {name: [stored[i][name].noul for i in ids] for name in helpers.PROPOSITIONS}
    blocked_threshold = select_threshold(
        gold_by_label["blocked"],
        noul_by_label["blocked"],
        objective="recall_at_precision",
        target=1.0,
    )
    halted_threshold = select_threshold(
        gold_by_label["halted"],
        noul_by_label["halted"],
        objective="recall_at_precision",
        target=1.0,
    )
    thresholds = {"blocked": blocked_threshold, "halted": halted_threshold}
    correct, confidence, _keys = pool_label_decisions(
        ids, list(helpers.PROPOSITIONS), gold_by_label, noul_by_label, thresholds
    )
    gate = select_confidence_threshold(correct, confidence, target_accuracy=1.0)
    assert thresholds == {"blocked": 0.64, "halted": 0.72}
    assert gate == pytest.approx(0.28)
    assert (thresholds, gate) == frozen_policy(stored, labels)

    test = [e for e in examples() if e.split == "test"]
    outcomes = {e.id: helpers.route(e.fields, stored[e.id], thresholds, gate) for e in test}
    # A wrong yes at or above the frozen blocked threshold that routing still lets through.
    wrong_yes_at_or_above_the_threshold = [
        e.id
        for e in test
        if stored[e.id]["blocked"].noul >= blocked_threshold
        and not labels[e.id]["blocked"]
        and outcomes[e.id].accepted
    ]
    assert wrong_yes_at_or_above_the_threshold == ["t09"]  # a shadow over the exit
    # Wrong composed findings whose lower confidence is at or above the frozen gate.
    wrong_and_confident = [
        e.id
        for e in test
        if min(noul_confidence([stored[e.id][name].noul for name in helpers.PROPOSITIONS])) >= gate
        and outcomes[e.id].accepted
        and outcomes[e.id].finding != helpers.expected_finding(labels[e.id])
    ]
    assert wrong_and_confident == ["t09", "t10"]  # t10: a hidden exit read as level 2


def test_validation_outcomes_at_the_frozen_policy():
    stored = stored_results()
    labels = load_labels(RECIPE)
    thresholds, gate = frozen_policy(stored, labels)
    outcomes = outcomes_for("validation", stored, thresholds, gate)
    assert {i: o.finding for i, o in outcomes.items() if o.accepted} == {
        "v01": "clear",
        "v02": "jam",
        "v03": "blockage",
        "v04": "halt",
        "v05": "clear",
        "v06": "clear",
        "v08": "halt",
        "v12": "jam",
    }
    assert {i: o.reason for i, o in outcomes.items() if not o.accepted} == {
        "v07": "belt lane not fully visible (level 0)",
        "v09": "confidence below the threshold",
        "v10": "confidence below the threshold",
        "v11": "belt lane not fully visible (level 1)",
        "v13": "confidence below the threshold",  # the lone still parcel: halted p = 0.45
    }
    assert all(o.finding == "review" for o in outcomes.values() if not o.accepted)
    summary = evaluate_outcomes(
        [o.accepted for o in outcomes.values()],
        [o.finding == helpers.expected_finding(labels[i]) for i, o in outcomes.items()],
    )
    assert (summary.n_total, summary.n_answered) == (13, 8)
    assert summary.risk == 0.0  # every accepted validation finding is right


def test_test_outcomes_keep_all_sequence_review_denominators():
    stored = stored_results()
    labels = load_labels(RECIPE)
    thresholds, gate = frozen_policy(stored, labels)
    test = [e for e in examples() if e.split == "test"]
    outcomes = [helpers.route(e.fields, stored[e.id], thresholds, gate) for e in test]
    assert {e.id: o.finding for e, o in zip(test, outcomes, strict=True) if o.accepted} == {
        "t01": "clear",
        "t02": "jam",
        "t03": "blockage",
        "t04": "halt",
        "t07": "halt",
        "t08": "blockage",
        "t09": "blockage",  # gold clear: a shadow over the exit
        "t10": "clear",  # gold indeterminate: a hidden exit read as level 2
        "t11": "clear",
    }
    all_sequences = evaluate_outcomes(
        [o.accepted for o in outcomes],
        [
            o.finding == helpers.expected_finding(labels[e.id])
            for e, o in zip(test, outcomes, strict=True)
        ],
    )
    assert all_sequences.n_total == 12
    assert all_sequences.n_answered == 9
    assert all_sequences.risk == pytest.approx(2 / 9)
    assert [(e.id, o.reason) for e, o in zip(test, outcomes, strict=True) if not o.accepted] == [
        ("t05", "confidence below the threshold"),
        ("t06", "belt lane not fully visible (level 0)"),
        ("t12", "confidence below the threshold"),
    ]
    resolved = [
        i
        for i, e in enumerate(test)
        if labels[e.id]["event"]["transition"] != helpers.INDETERMINATE
    ]
    assert len(test) - len(resolved) == 2  # indeterminate gold stays in the all-sequence score
    metrics = transition_metrics(
        [helpers.decode_gold(labels[test[i].id]) for i in resolved],
        [
            (outcomes[i].finding if outcomes[i].accepted else helpers.UNCERTAIN, None)
            for i in resolved
        ],
        tolerance_seconds=0.7,
        max_sampling_interval_seconds=0.7,
    )
    assert metrics.n_examples == 10
    assert metrics.n_uncertain == 2  # t05 and t12, reviewed below the gate
    assert metrics.exact_correct == 7
    assert metrics.n_timed == 0  # no model or Python timing estimate is claimed


def test_notebook_objectives_are_full_precision_and_target_accuracy():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert 'objective="recall_at_precision"' in source
    assert "target=1.0" in source
    assert "target_accuracy=1.0" in source
    assert "min_coverage" not in source


# ------------------------------------------------------------------------------------------------
# What the shared confidence gate changes, withholds and lets through
# ------------------------------------------------------------------------------------------------


def grid():
    """The 401-point grid of the gate sweep: 0, 1/400, ... 1."""
    return [i / 400 for i in range(401)]


def partner_of(name):
    return "halted" if name == "blocked" else "blocked"


@pytest.mark.parametrize("name", ["blocked", "halted"])
def test_the_sweep_partner_is_readable_and_confident(name):
    thresholds, gate = frozen_policy(stored_results(), load_labels(RECIPE))
    partner = partner_of(name)
    answer = helpers.sweep_answer(name, 0.9)
    assert answer[partner].noul == helpers.PARTNER_NOUL
    assert noul_confidence([helpers.PARTNER_NOUL])[0] == 1.0
    assert noul_confidence([helpers.PARTNER_NOUL])[0] > gate
    assert helpers.evidence_level(answer) == 3
    outcome = helpers.route(fields(), answer, thresholds, gate)
    assert outcome.accepted is True
    assert outcome.tags == {name: True, partner: False}


@pytest.mark.parametrize("name", ["blocked", "halted"])
@pytest.mark.parametrize("gate", [0.96, 1.0])
def test_only_the_swept_answer_can_fail_even_the_highest_gates(name, gate):
    # A validation split with all its yes/no answers right at 0.98/0.02 selects 0.96.
    # Neither endpoint should go to review because of the fixed partner.
    thresholds = {key: 0.98 for key in helpers.PROPOSITIONS}
    sweep = helpers.gate_sweep(fields(), name, thresholds, gate)
    assert sweep.changed == tuple(p for p in grid() if noul_confidence([p])[0] < gate)
    assert 0.0 not in sweep.changed and 1.0 not in sweep.changed


@pytest.mark.parametrize("name", ["blocked", "halted"])
def test_the_validation_gate_sweep_changes_only_hesitant_no_tags(name):
    thresholds, gate = frozen_policy(stored_results(), load_labels(RECIPE))
    item = fields()
    sweep = helpers.gate_sweep(item, name, thresholds, gate)
    assert sweep.name == name and sweep.points == 401
    assert sweep.threshold == thresholds[name] and sweep.gate == gate
    # Every grid point is routed directly with the real routing and a readable partner, once
    # with the gate and once with a gate of 0 (which withholds nothing).
    direct = []
    for probability in grid():
        answer = result(**{name: probability, partner_of(name): helpers.PARTNER_NOUL})
        assert helpers.route(item, answer, thresholds, 0.0).accepted is True
        if not helpers.route(item, answer, thresholds, gate).accepted:
            direct.append(probability)
    assert sweep.changed == tuple(direct)
    # An independent oracle: the gate withholds exactly the points whose Noul confidence is
    # under it, the band between (1 - gate) / 2 and (1 + gate) / 2, edges included.
    assert sweep.changed == tuple(p for p in grid() if noul_confidence([p])[0] < gate)
    assert len(sweep.changed) == 111
    assert min(sweep.changed) == pytest.approx(0.3625)
    assert max(sweep.changed) == pytest.approx(0.6375)
    # All of the gate's work is on the side below the business threshold: it sends a hesitant
    # no to review, and a yes at or above the threshold always clears it.
    assert (sweep.below, sweep.at_or_above) == (111, 0)
    assert all(p < thresholds[name] for p in sweep.changed)
    assert sweep.reasons == frozenset({"confidence below the threshold"})
    assert sweep.ungated == frozenset({"clear"})


def test_a_gate_of_zero_changes_nothing_and_a_sweep_refuses_bad_arguments():
    thresholds, gate = frozen_policy(stored_results(), load_labels(RECIPE))
    item = fields()
    assert helpers.gate_sweep(item, "blocked", thresholds, 0.0).changed == ()
    short = {"frames": item["frames"][:1]}  # an invalid sequence is reviewed with or without
    assert helpers.gate_sweep(short, "halted", thresholds, gate).changed == ()
    for bad in ("evidence", "stopped", None):
        with pytest.raises(ValueError, match="sweep one of"):
            helpers.gate_sweep(item, bad, thresholds, gate)
        with pytest.raises(ValueError, match="sweep one of"):
            helpers.sweep_answer(bad, 0.5)
    for points in (1, 0, -5, 401.0, True, "401", None):
        with pytest.raises(ValueError, match="integer grid"):
            helpers.gate_sweep(item, "blocked", thresholds, gate, points)
    with pytest.raises(ValueError, match="confidence gate"):
        helpers.gate_sweep(item, "blocked", thresholds, float("nan"))
    with pytest.raises(ValueError, match="exactly blocked and halted"):
        helpers.gate_sweep(item, "blocked", {"blocked": 0.5}, gate)


def test_t05_and_t12_are_reviewed_although_their_no_tags_are_right():
    stored = stored_results()
    labels = load_labels(RECIPE)
    thresholds, gate = frozen_policy(stored, labels)
    for ident, name, probability, threshold in (
        ("t05", "halted", 0.52, 0.72),
        ("t12", "blocked", 0.6, 0.64),
    ):
        answer = stored[ident]
        assert answer[name].noul == probability and thresholds[name] == threshold
        assert probability < threshold  # Python's tag is no ...
        assert labels[ident][name] is False  # ... which is the right tag
        assert helpers.evidence_level(answer) == 3  # and the lane is readable
        lower = min(noul_confidence([answer[n].noul for n in helpers.PROPOSITIONS]))
        assert lower == pytest.approx(abs(2 * probability - 1))
        assert lower < gate
        item = example(ident).fields
        ungated = helpers.route(item, answer, thresholds, 0.0)
        assert ungated.accepted is True and ungated.finding == "clear"
        assert ungated.finding == helpers.expected_finding(labels[ident])
        gated = helpers.route(item, answer, thresholds, gate)
        assert (gated.accepted, gated.finding) == (False, "review")
        assert gated.reason == "confidence below the threshold"
    # They are the only readable test rows the gate sends to review.
    reviewed_readable = [
        e.id
        for e in examples()
        if e.split == "test"
        and helpers.evidence_level(stored[e.id]) >= helpers.READABLE_LEVEL
        and not helpers.route(e.fields, stored[e.id], thresholds, gate).accepted
    ]
    assert reviewed_readable == ["t05", "t12"]


def test_the_test_tag_accuracy_per_statement_before_any_gate():
    stored = stored_results()
    labels = load_labels(RECIPE)
    thresholds, _gate = frozen_policy(stored, labels)
    test = [e for e in examples() if e.split == "test"]
    assert len(test) == 12
    wrong = {
        name: [
            e.id
            for e in test
            if helpers.tag(stored[e.id][name].noul, thresholds[name]) != labels[e.id][name]
        ]
        for name in helpers.PROPOSITIONS
    }
    assert wrong == {"blocked": ["t09"], "halted": []}  # 11 of 12 and 12 of 12
    gold_true = {name: sum(labels[e.id][name] for e in test) for name in helpers.PROPOSITIONS}
    assert gold_true == {"blocked": 3, "halted": 3}


def test_t10_and_v11_are_one_steam_scene_read_at_different_rubric_levels():
    rows = {row[0]: row for row in generator().ROWS}
    assert rows["v11"][2] == rows["t10"][2] == "haze"
    stored = stored_results()
    labels = load_labels(RECIPE)
    thresholds, gate = frozen_policy(stored, labels)
    assert labels["v11"] == labels["t10"]
    assert labels["t10"] == {
        "blocked": False,
        "halted": False,
        "evidence": 1,
        "event": {"transition": "indeterminate"},
    }
    assert helpers.expected_finding(labels["t10"]) == "review"
    stored_reads = {
        ident: (
            stored[ident]["blocked"].noul,
            stored[ident]["halted"].noul,
            helpers.evidence_level(stored[ident]),
        )
        for ident in ("v11", "t10")
    }
    assert stored_reads == {"v11": (0.3, 0.4, 1), "t10": (0.12, 0.3, 2)}
    for ident in ("v11", "t10"):
        for name in helpers.PROPOSITIONS:  # both rows' tags are right ...
            assert helpers.tag(stored[ident][name].noul, thresholds[name]) == labels[ident][name]
    v11 = helpers.route(example("v11").fields, stored["v11"], thresholds, gate)
    assert (v11.accepted, v11.finding) == (False, "review")  # ... and v11's rubric read stops it
    assert v11.reason == "belt lane not fully visible (level 1)"
    t10 = helpers.route(example("t10").fields, stored["t10"], thresholds, gate)
    assert (t10.accepted, t10.finding) == (True, "clear")  # t10's misread lets the tags through
    assert t10.finding != helpers.expected_finding(labels["t10"])


def test_pooled_tag_success_does_not_see_visibility_t10_answers_on_v11():
    stored = stored_results()
    labels = load_labels(RECIPE)
    thresholds, gate = frozen_policy(stored, labels)
    before = stored["v11"].to_dict()
    swapped = {**stored, "v11": stored["t10"]}  # a copy: no stored answer changes
    assert stored["v11"].to_dict() == before and stored["v11"] is not swapped["v11"]
    assert helpers.evidence_level(stored["v11"]) == 1
    assert helpers.evidence_level(swapped["v11"]) == 2
    assert (swapped["v11"]["blocked"].noul, swapped["v11"]["halted"].noul) == (0.12, 0.3)

    validation = [e for e in examples() if e.split == "validation"]

    def accepted_and_right(results):
        outcomes = [helpers.route(e.fields, results[e.id], thresholds, gate) for e in validation]
        right = [
            o.finding == helpers.expected_finding(labels[e.id])
            for e, o in zip(validation, outcomes, strict=True)
        ]
        summary = evaluate_outcomes([o.accepted for o in outcomes], right)
        accepted_right = sum(o.accepted and ok for o, ok in zip(outcomes, right, strict=True))
        return summary.n_total, summary.n_answered, accepted_right, summary.accuracy

    # As stored: 8 accepted sequences, all 8 right. With v11 given t10's answers: 9 accepted,
    # 8 right, because v11 is delivered as clear although its gold is indeterminate.
    assert accepted_and_right(stored) == (13, 8, 8, 1.0)
    total, answered, right, accuracy = accepted_and_right(swapped)
    assert (total, answered, right) == (13, 9, 8)
    assert accuracy == pytest.approx(8 / 9)

    # The pooled tag decisions cannot see it: with v11 readable they are 24 decisions, v11's
    # two tags are right, the one wrong decision is the one it always was, and the gate and the
    # thresholds chosen from them do not move.
    readable = readable_validation(swapped)
    ids = [e.id for e in readable]
    assert len(ids) == 12 and "v11" in ids
    gold = {name: [labels[i][name] for i in ids] for name in helpers.PROPOSITIONS}
    noul = {name: [swapped[i][name].noul for i in ids] for name in helpers.PROPOSITIONS}
    correct, confidence, keys = pool_label_decisions(
        ids, list(helpers.PROPOSITIONS), gold, noul, thresholds
    )
    assert len(correct) == 24
    assert all(ok for (ident, _), ok in zip(keys, correct, strict=True) if ident == "v11")
    assert [key for key, ok in zip(keys, correct, strict=True) if not ok] == [("v13", "halted")]
    assert min(c for (ident, _), c in zip(keys, confidence, strict=True) if ident == "v11") >= gate
    new_thresholds, new_gate = frozen_policy(swapped, labels)
    assert new_thresholds == thresholds and new_gate == pytest.approx(gate)

    outcome = helpers.route(example("v11").fields, swapped["v11"], thresholds, gate)
    assert outcome.accepted is True and outcome.finding == "clear"
    assert outcome.tags == {name: labels["v11"][name] for name in helpers.PROPOSITIONS}
    assert helpers.expected_finding(labels["v11"]) == "review"


# ------------------------------------------------------------------------------------------------
# The notebook's own cells
# ------------------------------------------------------------------------------------------------


def notebook_cells():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    return {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if "id" in cell}


def calls(source, dotted):
    return [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == dotted
    ]


def test_the_questions_cell_prose_names_the_positive_statements():
    prose = " ".join(notebook_cells()["questions-md"].split())
    for phrase in (
        "an obstruction distinct from the parcels spans the lane at or near the exit and",
        "prevents passage",
        "every visible parcel stays in the same position over the last two sampled frames",
    ):
        assert phrase in prose, phrase
    for old in ("is not a parcel", "are not in the lane", "none moves"):
        assert old not in prose, old


def test_the_validation_cell_runs_the_shared_gate_sweep_for_each_proposition():
    source = notebook_cells()["python-rule"]
    loops = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.For)
        and any(
            isinstance(inner, ast.Call) and ast.unparse(inner.func) == "helpers.gate_sweep"
            for inner in ast.walk(node)
        )
    ]
    assert [ast.unparse(loop.iter) for loop in loops] == ["helpers.PROPOSITIONS"]
    (call,) = calls(source, "helpers.gate_sweep")
    args = [ast.unparse(arg) for arg in call.args]
    assert args == ["readable[0].fields", "name", "thresholds", "gate"]
    assert call.keywords == []  # the default grid is the 401-point grid


def test_the_bare_test_evidence_levels_carry_the_pipeline_label():
    source = notebook_cells()["evaluation-test"]
    printed = [ast.unparse(call) for call in calls(source, "print")]
    lines = [line for line in printed if "Test evidence levels" in line]
    assert len(lines) == 2
    for line in lines:
        assert "{check}" in line and "N={len(test)}" in line


def test_the_error_cell_gives_v11_the_answers_of_t10_in_a_copy():
    source = notebook_cells()["evaluation-error"]
    tree = ast.parse(source)
    (copy,) = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign) and [ast.unparse(t) for t in node.targets] == ["swapped"]
    ]
    assert ast.unparse(copy.value) == "{**answers, 'v11': test_answers['t10']}"
    targets = [t for node in ast.walk(tree) if isinstance(node, ast.Assign) for t in node.targets]
    assert not [
        t
        for t in targets
        if isinstance(t, ast.Subscript) and ast.unparse(t.value) in {"answers", "test_answers"}
    ]
    ungated = [ast.unparse(call.args[3]) for call in calls(source, "helpers.route")]
    assert "0.0" in ungated  # the rows the gate withholds are shown without it


def run_policy_cells(stored, **overrides):
    """Run the notebook's policy and decision cells on typed answers, without a backend."""
    from collections import Counter

    from jev_cookbook.evaluation import exact_agreement, score_level
    from jev_cookbook.frames import frame_intervals

    labels = load_labels(RECIPE)
    env = {
        "helpers": helpers,
        "examples": examples(),
        "labels": labels,
        "expected": {k: helpers.expected_finding(v) for k, v in labels.items()},
        "session": SimpleNamespace(decide=lambda e: stored[e.id], requests=len(stored)),
        "backend": SimpleNamespace(mode="synthetic"),
        "demo": example("d01"),
        "demo_result": stored["d01"],
        "policy": "",
        "selection": "",
        "check": "",
        "ActionLog": ActionLog,
        "ReviewQueue": ReviewQueue,
        "Counter": Counter,
        "select_threshold": select_threshold,
        "select_confidence_threshold": select_confidence_threshold,
        "pool_label_decisions": pool_label_decisions,
        "evaluate_outcomes": evaluate_outcomes,
        "score_level": score_level,
        "exact_agreement": exact_agreement,
        "transition_metrics": transition_metrics,
        "frame_intervals": frame_intervals,
        "noul_confidence": noul_confidence,
        **overrides,
    }
    cells = notebook_cells()
    for name in ("python-rule", "python-routing", "evaluation-test", "evaluation-error"):
        exec(cells[name], env)
        if name == "python-routing":
            assert [r["item"]["example"] for r in env["reviews"].to_dicts()] == ["d01"]
    return env


@pytest.mark.parametrize("case", ["hidden", "precision", "confidence", "empty_test"])
def test_infeasible_or_empty_gates_keep_the_real_decisions_in_review(case, capsys):
    stored = stored_results()
    hidden = result(0.9, 0.9, (0.0, 1.0, 0.0, 0.0))
    for e in examples():
        if e.split == "validation":
            if case == "hidden":
                stored[e.id] = hidden
            elif case == "precision":
                stored[e.id] = result(0.5, 0.5)  # tied positives and negatives
            elif case == "confidence" and e.id == "v02":
                stored[e.id] = result(0.0, 0.9)  # maximally confident false negative
        if e.split == "test" and case == "empty_test":
            stored[e.id] = hidden
    env = run_policy_cells(stored)
    report = capsys.readouterr().out
    if case == "empty_test":
        assert env["gate"] == pytest.approx(0.28)
    else:
        assert env["gate"] is helpers.NO_GATE
        assert (env["thresholds"] is None) == (case != "confidence")
        assert env["val_metrics"].n_answered == 0
        assert "Gate sweep partner" not in report
        assert "no validated threshold" in report
    assert env["metrics"].n_answered == env["transitions"].n_resolved == 0
    assert "accepted accuracy=undefined" in report
    assert "risk=undefined" in report
    assert "label-only accuracy/answered=undefined" in report
    assert "=nan" not in report.lower()
    assert not env["actions"].to_dicts()
    reviews = env["reviews"].to_dicts()
    assert [r["item"]["example"] for r in reviews] == list(env["test_answers"])
    assert all(r["answer"] for r in reviews)


@pytest.mark.parametrize("selector", ["select_threshold", "select_confidence_threshold"])
def test_invalid_selector_data_still_raises(selector):
    def broken(*args, **kwargs):
        raise ValueError("invalid selector input")

    with pytest.raises(ValueError, match="invalid selector input"):
        run_policy_cells(stored_results(), **{selector: broken})
