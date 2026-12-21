"""Policy, sampling, attempt composition, pixel baseline and replay identity tests."""

import ast
import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from jev_cookbook import (
    AuditedBackend,
    ChoiceAnswer,
    DecisionResult,
    Provenance,
    ReplayBackend,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    select_confidence_threshold,
    transition_metrics,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.frames import frame_intervals, window_timestamps
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import (
    AssetPathError,
    image_request_profile,
    load_frames,
    resolve_asset_path,
)

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
BEST = (110, 30)


def examples():
    return load_inputs(RECIPE)


def by_id(ident):
    return next(e for e in examples() if e.id == ident)


def fields(ident="v01"):
    return copy.deepcopy(by_id(ident).fields)


def answer(choice, probability=0.94):
    return ChoiceAnswer.from_probabilities(
        {o: probability if o == choice else (1 - probability) / 3 for o in helpers.OPTIONS},
        Provenance.synthetic(),
    )


def session():
    return helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)


def frozen_threshold(s, labels):
    validation = [e for e in examples() if e.split == "validation"]
    answers = {e.id: s.decide(e)["phase"] for e in validation}
    named = [e for e in validation if answers[e.id].choice != helpers.UNRECOGNIZED]
    return select_confidence_threshold(
        [answers[e.id].choice == helpers.expected_choice(labels[e.id]) for e in named],
        [answers[e.id].confidence for e in named],
        target_accuracy=1.0,
    )


def generator():
    spec = importlib.util.spec_from_file_location("phase_generator", RECIPE / "build_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_options_and_private_fields_are_not_model_inputs():
    original = fields()
    contaminated = {
        **original,
        "label": "recovery",
        "split": "test",
        "attempt": "TA9",
        "pose": "exec",
    }
    state, questions, assets = helpers.build_request(contaminated, RECIPE)
    assert list(questions["phase"].criteria) == [
        "preparation",
        "execution",
        "recovery",
        "unrecognized",
    ]
    assert state == helpers.build_request(original, RECIPE)[0]
    assert set(state) == {"frames", "task"}
    assert all(f["image"].startswith("image:sha256:") for f in state["frames"])
    assert len(assets) == 4


def test_attempt_ids_never_reach_the_request_state():
    for example in examples():
        if helpers.preflight_reason(example.fields) is None:
            state, _questions, _assets = helpers.build_request(example.fields, RECIPE)
            text = json.dumps(state)
            assert "attempt" not in text and "VA1" not in text and "TA2" not in text


@pytest.mark.parametrize(
    "times",
    [
        (0.5, 0.25, 0, 0.75),
        (0, 0, 0.25, 0.5),
        (0, float("nan"), 0.5, 0.75),
        (0, float("inf"), 0.5, 0.75),
        (-1, 0, 0.25, 0.5),
        (False, 0.25, 0.5, 0.75),
    ],
)
def test_invalid_times_are_rejected_before_any_backend_call(times):
    item = fields()
    for frame, time in zip(item["frames"], times, strict=True):
        frame["timestamp_seconds"] = time
    backend = SimpleNamespace(decide=lambda *a, **k: pytest.fail("must not call inference"))
    s = helpers.Session(backend, RECIPE)
    assert s.decide(SimpleNamespace(fields=item)) is None
    result = helpers.route(item, answer("preparation", 1.0), 0)
    assert not result.accepted and result.interval is None
    assert s.requests == 0


def test_sampling_preserves_original_times_and_endpoints():
    demo = by_id("d01")
    sampled = helpers.sample_frames(demo.fields)
    assert len(demo.fields["frames"]) == 7
    assert [f["timestamp_seconds"] for f in sampled] == [0.0, 0.5, 1.0, 1.5]
    assert sampled == [demo.fields["frames"][i] for i in (0, 2, 4, 6)]
    mutated = copy.deepcopy(demo.fields)
    mutated["frames"][1]["timestamp_seconds"] = 99.0
    with pytest.raises(ValueError, match="strictly increasing"):
        helpers.sample_frames(mutated)


def test_one_frame_and_a_wide_sampled_gap_stop_in_python():
    item = fields()
    item["frames"] = item["frames"][:1]
    assert helpers.preflight_reason(item)
    item = fields()
    item["frames"][-1]["timestamp_seconds"] = 5.0
    assert "gap" in helpers.preflight_reason(item)


def test_the_missing_frame_windows_keep_their_real_times():
    for ident in ("v11", "t11"):
        sampled = helpers.sample_frames(by_id(ident).fields)
        assert [f["timestamp_seconds"] for f in sampled] == [0.0, 0.25, 0.75]


@pytest.mark.parametrize("choice", helpers.PHASES)
def test_gate_is_inclusive_and_low_confidence_never_logs_an_annotation(choice):
    a = answer(choice)
    assert helpers.route(fields(), a, a.confidence).accepted
    outcome = helpers.route(fields(), a, a.confidence + 1e-8)
    assert not outcome.accepted
    assert outcome.reason == "confidence below the threshold"
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("sample", outcome, a, actions, reviews, fields=fields())
    assert len(actions) == 0 and len(reviews) == 1


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -0.1, 1.1, True, "1"])
def test_missing_or_malformed_confidence_cannot_authorize_an_annotation(bad):
    outcome = helpers.route(fields(), SimpleNamespace(choice="execution", confidence=bad), 0)
    assert not outcome.accepted


@pytest.mark.parametrize("choice", ["unrecognized", "indeterminate", "throw", "other"])
def test_the_fallback_and_foreign_options_never_pass(choice):
    assert not helpers.route(fields(), SimpleNamespace(choice=choice, confidence=1), 0).accepted


@pytest.mark.parametrize("threshold", [None, -0.01, 1.01, float("nan"), float("inf"), True])
def test_invalid_threshold_raises(threshold):
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.route(fields(), answer("preparation"), threshold)


def test_accepted_windows_only_write_simulation_records_with_interval_bounds():
    a = answer("preparation")
    outcome = helpers.route(fields(), a, 0.5)
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("sample", outcome, a, actions, reviews, fields=fields())
    entry = actions.to_dicts()[0]
    assert entry["executed"] is False
    assert entry["kind"] == "annotate_phase"
    assert entry["payload"]["phase"] == "preparation"
    assert entry["payload"]["interval"] == [0.0, 0.75]
    assert entry["payload"]["unsampled_source_frames"] == 0
    assert len(reviews) == 0


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    for example in examples():
        if helpers.preflight_reason(example.fields):
            assert example.replay_keys == ()
        else:
            state, questions, assets = helpers.build_request(example.fields, RECIPE)
            assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_state_and_image_bytes_both_change_replay_identity(tmp_path):
    item = fields()
    state, questions, assets = helpers.build_request(item, RECIPE)
    original = replay_key(state, questions, assets=assets)
    changed_time = copy.deepcopy(item)
    changed_time["frames"][0]["timestamp_seconds"] = -0.1
    with pytest.raises(ValueError):
        helpers.build_request(changed_time, RECIPE)  # negative times are refused outright
    changed_time["frames"][0]["timestamp_seconds"] = 0.05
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
        for example in examples():
            if example.split == split:
                for frame in example.fields["frames"]:
                    with Image.open(resolve_asset_path(frame["path"], root=RECIPE)) as image:
                        assert image.size == (400, 320)
                        hashes[split].add(hashlib.sha256(image.tobytes()).hexdigest())
    assert not hashes["validation"] & hashes["test"]


def test_budget_cache_and_failed_attempts_are_enforced():
    backend = get_backend(fixtures=responses_path(RECIPE))
    s = helpers.Session(backend, RECIPE, max_requests=1)
    first, second = examples()[:2]
    assert s.decide(first) is s.decide(first)
    assert s.requests == 1
    with pytest.raises(RuntimeError, match="budget"):
        s.decide(second)
    assert s.requests == 1

    def fail(*args, **kwargs):
        raise ConnectionError("synthetic failure")

    failed = helpers.Session(SimpleNamespace(decide=fail), RECIPE, max_requests=1)
    with pytest.raises(ConnectionError):
        failed.decide(first)
    with pytest.raises(RuntimeError, match="budget"):
        failed.decide(first)
    assert failed.requests == 1


def test_full_run_makes_exactly_the_requests_declared_once_in_the_budget_file():
    declared = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    assert helpers.request_cap() == declared["requests"] == 25
    with pytest.raises(ValueError, match="request budget"):
        helpers.Session(None, RECIPE, max_requests=declared["requests"] + 1)
    backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)), label="main")
    s = helpers.Session(backend, RECIPE)
    assert s.max_requests == declared["requests"]
    for example in examples():
        s.decide(example)
        s.decide(example)
    assert s.requests == declared["requests"]
    assert len(s.cache) == declared["requests"]
    audit = json.loads(backend.audit_json().removeprefix("JEV_REQUEST_AUDIT "))["backends"][0]
    assert audit["decide_calls"] == declared["requests"]
    assert audit["distinct_requests"] == declared["requests"]
    assert audit["profile_totals"] == declared["profile"]


def test_attempt_composition_makes_no_request_of_its_own():
    s = session()
    for example in examples():
        s.decide(example)
    before = s.requests
    labels = load_labels(RECIPE)
    threshold = frozen_threshold(s, labels)
    for attempt, members in helpers.attempts_of(examples()).items():
        windows = [
            (e.fields, helpers.route(e.fields, s.decide(e)["phase"], threshold)) for e in members
        ]
        helpers.compose_attempt(attempt, windows)
    assert s.requests == before


def test_baseline_reads_pixels_only_and_not_labels_names_or_attempts(tmp_path):
    assert helpers.baseline(fields("v01"), BEST, RECIPE) == "preparation"
    assert helpers.baseline(fields("v02"), BEST, RECIPE) == "execution"
    assert helpers.baseline(fields("v03"), BEST, RECIPE) == "recovery"
    item = fields("v01")
    item.update(label="recovery", split="untrusted", attempt="TA2", pose="rec")
    for index, frame in enumerate(item["frames"]):
        target = tmp_path / f"arbitrary-{index}.png"
        target.write_bytes(resolve_asset_path(frame["path"], root=RECIPE).read_bytes())
        frame["path"] = str(target)
    with pytest.raises(AssetPathError):
        helpers.baseline(item, BEST, RECIPE)
    for index, frame in enumerate(item["frames"]):
        frame["path"] = f"arbitrary-{index}.png"
    assert helpers.baseline(item, BEST, tmp_path) == "preparation"


def test_baseline_finds_nothing_when_the_hands_and_ball_are_hidden():
    assert helpers.baseline(fields("v10"), BEST, RECIPE) == helpers.UNRECOGNIZED
    assert helpers.baseline(fields("t10"), BEST, RECIPE) == helpers.UNRECOGNIZED


def test_baseline_is_chosen_on_validation_only():
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    best, scores = helpers.choose_baseline(validation, labels, RECIPE)
    assert best == BEST
    assert [row[1] for row in scores] == [9, 6, 8, 5]


def test_stored_answers_are_not_all_right():
    s = session()
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    val_answers = {e.id: s.decide(e)["phase"] for e in validation}
    named = [e for e in validation if val_answers[e.id].choice != helpers.UNRECOGNIZED]
    threshold = select_confidence_threshold(
        [val_answers[e.id].choice == helpers.expected_choice(labels[e.id]) for e in named],
        [val_answers[e.id].confidence for e in named],
        target_accuracy=1.0,
    )
    assert threshold == pytest.approx(0.6533, abs=1e-4)
    test = [e for e in examples() if e.split == "test"]
    answers = {e.id: s.decide(e)["phase"] for e in test}
    wrong_and_confident = [
        e.id
        for e in test
        if answers[e.id].choice != helpers.expected_choice(labels[e.id])
        and answers[e.id].confidence >= threshold
        and helpers.route(e.fields, answers[e.id], threshold).accepted
    ]
    assert wrong_and_confident == ["t04"]  # the wall sign that reads RECOVERY


def test_composition_sends_the_attempt_with_the_wrong_window_to_review():
    s = session()
    labels = load_labels(RECIPE)
    threshold = frozen_threshold(s, labels)
    test = [e for e in examples() if e.split == "test"]
    composed = {}
    for attempt, members in helpers.attempts_of(test).items():
        windows = [
            (e.fields, helpers.route(e.fields, s.decide(e)["phase"], threshold)) for e in members
        ]
        composed[attempt] = helpers.compose_attempt(attempt, windows)
        assert helpers.gold_attempt_status(members, labels) == helpers.COMPLETE
    assert composed["TA1"].status == helpers.COMPLETE
    assert composed["TA1"].phases == helpers.PHASES
    assert composed["TA2"].status == helpers.REVIEW
    assert composed["TA2"].reason == "phases missing or out of order"
    assert composed["TA2"].phases == ("recovery", "execution", "recovery")
    actions, reviews = ActionLog(), ReviewQueue()
    for result in composed.values():
        helpers.log_attempt(result, actions, reviews)
    assert [row["kind"] for row in actions.to_dicts()] == ["annotate_attempt"]
    assert all(row["executed"] is False for row in actions.to_dicts())
    assert [row["item"]["attempt"] for row in reviews.to_dicts()] == ["TA2"]


def window(start, phase, accepted=True):
    item = {
        "frames": [{"timestamp_seconds": start + t, "path": "assets/x.png"} for t in (0, 0.25, 0.5)]
    }
    outcome = helpers.Outcome(
        phase if accepted else helpers.REVIEW,
        accepted,
        "accepted sampled phase" if accepted else "confidence below the threshold",
        (start, start + 0.5) if accepted else None,
    )
    return item, outcome


def test_compose_attempt_puts_windows_in_time_order_before_checking_phases():
    shuffled = [window(2, "recovery"), window(0, "preparation"), window(1, "execution")]
    result = helpers.compose_attempt("A", shuffled)
    assert result.status == helpers.COMPLETE
    assert result.intervals == ((0, 0.5), (1, 1.5), (2, 2.5))


@pytest.mark.parametrize(
    "windows,reason",
    [
        (
            [window(0, "preparation"), window(1, "execution", False), window(2, "recovery")],
            "a window is in review",
        ),
        ([window(0, "preparation"), window(2, "recovery")], "phases missing or out of order"),
        (
            [window(0, "execution"), window(1, "preparation"), window(2, "recovery")],
            "phases missing or out of order",
        ),
        (
            [window(0, "preparation"), window(0.4, "execution"), window(2, "recovery")],
            "windows overlap in time",
        ),
        (
            [
                window(0, "preparation"),
                window(1, "execution"),
                window(2, "recovery"),
                window(3, "recovery"),
            ],
            "phases missing or out of order",
        ),
    ],
)
def test_compose_attempt_review_cases(windows, reason):
    result = helpers.compose_attempt("A", windows)
    assert result.status == helpers.REVIEW
    assert result.reason == reason


def test_compose_attempt_refuses_a_window_with_bad_times():
    bad, outcome = window(1, "execution")
    bad["frames"][1]["timestamp_seconds"] = bad["frames"][0]["timestamp_seconds"]
    result = helpers.compose_attempt(
        "A", [window(0, "preparation"), (bad, outcome), window(2, "recovery")]
    )
    assert result.status == helpers.REVIEW
    assert result.reason == "a window failed time validation"
    with pytest.raises(ValueError):
        helpers.compose_attempt("A", [])


def test_notebook_objective_is_target_accuracy():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert "target_accuracy=1.0" in source
    assert "min_coverage" not in source


@pytest.mark.parametrize("choice,probability", [("unrecognized", 1.0), ("execution", 0.4)])
def test_routing_demo_helper_handles_a_deferred_live_answer(choice, probability):
    demo = by_id("d01")
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(demo, answer(choice, probability), 0.7, actions, reviews)
    assert len(actions) == 0
    assert len(reviews) == 1
    assert reviews.to_dicts()[0]["item"]["example"] == "d01"


def test_an_accepted_demo_records_how_many_source_frames_went_unsampled():
    demo = by_id("d01")
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(demo, answer("execution", 0.95), 0.7, actions, reviews)
    assert len(reviews) == 0
    (row,) = actions.to_dicts()
    assert row["payload"]["unsampled_source_frames"] == 3  # seven drawings, four sampled


@pytest.mark.parametrize("times", [(0.75, 0.5, 0.25, 0.0), (0.0, 0.0, 0.25, 0.5)])
def test_reversed_or_duplicate_times_go_to_review_before_any_request(times):
    source = by_id("t01")
    item = {
        "frames": [
            {"timestamp_seconds": t, "path": f["path"]}
            for t, f in zip(times, source.fields["frames"], strict=True)
        ]
    }
    assert helpers.preflight_reason(item) is not None
    with pytest.raises(ValueError, match="strictly increasing"):
        helpers.build_request(item, RECIPE)
    actions, reviews = ActionLog(), ReviewQueue()
    outcome = helpers.route(item, None, 0.7)
    helpers.log_outcome("bad-times", outcome, None, actions, reviews, fields=item)
    assert len(actions) == 0
    (row,) = reviews.to_dicts()
    assert row["item"]["sampled_frames"] == []
    assert row["item"]["source_frames"] == item["frames"]
    assert "strictly increasing" in row["reason"]


def test_fields_that_are_not_a_mapping_can_be_logged_for_review():
    actions, reviews = ActionLog(), ReviewQueue()
    outcome = helpers.route(["not", "a", "mapping"], answer("preparation", 0.97), 0.5)
    assert not outcome.accepted
    assert outcome.prediction == helpers.REVIEW
    helpers.log_outcome(
        "bad-fields", outcome, None, actions, reviews, fields=["not", "a", "mapping"]
    )
    (row,) = reviews.to_dicts()
    assert row["item"]["source_frames"] is None


def test_notebook_calls_the_tested_helpers():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    sources = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    calls = {
        ast.unparse(node.func)
        for node in ast.walk(ast.parse(sources))
        if isinstance(node, ast.Call)
    }
    for name in (
        "helpers.log_demos",
        "helpers.log_outcome",
        "helpers.compose_attempt",
        "helpers.log_attempt",
        "helpers.route",
    ):
        assert name in calls, name


@pytest.mark.parametrize("times", [(2, 1, 0), (0, 0, 1)])
def test_load_frames_itself_rejects_reversed_and_duplicate_times(times):
    paths = [frame["path"] for frame in fields()["frames"]][:3]
    with pytest.raises(ValueError, match="strictly increasing"):
        load_frames(list(zip(times, paths, strict=True)), root=RECIPE)


def test_demo_examples_carry_no_labels_and_every_labelled_example_is_scored():
    labels = load_labels(RECIPE)
    for example in examples():
        if example.split == "demo":
            assert example.id not in labels
        else:
            assert example.split in ("validation", "test")
            assert example.id in labels


def test_each_split_has_two_attempts_of_three_windows():
    for split, names in (("validation", {"VA1", "VA2"}), ("test", {"TA1", "TA2"})):
        grouped = helpers.attempts_of([e for e in examples() if e.split == split])
        assert set(grouped) == names
        assert all(len(members) == 3 for members in grouped.values())


def test_every_gold_label_uses_the_current_classification_transition_schema():
    labels = load_labels(RECIPE)
    for example in examples():
        if example.split != "demo":
            decoded = helpers.decode_gold(labels[example.id])
            assert decoded[0] in helpers.GOLD_TO_CHOICE
            assert decoded[1] is None
            assert helpers.expected_choice(labels[example.id]) in helpers.OPTIONS
    assert labels["t07"] == {"transition": "unrecognized"}  # bouncing the ball
    assert labels["t08"] == {"transition": "unrecognized"}  # arms raised, no ball
    assert labels["t09"] == {"transition": "indeterminate"}  # straddles execution and recovery
    assert labels["t10"] == {"transition": "indeterminate"}  # hands and ball hidden
    assert helpers.expected_choice(labels["t09"]) == helpers.UNRECOGNIZED


@pytest.mark.parametrize(
    "bad",
    [
        "preparation",
        {},
        {"transition": ""},
        {"transition": 3},
        {"transition": "throw"},
        {"transition": "uncertain"},
        {"transition": "review"},
        {"transition": "execution", "seconds": None},
        {"transition": "execution", "extra": True},
    ],
)
def test_unknown_or_malformed_gold_is_not_silently_normalized(bad):
    with pytest.raises(ValueError):
        helpers.decode_gold(bad)


def test_shared_image_profile_counts_repeated_identical_samples_and_preflights(monkeypatch):
    item = by_id("t12")
    profiles = []
    monkeypatch.setattr(helpers, "preflight_image_request", profiles.append)
    state, questions, assets = helpers.build_request(item.fields, RECIPE)
    profile = image_request_profile(state, questions, assets)
    assert profiles == [profile]
    assert profile.copies == 4
    assert profile.distinct_assets == 3  # the second frame repeats the first drawing
    assert profile.state_copies == 4
    assert dict(profile.per_question) == {"phase": 0}


def test_the_hard_cases_are_drawn_as_the_generator_says():
    module = generator()
    rows = {row[0]: row for row in module.ROWS}
    assert rows["t09"][3] == module.lift(0.71, 1) + module.rec(0.1, 0.4)
    assert rows["t12"][3][0] == rows["t12"][3][1]  # a repeated frame
    assert rows["t04"][5] == "sign:RECOVERY"
    assert {rows[i][5] for i in ("v10", "t10")} == {"occluded"}
    for ident in ("v10", "t10"):
        assert helpers.baseline_features(by_id(ident).fields, RECIPE) == [(None, None)] * 4


def test_transition_metrics_resolved_subset_keeps_all_window_review_denominators():
    items = examples()
    labels = load_labels(RECIPE)
    s = session()
    threshold = frozen_threshold(s, labels)
    test = [e for e in items if e.split == "test"]
    answers = [s.decide(e)["phase"] for e in test]
    outcomes = [helpers.route(e.fields, a, threshold) for e, a in zip(test, answers, strict=True)]
    all_windows = evaluate_outcomes(
        [o.accepted for o in outcomes],
        [
            a.choice == helpers.expected_choice(labels[e.id])
            for e, a in zip(test, answers, strict=True)
        ],
    )
    resolved = [
        i for i, e in enumerate(test) if helpers.expected_choice(labels[e.id]) in helpers.PHASES
    ]
    result = transition_metrics(
        [helpers.decode_gold(labels[test[i].id]) for i in resolved],
        [(outcomes[i].prediction if outcomes[i].accepted else "uncertain", None) for i in resolved],
        tolerance_seconds=0.25,
        max_sampling_interval_seconds=0.5,
    )
    assert all_windows.n_total == 12
    assert all_windows.n_answered == 7
    assert all_windows.risk == pytest.approx(1 / 7)
    assert len(test) - len(resolved) == 4  # unrecognized and indeterminate gold stay in
    assert result.n_examples == 8
    assert result.n_resolved == 7
    assert result.n_uncertain == 1
    assert result.exact_correct == 6
    assert result.n_timed == 0  # no phase-change time is estimated
    assert [e.id for e, o in zip(test, outcomes, strict=True) if not o.accepted] == [
        "t07",
        "t08",
        "t09",
        "t10",
        "t12",
    ]
    assert [o.reason for o in outcomes if not o.accepted] == [
        "unrecognized movement or no single phase",
        "unrecognized movement or no single phase",
        "confidence below the threshold",
        "unrecognized movement or no single phase",
        "confidence below the threshold",
    ]


def cell_source(cell_id):
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == cell_id)
    return "".join(cell["source"])


def scored_windows():
    return [e for e in examples() if e.split in ("validation", "test")]


def stub_features(states):
    """Hand and ball positions that ``frame_state`` reads back as the given states."""
    positions = {
        "high": (np.array([200.0, 50.0]), np.array([200.0, 52.0])),
        "low": (np.array([200.0, 200.0]), np.array([200.0, 202.0])),
        "free": (np.array([200.0, 50.0]), np.array([300.0, 50.0])),
        "none": (None, None),
    }
    return [positions[state] for state in states]


@pytest.mark.parametrize(
    "states,predicted",
    [
        (("low", "low", "low", "low"), "preparation"),
        (("free", "free", "free", "free"), "recovery"),
        (("low", "low", "high", "free"), "execution"),
        (("low", "high", "high", "high"), "execution"),
        # An initial `high`, and `high` and `free` interleaving, are accepted as execution.
        (("high", "high", "high", "high"), "execution"),
        (("high", "high", "free", "free"), "execution"),
        (("high", "free", "high", "free"), "execution"),
        (("low", "high", "free", "high"), "execution"),
        # Everything else is the fallback.
        (("free", "high", "high", "high"), helpers.UNRECOGNIZED),
        (("low", "free", "high", "high"), helpers.UNRECOGNIZED),
        (("high", "low", "high", "high"), helpers.UNRECOGNIZED),
        (("low", "high", "low", "high"), helpers.UNRECOGNIZED),
        (("high", "none", "high", "high"), helpers.UNRECOGNIZED),
        (("none", "none", "none", "none"), helpers.UNRECOGNIZED),
    ],
)
def test_baseline_rule_is_low_then_high_then_any_high_free_mix(monkeypatch, states, predicted):
    features = stub_features(states)
    assert [helpers.frame_state(h, b, BEST) for h, b in features] == list(states)
    monkeypatch.setattr(helpers, "baseline_features", lambda fields, recipe_dir=None: features)
    assert helpers.baseline(fields("v01"), BEST, RECIPE) == predicted


def pixel_states(ident):
    return [
        helpers.frame_state(hands, ball, BEST)
        for hands, ball in helpers.baseline_features(fields(ident), RECIPE)
    ]


def test_the_baseline_accepts_the_straddle_t09_and_cannot_find_hands_in_the_dim_t05():
    t09 = pixel_states("t09")
    assert t09[0] == "high" and "low" not in t09 and "free" in t09  # initial high, then free
    assert helpers.baseline(fields("t09"), BEST, RECIPE) == "execution"
    assert load_labels(RECIPE)["t09"] == {"transition": "indeterminate"}
    t05 = pixel_states("t05")
    assert "none" in t05
    assert helpers.baseline(fields("t05"), BEST, RECIPE) == helpers.UNRECOGNIZED


def pixel_outcome(example):
    """The pixel rule's window as a routed outcome, as the notebook builds it."""
    prediction = helpers.baseline(example.fields, BEST, RECIPE)
    if prediction == helpers.UNRECOGNIZED:
        return helpers.Outcome(helpers.REVIEW, False, "pixel rule named no single phase", None)
    sampled = helpers.sample_frames(example.fields)
    interval = (sampled[0]["timestamp_seconds"], sampled[-1]["timestamp_seconds"])
    return helpers.Outcome(prediction, True, "accepted pixel phase", interval)


def test_both_systems_recover_ta1_and_send_ta2_to_review_with_distinct_sentinels():
    s = session()
    labels = load_labels(RECIPE)
    threshold = frozen_threshold(s, labels)
    test = [e for e in examples() if e.split == "test"]
    attempts = helpers.attempts_of(test)
    assert helpers.REVIEW not in helpers.PHASES  # the sentinel is never an accepted phase
    systems = {
        "choice": lambda e: helpers.route(e.fields, s.decide(e)["phase"], threshold),
        "pixel": pixel_outcome,
    }
    composed = {}
    for name, outcome_of in systems.items():
        outcomes = {e.id: outcome_of(e) for e in test}
        for outcome in outcomes.values():
            assert outcome.accepted == (outcome.prediction in helpers.PHASES)
            assert outcome.accepted or outcome.prediction == helpers.REVIEW
        composed[name] = {}
        for attempt, members in attempts.items():
            routed = [(e.fields, outcomes[e.id]) for e in members]
            composed[name][attempt] = helpers.compose_attempt(attempt, routed)
    assert len(attempts) == 2 and all(len(members) == 3 for members in attempts.values())
    for name, result in composed.items():
        assert result["TA1"].status == helpers.COMPLETE, name
        assert result["TA1"].phases == helpers.PHASES, name
        assert result["TA2"].status == helpers.REVIEW, name
        wanted = {a: helpers.gold_attempt_status(m, labels) for a, m in attempts.items()}
        assert sum(result[a].status == wanted[a] for a in result) == 1, name  # one recovered
        assert sum(r.status == helpers.REVIEW for r in result.values()) == 1, name  # one review
    # Choice accepts the wrong t04, so all three TA2 windows are accepted phases.
    assert composed["choice"]["TA2"].reason == "phases missing or out of order"
    assert composed["choice"]["TA2"].phases == ("recovery", "execution", "recovery")
    # The pixel rule gets t04 right but defers t05: a review sentinel stands where a phase would.
    assert composed["pixel"]["TA2"].reason == "a window is in review"
    assert composed["pixel"]["TA2"].phases == ("preparation", helpers.REVIEW, "recovery")


def test_at_most_four_frames_are_sampled_and_only_v11_and_t11_send_three():
    counts = {e.id: len(helpers.sample_frames(e.fields)) for e in examples()}
    assert max(counts.values()) == 4
    assert {ident for ident, n in counts.items() if n < 4} == {"v11", "t11"}
    assert len(by_id("d01").fields["frames"]) == 7 and counts["d01"] == 4
    for ident in ("v11", "t11"):
        assert len(by_id(ident).fields["frames"]) == 3 and counts[ident] == 3
        sampled = helpers.sample_frames(by_id(ident).fields)
        assert [f["timestamp_seconds"] for f in sampled] == [0.0, 0.25, 0.75]


def test_absolute_start_of_one_or_two_seconds_predicts_eight_scored_windows():
    labels = load_labels(RECIPE)
    by_start = {}
    for example in scored_windows():
        start = example.fields["frames"][0]["timestamp_seconds"]
        by_start.setdefault(start, []).append(example.id)
    assert set(by_start) == {0.0, 1.0, 2.0}
    golds = {
        start: {helpers.expected_choice(labels[ident]) for ident in ids}
        for start, ids in by_start.items()
    }
    assert sorted(by_start[1.0]) == ["t02", "t05", "v02", "v05"]
    assert golds[1.0] == {"execution"}
    assert sorted(by_start[2.0]) == ["t03", "t06", "v03", "v06"]
    assert golds[2.0] == {"recovery"}
    assert len(by_start[0.0]) == 16 and golds[0.0] == set(helpers.OPTIONS)  # separates nothing
    # The times are kept chronological because composition orders and checks windows by them.
    for members in helpers.attempts_of(scored_windows()).values():
        starts = [e.fields["frames"][0]["timestamp_seconds"] for e in members]
        assert starts == [0.0, 1.0, 2.0]


def test_the_pixel_baseline_ignores_absolute_start_time():
    shifted = fields("v02")
    for frame in shifted["frames"]:
        frame["timestamp_seconds"] -= 1.0
    assert shifted["frames"][0]["timestamp_seconds"] == 0.0
    assert helpers.baseline(shifted, BEST, RECIPE) == helpers.baseline(fields("v02"), BEST, RECIPE)


def test_notebook_prose_states_the_sampling_baseline_and_shortcut_claims():
    policy_line = next(
        line for line in cell_source("setup").splitlines() if line.startswith("policy = ")
    )
    assert "at most 4 sampled frames" in policy_line
    assert "v11 and t11 only 3" in policy_line and "0/0.25/0.75" in policy_line
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    assert all("count=4" not in "".join(c["source"]) for c in notebook["cells"])
    assert "interleav" in cell_source("python-md")
    # The shortcut disclosure names exactly the windows the real rows say it covers.
    named = set(re.findall(r"\b[vt]\d\d\b", cell_source("measured-md")))
    assert named == {
        e.id for e in scored_windows() if e.fields["frames"][0]["timestamp_seconds"] in (1.0, 2.0)
    }


@pytest.mark.parametrize("case", ["conflict", "empty", "below", "replay"])
def test_validation_gate_keeps_test_reviews_separate_and_finishes_audit(case, monkeypatch, capsys):
    """Tied, fully confident mistakes defeat every cutoff. Hard refusals leave no candidates."""
    monkeypatch.chdir(RECIPE)
    items = examples()
    labels = load_labels(RECIPE)
    phase = "unrecognized" if case == "empty" else "execution"
    reply = DecisionResult({"phase": answer(phase, 0.5 if case == "below" else 1.0)}, "synthetic")
    replay = ReplayBackend.from_json(responses_path(RECIPE))
    validation = {key for e in items if e.split == "validation" for key in e.replay_keys}

    def decide(state, questions, *, assets):
        # A valid gate can also refuse every test answer.
        if case == "replay" or (
            case == "below" and replay_key(state, questions, assets=assets) in validation
        ):
            return replay.decide(state, questions, assets=assets)
        return reply

    backend = AuditedBackend(SimpleNamespace(decide=decide, mode="synthetic"), label="main")
    session = helpers.Session(backend, RECIPE)
    demo = next(e for e in items if e.split == "demo")
    scope = {
        "examples": items,
        "labels": labels,
        "expected": {k: helpers.expected_choice(v) for k, v in labels.items()},
        "backend": backend,
        "session": session,
        "demo": demo,
        "demo_result": session.decide(demo),
        "check": "",
        "selection": "",
        "policy": "",
        "helpers": helpers,
        "select_confidence_threshold": select_confidence_threshold,
        "evaluate_outcomes": evaluate_outcomes,
        "transition_metrics": transition_metrics,
        "frame_intervals": frame_intervals,
        "window_timestamps": window_timestamps,
        "ActionLog": ActionLog,
        "ReviewQueue": ReviewQueue,
    }
    cells = {
        c["id"]: "".join(c["source"])
        for c in json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    }
    for name in (
        "python-rule",
        "python-routing",
        "evaluation-test",
        "evaluation-attempts",
        "audit",
    ):
        exec(cells[name], scope)
    output = capsys.readouterr().out
    assert backend.audit_json() in output
    assert session.requests == backend.audit()["distinct_requests"] == helpers.request_cap()
    queued = scope["reviews"].to_dicts()
    if case in ("replay", "below"):
        assert scope["threshold"] == pytest.approx(0.6533, abs=1e-4)
        if case == "replay":
            assert scope["model_metrics"].n_answered == 7
            assert all(row["item"].get("example") != demo.id for row in queued)
            return
        reason = "confidence below the threshold"
    else:
        assert scope["threshold"] is helpers.REVIEW_ALL
        assert len(scope["named"]) == (0 if case == "empty" else 12)
        assert scope["val_metrics"].n_answered == 0
        assert "frozen threshold=none" in output
        assert "Validation accepted accuracy=1 is forced" not in output
        reason = (
            "no validated threshold"
            if case == "conflict"
            else "unrecognized movement or no single phase"
        )
    assert scope["model_metrics"].n_answered == 0
    assert scope["actions"].to_dicts() == []
    assert [r["item"]["attempt"] for r in queued if "attempt" in r["item"]] == ["TA1", "TA2"]
    queued = [r for r in queued if "example" in r["item"]]
    assert [row["item"]["example"] for row in queued] == [e.id for e in items if e.split == "test"]
    assert all(
        row["reason"] == reason and row["answer"] == reply["phase"].to_dict() for row in queued
    )
    assert "accepted accuracy=undefined (denominator 0), risk=undefined (denominator 0)" in output
    assert "label-only accuracy/answered=undefined (denominator 0)" in output

    if case == "conflict":

        def invalid(*args, **kwargs):
            raise ValueError("invalid confidence")

        scope["select_confidence_threshold"] = invalid
        with pytest.raises(ValueError, match="invalid confidence"):
            exec(cells["python-rule"], scope)
