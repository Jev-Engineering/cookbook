"""Policy, sampling, pixel baseline and replay identity tests."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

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
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, load_responses, responses_path
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import (
    AssetPathError,
    image_request_profile,
    load_frames,
    resolve_asset_path,
)

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def examples():
    return load_inputs(RECIPE)


def fields():
    return copy.deepcopy(examples()[0].fields)


def answer(choice, probability=0.94):
    return ChoiceAnswer.from_probabilities(
        {o: probability if o == choice else (1 - probability) / 3 for o in helpers.OPTIONS},
        Provenance.synthetic(),
    )


def test_options_and_private_fields_are_not_model_inputs():
    original = fields()
    contaminated = {**original, "label": "closed", "split": "test", "drawing": "opened"}
    state, questions, assets = helpers.build_request(contaminated, RECIPE)
    assert list(questions["transition"].criteria) == ["opened", "closed", "unchanged", "uncertain"]
    assert state == helpers.build_request(original, RECIPE)[0]
    assert set(state) == {"frames", "task"}
    assert all(f["image"].startswith("image:sha256:") for f in state["frames"])
    assert len(assets) == 3


@pytest.mark.parametrize(
    "times",
    [(2, 1, 0), (0, 0, 1), (0, float("nan"), 1), (0, float("inf"), 1), (-1, 0, 1), (False, 1, 2)],
)
def test_invalid_times_are_rejected_before_any_backend_call(times):
    item = fields()
    for frame, time in zip(item["frames"], times, strict=True):
        frame["timestamp_seconds"] = time
    backend = SimpleNamespace(decide=lambda *a, **k: pytest.fail("must not call inference"))
    session = helpers.Session(backend, RECIPE)
    assert session.decide(SimpleNamespace(fields=item)) is None
    result = helpers.route(item, answer("opened", 1.0), 0)
    assert not result.accepted and result.interval is None
    assert session.requests == 0


def test_sampling_preserves_original_times_and_endpoints():
    demo = next(e for e in examples() if e.id == "d01")
    sampled = helpers.sample_frames(demo.fields)
    assert [f["timestamp_seconds"] for f in sampled] == [8.0, 9.4, 10.8]
    assert sampled == [demo.fields["frames"][i] for i in (0, 2, 4)]
    mutated = copy.deepcopy(demo.fields)
    mutated["frames"][1]["timestamp_seconds"] = 99.0
    with pytest.raises(ValueError, match="strictly increasing"):
        helpers.sample_frames(mutated)


def test_sparse_sampling_and_one_frame_stop_in_python():
    item = fields()
    item["frames"] = item["frames"][:1]
    assert helpers.preflight_reason(item)
    item = fields()
    item["frames"][-1]["timestamp_seconds"] = 40.0
    assert "gap" in helpers.preflight_reason(item)


@pytest.mark.parametrize("choice", ["opened", "closed", "unchanged"])
def test_gate_is_inclusive_and_low_confidence_never_logs_an_observation(choice):
    a = answer(choice)
    assert helpers.route(fields(), a, a.confidence).accepted
    outcome = helpers.route(fields(), a, a.confidence + 1e-8)
    assert not outcome.accepted
    assert outcome.reason == "confidence below the threshold"
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("sample", outcome, a, actions, reviews, fields=fields())
    assert len(actions) == 0 and len(reviews) == 1


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -0.1, 1.1, True, "1"])
def test_missing_or_malformed_confidence_cannot_authorize_an_observation(bad):
    assert not helpers.route(fields(), SimpleNamespace(choice="opened", confidence=bad), 0).accepted


@pytest.mark.parametrize("choice", ["uncertain", "unlock", "other"])
def test_deferral_and_foreign_options_never_pass(choice):
    assert not helpers.route(fields(), SimpleNamespace(choice=choice, confidence=1), 0).accepted


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf"), True, None])
def test_invalid_threshold_raises(threshold):
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.route(fields(), answer("opened"), threshold)


def test_accepted_events_only_write_simulation_records_with_interval_bounds():
    a = answer("opened")
    outcome = helpers.route(fields(), a, 0.5)
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("sample", outcome, a, actions, reviews, fields=fields())
    entry = actions.to_dicts()[0]
    assert entry["executed"] is False
    assert entry["kind"] == "record_observation"
    assert entry["payload"]["interval"] == [8.0, 9.4]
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
    changed_time["frames"][0]["timestamp_seconds"] = 7.9
    state2, questions2, assets2 = helpers.build_request(changed_time, RECIPE)
    assert replay_key(state2, questions2, assets=assets2) != original
    changed_pixels = copy.deepcopy(item)
    with Image.open(resolve_asset_path(item["frames"][0]["path"], root=RECIPE)) as image:
        image.putpixel((0, 0), (1, 2, 3))
        image.save(tmp_path / "frame.png")
    changed_pixels["frames"][0]["path"] = str(tmp_path / "frame.png")
    # Retain the former external absolute-path case, strengthening its expectation:
    # accepting a fixture-derived absolute path contradicted the public containment contract.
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


def test_full_run_makes_exactly_the_requests_declared_once_in_the_budget_file():
    declared = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    assert helpers.request_cap() == declared["requests"]
    with pytest.raises(ValueError, match="request budget"):
        helpers.Session(None, RECIPE, max_requests=declared["requests"] + 1)
    backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)), label="main")
    session = helpers.Session(backend, RECIPE)
    assert session.max_requests == declared["requests"]
    for example in examples():
        session.decide(example)
        session.decide(example)
    assert session.requests == declared["requests"]
    assert len(session.cache) == declared["requests"]
    audit = json.loads(backend.audit_json().removeprefix("JEV_REQUEST_AUDIT "))["backends"][0]
    assert audit["decide_calls"] == declared["requests"]
    assert audit["distinct_requests"] == declared["requests"]
    assert audit["profile_totals"] == declared["profile"]


def test_baseline_reacts_to_door_pixels_and_does_not_read_labels_or_names(tmp_path):
    first, second = examples()[:2]
    assert helpers.baseline(first.fields, (0.12, 25), RECIPE) == "opened"
    assert helpers.baseline(second.fields, (0.12, 25), RECIPE) == "closed"
    item = fields()
    item.update(label="closed", split="untrusted", drawing="occluded")
    for index, frame in enumerate(item["frames"]):
        target = tmp_path / f"arbitrary-{index}.png"
        target.write_bytes(resolve_asset_path(frame["path"], root=RECIPE).read_bytes())
        frame["path"] = str(target)
    # Preserve the external absolute-path case as a required rejection. Names/labels remain
    # irrelevant when the same generated bytes are legitimately contained in the test root.
    with pytest.raises(AssetPathError):
        helpers.baseline(item, (0.12, 25), RECIPE)
    for index, frame in enumerate(item["frames"]):
        frame["path"] = f"arbitrary-{index}.png"
    assert helpers.baseline(item, (0.12, 25), tmp_path) == "opened"
    for frame in item["frames"]:
        frame["path"] = item["frames"][0]["path"]
    assert helpers.baseline(item, (0.12, 25), tmp_path) == "unchanged"


def test_stored_answers_are_not_all_right():
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    val_answers = {e.id: session.decide(e)["transition"] for e in validation}
    named = [e for e in validation if val_answers[e.id].choice != "uncertain"]
    threshold = select_confidence_threshold(
        [val_answers[e.id].choice == helpers.expected_choice(labels[e.id]) for e in named],
        [val_answers[e.id].confidence for e in named],
        target_accuracy=1.0,
    )
    test = [e for e in examples() if e.split == "test"]
    test_answers = {e.id: session.decide(e)["transition"] for e in test}
    wrong_and_confident = [
        e.id
        for e in test
        if test_answers[e.id].choice != helpers.expected_choice(labels[e.id])
        and test_answers[e.id].confidence >= threshold
        and helpers.route(e.fields, test_answers[e.id], threshold).accepted
    ]
    assert wrong_and_confident == ["t10"]


@pytest.mark.parametrize("validation", ["uncertain", "tied", "replay"])
def test_review_all_keeps_the_demo_separate_and_finishes_the_audit(validation, monkeypatch, capsys):
    """Exercise the notebook with no candidates, no feasible cutoff or no test acceptances."""
    monkeypatch.chdir(RECIPE)
    records = load_responses(RECIPE)

    def result(choice, probability):
        return DecisionResult({"transition": answer(choice, probability)}, "synthetic")

    # Tied confidence 1.0 keeps mistakes even at the highest possible cutoff.
    # With a valid replay cutoff, give the demo and test weak answers instead.
    reply = result("unchanged", 0.4 if validation == "replay" else 1.0)
    for e in examples():
        if e.split == "validation" and validation == "replay":
            continue
        uncertain = e.split == "validation" and validation == "uncertain"
        (key,) = e.replay_keys
        records[key] = (result("uncertain", 1.0) if uncertain else reply).to_dict()
    monkeypatch.setattr("jev_cookbook.get_backend", lambda **_: ReplayBackend(records))
    monkeypatch.setattr("jev_cookbook.style.apply_style", lambda: None)
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"]}
    scope = {}
    for cell in ("setup", "state", "answer", "python-rule", "python-routing"):
        exec(cells[cell], scope)
    assert [row["item"]["example"] for row in scope["reviews"].to_dicts()] == ["d01"]
    for cell in ("evaluation-test", "evaluation-error", "audit"):
        exec(cells[cell], scope)

    output = capsys.readouterr().out
    if validation == "replay":
        assert "frozen threshold=0.7333" in output
        reason = "confidence below the threshold"
    else:
        assert len(scope["named"]) == (0 if validation == "uncertain" else 12)
        assert scope["threshold"] is scope["helpers"].REVIEW_ALL
        assert scope["val_metrics"].n_answered == 0
        assert "frozen threshold=none" in output
        assert "Validation accepted accuracy=1 is forced" not in output
        reason = "no validated threshold"
    assert scope["model_metrics"].coverage == 0
    assert scope["baseline_metrics"].n_answered == 12
    assert scope["actions"].to_dicts() == []
    queued = scope["reviews"].to_dicts()
    assert [row["item"]["example"] for row in queued] == [
        e.id for e in examples() if e.split == "test"
    ]
    assert all(
        row["reason"] == reason and row["answer"] == reply["transition"].to_dict() for row in queued
    )
    assert "Pending reviews from test N=12: 12" in output
    assert "accepted accuracy=undefined (denominator 0), risk=undefined (denominator 0)" in output
    assert "label-only accuracy/answered=undefined (denominator 0)" in output
    assert scope["backend"].audit_json() in output
    assert (
        scope["session"].requests
        == scope["backend"].audit()["distinct_requests"]
        == helpers.request_cap()
    )


def test_notebook_objective_is_target_accuracy():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert "target_accuracy=1.0" in source
    assert "min_coverage" not in source


@pytest.mark.parametrize("choice,probability", [("uncertain", 1.0), ("unchanged", 0.4)])
def test_routing_demo_helper_handles_a_deferred_live_answer(choice, probability):
    demo = next(e for e in examples() if e.id == "d01")
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(demo, answer(choice, probability), 0.7, actions, reviews)
    assert len(actions) == 0
    assert len(reviews) == 1
    assert reviews.to_dicts()[0]["item"]["example"] == "d01"


def test_an_accepted_demo_records_how_many_source_frames_went_unsampled():
    demo = next(e for e in examples() if e.id == "d01")
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(demo, answer("unchanged", 0.95), 0.7, actions, reviews)
    assert len(reviews) == 0
    (row,) = actions.to_dicts()
    payload = row["payload"] if "payload" in row else row
    assert payload["unsampled_source_frames"] == 2  # five drawings, three sampled


@pytest.mark.parametrize("times", [(9.4, 8.7, 8.0), (8.0, 8.0, 9.4)])
def test_reversed_or_duplicate_times_go_to_review_before_any_request(times):
    source = next(e for e in examples() if e.id == "t01")
    fields = {
        "frames": [
            {"timestamp_seconds": t, "path": f["path"]}
            for t, f in zip(times, source.fields["frames"], strict=True)
        ]
    }
    assert helpers.preflight_reason(fields) is not None
    with pytest.raises(ValueError, match="strictly increasing"):
        helpers.build_request(fields, RECIPE)
    actions, reviews = ActionLog(), ReviewQueue()
    outcome = helpers.route(fields, None, 0.7)
    helpers.log_outcome("bad-times", outcome, None, actions, reviews, fields=fields)
    assert len(actions) == 0
    (row,) = reviews.to_dicts()
    assert row["item"]["sampled_frames"] == []
    assert row["item"]["source_frames"] == fields["frames"]
    assert "strictly increasing" in row["reason"]


def test_fields_that_are_not_a_mapping_can_be_logged_for_review():
    actions, reviews = ActionLog(), ReviewQueue()
    outcome = helpers.route(["not", "a", "mapping"], None, 0.7)
    helpers.log_outcome(
        "bad-fields", outcome, None, actions, reviews, fields=["not", "a", "mapping"]
    )
    (row,) = reviews.to_dicts()
    assert row["item"]["source_frames"] is None


def test_notebook_calls_the_tested_demo_helper():
    import ast

    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-routing")
    tree = ast.parse("".join(cell["source"]))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert any(
        ast.unparse(node.func) == "helpers.log_demos"
        and [ast.unparse(arg) for arg in node.args]
        == ["demo", "demo_result['transition']", "threshold", "actions", "reviews"]
        for node in calls
    )


@pytest.mark.parametrize("times", [(2, 1, 0), (0, 0, 1)])
def test_load_frames_itself_rejects_reversed_and_duplicate_times(times):
    # Tests the decoding entry point required by the ordered-frame recipe contract, rather than only recipe preflight.
    paths = [frame["path"] for frame in fields()["frames"]]
    with pytest.raises(ValueError, match="strictly increasing"):
        load_frames(list(zip(times, paths, strict=True)), root=RECIPE)


def test_a_change_only_at_the_last_sampled_frame_is_a_scored_test_example():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "door_last_frame_generator", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    row = next(row for row in module.ROWS if row[0] == "t09")
    assert row[:5] == ("t09", "test", (0, 0, 1), "clear", "opened")
    example = next(e for e in examples() if e.id == "t09")
    assert example.split == "test"
    assert load_labels(RECIPE)["t09"] == {"transition": "opened"}
    assert [f["timestamp_seconds"] for f in helpers.sample_frames(example.fields)] == [
        8.0,
        8.7,
        9.4,
    ]
    assert helpers.baseline(example.fields, (0.12, 25), RECIPE) == "opened"
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)
    result = session.decide(example)
    assert result["transition"].choice == "unchanged"  # the stored answer misses the last frame
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    val_answers = {e.id: session.decide(e)["transition"] for e in validation}
    named = [e for e in validation if val_answers[e.id].choice != "uncertain"]
    threshold = select_confidence_threshold(
        [val_answers[e.id].choice == helpers.expected_choice(labels[e.id]) for e in named],
        [val_answers[e.id].confidence for e in named],
        target_accuracy=1.0,
    )
    assert result["transition"].confidence < threshold
    assert not helpers.route(example.fields, result["transition"], threshold).accepted


def test_demo_examples_carry_no_labels_and_every_labelled_example_is_scored():
    labels = load_labels(RECIPE)
    for example in examples():
        if example.split == "demo":
            assert example.id not in labels
        else:
            assert example.split in ("validation", "test")
            assert example.id in labels


def test_fields_that_are_not_a_mapping_go_to_review_instead_of_crashing():
    answer = ChoiceAnswer.from_probabilities(
        {"opened": 0.97, "closed": 0.01, "unchanged": 0.01, "uncertain": 0.01},
        Provenance.synthetic(),
    )
    outcome = helpers.route(["not", "a", "mapping"], answer, 0.5)
    assert not outcome.accepted
    assert outcome.prediction == helpers.REVIEW


def test_every_gold_label_uses_the_current_classification_transition_schema():
    labels = load_labels(RECIPE)
    for example in examples():
        if example.split != "demo":
            decoded = helpers.decode_gold(labels[example.id])
            assert decoded[0] in helpers.GOLD_TO_CHOICE
            assert decoded[0] != "uncertain"  # the shared format refuses the review label as gold
            assert decoded[1] is None
            assert helpers.expected_choice(labels[example.id]) in helpers.OPTIONS
    assert labels["t03"] == {"transition": "unchanged"}
    assert labels["t06"] == {"transition": "indeterminate"}  # occluded
    assert labels["t08"] == {"transition": "indeterminate"}  # only a hinge-side strip in view
    assert labels["t09"] == {"transition": "opened"}  # changes only at the last sampled frame
    assert helpers.expected_choice(labels["t06"]) == "uncertain"


@pytest.mark.parametrize(
    "bad",
    [
        "opened",
        {},
        {"transition": ""},
        {"transition": 3},
        {"transition": "unlock"},
        {"transition": "uncertain"},
        {"transition": "opened", "seconds": None},
        {"transition": "opened", "extra": True},
    ],
)
def test_unknown_or_malformed_gold_is_not_silently_normalized(bad):
    with pytest.raises(ValueError):
        helpers.decode_gold(bad)


def test_shared_image_profile_counts_repeated_identical_samples_and_preflights(monkeypatch):
    demo = next(e for e in examples() if e.id == "d01")
    profiles = []
    monkeypatch.setattr(helpers, "preflight_image_request", profiles.append)
    state, questions, assets = helpers.build_request(demo.fields, RECIPE)
    profile = image_request_profile(state, questions, assets)
    assert profiles == [profile]
    assert profile.copies == 3
    assert profile.distinct_assets == 1  # same shut panel repeated in the selected observations
    assert profile.expanded_bytes == profile.distinct_bytes * 3
    assert profile.state_copies == 3
    assert dict(profile.per_question) == {"transition": 0}
    assert [frame["frame_index"] for frame in state["frames"]] == [0, 2, 4]


def test_partly_visible_doors_hide_the_state_change_their_gold_calls_indeterminate():
    labels = load_labels(RECIPE)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "door_partial_generator", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for row in [row for row in module.ROWS if row[3] == "partial"]:
        assert labels[row[0]] == {"transition": "indeterminate"}
        assert len(set(row[2])) > 1  # the panel does move behind the cabinet
        example = next(e for e in examples() if e.id == row[0])
        pixels = set()
        for frame in example.fields["frames"]:
            with Image.open(resolve_asset_path(frame["path"], root=RECIPE)) as image:
                pixels.add(image.convert("RGB").tobytes())
        assert len(pixels) == 1


def test_transition_metrics_resolved_subset_keeps_all_sequence_review_denominators():
    from jev_cookbook.evaluation import evaluate_outcomes, transition_metrics

    # A policy test, not a notebook executor: freeze only on validation, then derive the
    # route flags and label-only transition pairs from the same held-out fixture answers.
    items = examples()
    labels = load_labels(RECIPE)
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)
    validation = [e for e in items if e.split == "validation"]
    val = {e.id: session.decide(e)["transition"] for e in validation}
    named = [e for e in validation if val[e.id].choice != "uncertain"]
    threshold = select_confidence_threshold(
        [val[e.id].choice == helpers.expected_choice(labels[e.id]) for e in named],
        [val[e.id].confidence for e in named],
        target_accuracy=1.0,
    )
    test = [e for e in items if e.split == "test"]
    answers = [session.decide(e)["transition"] for e in test]
    outcomes = [helpers.route(e.fields, a, threshold) for e, a in zip(test, answers, strict=True)]
    all_sequences = evaluate_outcomes(
        [o.accepted for o in outcomes],
        [
            a.choice == helpers.expected_choice(labels[e.id])
            for e, a in zip(test, answers, strict=True)
        ],
    )
    resolved = [
        i for i, e in enumerate(test) if labels[e.id]["transition"] != helpers.INDETERMINATE
    ]
    result = transition_metrics(
        [helpers.decode_gold(labels[test[i].id]) for i in resolved],
        [(outcomes[i].prediction if outcomes[i].accepted else "uncertain", None) for i in resolved],
        tolerance_seconds=0.7,
        max_sampling_interval_seconds=0.7,
    )
    assert all_sequences.n_total == 12
    assert all_sequences.n_answered == 7
    assert all_sequences.risk == pytest.approx(1 / 7)
    assert len(test) - len(resolved) == 3  # indeterminate gold stays in the all-sequence score
    assert result.n_examples == 9
    assert result.n_resolved == 7
    assert result.n_uncertain == 2
    assert result.exact_correct == 6
    assert result.exact_accuracy_all == 6 / 9
    assert not result.tolerance_below_sampling_interval
    assert result.n_timed == 0  # no model or Python timing estimate is claimed
    assert [e.id for e, o in zip(test, outcomes, strict=True) if not o.accepted] == [
        "t06",
        "t07",
        "t08",
        "t09",
        "t12",
    ]
    assert [o.reason for o in outcomes if not o.accepted] == [
        "no determinate transition",
        "no determinate transition",
        "confidence below the threshold",
        "confidence below the threshold",  # t09: a missed last-frame opening, held for review
        "confidence below the threshold",
    ]
