"""Policy, sampling, sequence reading, pixel baseline and replay identity tests."""

import ast
import copy
import hashlib
import importlib.util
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
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    select_confidence_threshold,
    transition_metrics,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.frames import frame_intervals
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import AssetPathError, load_frames, resolve_asset_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def examples():
    return load_inputs(RECIPE)


def example(ident):
    return next(e for e in examples() if e.id == ident)


def fields():
    return copy.deepcopy(example("v01").fields)


def answer(choice, probability=0.94):
    others = (1 - probability) / (len(helpers.OPTIONS) - 1)
    return ChoiceAnswer.from_probabilities(
        {o: probability if o == choice else others for o in helpers.OPTIONS},
        Provenance.synthetic(),
    )


def answers(*choices, probability=0.94):
    return [answer(choice, probability) for choice in choices]


def builder():
    spec = importlib.util.spec_from_file_location(
        "arch_fixture_builder", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_options_and_private_fields_are_not_model_inputs():
    original = fields()
    contaminated = {**original, "label": "cap", "split": "test", "drawing": "bridge"}
    state, questions, assets = helpers.build_request(contaminated, RECIPE)
    assert list(questions) == ["frame_0", "frame_1", "frame_2"]
    for question in questions.values():
        assert list(question.criteria) == list(helpers.OPTIONS)
    assert state == helpers.build_request(original, RECIPE)[0]
    assert set(state) == {"frames", "task"}
    assert all(f["image"].startswith("image:sha256:") for f in state["frames"])
    assert len(assets) == 3


@pytest.mark.parametrize(
    "times",
    [
        (60, 30, 0),
        (0, 0, 30),
        (0, float("nan"), 30),
        (0, float("inf"), 30),
        (-1, 0, 30),
        (False, 1, 2),
    ],
)
def test_invalid_times_are_rejected_before_any_backend_call(times):
    item = fields()
    for frame, time in zip(item["frames"], times, strict=True):
        frame["timestamp_seconds"] = time
    backend = SimpleNamespace(decide=lambda *a, **k: pytest.fail("must not call inference"))
    session = helpers.Session(backend, RECIPE)
    assert session.decide(SimpleNamespace(fields=item)) is None
    result = helpers.route(item, answers("base", "posts", "bridge", probability=1.0), 0)
    assert not result.accepted and result.interval is None
    assert session.requests == 0


def test_sampling_preserves_original_times_and_endpoints():
    demo = example("d01")
    sampled = helpers.sample_frames(demo.fields)
    assert [f["timestamp_seconds"] for f in sampled] == [600.0, 660.0, 720.0]
    assert sampled == [demo.fields["frames"][i] for i in (0, 2, 4)]
    mutated = copy.deepcopy(demo.fields)
    mutated["frames"][1]["timestamp_seconds"] = 900.0
    with pytest.raises(ValueError, match="strictly increasing"):
        helpers.sample_frames(mutated)


def test_a_sequence_that_stops_early_or_leaves_a_long_gap_stops_in_python():
    item = fields()
    item["frames"] = item["frames"][:1]
    assert helpers.preflight_reason(item)
    item = fields()
    item["frames"][-1]["timestamp_seconds"] = 600.0 + 30 + helpers.MAX_GAP_SECONDS + 1
    assert "gap" in helpers.preflight_reason(item)


@pytest.mark.parametrize(
    "choices,expected",
    [
        (("base", "posts", "bridge"), "bridge"),
        (("base", "base", "base"), "base"),
        (("base", "bridge", "cap"), "cap"),  # a stage installed between captures is skipped
        (("bridge", "posts", "posts"), helpers.INCONSISTENT),
        (("posts", "cap", "bridge"), helpers.INCONSISTENT),
        (("posts", "bridge", "unknown"), helpers.UNKNOWN),
        (("posts", "uncertain", "cap"), helpers.INDETERMINATE),
        (("unknown", "uncertain", "base"), helpers.INDETERMINATE),
        (("cap", "posts", "unknown"), helpers.UNKNOWN),
    ],
)
def test_python_reads_the_stage_sequence(choices, expected):
    assert helpers.read_stages(choices) == expected
    assert helpers.reading(answers(*choices)) == expected


@pytest.mark.parametrize("bad", [(), ("base", "lid"), ("base", None)])
def test_foreign_or_empty_stage_lists_are_refused(bad):
    with pytest.raises(ValueError, match="predefined"):
        helpers.read_stages(bad)


@pytest.mark.parametrize("final", ["base", "posts", "bridge", "cap"])
def test_gate_is_inclusive_and_low_confidence_never_logs_a_stage(final):
    sequence = [answer("base", 0.95), answer("base", 0.80), answer(final, 0.90)]
    lowest = helpers.sequence_confidence(sequence)
    assert lowest == sequence[1].confidence
    assert helpers.route(fields(), sequence, lowest).accepted
    outcome = helpers.route(fields(), sequence, lowest + 1e-8)
    assert not outcome.accepted
    assert outcome.reason == "confidence below the threshold"
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("sample", outcome, sequence, actions, reviews, fields=fields())
    assert len(actions) == 0 and len(reviews) == 1


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -0.1, 1.1, True, "1"])
def test_missing_or_malformed_confidence_cannot_authorize_a_stage(bad):
    sequence = [SimpleNamespace(choice=c, confidence=1.0) for c in ("base", "posts")]
    sequence.append(SimpleNamespace(choice="bridge", confidence=bad))
    assert not helpers.route(fields(), sequence, 0).accepted


@pytest.mark.parametrize(
    "choices,reason",
    [
        (("posts", "bridge", "unknown"), "a sampled frame matches no predefined stage"),
        (("posts", "uncertain", "bridge"), "a sampled frame shows no stage clearly"),
        (("bridge", "posts", "cap"), "the sampled stages go backwards"),
    ],
)
def test_unknown_unclear_and_backward_readings_always_go_to_review(choices, reason):
    outcome = helpers.route(fields(), answers(*choices, probability=1.0), 0)
    assert not outcome.accepted
    assert outcome.prediction == helpers.REVIEW
    assert outcome.reason == reason


@pytest.mark.parametrize("bad", [None, [], "base", ["base", "posts"], ["lid", "base", "posts"]])
def test_incomplete_or_foreign_answers_never_pass(bad):
    if isinstance(bad, list):
        bad = [SimpleNamespace(choice=c, confidence=1) for c in bad]
    outcome = helpers.route(fields(), bad, 0)
    assert not outcome.accepted
    assert outcome.reason == "no complete stage reading"


@pytest.mark.parametrize("threshold", [None, -0.01, 1.01, float("nan"), float("inf"), True])
def test_invalid_threshold_raises(threshold):
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.route(fields(), answers("base", "posts", "bridge"), threshold)


def test_accepted_readings_only_write_simulation_records_with_window_bounds():
    sequence = answers("base", "posts", "bridge")
    outcome = helpers.route(fields(), sequence, 0.5)
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("sample", outcome, sequence, actions, reviews, fields=fields())
    entry = actions.to_dicts()[0]
    assert entry["executed"] is False
    assert entry["kind"] == "record_stage"
    assert entry["payload"]["stage"] == "bridge"
    assert entry["payload"]["interval"] == [600.0, 660.0]
    assert set(entry["answer"]) == {"frame_0", "frame_1", "frame_2"}
    assert len(reviews) == 0


def test_every_replay_key_in_the_fixtures_matches_the_current_questions():
    for item in examples():
        if helpers.preflight_reason(item.fields):
            assert item.replay_keys == ()
        else:
            state, questions, assets = helpers.build_request(item.fields, RECIPE)
            assert item.replay_keys == (replay_key(state, questions, assets=assets),)


def test_state_and_image_bytes_both_change_replay_identity(tmp_path):
    item = fields()
    state, questions, assets = helpers.build_request(item, RECIPE)
    original = replay_key(state, questions, assets=assets)
    changed_time = copy.deepcopy(item)
    changed_time["frames"][0]["timestamp_seconds"] = 599.0
    state2, questions2, assets2 = helpers.build_request(changed_time, RECIPE)
    assert replay_key(state2, questions2, assets=assets2) != original
    with Image.open(resolve_asset_path(item["frames"][0]["path"], root=RECIPE)) as image:
        image.putpixel((0, 0), (1, 2, 3))
        image.save(tmp_path / "frame.png")
    outside = copy.deepcopy(item)
    outside["frames"][0]["path"] = str(tmp_path / "frame.png")
    with pytest.raises(AssetPathError):
        helpers.build_request(outside, RECIPE)
    contained = tmp_path / "recipe"
    (contained / "assets").mkdir(parents=True)
    for frame in item["frames"]:
        (contained / frame["path"]).write_bytes(
            resolve_asset_path(frame["path"], root=RECIPE).read_bytes()
        )
    (contained / "assets" / "changed.png").write_bytes((tmp_path / "frame.png").read_bytes())
    changed_pixels = copy.deepcopy(item)
    changed_pixels["frames"][0]["path"] = "assets/changed.png"
    state3, questions3, assets3 = helpers.build_request(changed_pixels, contained)
    assert replay_key(state3, questions3, assets=assets3) != original


def test_no_decoded_image_content_is_shared_between_validation_and_test():
    hashes = {"validation": set(), "test": set()}
    for item in examples():
        if item.split in hashes:
            for frame in item.fields["frames"]:
                with Image.open(resolve_asset_path(frame["path"], root=RECIPE)) as image:
                    assert image.size == (384, 320)
                    hashes[item.split].add(hashlib.sha256(image.tobytes()).hexdigest())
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
    for item in examples():
        session.decide(item)
        session.decide(item)
    assert session.requests == declared["requests"]
    assert len(session.cache) == declared["requests"]
    audit = json.loads(backend.audit_json().removeprefix("JEV_REQUEST_AUDIT "))["backends"][0]
    assert audit["decide_calls"] == declared["requests"]
    assert audit["distinct_requests"] == declared["requests"]
    assert audit["profile_totals"] == declared["profile"]


def test_baseline_reacts_to_part_pixels_and_does_not_read_labels_or_names(tmp_path):
    assert helpers.baseline(example("v01").fields, RECIPE) == "bridge"
    assert helpers.baseline(example("v02").fields, RECIPE) == "cap"
    item = fields()
    item.update(label="cap", split="untrusted", drawing="covered")
    for index, frame in enumerate(item["frames"]):
        target = tmp_path / f"arbitrary-{index}.png"
        target.write_bytes(resolve_asset_path(frame["path"], root=RECIPE).read_bytes())
        frame["path"] = str(target)
    with pytest.raises(AssetPathError):
        helpers.baseline(item, RECIPE)
    for index, frame in enumerate(item["frames"]):
        frame["path"] = f"arbitrary-{index}.png"
    assert helpers.baseline(item, tmp_path) == "bridge"
    for frame in item["frames"]:
        frame["path"] = item["frames"][0]["path"]
    assert helpers.baseline(item, tmp_path) == "base"


def test_stored_answers_are_not_all_right():
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)
    labels = load_labels(RECIPE)
    gold = {ident: helpers.decode_gold(label)[0] for ident, label in labels.items()}
    validation = [e for e in examples() if e.split == "validation"]
    val_answers = {e.id: session.answers(e) for e in validation}
    named = [e for e in validation if helpers.reading(val_answers[e.id]) in helpers.STAGES]
    threshold = select_confidence_threshold(
        [helpers.reading(val_answers[e.id]) == gold[e.id] for e in named],
        [helpers.sequence_confidence(val_answers[e.id]) for e in named],
        target_accuracy=1.0,
    )
    test = [e for e in examples() if e.split == "test"]
    test_answers = {e.id: session.answers(e) for e in test}
    wrong_and_confident = [
        e.id
        for e in test
        if helpers.reading(test_answers[e.id]) != gold[e.id]
        and helpers.sequence_confidence(test_answers[e.id]) >= threshold
        and helpers.route(e.fields, test_answers[e.id], threshold).accepted
    ]
    assert wrong_and_confident == ["t10"]


def test_notebook_objective_is_target_accuracy():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert "target_accuracy=1.0" in source
    assert "min_coverage" not in source


@pytest.mark.parametrize(
    "choices,probability",
    [(("base", "uncertain", "cap"), 1.0), (("base", "cap", "cap"), 0.4)],
)
def test_routing_demo_helper_handles_a_deferred_or_unsure_live_answer(choices, probability):
    demo = example("d01")
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(demo, answers(*choices, probability=probability), 0.7, actions, reviews)
    assert len(actions) == 0
    assert len(reviews) == 1
    assert reviews.to_dicts()[0]["item"]["example"] == "d01"


def test_an_accepted_demo_records_how_many_source_frames_went_unsampled():
    demo = example("d01")
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(demo, answers("base", "cap", "cap", probability=0.95), 0.7, actions, reviews)
    assert len(reviews) == 0
    (row,) = actions.to_dicts()
    assert row["payload"]["stage"] == "cap"
    assert row["payload"]["unsampled_source_frames"] == 2  # five drawings, three sampled


@pytest.mark.parametrize("times", [(660.0, 630.0, 600.0), (600.0, 600.0, 630.0)])
def test_reversed_or_duplicate_times_go_to_review_before_any_request(times):
    source = example("t01")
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


def test_fields_that_are_not_a_mapping_go_to_review_instead_of_crashing():
    actions, reviews = ActionLog(), ReviewQueue()
    outcome = helpers.route(["not", "a", "mapping"], None, 0.7)
    assert not outcome.accepted
    helpers.log_outcome(
        "bad-fields", outcome, None, actions, reviews, fields=["not", "a", "mapping"]
    )
    (row,) = reviews.to_dicts()
    assert row["item"]["source_frames"] is None


def test_notebook_calls_the_tested_demo_helper():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-routing")
    tree = ast.parse("".join(cell["source"]))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert any(
        ast.unparse(node.func) == "helpers.log_demos"
        and [ast.unparse(arg) for arg in node.args]
        == ["demo", "demo_answers", "threshold", "actions", "reviews"]
        for node in calls
    )


@pytest.mark.parametrize("times", [(2, 1, 0), (0, 0, 1)])
def test_load_frames_itself_rejects_reversed_and_duplicate_times(times):
    paths = [frame["path"] for frame in fields()["frames"]]
    with pytest.raises(ValueError, match="strictly increasing"):
        load_frames(list(zip(times, paths, strict=True)), root=RECIPE)


def test_every_scored_sequence_reads_the_same_from_all_frames_as_from_the_sampled_ones():
    """No scored gold depends on a frame Python never sends; only the demo shows that gap."""
    module = builder()
    labels = load_labels(RECIPE)
    for row in module.ROWS:
        ident, split, scenes, *_ = row
        full = helpers.read_stages(module.TRUE_STAGE[scene] for scene in scenes)
        if split == "demo":
            assert ident not in labels
            assert full == helpers.INCONSISTENT
            assert module.gold_for(row) == "cap"
        else:
            assert full == module.gold_for(row) == helpers.decode_gold(labels[ident])[0]


def test_the_hard_cases_are_scored_test_examples():
    labels = {i: helpers.decode_gold(label)[0] for i, label in load_labels(RECIPE).items()}
    test = {i: g for i, g in labels.items() if i.startswith("t")}
    assert helpers.INCONSISTENT in test.values()  # a stage going backwards
    assert helpers.UNKNOWN in test.values()  # a last frame that matches no stage
    assert helpers.INDETERMINATE in test.values()
    assert any(len(example(i).fields["frames"]) > 3 for i in test)
    early = [i for i, g in test.items() if g in ("base", "posts")]
    assert early, "a sequence that stops before the cap is scored"


def test_demo_examples_carry_no_labels_and_every_labelled_example_is_scored():
    labels = load_labels(RECIPE)
    for item in examples():
        assert (item.id in labels) == (item.split in ("validation", "test"))


def test_every_gold_label_uses_the_classification_schema_with_no_timing():
    labels = load_labels(RECIPE)
    assert len(labels) == 24
    for label in labels.values():
        assert set(label) == {"transition"}
        name, seconds = helpers.decode_gold(label)
        assert name in helpers.READINGS and seconds is None
        assert helpers.expects_review(label) == (name not in helpers.STAGES)


@pytest.mark.parametrize(
    "bad",
    [
        {"transition": "uncertain"},
        {"transition": "lid"},
        {"transition": "cap", "seconds": 600.0},
        {"transition": True},
        {},
        ["cap"],
    ],
)
def test_unknown_or_malformed_gold_is_not_silently_normalized(bad):
    with pytest.raises(ValueError):
        helpers.decode_gold(bad)


def test_transition_metrics_resolved_subset_keeps_all_sequence_review_denominators():
    # A policy test, not a notebook executor: freeze only on validation, then derive the
    # route flags and label-only pairs from the same held-out fixture answers.
    labels = load_labels(RECIPE)
    gold = {ident: helpers.decode_gold(label)[0] for ident, label in labels.items()}
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    val = {e.id: session.answers(e) for e in validation}
    named = [e for e in validation if helpers.reading(val[e.id]) in helpers.STAGES]
    threshold = select_confidence_threshold(
        [helpers.reading(val[e.id]) == gold[e.id] for e in named],
        [helpers.sequence_confidence(val[e.id]) for e in named],
        target_accuracy=1.0,
    )
    test = [e for e in examples() if e.split == "test"]
    test_answers = [session.answers(e) for e in test]
    outcomes = [
        helpers.route(e.fields, a, threshold) for e, a in zip(test, test_answers, strict=True)
    ]
    all_sequences = evaluate_outcomes(
        [o.accepted for o in outcomes],
        [helpers.reading(a) == gold[e.id] for e, a in zip(test, test_answers, strict=True)],
    )
    resolved = [i for i, e in enumerate(test) if not helpers.expects_review(labels[e.id])]
    result = transition_metrics(
        [helpers.decode_gold(labels[test[i].id]) for i in resolved],
        [(outcomes[i].prediction if outcomes[i].accepted else "uncertain", None) for i in resolved],
        tolerance_seconds=60.0,
        max_sampling_interval_seconds=60.0,
    )
    assert all_sequences.n_total == 12
    assert all_sequences.n_answered == 5
    assert all_sequences.risk == pytest.approx(1 / 5)
    assert len(test) - len(resolved) == 4  # review gold stays in the all-sequence score
    assert result.n_examples == 8
    assert result.n_resolved == 5
    assert result.n_uncertain == 3
    assert result.exact_correct == 4
    assert result.exact_accuracy_all == 4 / 8
    assert result.n_timed == 0  # no model or Python stage-time estimate is claimed
    assert [(e.id, o.reason) for e, o in zip(test, outcomes, strict=True) if not o.accepted] == [
        ("t04", "confidence below the threshold"),  # right, but held below the gate
        ("t05", "the sampled stages go backwards"),
        ("t07", "a sampled frame shows no stage clearly"),
        ("t08", "a sampled frame matches no predefined stage"),
        ("t09", "confidence below the threshold"),  # a loose bridge read as installed
        ("t11", "a sampled frame shows no stage clearly"),
        ("t12", "confidence below the threshold"),
    ]


def _png(colour):
    import io

    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def test_pixel_identical_bytes_from_a_noncanonical_encoder_keep_the_committed_file(
    tmp_path, monkeypatch
):
    module = builder()
    target = tmp_path / "frame.png"
    committed = _png((10, 20, 30))
    target.write_bytes(committed)
    with Image.open(target) as image:
        image.load()
        buffer = __import__("io").BytesIO()
        image.save(buffer, format="PNG", compress_level=1)
    same_pixels = buffer.getvalue()
    assert same_pixels != committed
    monkeypatch.setattr(module, "bytes_are_canonical", lambda: False)
    assert module.select_bytes(target, same_pixels, False) == committed
    with pytest.raises(ValueError, match="overwrite-assets"):
        module.select_bytes(target, _png((11, 20, 30)), False)
    monkeypatch.setattr(module, "bytes_are_canonical", lambda: True)
    with pytest.raises(ValueError, match="overwrite-assets"):
        module.select_bytes(target, same_pixels, False)
    assert module.select_bytes(target, same_pixels, True) == same_pixels


def test_live_capture_dates_read_answers_through_the_result_mapping():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    tree = ast.parse(source)
    calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert "result.answers.values" in calls
    assert "result.values" not in calls  # DecisionResult deliberately has no values()


@pytest.mark.parametrize("case", ["conflict", "empty", "below", "replay"])
def test_validation_gate_keeps_test_reviews_separate_and_finishes_audit(case, monkeypatch, capsys):
    """Tied, fully confident mistakes defeat every cutoff. Hard refusals leave no candidates."""
    monkeypatch.chdir(RECIPE)
    items = examples()
    labels = load_labels(RECIPE)
    stage = "unknown" if case == "empty" else "base"
    reply = DecisionResult(
        {k: answer(stage, 0.5 if case == "below" else 1.0) for k in helpers.question_names(3)},
        "synthetic",
    )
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
        "gold_reading": {k: helpers.decode_gold(v)[0] for k, v in labels.items()},
        "backend": backend,
        "session": session,
        "demo": demo,
        "demo_answers": session.answers(demo),
        "check": "",
        "selection": "",
        "policy": "",
        "helpers": helpers,
        "select_confidence_threshold": select_confidence_threshold,
        "evaluate_outcomes": evaluate_outcomes,
        "transition_metrics": transition_metrics,
        "frame_intervals": frame_intervals,
        "ActionLog": ActionLog,
        "ReviewQueue": ReviewQueue,
    }
    cells = {
        c["id"]: "".join(c["source"])
        for c in json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    }
    for name in ("python-rule", "python-routing", "evaluation-test", "audit"):
        exec(cells[name], scope)
    output = capsys.readouterr().out
    assert backend.audit_json() in output
    assert session.requests == backend.audit()["distinct_requests"] == helpers.request_cap()
    queued = scope["reviews"].to_dicts()
    if case in ("replay", "below"):
        assert scope["threshold"] == pytest.approx(0.664, abs=1e-4)
        if case == "replay":
            assert scope["model_metrics"].n_answered == 5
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
            else helpers.REVIEW_REASONS[helpers.UNKNOWN]
        )
    assert scope["model_metrics"].n_answered == 0
    assert scope["actions"].to_dicts() == []
    assert [row["item"]["example"] for row in queued] == [e.id for e in items if e.split == "test"]
    assert all(
        row["reason"] == reason and row["answer"] == reply.to_dict()["answers"] for row in queued
    )
    assert "accepted accuracy=undefined (denominator 0), risk=undefined (denominator 0)" in output
    assert "label-only accuracy/answered=undefined (denominator 0)" in output

    if case == "conflict":

        def invalid(*args, **kwargs):
            raise ValueError("invalid confidence")

        scope["select_confidence_threshold"] = invalid
        with pytest.raises(ValueError, match="invalid confidence"):
            exec(cells["python-rule"], scope)
