"""Composition, routing, sampling, pixel baseline and replay identity tests."""

import copy
import hashlib
import importlib.util
import json
import math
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
from jev_cookbook.fixtures import load_inputs, load_labels, load_responses, responses_path
from jev_cookbook.frames import frame_intervals
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import AssetPathError, resolve_asset_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def examples():
    return load_inputs(RECIPE)


def by_id(ident):
    return next(e for e in examples() if e.id == ident)


def fields():
    return copy.deepcopy(examples()[0].fields)


def answer(choice, probability=0.94):
    return ChoiceAnswer.from_probabilities(
        {o: probability if o == choice else (1 - probability) / 4 for o in helpers.OPTIONS},
        Provenance.synthetic(),
    )


def answers(*choices, probability=0.94):
    return {f"phase_{i}": answer(c, probability) for i, c in enumerate(choices)}


def stored_answers(example):
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)
    return session.decide(example).answers


def test_each_frame_gets_its_own_choice_with_fixed_options():
    state, questions, assets = helpers.build_request(fields(), RECIPE)
    assert list(questions) == ["phase_0", "phase_1", "phase_2"]
    for i, name in enumerate(questions):
        assert tuple(questions[name].criteria) == helpers.OPTIONS
        assert f"frames[{i}]" in questions[name].instructions
    assert helpers.OPTIONS == ("combat", "menu", "map", "rewards", "uncertain")
    assert set(state) == {"frames", "task"}
    assert len(assets) == 3


def test_private_fields_are_not_model_inputs():
    original = fields()
    contaminated = {**original, "label": "map_to_combat", "split": "test", "screen": "combat"}
    assert (
        helpers.build_request(contaminated, RECIPE)[0] == helpers.build_request(original, RECIPE)[0]
    )


@pytest.mark.parametrize(
    ("phases", "expected"),
    [
        (("map", "combat", "combat"), "map_to_combat"),
        (("combat", "combat", "rewards"), "combat_to_rewards"),
        (("combat", "combat", "combat"), "unchanged"),
        (("combat", "uncertain", "rewards"), "combat_to_rewards"),
        (("combat", "uncertain", "combat"), "uncertain"),
        (("uncertain", "combat", "combat"), "uncertain"),
        (("combat", "combat", "uncertain"), "uncertain"),
        (("combat", "menu", "combat"), "uncertain"),
        (("map", "combat", "rewards"), "uncertain"),
        (("combat", "map"), "combat_to_map"),
        (("combat",), "uncertain"),
        (("combat", "boss", "map"), "uncertain"),
    ],
)
def test_composition_is_python_and_holds_for_any_answers(phases, expected):
    assert helpers.compose(phases)[0] == expected


def test_phase_graph_holds_jumps_between_non_adjacent_phases():
    assert helpers.in_phase_graph("map_to_combat")
    assert helpers.in_phase_graph("combat_to_menu")
    assert helpers.in_phase_graph("menu_to_rewards")
    assert helpers.in_phase_graph("unchanged")
    assert not helpers.in_phase_graph("combat_to_map")
    assert not helpers.in_phase_graph("map_to_rewards")
    assert not helpers.in_phase_graph("uncertain")
    outcome = helpers.route(fields(), answers("combat", "combat", "map"), 0.0)
    assert outcome.prediction == "combat_to_map"
    assert outcome.accepted is False
    assert outcome.reason == "transition outside the phase graph"


def test_gate_uses_the_lowest_frame_confidence_and_is_inclusive():
    item = fields()
    mixed = answers("map", "combat", "combat")
    mixed["phase_1"] = answer("combat", 0.6)
    lowest = helpers.lowest_confidence(mixed, 3)
    assert lowest == pytest.approx(mixed["phase_1"].confidence)
    assert helpers.route(item, mixed, lowest).accepted is True
    assert helpers.route(item, mixed, lowest + 1e-9).accepted is False


@pytest.mark.parametrize("bad", [None, {}, {"phase_0": None}, {"phase_0": "combat"}])
def test_missing_or_malformed_answers_cannot_record_a_phase_change(bad):
    outcome = helpers.route(fields(), bad, 0.0)
    assert outcome.accepted is False
    assert outcome.prediction == "uncertain"


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True, "0.5", None])
def test_invalid_threshold_raises(threshold):
    with pytest.raises(ValueError):
        helpers.route(fields(), answers("map", "combat", "combat"), threshold)


@pytest.mark.parametrize("times", [(13.2, 12.6, 12.0), (12.0, 12.0, 13.2), (12.0, 15.0, 18.0)])
def test_bad_times_go_to_review_before_any_request(times):
    item = fields()
    for frame, time in zip(item["frames"], times, strict=True):
        frame["timestamp_seconds"] = time
    assert helpers.preflight_reason(item) is not None
    with pytest.raises(ValueError):
        helpers.build_request(item, RECIPE)
    outcome = helpers.route(item, answers("map", "combat", "combat"), 0.0)
    assert outcome.accepted is False
    session = helpers.Session(SimpleNamespace(decide=pytest.fail), RECIPE, max_requests=1)
    assert session.decide(SimpleNamespace(fields=item)) is None
    assert session.requests == 0


def test_sampling_keeps_original_times_and_endpoints():
    demo = by_id("d01")
    sampled = helpers.sample_frames(demo.fields)
    assert [f["timestamp_seconds"] for f in sampled] == [12.0, 13.2, 14.4]
    state = helpers.build_request(demo.fields, RECIPE)[0]
    assert [f["frame_index"] for f in state["frames"]] == [0, 2, 4]


def test_accepted_change_is_simulated_with_history_and_interval():
    item = fields()
    reply = answers("map", "combat", "combat")
    outcome = helpers.route(item, reply, 0.5)
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("v01", outcome, reply, actions, reviews, fields=item)
    assert len(reviews) == 0
    (row,) = actions.to_dicts()
    assert row["kind"] == "record_phase_observation"
    assert row["executed"] is False
    payload = row["payload"]
    assert payload["outcome"] == outcome.outcome == helpers.RECORD
    assert payload["transition"] == "map_to_combat"
    assert payload["interval"] == [12.0, 13.2]
    assert [h["phase"] for h in payload["phase_history"]] == ["map", "combat", "combat"]
    assert set(row["answer"]) == {"phase_0", "phase_1", "phase_2"}


def test_demo_with_a_menu_flicker_between_samples_records_unchanged():
    demo = by_id("d01")
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(demo, stored_answers(demo), 0.6, actions, reviews)
    (row,) = actions.to_dicts()
    assert row["payload"]["transition"] == "unchanged"
    assert row["payload"]["unsampled_source_frames"] == 2


@pytest.mark.parametrize("choice", ["uncertain", "map"])
def test_demo_helper_sends_an_uncertain_or_jumping_live_answer_to_review(choice):
    demo = by_id("d01")
    actions, reviews = ActionLog(), ReviewQueue()
    reply = answers("combat", "combat", choice)
    helpers.log_demos(demo, reply, 0.0, actions, reviews)
    assert len(actions) == 0
    (row,) = reviews.to_dicts()
    assert row["item"]["example"] == "d01"
    assert row["item"]["outcome"] == helpers.REVIEW == "review"


def test_every_replay_key_in_the_fixtures_matches_the_current_questions():
    for example in examples():
        state, questions, assets = helpers.build_request(example.fields, RECIPE)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_image_bytes_change_replay_identity_and_paths_stay_contained(tmp_path):
    item = fields()
    state, questions, assets = helpers.build_request(item, RECIPE)
    original = replay_key(state, questions, assets=assets)
    changed = copy.deepcopy(item)
    with Image.open(resolve_asset_path(item["frames"][0]["path"], root=RECIPE)) as image:
        image.putpixel((0, 0), (1, 2, 3))
        image.save(tmp_path / "frame.png")
    changed["frames"][0]["path"] = str(tmp_path / "frame.png")
    with pytest.raises(AssetPathError):
        helpers.build_request(changed, RECIPE)
    contained = tmp_path / "recipe"
    (contained / "assets").mkdir(parents=True)
    for frame in item["frames"]:
        (contained / frame["path"]).write_bytes(
            resolve_asset_path(frame["path"], root=RECIPE).read_bytes()
        )
    (contained / "assets" / "changed.png").write_bytes((tmp_path / "frame.png").read_bytes())
    changed["frames"][0]["path"] = "assets/changed.png"
    state2, questions2, assets2 = helpers.build_request(changed, contained)
    assert replay_key(state2, questions2, assets=assets2) != original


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
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE, max_requests=1)
    first, second = examples()[:2]
    assert session.decide(first) is session.decide(first)
    with pytest.raises(RuntimeError, match="budget"):
        session.decide(second)

    def fail(*args, **kwargs):
        raise ConnectionError("synthetic failure")

    failed = helpers.Session(SimpleNamespace(decide=fail), RECIPE, max_requests=1)
    with pytest.raises(ConnectionError):
        failed.decide(first)
    with pytest.raises(RuntimeError, match="budget"):
        failed.decide(first)
    assert failed.requests == 1


def test_full_run_makes_exactly_the_requests_declared_in_the_budget_file():
    declared = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    assert helpers.request_cap() == declared["requests"]
    with pytest.raises(ValueError, match="request budget"):
        helpers.Session(None, RECIPE, max_requests=declared["requests"] + 1)
    backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)), label="main")
    session = helpers.Session(backend, RECIPE)
    for example in examples():
        session.decide(example)
        session.decide(example)
    assert session.requests == declared["requests"]
    audit = json.loads(backend.audit_json().removeprefix("JEV_REQUEST_AUDIT "))["backends"][0]
    assert audit["decide_calls"] == declared["requests"]
    assert audit["profile_totals"] == declared["profile"]


def test_baseline_reads_the_status_bar_and_not_labels_or_names(tmp_path):
    assert helpers.baseline(by_id("v01").fields, 20.0, RECIPE) == "map_to_combat"
    item = copy.deepcopy(by_id("v01").fields)
    item.update(label="unchanged", split="untrusted", screen="rewards")
    for index, frame in enumerate(item["frames"]):
        target = tmp_path / f"arbitrary-{index}.png"
        target.write_bytes(resolve_asset_path(frame["path"], root=RECIPE).read_bytes())
        frame["path"] = f"arbitrary-{index}.png"
    assert helpers.baseline(item, 20.0, tmp_path) == "map_to_combat"
    for frame in item["frames"]:
        frame["path"] = item["frames"][0]["path"]
    assert helpers.baseline(item, 20.0, tmp_path) == "unchanged"


def test_baseline_defers_a_fade_and_a_flash():
    assert helpers.baseline(by_id("t08").fields, 20.0, RECIPE) == "uncertain"
    assert helpers.baseline(by_id("t04").fields, 20.0, RECIPE) == "uncertain"


def test_stored_answers_are_not_all_right_above_the_frozen_gate():
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    val = {e.id: stored_answers(e) for e in validation}
    predicted = {e.id: helpers.predict(e.fields, val[e.id]) for e in validation}
    named = [
        e
        for e in validation
        if predicted[e.id] != "uncertain" and helpers.in_phase_graph(predicted[e.id])
    ]
    threshold = select_confidence_threshold(
        [predicted[e.id] == helpers.expected_prediction(labels[e.id]) for e in named],
        [helpers.lowest_confidence(val[e.id], 3) for e in named],
        target_accuracy=1.0,
    )
    test = [e for e in examples() if e.split == "test"]
    replies = {e.id: stored_answers(e) for e in test}
    wrong_and_confident = [
        e.id
        for e in test
        if helpers.predict(e.fields, replies[e.id]) != helpers.expected_prediction(labels[e.id])
        and helpers.lowest_confidence(replies[e.id], 3) >= threshold
        and helpers.route(e.fields, replies[e.id], threshold).accepted
    ]
    assert wrong_and_confident == ["t08"]


def held_out_figures(test, labels, predictions, accepted):
    """The notebook's accepted-only figures and its resolved-gold label-only metric."""
    gold = [helpers.expected_prediction(labels[e.id]) for e in test]
    correct = [p == g for p, g in zip(predictions, gold, strict=True)]
    selective = evaluate_outcomes(accepted, correct)
    resolved = [i for i, e in enumerate(test) if labels[e.id]["transition"] != "indeterminate"]
    gap = max(gap for e in test for gap in frame_intervals(helpers.sample_frames(e.fields)))
    label_only = transition_metrics(
        [helpers.decode_gold(labels[test[i].id]) for i in resolved],
        [(predictions[i] if accepted[i] else "uncertain", None) for i in resolved],
        tolerance_seconds=gap,
        max_sampling_interval_seconds=gap,
    )
    return selective, label_only


def test_baseline_rates_move_with_the_gold_of_a_newly_accepted_wrong_transition():
    """Real stored answers, frozen threshold and frozen cutoff; then one hypothetical error."""
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    test = [e for e in examples() if e.split == "test"]
    ids = [e.id for e in test]

    # The phase-answer policy, exactly as the notebook freezes and applies it.
    val = {e.id: stored_answers(e) for e in validation}
    val_predicted = {e.id: helpers.predict(e.fields, val[e.id]) for e in validation}
    named = [
        e
        for e in validation
        if val_predicted[e.id] != "uncertain" and helpers.in_phase_graph(val_predicted[e.id])
    ]
    threshold = select_confidence_threshold(
        [val_predicted[e.id] == helpers.expected_prediction(labels[e.id]) for e in named],
        [helpers.lowest_confidence(val[e.id], 3) for e in named],
        target_accuracy=1.0,
    )
    replies = {e.id: stored_answers(e) for e in test}
    outcomes = [helpers.route(e.fields, replies[e.id], threshold) for e in test]
    model, model_label_only = held_out_figures(
        test,
        labels,
        [helpers.predict(e.fields, replies[e.id]) for e in test],
        [o.accepted for o in outcomes],
    )
    # t08 (indeterminate gold) is accepted wrong: all-sequence accuracy and risk move, but the
    # resolved-gold label-only metric never sees that row.
    assert (model.n_answered, model.accuracy, model.risk) == (
        9,
        pytest.approx(8 / 9),
        pytest.approx(1 / 9),
    )
    assert (model_label_only.n_examples, model_label_only.n_resolved) == (10, 8)
    assert (model_label_only.exact_correct, model_label_only.exact_accuracy) == (8, 1.0)

    # The status-bar baseline, at the cutoff frozen on validation.
    cutoff, _ = helpers.choose_baseline(validation, labels, RECIPE)
    baseline = {e.id: helpers.baseline(e.fields, cutoff, RECIPE) for e in test}

    def figures(changes=None):
        predictions = {**baseline, **(changes or {})}
        return held_out_figures(
            test,
            labels,
            [predictions[i] for i in ids],
            [helpers.in_phase_graph(predictions[i]) for i in ids],
        )

    real, real_label_only = figures()
    assert (real.n_answered, real.coverage) == (8, pytest.approx(8 / 12))
    assert (real.accuracy, real.risk) == (1.0, 0.0)
    assert (real_label_only.n_resolved, real_label_only.exact_correct) == (8, 8)
    assert real_label_only.exact_accuracy == 1.0

    # A wrong in-graph prediction accepted for resolved t01 at unchanged coverage: accuracy
    # falls to 7/8, risk rises to 1/8, and the label-only metric falls with them.
    assert baseline["t01"] == "map_to_combat"
    assert labels["t01"] == {"transition": "map_to_combat"}
    resolved_error, resolved_label_only = figures({"t01": "combat_to_rewards"})
    assert resolved_error.n_answered == real.n_answered == 8
    assert resolved_error.coverage == pytest.approx(real.coverage)
    assert (resolved_error.accuracy, resolved_error.risk) == (
        pytest.approx(7 / 8),
        pytest.approx(1 / 8),
    )
    assert (resolved_label_only.n_resolved, resolved_label_only.exact_correct) == (8, 7)
    assert resolved_label_only.exact_accuracy == pytest.approx(7 / 8)

    # A newly accepted map_to_combat for indeterminate t08 widens coverage to 9/12 and is wrong
    # by definition (the correct prediction is uncertain): all-sequence accuracy falls to 8/9 and
    # risk rises to 1/9, while the resolved-only label-only metric stays 8/8.
    assert baseline["t08"] == "uncertain"
    assert labels["t08"] == {"transition": "indeterminate"}
    fade_error, fade_label_only = figures({"t08": "map_to_combat"})
    assert (fade_error.n_answered, fade_error.coverage) == (9, pytest.approx(9 / 12))
    assert (fade_error.accuracy, fade_error.risk) == (pytest.approx(8 / 9), pytest.approx(1 / 9))
    assert (fade_label_only.n_examples, fade_label_only.n_resolved) == (10, 8)
    assert (fade_label_only.exact_correct, fade_label_only.exact_accuracy) == (8, 1.0)


@pytest.mark.parametrize("validation", ["uncertain", "tied", "replay"])
def test_review_all_keeps_the_demo_separate_and_finishes_the_audit(validation, monkeypatch, capsys):
    """Exercise the notebook with no candidates, no feasible cutoff or no test acceptances."""
    monkeypatch.chdir(RECIPE)
    records = load_responses(RECIPE)

    def result(choice, probability):
        return DecisionResult(answers(choice, choice, choice, probability=probability), "synthetic")

    # Tied confidence 1.0 keeps mistakes even at the highest possible cutoff.
    # With a valid replay cutoff, give the demo and test weak answers instead.
    reply = result("combat", 0.4 if validation == "replay" else 1.0)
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
        assert "frozen threshold=0.6250" in output
        reason = "confidence below the threshold"
    else:
        assert len(scope["named"]) == (0 if validation == "uncertain" else 12)
        assert scope["threshold"] is scope["helpers"].REVIEW_ALL
        assert scope["val_metrics"].n_answered == 0
        assert "frozen threshold=none" in output
        assert "Validation accepted accuracy=1 is forced" not in output
        reason = "no validated threshold"
    assert scope["model_metrics"].coverage == 0
    assert scope["baseline_metrics"].n_answered == 8
    assert scope["actions"].to_dicts() == []
    queued = scope["reviews"].to_dicts()
    assert [row["item"]["example"] for row in queued] == [
        e.id for e in examples() if e.split == "test"
    ]
    assert all(
        row["reason"] == reason and row["answer"] == helpers.answers_record(reply.answers)
        for row in queued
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


def test_notebook_objective_is_target_accuracy_and_it_calls_the_demo_helper():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cells = {c.get("id"): "".join(c["source"]) for c in notebook["cells"]}
    assert "target_accuracy=1.0" in cells["python-rule"]
    assert "min_coverage" not in cells["python-rule"]
    assert "helpers.log_demos(" in "".join(cells.values())


def test_gold_uses_the_shared_transition_schema_and_every_labelled_example_is_scored():
    labels = load_labels(RECIPE)
    scored = {e.id for e in examples() if e.split in ("validation", "test")}
    assert set(labels) == scored
    for label in labels.values():
        assert set(label) == {"transition"}
        assert label["transition"] != "uncertain"
        helpers.decode_gold(label)
    names = {label["transition"] for label in labels.values()}
    assert "indeterminate" in names
    assert "unchanged" in names


@pytest.mark.parametrize(
    "bad",
    [
        {"transition": "uncertain"},
        {"transition": "combat_to_combat"},
        {"transition": "map_to_combat", "seconds": 1.0},
        {"label": "map_to_combat"},
        "map_to_combat",
    ],
)
def test_unknown_or_malformed_gold_is_not_silently_normalized(bad):
    with pytest.raises(ValueError):
        helpers.decode_gold(bad)


def test_hard_cases_are_in_the_scored_splits():
    labels = load_labels(RECIPE)
    split = {e.id: e.split for e in examples()}
    # No phase change, a jump between non-adjacent phases, and a frame showing two phases.
    assert any(labels[i]["transition"] == "unchanged" for i in labels if split[i] == "test")
    assert labels["t09"] == {"transition": "combat_to_map"}
    assert not helpers.in_phase_graph("combat_to_map")
    assert labels["t07"] == {"transition": "combat_to_rewards"}
    assert labels["t12"] == {"transition": "indeterminate"}


def test_gate_reason_is_the_exact_glossary_wording():
    reply = answers("map", "combat", "combat", probability=0.6)
    outcome = helpers.route(fields(), reply, 0.9)
    assert outcome.accepted is False
    assert outcome.reason == "confidence below the threshold"


@pytest.mark.parametrize("bad", [math.nan, True, 1.5, -0.1, "0.9"])
def test_a_malformed_confidence_is_reviewed_with_its_own_reason(bad):
    reply = answers("map", "combat", "combat")
    reply["phase_1"] = SimpleNamespace(choice="combat", confidence=bad)
    outcome = helpers.route(fields(), reply, 0.0)
    assert outcome.accepted is False
    assert outcome.reason == "missing or invalid confidence"
    history = helpers.phase_history(fields(), reply)
    assert history[1]["phase"] == "combat"
    assert history[1]["confidence"] is None


def test_the_gate_is_checked_before_the_phase_graph():
    reply = answers("combat", "combat", "map", probability=0.6)
    outcome = helpers.route(fields(), reply, 0.9)
    assert outcome.prediction == "combat_to_map"
    assert outcome.reason == "confidence below the threshold"


def test_phase_history_keeps_source_indices_and_marks_missing_answers():
    demo = by_id("d01")
    reply = answers("combat", "combat")
    history = helpers.phase_history(demo.fields, reply)
    assert [h["source_index"] for h in history] == [0, 2, 4]
    assert [h["timestamp_seconds"] for h in history] == [12.0, 13.2, 14.4]
    assert history[2] == {
        "timestamp_seconds": 14.4,
        "source_index": 4,
        "phase": None,
        "confidence": None,
    }


@pytest.mark.parametrize(
    ("phases", "expected"),
    [
        (("combat", "uncertain", "combat", "rewards"), "uncertain"),
        (("combat", "uncertain", "uncertain", "rewards"), "combat_to_rewards"),
        (("combat", "combat", "uncertain", "rewards"), "combat_to_rewards"),
        (("combat", "uncertain", "rewards", "uncertain", "rewards"), "uncertain"),
        (("map", "map", "combat", "combat"), "map_to_combat"),
        (("map", "combat", "map", "combat"), "uncertain"),
    ],
)
def test_composition_rules_hold_for_longer_sequences(phases, expected):
    assert helpers.compose(phases)[0] == expected


def screen_phase(screen):
    """The phase a generator screen shows, or None for a frame caught mid-fade."""
    if screen.startswith("fade:"):
        return None
    if screen.startswith("menu:"):
        return "menu"
    return screen.removesuffix("+flash")


def test_gold_labels_follow_from_the_generated_screens():
    spec = importlib.util.spec_from_file_location("recipe87_build", RECIPE / "build_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    labels = load_labels(RECIPE)
    scored = [row for row in module.ROWS if row[1] in ("validation", "test")]
    assert {row[0] for row in scored} == set(labels)
    for ident, _split, screens, gold, *_ in scored:
        first, last = screen_phase(screens[0]), screen_phase(screens[-1])
        assert first is not None
        if last is None:
            derived = "indeterminate"
        elif first == last:
            derived = "unchanged"
        else:
            derived = helpers.transition_name(first, last)
        assert gold == derived, ident
        assert labels[ident] == {"transition": derived}
