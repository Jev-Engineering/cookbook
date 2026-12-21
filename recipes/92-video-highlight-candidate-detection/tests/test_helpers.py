"""Windows, sampling, routing, span mapping, baseline and replay identity tests."""

import copy
import hashlib
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import (
    AuditedBackend,
    DecisionResult,
    Provenance,
    ReplayBackend,
    ScoreAnswer,
    get_backend,
    load_helpers,
    replay_key,
    synthetic_images,
)
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    exact_agreement,
    mean_absolute_error,
    score_level,
    select_confidence_threshold,
    transition_metrics,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.frames import TIME_EPSILON, frame_intervals
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import AssetPathError, resolve_asset_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def examples():
    return load_inputs(RECIPE)


def example(ident):
    return next(e for e in examples() if e.id == ident)


def fields(ident="v01"):
    return copy.deepcopy(example(ident).fields)


def score(level, probability=0.9):
    """A Score answer peaked at ``level`` with the rest on one neighbouring level."""
    other = level - 1 if level else 1
    probs = {i: 0.0 for i in range(helpers.LEVELS)}
    probs[level] = probability
    probs[other] = 1 - probability
    legend = {i: str(i) for i in range(helpers.LEVELS)}
    return ScoreAnswer.from_probabilities(probs, legend, Provenance.synthetic())


def result(reaction, scene, probability=0.9):
    return {"reaction": score(reaction, probability), "scene_change": score(scene, probability)}


def test_windows_cover_the_clip_share_edges_and_keep_original_times():
    windows = helpers.clip_windows(fields())
    assert [(w["start_seconds"], w["end_seconds"]) for w in windows] == [(0.0, 2.0), (2.0, 4.0)]
    assert [w["sampled_indices"] for w in windows] == [[0, 2, 4], [4, 6, 8]]
    assert [w["source_indices"] for w in windows] == [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8]]


def test_private_fields_and_labels_are_not_model_inputs():
    original = fields("v06")
    contaminated = {**original, "label": "highlight", "split": "test", "arms": "uuuuuuuuu"}
    state, questions, assets = helpers.build_request(contaminated, 0, RECIPE)
    assert state == helpers.build_request(original, 0, RECIPE)[0]
    assert set(state) == {"frames", "task"}
    assert set(questions) == set(helpers.SIGNALS)
    assert [f["frame_index"] for f in state["frames"]] == [0, 2, 4]
    assert [f["timestamp_seconds"] for f in state["frames"]] == [0.0, 1.0, 2.0]
    assert all(set(f) == {"timestamp_seconds", "image", "frame_index"} for f in state["frames"])
    text = json.dumps(state)
    assert "assets/" not in text and "v06" not in text and "highlight" not in text
    assert all(len(q.criteria) == helpers.LEVELS for q in questions.values())


@pytest.mark.parametrize(
    "change",
    [
        lambda frames: frames.reverse(),
        lambda frames: frames[1].__setitem__("timestamp_seconds", 0.0),
        lambda frames: frames[1].__setitem__("timestamp_seconds", float("nan")),
        lambda frames: frames[0].__setitem__("timestamp_seconds", -0.5),
        lambda frames: frames[0].__setitem__("timestamp_seconds", False),
    ],
)
def test_invalid_times_are_rejected_before_any_backend_call(change):
    item = fields()
    change(item["frames"])
    backend = SimpleNamespace(decide=lambda *a, **k: pytest.fail("must not call inference"))
    session = helpers.Session(backend, RECIPE)
    with pytest.raises((ValueError, TypeError)):
        session.decide_clip(SimpleNamespace(fields=item))
    assert helpers.preflight_reason(item)
    assert session.requests == 0


def test_the_gap_check_allows_rounding_but_rejects_a_real_delay():
    item = fields()
    for index, frame in enumerate(item["frames"]):
        frame["timestamp_seconds"] = 0.2 + index / 2
    windows = helpers.clip_windows(item)
    assert [w["sampled_indices"] for w in windows] == [[0, 2, 4], [4, 6, 8]]
    assert windows[0]["start_seconds"] == 0.2
    item["frames"][2]["timestamp_seconds"] += 2 * TIME_EPSILON
    with pytest.raises(ValueError, match="window 0 has a sampled gap"):
        helpers.clip_windows(item)


def test_a_long_gap_or_too_few_frames_stop_in_python():
    item = fields()
    for frame in item["frames"][5:]:
        frame["timestamp_seconds"] += 2.0
    with pytest.raises(ValueError):
        helpers.clip_windows(item)
    short = fields()
    short["frames"] = short["frames"][:2]
    with pytest.raises(ValueError):
        helpers.clip_windows(short)


def test_the_stronger_score_and_the_weaker_confidence_decide_a_window():
    window = helpers.clip_windows(fields())[0]
    assert helpers.raw_event(result(0, 2)) == helpers.CANDIDATE
    assert helpers.raw_event(result(1, 1)) == helpers.NONE
    mixed = {"reaction": score(3, 0.95), "scene_change": score(0, 0.6)}
    assert helpers.window_confidence(mixed) == pytest.approx(0.6)
    outcome = helpers.route(window, mixed, 0.6)
    assert outcome.accepted and outcome.prediction == helpers.CANDIDATE
    below = helpers.route(window, mixed, 0.61)
    assert not below.accepted and below.reason == "confidence below the threshold"
    assert (below.start_seconds, below.end_seconds) == (0.0, 2.0)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"reaction": score(2)},
        {"reaction": score(2), "scene_change": SimpleNamespace(score=9.0, confidence=0.9)},
        {"reaction": score(2), "scene_change": SimpleNamespace(score=1.0, confidence=None)},
        {"reaction": score(2), "scene_change": SimpleNamespace(score=True, confidence=0.9)},
    ],
)
def test_a_missing_or_invalid_answer_goes_to_review(bad):
    window = helpers.clip_windows(fields())[0]
    outcome = helpers.route(window, bad, 0.0)
    assert not outcome.accepted and outcome.reason == "missing or invalid score"


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), None, True])
def test_invalid_threshold_raises(threshold):
    window = helpers.clip_windows(fields())[0]
    with pytest.raises(ValueError):
        helpers.route(window, result(0, 0), threshold)


def outcome(position, prediction, accepted=True):
    start = 2.0 * position
    return helpers.WindowOutcome(position, start, start + 2.0, prediction, accepted, "x")


def test_touching_candidates_merge_and_a_review_breaks_a_span():
    c, n, r = helpers.CANDIDATE, helpers.NONE, helpers.REVIEW
    assert helpers.candidate_spans([outcome(0, c), outcome(1, c)]) == [(0.0, 4.0)]
    assert helpers.candidate_spans([outcome(1, c), outcome(0, n)]) == [(2.0, 4.0)]
    assert helpers.candidate_spans([outcome(0, c), outcome(1, r, False), outcome(2, c)]) == [
        (0.0, 2.0),
        (4.0, 6.0),
    ]
    assert helpers.clip_prediction([outcome(0, c), outcome(1, r, False)]) == helpers.HIGHLIGHT
    assert helpers.clip_prediction([outcome(0, n), outcome(1, r, False)]) == helpers.UNCERTAIN
    assert helpers.clip_prediction([outcome(0, n), outcome(1, n)]) == helpers.NO_HIGHLIGHT
    assert helpers.span_covers([(0.0, 2.0)], 2.0) and not helpers.span_covers([(0.0, 2.0)], 2.5)


def test_the_overlapping_end_aligned_window_extends_a_single_proposal():
    item = {"frames": [{"timestamp_seconds": i / 2} for i in range(11)]}
    results = [result(2, 0) for _ in range(3)]
    outcomes = helpers.route_clip(item, results, 0.5)
    assert [(o.start_seconds, o.end_seconds) for o in outcomes] == [(0, 2), (2, 4), (3, 5)]
    actions, reviews = ActionLog(), ReviewQueue()
    spans = helpers.log_clip("long", outcomes, results, actions, reviews, fields=item)
    assert spans == [(0, 5)]
    (proposal,) = actions.to_dicts()
    assert proposal["payload"] == {"clip": "long", "start_seconds": 0, "end_seconds": 5}
    assert not reviews.to_dicts()


def test_a_contained_candidate_cannot_shorten_a_span():
    middle = helpers.WindowOutcome(1, 0.5, 1.5, helpers.CANDIDATE, True, "accepted")
    assert helpers.candidate_spans([middle, outcome(0, helpers.CANDIDATE)]) == [(0, 2)]


def test_only_accepted_spans_and_reviews_are_recorded_and_nothing_executes():
    item = fields("t06")
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)
    results = session.decide_clip(SimpleNamespace(fields=item))
    outcomes = helpers.route_clip(item, results, 0.66)
    actions, reviews = ActionLog(), ReviewQueue()
    spans = helpers.log_clip("t06", outcomes, results, actions, reviews, fields=item)
    assert spans == [(0.0, 2.0)]
    recorded = actions.to_dicts()
    assert [a["kind"] for a in recorded] == ["propose_highlight_span"]
    assert recorded[0]["payload"] == {"clip": "t06", "start_seconds": 0.0, "end_seconds": 2.0}
    assert all(a["executed"] is False for a in recorded)
    pending = reviews.to_dicts()
    assert len(pending) == 1 and pending[0]["reason"] == "confidence below the threshold"


def test_every_replay_key_in_the_fixtures_matches_the_current_questions():
    for item in examples():
        keys = []
        for window in helpers.clip_windows(item.fields):
            state, questions, assets = helpers.build_request(
                item.fields, window["position"], RECIPE
            )
            keys.append(replay_key(state, questions, assets=assets))
        assert item.replay_keys == tuple(keys)


def test_state_and_image_bytes_both_change_replay_identity(tmp_path):
    item = fields("v06")
    state, questions, assets = helpers.build_request(item, 0, RECIPE)
    original = replay_key(state, questions, assets=assets)
    shifted = copy.deepcopy(item)
    for frame in shifted["frames"]:
        frame["timestamp_seconds"] += 0.25
    state2, questions2, assets2 = helpers.build_request(shifted, 0, RECIPE)
    assert replay_key(state2, questions2, assets=assets2) != original
    changed = copy.deepcopy(item)
    with Image.open(resolve_asset_path(item["frames"][0]["path"], root=RECIPE)) as image:
        image.putpixel((0, 0), (1, 2, 3))
        image.save(tmp_path / "frame.png")
    changed["frames"][0]["path"] = str(tmp_path / "frame.png")
    with pytest.raises(AssetPathError):
        helpers.build_request(changed, 0, RECIPE)
    contained = tmp_path / "recipe"
    (contained / "assets").mkdir(parents=True)
    for frame in item["frames"]:
        target = contained / frame["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(resolve_asset_path(frame["path"], root=RECIPE).read_bytes())
    (contained / "assets" / "changed.png").write_bytes((tmp_path / "frame.png").read_bytes())
    changed["frames"][0]["path"] = "assets/changed.png"
    state3, questions3, assets3 = helpers.build_request(changed, 0, contained)
    assert replay_key(state3, questions3, assets=assets3) != original


def test_no_decoded_image_content_is_shared_between_validation_and_test():
    hashes = {"validation": set(), "test": set()}
    for item in examples():
        if item.split in hashes:
            for frame in item.fields["frames"]:
                with Image.open(resolve_asset_path(frame["path"], root=RECIPE)) as image:
                    assert image.size == (400, 300)
                    hashes[item.split].add(hashlib.sha256(image.tobytes()).hexdigest())
    assert not hashes["validation"] & hashes["test"]


def test_budget_cache_and_failed_attempts_are_enforced():
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE, max_requests=1)
    first = example("v01")
    assert session.decide_window(first, 0) is session.decide_window(first, 0)
    assert session.requests == 1
    with pytest.raises(RuntimeError, match="budget"):
        session.decide_window(first, 1)
    assert session.requests == 1

    def fail(*args, **kwargs):
        raise ConnectionError("synthetic failure")

    failed = helpers.Session(SimpleNamespace(decide=fail), RECIPE, max_requests=1)
    with pytest.raises(ConnectionError):
        failed.decide_window(first, 0)
    with pytest.raises(RuntimeError, match="budget"):
        failed.decide_window(first, 0)
    assert failed.requests == 1


def test_full_run_makes_exactly_the_requests_declared_once_in_the_budget_file():
    declared = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    assert helpers.request_cap() == declared["requests"]
    with pytest.raises(ValueError, match="request budget"):
        helpers.Session(None, RECIPE, max_requests=declared["requests"] + 1)
    backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)), label="main")
    session = helpers.Session(backend, RECIPE)
    for item in examples():
        session.decide_clip(item)
        session.decide_clip(item)
    assert session.requests == declared["requests"] == len(session.cache)
    audit = json.loads(backend.audit_json().removeprefix("JEV_REQUEST_AUDIT "))["backends"][0]
    assert audit["decide_calls"] == declared["requests"]
    assert audit["distinct_requests"] == declared["requests"]
    assert audit["profile_totals"] == declared["profile"]


def test_baseline_reads_pixels_only_and_is_fooled_by_a_flash_but_not_a_raise():
    flash, raise_arms, cut = example("v04"), example("v06"), example("v03")
    window = helpers.clip_windows(flash.fields)[0]
    assert helpers.baseline(flash.fields, window, 0.04, RECIPE) == helpers.CANDIDATE
    assert helpers.baseline(raise_arms.fields, window, 0.04, RECIPE) == helpers.NONE
    assert helpers.baseline(cut.fields, window, 0.04, RECIPE) == helpers.CANDIDATE
    renamed = {**flash.fields, "label": "no_highlight", "id": "x"}
    assert helpers.pixel_change(renamed, window, RECIPE) == helpers.pixel_change(
        flash.fields, window, RECIPE
    )


def test_stored_answers_are_not_all_right():
    labels = load_labels(RECIPE)
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)

    def rows(split):
        out = []
        for item in examples():
            if item.split != split:
                continue
            gold = helpers.window_gold(labels[item.id])
            for window, res, want in zip(
                helpers.clip_windows(item.fields), session.decide_clip(item), gold, strict=True
            ):
                out.append((item.id, window, res, want))
        return out

    val = rows("validation")
    threshold = select_confidence_threshold(
        [helpers.raw_event(res) == want for _, _, res, want in val],
        [helpers.window_confidence(res) for _, _, res, _ in val],
        target_accuracy=1.0,
    )
    wrong_accepted = []
    for ident, window, res, want in rows("test"):
        confident = helpers.window_confidence(res) >= threshold
        routed = helpers.route(window, res, threshold)
        assert routed.accepted == confident
        if confident and routed.prediction != want:
            wrong_accepted.append((ident, window["position"]))
    assert wrong_accepted == [("t08", 0), ("t09", 1)]


@pytest.mark.parametrize("feasible", [False, True])
def test_no_accepted_windows_keep_the_demo_separate_and_finish_the_audit(
    feasible, monkeypatch, capsys
):
    """Either no gate is feasible or a valid gate rejects every test and demo answer."""
    monkeypatch.chdir(RECIPE)
    items = examples()
    validation = {key for e in items if e.split == "validation" for key in e.replay_keys}
    replay = ReplayBackend.from_json(responses_path(RECIPE))
    # With equal confidence, the quiet answer cannot exclude its mistakes by raising the gate.
    reply = DecisionResult(result(0, 0, 0.5 if feasible else 1.0), "synthetic")

    def decide(state, questions, *, assets):
        if feasible and replay_key(state, questions, assets=assets) in validation:
            return replay.decide(state, questions, assets=assets)
        return reply

    backend = AuditedBackend(SimpleNamespace(decide=decide, mode="synthetic"), label="main")
    session = helpers.Session(backend, RECIPE)
    demo = next(e for e in items if e.split == "demo")
    scope = {
        "examples": items,
        "labels": load_labels(RECIPE),
        "backend": backend,
        "session": session,
        "demo": demo,
        "demo_results": session.decide_clip(demo),
        "check": "",
        "selection": "",
        "policy": "",
    }
    cells = {
        c["id"]: "".join(c["source"])
        for c in json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    }
    scope.update(
        helpers=helpers,
        select_confidence_threshold=select_confidence_threshold,
        evaluate_outcomes=evaluate_outcomes,
        exact_agreement=exact_agreement,
        mean_absolute_error=mean_absolute_error,
        score_level=score_level,
        transition_metrics=transition_metrics,
        frame_intervals=frame_intervals,
        ActionLog=ActionLog,
        ReviewQueue=ReviewQueue,
    )
    for name in (
        "python-rule",
        "python-routing",
        "evaluation-windows",
        "evaluation-clips",
        "audit",
    ):
        exec(cells[name], scope)
    output = capsys.readouterr().out
    if feasible:
        assert scope["threshold"] == pytest.approx(0.66)
    else:
        assert scope["val_metrics"].n_answered == 0
        assert "frozen threshold=none" in output
        assert "Validation accepted accuracy=1 is forced" not in output
    assert scope["demo_spans"] == []
    assert scope["clip_predictions"] == [helpers.UNCERTAIN] * 10
    assert scope["actions"].to_dicts() == []
    queued = scope["reviews"].to_dicts()
    assert len(queued) == 20
    assert {row["item"]["clip"] for row in queued} == {e.id for e in items if e.split == "test"}
    reason = "confidence below the threshold" if feasible else "no validated threshold"
    assert all(row["reason"] == reason and row["answer"] == reply.to_dict() for row in queued)
    assert "accepted accuracy=undefined (denominator 0), risk=undefined (denominator 0)" in output
    assert "label-only accuracy/answered=undefined (denominator 0)" in output
    assert backend.audit_json() in output
    assert session.requests == backend.audit()["distinct_requests"] == helpers.request_cap()


def frozen_choices():
    """The validation-frozen gate and baseline cutoff, chosen the way the notebook chooses them."""
    labels = load_labels(RECIPE)
    session = helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    rows = []
    for e in validation:
        results, wanted = session.decide_clip(e), helpers.window_gold(labels[e.id])
        rows.extend(zip(results, wanted, strict=True))
    threshold = select_confidence_threshold(
        [helpers.raw_event(res) == want for res, want in rows],
        [helpers.window_confidence(res) for res, _ in rows],
        target_accuracy=1.0,
    )
    cutoff, _ = helpers.choose_baseline(validation, labels, RECIPE)
    return labels, session, threshold, cutoff


def test_test_split_denominators_and_span_overlap_with_the_pixel_baseline():
    labels, session, threshold, cutoff = frozen_choices()
    assert cutoff == 0.04
    test = [e for e in examples() if e.split == "test"]
    windows = [w for e in test for w in helpers.window_gold(labels[e.id])]
    kinds = (helpers.CANDIDATE, helpers.NONE, helpers.INDETERMINATE)
    assert [windows.count(kind) for kind in kinds] == [8, 11, 1]
    clips = [labels[e.id]["event"]["transition"] for e in test]
    kinds = (helpers.HIGHLIGHT, helpers.NO_HIGHLIGHT, helpers.INDETERMINATE)
    assert [clips.count(kind) for kind in kinds] == [6, 4, 0]

    score_spans, pixel_outcomes = {}, {}
    for e in test:
        routed = helpers.route_clip(e.fields, session.decide_clip(e), threshold)
        score_spans[e.id] = helpers.candidate_spans(routed)
        pixel_outcomes[e.id] = helpers.baseline_outcomes(e.fields, cutoff, RECIPE)
    pixel_spans = {ident: helpers.candidate_spans(o) for ident, o in pixel_outcomes.items()}
    assert score_spans == {
        "t01": [],
        "t02": [(0.0, 4.0)],
        "t03": [(2.0, 4.0)],
        "t04": [],
        "t05": [(0.0, 2.0)],
        "t06": [(0.0, 2.0)],
        "t07": [(0.0, 2.0)],
        "t08": [(0.0, 2.0)],
        "t09": [],
        "t10": [],
    }
    assert pixel_spans == {
        "t01": [],
        "t02": [],
        "t03": [(2.0, 4.0)],
        "t04": [(0.0, 4.0)],
        "t05": [(0.0, 2.0)],
        "t06": [],
        "t07": [(2.0, 4.0)],
        "t08": [],
        "t09": [(2.0, 4.0)],
        "t10": [],
    }

    score = helpers.span_report(labels, score_spans)
    pixel = helpers.span_report(labels, pixel_spans)
    assert score["highlight"] == pixel["highlight"] == ["t02", "t03", "t05", "t06", "t07", "t09"]
    assert score["no_highlight"] == pixel["no_highlight"] == ["t01", "t04", "t08", "t10"]
    assert score["indeterminate"] == pixel["indeterminate"] == []
    assert score["spanned"] == score["hits"] == ["t02", "t03", "t05", "t06", "t07"]
    assert score["false_span"] == ["t08"]
    assert pixel["spanned"] == ["t03", "t05", "t07", "t09"]
    assert pixel["hits"] == ["t03", "t05", "t09"]  # t07's span is 2 to 4 s; its onset is 0.5 s
    assert labels["t07"]["event"]["seconds"] == 0.5
    assert pixel["false_span"] == ["t04"]


def test_at_the_frozen_cutoff_the_flash_fools_the_baseline_and_the_pan_does_not():
    cutoff = frozen_choices()[3]
    labels = load_labels(RECIPE)
    for ident, expected in (("t04", helpers.CANDIDATE), ("t10", helpers.NONE)):
        item = example(ident)
        windows = helpers.clip_windows(item.fields)
        predictions = [helpers.baseline(item.fields, w, cutoff, RECIPE) for w in windows]
        assert predictions == [expected, expected]
        assert helpers.window_gold(labels[ident]) == [helpers.NONE, helpers.NONE]


def test_the_held_out_one_arm_clip_repeats_a_validation_pattern_and_the_brief_cut_does_not():
    labels = load_labels(RECIPE)
    by_id = {e.id: e for e in examples()}
    assert by_id["v05"].split == "validation" and by_id["t08"].split == "test"
    # One arm raised in the same two windows: gold level 1 for the reaction, nothing else.
    for ident in ("v05", "t08"):
        assert labels[ident]["windows"] == [{"reaction": 1, "scene_change": 0}] * 2
    # Validation cuts to a new setting and stays (scene level 3), never for one sampled frame
    # (level 2). t09 shows the new setting in its middle sampled frame and then goes back.
    validation_scene = {
        levels["scene_change"]
        for ident, label in labels.items()
        if by_id[ident].split == "validation"
        for levels in label["windows"]
    }
    assert 2 not in validation_scene and 3 in validation_scene
    assert labels["t09"]["windows"][1]["scene_change"] == 2
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))["assets"]
    settings = [a["parameters"]["setting"] for a in manifest if a["path"].startswith("assets/t09-")]
    assert "".join(settings) == "AAAAAACAA"


def test_the_demo_hides_its_raises_between_sampled_frames():
    demo = example("d01")
    arms = [frame["path"] for frame in demo.fields["frames"]]
    sampled = {i for w in helpers.clip_windows(demo.fields) for i in w["sampled_indices"]}
    assert sampled == {0, 2, 4, 6, 8}
    assert len(arms) == 9
    assert demo.id not in load_labels(RECIPE)


def test_every_gold_label_decodes_and_highlights_carry_an_onset():
    labels = load_labels(RECIPE)
    scored = {e.id for e in examples() if e.split in ("validation", "test")}
    assert set(labels) == scored
    for label in labels.values():
        helpers.decode_label(label)
        transition, seconds = helpers.clip_gold(label)
        assert seconds is None
        if transition == helpers.HIGHLIGHT:
            assert 0.0 <= label["event"]["seconds"] <= 4.0


QUIET = {"reaction": 0, "scene_change": 0}
CUT = {"reaction": 0, "scene_change": 2}
HIDDEN = {"reaction": "indeterminate", "scene_change": "indeterminate"}


def gold(windows, transition, **event):
    return {"windows": windows, "event": {"transition": transition, **event}}


@pytest.mark.parametrize(
    "bad",
    [
        {"event": {"transition": "highlight", "seconds": 1.0}},
        {"windows": [], "event": {"transition": "no_highlight"}},
        {"windows": [{"reaction": 0}], "event": {"transition": "no_highlight"}},
        {"windows": [{"reaction": 4, "scene_change": 0}], "event": {"transition": "no_highlight"}},
        {"windows": [{"reaction": 0, "scene_change": 0}], "event": {"transition": "highlight"}},
        {
            "windows": [{"reaction": 0, "scene_change": 0}],
            "event": {"transition": "no_highlight", "seconds": 1.0},
        },
        {"windows": [{"reaction": 0, "scene_change": 0}], "event": {"transition": "opened"}},
    ],
)
def test_unknown_or_malformed_gold_is_not_silently_normalized(bad):
    with pytest.raises(ValueError):
        helpers.decode_label(bad)


@pytest.mark.parametrize("seconds", [True, False, "1.0", None, float("nan"), float("inf"), -0.5])
def test_a_highlight_onset_must_be_finite_non_negative_non_boolean_seconds(seconds):
    with pytest.raises(ValueError):
        helpers.decode_label(gold([CUT], "highlight", seconds=seconds))


@pytest.mark.parametrize("seconds", [0, 0.0, 1, 3.5])
def test_a_valid_onset_is_accepted_only_on_a_highlight(seconds):
    label = gold([CUT], "highlight", seconds=seconds)
    assert helpers.decode_label(label) is label
    for windows, transition in (([QUIET], "no_highlight"), ([HIDDEN], "indeterminate")):
        with pytest.raises(ValueError):
            helpers.decode_label(gold(windows, transition, seconds=seconds))


@pytest.mark.parametrize(
    "windows, transition, extra",
    [
        ([QUIET], "highlight", {"seconds": 1.0}),
        ([HIDDEN], "highlight", {"seconds": 1.0}),
        ([CUT], "no_highlight", {}),
        ([CUT], "indeterminate", {}),
        ([CUT, HIDDEN], "indeterminate", {}),
        ([QUIET, HIDDEN], "no_highlight", {}),
        ([HIDDEN], "no_highlight", {}),
        ([QUIET], "indeterminate", {}),
    ],
)
def test_an_event_that_disagrees_with_the_window_levels_is_rejected(windows, transition, extra):
    with pytest.raises(ValueError, match="disagrees"):
        helpers.decode_label(gold(windows, transition, **extra))


def test_events_that_agree_with_the_window_levels_are_accepted():
    for windows, transition, extra in (
        ([QUIET, QUIET], "no_highlight", {}),
        ([CUT, QUIET], "highlight", {"seconds": 0.5}),
        ([CUT, HIDDEN], "highlight", {"seconds": 0.5}),
        ([QUIET, HIDDEN], "indeterminate", {}),
    ):
        label = gold(windows, transition, **extra)
        assert helpers.decode_label(label) is label


def test_window_gold_needs_only_the_window_levels():
    assert helpers.window_events([QUIET, CUT, HIDDEN]) == [
        helpers.NONE,
        helpers.CANDIDATE,
        helpers.INDETERMINATE,
    ]
    for bad in ([], {}, [{"reaction": 0}], [{"reaction": True, "scene_change": 0}]):
        with pytest.raises(ValueError):
            helpers.window_events(bad)
    for label in load_labels(RECIPE).values():
        assert helpers.window_gold(label) == helpers.window_events(label["windows"])


@pytest.mark.parametrize("count", [3, 5])
def test_a_score_answer_with_missing_or_extra_levels_goes_to_review(count):
    window = helpers.clip_windows(fields())[0]
    probabilities = [0.05, 0.15, 0.8] if count == 3 else [0.5, 0.3, 0.1, 0.05, 0.05]
    other = ScoreAnswer.from_probabilities(
        probabilities, [f"level {i}" for i in range(count)], Provenance.synthetic()
    )
    assert len(other.probabilities) == count
    assert 0 <= other.score <= helpers.LEVELS - 1  # the range check alone would accept it
    assert helpers.route(window, result(2, 2), 0.0).accepted
    for name in helpers.SIGNALS:
        bad = {**result(2, 2), name: other}
        routed = helpers.route(window, bad, 0.0)
        assert not routed.accepted and routed.prediction == helpers.REVIEW
        assert routed.reason == "missing or invalid score"


def test_notebook_objective_is_target_accuracy_and_calls_the_tested_logger():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    source = "".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    rule = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    assert "target_accuracy=1.0" in "".join(rule["source"])
    assert "min_coverage" not in source
    declared = json.loads((RECIPE / "side_effects.json").read_text("utf-8"))["sites"]
    assert source.count("helpers.log_clip(") == declared["helpers.log_clip"]


def scratch_generator(folder, frames=()):
    """A scratch copy of the generator holding the first row's listed frame files only, loaded
    by path so its HERE is the scratch folder. Returns the module and the first row's names."""
    folder.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (folder / name).write_bytes((RECIPE / name).read_bytes())
    spec = importlib.util.spec_from_file_location(
        f"recipe92_scratch_{folder.name}", folder / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = [Path(module.image_path(module.ROWS[0][0], i)).name for i in range(module.FRAMES)]
    (folder / "assets").mkdir()
    for index in frames:
        shutil.copyfile(RECIPE / "assets" / names[index], folder / "assets" / names[index])
    return module, names


def recompressed(picture):
    """Save the picture again at compression level 1: the same RGB pixels in other PNG bytes."""
    with Image.open(io.BytesIO(picture.read_bytes())) as original:
        buffer = io.BytesIO()
        original.save(buffer, format="PNG", compress_level=1)
    picture.write_bytes(buffer.getvalue())
    return buffer.getvalue()


def folder_bytes(folder):
    files = [p for p in folder.rglob("*") if p.is_file()]
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in files}


def test_equal_pixels_in_other_bytes_are_kept_and_hashed_without_a_write(tmp_path, monkeypatch):
    """One actual row in a scratch copy, with a noncanonical encoder forced so the result does
    not depend on the Pillow running the test. The retained bytes stay in the folder, the
    manifest hash describes them, nothing is written, and each file is read once."""
    module, names = scratch_generator(tmp_path / "keep", range(9))
    picture = tmp_path / "keep" / "assets" / names[0]
    committed = picture.read_bytes()
    planted = recompressed(picture)
    assert planted != committed
    assert synthetic_images.png_pixels_equal(planted, committed)
    manifest = {
        e["path"]: e
        for e in json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))["assets"]
    }
    monkeypatch.setattr(synthetic_images, "bytes_are_canonical", lambda: False)
    reads, real_read_bytes = [], Path.read_bytes

    def counting_read_bytes(self):
        if self.parent.name == "assets":
            reads.append(self.name)
        return real_read_bytes(self)

    def refused_write_bytes(self, data):
        raise AssertionError(f"unexpected write of {self}")

    with monkeypatch.context() as guard:
        guard.setattr(Path, "read_bytes", counting_read_bytes)
        guard.setattr(Path, "write_bytes", refused_write_bytes)
        entries = {e["path"]: e for e in module.build_assets(module.ROWS[:1])}
    assert sorted(reads) == sorted(names)
    assert picture.read_bytes() == planted
    first = f"assets/{names[0]}"
    assert entries[first]["sha256"] == hashlib.sha256(planted).hexdigest()
    assert entries[first]["sha256"] != manifest[first]["sha256"]
    assert {**entries[first], "sha256": manifest[first]["sha256"]} == manifest[first]
    for name in names[1:]:
        assert entries[f"assets/{name}"] == manifest[f"assets/{name}"]

    # Explicit replacement writes the script's own serialization, and the hash describes it.
    replaced = {e["path"]: e for e in module.build_assets(module.ROWS[:1], overwrite=True)}
    buffer = io.BytesIO()
    module.draw_frame(module.frame_condition(module.ROWS[0], 0), 0).save(buffer, format="PNG")
    assert picture.read_bytes() == buffer.getvalue()
    assert replaced[first]["sha256"] == hashlib.sha256(buffer.getvalue()).hexdigest()


@pytest.mark.parametrize(
    ("case", "canonical", "reason"),
    [
        ("same pixels, other bytes", True, "canonical encoder"),
        ("different picture", False, "pixels differ"),
    ],
)
def test_equal_pixels_refusal_leaves_earlier_files_unwritten(
    tmp_path, monkeypatch, case, canonical, reason
):
    """The refusal comes at the last frame, after the earlier ones were prepared and before any
    write: the absent first frame is not created and every existing file keeps its bytes."""
    module, names = scratch_generator(tmp_path / "refuse", range(1, 9))
    folder = tmp_path / "refuse"
    later = folder / "assets" / names[-1]
    if case == "different picture":
        Image.new("RGB", (400, 300), "white").save(later)
    else:
        recompressed(later)
    monkeypatch.setattr(synthetic_images, "bytes_are_canonical", lambda: canonical)
    before = folder_bytes(folder)
    with pytest.raises(ValueError, match="--overwrite-assets") as refused:
        module.build_assets(module.ROWS[:1])
    assert reason in str(refused.value)
    assert not (folder / "assets" / names[0]).exists()
    assert folder_bytes(folder) == before


def test_equal_pixels_unreadable_committed_path_is_a_clear_refusal(tmp_path):
    module, names = scratch_generator(tmp_path / "unreadable")
    folder = tmp_path / "unreadable"
    (folder / "assets" / names[0]).mkdir()
    before = folder_bytes(folder)
    with pytest.raises(ValueError, match="cannot read assets/"):
        module.build_assets(module.ROWS[:1])
    assert folder_bytes(folder) == before


def test_windows_crlf_default_newline_still_writes_the_committed_text(tmp_path, monkeypatch):
    """Windows writes CRLF for text unless the call sets newline="\\n". Simulate that default,
    then run main(): every generated text file must be the committed bytes."""
    module, _names = scratch_generator(tmp_path / "windows")
    folder = tmp_path / "windows"
    shutil.rmtree(folder / "assets")
    shutil.copytree(RECIPE / "assets", folder / "assets")
    real_write_text = Path.write_text

    def windows_write_text(self, data, encoding=None, errors=None, newline=None):
        if newline is None:
            data, newline = data.replace("\n", "\r\n"), "\n"
        return real_write_text(self, data, encoding=encoding, errors=errors, newline=newline)

    monkeypatch.setattr(Path, "write_text", windows_write_text)
    probe = tmp_path / "probe.txt"
    probe.write_text("a\n", encoding="utf-8")
    assert probe.read_bytes() == b"a\r\n"
    probe.write_text("a\n", encoding="utf-8", newline="\n")
    assert probe.read_bytes() == b"a\n"
    monkeypatch.setattr(sys, "argv", [str(folder / "build_fixtures.py")])
    module.main()
    for name in ("inputs.jsonl", "labels.jsonl", "responses.json"):
        generated, committed = (root / "fixtures" / name for root in (folder, RECIPE))
        assert generated.read_bytes() == committed.read_bytes()
    assert (folder / "assets-manifest.json").read_bytes() == (
        RECIPE / "assets-manifest.json"
    ).read_bytes()
