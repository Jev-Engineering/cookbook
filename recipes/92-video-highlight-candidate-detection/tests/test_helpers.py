"""Windows, sampling, routing, span mapping, baseline and replay identity tests."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import (
    AuditedBackend,
    Provenance,
    ScoreAnswer,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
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


def test_notebook_objective_is_target_accuracy_and_calls_the_tested_logger():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    source = "".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    rule = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    assert "target_accuracy=1.0" in "".join(rule["source"])
    assert "min_coverage" not in source
    declared = json.loads((RECIPE / "side_effects.json").read_text("utf-8"))["sites"]
    assert source.count("helpers.log_clip(") == declared["helpers.log_clip"]
