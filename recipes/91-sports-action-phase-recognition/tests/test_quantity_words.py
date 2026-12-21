"""Check the counts in the lesson against the windows and images readers replay."""

import json
from collections import Counter
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def test_attempts_and_standalone_windows_in_each_scored_split():
    phases = ("preparation", "execution", "recovery")
    assert helpers.PHASES == phases
    assert set(helpers.OPTIONS) - {"unrecognized"} == set(phases)
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    for split in ("validation", "test"):
        windows = [e for e in examples if e.split == split]
        assert sum(e.fields.get("attempt") is not None for e in windows) == 6
        assert sum(e.fields.get("attempt") is None for e in windows) == 6
        attempts = helpers.attempts_of(windows)
        assert len(attempts) == 2
        for members in attempts.values():
            ordered = sorted(members, key=lambda e: e.fields["frames"][0]["timestamp_seconds"])
            assert tuple(helpers.decode_gold(labels[e.id])[0] for e in ordered) == phases


def test_phase_kinds_in_the_sampled_straddles_and_demo():
    # The manifest records the poses used to draw the PNGs, independent of the replay answer.
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    pose = {entry["path"]: entry["parameters"]["pose_kind"] for entry in manifest["assets"]}
    windows = {e.id: e.fields for e in load_inputs(RECIPE)}
    for ident, expected in (
        ("v09", {"prep", "exec"}),
        ("t09", {"exec", "rec"}),
        ("d01", {"prep", "exec", "rec"}),
    ):
        sampled = helpers.sample_frames(windows[ident])
        assert {pose[frame["path"]] for frame in sampled} == expected


def test_most_requests_use_four_frames_and_only_two_are_short():
    sizes = {e.id: len(helpers.sample_frames(e.fields)) for e in load_inputs(RECIPE)}
    assert Counter(sizes.values()) == {4: 23, 3: 2}
    assert {name for name, size in sizes.items() if size == 3} == {"v11", "t11"}


def test_dribble_returns_to_the_same_two_ball_positions():
    fields = next(e.fields for e in load_inputs(RECIPE) if e.id == "t07")
    centres = [ball for _, ball in helpers.baseline_features(fields, RECIPE)]
    assert all(ball is not None for ball in centres)
    positions = [tuple(ball) for ball in centres]
    assert len(set(positions)) == 2
    assert positions == positions[:2] * 2
