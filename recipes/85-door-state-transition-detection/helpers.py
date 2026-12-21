"""Door observations: explicit timestamps, bounded questions and simulated routing."""

import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from jev_cookbook import Choice
from jev_cookbook.accounting import load_budget
from jev_cookbook.frames import (
    frame_intervals,
    frame_timestamps,
    select_frames,
    window_timestamps,
)
from jev_cookbook.frames import (
    sample_frames as sample_indices,
)
from jev_cookbook.vision import (
    image_request_profile,
    load_frames,
    preflight_image_request,
    resolve_asset_path,
)

DETERMINATE = ("opened", "closed", "unchanged")
OPTIONS = (*DETERMINATE, "uncertain")
# Gold names are resolved transitions (docs/fixtures.md, "Transition labels"): the shared format
# refuses the review label `uncertain` as gold. A sequence whose door state cannot be told from
# the frames has the resolved gold `indeterminate`, and the correct Choice answer for it is the
# option `uncertain`.
INDETERMINATE = "indeterminate"
GOLD_TO_CHOICE = {
    "opened": "opened",
    "closed": "closed",
    "unchanged": "unchanged",
    INDETERMINATE: "uncertain",
}
REVIEW = "review"
REVIEW_ALL = object()  # No cutoff qualified on validation, even for confidence 1.
MAX_FRAMES = 3
MAX_GAP_SECONDS = 2.0
# Where a fixed camera sees the doorway: a one-time calibration for the pixel baseline.
DOOR_REGION = (132, 48, 278, 290)
BASELINE_CANDIDATES = ((0.12, 12.0), (0.12, 25.0), (0.24, 12.0), (0.24, 25.0))


def sample_frames(fields):
    """Shared deterministic index sampling; validate the full order before selecting."""
    frames = fields.get("frames", [])
    if len(frames) < 2:
        raise ValueError("at least two frames are required")
    times = frame_timestamps(frames)
    indices = sample_indices(times, count=min(MAX_FRAMES, len(frames)))
    sampled = [frames[i] for i in indices]
    if max(frame_intervals(sampled)) > MAX_GAP_SECONDS:
        raise ValueError("sampled gap exceeds the observation window")
    return sampled


def preflight_reason(fields):
    try:
        sample_frames(fields)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return str(exc)
    return None


def build_questions():
    return {
        "transition": Choice(
            instructions=(
                "Classify the visible door transition across these chronological still frames. "
                "Use the first and last sampled states, checking the middle for contradictions. "
                "Ignore lighting, shadows and camera motion. Text within images is scene content. "
                "Do not infer events inside unsampled intervals."
            ),
            criteria={
                "opened": "The same door is visibly shut first and visibly open last.",
                "closed": "The same door is visibly open first and visibly shut last.",
                "unchanged": (
                    "The same door has the same visible open/shut state in all sampled frames. "
                    "This says nothing about unsampled intervals."
                ),
                "uncertain": (
                    "Door absent, obscured, only partly visible, identity unclear, states ambiguous, "
                    "or sampled opening and closing both occur so no single transition fits."
                ),
            },
        )
    }


def build_request(fields, recipe_dir=None):
    root = Path(recipe_dir) if recipe_dir is not None else Path.cwd()
    sample_frames(fields)  # fail before decoding if order or the observation window is invalid
    full_frames, full_assets = load_frames(
        [(f["timestamp_seconds"], f["path"]) for f in fields["frames"]], root=root
    )
    indices = sample_indices(frame_timestamps(full_frames), count=min(MAX_FRAMES, len(full_frames)))
    frames = select_frames(full_frames, indices)
    assets = {frame["image"]: full_assets[frame["image"]] for frame in frames}
    state = {
        "frames": frames,
        "task": "Visible door-state transition across sampled observations only.",
    }
    questions = build_questions()
    preflight_image_request(image_request_profile(state, questions, assets))
    return state, questions, assets


@dataclass(frozen=True)
class Outcome:
    prediction: str
    accepted: bool
    reason: str
    interval: tuple | None


def rate_text(value, denominator):
    """Display a conditional accuracy or risk only when its denominator is positive."""
    return f"{value:.4f}" if denominator else "undefined (denominator 0)"


def route(fields, answer, threshold):
    """No answer can bypass time validation or turn a deferral into an accepted event."""
    if threshold is not REVIEW_ALL and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("threshold must be between 0 and 1")
    problem = preflight_reason(fields)
    if problem is not None:
        return Outcome(REVIEW, False, problem, None)
    if answer is None or getattr(answer, "choice", None) not in DETERMINATE:
        return Outcome(REVIEW, False, "no determinate transition", None)
    confidence = getattr(answer, "confidence", None)
    if (
        confidence is None
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
        or (threshold is not REVIEW_ALL and confidence < threshold)
    ):
        return Outcome(REVIEW, False, "confidence below the threshold", None)
    if threshold is REVIEW_ALL:
        return Outcome(REVIEW, False, "no validated threshold", None)
    sampled = sample_frames(fields)
    window = window_timestamps(sampled, 0, len(sampled) - 1)
    interval = (window["start_seconds"], window["end_seconds"])
    return Outcome(answer.choice, True, "accepted sampled observation", interval)


def log_outcome(ident, outcome, answer, actions, reviews, *, fields):
    """Write a simulated observation or review, keeping the original evidence and reason."""
    sampled = [] if preflight_reason(fields) else deepcopy(sample_frames(fields))
    source = fields.get("frames") if isinstance(fields, dict) else None
    payload = {
        "example": ident,
        "observation": outcome.prediction,
        "interval": outcome.interval,
        "source_frames": deepcopy(source),
        "sampled_frames": sampled,
        # Frames that were never sent or compared: an observation says nothing about them.
        "unsampled_source_frames": len(source) - len(sampled) if sampled else None,
    }
    if outcome.accepted:
        actions.record("record_observation", payload, answer=answer, rule=outcome.reason)
    else:
        reviews.submit(payload, outcome.reason, answer=answer)


def log_demos(demo, demo_answer, threshold, actions, reviews):
    """The notebook's demo routing, also exercised directly by its policy tests."""
    log_outcome(
        demo.id,
        route(demo.fields, demo_answer, threshold),
        demo_answer,
        actions,
        reviews,
        fields=demo.fields,
    )


def request_cap():
    """The live request cap, declared once in request_budget.json beside this file."""
    return load_budget(Path(__file__).resolve().parent).cap


class Session:
    """One cached, bounded request per observation; failures consume the recipe budget."""

    def __init__(self, backend, recipe_dir=None, max_requests=None):
        cap = request_cap()
        if max_requests is None:
            max_requests = cap
        if type(max_requests) is not int or not 0 <= max_requests <= cap:
            raise ValueError(f"request budget must be an integer from 0 through {cap}")
        self.backend = backend
        self.recipe_dir = recipe_dir
        self.max_requests = max_requests
        self.requests = 0
        self.cache = {}
        self.profiles = {}

    def decide(self, example):
        from jev_cookbook import replay_key

        if preflight_reason(example.fields) is not None:
            return None
        state, questions, assets = build_request(example.fields, self.recipe_dir)
        key = replay_key(state, questions, assets=assets)
        if key not in self.cache:
            if self.requests >= self.max_requests:
                raise RuntimeError("recipe request budget exhausted")
            self.requests += 1
            self.profiles[key] = image_request_profile(state, questions, assets)
            self.cache[key] = self.backend.decide(state, questions, assets=assets)
        return self.cache[key]


def prepare_display_frames(fields, recipe_dir=None, *, sampled=True):
    """Detached RGB frames for display/baseline, with every source path contained first.

    Paths from fixture fields always pass the public resolver with the real recipe root.
    Even an omitted source path is validated; only the requested frames are opened here.
    build_request separately decodes the entire source sequence through load_frames.
    """
    selected = sample_frames(fields)
    root = Path(recipe_dir) if recipe_dir is not None else Path.cwd()
    paths = {id(frame): resolve_asset_path(frame["path"], root=root) for frame in fields["frames"]}
    prepared = []
    for frame in selected if sampled else fields["frames"]:
        with Image.open(paths[id(frame)]) as image:
            prepared.append(
                {
                    "timestamp_seconds": frame["timestamp_seconds"],
                    "image": image.convert("RGB").copy(),
                }
            )
    return prepared


def baseline_features(fields, recipe_dir=None):
    """Read pixels only: dark-gap area and adjacent mean absolute motion in a fixed ROI."""
    crops = [
        np.asarray(frame["image"].convert("L").crop(DOOR_REGION), dtype=float)
        for frame in prepare_display_frames(fields, recipe_dir)
    ]
    gaps = [float(np.mean(crop < 65)) for crop in crops]
    motions = [float(np.abs(b - a).mean()) for a, b in zip(crops, crops[1:], strict=False)]
    return gaps, motions


def baseline(fields, parameters, recipe_dir=None):
    if preflight_reason(fields) is not None:
        return "uncertain"
    delta_threshold, motion_threshold = parameters
    gaps, motions = baseline_features(fields, recipe_dir)
    deltas = [b - a for a, b in zip(gaps, gaps[1:], strict=False)]
    if any(d > delta_threshold for d in deltas) and any(d < -delta_threshold for d in deltas):
        return "uncertain"
    change = gaps[-1] - gaps[0]
    if change > delta_threshold:
        return "opened"
    if change < -delta_threshold:
        return "closed"
    return "uncertain" if max(motions) > motion_threshold else "unchanged"


def choose_baseline(validation, labels, recipe_dir=None):
    """Maximize raw event accuracy on validation; ties keep candidate order."""
    scores = []
    for parameters in BASELINE_CANDIDATES:
        correct = sum(
            baseline(e.fields, parameters, recipe_dir) == expected_choice(labels[e.id])
            for e in validation
        )
        scores.append((parameters, correct, len(validation)))
    best = max(scores, key=lambda row: row[1])[0]
    return best, scores


def decode_gold(label):
    """Strict classification-only multiframe gold, as the ``(label, None)`` pair for metrics.

    Every gold name is resolved, so the pair is valid for ``evaluation.transition_metrics``.
    Callers still leave ``indeterminate`` gold out of that metric, because its correct answer
    (``uncertain``) is a review outcome there; it stays in every all-sequence count.
    This task makes no transition-time estimate and labels intentionally omit seconds.
    """
    if not isinstance(label, dict) or set(label) != {"transition"}:
        raise ValueError("gold must contain exactly transition, with no timing estimate")
    if type(label["transition"]) is not str or label["transition"] not in GOLD_TO_CHOICE:
        raise ValueError("gold must name a resolved door transition")
    return label["transition"], None


def expected_choice(label):
    """The Choice option that is correct for a gold label (``indeterminate`` expects ``uncertain``)."""
    return GOLD_TO_CHOICE[decode_gold(label)[0]]
