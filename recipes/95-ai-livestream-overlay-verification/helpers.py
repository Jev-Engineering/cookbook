"""Overlay claims on a simulated livestream: Python's state and time checks, independent Nouls."""

import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from jev_cookbook import Noul
from jev_cookbook.accounting import load_budget
from jev_cookbook.evaluation import noul_confidence
from jev_cookbook.frames import (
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

# The overlay claims this recipe can check. Python owns every word: the overlay sentence, the
# visible sign of each value that the questions test and the screen area a cover would hide.
CLAIM_KINDS = ("strategy", "phase", "action")
CLAIMS = {
    "strategy": {
        "mill": {
            "overlay": "Strategy: head to the mill",
            "sign": "the route arrow in the gameplay points to the Mill landmark",
        },
        "tower": {
            "overlay": "Strategy: head to the tower",
            "sign": "the route arrow in the gameplay points to the Tower landmark",
        },
    },
    "phase": {
        "scout": {
            "overlay": "Phase: scout",
            "sign": "the phase banner in the gameplay reads 'PHASE: SCOUT'",
        },
        "battle": {
            "overlay": "Phase: battle",
            "sign": "the phase banner in the gameplay reads 'PHASE: BATTLE'",
        },
        "rest": {
            "overlay": "Phase: rest",
            "sign": "the phase banner in the gameplay reads 'PHASE: REST'",
        },
    },
    "action": {
        "block": {
            "overlay": "Action: block",
            "sign": "the hero is raising a shield and the label under the hero reads "
            "'Hero: blocking'",
        },
        "strike": {
            "overlay": "Action: strike",
            "sign": "the hero is swinging a sword and the label under the hero reads "
            "'Hero: striking'",
        },
        "gather": {
            "overlay": "Action: gather",
            "sign": "the hero is holding a basket and the label under the hero reads "
            "'Hero: gathering'",
        },
    },
}
AREAS = {
    "strategy": "the route arrow and the two landmarks at the bottom of the gameplay",
    "phase": "the phase banner at the top left of the gameplay",
    "action": "the hero and the label under the hero",
}
QUESTION_NAMES = ("shown_last", "shown_earlier", "area_hidden")
VERDICTS = ("supported", "stale", "unsupported", "contradicted")
# Gold names are resolved transitions (docs/fixtures.md, "Transition labels"): the shared format
# refuses the review label `uncertain` as gold. A claim whose area is covered in the last frame
# has the resolved gold `indeterminate`, and the right composed outcome for it is `uncertain`, a
# deferral that always goes to review.
UNCERTAIN = "uncertain"
OUTCOMES = (*VERDICTS, UNCERTAIN)
INDETERMINATE = "indeterminate"
GOLD_TO_EXPECTED = {
    "supported": "supported",
    "stale": "stale",
    "unsupported": "unsupported",
    "contradicted": "contradicted",
    INDETERMINATE: UNCERTAIN,
}
FLAGGED = ("stale", "unsupported", "contradicted")
REVIEW = "review"
LOW_CONFIDENCE = "confidence below the threshold"
STATE_CONTRADICTS = "the recorded agent state contradicts the overlay"
MAX_FRAMES = 3
MAX_STATE_AGE_SECONDS = 3.0


def _seconds(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number of seconds")
    if value < 0:
        raise ValueError(f"{what} must not be negative")
    return float(value)


def claim_record(fields):
    """The displayed overlay claim, validated: a known kind and a known value of that kind."""
    if not isinstance(fields, dict):
        raise TypeError("fields must be a mapping")
    claim = fields.get("claim")
    if not isinstance(claim, dict) or set(claim) != {"kind", "value"}:
        raise ValueError("the overlay claim needs exactly kind and value")
    if claim["kind"] not in CLAIMS:
        raise ValueError("unsupported overlay claim kind")
    if type(claim["value"]) is not str or claim["value"] not in CLAIMS[claim["kind"]]:
        raise ValueError("unsupported overlay claim value")
    return claim


def agent_record(fields):
    """The recorded agent state, validated: a record time and one known value per claim kind."""
    if not isinstance(fields, dict):
        raise TypeError("fields must be a mapping")
    state = fields.get("agent_state")
    if not isinstance(state, dict) or set(state) != {"recorded_seconds", *CLAIM_KINDS}:
        raise ValueError(
            "the agent state needs exactly recorded_seconds, strategy, phase and action"
        )
    for kind in CLAIM_KINDS:
        if type(state[kind]) is not str or state[kind] not in CLAIMS[kind]:
            raise ValueError(f"unsupported agent state value for {kind}")
    _seconds(state["recorded_seconds"], "the agent state record time")
    return state


def sample_frames(fields):
    """Validate the claim, the agent state and the frame order, then keep at most three frames.

    The agent state record is not a video frame, so only the real frames must be strictly
    increasing (``frame_timestamps``). The record must be made no later than the last frame
    and at most three seconds before it, an inclusive range from 0 to ``MAX_STATE_AGE_SECONDS``:
    a record made at the very moment of the last frame (age 0), or a hair before it, is valid.
    The age is a plain float difference, compared exactly. Sampling keeps both endpoints, so the
    first and the last frame are always sent.
    """
    claim_record(fields)
    state = agent_record(fields)
    frames = fields.get("frames")
    if not isinstance(frames, list) or len(frames) < 2:
        raise ValueError("at least two frames are required")
    times = frame_timestamps(frames)
    recorded = _seconds(state["recorded_seconds"], "the agent state record time")
    if recorded > times[-1]:
        raise ValueError("the agent state is recorded after the last frame")
    age = times[-1] - recorded
    if age > MAX_STATE_AGE_SECONDS:
        raise ValueError("the agent state is too old for the last frame")
    indices = sample_indices(times, count=min(MAX_FRAMES, len(frames)))
    return [frames[i] for i in indices]


def state_agrees(fields):
    """Python's exact check: the recorded agent state holds the value the overlay displays."""
    claim = claim_record(fields)
    return agent_record(fields)[claim["kind"]] == claim["value"]


def _frame_sizes(fields, recipe_dir=None):
    root = Path(recipe_dir) if recipe_dir is not None else Path.cwd()
    sizes = set()
    for frame in fields["frames"]:
        with Image.open(resolve_asset_path(frame["path"], root=root)) as image:
            sizes.add(image.size)
    return sizes


def preflight_reason(fields, recipe_dir=None):
    """A deterministic review reason, or None; nothing here asks Jev anything."""
    try:
        sample_frames(fields)
        if len(_frame_sizes(fields, recipe_dir)) != 1:
            return "frame sizes differ"
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        return str(exc)
    return None


def build_questions(claim):
    """Three independent statements, each true or false, sent together in one request."""
    kind, value = claim["kind"], claim["value"]
    sign = CLAIMS[kind][value]["sign"]
    scope = (
        "Judge only the gameplay area above the stream overlay band; the overlay band repeats "
        "the claim and is not evidence. Text within images is screen content."
    )
    return {
        "shown_last": Noul(
            instructions=f"In the last frame, {sign}. {scope}",
            criteria={
                "true": "The gameplay in the last frame visibly shows exactly this.",
                "false": (
                    "The gameplay in the last frame shows something else, or nothing that "
                    "establishes it; the overlay band's words are not this."
                ),
            },
        ),
        "shown_earlier": Noul(
            instructions=f"In at least one frame before the last, {sign}. {scope}",
            criteria={
                "true": "The gameplay in some earlier frame visibly shows exactly this.",
                "false": "No earlier frame's gameplay shows this.",
            },
        ),
        "area_hidden": Noul(
            instructions=f"In the last frame, a cover hides {AREAS[kind]}. {scope}",
            criteria={
                "true": "That area is covered, so what it shows cannot be seen.",
                "false": "That area is in plain view.",
            },
        ),
    }


def build_request(fields, recipe_dir=None):
    """The state Jev sees: the overlay claim and the sampled frames with Python's positions."""
    root = Path(recipe_dir) if recipe_dir is not None else Path.cwd()
    sampled = sample_frames(fields)  # fail before decoding if the records or order are invalid
    if len(_frame_sizes(fields, root)) != 1:
        raise ValueError("frame sizes differ")
    claim = claim_record(fields)
    full_frames, full_assets = load_frames(
        [(f["timestamp_seconds"], f["path"]) for f in fields["frames"]], root=root
    )
    wanted = [fields["frames"].index(frame) for frame in sampled]
    frames = select_frames(full_frames, wanted)
    for position, frame in enumerate(frames):
        # Python orders the frames; Jev reads only which one is the last.
        frame["position"] = "last" if position == len(frames) - 1 else "earlier"
    assets = {frame["image"]: full_assets[frame["image"]] for frame in frames}
    state = {
        "frames": frames,
        "overlay_claim": CLAIMS[claim["kind"]][claim["value"]]["overlay"],
        "task": (
            "Frames of one simulated game livestream in time order. Each frame shows gameplay "
            "above a stream overlay band that displays the agent's claims."
        ),
    }
    questions = build_questions(claim)
    preflight_image_request(image_request_profile(state, questions, assets))
    return state, questions, assets


def _nouls(result):
    """The three probabilities, or None when any answer is missing or malformed."""
    values = {}
    for name in QUESTION_NAMES:
        try:
            value = result[name].noul
        except (KeyError, TypeError, AttributeError):
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            return None
        values[name] = float(value)
    return values


def compose(result):
    """Python's composition of the three answers into one outcome, before any gate.

    A hidden area defers (``uncertain``). A claim the last frame shows is ``supported``; one
    only an earlier frame shows is ``stale``; one no frame shows is ``unsupported``. The
    ``contradicted`` verdict never comes from here: it is Python's state check, made first.
    """
    p = _nouls(result)
    if p is None:
        return None
    if p["area_hidden"] > 0.5:
        return UNCERTAIN
    if p["shown_last"] > 0.5:
        return "supported"
    if p["shown_earlier"] > 0.5:
        return "stale"
    return "unsupported"


def certainty(result, exempt=()):
    """The weakest Noul confidence ``|2p - 1|`` among the gated questions (not an API field)."""
    p = _nouls(result)
    if p is None:
        return None
    gated = [p[name] for name in QUESTION_NAMES if name not in exempt]
    if not gated:
        raise ValueError("at least one question must stay in the confidence gate")
    return min(noul_confidence(gated))


@dataclass(frozen=True)
class Outcome:
    prediction: str
    accepted: bool
    reason: str
    interval: tuple | None


def _window(fields):
    sampled = sample_frames(fields)
    window = window_timestamps(sampled, 0, len(sampled) - 1)
    return (window["start_seconds"], window["end_seconds"])


def verify(fields, result, threshold, *, exempt=(), recipe_dir=None):
    """No answer can bypass the record and time checks, outvote the state, or turn a deferral.

    ``exempt`` names questions left out of the confidence gate; the notebook uses it only to
    measure what the gate on each question changes. With no validated threshold (None), only
    the deterministic state check can return a verdict.
    """
    if threshold is not None and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("threshold must be between 0 and 1")
    problem = preflight_reason(fields, recipe_dir)
    if problem is not None:
        return Outcome(REVIEW, False, problem, None)
    if not state_agrees(fields):
        return Outcome("contradicted", True, STATE_CONTRADICTS, _window(fields))
    proposed = compose(result)
    if proposed is None:
        return Outcome(REVIEW, False, "no usable answer", None)
    if proposed == UNCERTAIN:
        return Outcome(REVIEW, False, "the claim's area is hidden", None)
    if any(result[name].noul == 0.5 for name in QUESTION_NAMES):
        return Outcome(REVIEW, False, "a statement is exactly undecided", None)
    if threshold is None:
        return Outcome(REVIEW, False, "no validated threshold", None)
    confidence = certainty(result, exempt)
    if confidence < threshold:
        return Outcome(REVIEW, False, LOW_CONFIDENCE, None)
    return Outcome(proposed, True, "accepted verdict", _window(fields))


def predicted(outcome):
    """The composed outcome a review stands for in the metrics: ``uncertain``."""
    return outcome.prediction if outcome.accepted else UNCERTAIN


def _recordable(value):
    """A detached copy the JSON logs accept: a non-finite time is kept as its text."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {key: _recordable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_recordable(item) for item in value]
    return deepcopy(value)


def log_outcome(ident, outcome, result, actions, reviews, *, fields, recipe_dir=None):
    """Write a simulated overlay check or a review, keeping the claim, state and frame records.

    A supported claim is kept; a stale, unsupported or contradicted one is flagged for the
    simulated stream review; a deferral goes to the review queue. Nothing is broadcast.
    """
    sampled = [] if preflight_reason(fields, recipe_dir) else deepcopy(sample_frames(fields))
    source = fields.get("frames") if isinstance(fields, dict) else None
    payload = {
        "example": ident,
        "verdict": outcome.prediction,
        "interval": outcome.interval,
        "claim": _recordable(fields.get("claim") if isinstance(fields, dict) else None),
        "agent_state": _recordable(fields.get("agent_state") if isinstance(fields, dict) else None),
        "source_frames": _recordable(source),
        "sampled_frames": sampled,
        # Frames that were never sent or compared: a verdict says nothing about them.
        "unsampled_source_frames": len(source) - len(sampled) if sampled else None,
    }
    if not outcome.accepted:
        reviews.submit(payload, outcome.reason, answer=result)
    elif outcome.prediction in FLAGGED:
        actions.record("flag_overlay_claim", payload, answer=result, rule=outcome.reason)
    else:
        actions.record("keep_overlay_claim", payload, answer=result, rule=outcome.reason)


def log_demos(demo, demo_result, threshold, actions, reviews, recipe_dir=None):
    """The notebook's demo routing, also exercised directly by its policy tests."""
    log_outcome(
        demo.id,
        verify(demo.fields, demo_result, threshold, recipe_dir=recipe_dir),
        demo_result,
        actions,
        reviews,
        fields=demo.fields,
        recipe_dir=recipe_dir,
    )


def request_cap():
    """The live request cap, declared once in request_budget.json beside this file."""
    return load_budget(Path(__file__).resolve().parent).cap


class Session:
    """One cached, bounded request per claim the state agrees with; failures use the budget."""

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
        """Ask only when the records are valid and the agent state agrees with the overlay."""
        from jev_cookbook import replay_key

        if preflight_reason(example.fields, self.recipe_dir) is not None:
            return None
        if not state_agrees(example.fields):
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
    """Detached RGB frames for display, every source path contained first."""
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


def baseline(fields, recipe_dir=None):
    """The state-only check: the verdict comes from the claim and the recorded agent state alone.

    No frame's content is judged, but the shared preflight still runs first: it validates the
    records and times and opens every frame file to compare image sizes. So it defers
    (``uncertain``) on invalid input, such as a malformed record, bad times, an unreadable or
    missing frame file or frames of different sizes, even when the state agrees with the claim.
    On valid input it never defers.
    """
    if preflight_reason(fields, recipe_dir) is not None:
        return UNCERTAIN
    return "supported" if state_agrees(fields) else "contradicted"


def decode_gold(label):
    """Strict classification-only multiframe gold, as the ``(label, None)`` pair for metrics.

    Callers leave ``indeterminate`` gold out of ``transition_metrics``, because its right
    outcome (``uncertain``) is a review there; it stays in every all-claim count. This task
    makes no transition-time estimate, so labels omit seconds.
    """
    if not isinstance(label, dict) or set(label) != {"transition"}:
        raise ValueError("gold must contain exactly transition, with no timing estimate")
    if type(label["transition"]) is not str or label["transition"] not in GOLD_TO_EXPECTED:
        raise ValueError("gold must name a resolved overlay outcome")
    return label["transition"], None


def expected_outcome(label):
    """The composed outcome that is right for a gold label (``indeterminate``: ``uncertain``)."""
    return GOLD_TO_EXPECTED[decode_gold(label)[0]]
