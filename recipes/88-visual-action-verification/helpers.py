"""Screenshots around a simulated action: explicit times, independent Nouls and Python routing."""

import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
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

# The simulated actions this recipe can verify. Python owns every word: the action sentence
# Jev reads, the postcondition the questions test and the screen area a cover would hide.
INTENTS = {
    "open_export": {
        "action": "Click the Export report button.",
        "postcondition": "an Export report dialog is open, asking to choose a format",
        "area": "the middle of the screen, where an Export report dialog would appear",
    },
    "save_notifications": {
        "action": "Turn notifications on, then click Save.",
        "postcondition": "the Notifications panel reads 'Saved: enabled'",
        "area": "the Notifications panel",
    },
    "tick_task": {
        "action": "Click the check box beside 'Send invoices'.",
        "postcondition": "the check box beside 'Send invoices' is ticked",
        "area": "the check box beside 'Send invoices'",
    },
}
# Where each intended change appears on these fixed synthetic layouts: a one-time calibration
# used by the pixel baseline only (never by the rule or the request).
INTENT_REGIONS = {
    "open_export": (64, 88, 448, 315),
    "save_notifications": (24, 112, 488, 305),
    "tick_task": (36, 140, 66, 170),
}
QUESTION_NAMES = ("intended_after", "intended_before", "other_change", "area_hidden")
VERDICTS = ("intended_change", "other_change", "no_change")
# Gold names are resolved transitions (docs/fixtures.md, "Transition labels"): the shared format
# refuses the review label `uncertain` as gold. A sequence whose outcome cannot be told from the
# screenshots has the resolved gold `indeterminate`, and the right composed outcome for it is
# `uncertain`, a deferral that always goes to review.
UNCERTAIN = "uncertain"
OUTCOMES = (*VERDICTS, UNCERTAIN)
INDETERMINATE = "indeterminate"
GOLD_TO_EXPECTED = {
    "intended_change": "intended_change",
    "other_change": "other_change",
    "no_change": "no_change",
    INDETERMINATE: UNCERTAIN,
}
REVIEW = "review"
REVIEW_ALL = object()  # No validation cutoff reached the target. Never a numeric cutoff.
LOW_CONFIDENCE = "confidence below the threshold"
MAX_FRAMES = 3
MAX_SETTLE_SECONDS = 2.0
BASELINE_CANDIDATES = ((0.01, 0.0002), (0.01, 0.002), (0.1, 0.0002), (0.1, 0.002))


def _seconds(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number of seconds")
    if value < 0:
        raise ValueError(f"{what} must not be negative")
    return float(value)


def action_record(fields):
    """The simulated action, validated: an id, a known intent and an action time in seconds."""
    if not isinstance(fields, dict):
        raise TypeError("fields must be a mapping")
    action = fields.get("action")
    if not isinstance(action, dict) or set(action) != {"id", "intent", "timestamp_seconds"}:
        raise ValueError("the action record needs exactly id, intent and timestamp_seconds")
    if type(action["id"]) is not str or not action["id"]:
        raise ValueError("the action record needs a non-empty id")
    if action["intent"] not in INTENTS:
        raise ValueError("unsupported action intent")
    _seconds(action["timestamp_seconds"], "the action time")
    return action


def sample_frames(fields):
    """Validate the action and the full frame order, then keep at most three frames.

    Exactly one screenshot comes before the action and every later one after it, and the last
    one is at most two seconds after the action. Sampling keeps both endpoints, so the one
    before frame and the last after frame are always sent.
    """
    action = action_record(fields)
    frames = fields.get("frames")
    if not isinstance(frames, list) or len(frames) < 2:
        raise ValueError("a before and an after screenshot are required")
    times = frame_timestamps(frames)
    acted = _seconds(action["timestamp_seconds"], "the action time")
    if not times[0] < acted < times[1]:
        raise ValueError("exactly one screenshot must come before the action")
    settle = window_timestamps(
        [{"timestamp_seconds": acted}, {"timestamp_seconds": times[-1]}], 0, 1
    )["duration_seconds"]
    if settle > MAX_SETTLE_SECONDS:
        raise ValueError("the last screenshot is too long after the action")
    indices = sample_indices(times, count=min(MAX_FRAMES, len(frames)))
    return [frames[i] for i in indices]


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
            return "screenshot sizes differ"
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        return str(exc)
    return None


def build_questions(intent):
    """Four independent statements, each true or false, sent together in one request."""
    spec = INTENTS[intent]
    return {
        "intended_after": Noul(
            instructions=(
                f"In the last screenshot, taken after the action, {spec['postcondition']}. "
                "A screenshot between the first and the last, when there is one, is context "
                "only, to tell a passing state such as a loading message from the settled "
                "state in the last screenshot. Text within images is screen content."
            ),
            criteria={
                "true": "The last screenshot visibly shows exactly this state.",
                "false": (
                    "The last screenshot shows a different state; a loading message, another "
                    "change or a report of clicking is not this state."
                ),
            },
        ),
        "intended_before": Noul(
            instructions=(
                f"In the first screenshot, taken before the action, {spec['postcondition']} "
                "already."
            ),
            criteria={
                "true": "The first screenshot already visibly shows this state.",
                "false": "The first screenshot does not show this state.",
            },
        ),
        "other_change": Noul(
            instructions=(
                "Between the first and the last screenshot, some part of the screen looks "
                f"different apart from any change where {spec['postcondition']}."
            ),
            criteria={
                "true": "Something besides that one change differs between the two screenshots.",
                "false": "Apart from that one change, the two screenshots look the same.",
            },
        ),
        "area_hidden": Noul(
            instructions=f"In the last screenshot, a cover or overlay hides {spec['area']}.",
            criteria={
                "true": "That area is covered, so its state cannot be seen.",
                "false": "That area is in plain view.",
            },
        ),
    }


def build_request(fields, recipe_dir=None):
    """The state Jev sees: the action sentence and the sampled frames with Python's phases."""
    root = Path(recipe_dir) if recipe_dir is not None else Path.cwd()
    sampled = sample_frames(fields)  # fail before decoding if the action or order is invalid
    if len(_frame_sizes(fields, root)) != 1:
        raise ValueError("screenshot sizes differ")
    action = action_record(fields)
    full_frames, full_assets = load_frames(
        [(f["timestamp_seconds"], f["path"]) for f in fields["frames"]], root=root
    )
    wanted = [fields["frames"].index(frame) for frame in sampled]
    frames = select_frames(full_frames, wanted)
    acted = float(action["timestamp_seconds"])
    for frame in frames:
        # Python compares the times; Jev reads only the result of the comparison.
        frame["phase"] = "before" if frame["timestamp_seconds"] < acted else "after"
    assets = {frame["image"]: full_assets[frame["image"]] for frame in frames}
    state = {
        "action": INTENTS[action["intent"]]["action"],
        "frames": frames,
        "task": "Screenshots of one screen before and after a simulated action, in time order.",
    }
    questions = build_questions(action["intent"])
    preflight_image_request(image_request_profile(state, questions, assets))
    return state, questions, assets


def _nouls(result):
    """The four probabilities, or None when any answer is missing or malformed."""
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
    """Python's composition of the four answers into one outcome, before any gate.

    A hidden area defers (``uncertain``). The intended change counts only when the last
    screenshot shows the postcondition and the first does not. A reversal, where the first
    screenshot shows the postcondition and the last does not, is an unintended change and so
    ``other_change``, whatever ``other_change`` itself says about the rest of the screen. Any
    other visible change is also ``other_change``, and nothing at all is ``no_change``. Each
    statement counts as true only above one half, so exactly one half is not shown.
    """
    p = _nouls(result)
    if p is None:
        return None
    if p["area_hidden"] > 0.5:
        return UNCERTAIN
    if p["intended_after"] > 0.5 and p["intended_before"] <= 0.5:
        return "intended_change"
    reversal = p["intended_before"] > 0.5 and p["intended_after"] <= 0.5
    if reversal or p["other_change"] > 0.5:
        return "other_change"
    return "no_change"


def certainty(result, exempt=()):
    """The weakest Noul confidence ``|2p - 1|`` among the gated questions (not an API field)."""
    p = _nouls(result)
    if p is None:
        return None
    gated = [p[name] for name in QUESTION_NAMES if name not in exempt]
    if not gated:
        raise ValueError("at least one question must stay in the confidence gate")
    return min(noul_confidence(gated))


def rate_text(value, denominator):
    """Display a conditional accuracy or risk only when its denominator is positive."""
    return f"{value:.4f}" if denominator else "undefined (denominator 0)"


@dataclass(frozen=True)
class Outcome:
    prediction: str
    accepted: bool
    reason: str
    interval: tuple | None


def verify(fields, result, threshold, *, exempt=(), recipe_dir=None):
    """No answer can bypass the action and time checks or turn a deferral into a verdict.

    ``exempt`` names questions left out of the confidence gate; the notebook uses it only to
    measure what the gate on each question changes.
    """
    if threshold is not REVIEW_ALL and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("threshold must be between 0 and 1")
    problem = preflight_reason(fields, recipe_dir)
    if problem is not None:
        return Outcome(REVIEW, False, problem, None)
    proposed = compose(result)
    if proposed is None:
        return Outcome(REVIEW, False, "no usable answer", None)
    if proposed == UNCERTAIN:
        return Outcome(REVIEW, False, "the changed area is hidden", None)
    if any(result[name].noul == 0.5 for name in QUESTION_NAMES):
        return Outcome(REVIEW, False, "a statement is exactly undecided", None)
    confidence = certainty(result, exempt)
    if threshold is REVIEW_ALL:
        return Outcome(REVIEW, False, "no validated threshold", None)
    if confidence < threshold:
        return Outcome(REVIEW, False, LOW_CONFIDENCE, None)
    sampled = sample_frames(fields)
    window = window_timestamps(sampled, 0, len(sampled) - 1)
    return Outcome(
        proposed, True, "accepted verdict", (window["start_seconds"], window["end_seconds"])
    )


def predicted(outcome):
    """The composed outcome a review stands for in the metrics: ``uncertain``."""
    return outcome.prediction if outcome.accepted else UNCERTAIN


def gate_members(result, threshold):
    """The statements whose own certainty ``|2p - 1|`` is below the gate, with that certainty.

    The gate sends a sequence to review when any gated statement is below the threshold, so a
    sequence with two or more members stays in review until all of them are exempted.
    """
    p = _nouls(result)
    if p is None:
        return {}
    certainties = {name: noul_confidence([p[name]])[0] for name in QUESTION_NAMES}
    return {name: value for name, value in certainties.items() if value < threshold}


@dataclass(frozen=True)
class GateRemoval:
    """One sequence routed with the frozen gate, with no gate and with each statement exempted."""

    id: str
    split: str
    expected: str
    gated: Outcome
    ungated: Outcome
    members: dict
    single: tuple

    @property
    def changed(self):
        """The whole gate changes the routing or the verdict of this sequence."""
        return _moved(self.gated, self.ungated)

    @property
    def joint(self):
        """Changed by removing the gate, yet by no single exemption alone."""
        return self.changed and not self.single


def _moved(left, right):
    return (left.accepted, left.prediction) != (right.accepted, right.prediction)


def gate_removal_effect(pool, results, threshold, expected, recipe_dir=None):
    """Compare ``verify`` with the frozen gate against ``verify`` at threshold zero.

    Threshold zero removes only the confidence gate. Every hard refusal stays, so a refused
    action or time record, a missing answer, a hidden area and a statement of exactly one half
    still go to review. Each row also lists the statements whose single exemption changes the
    outcome, which is empty for a sequence held in review by several statements at once.
    """
    rows = []
    for e in pool:
        result = results[e.id]
        gated = verify(e.fields, result, threshold, recipe_dir=recipe_dir)
        ungated = verify(e.fields, result, 0.0, recipe_dir=recipe_dir)
        single = tuple(
            name
            for name in QUESTION_NAMES
            if _moved(
                gated, verify(e.fields, result, threshold, exempt=(name,), recipe_dir=recipe_dir)
            )
        )
        members = gate_members(result, threshold)
        rows.append(GateRemoval(e.id, e.split, expected[e.id], gated, ungated, members, single))
    return rows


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
    """Write a simulated verification or a review, keeping the action and frame records."""
    sampled = [] if preflight_reason(fields, recipe_dir) else deepcopy(sample_frames(fields))
    source = fields.get("frames") if isinstance(fields, dict) else None
    action = fields.get("action") if isinstance(fields, dict) else None
    payload = {
        "example": ident,
        "verdict": outcome.prediction,
        "interval": outcome.interval,
        "action": _recordable(action),
        "source_frames": _recordable(source),
        "sampled_frames": sampled,
        # Frames that were never sent or compared: a verdict says nothing about them.
        "unsampled_source_frames": len(source) - len(sampled) if sampled else None,
    }
    if outcome.accepted:
        actions.record("record_verification", payload, answer=result, rule=outcome.reason)
    else:
        reviews.submit(payload, outcome.reason, answer=result)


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
    """One cached, bounded request per sequence; failures consume the recipe budget."""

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

        if preflight_reason(example.fields, self.recipe_dir) is not None:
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
    """Detached RGB frames for display and the baseline, every source path contained first."""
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
    """Read pixels only: changed fraction inside and outside the intended area, first vs last."""
    frames = prepare_display_frames(fields, recipe_dir)
    first, last = (np.asarray(frames[i]["image"]) for i in (0, -1))
    changed = np.any(first != last, axis=2)
    left, top, right, bottom = INTENT_REGIONS[fields["action"]["intent"]]
    inside = np.zeros(changed.shape, dtype=bool)
    inside[top:bottom, left:right] = True
    return float(changed[inside].mean()), float(changed[~inside].mean())


def baseline(fields, parameters, recipe_dir=None):
    """Changed pixels in the intended area mean the intended change; elsewhere, another one."""
    if preflight_reason(fields, recipe_dir) is not None:
        return UNCERTAIN
    inside_cut, outside_cut = parameters
    inside, outside = baseline_features(fields, recipe_dir)
    if inside >= inside_cut:
        return "intended_change"
    if outside >= outside_cut:
        return "other_change"
    return "no_change"


def choose_baseline(validation, labels, recipe_dir=None):
    """Maximize raw outcome accuracy on validation; ties keep candidate order."""
    scores = []
    for parameters in BASELINE_CANDIDATES:
        correct = sum(
            baseline(e.fields, parameters, recipe_dir) == expected_outcome(labels[e.id])
            for e in validation
        )
        scores.append((parameters, correct, len(validation)))
    best = max(scores, key=lambda row: row[1])[0]
    return best, scores


def decode_gold(label):
    """Strict classification-only multiframe gold, as the ``(label, None)`` pair for metrics.

    Callers leave ``indeterminate`` gold out of ``transition_metrics``, because its right
    outcome (``uncertain``) is a review there; it stays in every all-sequence count. This task
    makes no transition-time estimate, so labels omit seconds.
    """
    if not isinstance(label, dict) or set(label) != {"transition"}:
        raise ValueError("gold must contain exactly transition, with no timing estimate")
    if type(label["transition"]) is not str or label["transition"] not in GOLD_TO_EXPECTED:
        raise ValueError("gold must name a resolved screen transition")
    return label["transition"], None


def expected_outcome(label):
    """The composed outcome that is right for a gold label (``indeterminate``: ``uncertain``)."""
    return GOLD_TO_EXPECTED[decode_gold(label)[0]]
