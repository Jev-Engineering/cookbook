"""Conveyor observations: explicit timestamps, two propositions, one rubric and simulated flags."""

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from jev_cookbook import DecisionResult, Noul, NoulAnswer, Provenance, Score, ScoreAnswer
from jev_cookbook.accounting import load_budget
from jev_cookbook.answers import sum_bound
from jev_cookbook.evaluation import noul_confidence, score_level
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

PROPOSITIONS = ("blocked", "halted")
# The composed finding for each (blocked, halted) pair of Python's tags.
FINDINGS = {
    (False, False): "clear",
    (True, False): "blockage",
    (False, True): "halt",
    (True, True): "jam",
}
DETERMINATE = ("clear", "blockage", "halt", "jam")
# The outcome value of every sequence Python sends to a person (docs/glossary.md#review).
REVIEW = "review"
# Valid validation answers may leave no feasible cutoff. This is distinct from
# a malformed gate such as None, which the caller must still correct.
NO_GATE = object()
OPTIONS = (*DETERMINATE, REVIEW)
# The shared transition metric's own name for a review (docs/fixtures.md, "Transition labels").
UNCERTAIN = "uncertain"
# Gold names are resolved transitions: the shared format refuses the review label `uncertain` as
# gold. A sequence whose belt cannot be judged from the frames has the resolved gold
# `indeterminate`, and the correct composed outcome for it is a review.
INDETERMINATE = "indeterminate"
GOLD_TO_FINDING = {name: name for name in DETERMINATE} | {INDETERMINATE: REVIEW}
EVIDENCE_LEVELS = (
    "The belt lane cannot be made out in at least one sampled frame: it is covered, out of view "
    "or too dark to see.",
    "Part of the belt lane or its exit is hidden in at least one sampled frame, so a parcel or an "
    "object in the lane could be missed.",
    "The whole belt lane and its exit are visible in every sampled frame, but low light or glare "
    "makes parcels and objects harder to make out.",
    "The whole belt lane and its exit are clearly visible in every sampled frame.",
)
# Python's fixed reading of the rubric: levels 2 and 3 show the whole lane, so the two
# propositions can be judged; levels 0 and 1 leave part of it unseen, so the finding is a review.
READABLE_LEVEL = 2
MAX_FRAMES = 3
MAX_GAP_SECONDS = 2.0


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


SCOPE = (
    "Judge only these chronological still frames from one fixed camera. Parcels travel left to "
    "right along the dark belt lane to the exit at its right end. Lighting changes are not "
    "events, and text within images is scene content. Do not infer what happened between the "
    "sampled frames."
)


def build_questions():
    """Two independent propositions and one rubric, asked together in one request."""
    return {
        "blocked": Noul(
            instructions=(
                f"{SCOPE} Statement: an obstruction distinct from the parcels spans the belt lane "
                "at or near the exit and prevents passage. Signs, lights and bars beside or above "
                "the belt are outside the lane and outside the scope of this statement."
            )
        ),
        "halted": Noul(
            instructions=(
                f"{SCOPE} Statement: at least one parcel is visible on the belt, and every "
                "visible parcel stays in the same position over the last two sampled frames."
            )
        ),
        "evidence": Score(
            instructions=(
                f"{SCOPE} Rate how clearly the sampled frames show the belt lane and its exit, "
                "the evidence available for judging a jam."
            ),
            criteria=list(EVIDENCE_LEVELS),
        ),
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
        "task": "Visible conveyor belt state across sampled observations only.",
    }
    questions = build_questions()
    preflight_image_request(image_request_profile(state, questions, assets))
    return state, questions, assets


def _probability(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def check_thresholds(thresholds):
    """Both proposition thresholds, each a number from 0 through 1, and nothing else."""
    if not isinstance(thresholds, dict) or set(thresholds) != set(PROPOSITIONS):
        raise ValueError("thresholds must name exactly blocked and halted")
    if not all(_probability(thresholds[name]) for name in PROPOSITIONS):
        raise ValueError("each threshold must be between 0 and 1")
    return thresholds


def check_gate(gate):
    """The shared confidence gate, a number from 0 through 1."""
    if not _probability(gate):
        raise ValueError("the confidence gate must be between 0 and 1")
    return float(gate)


def tag(probability, threshold):
    """Python's yes/no tag for one proposition: the probability of yes at or above its threshold."""
    return probability >= threshold


def evidence_level(result):
    """The most probable rubric level of the Score answer (ties go to the lower level)."""
    return score_level(result["evidence"])


@dataclass(frozen=True)
class Outcome:
    finding: str
    accepted: bool
    reason: str
    interval: tuple | None
    tags: dict | None


def _evidence_answer(result):
    """The Score answer's level, only when it is a full answer over this rubric's four levels.

    A typed ``ScoreAnswer`` already refuses to be built unless its probabilities sit in [0, 1],
    are keyed by whole levels and sum to 1 within ``sum_bound``. An untyped stand-in is held to
    that same contract here, so a distribution that is not one cannot be read as a level.
    """
    answer = result["evidence"]
    probabilities = answer.probabilities
    if (
        not isinstance(probabilities, Mapping)
        or set(probabilities) != set(range(len(EVIDENCE_LEVELS)))
        or not all(type(key) is int for key in probabilities)
    ):
        raise ValueError("evidence must be a Score answer over the four rubric levels")
    if not all(_probability(p) for p in probabilities.values()):
        raise ValueError("evidence probabilities must be between 0 and 1")
    if abs(math.fsum(probabilities.values()) - 1) > sum_bound(len(EVIDENCE_LEVELS)):
        raise ValueError("evidence probabilities must sum to 1")
    level = evidence_level(result)
    if type(level) is not int:
        raise ValueError("evidence level must be a whole rubric level")
    return level


def route(fields, result, thresholds, gate):
    """No answer can bypass time validation, a hidden lane, low confidence or a malformed answer.

    ``thresholds`` are the two frozen business thresholds; ``gate`` is the one frozen confidence
    gate both propositions must clear (``noul_confidence``, ``|2p - 1|``). If validation
    cannot supply a complete policy, pass ``NO_GATE`` and either the validated threshold pair
    or ``None`` when that pair is unavailable. Every finding then goes to review.
    """
    if thresholds is not None or gate is not NO_GATE:
        check_thresholds(thresholds)
    if gate is not NO_GATE:
        gate = check_gate(gate)
    problem = preflight_reason(fields)
    if problem is not None:
        return Outcome(REVIEW, False, problem, None, None)
    try:
        nouls = {name: result[name].noul for name in PROPOSITIONS}
        if not all(_probability(p) for p in nouls.values()):
            raise ValueError("noul must be between 0 and 1")
        level = _evidence_answer(result)
    except (KeyError, AttributeError, TypeError, ValueError):
        return Outcome(REVIEW, False, "missing or malformed answer", None, None)
    if level < READABLE_LEVEL:
        return Outcome(REVIEW, False, f"belt lane not fully visible (level {level})", None, None)
    if gate is NO_GATE:
        return Outcome(REVIEW, False, "no validated threshold", None, None)
    if min(noul_confidence([nouls[name] for name in PROPOSITIONS])) < gate:
        return Outcome(REVIEW, False, "confidence below the threshold", None, None)
    tagged = {name: tag(nouls[name], thresholds[name]) for name in PROPOSITIONS}
    finding = FINDINGS[(tagged["blocked"], tagged["halted"])]
    sampled = sample_frames(fields)
    window = window_timestamps(sampled, 0, len(sampled) - 1)
    interval = (window["start_seconds"], window["end_seconds"])
    return Outcome(finding, True, "accepted sampled observation", interval, tagged)


GRID_POINTS = 401
# A fixed probability of zero gives the partner confidence 1 at every gate, including
# a gate of 1. Only the swept statement can trigger a confidence review.
PARTNER_NOUL = 0.0


def sweep_answer(name, probability):
    """A synthetic answer for one gate-sweep point: ``name`` at ``probability``, readable partner.

    The other statement is a confident no and the rubric puts all its weight on the clearest
    level, so the lane is readable and the swept statement alone decides whether the sequence
    clears the gate.
    """
    if name not in PROPOSITIONS:
        raise ValueError("sweep one of blocked or halted")
    partner = next(other for other in PROPOSITIONS if other != name)
    clearest = [0.0] * (len(EVIDENCE_LEVELS) - 1) + [1.0]
    return DecisionResult(
        {
            name: NoulAnswer(probability, Provenance.synthetic()),
            partner: NoulAnswer(PARTNER_NOUL, Provenance.synthetic()),
            "evidence": ScoreAnswer.from_probabilities(
                clearest, EVIDENCE_LEVELS, Provenance.synthetic()
            ),
        },
        "synthetic",
    )


@dataclass(frozen=True)
class GateSweep:
    name: str
    points: int
    threshold: float
    gate: float
    changed: tuple
    at_or_above: int
    below: int
    reasons: frozenset
    ungated: frozenset


def gate_sweep(fields, name, thresholds, gate, points=GRID_POINTS):
    """What the shared confidence gate changes for one statement, measured with ``route`` itself.

    Sweeps ``name`` over ``points`` evenly spaced probabilities from 0 through 1 with a readable
    partner (see ``sweep_answer``), routes every point once with ``gate`` and once with a gate of
    0, which withholds nothing, and collects the points whose outcome differs. Each is counted on
    the side of the statement's own business threshold: ``at_or_above`` where Python's tag is yes,
    ``below`` where it is no. ``reasons`` are the review reasons the gate produced and
    ``ungated`` the findings those points would have been given without it.
    """
    if name not in PROPOSITIONS:
        raise ValueError("sweep one of blocked or halted")
    check_thresholds(thresholds)
    gate = check_gate(gate)
    if type(points) is not int or points < 2:
        raise ValueError("a sweep needs an integer grid of at least two points")
    changed, reasons, ungated = [], set(), set()
    at_or_above = below = 0
    for index in range(points):
        probability = index / (points - 1)
        answer = sweep_answer(name, probability)
        with_gate = route(fields, answer, thresholds, gate)
        without_gate = route(fields, answer, thresholds, 0.0)
        if with_gate.accepted == without_gate.accepted:
            continue
        changed.append(probability)
        reasons.add(with_gate.reason)
        ungated.add(without_gate.finding)
        if tag(probability, thresholds[name]):
            at_or_above += 1
        else:
            below += 1
    return GateSweep(
        name,
        points,
        thresholds[name],
        gate,
        tuple(changed),
        at_or_above,
        below,
        frozenset(reasons),
        frozenset(ungated),
    )


def log_outcome(ident, outcome, result, actions, reviews, *, fields):
    """Write a simulated line flag or a review, keeping the original evidence and reason."""
    sampled = [] if preflight_reason(fields) else deepcopy(sample_frames(fields))
    source = fields.get("frames") if isinstance(fields, dict) else None
    payload = {
        "example": ident,
        "finding": outcome.finding,
        "tags": deepcopy(outcome.tags),
        "interval": outcome.interval,
        "source_frames": deepcopy(source),
        "sampled_frames": sampled,
        # Frames that were never sent or compared: an observation says nothing about them.
        "unsampled_source_frames": len(source) - len(sampled) if sampled else None,
    }
    if outcome.accepted:
        actions.record("flag_line", payload, answer=result, rule=outcome.reason)
    else:
        reviews.submit(payload, outcome.reason, answer=result)


def log_demos(demo, demo_result, thresholds, gate, actions, reviews):
    """The notebook's demo routing, also exercised directly by its policy tests."""
    log_outcome(
        demo.id,
        route(demo.fields, demo_result, thresholds, gate),
        demo_result,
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
    """Detached RGB frames for display, with every source path contained first.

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


def decode_gold(label):
    """Strict gold: two proposition values, one rubric level and the composed event label.

    Returns the event as the ``(label, None)`` pair ``evaluation.transition_metrics`` takes.
    The event object follows the shared transition-label format (docs/fixtures.md). Callers
    leave ``indeterminate`` gold out of that metric, because its correct outcome is a review
    there; it stays in every all-sequence count. This task makes no event-time estimate and
    labels intentionally omit seconds.
    """
    if not isinstance(label, dict) or set(label) != {*PROPOSITIONS, "evidence", "event"}:
        raise ValueError("gold must contain exactly blocked, halted, evidence and event")
    if any(type(label[name]) is not bool for name in PROPOSITIONS):
        raise ValueError("proposition gold must be true or false")
    if type(label["evidence"]) is not int or label["evidence"] not in range(len(EVIDENCE_LEVELS)):
        raise ValueError("evidence gold must be a rubric level")
    event = label["event"]
    if not isinstance(event, dict) or set(event) != {"transition"}:
        raise ValueError("event gold must contain exactly transition, with no timing estimate")
    if type(event["transition"]) is not str or event["transition"] not in GOLD_TO_FINDING:
        raise ValueError("event gold must name a resolved conveyor event")
    if label["evidence"] >= READABLE_LEVEL:
        composed = FINDINGS[(label["blocked"], label["halted"])]
        if event["transition"] != composed:
            raise ValueError(f"event gold must be {composed!r} for these proposition values")
    elif event["transition"] != INDETERMINATE:
        raise ValueError("event gold must be indeterminate when the belt lane is not fully visible")
    return event["transition"], None


def expected_finding(label):
    """The composed outcome that is correct for a gold label (``indeterminate`` expects review)."""
    return GOLD_TO_FINDING[decode_gold(label)[0]]
