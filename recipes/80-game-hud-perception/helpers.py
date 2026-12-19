"""Python's half of recipe 80: the request Jev sees, the questions and the game-agent rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the images, the questions and the rules come from one place.

Jev answers two narrow questions about one screenshot of an invented deck-building game: a
``Choice`` on whether the requested HUD element is there once, not at all, or more than once, and
a ``Box`` for where it is. Both go in one request, because neither question needs the other's
answer to be built. Python decides afterwards whether the rectangle may be used, converts it to
pixels, applies the game's rules from its own game state (never from numbers read off the
screen) and records a simulated action or a review. Nothing touches a real game or input.
"""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Box, Choice
from jev_cookbook.evaluation import evaluate_outcomes, select_confidence_threshold
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import (
    box_confidence,
    box_iou,
    gold_box,
    image_asset,
    image_reference,
    image_request_profile,
    localization_report,
    normalized_box,
    normalized_to_pixels,
    preflight_image_request,
    resolve_asset_path,
)

# No ``from __future__ import annotations`` here: load_helpers removes this module from
# ``sys.modules``, so typing.get_type_hints cannot resolve postponed annotations on a dataclass.

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

LOCATED, ABSENT, REVIEW = "located", "absent", "review"  # what localization_report counts
PRESENCE_OPTIONS = ("present", "absent", "ambiguous")
IOU_TARGET = 0.5

# The game's own rules table, owned by Python. A card's cost and the player's energy come from
# here and from the example's game state, never from digits read off the screenshot.
CARD_COSTS = {"JAB": 1, "BRACE": 1, "SURGE": 2, "PARRY": 0, "VOLLEY": 2}
ACTIONS = {
    "card": "simulate_play_card",
    "action_button": "simulate_press_button",
    "energy_meter": "simulate_inspect_energy",
    "enemy_indicator": "simulate_target_enemy",
}


def describe(kind: str, name: str | None) -> str:
    """The requested element in words, built by Python from its kind and name."""
    if kind == "energy_meter":
        return (
            "the energy meter, the round gauge that shows the player's current and maximum energy"
        )
    if kind == "card":
        return f"the card titled {name} in the player's hand"
    if kind == "action_button":
        return f"the {name} button"
    if kind == "enemy_indicator":
        return f"the {name} intent indicator shown above an enemy"
    raise ValueError(f"unknown element kind {kind!r}")


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one example: what Jev sees and the image that goes with it.

    The state holds only the screenshot's reference, once. The capture identifier, the element
    kind and the game state stay with Python; the requested element is described in each
    question's instructions.
    """
    asset = image_asset(fields["image"], root=ROOT)
    reference = image_reference(asset)
    return {"screenshot": reference}, {reference: asset}


def build_questions(fields: dict[str, Any]) -> dict[str, Any]:
    """The presence ``Choice`` and the ``Box`` for one requested element, asked together."""
    target = describe(fields["kind"], fields.get("name"))
    return {
        "presence": Choice(
            instructions=(
                "The image `screenshot` is a screenshot of a deck-building game's interface. "
                f"Does {target} appear in it once, not at all, or more than once?"
            ),
            criteria={
                "present": (
                    "Exactly one visible element fits the description, even if part of it is "
                    "covered."
                ),
                "absent": (
                    "No visible element fits the description. An element of a different kind "
                    "that only looks similar does not fit."
                ),
                "ambiguous": (
                    "Two or more visible elements fit the description equally well, so the one "
                    "meant cannot be told apart."
                ),
            },
        ),
        "location": Box(
            instructions=(
                f"Locate {target} in the image `screenshot`. Return the visible outer rectangle "
                "of the element itself."
            )
        ),
    }


def image_decide(backend: Any, state: dict, questions: dict, assets: dict) -> Any:
    """Check the aggregate image size before the request, then decide."""
    preflight_image_request(image_request_profile(state, questions, assets))
    return backend.decide(state, questions, assets=assets)


@dataclass(frozen=True)
class Observation:
    """The two answers from one request: the presence Choice and the Box."""

    presence: Any
    location: Any


def observe(backend: Any, fields: dict[str, Any]) -> Observation:
    """One request per screenshot: the presence Choice and the Box together."""
    state, assets = build_request(fields)
    result = image_decide(backend, state, build_questions(fields), assets)
    return Observation(result["presence"], result["location"])


@dataclass(frozen=True)
class Policy:
    """The two thresholds, chosen on validation and frozen before the test split."""

    presence: float
    box: float

    def __post_init__(self) -> None:
        for name, value in (("presence", self.presence), ("box", self.box)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} threshold must be between 0 and 1, got {value!r}")


@dataclass(frozen=True)
class Localized:
    """What Python decided about perception: a rectangle, an absence, or a review."""

    capture: str
    kind: str
    box: dict[str, float] | None
    reason: str

    @property
    def outcome(self) -> tuple[str, dict[str, float] | None]:
        """The pair ``jev_cookbook.vision.localization_report`` takes for this example."""
        return (self.kind, self.box)


def locate(capture: str, observation: Observation, policy: Policy) -> Localized:
    """Use the rectangle only when the presence Choice confidently says ``present``.

    A presence answer whose confidence is below the frozen threshold goes to review, never to
    absent. A confident ``absent`` is the answer that nothing matches, and the rectangle the
    same request returned is discarded. A confident ``ambiguous`` goes to review, because a
    simulated action needs one target. Only a confident ``present`` lets the rectangle through,
    and then only with a valid rectangle whose own confidence reaches the frozen Box threshold.
    """
    presence = observation.presence
    if presence.choice not in PRESENCE_OPTIONS:
        return Localized(capture, REVIEW, None, "unknown presence option")
    if presence.confidence < policy.presence:
        return Localized(capture, REVIEW, None, "confidence below the threshold")
    if presence.choice == "absent":
        return Localized(capture, ABSENT, None, "the requested element is absent")
    if presence.choice == "ambiguous":
        return Localized(capture, REVIEW, None, "ambiguous target: more than one element fits")
    answer = observation.location
    if answer is None:
        return Localized(capture, REVIEW, None, "no rectangle was returned")
    try:
        confidence = box_confidence(answer)
    except ValueError:
        return Localized(capture, REVIEW, None, "the rectangle's confidence is invalid")
    if confidence is None:
        return Localized(capture, REVIEW, None, "the rectangle has no confidence")
    if confidence < policy.box:
        return Localized(capture, REVIEW, None, "confidence below the threshold")
    try:
        box = normalized_box(answer)
    except (TypeError, ValueError, KeyError):
        return Localized(capture, REVIEW, None, "the rectangle is invalid")
    return Localized(capture, LOCATED, box, "confident present answer and rectangle")


def dimensions(fields: dict[str, Any]) -> tuple[int, int]:
    """The image's real pixel size, read from the file, never from a model's answer."""
    with Image.open(resolve_asset_path(fields["image"], root=ROOT)) as picture:
        return picture.size


@dataclass(frozen=True)
class Plan:
    """The game-agent rule's decision for a located element: an action, or none and why."""

    action: str | None
    reason: str
    point: tuple[int, int] | None = None


def plan_action(fields: dict[str, Any], localized: Localized, size: tuple[int, int]) -> Plan:
    """Apply the game's rules to a located element; nothing is planned for any other outcome.

    The pixel point is the centre of the rectangle converted with the image's real size. A card
    may be played only when the game state's energy covers the cost in ``CARD_COSTS``: both
    numbers belong to Python, so no question asks Jev to read or compare them.
    """
    if localized.kind != LOCATED or localized.box is None:
        return Plan(None, f"nothing to act on: {localized.kind}")
    width, height = size
    left, top, right, bottom = normalized_to_pixels(localized.box, width, height)
    point = ((left + right - 1) // 2, (top + bottom - 1) // 2)
    kind = fields["kind"]
    if kind == "card":
        cost = CARD_COSTS[fields["name"]]
        energy = fields["game"]["energy"]
        if energy < cost:
            return Plan(
                None, f"not enough energy: the card costs {cost}, energy is {energy}", point
            )
    return Plan(ACTIONS[kind], "game rules allow it", point)


def evidence(observation: Observation) -> dict[str, Any]:
    """Both typed answers, kept with every simulated write so a reader can see why."""
    found = {"presence": observation.presence.to_dict()}
    if observation.location is not None:
        found["location"] = observation.location.to_dict()
    return found


def simulate(
    example: Any,
    observation: Observation,
    policy: Policy,
    actions: ActionLog | None = None,
    reviews: ReviewQueue | None = None,
) -> tuple[Localized, Plan, ActionLog, ReviewQueue]:
    """Decide one example and apply it: a simulated action, a review, or nothing.

    A review goes to the ``ReviewQueue`` with its reason. A located element the game rules allow
    becomes one ``ActionLog`` entry (``executed`` is always False). An absent element, and a
    located card the player cannot afford, write nothing: no action was taken.
    """
    actions = ActionLog() if actions is None else actions
    reviews = ReviewQueue() if reviews is None else reviews
    fields = example.fields
    localized = locate(fields["capture"], observation, policy)
    plan = plan_action(fields, localized, dimensions(fields))
    if localized.kind == REVIEW:
        reviews.submit(
            {"example": example.id, "capture": fields["capture"]},
            localized.reason,
            answer=evidence(observation),
        )
    elif plan.action is not None:
        actions.record(
            plan.action,
            {
                "example": example.id,
                "capture": fields["capture"],
                "element": describe(fields["kind"], fields.get("name")),
                "point": list(plan.point),
            },
            answer=evidence(observation),
            rule="presence present + confidence gates + game rules",
        )
    return localized, plan, actions, reviews


# --- choosing the thresholds on validation ------------------------------------------------------


def presence_rows(examples, observations, labels):
    """``(correct, confidence)`` for each example's presence Choice against its gold presence."""
    return [
        (
            observations[e.id].presence.choice == labels[e.id]["presence"],
            observations[e.id].presence.confidence,
        )
        for e in examples
    ]


def box_rows(examples, observations, labels):
    """``(correct, confidence)`` for rectangles on uniquely present validation targets.

    Only a ``present`` gold target has one rectangle a simulated action could use. A rectangle
    is correct when its IoU with the gold box is at least ``IOU_TARGET``. A rectangle reported
    with no confidence cannot pass the gate, so it is left out of the choice of threshold.
    """
    rows = []
    for e in examples:
        gold = labels[e.id]
        answer = observations[e.id].location
        if gold["presence"] != "present" or answer is None:
            continue
        confidence = box_confidence(answer)
        if confidence is None:
            continue
        rows.append((box_iou(answer, gold_box(gold["target"])) >= IOU_TARGET, confidence))
    return rows


def select_policy(examples, observations, labels) -> Policy:
    """Freeze both thresholds on validation: the lowest confidence at which every call is right."""
    if not examples or any(e.split != "validation" for e in examples):
        raise ValueError("policy selection requires only validation examples")
    presence = presence_rows(examples, observations, labels)
    rectangles = box_rows(examples, observations, labels)
    if not rectangles:
        raise ValueError("no validation rectangle with a confidence; cannot freeze a Box gate")
    presence_threshold = select_confidence_threshold(
        [ok for ok, _ in presence], [c for _, c in presence], target_accuracy=1.0
    )
    box_threshold = select_confidence_threshold(
        [ok for ok, _ in rectangles], [c for _, c in rectangles], target_accuracy=1.0
    )
    return Policy(presence_threshold, box_threshold)


# --- evaluation ---------------------------------------------------------------------------------


def success(localized: Localized, label: dict[str, Any]) -> bool:
    """Task success: absent for an absent target, review for an ambiguous one, and a rectangle
    with IoU at least ``IOU_TARGET`` for a target that is there once."""
    if label["presence"] == "absent":
        return localized.kind == ABSENT
    if label["presence"] == "ambiguous":
        return localized.kind == REVIEW
    if localized.kind != LOCATED:
        return False
    return box_iou(localized.box, gold_box(label["target"])) >= IOU_TARGET


def box_alone(capture: str, observation: Observation) -> Localized:
    """The baseline: trust every returned rectangle, with no presence Choice and no gate."""
    return Localized(capture, LOCATED, normalized_box(observation.location), "rectangle trusted")


def summarize(examples, outcomes, labels):
    """The localization report and the task figures, every example counted once.

    The localization report covers the targets that are there once or not at all. An ambiguous
    target has no single right rectangle, so it is left out of that report and counted on its
    own: there the right outcome is a review.
    """
    gold = [labels[e.id] for e in examples]
    decided = [outcomes[e.id] for e in examples]
    single = [(g, d) for g, d in zip(gold, decided, strict=True) if g["presence"] != "ambiguous"]
    spatial = localization_report(
        [g["target"] for g, _ in single], [d.outcome for _, d in single], iou_threshold=IOU_TARGET
    )
    ambiguous = [d for g, d in zip(gold, decided, strict=True) if g["presence"] == "ambiguous"]
    answered = [d.kind != REVIEW for d in decided]
    correct = [success(d, g) for d, g in zip(decided, gold, strict=True)]
    task = evaluate_outcomes(answered, correct)
    return spatial, {
        "N": len(gold),
        "ambiguous": len(ambiguous),
        "ambiguous_reviewed": sum(d.kind == REVIEW for d in ambiguous),
        "answered": sum(answered),
        "reviewed": len(gold) - sum(answered),
        "task_success": sum(correct) / len(gold),
        "coverage": task.coverage,
        "answered_accuracy": task.accuracy,
        "answered_risk": task.risk,
    }


def presence_report(examples, observations, labels, policy: Policy):
    """The presence Choice on its own: raw accuracy, the number of calls the confidence gate
    lets through, and their coverage, accuracy and risk (a gated call is a review)."""
    rows = presence_rows(examples, observations, labels)
    accepted = [c >= policy.presence for _, c in rows]
    correct = [ok for ok, _ in rows]
    return sum(correct) / len(rows), sum(accepted), evaluate_outcomes(accepted, correct)


# --- display ------------------------------------------------------------------------------------


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image to draw on."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def png_bytes(image: Image.Image) -> bytes:
    """``image`` as PNG bytes, for ``IPython.display.Image(data=..., format="png")``."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
