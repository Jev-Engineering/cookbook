"""Python's half of recipe 79: the request Jev sees, the questions and the rules.

Jev answers three narrow questions about one drawn engineering diagram: is the named component
there, is it the only symbol that fits its kind and tag, and where is it. Python decides whether
the rectangle may be used, converts its normalized edges to pixels, draws the annotation and
records it in a simulated markup log. The fixture generator, the notebook and the tests all load
this file with ``jev_cookbook.load_helpers``, so the drawings, the questions and the rules come
from one place.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Box, BoxAnswer, Noul, NoulAnswer, Provenance
from jev_cookbook.evaluation import evaluate_outcomes, noul_confidence, select_confidence_threshold
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import (
    box_confidence,
    box_iou,
    draw_boxes,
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
NOUL_NAMES = ("present", "unique")
IOU_TARGET = 0.50
# The component kinds a request may name. Python owns this list; a fixture naming anything else
# is refused before a request is built.
KINDS = ("gate valve", "check valve", "pressure gauge", "flange")


@dataclass(frozen=True)
class Policy:
    """The two settings frozen on validation: the Noul probability bound and the Box gate.

    ``noul`` is the probability bound ``(1 + g) / 2`` of the Noul confidence gate ``g``: a Noul
    answer is settled only when its probability is at or above ``noul`` or at or below
    ``1 - noul``. ``box`` is the lowest Box confidence whose rectangle may be used.
    """

    noul: float
    box: float

    def __post_init__(self):
        if not 0.5 <= self.noul <= 1 or not 0 <= self.box <= 1:
            raise ValueError("invalid policy thresholds")

    @property
    def noul_gate(self) -> float:
        """The confidence ``|2p - 1|`` a Noul answer needs, derived from the probability bound."""
        return noul_confidence([self.noul])[0]


@dataclass(frozen=True)
class Observation:
    """The typed answers of the one request about one drawing."""

    judgments: dict
    location: Any


@dataclass(frozen=True)
class Outcome:
    """What Python decided: a rectangle (normalized and in pixels), an absence, or a review."""

    status: str
    reason: str
    box: dict | None = None
    pixels: tuple | None = None

    @property
    def report_pair(self) -> tuple:
        """The pair ``jev_cookbook.vision.localization_report`` takes for this example."""
        return (self.status, self.box)


def request_data(fields: dict, recipe_dir: Path = ROOT) -> tuple[dict, dict]:
    """``(state, assets)`` for one example: the drawing's reference, the kind and the tag.

    The fixture names the image by a path relative to the recipe; Python loads it with
    ``image_asset`` and puts its content-derived reference in the state once, so the request
    carries one copy of the picture. The drawing number, the path and the gold label stay with
    Python.
    """
    if fields["kind"] not in KINDS:
        raise ValueError(f"unknown component kind {fields['kind']!r}")
    asset = image_asset(fields["image"], root=recipe_dir)
    reference = image_reference(asset)
    state = {"drawing": reference, "kind": fields["kind"], "tag": fields["tag"]}
    return state, {reference: asset}


def noul_questions() -> dict:
    """The two independent propositions about one drawing, each worded so that yes is acted on."""
    return {
        "present": Noul(
            instructions=(
                "The engineering diagram in `drawing` shows a symbol of the component kind in "
                "`kind` whose tag label reads exactly the text in `tag`."
            )
        ),
        "unique": Noul(
            instructions=(
                "Exactly one symbol in the engineering diagram in `drawing` is of the component "
                "kind in `kind` and carries the tag in `tag`; no second symbol matches both the "
                "kind and the tag."
            )
        ),
    }


def build_questions(state: dict) -> dict:
    """Independent questions about one drawing share a single request.

    The two propositions and the rectangle do not depend on one another's answers, so they are
    asked together. The Box describes the concrete target in its instructions (a Box has no
    criteria), naming both the kind and the tag so that only one symbol fits; Python decides
    afterwards whether the rectangle may be used.
    """
    return {
        **noul_questions(),
        "component_box": Box(
            instructions=(
                f"Locate the single {state['kind']} symbol tagged {state['tag']!r} in the "
                "engineering diagram. Return the rectangle around the symbol itself, excluding "
                "its tag label and the pipe line on either side of it."
            )
        ),
    }


def image_decide(backend, state: dict, questions: dict, assets: dict):
    """Check the aggregate image size before the request."""
    preflight_image_request(image_request_profile(state, questions, assets))
    return backend.decide(state, questions, assets=assets)


def observe(backend, fields: dict, recipe_dir: Path = ROOT) -> Observation:
    """One request per drawing: the two Noul propositions and the Box together."""
    state, assets = request_data(fields, recipe_dir)
    answers = image_decide(backend, state, build_questions(state), assets).answers
    return Observation({name: answers[name] for name in NOUL_NAMES}, answers["component_box"])


def classify_noul(answer, gate: float):
    """``True`` or ``False`` for one proposition, or ``None`` when its confidence is below gate."""
    if noul_confidence([answer.noul])[0] < gate:
        return None
    return answer.noul > 0.5


def first_gate(judgments: dict, bound: float, *, ungated: str | None = None):
    """Settle presence and uniqueness before any rectangle may be used.

    Returns an ``Outcome`` when the drawing is decided here (absent, or a review), or ``None``
    when the rectangle may be checked next. ``bound`` is the frozen probability bound; the gate
    named by ``ungated`` is removed (gate 0), which the notebook uses to measure what each gate
    changes.
    """
    gate = noul_confidence([bound])[0]
    present = classify_noul(judgments["present"], 0.0 if ungated == "present" else gate)
    if present is None:
        return Outcome(REVIEW, "confidence below the threshold")
    if not present:
        if judgments["unique"].noul > 0.5:
            return Outcome(REVIEW, "absence conflicts with a unique match")
        return Outcome(ABSENT, "component judged absent")
    unique = classify_noul(judgments["unique"], 0.0 if ungated == "unique" else gate)
    if unique is None:
        return Outcome(REVIEW, "confidence below the threshold")
    if not unique:
        return Outcome(REVIEW, "more than one symbol fits the kind and tag")
    return None


def to_pixels(edges, size: tuple) -> tuple:
    """Validated normalized edges to ``(box, (left, top, right, bottom))`` in pixels.

    Raises ``ValueError`` for a reversed, empty, nonfinite or out-of-image rectangle, or for
    image dimensions that are not positive integers; nothing is clamped into a plausible box.
    """
    box = normalized_box(edges)
    width, height = size
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("invalid image dimensions")
    left, top, right, bottom = normalized_to_pixels(box, width, height)
    if left >= right or top >= bottom:
        raise ValueError("box has no pixel area")
    return box, (left, top, right, bottom)


def use_box(answer, threshold: float, size: tuple) -> Outcome:
    """Accept a rectangle only with a reported confidence at or above ``threshold``."""
    if answer is None:
        return Outcome(REVIEW, "box answer missing")
    try:
        confidence = box_confidence(answer)
    except ValueError:
        return Outcome(REVIEW, "box confidence invalid")
    if confidence is None:
        return Outcome(REVIEW, "box confidence unavailable")
    if confidence < threshold:
        return Outcome(REVIEW, "confidence below the threshold")
    try:
        box, pixels = to_pixels(answer.box, size)
    except (TypeError, ValueError, KeyError):
        return Outcome(REVIEW, "box outside image bounds or invalid")
    return Outcome(LOCATED, "all gates passed", box, pixels)


def route(observation: Observation, policy: Policy, size: tuple) -> Outcome:
    """Presence and uniqueness first, then the Box gate, then the pixel conversion."""
    blocked = first_gate(observation.judgments, policy.noul)
    if blocked is not None:
        return blocked
    return use_box(observation.location, policy.box, size)


def box_only(observation: Observation, policy: Policy, size: tuple) -> Outcome:
    """The baseline without the Noul questions: the frozen Box gate alone decides.

    It has no presence or uniqueness check, so it never answers absent: a confident rectangle
    around a decoy is used as if it were the component.
    """
    return use_box(observation.location, policy.box, size)


def dimensions(fields: dict, recipe_dir: Path = ROOT) -> tuple:
    """Read the actual image dimensions; never trust a size supplied by a model."""
    with Image.open(resolve_asset_path(fields["image"], root=recipe_dir)) as image:
        return image.size


def open_image(fields: dict, recipe_dir: Path = ROOT) -> Image.Image:
    """The drawing as an RGB Pillow image to draw on."""
    with Image.open(resolve_asset_path(fields["image"], root=recipe_dir)) as picture:
        return picture.convert("RGB")


def annotate(image: Image.Image, outcome: Outcome, tag: str) -> Image.Image:
    """Draw the located rectangle on a copy of the drawing; any other outcome draws nothing."""
    if outcome.status != LOCATED:
        return image.copy()
    return draw_boxes(image, {tag: outcome.box})


def evidence(observation: Observation) -> dict:
    """Every typed answer of the request, kept with the markup or the review."""
    kept = {name: answer.to_dict() for name, answer in observation.judgments.items()}
    if observation.location is not None:
        kept["component_box"] = observation.location.to_dict()
    return kept


def mark_up(example, observation, policy, recipe_dir=ROOT, markups=None, reviews=None):
    """Decide one drawing and write the simulated result; nothing touches a real drawing.

    A located component is recorded in the ``ActionLog`` as a proposed markup with its pixel
    rectangle (``executed=False``); a review goes to the ``ReviewQueue`` with its reason; a
    confident absence writes nothing, because nothing was found to mark.
    """
    markups = ActionLog() if markups is None else markups
    reviews = ReviewQueue() if reviews is None else reviews
    outcome = route(observation, policy, dimensions(example.fields, recipe_dir))
    if outcome.status == LOCATED:
        markups.record(
            "annotate_drawing",
            {
                "example": example.id,
                "drawing": example.fields["drawing"],
                "kind": example.fields["kind"],
                "tag": example.fields["tag"],
                "pixels": list(outcome.pixels),
            },
            answer=evidence(observation),
            rule="presence + unique + box confidence + bounds",
        )
    elif outcome.status == REVIEW:
        reviews.submit(
            {"example": example.id, "drawing": example.fields["drawing"]},
            outcome.reason,
            answer=evidence(observation),
        )
    return outcome, markups, reviews


def noul_gold(label: dict) -> dict:
    """The two proposition labels, read from the gold label alone."""
    return {"present": gold_box(label["target"]) is not None, "unique": label["unique"]}


def success(outcome: Outcome, label: dict) -> bool:
    """Absent for an absent component, review for an ambiguous one, else IoU >= ``IOU_TARGET``."""
    target = gold_box(label["target"])
    if target is None:
        return outcome.status == ABSENT
    if not label["unique"]:
        return outcome.status == REVIEW
    return outcome.box is not None and box_iou(outcome.box, target) >= IOU_TARGET


def select_noul_bound(examples, observations, labels) -> float:
    """One confidence gate over both validation propositions, returned as a probability bound.

    ``target_accuracy=1.0`` picks the lowest gate at which every settled validation proposition
    is right, so the gate is as permissive as the validation answers allow.
    """
    if not examples or any(e.split != "validation" for e in examples):
        raise ValueError("policy selection requires only validation examples")
    probabilities, correct = [], []
    for example in examples:
        for name, expected in noul_gold(labels[example.id]).items():
            probability = observations[example.id].judgments[name].noul
            probabilities.append(probability)
            correct.append((probability > 0.5) == expected)
    gate = select_confidence_threshold(correct, noul_confidence(probabilities), target_accuracy=1.0)
    return (1 + gate) / 2


def box_selection_rows(examples, observations, bound: float):
    """Validation rectangles the frozen Noul rule lets through and that report a confidence."""
    for example in examples:
        seen = observations[example.id]
        if first_gate(seen.judgments, bound) is not None:
            continue
        if seen.location is not None and box_confidence(seen.location) is not None:
            yield example, seen.location


def select_policy(examples, observations, labels) -> Policy:
    """Freeze the Noul bound first, then the Box gate over the rectangles that bound lets through.

    A rectangle counts as right when its component is present and unique and its IoU with the
    gold box is at least ``IOU_TARGET``; ``target_accuracy=1.0`` picks the lowest Box confidence
    at which every eligible validation rectangle is right.
    """
    bound = select_noul_bound(examples, observations, labels)
    confidences, correct = [], []
    for example, box in box_selection_rows(examples, observations, bound):
        gold = labels[example.id]
        target = gold_box(gold["target"])
        confidences.append(box.confidence)
        correct.append(
            target is not None and gold["unique"] and box_iou(box.box, target) >= IOU_TARGET
        )
    if not confidences:
        raise ValueError("no eligible validation boxes with confidence; cannot freeze a Box gate")
    threshold = select_confidence_threshold(correct, confidences, target_accuracy=1.0)
    return Policy(bound, threshold)


def gate_effect(name: str, policy: Policy, size: tuple, grid=None) -> dict:
    """Run the rule over a probability grid for one Noul, with its gate frozen and removed.

    The rectangle is held at a confident, valid box. For the uniqueness grid, presence is held at
    a confident yes. For the presence grid, uniqueness is held at the confident answer that agrees
    with the side of 0.5 the presence probability is on (0.99 above, 0.01 at or below), so a
    presence no is never turned into a conflict by the held value. Only the named gate can act.
    Returns, for each side of the business threshold 0.5, the
    ``(probability, ungated status, gated status)`` triples whose status changes.
    """
    if name not in NOUL_NAMES:
        raise ValueError(f"unknown proposition {name!r}")
    grid = [step / 100 for step in range(101)] if grid is None else grid
    held = BoxAnswer(
        {"top": 0.25, "bottom": 0.5, "left": 0.25, "right": 0.5}, 1.0, Provenance.synthetic()
    )
    changed = {"above": [], "at_or_below": []}
    for p in grid:
        if name == "present":
            judgments = {"unique": NoulAnswer(0.99 if p > 0.5 else 0.01, Provenance.synthetic())}
        else:
            judgments = {"present": NoulAnswer(0.99, Provenance.synthetic())}
        judgments[name] = NoulAnswer(p, Provenance.synthetic())
        gated = route(Observation(judgments, held), policy, size).status
        blocked = first_gate(judgments, policy.noul, ungated=name)
        ungated = blocked.status if blocked is not None else use_box(held, policy.box, size).status
        if gated != ungated:
            changed["above" if p > 0.5 else "at_or_below"].append((p, ungated, gated))
    return changed


def summarize(examples, outcomes, labels) -> tuple:
    """Score every example, absent and ambiguous components included, through the shared report."""
    pairs = [(outcomes[e.id], labels[e.id]) for e in examples]
    accepted = [out.status != REVIEW for out, _ in pairs]
    correct = [success(out, gold) for out, gold in pairs]
    selective = evaluate_outcomes(accepted, correct)
    spatial = localization_report(
        [gold["target"] for _, gold in pairs],
        [out.report_pair for out, _ in pairs],
        iou_threshold=IOU_TARGET,
    )
    return spatial, {
        "N": len(pairs),
        "answered": sum(accepted),
        "reviewed": len(pairs) - sum(accepted),
        "task_success": sum(correct) / len(pairs),
        "coverage": selective.coverage,
        "answered_accuracy": selective.accuracy,
        "answered_risk": selective.risk,
    }
