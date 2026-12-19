"""Python's half of recipe 82: the catalogue, the request Jev sees, the questions and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the catalogue, the images' references, the questions and the
rules come from one place.

The pattern this file shows (a reference photo in the instructions, a Box with a Companion Noul):

* Python owns the catalogue. Each product is one ``Product``; its reference photo is a file under
  ``assets/`` drawn by ``build_fixtures.py``.
* ``build_request`` puts the scene in the state once. ``build_questions`` puts the reference photo
  in each question's instructions, because a ``Box`` has no criteria and the target is the product
  in that photo. An image in instructions is sent once for every question that includes it
  (docs/vision.md), so one request carries the scene once and the reference three times.
* ``locate`` is the rule that holds whatever the model answers: the rectangle is used only after
  the presence and uniqueness answers allow it, an unresolved case goes to review, and a review
  is never an absence.

No ``from __future__ import annotations`` here: ``load_helpers`` removes this module from
``sys.modules``, so ``typing.get_type_hints`` cannot resolve postponed annotations on a dataclass.
"""

import io
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Box, Noul
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold
from jev_cookbook.simulation import ReviewQueue, Routed, fill_review_queue
from jev_cookbook.vision import (
    box_confidence,
    box_iou,
    gold_box,
    image_asset,
    image_reference,
    image_request_profile,
    normalized_box,
    preflight_image_request,
    resolve_asset_path,
)

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

LOCATED, ABSENT, REVIEW = "located", "absent", "review"  # what localization_report counts
NOUL_NAMES = ("present", "unique")  # the two Companion Noul propositions, in asking order
IOU_TARGET = 0.5  # a located rectangle is right when its IoU with the gold box reaches this

# The visual features that make up a product's design, in the order the questions name them.
ATTRIBUTES = ("body", "band", "emblem")


@dataclass(frozen=True)
class Product:
    """One product of the invented catalogue: a name and the design of its box."""

    name: str
    body: str  # the body colour
    band: str  # the colour of the band across the top
    emblem: str  # the shape printed on the front

    @property
    def reference_path(self) -> str:
        """Where this product's reference photo is saved, relative to the recipe."""
        return f"assets/reference-{self.name.lower()}.png"

    def design(self) -> dict[str, str]:
        return {attribute: getattr(self, attribute) for attribute in ATTRIBUTES}


# The names are invented (jev_cookbook.synthetic_images.fictional_name seeds 43, 45, 53, 58, 51,
# 68, 55 and 69). The first six come in look-alike pairs that differ in exactly one feature, a
# different feature for each pair; the last two are only ever shelf clutter.
CATALOG = (
    Product("RIZOX", "blue", "amber", "disc"),
    Product("GEBIM", "blue", "amber", "ring"),  # RIZOX's look-alike: the emblem differs
    Product("DALEM", "green", "white", "triangle"),
    Product("ZILIS", "green", "ink", "triangle"),  # DALEM's look-alike: the band differs
    Product("PUBAM", "red", "light", "bars"),
    Product("DIZON", "purple", "light", "bars"),  # PUBAM's look-alike: the body differs
    Product("BRIBUX", "teal", "white", "stack"),
    Product("TIRIZEX", "amber", "ink", "ring"),
)
PRODUCTS = {product.name: product for product in CATALOG}
TARGETS = ("RIZOX", "GEBIM", "DALEM", "ZILIS", "PUBAM", "DIZON")


def differing_features(first: str, second: str) -> list[str]:
    """The design features in which two catalogue products differ, in ``ATTRIBUTES`` order."""
    a, b = PRODUCTS[first].design(), PRODUCTS[second].design()
    return [attribute for attribute in ATTRIBUTES if a[attribute] != b[attribute]]


def lookalike(name: str) -> str:
    """The one other catalogue product that differs from ``name`` in exactly one feature."""
    found = [
        other.name
        for other in CATALOG
        if other.name != name and len(differing_features(name, other.name)) == 1
    ]
    if len(found) != 1:
        raise ValueError(f"{name} has {len(found)} one-feature look-alikes, not exactly one")
    return found[0]


# -- the request ----------------------------------------------------------------------------------


def build_request(fields: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one example: what Jev sees and every image that goes with it.

    ``fields`` names the scene and the reference photo by paths relative to the recipe and also
    carries the capture identifier. Python keeps the identifier and both paths; the state holds
    only the scene's reference, once. The assets hold the scene and the reference photo, because
    the questions' instructions name the reference photo and a reference with no asset would be
    plain text.
    """
    scene = image_asset(fields["image"], root=ROOT)
    reference = image_asset(fields["reference"], root=ROOT)
    scene_ref, product_ref = image_reference(scene), image_reference(reference)
    if scene_ref == product_ref:
        raise ValueError("the scene and the reference photo must be different images")
    return {"scene": scene_ref}, {scene_ref: scene, product_ref: reference}


def reference_of(fields: Mapping[str, Any]) -> str:
    """The reference of the example's reference photo, for ``build_questions``."""
    return image_reference(image_asset(fields["reference"], root=ROOT))


def build_questions(reference: str) -> dict[str, Any]:
    """Two Companion Noul propositions and the Box, all independent, so one request asks them.

    ``reference`` is the reference photo's image reference. A ``Box`` has no criteria, so the
    target is described in its instructions, by the photo; each Noul names the same photo so it
    reads on its own. The wording identifies the target so that only one item fits: an item
    that differs from the photo in any one feature is not the target.
    """
    match = (
        f"the product shown alone in the reference photo {reference}, matching it in body colour, "
        "top band colour and front emblem"
    )
    return {
        "present": Noul(
            instructions=(
                f"The shelf in `scene` holds {match}. An item that differs from the reference "
                "photo in any one of those three features is not that product."
            )
        ),
        "unique": Noul(
            instructions=(
                f"Exactly one item on the shelf in `scene` is {match}; no second item matches "
                "the reference photo in all three features."
            )
        ),
        "location": Box(
            instructions=(
                f"The item on the shelf in `scene` that is {match}. Ignore items that differ from "
                "the reference photo in any one of those features. Return the rectangle around "
                "the part of the item that is visible, not the part hidden behind other items."
            )
        ),
    }


def decide(backend: Any, fields: Mapping[str, Any]) -> Any:
    """One request for one example: check the images' aggregate size, then ask everything once."""
    state, assets = build_request(fields)
    questions = build_questions(reference_of(fields))
    preflight_image_request(image_request_profile(state, questions, assets))
    return backend.decide(state, questions, assets=assets)


# -- Python's rule --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Policy:
    """The two thresholds the rule uses, chosen on ``validation`` and frozen before ``test``."""

    noul: float  # the confidence |2p - 1| each Noul answer needs to be acted on
    box: float  # the confidence the Box answer needs for its rectangle to be used

    def __post_init__(self) -> None:
        for name in ("noul", "box"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number between 0 and 1, got {value!r}")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value!r}")


@dataclass(frozen=True)
class Localized:
    """What Python decided for one capture: a rectangle, an absence, or a review, and why."""

    capture: str
    kind: str
    box: dict[str, float] | None
    reason: str
    evidence: dict[str, Any] | None = None

    @property
    def outcome(self) -> tuple[str, dict[str, float] | None]:
        """The pair ``jev_cookbook.vision.localization_report`` takes for this example."""
        return (self.kind, self.box)


def _answers(answers: Any) -> Mapping[str, Any]:
    """The named answers, from a ``DecisionResult`` or from a plain mapping of them."""
    return getattr(answers, "answers", answers)


def _evidence(answers: Mapping[str, Any]) -> dict[str, Any]:
    return {name: answer.to_dict() for name, answer in answers.items() if answer is not None}


def classify(answer: Any, gate: float) -> bool | None:
    """A Noul answer as yes or no, or ``None`` when its confidence is below ``gate``."""
    if noul_confidence([answer.noul])[0] < gate:
        return None
    return answer.noul > 0.5


def companion_gate(answers: Mapping[str, Any], gate: float) -> Localized | None:
    """Settle absence or a review from the two Noul answers, before any rectangle is looked at.

    Returns ``None`` when the target is confidently present and unique, so the rectangle may be
    considered. A confident no on presence is an absence, unless uniqueness confidently says one
    item matches, which contradicts it and goes to review. After a confident yes on presence, a
    low-confidence or a no on uniqueness goes to review: more than one item may fit.
    """
    answers = _answers(answers)
    evidence = _evidence(answers)
    present = classify(answers["present"], gate)
    if present is None:
        return Localized("", REVIEW, None, "presence confidence below the threshold", evidence)
    unique = classify(answers["unique"], gate)
    if not present:
        if unique:
            return Localized("", REVIEW, None, "absence contradicts uniqueness", evidence)
        return Localized("", ABSENT, None, "the presence answer is no", evidence)
    if unique is None:
        return Localized("", REVIEW, None, "uniqueness confidence below the threshold", evidence)
    if not unique:
        return Localized("", REVIEW, None, "more than one item may match", evidence)
    return None


def locate(capture: str, answers: Mapping[str, Any], policy: Policy) -> Localized:
    """Accept the rectangle only when the Companion Noul answers allow it and it is confident.

    ``answers`` holds the request's ``present`` and ``unique`` Noul answers and its ``location``
    Box answer. The Noul answers decide first (``companion_gate``); the Box answer is read only
    after them, so a rectangle never proves the target exists. A rectangle with no confidence,
    a confidence below ``policy.box``, or edges that are not a valid normalized box goes to
    review. The rule is code, so it holds whatever the model answers.
    """
    answers = _answers(answers)
    blocked = companion_gate(answers, policy.noul)
    if blocked is not None:
        return Localized(capture, blocked.kind, None, blocked.reason, blocked.evidence)
    evidence = _evidence(answers)
    location = answers.get("location")
    try:
        confidence = None if location is None else box_confidence(location)
    except ValueError:
        return Localized(capture, REVIEW, None, "the rectangle's confidence is invalid", evidence)
    if confidence is None:
        return Localized(capture, REVIEW, None, "the rectangle has no confidence", evidence)
    if confidence < policy.box:
        return Localized(capture, REVIEW, None, "box confidence below the threshold", evidence)
    try:
        box = normalized_box(location.box)
    except (TypeError, ValueError, AttributeError):
        return Localized(capture, REVIEW, None, "the rectangle is not a valid box", evidence)
    return Localized(capture, LOCATED, box, "confident, present and unique", evidence)


def locate_without_companion(capture: str, answers: Mapping[str, Any]) -> Localized:
    """The comparison the recipe argues against: use every returned rectangle as it comes."""
    box = normalized_box(_answers(answers)["location"].box)
    return Localized(capture, LOCATED, box, "rectangle only")


# -- gold, selection and scoring ------------------------------------------------------------------


def noul_gold(label: Mapping[str, Any]) -> dict[str, bool]:
    """What each Noul proposition should say for one gold label."""
    return {"present": gold_box(label["target"]) is not None, "unique": label["unique"]}


def expected_kind(label: Mapping[str, Any]) -> str:
    """The outcome the rule should reach: absent, located, or review when more than one fits."""
    gold = noul_gold(label)
    if not gold["present"]:
        return ABSENT
    return LOCATED if gold["unique"] else REVIEW


def success(decided: Localized, label: Mapping[str, Any]) -> bool:
    """Whether one outcome is the right one for its gold label.

    An absent target needs an absence; a target that appears more than once needs a review,
    because the description cannot tell its copies apart; a unique target needs a located
    rectangle with IoU of at least ``IOU_TARGET``.
    """
    wanted = expected_kind(label)
    if decided.kind != wanted:
        return False
    if wanted == LOCATED:
        return box_iou(decided.box, gold_box(label["target"])) >= IOU_TARGET
    return True


def select_noul_gate(results: Iterable[Any], gold: Iterable[Mapping[str, Any]]) -> float:
    """One confidence threshold over both Noul propositions of every ``validation`` result.

    The lowest observed confidence at which every judgment at or above it is right
    (``target_accuracy=1.0``): a wrong presence or uniqueness answer is acted on only if it is
    more confident than every wrong answer seen on ``validation``.
    """
    confidences, correct = [], []
    for result, label in zip(results, gold, strict=True):
        for name, expected in noul_gold(label).items():
            probability = result[name].noul
            confidences.append(noul_confidence([probability])[0])
            correct.append((probability > 0.5) == expected)
    return select_confidence_threshold(correct, confidences, target_accuracy=1.0)


def box_selection_rows(
    results: Iterable[Any], gold: Iterable[Mapping[str, Any]], noul_gate: float
) -> list[tuple[float, bool]]:
    """``(confidence, right)`` for each ``validation`` rectangle the frozen Noul gate lets through.

    A rectangle the Noul answers block is ignored here, as it is by the rule, and a rectangle
    with no confidence cannot be ranked. A rectangle is right when the target should be located
    and its IoU with the gold box reaches ``IOU_TARGET``.
    """
    rows = []
    for result, label in zip(results, gold, strict=True):
        if companion_gate(result, noul_gate) is not None:
            continue
        confidence = box_confidence(result["location"])
        if confidence is None:
            continue
        target = gold_box(label["target"])
        right = expected_kind(label) == LOCATED and (
            box_iou(result["location"].box, target) >= IOU_TARGET
        )
        rows.append((confidence, right))
    return rows


def select_policy(results: list[Any], gold: list[Mapping[str, Any]]) -> Policy:
    """Freeze the Noul gate first, then the Box gate from the rectangles it lets through."""
    if not results:
        raise ValueError("policy selection needs validation results")
    noul_gate = select_noul_gate(results, gold)
    rows = box_selection_rows(results, gold, noul_gate)
    if not rows:
        raise ValueError("no eligible validation rectangles with confidence; cannot freeze a gate")
    box_gate = select_confidence_threshold(
        [right for _, right in rows], [confidence for confidence, _ in rows], target_accuracy=1.0
    )
    return Policy(noul_gate, box_gate)


# -- the one simulated side effect ----------------------------------------------------------------


def queue_reviews(queue: ReviewQueue, outcomes: Iterable[Localized]) -> Routed:
    """Submit every outcome that is a review to ``queue`` with its reason; nothing else happens.

    A located rectangle or an absence writes nothing: no pick list, no message, no stock change.
    The item keeps the capture identifier, and the answers go with it for the reviewer.
    """
    return fill_review_queue(
        queue,
        outcomes,
        needs_review=lambda o: o.kind == REVIEW,
        item=lambda o: {"capture": o.capture},
        reason=lambda o: o.reason,
        answer=lambda o: o.evidence,
        key=lambda o: o.capture,
    )


# -- pictures -------------------------------------------------------------------------------------


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image to draw on."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def side_by_side(reference: Image.Image, scene: Image.Image, gap: int = 16) -> Image.Image:
    """The reference photo and the scene on one light strip, tops aligned, for display only."""
    width = reference.width + gap + scene.width
    height = max(reference.height, scene.height)
    strip = Image.new("RGB", (width, height), (232, 235, 241))
    strip.paste(reference, (0, 0))
    strip.paste(scene, (reference.width + gap, 0))
    return strip


def png_bytes(image: Image.Image) -> bytes:
    """``image`` as PNG bytes, for ``IPython.display.Image(data=..., format="png")``."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
