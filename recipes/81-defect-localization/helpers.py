"""Python's half of recipe 81: the request Jev sees, the questions and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the images, the questions and the rules come from one place.

Each example is one drawn inspection photograph of an invented part and one defect to look for,
named by Python from a fixed list (``TARGETS``). Jev is asked three independent questions about
the photograph in one request: is that defect there (a ``Noul``), is exactly one mark of that kind
there (a ``Noul``), and where is it (a ``Box``). Python decides afterwards whether the rectangle
may be used: only when both propositions are confident yes and the rectangle carries enough
confidence. Everything else is an absence (the rectangle is suppressed) or a review. A gate that
could not be chosen on validation is ``None``, and then everything it would gate is a review.
"""

import io
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Box, DecisionResult, Noul
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold, selective_curve
from jev_cookbook.simulation import fill_review_queue
from jev_cookbook.vision import (
    ImageRequestProfile,
    box_confidence,
    box_iou,
    gold_box,
    image_asset,
    image_reference,
    image_request_profile,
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
IOU_TARGET = 0.5  # a located rectangle is a hit at or above this IoU with the gold box
# Both gates are the lowest cut-off at which every validation answer at or above it is right.
GATE_TARGET_ACCURACY = 1.0
# Why an example is a review when a gate could not be chosen on validation. It is not the
# confidence-gated reason: no confidence was compared with a bound.
NO_GATE = "no validation cut-off was available for this gate"

# The defects an inspector can ask for. Python owns this list; Jev never chooses the target.
# Each entry says what the defect is and where it is, so that only one kind of mark fits:
# (presence proposition, uniqueness proposition, Box instructions).
TARGETS = {
    "connector_scratch": (
        "The amber connector of the part in `photo` has a scratch across it: a thin, light line "
        "that crosses the connector at an angle.",
        "Exactly one scratch crosses the amber connector in `photo`; there is no second scratch "
        "on the connector.",
        "The scratch across the amber connector of the part in `photo`: the thin, light line "
        "that crosses the connector at an angle. Return the rectangle around the whole line. "
        "Marks on the metal plate outside the connector are not this target.",
    ),
    "plate_dent": (
        "The metal plate in `photo` has a dent beside the amber connector: a rounded patch that "
        "darkens toward its centre and fades into the plate at its rim.",
        "Exactly one dent is visible on the metal plate in `photo`; there is no second dent.",
        "The dent in the metal plate of the part in `photo`, beside the amber connector: the "
        "rounded patch that darkens toward its centre and fades into the plate at its rim. "
        "Return the rectangle around the whole shaded patch.",
    ),
    "broken_pin": (
        "One of the four dark pins of the amber connector in `photo` is broken off, leaving a "
        "gap in the row of pins.",
        "Exactly one pin is missing from the amber connector in `photo`.",
        "The gap in the row of dark pins of the amber connector in `photo`, where a pin is "
        "broken off. Return the rectangle where the missing pin should be.",
    ),
}
NOUL_NAMES = ("present", "unique")


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one example: what Jev sees and the images that go with it.

    ``fields`` names the image by a path relative to the recipe and also carries the capture
    identifier and the target. Python keeps the identifier and attaches it to the outcome, so it
    never passes through the model; the target picks the questions. The state holds only the
    image's reference, once.
    """
    asset = image_asset(fields["image"], root=ROOT)
    reference = image_reference(asset)
    return {"photo": reference}, {reference: asset}


def build_questions(target: str) -> dict[str, Any]:
    """The three independent questions for one target: is it there, is it the only one, where.

    None depends on another's answer, so all three share one request. A Box has no criteria, so
    its instructions describe the target; a returned rectangle never proves the target exists.
    """
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; choose from {sorted(TARGETS)}")
    present, unique, where = TARGETS[target]
    return {
        "present": Noul(instructions=present),
        "unique": Noul(instructions=unique),
        "defect_box": Box(instructions=where),
    }


def decide(backend: Any, fields: dict[str, Any]) -> Any:
    """One request for one example, after the image-size preflight.

    ``preflight_image_request`` refuses a request whose images alone exceed an aggregate cap,
    before anything is sent; offline it spends nothing either way.
    """
    state, assets = build_request(fields)
    questions = build_questions(fields["target"])
    preflight_image_request(image_request_profile(state, questions, assets))
    return backend.decide(state, questions, assets=assets)


def request_image_profile(fields: dict[str, Any]) -> ImageRequestProfile:
    """The shared image profile of the request ``decide`` sends for ``fields``.

    Built from the same ``build_request`` and ``build_questions`` ``decide`` uses, so it counts
    what that request holds without sending anything. The reference sits in the state once and
    no question's instructions repeat it, so the request holds one copy of one image.
    """
    state, assets = build_request(fields)
    return image_request_profile(state, build_questions(fields["target"]), assets)


def image_totals(profiles: Iterable[ImageRequestProfile]) -> dict[str, int]:
    """Requests, copies, distinct images and exact encoded bytes summed over ``profiles``."""
    items = list(profiles)
    return {
        "requests": len(items),
        "copies": sum(p.copies for p in items),
        "distinct_images": sum(p.distinct_assets for p in items),
        "distinct_bytes": sum(p.distinct_bytes for p in items),
        "expanded_bytes": sum(p.expanded_bytes for p in items),
    }


def audit_matches(profile: ImageRequestProfile, call: dict[str, Any]) -> bool:
    """Whether one audited call's ledger counts (``images``, ``distinct_images``) are ``profile``'s.

    The ledger holds counts only, never bytes, so the bytes come from ``profile``.
    """
    counted = call.get("profile", {})
    return counted.get("images", 0) == profile.copies and (
        counted.get("distinct_images", 0) == profile.distinct_assets
    )


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image to draw on."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def png_bytes(image: Image.Image) -> bytes:
    """``image`` as PNG bytes, for ``IPython.display.Image(data=..., format="png")``."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@dataclass(frozen=True)
class Policy:
    """The two frozen gates: one for both Noul propositions, one for the rectangle.

    A gate is ``None`` when no cut-off could be chosen on validation. ``locate`` then sends
    everything that gate would decide to review with the reason ``NO_GATE``, so a missing gate
    defers and never acts.
    """

    noul_gate: float | None
    box_gate: float | None

    def __post_init__(self) -> None:
        for name in ("noul_gate", "box_gate"):
            value = getattr(self, name)
            if value is None:
                continue
            if type(value) not in (int, float) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1 or None, got {value!r}")


@dataclass(frozen=True)
class Localized:
    """What Python decided: a rectangle, an absence, or a review, with the reason."""

    capture: str
    kind: str
    box: dict[str, float] | None
    reason: str
    pixels: tuple[int, int, int, int] | None = None

    @property
    def outcome(self) -> tuple[str, dict[str, float] | None]:
        """The pair ``jev_cookbook.vision.localization_report`` takes for this example."""
        return (self.kind, self.box)


def locate(capture: str, answers: Any, policy: Policy, size: tuple[int, int]) -> Localized:
    """Accept a rectangle only when both propositions are confident yes and the box is confident.

    In order, whatever the model answers:

    0. With no Noul gate (``None``) every example is a review with the reason ``NO_GATE``, and
       with no box gate every rectangle that would reach it is, so nothing acts without a gate.
    1. A presence answer whose confidence ``|2p - 1|`` is below ``policy.noul_gate`` is a review,
       never an absence.
    2. A confident presence answer of no (``p <= 0.5``) is an absence, and the rectangle is
       suppressed: a Box returns one even when nothing is there.
    3. A uniqueness answer below the same gate is a review; a confident no (more than one mark
       fits the description) is a review too, because the rectangle could be around either one.
    4. A rectangle with no confidence, or one below ``policy.box_gate``, is a review.
    5. Python converts the normalized edges to pixels with the image's real size; a rectangle that
       is malformed or covers no pixel is a review.
    """
    width, height = size
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError(f"image size must be two positive integers, got {size!r}")
    if policy.noul_gate is None:
        return Localized(capture, REVIEW, None, NO_GATE)
    present = answers["present"].noul
    if noul_confidence([present])[0] < policy.noul_gate:
        return Localized(capture, REVIEW, None, "confidence below the threshold")
    if present <= 0.5:
        return Localized(capture, ABSENT, None, "the presence answer is no")
    unique = answers["unique"].noul
    if noul_confidence([unique])[0] < policy.noul_gate:
        return Localized(capture, REVIEW, None, "confidence below the threshold")
    if unique <= 0.5:
        return Localized(capture, REVIEW, None, "more than one mark fits the description")
    location = answers["defect_box"]
    try:
        confidence = box_confidence(location)
    except ValueError:
        return Localized(capture, REVIEW, None, "the rectangle's confidence is invalid")
    if confidence is None:
        return Localized(capture, REVIEW, None, "the rectangle has no confidence")
    if policy.box_gate is None:
        return Localized(capture, REVIEW, None, NO_GATE)
    if confidence < policy.box_gate:
        return Localized(capture, REVIEW, None, "confidence below the threshold")
    try:
        box = normalized_box(location)
        pixels = normalized_to_pixels(box, width, height)
    except (TypeError, ValueError, KeyError):
        return Localized(capture, REVIEW, None, "the rectangle is outside the image or invalid")
    left, top, right, bottom = pixels
    if left >= right or top >= bottom:
        return Localized(capture, REVIEW, None, "the rectangle covers no pixel")
    return Localized(capture, LOCATED, box, "confident rectangle", pixels)


def image_size(fields: dict[str, Any]) -> tuple[int, int]:
    """The real size of the example's image, read from the file, never from an answer."""
    with Image.open(resolve_asset_path(fields["image"], root=ROOT)) as picture:
        return picture.size


def noul_gold(label: dict[str, Any]) -> dict[str, bool]:
    """The gold value of each proposition: the target is there; exactly one mark fits."""
    present = label["target"]["present"]
    return {"present": present, "unique": present and label["unique"]}


def expected_kind(label: dict[str, Any]) -> str:
    """What a correct rule does with an example: locate it, call it absent, or send it to review
    because more than one mark fits the description."""
    if not label["target"]["present"]:
        return ABSENT
    return LOCATED if label["unique"] else REVIEW


def answered_correct(label: dict[str, Any], localized: Localized) -> bool:
    """Whether an answered outcome is right under the task's own predicate; a review is False.

    A rectangle is right only when the target is there, exactly one mark of its kind is there
    (two marks need a review however well one is localized) and its IoU with the gold rectangle
    is at least ``IOU_TARGET``. An absence is right only when the target is absent. A review is
    not an answer, so it is False here and ``evaluate_outcomes`` ignores it.
    """
    if localized.kind == ABSENT:
        return expected_kind(label) == ABSENT
    if localized.kind != LOCATED or expected_kind(label) != LOCATED:
        return False
    gold = gold_box(label["target"])
    return (
        gold is not None
        and localized.box is not None
        and box_iou(gold, localized.box) >= IOU_TARGET
    )


def matches_expected(label: dict[str, Any], localized: Localized) -> bool:
    """Whether Python did what a correct rule would: ``answered_correct``, or a review exactly
    where the example needs one (two marks of the asked-for kind)."""
    if localized.kind == REVIEW:
        return expected_kind(label) == REVIEW
    return answered_correct(label, localized)


def describe_located_error(label: dict[str, Any], localized: Localized) -> str:
    """Why a located rectangle is a mistake, for the example's error report.

    The IoU is that one example's against its gold rectangle, never an average. Two marks of the
    asked-for kind are an error whatever the IoU, because the example needed a review.
    """
    gold = gold_box(label["target"])
    if gold is None or localized.box is None:
        return "target absent"
    iou = f"per-example IoU {box_iou(gold, localized.box):.2f}"
    if expected_kind(label) == REVIEW:
        return f"two marks of the kind, a review was needed; {iou} with the first mark"
    return iou


def gate_text(gate: float | None) -> str:
    """A frozen gate as printed: two decimals, or ``none`` when no cut-off was available."""
    return "none" if gate is None else f"{gate:.2f}"


@dataclass(frozen=True)
class GateSelection:
    """The gates chosen on validation, how many answers each rests on, and why each is as it is."""

    policy: Policy
    n_noul: int
    n_reaching: int
    noul_note: str
    box_note: str


def _cut(correct: Sequence[bool], confidence: Sequence[float]) -> float | None:
    """The lowest confidence at which every answer at or above it is right, or ``None`` when the
    pool is empty or no cut-off reaches ``GATE_TARGET_ACCURACY``."""
    if not correct:
        return None
    curve = selective_curve(correct, confidence)
    if not (curve.accuracy >= GATE_TARGET_ACCURACY).any():
        return None
    return select_confidence_threshold(correct, confidence, target_accuracy=GATE_TARGET_ACCURACY)


def freeze_policy(
    examples: Sequence[Any], results: Sequence[Any], labels: dict[str, Any]
) -> GateSelection:
    """Choose both gates from validation answers only; a gate with no cut-off available is None.

    ``results[i]`` holds the three answers for ``examples[i]``. The Noul gate is one cut-off over
    both propositions' answers pooled; the box gate is chosen over the rectangles that reach it
    (the rule with the Noul gate frozen and no box gate), each a hit when its target is there and
    its IoU with the gold rectangle is at least ``IOU_TARGET``. A rectangle without a confidence
    never reaches the gate, because ``locate`` sends it to review first.

    When no cut-off exists (no answer pool, or no cut-off whose answers are all right) the gate
    is ``None`` and ``locate`` defers everything it would decide: nothing acts silently and the
    run still completes. Examples from any other split, or none at all, raise ``ValueError``
    before anything is chosen.
    """
    if not examples:
        raise ValueError("gate selection needs validation examples, got none")
    if any(e.split != "validation" for e in examples):
        raise ValueError("gate selection uses only validation examples")
    if len(examples) != len(results):
        raise ValueError("gate selection needs one result per example")
    right, confidence = [], []
    for example, answers in zip(examples, results, strict=True):
        gold = noul_gold(labels[example.id])
        for name in NOUL_NAMES:
            right.append((answers[name].noul > 0.5) == gold[name])
            confidence.append(noul_confidence([answers[name].noul])[0])
    noul_gate = _cut(right, confidence)
    hits: list[bool] = []
    box_confidences: list[float] = []
    if noul_gate is not None:
        for example, answers in zip(examples, results, strict=True):
            seen = locate(
                example.fields["capture"],
                answers,
                Policy(noul_gate, 0.0),
                image_size(example.fields),
            )
            if seen.kind == LOCATED:
                target = gold_box(labels[example.id]["target"])
                hits.append(target is not None and box_iou(target, seen.box) >= IOU_TARGET)
                box_confidences.append(box_confidence(answers["defect_box"]))
    box_gate = _cut(hits, box_confidences)
    if noul_gate is None:
        noul_note = (
            f"no cut-off reached accuracy {GATE_TARGET_ACCURACY} over the {len(right)} pooled "
            "answers, so no Noul gate was chosen and every example is deferred to review"
        )
        box_note = "no rectangle can reach the box gate while the Noul gate is missing"
    else:
        noul_note = (
            "the lowest confidence at which every pooled answer at or above it is right "
            f"(target accuracy {GATE_TARGET_ACCURACY})"
        )
        if not hits:
            box_note = (
                "no validation rectangle with a confidence reached the box gate, so none was "
                "chosen and every rectangle is deferred to review"
            )
        elif box_gate is None:
            box_note = (
                f"no cut-off reached accuracy {GATE_TARGET_ACCURACY} over the {len(hits)} "
                "rectangles that reach it, so none was chosen and every rectangle is deferred "
                "to review"
            )
        else:
            box_note = (
                "the lowest confidence at which every rectangle that reaches it is a hit "
                f"(target accuracy {GATE_TARGET_ACCURACY})"
            )
    return GateSelection(Policy(noul_gate, box_gate), len(right), len(hits), noul_note, box_note)


@dataclass(frozen=True)
class Decided:
    """One example's outcome with what the review queue needs to say about it."""

    id: str
    split: str
    target: str
    localized: Localized
    result: DecisionResult


def queue_reviews(queue: Any, decided: list[Decided]) -> Any:
    """Submit every review outcome to the simulated ``queue``, in order, with its own reason.

    The batch fill is the recipe's one side effect: nothing is sent to any real system, and a
    reviewer sees the example, target, reason and the original answers to all three questions.
    """
    return fill_review_queue(
        queue,
        decided,
        needs_review=lambda d: d.localized.kind == REVIEW,
        item=lambda d: {"example": d.id, "capture": d.localized.capture, "target": d.target},
        reason=lambda d: d.localized.reason,
        answer=lambda d: d.result,
        key=lambda d: d.id,
        exclude=lambda d: d.split == "demo",
    )
