"""Python's half of recipe 81: the request Jev sees, the questions and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the images, the questions and the rules come from one place.

Each example is one drawn inspection photograph of an invented part and one defect to look for,
named by Python from a fixed list (``TARGETS``). Jev is asked three independent questions about
the photograph in one request: is that defect there (a ``Noul``), is exactly one mark of that kind
there (a ``Noul``), and where is it (a ``Box``). Python decides afterwards whether the rectangle
may be used: only when both propositions are confident yes and the rectangle carries enough
confidence. Everything else is an absence (the rectangle is suppressed) or a review.
"""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Box, Noul
from jev_cookbook.evaluation import noul_confidence
from jev_cookbook.simulation import fill_review_queue
from jev_cookbook.vision import (
    box_confidence,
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
    """The two frozen gates: one for both Noul propositions, one for the rectangle."""

    noul_gate: float
    box_gate: float

    def __post_init__(self) -> None:
        for name in ("noul_gate", "box_gate"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value!r}")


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


@dataclass(frozen=True)
class Decided:
    """One example's outcome with what the review queue needs to say about it."""

    id: str
    split: str
    target: str
    localized: Localized


def queue_reviews(queue: Any, decided: list[Decided]) -> Any:
    """Submit every review outcome to the simulated ``queue``, in order, with its own reason.

    The batch fill is the recipe's one side effect: nothing is sent to any real system, and a
    person working the queue sees the example, the target and why Python did not decide it.
    """
    return fill_review_queue(
        queue,
        decided,
        needs_review=lambda d: d.localized.kind == REVIEW,
        item=lambda d: {"example": d.id, "capture": d.localized.capture, "target": d.target},
        reason=lambda d: d.localized.reason,
        key=lambda d: d.id,
        exclude=lambda d: d.split == "demo",
    )
