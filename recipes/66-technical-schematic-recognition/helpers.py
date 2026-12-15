"""Python's half of recipe 66: the symbol legend, the crop, the question and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the legend, the crop, the question and the rules come from one
place.

The pattern this file shows (a fixed symbol legend as ``Choice`` options, with ``unknown``):

* Python owns the legend. Each predefined symbol is one ``Symbol`` with the family it belongs to
  (circuit, wiring or infrastructure), its *layout* (how its leads run) and its *body* (the drawn
  part that tells symbols of one layout apart).
* ``crop_window`` and ``cut_crop`` own the crop: the window an upstream step proposes around a
  symbol on a sheet, widened by a margin, cut from the sheet and brought up to the API's
  280-pixel minimum side with ``prepare_image``. ``body_is_visible`` reads from the same
  transform whether the crop holds the whole body.
* ``gold_label`` derives the right option from what the crop shows; ``decide_symbol`` is the
  rule that holds whatever the model answers.

No ``from __future__ import annotations`` here: ``load_helpers`` removes this module from
``sys.modules``, so ``typing.get_type_hints`` cannot resolve postponed annotations on a dataclass.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Choice, ChoiceAnswer
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.simulation import ReviewQueue, Routed, fill_review_queue
from jev_cookbook.vision import (
    IMAGE_LIMITS,
    ImageTransform,
    crop_bounds,
    image_asset,
    image_reference,
    prepare_image,
    resolve_asset_path,
)

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

UNKNOWN = "unknown"
ANSWERED, REVIEW = "answered", "review"  # what decide_symbol returns

# The two parts of a drawn symbol, in the order the gold rule compares them.
SYMBOL_PARTS = ("layout", "body")

# How far the crop reaches past the proposed window on each side, as a fraction of its size.
CROP_MARGIN = 0.25


@dataclass(frozen=True)
class Symbol:
    """One predefined symbol of the legend: its option name, family, layout, body and criterion.

    ``layout`` is how the leads run: ``inline`` (one lead in, one lead out), ``cross`` (two wires
    crossing) or ``stem`` (a single lead). ``body`` is the part drawn between or at the end of the
    leads that tells symbols of one layout apart. ``criterion`` is what Jev reads for the option.
    """

    name: str
    family: str
    layout: str
    body: str
    criterion: str

    def parts(self) -> dict[str, str]:
        return {"layout": self.layout, "body": self.body}


# The legend Python owns. resistor, capacitor and open_switch share the inline layout, junction
# and crossing share the cross layout and differ only by the dot, and ground is the one symbol
# with a single lead.
LEGEND = (
    Symbol(
        "resistor",
        "circuit",
        "inline",
        "zigzag",
        "A resistor: a zigzag line between two straight leads that run in one line.",
    ),
    Symbol(
        "capacitor",
        "circuit",
        "inline",
        "equal_plates",
        "A capacitor: two parallel straight plates of equal length, with a gap between them, "
        "each plate meeting one of two leads at a right angle.",
    ),
    Symbol(
        "open_switch",
        "circuit",
        "inline",
        "blade",
        "An open switch: two small contact circles on one line, with a straight blade hinged "
        "at one contact and lifted away from the other, so the two leads are not joined.",
    ),
    Symbol(
        "ground",
        "infrastructure",
        "stem",
        "bars",
        "A ground (earth) connection: a single lead that ends in three parallel bars, each "
        "shorter than the one before.",
    ),
    Symbol(
        "junction",
        "wiring",
        "cross",
        "dot",
        "A junction: two wires that cross, with a filled dot where they meet, so they are "
        "connected.",
    ),
    Symbol(
        "crossing",
        "wiring",
        "cross",
        "plain",
        "A crossing: two wires that cross with no dot where they meet, so they are not connected.",
    ),
)

# Python builds the option list: every symbol of the legend, then the outcome this use case names.
OPTIONS = tuple(symbol.name for symbol in LEGEND) + (UNKNOWN,)


def candidates(visible: Mapping[str, str | None]) -> list[str]:
    """The legend symbols that agree with every part of a symbol the crop shows.

    ``visible`` maps ``layout`` to the layout seen and ``body`` to the body seen, or to ``None``
    when the crop does not hold the whole body. A symbol is a candidate when its layout is the
    one seen and its body is the one seen, or the body is not visible.
    """
    if set(visible) != set(SYMBOL_PARTS):
        raise ValueError(f"visible must name exactly {SYMBOL_PARTS}, got {sorted(visible)}")
    if visible["layout"] is None:
        raise ValueError("the layout of a drawn symbol is always visible in its crop")
    return [
        symbol.name
        for symbol in LEGEND
        if symbol.layout == visible["layout"]
        and (visible["body"] is None or visible["body"] == symbol.body)
    ]


def gold_label(visible: Mapping[str, str | None]) -> str:
    """The right option for a crop, derived from what it shows.

    No candidate means the symbol is not in the legend, and two or more mean the crop cannot say
    which: both are ``unknown``. Exactly one candidate is that symbol, even when the crop cuts
    its body, because nothing else in the legend has that layout.
    """
    found = candidates(visible)
    return found[0] if len(found) == 1 else UNKNOWN


def _normalized(box: tuple[int, int, int, int], size: tuple[int, int]) -> dict[str, float]:
    left, top, right, bottom = box
    width, height = size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"the box {box} must lie inside the {width}x{height} sheet")
    return {
        "left": left / width,
        "top": top / height,
        "right": right / width,
        "bottom": bottom / height,
    }


def crop_window(
    box: tuple[int, int, int, int], sheet_size: tuple[int, int], *, margin: float = CROP_MARGIN
) -> tuple[int, int, int, int]:
    """The pixel ``(left, top, right, bottom)`` cut from a sheet around a proposed window.

    ``box`` is the window an upstream step proposed, in sheet pixels. It is widened by
    ``margin`` of its own size on each side and clipped to the sheet with
    ``jev_cookbook.vision.crop_bounds``, so the crop never leaves the sheet.
    """
    return crop_bounds(_normalized(box, sheet_size), *sheet_size, expand=margin)


def cut_crop(
    sheet: Image.Image, box: tuple[int, int, int, int], *, margin: float = CROP_MARGIN
) -> tuple[Image.Image, ImageTransform]:
    """``(crop, transform)``: the window around ``box`` cut from ``sheet`` and sized for the API.

    A crop with a side under the API's minimum (``IMAGE_LIMITS["min_side"]``, 280 pixels) is
    scaled up, keeping its aspect ratio, by ``prepare_image``; a crop that already fits is
    returned pixel for pixel. ``transform`` maps a box on the sheet to the crop and says how
    much of it the crop shows.
    """
    bounds = crop_window(box, sheet.size, margin=margin)
    prepared, resize = prepare_image(sheet.crop(bounds), upscale=True)
    side = IMAGE_LIMITS["min_side"]
    if min(prepared.size) < side:  # prepare_image guarantees this; the check keeps the rule here
        raise ValueError(f"a crop of {prepared.size} is under the {side}-pixel minimum side")
    return prepared, ImageTransform.crop(bounds, *sheet.size).then(resize)


def visible_fraction(
    transform: ImageTransform, box: tuple[int, int, int, int], sheet_size: tuple[int, int]
) -> float:
    """The share of a pixel box on the sheet that the crop shows."""
    return transform.visible_fraction(_normalized(box, sheet_size))


def body_is_visible(
    transform: ImageTransform, body_box: tuple[int, int, int, int], sheet_size: tuple[int, int]
) -> bool:
    """Whether the crop holds the whole body (a pixel box on the sheet), not just part of it.

    A body the crop edge cuts, by any amount, does not count as seen: the part that tells two
    symbols apart may be the part that is missing.
    """
    return visible_fraction(transform, body_box, sheet_size) == 1.0


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one example: what Jev sees and the image that goes with it.

    ``fields`` names the crop by a path relative to the recipe and also carries the sheet
    identifier and the condition it was drawn under. Python keeps those; the state holds only
    the crop's reference, once, and the assets hold that one image.
    """
    asset = image_asset(fields["image"], root=ROOT)
    reference = image_reference(asset)
    return {"crop": reference}, {reference: asset}


def build_questions() -> dict[str, Any]:
    """The one question asked about every example: which predefined symbol is in the crop?

    Each symbol option's criteria describe the symbol in words; ``unknown`` covers a symbol that
    is not in the legend and a crop that cuts off the part that tells two symbols apart.
    """
    criteria: dict[str, str] = {symbol.name: symbol.criterion for symbol in LEGEND}
    criteria[UNKNOWN] = (
        "None of the symbols above can be named with certainty: the crop shows a symbol that is "
        "not one of them, or its edge cuts off the part of the symbol that tells two of them "
        "apart."
    )
    return {
        "symbol": Choice(
            instructions=(
                "Which predefined schematic symbol is shown in the `crop` image? The crop was "
                "cut from a larger technical drawing around one symbol, so wires may run off "
                "its edges. Compare the drawn shape with each option: line thickness, the grid "
                "of the paper, scanning noise, a quarter turn and the symbol's position in the "
                "crop do not change which symbol it is."
            ),
            criteria=criteria,
        )
    }


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def contact_sheet(items: Iterable[tuple[str, str]], *, cell: tuple[int, int] = (170, 150)) -> bytes:
    """PNG bytes of a row of small pictures, each with its label above it.

    ``items`` are ``(label, path)`` pairs, the path relative to the recipe. The sheet is only for
    looking at in the notebook; nothing sent to Jev comes from it.
    """
    pairs = list(items)
    if not pairs:
        raise ValueError("a contact sheet needs at least one picture")
    width = max(280, cell[0] * len(pairs))
    height = max(280, cell[1] + 24)
    sheet = si.Canvas(width, height, "light")
    for index, (label, path) in enumerate(pairs):
        left = index * cell[0]
        thumbnail = open_image(path)
        thumbnail.thumbnail((cell[0] - 8, cell[1]))
        sheet.image.paste(thumbnail, (left + 4, 22))
        sheet.text(left + 6, 6, label, "ink", 1)
    return sheet.png()


@dataclass(frozen=True)
class Outcome:
    """What Python decided for one example: an answer or a review, with the reason.

    ``choice`` is what Jev chose and is kept even when the example goes to review, so a review
    shows what triggered it. ``label`` is the delivered answer, or ``None`` for a review.
    """

    sheet: str
    kind: str
    choice: str
    label: str | None
    reason: str
    answer: Any = field(default=None, repr=False, compare=False)


def choose_threshold(
    answers: Iterable[ChoiceAnswer], gold: Iterable[str], *, target_accuracy: float
) -> tuple[float | None, int]:
    """Freeze a validation cutoff and count its candidates. None means withhold all deliveries.

    Only an answer that can be delivered sets the bar, so ``unknown`` answers are left out.
    """
    eligible = [
        (a.choice == g, a.confidence)
        for a, g in zip(answers, gold, strict=True)
        if a.choice != UNKNOWN
    ]
    if not eligible:
        return None, 0
    try:
        threshold = select_confidence_threshold(
            [right for right, _ in eligible],
            [confidence for _, confidence in eligible],
            target_accuracy=target_accuracy,
        )
    except ValueError as error:
        if str(error) != f"no threshold reaches accuracy {target_accuracy}":
            raise
        return None, len(eligible)
    return threshold, len(eligible)


def decide_symbol(sheet: str, answer: Any, threshold: float | None) -> Outcome:
    """Deliver a symbol only when Jev is confident; otherwise queue a review.

    ``unknown`` is a deferral ("ask a person"), so it is always a review, whatever its
    confidence. Every symbol is delivered when the answer's confidence is at least ``threshold``
    and is a review below it. With no validated threshold, every symbol goes to review. The rule
    is code, so it holds whatever the model answers: an option that is not in the legend's list
    raises instead of being delivered.
    """
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold!r}")
    if answer.choice not in OPTIONS:
        raise ValueError(f"{answer.choice!r} is not one of {OPTIONS}")
    if answer.choice == UNKNOWN:
        return Outcome(sheet, REVIEW, answer.choice, None, "the answer is unknown", answer)
    if threshold is None:
        return Outcome(sheet, REVIEW, answer.choice, None, "no validated threshold", answer)
    # Written so that a NaN confidence (every comparison with it is False) is a review, not a delivery.
    if not answer.confidence >= threshold:
        return Outcome(sheet, REVIEW, answer.choice, None, "confidence below the threshold", answer)
    return Outcome(sheet, ANSWERED, answer.choice, answer.choice, "confident answer", answer)


def queue_reviews(queue: ReviewQueue, outcomes: Iterable[Outcome]) -> Routed:
    """Submit every outcome that is a review to ``queue`` with its reason; nothing else happens.

    A delivered symbol writes nothing: no log entry, no change to a drawing and no message. The
    item keeps the sheet identifier and what Jev chose.
    """
    return fill_review_queue(
        queue,
        outcomes,
        needs_review=lambda o: o.kind == REVIEW,
        item=lambda o: {"sheet": o.sheet, "model_choice": o.choice},
        reason=lambda o: o.reason,
        answer=lambda o: o.answer,
        key=lambda o: o.sheet,
    )
