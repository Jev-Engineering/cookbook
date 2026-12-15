"""Python's half of recipe 74: the swatch collection, the request Jev sees, the question and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the collection, the images' references, the question and the
rules come from one place.

The pattern this file shows (reference images inside fixed ``Choice`` criteria):

* Python owns the collection. Each material is one ``Swatch`` and its reference image is a file
  under ``assets/``.
* ``build_questions`` puts each swatch's reference into that option's criteria with
  ``image_reference``, so the reference is part of the question, not of the example. No option
  label and no criterion is a hex or RGB value: the reference image carries the colour, and any
  numeric colour comparison would be computed here, in Python.
* ``build_request`` puts the query photograph in the state once and returns every asset the
  request needs: the query and all the references. Every place a reference appears adds a copy of
  that image to the request (docs/vision.md), so the criteria's references repeat on every call.
* ``visible_features``, ``gold_label`` and ``decide_swatch`` are rules that hold whatever the
  model answers.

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
from jev_cookbook.vision import image_asset, image_reference, resolve_asset_path

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

NO_MATCH, UNCERTAIN = "no_match", "uncertain"
ANSWERED, REVIEW = "answered", "review"  # what decide_swatch returns

# The visual features that make up a material's appearance, in the order the question names them:
# its colour (a named colour, never a number), its pattern (the large repeat) and its texture (the
# fine surface detail).
ATTRIBUTES = ("colour", "pattern", "texture")

# How each photograph was taken. "studio" is the reference's own even white light on a plain
# background, with the sample only shifted in the frame; "warm", "cool" and "dim" change the light;
# "table" lays the sample on a table; "soft" is out of focus.
CONDITIONS = ("studio", "warm", "cool", "dim", "table", "soft")

# The feature a condition takes out of a photograph. Soft focus blurs away the fine texture and
# leaves the colour and the large pattern readable; every other condition shows all three.
HIDES = {"soft": "texture"}


@dataclass(frozen=True)
class Swatch:
    """One material of the invented collection: a name, its kind and its appearance."""

    name: str
    material: str  # textile, paint or flooring: what kind of sample it is
    colour: str  # a named colour
    pattern: str  # the large repeat: stripe, plain or plank
    texture: str  # the fine surface detail: weave, fleck, smooth or grain

    @property
    def reference_path(self) -> str:
        """Where this swatch's reference image is saved, relative to the recipe."""
        return f"assets/reference-{self.name.lower()}.png"

    def appearance(self) -> dict[str, str]:
        return {"colour": self.colour, "pattern": self.pattern, "texture": self.texture}


# The names are invented (jev_cookbook.synthetic_images.fictional_name seeds 20, 18, 28, 31, 26
# and 29). KESAX and NABAN differ in exactly one feature, the fine texture: they are the two
# swatches close in appearance, and the pair a photograph that does not resolve texture cannot
# separate.
COLLECTION = (
    Swatch("KESAX", "textile", "sage", "stripe", "weave"),
    Swatch("NABAN", "textile", "sage", "stripe", "fleck"),
    Swatch("LIPIX", "paint", "clay", "plain", "smooth"),
    Swatch("NOTUN", "paint", "slate", "plain", "smooth"),
    Swatch("RINER", "flooring", "walnut", "plank", "grain"),
    Swatch("PRANIS", "flooring", "oat", "plank", "grain"),
)

# Python builds the option list: every swatch, then the two outcomes this use case names.
OPTIONS = tuple(swatch.name for swatch in COLLECTION) + (NO_MATCH, UNCERTAIN)


def visible_features(
    appearance: Mapping[str, str] | None, condition: str
) -> dict[str, str | None] | None:
    """What a photograph taken under ``condition`` shows of a material's ``appearance``.

    ``appearance`` maps each of ``ATTRIBUTES`` to the feature the material has, or is ``None``
    for a photograph with no sample in it. A feature that ``condition`` hides (``HIDES``) maps to
    ``None``; every other feature is shown as it is. Light changes how a colour looks, not which
    material it is, so no lighting condition hides a feature.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}: expected one of {CONDITIONS}")
    if appearance is None:
        return None
    if set(appearance) != set(ATTRIBUTES):
        raise ValueError(f"appearance must name exactly {ATTRIBUTES}, got {sorted(appearance)}")
    hidden = HIDES.get(condition)
    return {a: None if a == hidden else appearance[a] for a in ATTRIBUTES}


def candidates(visible: Mapping[str, str | None]) -> list[str]:
    """The collection's swatches whose appearance agrees with every feature that can be seen.

    ``visible`` maps each of ``ATTRIBUTES`` to the feature seen in a query, or to ``None`` for a
    feature the photograph does not show. A swatch is a candidate when each seen feature equals
    its own and each hidden feature is allowed to be anything.
    """
    if set(visible) != set(ATTRIBUTES):
        raise ValueError(f"visible must name exactly {ATTRIBUTES}, got {sorted(visible)}")
    return [
        swatch.name
        for swatch in COLLECTION
        if all(visible[a] is None or visible[a] == getattr(swatch, a) for a in ATTRIBUTES)
    ]


def gold_label(visible: Mapping[str, str | None] | None) -> str:
    """The right option for a query, derived from what it shows.

    ``None`` means no material sample is in the photograph. Otherwise the candidates decide: none
    means the material is not in the collection (``no_match``), exactly one is that swatch's
    name, and two or more mean the photograph cannot say which (``uncertain``).
    """
    if visible is None:
        return NO_MATCH
    found = candidates(visible)
    if not found:
        return NO_MATCH
    return found[0] if len(found) == 1 else UNCERTAIN


def reference_assets() -> dict[str, tuple[str, dict[str, Any]]]:
    """``{swatch name: (reference, asset)}`` for every swatch, in collection order.

    The six files are read and validated on every call, so the result always follows the files
    on disk and every call returns fresh dictionaries.
    """
    found = {}
    for swatch in COLLECTION:
        asset = image_asset(swatch.reference_path, root=ROOT)
        found[swatch.name] = (image_reference(asset), asset)
    if len({reference for reference, _ in found.values()}) != len(found):
        raise ValueError("two swatches share one reference image, which cannot tell them apart")
    return found


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one example: what Jev sees and every image that goes with it.

    ``fields`` names the query photograph by a path relative to the recipe and also carries the
    capture identifier and the condition it was taken under. Python keeps those two; the state
    holds only the query image's reference, once. The assets hold the query and every reference
    the question's criteria use, because a reference with no asset would be plain text.
    """
    asset = image_asset(fields["image"], root=ROOT)
    reference = image_reference(asset)
    assets = {ref: found for ref, found in reference_assets().values()}
    assets[reference] = asset
    return {"query": reference}, assets


def build_questions() -> dict[str, Any]:
    """The one question asked about every example: which swatch is the material in the query?

    Each swatch's criteria hold its reference image and a sentence on how to use it; the two
    outcome options are words only. The same ``Choice`` is asked of every example, so the
    references sit in the criteria and not in the state. No criterion names a colour as a number.
    """
    criteria: dict[str, Any] = {}
    for name, (reference, _asset) in reference_assets().items():
        criteria[name] = (
            f"The collection swatch {name}. Its reference image is {reference}. The query shows "
            "this material when this is the only reference that agrees with every visible "
            "feature: colour (allowing for the colour of the light), pattern and texture."
        )
    criteria[NO_MATCH] = (
        "The material in the query is not any swatch above: every reference differs in at least "
        "one visible feature, or the query shows no material sample at all."
    )
    criteria[UNCERTAIN] = (
        "What the query shows fits two or more of the swatches above: each agrees with every "
        "visible feature, so detail the photograph does not resolve leaves multiple possible "
        "matches."
    )
    return {
        "swatch": Choice(
            instructions=(
                "Which option is the material sample shown in the `query` image? Each swatch "
                "option's criteria hold that swatch's reference image: the sample seen flat, in "
                "even white light, on a plain background. Compare the material, not the "
                "photograph: the query can be lit warmer, cooler or dimmer, be out of focus, be "
                "shifted in the frame or lie on a table, and none of that changes which material "
                "it is. A material's appearance is its colour, its pattern (the large repeat: "
                "stripes, planks or none) and its texture (the fine surface detail: a woven grid, "
                "flecks, wood grain or none)."
            ),
            criteria=criteria,
        )
    }


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def contact_sheet(items: Iterable[tuple[str, str]], *, cell: tuple[int, int] = (160, 180)) -> bytes:
    """PNG bytes of a row of small pictures, each with its label above it.

    ``items`` are ``(label, path)`` pairs, the path relative to the recipe. The sheet is only for
    looking at in the notebook; nothing sent to Jev comes from it.
    """
    pairs = list(items)
    if not pairs:
        raise ValueError("a contact sheet needs at least one picture")
    width = max(280, cell[0] * len(pairs))
    height = max(280, cell[1] + 24)
    sheet = si.Canvas(width, height, "paper")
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

    capture: str
    kind: str
    choice: str
    label: str | None
    reason: str
    answer: Any = field(default=None, repr=False, compare=False)


def choose_threshold(
    answers: Iterable[ChoiceAnswer], gold: Iterable[str], *, target_accuracy: float
) -> tuple[float | None, int]:
    """Freeze a validation cutoff and count its candidates. None means withhold all deliveries."""
    eligible = [
        (a.choice == g, a.confidence)
        for a, g in zip(answers, gold, strict=True)
        if a.choice != UNCERTAIN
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


def decide_swatch(capture: str, answer: Any, threshold: float | None) -> Outcome:
    """Deliver a swatch or ``no_match`` only when Jev is confident; otherwise queue a review.

    ``uncertain`` is a deferral ("ask a person"), so it is always a review, whatever its
    confidence. Every other option, ``no_match`` included, is delivered when the answer's
    confidence is at least ``threshold`` and is a review below it. ``no_match`` is not exempted
    from that gate. With no validated threshold, every eligible answer goes to review.
    The rule is code, so it holds whatever the model answers: an option that is
    not in the collection's list raises instead of being delivered.
    """
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold!r}")
    if answer.choice not in OPTIONS:
        raise ValueError(f"{answer.choice!r} is not one of {OPTIONS}")
    if answer.choice == UNCERTAIN:
        return Outcome(capture, REVIEW, answer.choice, None, "the answer is uncertain", answer)
    if threshold is None:
        return Outcome(capture, REVIEW, answer.choice, None, "no validated threshold", answer)
    # Written so that a NaN confidence (every comparison with it is False) is a review, not a delivery.
    if not answer.confidence >= threshold:
        return Outcome(
            capture, REVIEW, answer.choice, None, "confidence below the threshold", answer
        )
    return Outcome(capture, ANSWERED, answer.choice, answer.choice, "confident answer", answer)


def queue_reviews(queue: ReviewQueue, outcomes: Iterable[Outcome]) -> Routed:
    """Submit every outcome that is a review to ``queue`` with its reason; nothing else happens.

    A delivered answer, ``no_match`` included, writes nothing: no log entry, no message and no
    change to an order or a sample record. The item keeps the capture identifier and what Jev chose.
    """
    return fill_review_queue(
        queue,
        outcomes,
        needs_review=lambda o: o.kind == REVIEW,
        item=lambda o: {"capture": o.capture, "model_choice": o.choice},
        reason=lambda o: o.reason,
        answer=lambda o: o.answer,
        key=lambda o: o.capture,
    )
