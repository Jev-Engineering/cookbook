"""Python's half of recipe 72: the piece set, the request Jev sees, the question and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the piece categories, the images' references, the question and
the rules come from one place.

The pattern this file shows (reference images inside fixed ``Choice`` criteria, as recipe 69 does
for products):

* Python owns the category set of an invented tabletop game. Each category is one ``Piece`` and
  its reference image is a file under ``assets/``.
* ``build_questions`` puts each category's reference into that option's criteria with
  ``image_reference``, so the reference is part of the question, not of the example.
* ``build_request`` puts the photographed piece in the state once and returns every asset the
  request needs: the photograph and all the references. Every place a reference appears adds a
  copy of that image to the request (docs/vision.md), so the criteria's references repeat on
  every call.
* ``gold_label`` and ``decide_piece`` are rules that hold whatever the model answers.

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

UNKNOWN = "unknown"
ANSWERED, REVIEW = "answered", "review"  # what decide_piece returns

# The visual features that make up a piece's design, in the order the question names them.
ATTRIBUTES = ("form", "colour", "mark")
FORMS = ("token", "tile", "figurine", "card")
MARKS = ("dot", "ring", "cross", "triangle", "bars")


@dataclass(frozen=True)
class Piece:
    """One category of the invented game's pieces: a name and the design every piece of it has."""

    name: str
    form: str  # token (a disc), tile (a square), figurine (a standing pawn) or card
    colour: str  # the colour of the piece
    mark: str  # the white symbol printed on its face

    @property
    def reference_path(self) -> str:
        """Where this category's reference image is saved, relative to the recipe."""
        return f"assets/reference-{self.name.lower()}.png"

    def design(self) -> dict[str, str]:
        return {"form": self.form, "colour": self.colour, "mark": self.mark}


# The names are invented (jev_cookbook.synthetic_images.fictional_name seeds 30, 31, 33, 38, 39
# and 40), and so is the game. SEFA and NOTUN differ in exactly one feature, the mark (a dot and
# a ring): that is the pair a covered mark cannot separate.
CATEGORIES = (
    Piece("SEFA", "token", "red", "dot"),
    Piece("NOTUN", "token", "red", "ring"),
    Piece("DOMOX", "tile", "teal", "cross"),
    Piece("VIKAN", "figurine", "blue", "dot"),
    Piece("BAKUM", "card", "purple", "triangle"),
    Piece("RAGOS", "tile", "green", "bars"),
)

# Python builds the option list: every category, then the one fallback this use case names.
OPTIONS = tuple(piece.name for piece in CATEGORIES) + (UNKNOWN,)


def candidates(visible: Mapping[str, str | None]) -> list[str]:
    """The categories whose design agrees with every feature that can be seen.

    ``visible`` maps each of ``ATTRIBUTES`` to the feature seen in a photograph, or to ``None``
    for a feature the picture does not show (something covers it). A category is a candidate
    when each seen feature equals its own and each hidden feature is allowed to be anything.
    """
    if set(visible) != set(ATTRIBUTES):
        raise ValueError(f"visible must name exactly {ATTRIBUTES}, got {sorted(visible)}")
    return [
        piece.name
        for piece in CATEGORIES
        if all(visible[a] is None or visible[a] == getattr(piece, a) for a in ATTRIBUTES)
    ]


def gold_label(visible: Mapping[str, str | None] | None) -> str:
    """The right option for a photograph, derived from what it shows.

    ``None`` means no piece is in the image. Otherwise the candidates decide: exactly one is that
    category's name; none (a piece the game does not have) and two or more (the picture cannot
    say which) are both ``unknown``, the outcome that sends the piece to a person.
    """
    if visible is None:
        return UNKNOWN
    found = candidates(visible)
    return found[0] if len(found) == 1 else UNKNOWN


def reference_assets() -> dict[str, tuple[str, dict[str, Any]]]:
    """``{category name: (reference, asset)}`` for every category, in the set's order.

    The six files are read and validated on every call, so the result always follows the files
    on disk and every call returns fresh dictionaries.
    """
    found = {}
    for piece in CATEGORIES:
        asset = image_asset(piece.reference_path, root=ROOT)
        found[piece.name] = (image_reference(asset), asset)
    if len({reference for reference, _ in found.values()}) != len(found):
        raise ValueError("two categories share one reference image, which cannot tell them apart")
    return found


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one example: what Jev sees and every image that goes with it.

    ``fields`` names the photograph by a path relative to the recipe and also carries the capture
    identifier and the condition it was drawn under. Python keeps those two; the state holds only
    the photograph's reference, once. The assets hold the photograph and every reference the
    question's criteria use, because a reference with no asset would be plain text.
    """
    asset = image_asset(fields["image"], root=ROOT)
    reference = image_reference(asset)
    assets = {ref: found for ref, found in reference_assets().values()}
    assets[reference] = asset
    return {"photo": reference}, assets


def build_questions() -> dict[str, Any]:
    """The one question asked about every example: which category is the piece in the photo?

    Each category's criteria hold its reference image and a sentence on how to use it; the
    ``unknown`` option is words only. The same ``Choice`` is asked of every example, so the
    references sit in the criteria and not in the state.
    """
    criteria: dict[str, Any] = {}
    for name, (reference, _asset) in reference_assets().items():
        criteria[name] = (
            f"The piece category {name}. Its reference image is {reference}. The photo shows "
            "this category when this is the only reference whose piece agrees with every "
            "visible feature: form, colour and mark."
        )
    criteria[UNKNOWN] = (
        "The photo cannot be matched to exactly one category above: every reference differs "
        "from the piece in at least one visible feature, or something covers a feature so that "
        "two or more references agree with everything still visible."
    )
    return {
        "piece": Choice(
            instructions=(
                "Which option is the game piece shown in the `photo` image? Each category "
                "option's criteria hold that category's reference image: one piece seen "
                "straight on, in even light, on a plain background. Compare design, not "
                "photography: the photo can be dimmer, noisier, smaller, shifted in the frame or "
                "standing on a game board, and none of that changes the category. A piece's "
                "design is its form (a round token, a square tile, a standing figurine or a "
                "card), its colour and the white mark printed on it. A grey marker may lie on "
                "top of the piece and hide part of it."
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
    shows what triggered it. ``label`` is the delivered category, or ``None`` for a review.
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
    """Freeze a validation cutoff and count its candidates. None means withhold all deliveries.

    Only an answer that could be delivered sets the bar, so ``unknown`` answers (always a review)
    are left out of the selection.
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


def decide_piece(capture: str, answer: Any, threshold: float | None) -> Outcome:
    """Deliver a category only when Jev is confident; otherwise queue a review.

    ``unknown`` is a deferral ("ask a person"), so it is always a review, whatever its
    confidence. A category is delivered when the answer's confidence is at least ``threshold``
    and is a review below it. With no validated threshold, every category goes to review. The
    rule is code, so it holds whatever the model answers: an option that is not in the list
    Python built raises instead of being delivered.
    """
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold!r}")
    if answer.choice not in OPTIONS:
        raise ValueError(f"{answer.choice!r} is not one of {OPTIONS}")
    if answer.choice == UNKNOWN:
        return Outcome(capture, REVIEW, answer.choice, None, "the answer is unknown", answer)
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

    A delivered category writes nothing: no log entry, no message and no change to a score
    sheet. The item keeps the capture identifier and what Jev chose.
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
