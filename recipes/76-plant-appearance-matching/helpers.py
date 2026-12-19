"""Python's half of recipe 76: the appearance groups, the request Jev sees, the question and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the groups, their labeled examples, the question and the rules
come from one place.

The pattern this file shows (labeled example images inside fixed ``Choice`` criteria):

* Python owns the appearance groups. Each group is one ``Group`` with two labeled example images
  under ``assets/``: a compact plant and a taller one of the same appearance.
* ``build_questions`` puts both of a group's examples into that option's criteria with
  ``image_reference``, so the examples are part of the question, not of the plant being matched.
* ``build_request`` puts the query photograph in the state once and returns every asset the
  request needs: the query and all the labeled examples. Every place an image appears adds a copy
  of it to the request (docs/vision.md), so the criteria's examples repeat on every call.
* ``gold_label`` and ``decide_group`` are rules that hold whatever the model answers. The output
  is a candidate appearance group only, never an identification of a plant.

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
ANSWERED, REVIEW = "answered", "review"  # what decide_group returns

# The visual traits that make up a plant's appearance, in the order the question names them.
TRAITS = ("leaf", "colour", "flower")

# The two labeled examples every group has, in the order the criteria show them.
EXAMPLE_SIZES = ("compact", "tall")


@dataclass(frozen=True)
class Group:
    """One supported appearance group: a name and the appearance its plants share."""

    name: str
    leaf: str  # the leaf shape: round, narrow or spiky
    colour: str  # the leaf colour
    flower: str  # the flower colour, or "none" for a plant with no flower

    def example_path(self, size: str) -> str:
        """Where this group's ``size`` labeled example is saved, relative to the recipe."""
        if size not in EXAMPLE_SIZES:
            raise ValueError(f"size must be one of {EXAMPLE_SIZES}, got {size!r}")
        return f"assets/example-{self.name.lower()}-{size}.png"

    @property
    def example_paths(self) -> tuple[str, ...]:
        return tuple(self.example_path(size) for size in EXAMPLE_SIZES)

    def appearance(self) -> dict[str, str]:
        return {"leaf": self.leaf, "colour": self.colour, "flower": self.flower}


# The names are invented (jev_cookbook.synthetic_images.fictional_name seeds 40, 43, 45 and 49).
# RAGOS and RIZOX differ in exactly one trait, the flower: that is the pair of similar groups a
# hidden flower cannot separate.
GROUPS = (
    Group("RAGOS", "round", "green", "pink"),
    Group("RIZOX", "round", "green", "amber"),
    Group("GEBIM", "spiky", "teal", "none"),
    Group("ROLAN", "narrow", "purple", "amber"),
)

# Python builds the option list: every supported group, then the one outcome this use case names.
OPTIONS = tuple(group.name for group in GROUPS) + (UNKNOWN,)


def candidates(visible: Mapping[str, str | None]) -> list[str]:
    """The supported groups whose appearance agrees with every trait that can be seen.

    ``visible`` maps each of ``TRAITS`` to the trait seen in a query, or to ``None`` for a trait
    the picture does not show (a plant label covers it). A group is a candidate when each seen
    trait equals its own and each hidden trait is allowed to be anything.
    """
    if set(visible) != set(TRAITS):
        raise ValueError(f"visible must name exactly {TRAITS}, got {sorted(visible)}")
    return [
        group.name
        for group in GROUPS
        if all(visible[t] is None or visible[t] == getattr(group, t) for t in TRAITS)
    ]


def gold_label(visible: Mapping[str, str | None] | None) -> str:
    """The right option for a query, derived from what it shows.

    ``None`` means no plant is in the pot. Otherwise the candidates decide: exactly one is that
    group's name, and none (an unsupported appearance) or two or more (a hidden trait leaves
    several groups possible) is ``unknown``.
    """
    if visible is None:
        return UNKNOWN
    found = candidates(visible)
    return found[0] if len(found) == 1 else UNKNOWN


def example_assets() -> dict[str, tuple[tuple[str, dict[str, Any]], ...]]:
    """``{group name: ((reference, asset), ...)}`` for every group, examples in ``EXAMPLE_SIZES``
    order and groups in ``GROUPS`` order.

    The files are read and validated on every call, so the result always follows the files on
    disk and every call returns fresh dictionaries.
    """
    found = {}
    for group in GROUPS:
        pairs = []
        for path in group.example_paths:
            asset = image_asset(path, root=ROOT)
            pairs.append((image_reference(asset), asset))
        found[group.name] = tuple(pairs)
    references = [reference for pairs in found.values() for reference, _ in pairs]
    if len(set(references)) != len(references):
        raise ValueError("two labeled examples share one image, which cannot show two plants")
    return found


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one example: what Jev sees and every image that goes with it.

    ``fields`` names the query photograph by a path relative to the recipe and also carries the
    capture identifier and the condition it was drawn under. Python keeps those two; the state
    holds only the query image's reference, once. The assets hold the query and every labeled
    example the question's criteria use, because a reference with no asset would be plain text.
    """
    asset = image_asset(fields["image"], root=ROOT)
    reference = image_reference(asset)
    assets = {ref: found for pairs in example_assets().values() for ref, found in pairs}
    assets[reference] = asset
    return {"query": reference}, assets


def build_questions() -> dict[str, Any]:
    """The one question asked about every example: which appearance group is the query plant?

    Each group's criteria hold its two labeled example images and a sentence on how to use them;
    ``unknown`` is words only. The same ``Choice`` is asked of every example, so the examples sit
    in the criteria and not in the state.
    """
    criteria: dict[str, Any] = {}
    for name, ((compact, _a), (tall, _b)) in example_assets().items():
        criteria[name] = (
            f"The appearance group {name}. Its labeled examples are {compact} (a compact plant) "
            f"and {tall} (a taller plant). The query shows this group when this is the only group "
            "whose examples agree with every visible trait: leaf shape, leaf colour and flower "
            "colour."
        )
    criteria[UNKNOWN] = (
        "The plant in the query cannot be given one group: its visible traits match no group "
        "above, the pot holds no plant, or a plant label hides a trait so that two or more "
        "groups still agree with everything visible."
    )
    return {
        "group": Choice(
            instructions=(
                "Which option is the appearance group of the potted plant in the `query` image? "
                "Each group option's criteria hold two labeled example images of that group: a "
                "compact plant and a taller one, seen straight on, in even light, on a plain "
                "background. Compare appearance, not photography or size: the query can be "
                "dimmer, noisier, smaller, shifted in the frame, on a windowsill, or have more or "
                "fewer leaves, and none of that changes its group. A plant's appearance is its "
                "leaf shape, its leaf colour and the colour of its flower, or that it has none."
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
    """What Python decided for one example: a candidate group or a review, with the reason.

    ``choice`` is what Jev chose and is kept even when the example goes to review, so a review
    shows what triggered it. ``label`` is the delivered candidate group, or ``None`` for a review.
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


def decide_group(capture: str, answer: Any, threshold: float | None) -> Outcome:
    """Deliver a candidate group only when Jev is confident; otherwise queue a review.

    ``unknown`` is a deferral ("ask a person"), so it is always a review, whatever its
    confidence. A group is delivered as a candidate when the answer's confidence is at least
    ``threshold`` and is a review below it. With no validated threshold, every group answer goes
    to review. The rule is code, so it holds whatever the model answers: an option that is not in
    the list Python built raises instead of being delivered.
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

    A delivered candidate group writes nothing: no log entry, no message and no change to any
    record. The item keeps the capture identifier and what Jev chose.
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
