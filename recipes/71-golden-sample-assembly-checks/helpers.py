"""Python's half of recipe 71: the rubric, the reference images, the request Jev sees and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the rubric, the images' references, the question and the rules
come from one place.

The pattern this file shows (reference images inside ordered ``Score`` criteria):

* Python owns the rubric. ``LEVELS`` defines every level in words, lowest first, and
  ``gold_level`` derives an assembly's level from the faults that were drawn, never typed in.
* ``build_questions`` puts each level's reference image into that level's criterion with
  ``image_reference``, so the good and defective examples are part of the question, not of the
  state. Every place a reference appears adds a copy of that image to the request
  (docs/vision.md), so the criteria's references go with every call.
* ``build_request`` puts the query image in the state once and returns every asset the request
  needs: the query and the four references.
* ``choose_threshold``, ``decide`` and ``inspection_candidates`` are the rules that turn a score
  into an outcome, and ``queue_reviews`` is the one simulated side effect. They hold whatever the
  model answers.

No ``from __future__ import annotations`` here: ``load_helpers`` removes this module from
``sys.modules``, so ``typing.get_type_hints`` cannot resolve postponed annotations on a dataclass.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Score
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import score_level, select_confidence_threshold
from jev_cookbook.simulation import ReviewQueue, Routed, fill_review_queue
from jev_cookbook.vision import image_asset, image_reference, resolve_asset_path

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

# The faults the generator can draw, by name. Python reads the gold level from this list.
REVERSED = "bracket_reversed"  # the amber bracket's arrow points left instead of right
NO_BRACKET = "bracket_missing"  # the bracket is not on its rail
BOLTS = ("bolt_tl", "bolt_tr", "bolt_bl", "bolt_br")  # a corner bolt is missing (its hole shows)
NO_CLIP = "clip_missing"  # the green cable clip is missing
WASHER = "loose_washer"  # a loose washer lies on the plate
FAULTS = (REVERSED, NO_BRACKET, *BOLTS, NO_CLIP, WASHER)

# How far, in pixels, the bracket may sit from the centre of its rail. The two alignment marks are
# drawn this far outside the bracket's ends, so a bracket within it has both ends between the marks.
TOLERANCE = 10

# The rubric, lowest level first. TypeSafe judges every level on its own, without its number or its
# neighbours (the Score page), so each description stands alone: it says what the assembly shows,
# never "worse than the level below".
LEVEL_NAMES = ("wrong_build", "incomplete", "misaligned", "matches_golden")
LEVELS = (
    "The assembly is built wrong at its core: the amber bracket is missing from its rail, or it is "
    "fitted the wrong way round, so the arrow on it points left instead of right. Other parts may "
    "also be missing or out of place.",
    "The amber bracket is on its rail with its arrow pointing right, but the assembly is "
    "incomplete or has something on it that does not belong: at least one of the four corner "
    "bolts or the green cable clip is missing (a bare bolt hole or an empty spot shows), or a loose "
    "object lies on the plate.",
    "Every part is present and fitted the right way round and nothing loose lies on the plate, "
    "but the amber bracket sits off centre on its rail: one of its ends reaches past one of the "
    "two dark alignment marks beside it.",
    "The assembly matches the golden sample: all four corner bolts and the green cable clip are "
    "present, nothing loose lies on the plate, and the amber bracket points right with both of "
    "its ends between the two dark alignment marks on its rail.",
)
GOLDEN = len(LEVELS) - 1  # the top level: an assembly that matches the golden sample

# What the rule decides for each assembly.
PASS, INSPECT, REVIEW = "pass", "inspect", "review"


def gold_level(faults: Iterable[str], offset: int) -> int:
    """The rubric level of an assembly drawn with ``faults`` and its bracket ``offset`` pixels
    from the centre of its rail, read from the rule the rubric states.

    A missing or reversed bracket is the lowest level whatever else is wrong. Otherwise any
    missing bolt or clip, or a loose washer, is the next level. Otherwise a bracket further from
    the centre than ``TOLERANCE`` is misaligned, and an assembly with none of these matches the
    golden sample. An unknown fault name raises: a drawing nobody has labelled gets no level.
    """
    faults = tuple(faults)
    unknown = [name for name in faults if name not in FAULTS]
    if unknown:
        raise ValueError(f"unknown faults {unknown}: not in {FAULTS}")
    if type(offset) is not int:
        raise ValueError(f"offset must be a whole number of pixels, got {offset!r}")
    if REVERSED in faults or NO_BRACKET in faults:
        return LEVEL_NAMES.index("wrong_build")
    if any(name in faults for name in (*BOLTS, NO_CLIP, WASHER)):
        return LEVEL_NAMES.index("incomplete")
    if abs(offset) > TOLERANCE:
        return LEVEL_NAMES.index("misaligned")
    return GOLDEN


@dataclass(frozen=True)
class Reference:
    """One reference image in the rubric: the level it illustrates and what it shows."""

    level: int
    name: str
    faults: tuple[str, ...]
    offset: int

    @property
    def path(self) -> str:
        """Where the reference image is saved, relative to the recipe."""
        return f"assets/reference-{self.name}.png"


# One reference image per level: the golden sample itself and one defective example of each
# other level. A missing clip, a loose washer and a missing bracket are never illustrated.
REFERENCES = (
    Reference(0, "reversed-bracket", (REVERSED,), 0),
    Reference(1, "missing-bolt", ("bolt_br",), 0),
    Reference(2, "bracket-off-centre", (), 26),
    Reference(3, "golden-sample", (), 0),
)


def reference_assets() -> list[tuple[str, dict[str, Any]]]:
    """``[(reference, asset)]`` for every level's reference image, lowest level first.

    The files are read and validated on every call, so the result always follows the files on
    disk and every call returns fresh dictionaries.
    """
    found = []
    for reference in REFERENCES:
        asset = image_asset(reference.path, root=ROOT)
        found.append((image_reference(asset), asset))
    if len({ref for ref, _ in found}) != len(found):
        raise ValueError("two levels share one reference image, which cannot tell them apart")
    return found


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one assembly: what Jev sees and every image that goes with it.

    ``fields`` names the query image by a path relative to the recipe and also carries the capture
    identifier and the condition it was photographed under. Python keeps those two; the state holds
    only the query image's reference, once. The assets hold the query and every reference the
    question's criteria use, because a reference with no asset would be plain text.
    """
    asset = image_asset(fields["image"], root=ROOT)
    reference = image_reference(asset)
    assets = dict(reference_assets())
    if reference in assets:
        raise ValueError(f"{fields['image']} is one of the rubric's own reference images")
    assets[reference] = asset
    return {"query": reference}, assets


def build_questions() -> dict[str, Any]:
    """The one question asked about every assembly: which rubric level does it reach?

    Each level's criterion is its description in words and the reference image that illustrates
    it. The same ``Score`` is asked of every assembly, so the references sit in the criteria and
    not in the state.
    """
    criteria = [
        f"{text} Reference image of an assembly at this level: {reference}."
        for text, (reference, _asset) in zip(LEVELS, reference_assets(), strict=True)
    ]
    return {
        "conformity": Score(
            instructions=(
                "How closely does the assembly in the `query` image match the golden sample? "
                "Each level's criterion describes the assembly in words and holds a reference "
                "image of an assembly at that level, photographed straight down in even light. "
                "Compare the parts, not the photography: the query can be dimmer, noisier or "
                "shifted on the bench, and none of that changes its level."
            ),
            criteria=criteria,
        )
    }


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def contact_sheet(items: Iterable[tuple[str, str]], *, cell: tuple[int, int] = (200, 150)) -> bytes:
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
    """What Python decided for one assembly: pass, inspect or review, with the reason.

    ``level`` is the most probable level and ``confidence`` the answer's confidence; both are kept
    for a review too, so a person sees what triggered it.
    """

    capture: str
    kind: str
    level: int
    confidence: float
    reason: str
    answer: Any = field(default=None, repr=False, compare=False)


def choose_threshold(
    answers: Iterable[Any], gold: Iterable[int], *, target_accuracy: float
) -> float | None:
    """Freeze the confidence threshold on validation: the lowest confidence at which the answers
    that clear it reach ``target_accuracy``, where right means the most probable level equals the
    gold level. ``None`` means no threshold reaches it, and every assembly then goes to review."""
    answers, gold = list(answers), list(gold)
    right = [int(score_level(a)) == g for a, g in zip(answers, gold, strict=True)]
    try:
        return select_confidence_threshold(
            right, [a.confidence for a in answers], target_accuracy=target_accuracy
        )
    except ValueError as error:
        if str(error) != f"no threshold reaches accuracy {target_accuracy}":
            raise
        return None


def decide(capture: str, answer: Any, threshold: float | None) -> Outcome:
    """Turn one Score answer into an outcome, whatever the model answered.

    The level is the most probable one (``score_level``; a tie goes to the lower level, the more
    cautious reading). An answer whose confidence is below ``threshold`` is a review, and with no
    validated threshold every answer is. A confident answer at the golden level passes; a
    confident answer at any lower level makes the assembly an inspection candidate. An answer
    whose levels are not this rubric's raises instead of being decided.
    """
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold!r}")
    if sorted(answer.probabilities) != list(range(len(LEVELS))):
        raise ValueError(
            f"the answer's levels {sorted(answer.probabilities)} are not this rubric's"
        )
    level = int(score_level(answer))
    if threshold is None:
        return Outcome(capture, REVIEW, level, answer.confidence, "no validated threshold", answer)
    # Written so that a NaN confidence (every comparison with it is False) is a review.
    if not answer.confidence >= threshold:
        reason = "confidence below the threshold"
        return Outcome(capture, REVIEW, level, answer.confidence, reason, answer)
    if level == GOLDEN:
        return Outcome(capture, PASS, level, answer.confidence, "a confident golden match", answer)
    reason = f"a confident {LEVEL_NAMES[level]} rating"
    return Outcome(capture, INSPECT, level, answer.confidence, reason, answer)


def inspection_candidates(outcomes: Iterable[Outcome]) -> list[Outcome]:
    """The assemblies to inspect, the lowest level first and then in the order given.

    Only a confident rating below the golden level is a candidate. A review is not: it goes to the
    review queue, where a person decides. Python sorts; the model's answer only supplies the level.
    """
    found = [o for o in outcomes if o.kind == INSPECT]
    return sorted(found, key=lambda o: o.level)


def queue_reviews(queue: ReviewQueue, outcomes: Iterable[Outcome]) -> Routed:
    """Submit every outcome that is a review to ``queue`` with its reason; nothing else happens.

    A pass or an inspection candidate writes nothing: no log entry, no message and no change to any
    production system. The queued item keeps the capture identifier and the most probable level.
    """
    return fill_review_queue(
        queue,
        outcomes,
        needs_review=lambda o: o.kind == REVIEW,
        item=lambda o: {"capture": o.capture, "level": LEVEL_NAMES[o.level]},
        reason=lambda o: o.reason,
        answer=lambda o: o.answer,
        key=lambda o: o.capture,
    )
