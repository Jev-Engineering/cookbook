"""Python's half of recipe 75: the art direction, the request Jev sees, the questions and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the moodboard, the rubrics, the gold levels and the rules come
from one place.

The pattern this file shows (one ``Score`` per art-direction criterion, each illustrated by its
own moodboard tile):

* Python owns the art direction. ``CRITERIA`` names the three criteria, ``RUBRICS`` describes
  every level of each in words, and each criterion has one moodboard tile under ``assets/``.
* ``build_questions`` asks one ``Score`` per criterion and puts that criterion's tile into the
  question's instructions with ``image_reference``. Every place a reference appears adds a copy of
  the image to the request (docs/vision.md), so each tile goes in the one question it illustrates.
* ``build_request`` puts the illustration in the state once and returns every asset the request
  needs: the illustration and the three tiles. The three questions are independent, so they share
  one request.
* ``off_palette_share``, ``palette_level``, ``surface_level``, ``shapes_level`` and
  ``gold_verdict`` derive the gold from what was drawn. ``choose_gates``, ``decide`` and
  ``queue_reviews`` are the rules that act on the answers; they hold whatever the model answers.

No ``from __future__ import annotations`` here: ``load_helpers`` removes this module from
``sys.modules``, so ``typing.get_type_hints`` cannot resolve postponed annotations on a dataclass.
"""

from collections.abc import Iterable, Mapping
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

# The three art-direction criteria, in the order every table and report lists them.
PALETTE, SURFACE, SHAPES = "palette", "surface", "shapes"
CRITERIA = (PALETTE, SURFACE, SHAPES)

# The verdicts Python composes; ``review`` is the review outcome.
ON_BRIEF, REVISE, REVIEW = "on_brief", "revise", "review"
VERDICTS = (ON_BRIEF, REVISE, REVIEW)

# A criterion meets the art direction at this level or above. The rubrics' levels 2 and 3 both describe
# an illustration that follows the moodboard (3 exactly, 2 with one small departure).
PASS_LEVEL = 2

# The moodboard: one tile per criterion, each drawn by build_fixtures.py.
MOODBOARD = {
    PALETTE: "assets/moodboard-palette.png",
    SURFACE: "assets/moodboard-surface.png",
    SHAPES: "assets/moodboard-shapes.png",
}

# The art direction's colours. The cream ground is part of the palette, and the four paints are
# the colours the shapes may use. The off-palette paints are what a stray generation uses instead.
CREAM = (246, 238, 222)
PALETTE_PAINTS = {
    "clay": (192, 112, 84),
    "sage": (132, 158, 124),
    "slate": (66, 78, 96),
    "sand": (218, 180, 120),
}
OFF_PAINTS = {
    "magenta": (228, 32, 150),
    "cyan": (0, 190, 226),
    "lime": (160, 220, 0),
    "violet": (112, 40, 224),
}

# What each criterion's question says about its tile and what it leaves to the other questions.
# The tile's reference is inserted where ``{tile}`` stands.
FOCUS = {
    PALETTE: (
        "Rate how closely the colours of the shapes in the `illustration` image follow the art "
        "direction's palette. The palette is shown by this moodboard tile: {tile}. The cream "
        "ground is part of the palette and is not a shape. Judge colour only: outline strokes, "
        "grain and whether a shape is round or angular are rated by other questions."
    ),
    SURFACE: (
        "Rate how closely the surface of the shapes in the `illustration` image follows the art "
        "direction's rendering. The rendering is shown by this moodboard tile: {tile}. Judge the "
        "surface only: the colours and whether a shape is round or angular are rated by other "
        "questions."
    ),
    SHAPES: (
        "Rate how closely the shapes in the `illustration` image follow the art direction's "
        "shape language. The shape language is shown by this moodboard tile: {tile}. Judge the "
        "outline of each shape only: colour and surface are rated by other questions, and where "
        "the shapes sit in the frame does not matter."
    ),
}

# The rubrics, lowest level first. TypeSafe judges every level on its own, without its number or
# its neighbours (https://docs.typesafe.ai/primitives/score), so each description stands alone:
# it says what the illustration shows at that level, never "better than the level below".
RUBRICS = {
    PALETTE: (
        "None of the shapes in the illustration is painted in a colour from the moodboard "
        "palette: every shape uses a colour the palette does not have.",
        "Most of the shape area in the illustration is painted in colours the moodboard palette "
        "does not have, and palette colours cover only the smaller part.",
        "Most of the shape area in the illustration is painted in moodboard palette colours, and "
        "a colour the palette does not have covers the smaller part, as an accent.",
        "Every shape in the illustration is painted in a colour from the moodboard palette, in "
        "any proportion and any arrangement.",
    ),
    SURFACE: (
        "Outline strokes or grain are on every shape in the illustration, so none of the shapes "
        "reads as the clean flat fill the moodboard tile shows.",
        "Several shapes in the illustration have outline strokes or grain on them, and some "
        "clean flat fills can still be seen.",
        "The shapes in the illustration are clean flat fills except one, which has an outline "
        "stroke or a patch of grain.",
        "Every shape in the illustration is a clean flat fill with no outline stroke, grain, "
        "hatching or shading, like the shapes in the moodboard tile.",
    ),
    SHAPES: (
        "Every shape in the illustration is angular, with straight edges meeting at sharp "
        "corners, such as a triangle or a diamond; none is a rounded form like those in the "
        "moodboard tile.",
        "Most shapes in the illustration are angular, with straight edges meeting at sharp "
        "corners, and rounded forms like those in the moodboard tile are the smaller part.",
        "Most shapes in the illustration are rounded forms like those in the moodboard tile, "
        "such as circles and pills, and angular shapes with sharp corners are the smaller part.",
        "Every shape in the illustration is a rounded form like those in the moodboard tile, "
        "such as a circle or a pill, with no sharp corner.",
    ),
}

# Short names for the levels, for tables only; the questions send the descriptions above.
LEVEL_NAMES = ("none", "mostly off", "mostly on", "all on")


def off_palette_share(picture: Image.Image) -> float:
    """The share of the painted shape pixels in ``picture`` whose colour is off the palette.

    Every pixel must be the cream ground, a palette paint or an off-palette paint, so the share is
    measured on a flat drawing (no outline, grain or blur); build_fixtures.py redraws every
    illustration flat to measure it. Any other colour raises ``ValueError``, and so does a picture
    with no shape pixel.
    """
    on_colours = set(PALETTE_PAINTS.values())
    off_colours = set(OFF_PAINTS.values())
    on = off = 0
    for count, colour in picture.convert("RGB").getcolors(maxcolors=1 << 24):
        if colour in on_colours:
            on += count
        elif colour in off_colours:
            off += count
        elif colour != CREAM:
            raise ValueError(f"colour {colour!r} is neither the ground nor a known paint")
    if on + off == 0:
        raise ValueError("the picture has no shape pixel")
    return off / (on + off)


def palette_level(off_share: float) -> int:
    """The gold palette level from the share of shape pixels painted off the palette.

    The rubric's "most" means more than half: none off is level 3, less than half is 2, half or
    more but not all is 1, and all of it is 0. A share of exactly one half has no majority of
    palette colours, so it is level 1.
    """
    if not 0.0 <= off_share <= 1.0:
        raise ValueError(f"off_share must be between 0 and 1, got {off_share!r}")
    if off_share == 0.0:
        return 3
    if off_share < 0.5:
        return 2
    return 1 if off_share < 1.0 else 0


def surface_level(marked: int, shapes: int) -> int:
    """The gold surface level from how many of the ``shapes`` carry an outline stroke or grain.

    None marked is level 3, exactly one is level 2, every one is level 0, and anything between is
    level 1 ("several").
    """
    _check_counts(marked, shapes, "marked")
    if marked == 0:
        return 3
    if marked == 1:
        return 2
    return 0 if marked == shapes else 1


def shapes_level(angular: int, shapes: int) -> int:
    """The gold shapes level from how many of the ``shapes`` are angular.

    None angular is level 3, fewer than half is level 2, half or more but not all is level 1, and
    all of them is level 0.
    """
    _check_counts(angular, shapes, "angular")
    if angular == 0:
        return 3
    if 2 * angular < shapes:
        return 2
    return 1 if angular < shapes else 0


def _check_counts(part: int, shapes: int, name: str) -> None:
    if type(part) is not int or type(shapes) is not int or shapes < 2 or not 0 <= part <= shapes:
        raise ValueError(
            f"{name} must be a whole number from 0 to shapes (at least 2), got {part!r} of {shapes!r}"
        )


def gold_verdict(levels: Mapping[str, int]) -> str:
    """``on_brief`` when every criterion's gold level reaches ``PASS_LEVEL``, else ``revise``."""
    if set(levels) != set(CRITERIA):
        raise ValueError(f"levels must name exactly {CRITERIA}, got {sorted(levels)}")
    return ON_BRIEF if all(levels[c] >= PASS_LEVEL for c in CRITERIA) else REVISE


def moodboard_assets() -> dict[str, tuple[str, dict[str, Any]]]:
    """``{criterion: (reference, asset)}`` for the three tiles, in ``CRITERIA`` order.

    The files are read and validated on every call, so the result follows the files on disk.
    """
    found = {}
    for criterion in CRITERIA:
        asset = image_asset(MOODBOARD[criterion], root=ROOT)
        found[criterion] = (image_reference(asset), asset)
    if len({reference for reference, _ in found.values()}) != len(found):
        raise ValueError("two criteria share one moodboard tile, which cannot illustrate both")
    return found


def build_request(fields: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """``(state, assets)`` for one illustration: what Jev sees and every image that goes with it.

    ``fields`` names the illustration by a path relative to the recipe and also carries its
    identifier. Python keeps the identifier; the state holds only the illustration's reference,
    once. The assets hold the illustration and every tile the questions use, because a reference
    with no asset would be plain text.
    """
    asset = image_asset(fields["image"], root=ROOT)
    reference = image_reference(asset)
    assets = {ref: tile for ref, tile in moodboard_assets().values()}
    if reference in assets:
        raise ValueError(f"{fields['image']!r} has the bytes of a moodboard tile")
    assets[reference] = asset
    return {"illustration": reference}, assets


def build_questions(*, every_tile: bool = False) -> dict[str, Score]:
    """One ``Score`` per criterion, each with its own tile in its instructions.

    ``every_tile=True`` builds the alternative the notebook only counts and never sends: the whole
    moodboard (all three tiles) in every question.
    """
    tiles = moodboard_assets()
    questions = {}
    for criterion in CRITERIA:
        if every_tile:
            shown = ", ".join(tiles[c][0] for c in CRITERIA)
        else:
            shown = tiles[criterion][0]
        questions[criterion] = Score(
            instructions=FOCUS[criterion].format(tile=shown), criteria=list(RUBRICS[criterion])
        )
    return questions


@dataclass(frozen=True)
class CriterionScore:
    """One criterion's answer as Python keeps it: the expected ``score``, the most probable
    ``level``, the ``confidence`` and whether the level cleared that criterion's gate."""

    criterion: str
    score: float
    level: int
    confidence: float
    delivered: bool


@dataclass(frozen=True)
class Verdict:
    """What Python decided for one illustration, with the reason and every criterion's score.

    ``revise`` names the delivered criteria whose level is below ``PASS_LEVEL``; ``withheld`` the
    criteria whose confidence did not clear the gate. Every criterion's score is kept whatever the
    verdict, so a review shows what triggered it.
    """

    illustration: str
    kind: str
    reason: str
    scores: tuple[CriterionScore, ...]
    revise: tuple[str, ...]
    withheld: tuple[str, ...]
    result: Any = field(default=None, repr=False, compare=False)


def choose_gates(
    results: Iterable[Mapping[str, Any]],
    golds: Iterable[Mapping[str, int]],
    *,
    target_accuracy: float,
) -> dict[str, float | None]:
    """One confidence gate per criterion, frozen on validation.

    A criterion's answer is right when its most probable level equals the gold level. The gate is
    the lowest confidence at which every answer that clears it reaches ``target_accuracy``
    (``select_confidence_threshold``). ``None`` means no confidence reaches it, and that
    criterion is then never delivered.
    """
    results, golds = list(results), list(golds)
    if len(results) != len(golds) or not results:
        raise ValueError("choose_gates needs one gold label per result, and at least one")
    gates: dict[str, float | None] = {}
    for criterion in CRITERIA:
        right = [
            int(score_level(r[criterion])) == g[criterion]
            for r, g in zip(results, golds, strict=True)
        ]
        confidence = [r[criterion].confidence for r in results]
        try:
            gates[criterion] = select_confidence_threshold(
                right, confidence, target_accuracy=target_accuracy
            )
        except ValueError as error:
            if str(error) != f"no threshold reaches accuracy {target_accuracy}":
                raise
            gates[criterion] = None
    return gates


def criterion_scores(
    result: Mapping[str, Any], gates: Mapping[str, float | None]
) -> tuple[CriterionScore, ...]:
    """Every criterion's score, level and confidence, and whether it cleared its gate.

    A NaN confidence fails the comparison, so it never clears a gate, and a criterion with no
    validated gate (``None``) is never delivered.
    """
    scores = []
    for criterion in CRITERIA:
        answer = result[criterion]
        gate = gates[criterion]
        if gate is not None and not 0.0 <= gate <= 1.0:
            raise ValueError(f"the {criterion} gate must be between 0 and 1, got {gate!r}")
        level = int(score_level(answer))
        if level not in range(len(RUBRICS[criterion])):
            raise ValueError(f"{criterion} level {level!r} is not a level of its rubric")
        delivered = gate is not None and answer.confidence >= gate
        scores.append(CriterionScore(criterion, answer.score, level, answer.confidence, delivered))
    return tuple(scores)


def decide(
    illustration: str, result: Mapping[str, Any], gates: Mapping[str, float | None]
) -> Verdict:
    """Compose the three criterion answers about one illustration into a verdict.

    A criterion is delivered when its confidence is at least its gate. Any delivered criterion
    below ``PASS_LEVEL`` makes the verdict ``revise`` and names it, because one confident failure
    is enough to send the illustration back, whatever the withheld criteria would say. With no
    delivered failure, the verdict is ``on_brief`` only when every criterion was delivered; a
    withheld criterion sends the illustration to review, because its level is not known.
    """
    missing = [c for c in CRITERIA if c not in result]
    if missing:
        raise ValueError(f"the result does not answer {missing}")
    scores = criterion_scores(result, gates)
    revise = tuple(s.criterion for s in scores if s.delivered and s.level < PASS_LEVEL)
    withheld = tuple(s.criterion for s in scores if not s.delivered)
    if revise:
        kind, reason = REVISE, "a confident level below the art direction"
    elif withheld:
        kind, reason = REVIEW, "confidence below the threshold"
    else:
        kind, reason = ON_BRIEF, "every criterion confidently on the art direction"
    return Verdict(illustration, kind, reason, scores, revise, withheld, result)


def queue_reviews(queue: ReviewQueue, verdicts: Iterable[Verdict]) -> Routed:
    """Submit every verdict that is a review to ``queue`` with its reason; nothing else happens.

    An ``on_brief`` or ``revise`` verdict writes nothing: no message to an artist, no change to a
    file and no publication. The queued item keeps the illustration identifier, the withheld
    criteria and every criterion's most probable level.
    """
    return fill_review_queue(
        queue,
        verdicts,
        needs_review=lambda v: v.kind == REVIEW,
        item=lambda v: {
            "illustration": v.illustration,
            "withheld": list(v.withheld),
            "levels": {s.criterion: s.level for s in v.scores},
        },
        reason=lambda v: v.reason,
        answer=lambda v: v.result,
        key=lambda v: v.illustration,
    )


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def contact_sheet(items: Iterable[tuple[str, str]], *, cell: tuple[int, int] = (210, 172)) -> bytes:
    """PNG bytes of a row of small pictures, each with its caption above it.

    ``items`` are ``(caption, path)`` pairs, the path relative to the recipe. The sheet is only for
    looking at in the notebook; nothing sent to Jev comes from it.
    """
    pairs = list(items)
    if not pairs:
        raise ValueError("a contact sheet needs at least one picture")
    width = max(280, cell[0] * len(pairs))
    height = max(280, cell[1] + 24)
    sheet = si.Canvas(width, height, "paper")
    for index, (caption, path) in enumerate(pairs):
        left = index * cell[0]
        thumbnail = open_image(path)
        thumbnail.thumbnail((cell[0] - 8, cell[1]))
        sheet.image.paste(thumbnail, (left + 4, 22))
        sheet.text(left + 6, 6, caption, "ink", 1)
    return sheet.png()
