"""See how a half-tile shift changes which sailboat fits in the winning crop."""

from __future__ import annotations

from PIL import Image, ImageDraw

from jev_cookbook import Backend, Score
from jev_cookbook.labs.trial import Trial, picture

TILE = 320
TARGET_SPAN = (256, 384)  # Held-out horizontal bounds, excluding the right edge.


def scene() -> Image.Image:
    """Draw a regatta with two easily confused boats at the grid seams."""
    image = Image.new("RGB", (960, 320), "#d8f1f5")
    draw = ImageDraw.Draw(image)
    draw.ellipse((760, 26, 824, 90), fill="#ffdc83")
    draw.rectangle((0, 213, 959, 319), fill="#218398")
    for y in range(240, 320, 22):
        for x in range(y % 73, 960, 73):
            draw.line((x, y, x + 34, y), fill="#7ed5d8", width=3)

    yellow, coral = "#ffc62f", "#ec514a"
    for x, left, right in (
        (96, "#189886", "white"),
        (320, yellow, coral),
        (640, coral, yellow),
        (864, "white", "#774fb0"),
    ):
        draw.line((x, 70, x, 206), fill="#173451", width=4)
        draw.polygon([(x - 6, 80), (x - 6, 193), (x - 59, 193)], fill=left)
        draw.polygon([(x + 6, 98), (x + 6, 193), (x + 56, 193)], fill=right)
        hull = [(x - 64, 202), (x + 63, 202), (x + 42, 226), (x - 44, 226)]
        draw.polygon(hull, fill="#173451")
    return image


def grid(width: int, stride: int) -> list[int]:
    """Start at the left edge and anchor the final full tile at the right edge."""
    if width < TILE or not 0 < stride <= TILE:
        raise ValueError("Use at least one full tile and a positive stride up to its width")
    return [*range(0, width - TILE, stride), width - TILE]


def score_tiles(trial: Trial, image: Image.Image, starts: list[int]) -> dict[int, float]:
    """Ask one Score question per crop in a single request."""
    questions, assets = {}, {}
    for x in starts:
        ref = f"<tile_{x}>"
        assets[ref] = picture(image.crop((x, 0, x + TILE, image.height)))
        questions[f"tile_{x}"] = Score(
            instructions=f"How much of the requested boat is visible in {ref}?",
            criteria=["No match", "A matching fragment", "The whole matching boat"],
        )
    state = {"target": "A boat with a yellow sail on the left and a coral sail on the right"}
    result = trial.decide(state, questions, assets=assets)
    return {x: result[f"tile_{x}"].score for x in starts}


def evaluate(scores: dict[int, float]) -> dict:
    """Pick by expected score, keeping the first crop on ties. Then grade its coverage."""
    x = max(scores, key=scores.get)
    left, right = TARGET_SPAN
    # All crops span the full height, so horizontal overlap suffices.
    overlap = max(0, min(x + TILE, right) - max(x, left))
    return {
        "left": x,
        "score": round(scores[x], 3),
        "coverage": overlap / (right - left),
        "contains": overlap == right - left,
    }


def run(
    *, challenge: bool = False, backend: Backend | None = None, offset_grid: bool = True
) -> dict:
    """Compare a fixed grid with the same grid plus two views across its seams.

    ``offset_grid=False`` skips the half-tile pass, so only the fixed grid is scored.
    """

    def script(state, questions, rng):
        weights = {
            "tile_0": [5, 80, 15],
            "tile_320": [15, 80, 5],
            "tile_640": [90, 9, 1],
            "tile_160": [1, 8, 91],
            "tile_480": [1, 1, 98] if challenge else [85, 10, 5],
        }
        return {name: weights[name] for name in questions}

    trial = Trial(backend, script)
    image = scene()
    fixed = score_tiles(trial, image, grid(image.width, TILE))
    extra = [x for x in grid(image.width, TILE // 2) if x not in fixed] if offset_grid else []
    shifted = score_tiles(trial, image, extra) if extra else {}
    augmented = evaluate(fixed | shifted)
    outcome = f"Winning crop covers {augmented['coverage']:.0%} of the target width"
    return trial.finish(outcome, fixed=evaluate(fixed), augmented=augmented)
