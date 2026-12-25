"""See how a half-tile shift changes which sailboat fits in the winning crop."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFont

from jev_cookbook import Backend, Score
from jev_cookbook.labs.trial import Trial, picture

TILE = 320
TARGET_SPAN = (256, 384)  # Held-out horizontal bounds, excluding the right edge.
# Lowest expected score that counts as a winner: an average of "a matching fragment" (1).
MIN_WINNER = 1.0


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
    questions, assets, describe = {}, {}, {}
    for x in starts:
        ref = f"<tile_{x}>"
        assets[ref] = picture(image.crop((x, 0, x + TILE, image.height)))
        describe[ref] = (
            f"bounds ({x}, 0, {x + TILE}, {image.height}) of the {image.width} x "
            f"{image.height} scene: columns {x} to {x + TILE}, full height; column u of this "
            f"crop is column {x} + u of the scene"
        )
        questions[f"tile_{x}"] = Score(
            instructions=f"How much of the requested boat is visible in {ref}?",
            criteria=["No match", "A matching fragment", "The whole matching boat"],
        )
    state = {"target": "A boat with a yellow sail on the left and a coral sail on the right"}
    result = trial.decide(state, questions, assets=assets, describe=describe)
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
    if max((fixed | shifted).values()) < MIN_WINNER:
        return trial.finish(
            "No winning crop: no crop reaches a matching fragment",
            fixed=evaluate(fixed),
            augmented=augmented,
        )
    outcome = f"Winning crop covers {augmented['coverage']:.0%} of the target width"
    return trial.finish(outcome, fixed=evaluate(fixed), augmented=augmented)


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def overlay(winners: Sequence[tuple[str, int]]) -> Image.Image:
    """The scene with the seam at column 320, the boat's columns outlined, and one bar per crop.

    ``winners`` is a list of (label, start) pairs. Each bar spans the crop's columns and carries its label.
    """
    picture = scene()
    strip, top = 66, 54
    canvas = Image.new(
        "RGB", (picture.width, top + picture.height + strip * len(winners) + 8), "white"
    )
    canvas.paste(picture, (0, top))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Seam at column 320; boat columns outlined", fill="black", font=_font(34))
    draw.rectangle(
        (TARGET_SPAN[0], top, TARGET_SPAN[1] - 1, top + picture.height - 1),
        outline="black",
        width=4,
    )
    draw.line((320, top, 320, top + picture.height), fill="black", width=6)
    for row, (label, start) in enumerate(winners):
        y = top + picture.height + 8 + row * strip
        draw.rectangle((start, y, start + TILE - 1, y + strip - 8), fill="#444444")
        draw.text(
            (start + 8, y + 6), f"{label}: {start} to {start + TILE}", fill="white", font=_font(24)
        )
    return canvas


def crop_panel(start: int, title: str) -> Image.Image:
    """One crop at twice its size. The captions say which seam and boat edges fall inside it."""
    tile = scene().crop((start, 0, start + TILE, scene().height))
    tile = tile.resize((tile.width * 2, tile.height * 2), Image.Resampling.NEAREST)
    head = 136
    panel = Image.new("RGB", (tile.width, tile.height + head), "white")
    panel.paste(tile, (0, head))
    draw = ImageDraw.Draw(panel)
    font = _font(28)
    draw.text((8, 8), title, fill="black", font=font)
    seam_in = start <= 320 <= start + TILE
    draw.text(
        (8, 46),
        "Seam at 320: " + ("thick line" if seam_in else "outside this crop"),
        fill="black",
        font=font,
    )
    edges = {x: start <= x <= start + TILE for x in TARGET_SPAN}
    edge_text = ", ".join(f"{x} " + ("thin line" if edges[x] else "outside") for x in TARGET_SPAN)
    draw.text((8, 90), "Boat edges: " + edge_text, fill="black", font=font)
    for x in ([320] if seam_in else []) + [x for x, inside in edges.items() if inside]:
        px = min((x - start) * 2, tile.width - 3)
        draw.line((px, head, px, panel.height), fill="black", width=6 if x == 320 else 3)
    return panel
