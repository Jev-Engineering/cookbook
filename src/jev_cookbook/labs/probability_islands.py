"""Spend a single close-up on the strongest connected region of a parts tray."""

from __future__ import annotations

from collections.abc import Mapping
from math import fsum, isclose

from PIL import Image, ImageDraw, ImageFont

from jev_cookbook import Backend, Box, BoxAnswer, Choice, Noul, Provenance
from jev_cookbook.labs.trial import Trial, picture
from jev_cookbook.synthetic_images import Canvas
from jev_cookbook.vision import IMAGE_LIMITS, normalized_to_pixels, tile_to_image

CELL = 160
CELLS = {f"{row}{x + 1}": (x, y) for y, row in enumerate("ABCD") for x in range(7)}
# A connector is 60 pixels across at its rings. A box under 50 pixels on a side cannot hold one, and
# 50 leaves room for a few pixels of edge error, which a 60 cutoff would withhold.
MIN_BOX_SIDE = 50
TARGET = "the amber connector with a ring on the left and a solid diamond on the right"


def scene(*, marked: bool = True) -> Image.Image:
    """Draw the same tray with or without the coarse search grid."""
    navy, amber, teal = (16, 32, 51), "#ffbb42", "#53d8ca"
    tray = Canvas(7 * CELL, 4 * CELL, navy)
    draw = ImageDraw.Draw(tray.image)
    for y in range(80, tray.height, CELL):
        draw.rounded_rectangle((18, y - 44, 1101, y + 43), 15, fill="#203d55")
        for x in range(80, tray.width, CELL):
            draw.ellipse((x - 12, y - 12, x + 11, y + 11), navy, outline="#627e94", width=3)

    def connector(left, right, y, color, diamond):
        draw.rectangle((left, y - 9, right, y + 8), color)
        draw.ellipse((left - 30, y - 30, left + 29, y + 29), navy, outline=color, width=12)
        if diamond:
            draw.polygon(
                [(right - 30, y), (right, y - 30), (right + 29, y), (right, y + 29)], color
            )
        else:
            draw.ellipse((right - 30, y - 30, right + 29, y + 29), navy, outline=color, width=12)

    connector(390, 710, 80, teal, True)
    connector(1000, 1080, 80, amber, False)
    connector(230, 570, 240, amber, True)
    connector(790, 950, 400, teal, False)
    connector(80, 390, 560, teal, True)
    connector(560, 880, 560, amber, False)
    if marked:
        for name, (col, row) in CELLS.items():
            x, y = CELL * col, CELL * row
            draw.rectangle((x, y, x + CELL - 1, y + CELL - 1), outline="#486279")
            tray.text(x + 10, y + 8, name, (197, 219, 232), scale=3)
    return tray.image


def rank_islands(probabilities: Mapping[str, float], floor: float) -> list[tuple[float, list[str]]]:
    """Flood-fill edge and corner neighbors. Keep the original mass of each component."""
    if not 0 < floor <= 1:
        raise ValueError("floor must be in (0, 1]")
    unseen = {cell for cell in CELLS if probabilities.get(cell, 0) >= floor}
    islands = []
    while unseen:
        frontier = [unseen.pop()]
        members = []
        while frontier:
            cell = frontier.pop()
            members.append(cell)
            x, y = CELLS[cell]
            nearby = {c for c in unseen if abs(x - CELLS[c][0]) <= 1 and abs(y - CELLS[c][1]) <= 1}
            unseen -= nearby
            frontier.extend(nearby)
        members.sort()
        islands.append((fsum(probabilities[c] for c in members), members))
    return sorted(islands, key=lambda item: (-item[0], item[1]))


def crop_bounds(cells: list[str], size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Allow enough context for even a single corner cell to meet the image limits."""
    xs, ys = zip(*(CELLS[c] for c in cells), strict=True)
    pad = IMAGE_LIMITS["min_side"] - CELL
    return (
        max(0, min(xs) * CELL - pad),
        max(0, min(ys) * CELL - pad),
        min(size[0], (max(xs) + 1) * CELL + pad),
        min(size[1], (max(ys) + 1) * CELL + pad),
    )


def _script(state, questions, rng):
    if "cell" in questions:
        return {"cell": {"A7": 40, "B2": 24, "B4": 22, "B3": 11, "NONE": 3}}
    # Both close-ups contain a well-defined amber part. Only one has the correct ends.
    x, y, end_x, end_y = state["window"]
    width, height = end_x - x, end_y - y
    for left, top, right, bottom, presence in [
        (200, 210, 600, 270, 0.96),
        (970, 50, 1110, 110, 0.05),
    ]:
        if x <= left and y <= top and right <= end_x and bottom <= end_y:
            edges = {
                "left": (left - x) / width,
                "top": (top - y) / height,
                "right": (right - x) / width,
                "bottom": (bottom - y) / height,
            }
            return {"present": presence, "where": BoxAnswer(edges, 0.95, Provenance.synthetic())}
    raise ValueError("No scripted close-up for this region")


def box_too_small(pixels) -> bool:
    """True when a close-up box is under ``MIN_BOX_SIDE`` pixels on either side."""
    return min(pixels[2] - pixels[0], pixels[3] - pixels[1]) < MIN_BOX_SIDE


def run(
    *, challenge: bool = False, backend: Backend | None = None, floor: float | None = None
) -> dict:
    """Raise the cell cutoff just enough to lose the bridge between two endpoints.

    ``floor`` overrides the cutoff of 0.10, or 0.12 in the challenge, for a notebook's own rescoring.
    """
    trial = Trial(backend, _script)
    floor = (0.12 if challenge else 0.10) if floor is None else floor
    grid = scene()
    question = Choice(
        instructions=f"Which tray cell best locates {TARGET}?",
        criteria={**dict.fromkeys(CELLS), "NONE": "The target is absent."},
    )
    coarse = trial.decide(
        {"tray": "<tray>"},
        {"cell": question},
        assets={"<tray>": picture(grid)},
        describe={
            "<tray>": f"bounds (0, 0, {grid.width}, {grid.height}) of the {grid.width} x "
            f"{grid.height} tray, unscaled, with each "
            f"{CELL} x {CELL} cell named in its top left corner; cell A1 is at (0, 0)"
        },
    )
    answer = coarse["cell"]
    probs = answer.probabilities
    islands = rank_islands(probs, floor)
    details = {
        "floor": floor,
        "top_choice": answer.choice,
        "top_probability": probs[answer.choice],
        "none_probability": probs["NONE"],
        "islands": [{"cells": cells, "mass": mass} for mass, cells in islands],
    }
    runner_up = islands[1][0] if len(islands) > 1 else 0
    rival = max(probs["NONE"], runner_up)
    if not islands or islands[0][0] < rival or isclose(islands[0][0], rival):
        return trial.finish("No clear region to inspect", **details, crop=None, box=None)

    bounds = crop_bounds(islands[0][1], grid.size)
    crop = scene(marked=False).crop(bounds)
    close_up = trial.decide(
        {"view": "<crop>", "window": list(bounds)},
        {
            "present": Noul(instructions=f"Does this crop show all of {TARGET}?"),
            "where": Box(instructions=f"Locate {TARGET} in this crop. Include both ends."),
        },
        assets={"<crop>": picture(crop)},
        describe={
            "<crop>": f"bounds {tuple(bounds)} (left, top, right, bottom) of the "
            f"{grid.width} x {grid.height} tray, unscaled; column u of this crop is column "
            f"{bounds[0]} + u of the tray, row v is row {bounds[1]} + v"
        },
    )
    presence, location = close_up["present"].noul, close_up["where"]
    details.update(crop=list(bounds), presence=presence, confidence=location.confidence)
    if presence < 0.8 or location.confidence is None or location.confidence < 0.8:
        return trial.finish("Withhold the location", **details, box=None)
    box = tile_to_image(location.box, bounds, *grid.size)
    pixels = normalized_to_pixels(box, *grid.size)
    if box_too_small(pixels):
        return trial.finish(
            "Withhold the location: the box is under 50 pixels on a side",
            **details,
            box=None,
        )
    return trial.finish("Mark the connector", **details, box=list(pixels))


def close_up_figure(runs: list[tuple[str, dict]]) -> Image.Image:
    """Stack each run's close-up side by side, with its label and any box it marked in red."""
    font = ImageFont.load_default(size=40)
    tiles = []
    for label, result in runs:
        details = result["details"]
        origin = details["crop"][:2]
        crop = scene(marked=False).crop(tuple(details["crop"]))
        if details.get("box"):
            box = details["box"]
            ImageDraw.Draw(crop).rectangle(
                [box[0] - origin[0], box[1] - origin[1], box[2] - origin[0], box[3] - origin[1]],
                outline="#ff4d6d",
                width=6,
            )
        tiles.append((label, crop))
    # Each label starts 10 pixels in from its column, so no glyph is clipped on the left.
    columns = [max(tile.width, int(font.getlength(label)) + 20) for label, tile in tiles]
    width = sum(columns) + 30 * (len(tiles) - 1)
    height = max(tile.height for _, tile in tiles) + 60
    page = Image.new("RGB", (width, height), "#0f1b2d")
    x = 0
    for (label, tile), column in zip(tiles, columns, strict=True):
        ImageDraw.Draw(page).text((x + 10, 8), label, fill="#ffffff", font=font)
        page.paste(tile, (x, 60))
        x += column + 30
    return page
