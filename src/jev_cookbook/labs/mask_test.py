"""Test a center opening while preserving the shape that surrounds it."""

from __future__ import annotations

from itertools import chain

from PIL import Image, ImageChops, ImageDraw, ImageFont

from jev_cookbook import Backend, Noul
from jev_cookbook.labs.trial import Trial, picture

PAPER = (17, 32, 53)
CYAN = (54, 219, 213)
SIDE = 320
CENTER = (160, 160)


def bounds(index: int) -> tuple[int, int, int, int]:
    """Locate a cell in reading order, using half-open pixel coordinates."""
    x, y = index % 3 * SIDE, index // 3 * SIDE
    return x, y, x + SIDE, y + SIDE


def scene() -> Image.Image:
    """Make a sheet of six related marks with registration ticks outside the mask."""
    sheet = Image.new("RGB", (3 * SIDE, 2 * SIDE), PAPER)
    for index, letter in enumerate("ABCDEF"):
        tile = Image.new("RGB", (SIDE, SIDE), PAPER)
        draw = ImageDraw.Draw(tile)
        draw.rounded_rectangle((10, 10, 309, 309), 25, outline="#486681", width=4)
        for tick in range(index + 1):
            x = 40 + 14 * tick
            draw.rectangle((x, 28, x + 7, 34), fill="#94acc5")
        if letter == "C":
            draw.ellipse((70, 70, 250, 250), CYAN)
        elif letter == "E":
            draw.rectangle((86, 86, 234, 234), CYAN)
        else:
            color = "#ffc35c" if letter == "D" else CYAN
            draw.polygon([(160, 60), (260, 160), (160, 260), (60, 160)], color)
        if letter == "F":
            draw.ellipse((145, 145, 175, 175), PAPER)
        elif letter != "B":
            draw.ellipse((130, 130, 190, 190), PAPER)
        sheet.paste(tile, bounds(index))
    return sheet


def filled(tile: Image.Image) -> Image.Image:
    """Flood only a closed central opening using the color sampled from its rim."""
    copy = tile.copy()
    if tile.getpixel(CENTER) == PAPER:
        ImageDraw.floodfill(copy, CENTER, tile.getpixel((160, 110)))
    changed = ImageChops.difference(tile, copy).getbbox()
    if changed:
        left, top, right, bottom = changed
        # An open contour would flood the backdrop. Discard that intervention.
        if min(left, top) < 120 or max(right, bottom) > 201:
            return tile.copy()
    return copy


def run(*, challenge: bool = False, backend: Backend | None = None) -> dict:
    """Compare largest match drop with a two-question test in the same twelve calls."""

    # Each row contains (match, outline) readings before and after filling.
    readings = [
        ((0.89, 0.96), (0.06, 0.95)),
        ((0.09, 0.97), (0.09, 0.97)),
        ((0.31, 0.12), (0.03, 0.13)),
        ((0.25, 0.21), (0.05, 0.19)),
        ((0.98 if challenge else 0.31, 0.18), (0.02, 0.14)),
        ((0.67, 0.95), (0.10, 0.94)),
    ]
    views = chain.from_iterable(readings)

    def script(state, questions, rng):
        match, outline = next(views)
        return {"match": match, "outline": outline}

    trial = Trial(backend, script)
    questions = {
        "match": Noul(
            instructions="Does <tile> show a cyan diamond with a round center hole "
            "whose diameter is 18–20% of the tile width?"
        ),
        "outline": Noul(
            instructions="Ignoring the interior, is the outer shape in <tile> a cyan diamond "
            "with tips pointing up, down, left and right?"
        ),
    }

    def measure(tile, letter, state_of_hole):
        box = bounds("ABCDEF".index(letter))
        description = (
            f"cell {letter} of the 960 x 640 sheet, bounds {box} (left, top, right, bottom in "
            f"sheet pixels), {state_of_hole}; column u of this tile is column {box[0]} + u of "
            "the sheet"
        )
        result = trial.decide(
            {"image": "<tile>"},
            questions,
            assets={"<tile>": picture(tile)},
            describe={"<tile>": description},
        )
        return result["match"].noul, result["outline"].noul

    sheet = scene()
    drops, outlines, scores, checks = {}, {}, {}, {}
    openings = {}
    for index, letter in enumerate("ABCDEF"):
        tile = sheet.crop(bounds(index))
        solid = filled(tile)
        before, outer_before = measure(tile, letter, "as drawn")
        after, outer_after = measure(
            solid, letter, "centre hole filled only where filled() closes it, otherwise as drawn"
        )
        changed = ImageChops.difference(tile, solid).getbbox()
        left, top, right, bottom = changed or (0, 0, 0, 0)
        openings[letter] = [right - left, bottom - top]
        drops[letter] = round(before - after, 6)
        outlines[letter] = min(outer_before, outer_after)
        scores[letter] = min(drops[letter], outlines[letter])
        checks[letter] = {
            "center_changed": tile.getpixel(CENTER) != solid.getpixel(CENTER),
            "size": all(0.18 * SIDE <= span <= 0.20 * SIDE for span in openings[letter]),
            "present": before >= 0.80,
            "removed": after <= 0.20,
            "diamond": outlines[letter] >= 0.80,
            "stable": round(abs(outer_before - outer_after), 6) <= 0.10,
        }

    # Compare against every alternative. A failed control sends the leader to review.
    largest = max(drops.values())
    leaders = [key for key, drop in drops.items() if drop == largest]
    naive = leaders[0] if len(leaders) == 1 and largest > 0 else None
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    lead = round(scores[first] - scores[second], 6)
    accepted = first if all(checks[first].values()) and lead >= 0.10 else None
    baseline = f"Largest drop selects {naive}" if naive else "No unique positive drop"
    action = f"Accept {accepted} after checks" if accepted else "Send to review"
    return trial.finish(
        f"{baseline}. {action}.",
        largest_drop=naive,
        accepted=accepted,
        match_drop=drops,
        outline_floor=outlines,
        opening_pixels=openings,
        guarded_score=scores,
        leader=first,
        leader_checks=checks[first],
        lead=lead,
    )


def evidence_figure(letters: str, sheet: Image.Image | None = None) -> Image.Image:
    """Two columns per cell, as drawn and with its hole filled, with large labels for each column."""
    font = ImageFont.load_default(size=30)
    sheet = scene() if sheet is None else sheet
    rows = [(letter, sheet.crop(bounds("ABCDEF".index(letter)))) for letter in letters]
    page = Image.new("RGB", (2 * (SIDE + 10) + 10, len(rows) * (SIDE + 50) + 10), PAPER)
    pen = ImageDraw.Draw(page)
    for row, (letter, tile) in enumerate(rows):
        y = 10 + row * (SIDE + 50)
        for column, (label, image) in enumerate(
            ((f"{letter}: as drawn", tile), (f"{letter}: hole filled", filled(tile)))
        ):
            x = 10 + column * (SIDE + 10)
            pen.text((x, y), label, fill="#ffffff", font=font)
            page.paste(image, (x, y + 40))
    return page
