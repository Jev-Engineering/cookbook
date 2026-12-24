"""Cross-check a small mark on a sheet of seals with at most eight decisions."""

from __future__ import annotations

from PIL import Image, ImageChops, ImageDraw

from jev_cookbook import Backend, Box, BoxAnswer, Choice, Noul, Provenance, Score
from jev_cookbook.labs.trial import Trial, picture
from jev_cookbook.vision import normalized_to_pixels, tile_to_image

TARGET = "a gold ring with three navy dots in a triangle"
PAPER = "#fff4dc"
SIZE = 280
Bounds = tuple[int, int, int, int]


def scene() -> Image.Image:
    """Draw a printing proof with a three-dot seal across a vertical grid line."""
    image = Image.new("RGB", (840, 560), "#183042")
    draw = ImageDraw.Draw(image)
    for y in (140, 420):
        draw.rounded_rectangle((20, y - 96, 819, y + 95), 20, PAPER)
        for x in range(80, 801, 100):
            draw.line((x - 14, y + 68, x + 14, y + 68), "#d6bda0", 4)
            draw.line((x, y - 72, x, y - 64), "#d6bda0", 3)
            gold = (x // 100 + y // 280) % 3 != 1
            count = 1 + (x // 100 + y // 280) % 2 if gold else 3
            if y == 420 and x == 280:
                count = 3
            color = "#e89c19" if gold else "#1a968c"
            draw.ellipse((x - 40, y - 40, x + 39, y + 39), outline=color, width=10)
            for dx, dy in [(0, -13), (-12, 10), (12, 10)][:count]:
                draw.ellipse((x + dx - 6, y + dy - 6, x + dx + 5, y + dy + 5), "#183042")
    return image


def windows(offset: int) -> dict[str, Bounds]:
    """Shift columns on the second pass. Overlap rows on both passes."""
    return {
        f"t{x}_{y}": (x, y, x + SIZE, y + SIZE)
        for y in (0, SIZE // 2, SIZE)
        for x in range(offset, 840 - SIZE + 1, SIZE)
    }


def cover_center(image: Image.Image, bounds: Bounds) -> Image.Image:
    """Cover the central half of a proposed seal, keeping its rim as a control."""
    x, y, right, bottom = bounds
    dx, dy = (right - x) // 4, (bottom - y) // 4
    altered = image.copy()
    altered.paste(PAPER, (x + dx, y + dy, right - dx, bottom - dy))
    return altered


def choose(trial: Trial, names: list[str], crops: dict) -> str | None:
    """Bind fresh letters to the displayed order, then recover the source tile."""
    mapping = dict(zip("ABC"[: len(names)], names, strict=True))
    views = {label: f"<{label}>" for label in mapping}
    pick = Choice(
        instructions=f"Which view contains all of {TARGET}?",
        criteria={**views, "NONE": "No exact match"},
    )
    assets = {views[label]: crops[name] for label, name in mapping.items()}
    answer = trial.decide({"views": views}, {"pick": pick}, assets=assets)["pick"]
    return mapping.get(answer.choice) if answer.probabilities[answer.choice] >= 0.7 else None


def run(
    *,
    challenge: bool = False,
    backend: Backend | None = None,
    ballots: tuple[str, str] = ("A", "C"),
) -> dict:
    """Shift the proposed box to a neighboring seal without lowering its confidence.

    ballots are the two scripted letters for the tile vote (A then C in the lab).
    """
    # Script the same two questions on the original and altered views, in that order.
    pattern = iter([0.96, 0.91 if challenge else 0.04])
    votes = iter(ballots)

    def script(state, questions, rng):
        if "pick" in questions:
            return {"pick": next(votes)}
        if "design" in questions:
            return {"design": "three"}
        if "seal" in questions:
            left = 0 if challenge else 100
            box = dict(
                left=left / SIZE, top=100 / SIZE, right=(left + 80) / SIZE, bottom=180 / SIZE
            )
            return {"seal": BoxAnswer(box, 0.95, Provenance.synthetic())}
        if "pattern" in questions:
            return {"pattern": next(pattern), "rim": 0.97}
        weights = {"t140_280": [0, 1, 19], "t280_280": [1, 9, 5], "t0_280": [1, 9, 4]}
        return {name: weights.get(name, [9, 1, 0]) for name in questions}

    trial = Trial(backend, script)
    image = scene()
    scores, crops, bounds = {}, {}, {}
    for offset in (0, SIZE // 2):
        tiles = windows(offset)
        bounds.update(tiles)
        questions = {
            name: Score(
                instructions=f"How closely does <{name}> match {TARGET}?",
                criteria=["Absent", "Possible fragment", "Whole design"],
            )
            for name in tiles
        }
        assets = {f"<{name}>": picture(image.crop(rect)) for name, rect in tiles.items()}
        result = trial.decide({"target": TARGET}, questions, assets=assets)
        for name, value in result.scores.items():
            scores[name] = value.score
            crops[name] = assets[f"<{name}>"]

    ranked = sorted(scores, key=lambda key: -scores[key])
    shortlist = [name for name in ranked[:3] if scores[name] >= 1]
    details = {"shortlist": shortlist, "box": None}
    if not shortlist or (len(shortlist) == 3 and scores[ranked[2]] == scores[ranked[3]]):
        return trial.finish("Review the shortlist", **details)
    winner = choose(trial, shortlist, crops)
    if winner is None or choose(trial, shortlist[::-1], crops) != winner:
        return trial.finish("Review the tile votes", **details)

    tile = bounds[winner]
    details["tile"] = list(tile)
    view = {"<view>": crops[winner]}
    design = Choice(
        instructions="Which complete gold-ring design appears in <view>?",
        criteria={"three": "Triangle of three dots", "pair": "Two dots", "NONE": "Other or absent"},
    )
    state = {"photo": "<view>"}
    answer = trial.decide(state, {"design": design}, assets=view)["design"]
    if answer.probabilities["three"] < 0.8:
        return trial.finish("Review the design", **details)
    locate = Box(instructions=f"Enclose only {TARGET} in <view>, including its outer rim.")
    seal = trial.decide(state, {"seal": locate}, assets=view)["seal"]
    if seal.confidence is None or seal.confidence < 0.8:
        return trial.finish("Review the box", **details)
    proposal = normalized_to_pixels(tile_to_image(seal, tile, *image.size), *image.size)
    checks = {
        "pattern": Noul(instructions=f"Does <view> contain {TARGET}?"),
        "rim": Noul(
            instructions="Is there an intact gold rim around the center of the proposed box in <view>?"
        ),
    }
    readings = []
    altered = cover_center(image, proposal)
    if ImageChops.difference(image, altered).getbbox() is None:
        return trial.finish("No pixels changed", **details, proposal=list(proposal))
    for proof in (image, altered):
        assets = {"<view>": picture(proof.crop(tile))}
        result = trial.decide({**state, "proposed": dict(seal.box)}, checks, assets=assets)
        readings.append([result["pattern"].noul, result["rim"].noul])
    details.update(proposal=list(proposal), readings=readings)
    (before, rim_before), (after, rim_after) = readings
    if min(before, rim_before, rim_after) < 0.8 or after > 0.2:
        return trial.finish("Review the proposed seal", **details)
    details["box"] = list(proposal)
    return trial.finish("Mark the three-dot seal", **details)
