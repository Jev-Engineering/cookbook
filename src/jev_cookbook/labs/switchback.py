"""Cross-check a small mark on a sheet of seals with at most eight decisions."""

from __future__ import annotations

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageChops, ImageDraw

from jev_cookbook import Backend, Box, BoxAnswer, Choice, Noul, Provenance, Score
from jev_cookbook.labs.trial import Trial, picture
from jev_cookbook.vision import image_reference, normalized_to_pixels, tile_to_image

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


def describe_tile(name: str, rect: Bounds) -> str:
    """Where a crop sits on the full proof sheet, in the sheet's pixel coordinates."""
    left, top, right, bottom = rect
    return (
        f"tile {name}: bounds {rect} (left, top, right, bottom) of the 840 x 560 proof sheet, "
        f"unscaled; column u of this crop is column {left} + u of the sheet, row v is row "
        f"{top} + v"
    )


def choose(trial: Trial, names: list[str], crops: dict, bounds: dict) -> str | None:
    """Bind fresh letters to the displayed order, then recover the source tile."""
    mapping = dict(zip("ABC"[: len(names)], names, strict=True))
    views = {label: f"<{label}>" for label in mapping}
    pick = Choice(
        instructions=f"Which view contains all of {TARGET}?",
        criteria={**views, "NONE": "No exact match"},
    )
    assets = {views[label]: crops[name] for label, name in mapping.items()}
    describe = {views[label]: describe_tile(name, bounds[name]) for label, name in mapping.items()}
    answer = trial.decide({"views": views}, {"pick": pick}, assets=assets, describe=describe)[
        "pick"
    ]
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
        describe = {f"<{name}>": describe_tile(name, rect) for name, rect in tiles.items()}
        result = trial.decide({"target": TARGET}, questions, assets=assets, describe=describe)
        for name, value in result.scores.items():
            scores[name] = value.score
            crops[name] = assets[f"<{name}>"]

    ranked = sorted(scores, key=lambda key: -scores[key])
    shortlist = [name for name in ranked[:3] if scores[name] >= 1]
    # Every stop returns these keys, so a reader never has to guess whether a proposal exists.
    details = {
        "shortlist": shortlist,
        "box": None,
        "tile": None,
        "proposal": None,
        "readings": None,
    }
    if not shortlist or (len(shortlist) == 3 and scores[ranked[2]] == scores[ranked[3]]):
        return trial.finish("Review the shortlist", **details)
    winner = choose(trial, shortlist, crops, bounds)
    if winner is None or choose(trial, shortlist[::-1], crops, bounds) != winner:
        return trial.finish("Review the tile votes", **details)

    tile = bounds[winner]
    details["tile"] = list(tile)
    view = {"<view>": crops[winner]}
    design = Choice(
        instructions="Which complete gold-ring design appears in <view>?",
        criteria={"three": "Triangle of three dots", "pair": "Two dots", "NONE": "Other or absent"},
    )
    state = {"photo": "<view>"}
    answer = trial.decide(
        state,
        {"design": design},
        assets=view,
        describe={"<view>": describe_tile(winner, tile)},
    )["design"]
    if answer.probabilities["three"] < 0.8:
        return trial.finish("Review the design", **details)
    locate = Box(instructions=f"Enclose only {TARGET} in <view>, including its outer rim.")
    seal = trial.decide(
        state,
        {"seal": locate},
        assets=view,
        describe={"<view>": describe_tile(winner, tile)},
    )["seal"]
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
        details["proposal"] = list(proposal)
        return trial.finish("No pixels changed", **details)
    for label, proof in (("as drawn", image), ("with the centre covered", altered)):
        assets = {"<view>": picture(proof.crop(tile))}
        describe = {"<view>": f"{describe_tile(winner, tile)}; {label}"}
        result = trial.decide(
            {**state, "proposed": dict(seal.box)}, checks, assets=assets, describe=describe
        )
        readings.append([result["pattern"].noul, result["rim"].noul])
    details.update(proposal=list(proposal), readings=readings)
    (before, rim_before), (after, rim_after) = readings
    if min(before, rim_before, rim_after) < 0.8 or after > 0.2:
        return trial.finish("Review the proposed seal", **details)
    details["box"] = list(proposal)
    return trial.finish("Mark the three-dot seal", **details)


def tile_bounds() -> dict[str, Bounds]:
    """Every tile of the two grids by name. Grid 1 starts at x = 0, grid 2 at x = 140."""
    return {**windows(0), **windows(SIZE // 2)}


def tile_crops() -> dict[str, Image.Image]:
    """The crops the lab sends, by tile name."""
    sheet = scene()
    return {name: sheet.crop(bounds) for name, bounds in tile_bounds().items()}


def votes(result: dict) -> list[dict[str, tuple[str, str]]]:
    """For each ballot, letter -> (tile name, image digest). Names come from the scoring requests.

    Raises ValueError if a digest does not match the crop of the tile it is named after.
    """
    crops = tile_crops()
    names: dict[str, str] = {}
    for call in result["trace"]:
        if set(call["questions"]) <= set(crops):
            for label, digest in call["assets"].items():
                names[digest] = label.strip("<>")
    for digest, name in names.items():
        if image_reference(picture(crops[name])) != digest:
            raise ValueError(f"digest for {name} does not match its crop")
    ballots = []
    for call in result["trace"]:
        if "pick" in call["questions"]:
            ballots.append(
                {
                    label.strip("<>"): (names[digest], digest)
                    for label, digest in call["assets"].items()
                }
            )
    return ballots


def sheet_figure() -> Figure:
    """The proof sheet with grid 1 solid and grid 2 dashed. The rows are shared by both grids."""
    fig = Figure(figsize=(6.4, 4.3))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.imshow(scene())
    tiles = {offset: windows(offset).values() for offset in (0, SIZE // 2)}
    for offset, style, color in ((0, "-", "white"), (SIZE // 2, "--", "#ffd166")):
        xs = sorted({edge for left, _, right, _ in tiles[offset] for edge in (left, right)})
        ax.vlines(xs, 0, 559, colors=color, linestyles=style, linewidth=2)
    rows = sorted({edge for _, top, _, bottom in tiles[0] for edge in (top, bottom)})
    ax.hlines(rows, 0, 839, colors="white", linewidth=2)
    ax.set_axis_off()
    ax.set_title("Two tile grids: solid = grid 1, dashed = grid 2", fontsize=10, loc="center")
    fig.tight_layout()
    return fig


def votes_figure(result: dict) -> Figure:
    """Two rows of three tiles, one row per ballot. Each title gives the letter, tile and digest,
    and says "(picked)" on the letter the ballot chose."""
    fig = Figure(figsize=(4.8, 5.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    crops = tile_crops()
    picks = [
        c["result"]["answers"]["pick"]["choice"]
        for c in result["trace"]
        if "pick" in c["questions"]
    ]
    for row, ballot in enumerate(votes(result)):
        for ax, (letter, (tile, digest)) in zip(axes[row], ballot.items(), strict=True):
            ax.imshow(crops[tile])
            ax.set_axis_off()
            short = digest.split(":")[2][:8]
            mark = " (picked)" if letter == picks[row] else ""
            ax.set_title(
                f"Vote {row + 1}, {letter}{mark}\n{tile}\ndigest {short}", fontsize=9, loc="center"
            )
    fig.tight_layout()
    return fig
