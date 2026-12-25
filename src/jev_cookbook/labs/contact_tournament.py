"""Find a key by carrying component IDs through a contact-sheet tournament."""

from __future__ import annotations

from math import isclose

from PIL import Image, ImageDraw, ImageFont, ImageOps

from jev_cookbook import Backend, Choice, Noul
from jev_cookbook.labs.trial import Trial, picture

Bounds = tuple[int, int, int, int]
INK = (16, 30, 49)
MARK = (255, 193, 87)
TARGET = "a round handle and two downward teeth with the longer tooth at the tip"
MIN_LEAD = 0.15
MIN_MATCH = 0.85


def scene() -> Image.Image:
    """Draw twelve connected silhouettes. The search sees only the resulting pixels."""
    board = Image.new("RGB", (420, 300), INK)
    draw = ImageDraw.Draw(board)
    # Handle shape, depth of inner tooth, depth of outer tooth.
    patterns = [
        ("square", 14, 6),
        ("round", 0, 14),
        ("square", 6, 14),
        ("round", 8, 8),
        ("square", 0, 10),
        ("round", 14, 0),
        ("round", 14, 6),
        ("round", 6, 14),
        ("round", 12, 12),
        ("square", 10, 0),
        ("square", 8, 8),
        ("round", 10, 0),
    ]
    for index, (shape, inner, outer) in enumerate(patterns):
        x, y = 32 + index % 4 * 102, 35 + index // 4 * 100
        draw.rectangle((x + 15, y + 9, x + 48, y + 14), fill=MARK)
        for offset, depth in ((32, inner), (43, outer)):
            draw.rectangle((x + offset, y + 14, x + offset + 5, y + 14 + depth), fill=MARK)
        handle = draw.ellipse if shape == "round" else draw.rectangle
        handle((x, y, x + 23, y + 23), fill=MARK)
        handle((x + 6, y + 6, x + 17, y + 17), fill=INK)
    return board


def components(board: Image.Image) -> list[Bounds]:
    """Flood-fill four-connected foreground pixels. Return half-open boxes in reading order."""
    pixels = board.load()
    unseen = {
        (x, y) for y in range(board.height) for x in range(board.width) if pixels[x, y] != INK
    }
    boxes = []
    while unseen:
        x, y = unseen.pop()
        left = right = x
        top = bottom = y
        stack = [(x, y)]
        while stack:
            x, y = stack.pop()
            left, top = min(left, x), min(top, y)
            right, bottom = max(right, x), max(bottom, y)
            for step in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if step in unseen:
                    unseen.remove(step)
                    stack.append(step)
        boxes.append((left, top, right + 1, bottom + 1))
    return sorted(boxes, key=lambda box: (box[1], box[0], box[3], box[2]))


def sheet(board: Image.Image, cells: dict[str, Bounds]) -> Image.Image:
    """Magnify the original crops, leaving unused slots blank."""
    if not 1 <= len(cells) <= 4:
        raise ValueError("A sheet holds one to four keys")
    page = Image.new("RGB", (480, 360), INK)
    pen = ImageDraw.Draw(page)
    for slot, (letter, bounds) in enumerate(cells.items()):
        x, y = slot % 2 * 240, slot // 2 * 180
        pen.rounded_rectangle((x + 5, y + 5, x + 234, y + 174), 12, outline="#436185", width=2)
        pen.rounded_rectangle((x + 15, y + 15, x + 45, y + 45), 8, fill="#79eed4")
        glyph = Image.new("L", (16, 16))
        ImageDraw.Draw(glyph).text((0, 0), letter, fill=255)
        mask = glyph.crop(glyph.getbbox()).resize((15, 18), Image.Resampling.NEAREST)
        page.paste(INK, (x + 23, y + 21, x + 38, y + 39), mask)
        key = ImageOps.contain(board.crop(bounds), (192, 112), Image.Resampling.NEAREST)
        page.paste(key, (x + 120 - key.width // 2, y + 108 - key.height // 2))
    return page


def gallery() -> Image.Image:
    """Show the second sheet. Compare the tooth lengths in cells C and D."""
    board = scene()
    return sheet(board, dict(zip("ABCD", components(board)[4:8], strict=True)))


def run(*, challenge: bool = False, backend: Backend | None = None) -> dict:
    """Advance at most one candidate per group. Only verify a decisive finalist."""
    board = scene()
    boxes = dict(enumerate(components(board), start=1))

    def script(state, questions, rng):
        # Hand-authored guesses. The verifier sees the isolated key after the final.
        if "matches" in questions:
            return {"matches": 0.96 if state["id"] == 8 else 0.09}
        choices = {
            "heat 1": {"C": 0.61, "NONE": 0.39},
            "heat 2": {"C": 0.7, "D": 0.3} if challenge else {"C": 0.3, "D": 0.7},
            "heat 3": {"A": 0.05, "NONE": 0.95},
            "final": {"A": 0.11, "B": 0.81, "NONE": 0.08},
        }
        return {"pick": choices[state["round"]]}

    trial = Trial(backend, script)

    def choose(name: str, ids: list[int]) -> int | str | None:
        # A new sheet reassigns letters. IDs always index boxes on the original board.
        slots = dict(zip("ABCD"[: len(ids)], ids, strict=True))
        page = sheet(board, {letter: boxes[i] for letter, i in slots.items()})
        pick = Choice(
            instructions=f"Which cell on <sheet> shows a key with {TARGET}?",
            criteria={**{k: f"Cell {k}" for k in slots}, "NONE": "No matching key"},
        )
        state = {"round": name, "slots": slots, "image": "<sheet>"}
        listing = "; ".join(f"cell {k} is key {i}, board box {boxes[i]}" for k, i in slots.items())
        describe = {
            "<sheet>": f"{name}: a 480 x 360 sheet of enlarged crops from the 420 x 300 board. "
            f"{listing}. Board boxes are (left, top, right, bottom) in board pixels."
        }
        result = trial.decide(
            state, {"pick": pick}, assets={"<sheet>": picture(page)}, describe=describe
        )
        answer = result["pick"]
        first, second = sorted(answer.probabilities.values(), reverse=True)[:2]
        lead = first - second
        if lead < MIN_LEAD and not isclose(lead, MIN_LEAD, rel_tol=1e-12):
            return None
        return slots.get(answer.choice, "NONE")

    finalists = []
    for index in range(0, len(boxes), 4):
        name = f"heat {index // 4 + 1}"
        winner = choose(name, list(boxes)[index : index + 4])
        if winner is None:
            return trial.finish(f"Review a close call in {name}", finalists=finalists)
        if winner != "NONE":
            finalists.append(winner)
    if not finalists:
        return trial.finish("No qualifier", finalists=[])
    winner = choose("final", finalists)
    if winner is None or winner == "NONE":
        return trial.finish("Review the final", finalists=finalists)

    crop = ImageOps.pad(board.crop(boxes[winner]), (480, 320), Image.Resampling.NEAREST, color=INK)
    matches = Noul(instructions=f"Does the isolated key in <crop> have {TARGET}?")
    verdict = trial.decide(
        {"id": winner, "image": "<crop>"},
        {"matches": matches},
        assets={"<crop>": picture(crop)},
        describe={
            "<crop>": f"bounds {boxes[winner]} of the 420 x 300 board (left, top, right, "
            f"bottom, in board pixels): key {winner} cut from those pixels, enlarged to fit "
            "480 x 320 and centred on the ink colour"
        },
    )
    accepted = verdict["matches"].noul >= MIN_MATCH
    return trial.finish(
        f"Located key {winner}" if accepted else f"Review key {winner}",
        finalists=finalists,
        candidate=winner,
        bounds=list(boxes[winner]) if accepted else None,
    )


def key_pair(board: Image.Image, labelled: list[tuple[str, Bounds]]) -> Image.Image:
    """Crop each key from the original board, side by side, with a large text label above it."""
    font = ImageFont.load_default(size=30)
    width = 260 * len(labelled) + 10
    page = Image.new("RGB", (width, 300), INK)
    pen = ImageDraw.Draw(page)
    for slot, (label, bounds) in enumerate(labelled):
        x = 10 + slot * 260
        pen.text((x, 10), label, fill="#ffffff", font=font)
        crop = ImageOps.pad(board.crop(bounds), (240, 240), Image.Resampling.NEAREST, color=INK)
        page.paste(crop, (x, 55))
    return page
