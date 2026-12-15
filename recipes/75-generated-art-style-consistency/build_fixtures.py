"""Write assets/, assets-manifest.json and fixtures/ for recipe 75.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # replace a regular responses.json even if recorded or invalid
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are invented poster illustrations and moodboard tiles drawn here with
jev_cookbook.synthetic_images primitives (docs/synthetic-images.md): no photograph, brand,
person, artwork or third-party picture. Three of them are the moodboard tiles (helpers.MOODBOARD
says which criterion each illustrates), and the rest are the illustrations under review. The gold
levels of an illustration are derived from what was drawn (helpers.palette_level,
helpers.surface_level and helpers.shapes_level), never typed in: the palette level from the share
of shape pixels painted off the palette, counted on a flat redraw of the same illustration, and
the other two from the marks and shape kinds each row draws. The responses are synthetic and
deliberately imperfect. The replay keys come from the same ``build_request`` and
``build_questions`` the notebook uses, and cover the bytes of every image a request carries, the
tiles in the instructions included. See docs/fixtures.md and docs/vision.md.

Images are saved under the byte policy of docs/synthetic-images.md. Their bytes are part of the
replay key of each request that carries them, so if a regenerated picture differs from the file
that is already there this script stops and writes nothing more, unless ``--overwrite-assets``
accepts the change.

Generating inputs and labels is kept separate from generating responses, on purpose: once
responses.json holds even one recorded answer (provenance "recorded", captured from a real Jev
call), running this script again must not silently replace it with a synthetic probability.
inputs.jsonl and labels.jsonl are always rewritten from ROWS, because neither ever holds a
model's answer; responses.json is rewritten only when it does not yet exist, holds only
valid synthetic answers, or is a regular file and --force is given. For every generated text
file, the script refuses symlinks, special files and paths it cannot inspect.
"""

import argparse
import json
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

from jev_cookbook import (
    DecisionResult,
    Provenance,
    ScoreAnswer,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.fixtures import FixtureFileError, load_responses, responses_path

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

WIDTH, HEIGHT = 400, 300  # every illustration; at least 280 pixels on each side
TILE = 300  # every moodboard tile is TILE x TILE

# The five shape slots of an illustration, largest first: (width, height) of each slot's box.
# Slots 0, 2 and 4 hold a circle (rounded) or a triangle (angular); slots 1 and 3 a pill
# (rounded) or a diamond (angular).
SLOT_SIZES = ((120, 120), (120, 64), (84, 84), (80, 44), (52, 52))
WIDE_SLOTS = (1, 3)

# Where each slot's box sits, by layout: (left, top) before the seed's small shift.
LAYOUTS = {
    "A": ((40, 40), (220, 30), (250, 130), (60, 200), (180, 200)),
    "B": ((240, 120), (40, 40), (60, 150), (250, 40), (170, 210)),
    "C": ((150, 100), (20, 20), (296, 30), (30, 230), (310, 220)),
}

SHIFT = 4  # the seed moves every shape by up to this many pixels each way
OUTLINE = 4  # an outline stroke is an ink copy of the shape this many pixels bigger on each side
GRAIN = 18  # the noise amount of a grain patch
FAINT_GRAIN = 5  # the noise amount of a faint grain patch, the surface boundary case
INK = (34, 34, 40)

# What each mark letter draws: (outline stroke, grain amount or 0).
MARKS = {
    ".": (False, 0),  # a clean flat fill
    "o": (True, 0),  # an outline stroke
    "g": (False, GRAIN),  # grain
    "f": (False, FAINT_GRAIN),  # faint grain
    "b": (True, GRAIN),  # an outline stroke and grain
}

# What was drawn for each example: (id, split, layout, seed, kinds, paints, marks, answers).
#   layout  a key of LAYOUTS
#   seed    shifts every shape by up to SHIFT pixels and drives the grain
#   kinds   one letter per slot: r rounded, a angular
#   paints  one paint name per slot, from helpers.PALETTE_PAINTS or helpers.OFF_PAINTS
#   marks   one letter per slot, a key of MARKS
# and what the stored answer of each criterion is, in helpers.CRITERIA order (palette, surface,
# shapes): (level with the most weight, its weight, the runner-up level, its weight). Every other
# level has weight 1, and a probability is a weight over the total, so the stored answers are
# plain integers over an integer total.
P0 = ("clay", "sage", "slate", "sand", "clay")
P1 = ("slate", "sand", "clay", "sage", "slate")
P2 = ("sage", "clay", "sand", "slate", "sage")
# fmt: off
ROWS = [
    # every criterion on the art direction, in two layouts
    ("v01", "validation", "A", 11, "rrrrr", P0, ".....", ((3, 88, 2, 6), (3, 86, 2, 8), (3, 90, 2, 4))),
    ("v02", "validation", "B", 12, "rrrrr", P1, ".....", ((3, 84, 2, 8), (3, 88, 2, 6), (3, 86, 2, 6))),
    # palette: a small off-palette accent, a larger part under half, just under half, all off
    ("v03", "validation", "C", 13, "rrrrr", ("clay", "sage", "slate", "sand", "magenta"), ".....", ((2, 70, 3, 22), (3, 88, 2, 6), (3, 90, 2, 4))),
    ("v04", "validation", "A", 14, "rrrrr", ("cyan", "sage", "slate", "sand", "lime"), ".....", ((2, 46, 1, 40), (3, 84, 2, 8), (3, 88, 2, 6))),
    ("v05", "validation", "B", 15, "rrrrr", ("violet", "clay", "sand", "magenta", "slate"), ".....", ((1, 58, 2, 32), (3, 86, 2, 6), (3, 88, 2, 6))),
    ("v06", "validation", "C", 16, "rrrrr", ("magenta", "cyan", "lime", "violet", "cyan"), ".....", ((0, 86, 1, 8), (3, 84, 2, 8), (3, 86, 2, 6))),
    # surface: one outline, several marks, every shape marked, one faint grain patch
    ("v07", "validation", "A", 17, "rrrrr", P2, "o....", ((3, 86, 2, 6), (2, 78, 3, 14), (3, 88, 2, 6))),
    ("v08", "validation", "B", 18, "rrrrr", P0, "og.o.", ((3, 88, 2, 6), (1, 72, 2, 18), (3, 86, 2, 6))),
    ("v09", "validation", "C", 19, "rrrrr", P1, "bbbbb", ((3, 80, 2, 10), (0, 84, 1, 10), (3, 84, 2, 8))),
    ("v10", "validation", "A", 20, "rrrrr", P2, "..f..", ((3, 86, 2, 6), (3, 50, 2, 40), (3, 88, 2, 6))),
    # shapes: one small angular shape, three angular, every shape angular
    ("v11", "validation", "B", 21, "rrrra", P0, ".....", ((3, 88, 2, 6), (3, 86, 2, 6), (2, 74, 3, 16))),
    ("v12", "validation", "C", 22, "aarar", P1, ".....", ((3, 86, 2, 6), (3, 88, 2, 6), (2, 48, 1, 40))),
    ("v13", "validation", "A", 23, "aaaaa", P2, ".....", ((3, 88, 2, 6), (3, 84, 2, 8), (0, 88, 1, 6))),
    ("t01", "test", "C", 31, "rrrrr", P0, ".....", ((3, 86, 2, 6), (3, 88, 2, 6), (3, 90, 2, 4))),
    ("t02", "test", "A", 32, "rrrrr", P1, ".....", ((3, 88, 2, 6), (3, 84, 2, 8), (3, 88, 2, 6))),
    ("t03", "test", "B", 33, "rrrrr", ("clay", "sage", "lime", "sand", "slate"), ".....", ((2, 76, 3, 14), (3, 86, 2, 6), (3, 88, 2, 6))),
    ("t04", "test", "C", 34, "rrrrr", ("cyan", "magenta", "violet", "sand", "slate"), ".....", ((1, 74, 2, 16), (3, 88, 2, 6), (3, 86, 2, 6))),
    ("t05", "test", "A", 35, "aaaaa", ("lime", "violet", "cyan", "magenta", "lime"), ".....", ((0, 86, 1, 8), (3, 84, 2, 8), (0, 88, 1, 6))),
    ("t06", "test", "B", 36, "rrrrr", P2, ".f...", ((3, 86, 2, 6), (3, 46, 2, 44), (3, 88, 2, 6))),
    ("t07", "test", "C", 37, "rrrrr", P0, "o.o..", ((3, 88, 2, 6), (1, 70, 2, 20), (3, 86, 2, 6))),
    ("t08", "test", "A", 38, "rrrrr", P1, "ogbgo", ((3, 84, 2, 8), (0, 80, 1, 12), (3, 88, 2, 6))),
    ("t09", "test", "B", 39, "rrraa", P2, ".....", ((3, 88, 2, 6), (3, 86, 2, 6), (1, 46, 2, 42))),
    ("t10", "test", "C", 40, "aaraa", P0, ".....", ((3, 86, 2, 6), (3, 88, 2, 6), (1, 76, 0, 14))),
    ("t11", "test", "A", 41, "rarrr", ("magenta", "sage", "slate", "sand", "clay"), "..o..", ((2, 72, 1, 16), (2, 74, 3, 14), (2, 70, 3, 18))),
    ("t12", "test", "C", 42, "rrrrr", ("clay", "violet", "magenta", "sand", "cyan"), ".....", ((2, 82, 1, 10), (3, 86, 2, 6), (3, 88, 2, 6))),
    ("t13", "test", "B", 43, "aaaaa", ("cyan", "lime", "magenta", "violet", "cyan"), "bbbbb", ((0, 84, 1, 8), (0, 86, 1, 8), (0, 86, 1, 8))),
    ("d01", "demo", "B", 50, "rrrrr", P2, ".....", ((3, 86, 2, 6), (3, 84, 2, 8), (3, 88, 2, 6))),
]
# fmt: on


def paint_of(name):
    """The RGB colour of a paint name, on or off the palette."""
    if name in helpers.PALETTE_PAINTS:
        return helpers.PALETTE_PAINTS[name]
    if name in helpers.OFF_PAINTS:
        return helpers.OFF_PAINTS[name]
    raise ValueError(f"unknown paint {name!r}")


def shift(seed):
    """Every shape's shift in the frame, in pixels, from the picture's seed."""
    rng = si.Rng(seed)
    return rng.between(-SHIFT, SHIFT), rng.between(-SHIFT, SHIFT)


def slot_boxes(layout, seed):
    """``(left, top, width, height)`` of each slot's box for ``layout``, shifted by ``seed``.

    Raises ValueError when a box with its outline margin leaves the canvas or overlaps another
    one, so every drawn shape stands apart and its marks touch no other shape.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}")
    dx, dy = shift(seed)
    boxes = [
        (left + dx, top + dy, w, h)
        for (left, top), (w, h) in zip(LAYOUTS[layout], SLOT_SIZES, strict=True)
    ]
    margin = OUTLINE + 1
    for index, (x, y, w, h) in enumerate(boxes):
        if x - margin < 0 or y - margin < 0 or x + w + margin > WIDTH or y + h + margin > HEIGHT:
            raise ValueError(f"layout {layout!r}: slot {index} leaves the canvas")
        for other, (x2, y2, w2, h2) in enumerate(boxes[:index]):
            apart = (
                x + w + margin <= x2 - margin
                or x2 + w2 + margin <= x - margin
                or y + h + margin <= y2 - margin
                or y2 + h2 + margin <= y - margin
            )
            if not apart:
                raise ValueError(f"layout {layout!r}: slots {other} and {index} overlap")
    return boxes


def draw_shape(canvas, slot, kind, box, colour):
    """One shape in ``box``: a circle or pill when ``kind`` is "r", a triangle or diamond when
    it is "a"."""
    x, y, w, h = box
    if kind == "r":
        if slot in WIDE_SLOTS:
            canvas.rect(x + h // 2, y, w - h, h, colour)
            canvas.ellipse(x, y, h, h, colour)
            canvas.ellipse(x + w - h, y, h, h, colour)
        else:
            canvas.ellipse(x, y, w, h, colour)
    elif kind == "a":
        if slot in WIDE_SLOTS:
            canvas.triangle(x, y, w, h // 2, colour, direction="up")
            canvas.triangle(x, y + h // 2, w, h - h // 2, colour, direction="down")
        else:
            canvas.triangle(x, y, w, h, colour, direction="up")
    else:
        raise ValueError(f"unknown shape kind {kind!r}")


def draw_illustration(*, layout, seed, kinds, paints, marks, flat=False):
    """One invented poster illustration: five shapes on a cream ground.

    ``kinds``, ``paints`` and ``marks`` describe the five slots as ROWS does. ``flat=True`` draws
    the same shapes with no outline or grain, which is the drawing the palette share is counted
    on. Every length is an integer, so the pixels are the same on every Python."""
    slots = len(SLOT_SIZES)
    if len(kinds) != slots or len(paints) != slots or len(marks) != slots:
        raise ValueError("kinds, paints and marks each describe the five slots")
    canvas = si.Canvas(WIDTH, HEIGHT, helpers.CREAM, seed=seed)
    for slot, box in enumerate(slot_boxes(layout, seed)):
        if marks[slot] not in MARKS:
            raise ValueError(f"unknown mark {marks[slot]!r}")
        outlined, grain = MARKS[marks[slot]]
        x, y, w, h = box
        if outlined and not flat:
            stroke = (x - OUTLINE, y - OUTLINE, w + 2 * OUTLINE, h + 2 * OUTLINE)
            draw_shape(canvas, slot, kinds[slot], stroke, INK)
        draw_shape(canvas, slot, kinds[slot], box, paint_of(paints[slot]))
        if grain and not flat:
            canvas.noise(grain, region=(x, y, x + w, y + h))
    return canvas.provenance(
        "build_fixtures.py:draw_illustration",
        {
            "layout": layout,
            "seed": seed,
            "kinds": kinds,
            "paints": list(paints),
            "marks": marks,
            "flat": flat,
        },
    )


def draw_tile(*, criterion):
    """The moodboard tile of ``criterion``: what the art direction looks like on that criterion.

    The palette tile shows the four paints as bands on the cream ground; the surface tile shows
    clean flat fills; the shapes tile shows the rounded forms, all in one paint so the tile says
    nothing about colour."""
    paints = helpers.PALETTE_PAINTS
    canvas = si.Canvas(TILE, TILE, helpers.CREAM)
    if criterion == helpers.PALETTE:
        for index, colour in enumerate(paints.values()):
            canvas.rect(30 + index * 62, 40, 54, 220, colour)
    elif criterion == helpers.SURFACE:
        canvas.ellipse(30, 30, 140, 140, paints["clay"])
        canvas.rect(150, 190, 80, 70, paints["sage"])
        canvas.ellipse(115, 190, 70, 70, paints["sage"])
        canvas.ellipse(195, 190, 70, 70, paints["sage"])
        canvas.ellipse(200, 50, 70, 70, paints["sand"])
    elif criterion == helpers.SHAPES:
        canvas.ellipse(30, 30, 100, 100, paints["slate"])
        canvas.ellipse(180, 50, 70, 70, paints["slate"])
        canvas.rect(60, 180, 140, 60, paints["slate"])
        canvas.ellipse(30, 180, 60, 60, paints["slate"])
        canvas.ellipse(170, 180, 60, 60, paints["slate"])
        canvas.ellipse(240, 250, 30, 30, paints["slate"])
    else:
        raise ValueError(f"unknown criterion {criterion!r}")
    return canvas.provenance("build_fixtures.py:draw_tile", {"criterion": criterion})


TILE_DESCRIPTIONS = {
    helpers.PALETTE: (
        "An invented moodboard tile: the art direction's four paints (clay, sage, slate and "
        "sand) as bands on a cream ground."
    ),
    helpers.SURFACE: (
        "An invented moodboard tile: rounded shapes in clay, sage and sand as clean flat fills "
        "on a cream ground, with no outline or grain."
    ),
    helpers.SHAPES: (
        "An invented moodboard tile: the art direction's rounded forms (circles and a pill) in "
        "one slate paint on a cream ground."
    ),
}


def image_path(ident):
    """Where the illustration of example ``ident`` is saved, relative to the recipe."""
    return f"assets/illustration-{ident}.png"


def draw(row, *, flat=False):
    """The canvas of one row's illustration."""
    _ident, _split, layout, seed, kinds, paints, marks, _answers = row
    return draw_illustration(
        layout=layout, seed=seed, kinds=kinds, paints=paints, marks=marks, flat=flat
    )


def gold_levels(row):
    """``{criterion: level}`` of one row, derived from what the row draws."""
    _ident, _split, _layout, _seed, kinds, _paints, marks, _answers = row
    share = helpers.off_palette_share(draw(row, flat=True).image)
    return {
        helpers.PALETTE: helpers.palette_level(share),
        helpers.SURFACE: helpers.surface_level(len(marks) - marks.count("."), len(marks)),
        helpers.SHAPES: helpers.shapes_level(kinds.count("a"), len(kinds)),
    }


def describe(row):
    """What an illustration shows, for the manifest."""
    _ident, _split, layout, seed, kinds, paints, marks, _answers = row
    off = len([p for p in paints if p in helpers.OFF_PAINTS])
    marked = len(marks) - marks.count(".")
    return (
        f"An invented poster illustration in layout {layout} (seed {seed}): five shapes on a "
        f"cream ground, {kinds.count('r')} rounded and {kinds.count('a')} angular, {off} of them "
        f"painted off the moodboard palette and {marked} with an outline stroke or grain."
    )


def render_images(rows):
    """``(tiles, illustrations)``: each tile as ``(criterion, canvas)`` and each illustration as
    ``(row, canvas)``, drawn once so the checks and the writer see the same pictures."""
    tiles = [(criterion, draw_tile(criterion=criterion)) for criterion in helpers.CRITERIA]
    illustrations = [(row, draw(row)) for row in rows]
    return tiles, illustrations


def write_images(rows, overwrite, rendered=None):
    """Save every image under the byte policy; return the manifest entries by path.

    Raises ``si.RegenerationMismatch`` (and saves nothing more) for a picture that differs from
    the committed file, unless ``overwrite`` is true. ``rendered`` is :func:`render_images`'s
    result when the caller already drew the pictures."""
    tiles, illustrations = rendered if rendered is not None else render_images(rows)
    planned = [(helpers.MOODBOARD[c], canvas, TILE_DESCRIPTIONS[c]) for c, canvas in tiles]
    planned += [(image_path(row[0]), canvas, describe(row)) for row, canvas in illustrations]
    if not overwrite:
        # Compare every file that already exists with the bytes it would be given, before any
        # file is created: a mismatch anywhere raises here, so "nothing else was written" holds.
        for path, canvas, _description in planned:
            if (HERE / path).exists():
                canvas.write(HERE, path, overwrite=False)
    entries = []
    for path, canvas, description in planned:
        status = canvas.write(HERE, path, overwrite=overwrite)
        print(f"{status}: {path}")
        entries.append(canvas.manifest_entry(HERE, path, description))
    return sorted(entries, key=lambda entry: entry["path"])


def _fields(row):
    return {"illustration": f"IL-{row[0].upper()}", "image": image_path(row[0])}


def check_rows_are_distinct(rows, rendered=None):
    """Raise ValueError naming both rows when two rows share an ident (they would share a file and
    an id) or draw the same picture (their requests would share one replay key), or when an
    illustration has the bytes of a moodboard tile. Checked before ``main`` writes anything."""
    idents = set()
    for index, row in enumerate(rows):
        if row[0] in idents:
            first = next(i for i, other in enumerate(rows) if other[0] == row[0])
            raise ValueError(
                f"rows {first} and {index} share the ident {row[0]!r}; each ident names one picture"
            )
        idents.add(row[0])
    tiles, illustrations = rendered if rendered is not None else render_images(rows)
    pictures = {canvas.png(): f"the {criterion} tile" for criterion, canvas in tiles}
    for row, canvas in illustrations:
        data = canvas.png()
        if data in pictures:
            raise ValueError(
                f"{pictures[data]} and row {row[0]!r} draw the same picture, so their replay "
                "keys collide"
            )
        pictures[data] = f"row {row[0]!r}"


def _check_distinct_keys(rows, keys):
    """Raise ValueError naming both rows when two rows have the same replay key."""
    seen = {}
    for row, key in zip(rows, keys, strict=True):
        if key in seen:
            raise ValueError(f"rows {seen[key]!r} and {row[0]!r} have the same replay key {key}")
        seen[key] = row[0]


def build_inputs_and_labels(rows):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. A gold label is derived from what was drawn."""
    questions = helpers.build_questions()
    inputs, labels = [], []
    for row in rows:
        ident, split = row[0], row[1]
        fields = _fields(row)
        state, assets = helpers.build_request(fields)
        key = replay_key(state, questions, assets=assets)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            labels.append({"id": ident, "label": gold_levels(row)})
    _check_distinct_keys(rows, [item["replay_keys"][0] for item in inputs])
    return inputs, labels


def answers_for(row, provenance: Provenance):
    """{criterion: answer} for one row, from the integer weights ``row`` names."""
    specs = row[-1]
    if len(specs) != len(helpers.CRITERIA):
        raise ValueError(f"row {row[0]!r}: one answer per criterion of {helpers.CRITERIA}")
    answers = {}
    for criterion, (top, top_weight, second, second_weight) in zip(
        helpers.CRITERIA, specs, strict=True
    ):
        levels = range(len(helpers.RUBRICS[criterion]))
        if top not in levels or second not in levels or top == second:
            raise ValueError(f"row {row[0]!r}: {criterion} levels {top!r}, {second!r} are invalid")
        if type(top_weight) is not int or type(second_weight) is not int or second_weight < 1:
            raise ValueError(f"row {row[0]!r}: {criterion} weights must be positive integers")
        if top_weight <= second_weight:
            raise ValueError(
                f"row {row[0]!r}: {criterion}'s top weight must exceed the runner-up's"
            )
        weights = [1] * len(levels)
        weights[top], weights[second] = top_weight, second_weight
        total = 0
        for weight in weights:  # integers, accumulated left to right
            total += weight
        probabilities = [weight / total for weight in weights]
        answers[criterion] = ScoreAnswer.from_probabilities(
            probabilities, list(helpers.RUBRICS[criterion]), provenance
        )
    return answers


def build_responses(rows, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    if keys is None:
        questions = helpers.build_questions()
        keys = []
        for row in rows:
            state, assets = helpers.build_request(_fields(row))
            keys.append(replay_key(state, questions, assets=assets))
    _check_distinct_keys(rows, keys)
    responses = {}
    for row, key in zip(rows, keys, strict=True):
        answers = answers_for(row, Provenance.synthetic())
        responses[key] = DecisionResult(answers, "synthetic").to_dict()
    return responses


def _output_file_exists(path: Path) -> bool:
    """Check the destination without following a symlink, even for a forced rewrite."""
    try:
        if not stat.S_ISDIR(path.parent.lstat().st_mode):
            raise SystemExit(f"refusing to write {path}: its parent must be a real directory")
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    except OSError:
        raise SystemExit(f"refusing to write {path}: the path cannot be inspected") from None
    if not stat.S_ISREG(mode):
        raise SystemExit(f"refusing to write {path}: the existing file is not a regular file")
    return True


def _write_generated_text(path: Path, contents: str) -> None:
    # Replace the directory entry rather than opening the destination for writing, so a symlink
    # appearing between inspection and replacement cannot redirect the write.
    _output_file_exists(path)
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        staged.write_text(contents, encoding="utf-8", newline="\n")
        _output_file_exists(path)
        staged.replace(path)


def _response_protection(recipe_dir: Path) -> str | None:
    """Explain why the contents of an existing regular file require an explicit override."""
    try:
        data = load_responses(recipe_dir)
    except FixtureFileError:
        return "the existing file cannot be validated as synthetic and may contain recorded answers"
    if any(entry["model"] != "synthetic" for entry in data.values()):
        return "it holds a recorded response"
    return None


def _unresolved_keys(inputs, responses_file: Path) -> list[str]:
    """Replay keys the just-rewritten ``inputs`` ask for that ``responses_file`` does not have,
    used only to warn when a ROWS edit has desynchronised the two."""
    try:
        data = json.loads(responses_file.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return []
    if not isinstance(data, dict):
        return []
    return [key for row in inputs for key in row["replay_keys"] if key not in data]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write this recipe's assets/ and fixtures/.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace a regular responses.json even if it is recorded or invalid",
    )
    parser.add_argument(
        "--overwrite-assets",
        action="store_true",
        help="accept an image that differs from the committed file (its replay keys change)",
    )
    args = parser.parse_args()
    if not ROWS:
        raise SystemExit("ROWS is empty: add examples to build_fixtures.py")
    responses_file = responses_path(HERE)
    folder = responses_file.parent
    manifest_file = HERE / "assets-manifest.json"
    inputs_file = folder / "inputs.jsonl"
    labels_file = folder / "labels.jsonl"
    response_exists = _output_file_exists(responses_file)
    for path in (manifest_file, inputs_file, labels_file):
        _output_file_exists(path)
    protection = (
        _response_protection(HERE)
        if response_exists and args.overwrite_assets and not args.force
        else None
    )
    if protection:
        # A redrawn picture changes the replay key of every request that carries it, which would
        # orphan the recorded answers kept in responses.json; refuse before any file is touched.
        raise SystemExit(
            f"refusing --overwrite-assets for {responses_file}: {protection}. A changed picture "
            "changes its replay keys (pass --force too to rewrite both); "
            "nothing was written"
        )
    # Reject bad authored answers and drawings before their images or replay keys change on disk.
    provenance = Provenance.synthetic()
    for row in ROWS:
        answers_for(row, provenance)
        gold_levels(row)
    rendered = render_images(ROWS)
    check_rows_are_distinct(ROWS, rendered)
    try:
        entries = write_images(ROWS, args.overwrite_assets, rendered)
    except si.RegenerationMismatch as error:
        raise SystemExit(
            f"refused: {error}\nnothing else was written; to accept the redrawn picture, run "
            "python build_fixtures.py --overwrite-assets"
        ) from None
    manifest = {"schema": 1, "assets": entries}
    _write_generated_text(manifest_file, json.dumps(manifest, indent=2) + "\n")
    folder.mkdir(exist_ok=True)
    inputs, labels = build_inputs_and_labels(ROWS)
    for path, rows in ((inputs_file, inputs), (labels_file, labels)):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        _write_generated_text(path, text)
    response_exists = _output_file_exists(responses_file)
    protection = _response_protection(HERE) if response_exists and not args.force else None
    if protection:
        message = (
            f"refusing to overwrite {responses_file}: {protection} "
            "(pass --force to overwrite it anyway)"
        )
        if protection == "it holds a recorded response" and _unresolved_keys(
            inputs, responses_file
        ):
            message += (
                "\ninputs.jsonl and labels.jsonl above were rewritten from ROWS; "
                "responses.json was not, and at least one of the keys the rewritten inputs "
                "ask for is missing from it. The three files are desynchronised until you "
                "--force a rewrite or record the missing answers."
            )
        raise SystemExit(message)
    responses = build_responses(ROWS, [row["replay_keys"][0] for row in inputs])
    # dump_responses is the serialization the recorder writes with (top-level keys sorted, each
    # response keeping the field order DecisionResult.to_dict() emits), so a recording's diff
    # stays limited to the values that actually changed.
    _write_generated_text(responses_file, dump_responses(responses))
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(responses)} responses")


if __name__ == "__main__":
    main()
