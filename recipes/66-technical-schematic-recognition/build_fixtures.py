"""Write assets/, assets-manifest.json and fixtures/ for recipe 66.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # replace a regular responses.json even if recorded or invalid
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are invented schematic symbols drawn here with jev_cookbook.synthetic_images
primitives (docs/synthetic-images.md): no photograph, brand, person, real circuit or third-party
drawing. Each example draws one symbol on a larger sheet of paper; ``helpers.cut_crop`` then cuts
the crop around the window an upstream step proposed and brings it up to the API's minimum side,
and only that crop is saved and sent. The gold label of a crop is derived from the symbol that was
drawn and from what the crop shows of it (``helpers.body_is_visible`` and ``helpers.gold_label``),
never typed in. The responses are synthetic and deliberately imperfect. The replay keys come from
the same ``build_request`` and ``build_questions`` the notebook uses, and cover the bytes of every
image a request carries. See docs/fixtures.md and docs/vision.md.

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
    ChoiceAnswer,
    DecisionResult,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.fixtures import FixtureFileError, load_responses, responses_path

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

SHEET = (1400, 1000)  # the drawing every crop is cut from, in pixels

# Every shape this script can draw: (layout, body) as helpers.Symbol names them. The first six
# are the legend's symbols; battery, inductor and diode are real kinds of symbol that the legend
# does not hold. A battery differs from a capacitor only in the length of one plate.
SHAPES = {symbol.name: (symbol.layout, symbol.body) for symbol in helpers.LEGEND} | {
    "battery": ("inline", "unequal_plates"),
    "inductor": ("inline", "loops"),
    "diode": ("inline", "triangle"),
}

# What was drawn for each example, and the stored answer.
#   shape      a key of SHAPES
#   cut        None (the proposed window holds the whole symbol), "lead" (it is shifted so the
#              crop edge cuts a lead, the body left whole) or "body" (it is shifted so far
#              that the crop shows none of an inline or cross body, or only the top of a
#              ground symbol's bars)
#   condition  "clean" (white paper), "grid" (engineering grid paper), "scan" (grey paper, then
#              noise and a soft blur on the crop) or "bold" (a thick pen)
#   turn       0 or 90: the symbol drawn as it is, or a quarter turn
# and the stored answer: (option with the most weight, its weight, the runner-up, its weight).
# Every other option has weight 1, and a probability is a weight over the total, so the stored
# answers are plain integers over an integer total.
ROWS = [
    ("v01", "validation", "S-1001", "resistor", None, "clean", 0, 11, ("resistor", 88, "capacitor", 6)),
    ("v02", "validation", "S-1002", "capacitor", None, "grid", 0, 12, ("capacitor", 70, "unknown", 20)),
    ("v03", "validation", "S-1003", "open_switch", None, "scan", 90, 13, ("open_switch", 80, "resistor", 8)),
    ("v04", "validation", "S-1004", "ground", None, "clean", 0, 14, ("ground", 85, "unknown", 6)),
    ("v05", "validation", "S-1005", "junction", None, "grid", 0, 15, ("junction", 62, "crossing", 28)),
    ("v06", "validation", "S-1006", "crossing", None, "clean", 90, 16, ("crossing", 40, "junction", 36)),
    ("v07", "validation", "S-1007", "battery", None, "clean", 0, 17, ("capacitor", 46, "unknown", 30)),
    ("v08", "validation", "S-1008", "inductor", None, "grid", 0, 18, ("unknown", 66, "resistor", 14)),
    ("v09", "validation", "S-1009", "resistor", "body", "grid", 0, 19, ("resistor", 50, "unknown", 30)),
    ("v10", "validation", "S-1010", "junction", "body", "clean", 0, 20, ("unknown", 55, "junction", 25)),
    ("v11", "validation", "S-1011", "ground", "body", "scan", 0, 21, ("ground", 60, "unknown", 20)),
    ("v12", "validation", "S-1012", "capacitor", "lead", "clean", 90, 22, ("capacitor", 74, "unknown", 10)),
    ("v13", "validation", "S-1013", "open_switch", None, "bold", 0, 23, ("open_switch", 66, "resistor", 10)),
    ("v14", "validation", "S-1014", "diode", None, "scan", 0, 24, ("unknown", 70, "capacitor", 10)),
    ("t01", "test", "S-2001", "resistor", None, "grid", 90, 31, ("resistor", 82, "unknown", 6)),
    ("t02", "test", "S-2002", "capacitor", None, "clean", 90, 32, ("capacitor", 76, "unknown", 8)),
    ("t03", "test", "S-2003", "open_switch", None, "clean", 0, 33, ("open_switch", 84, "capacitor", 6)),
    ("t04", "test", "S-2004", "ground", None, "scan", 90, 34, ("ground", 78, "unknown", 8)),
    ("t05", "test", "S-2005", "junction", None, "clean", 90, 35, ("junction", 70, "crossing", 18)),
    ("t06", "test", "S-2006", "crossing", None, "grid", 0, 36, ("crossing", 64, "junction", 20)),
    ("t07", "test", "S-2007", "crossing", None, "scan", 0, 37, ("junction", 52, "crossing", 34)),
    ("t08", "test", "S-2008", "battery", None, "grid", 90, 38, ("capacitor", 60, "unknown", 26)),
    ("t09", "test", "S-2009", "inductor", None, "clean", 90, 39, ("unknown", 72, "resistor", 12)),
    ("t10", "test", "S-2010", "diode", None, "grid", 0, 40, ("unknown", 50, "resistor", 30)),
    ("t11", "test", "S-2011", "capacitor", "body", "clean", 0, 41, ("unknown", 58, "capacitor", 22)),
    ("t12", "test", "S-2012", "crossing", "body", "grid", 90, 42, ("unknown", 44, "junction", 38)),
    ("t13", "test", "S-2013", "resistor", "lead", "scan", 0, 43, ("resistor", 72, "unknown", 12)),
    ("t14", "test", "S-2014", "ground", "body", "clean", 90, 44, ("ground", 66, "unknown", 18)),
    ("t15", "test", "S-2015", "junction", None, "bold", 0, 45, ("junction", 80, "crossing", 10)),
    ("t16", "test", "S-2016", "open_switch", None, "grid", 90, 46, ("resistor", 40, "open_switch", 36)),
    ("d01", "demo", "S-3001", "open_switch", None, "clean", 0, 50, ("open_switch", 72, "unknown", 10)),
]  # fmt: skip

CONDITIONS = ("clean", "grid", "scan", "bold")
CUTS = (None, "lead", "body")


def placement(seed):
    """``(cx, cy, scale)``: where the symbol's centre sits on the sheet, in pixels, and its size in
    percent, from the picture's seed. The same seed always places it the same way, and every
    placement leaves room for the widest shifted window inside the sheet."""
    rng = si.Rng(seed)
    return rng.between(520, 880), rng.between(420, 580), rng.choice((80, 90, 100, 110))


def shape_geometry(shape):
    """``(strokes, dots, rings, body, whole)`` of a shape in local units (100 percent size, the
    shape lying along x, its centre at 0, 0).

    ``strokes`` are polylines, ``dots`` filled circles and ``rings`` open circles, each
    ``(x, y, radius)``. ``body`` and ``whole`` are ``(x0, y0, x1, y1)`` boxes: the part that tells
    the shape apart, and everything drawn. Every coordinate is an integer.
    """
    left_lead, right_lead = [(-120, 0), (-50, 0)], [(50, 0), (120, 0)]
    if shape == "resistor":
        zigzag = [(-50, 0), (-42, -26), (-28, 26), (-14, -26), (0, 26), (14, -26), (28, 26), (42, -26), (50, 0)]  # fmt: skip
        return [left_lead, zigzag, right_lead], [], [], (-50, -26, 50, 26), (-120, -45, 120, 45)
    if shape in ("capacitor", "battery"):
        short = 40 if shape == "capacitor" else 20
        strokes = [
            [(-120, 0), (-12, 0)],
            [(12, 0), (120, 0)],
            [(-12, -40), (-12, 40)],
            [(12, -short), (12, short)],
        ]
        return strokes, [], [], (-12, -40, 12, 40), (-120, -45, 120, 45)
    if shape == "open_switch":
        strokes = [[(-120, 0), (-48, 0)], [(48, 0), (120, 0)], [(-40, -6), (34, -38)]]
        rings = [(-42, 0, 6), (42, 0, 6)]
        return strokes, [], rings, (-48, -38, 48, 6), (-120, -45, 120, 45)
    if shape == "inductor":
        strokes = [[(-120, 0), (-48, 0)], [(48, 0), (120, 0)]]
        for start in (-48, -24, 0, 24):
            bump = [(0, 0), (3, -12), (8, -18), (16, -18), (21, -12), (24, 0)]
            strokes.append([(start + x, y) for x, y in bump])
        return strokes, [], [], (-48, -18, 48, 0), (-120, -45, 120, 45)
    if shape == "diode":
        strokes = [
            [(-120, 0), (-30, 0)],
            [(28, 0), (120, 0)],
            [(-30, -28), (-30, 28), (26, 0), (-30, -28)],
            [(28, -28), (28, 28)],
        ]
        return strokes, [], [], (-30, -28, 28, 28), (-120, -45, 120, 45)
    if shape in ("junction", "crossing"):
        strokes = [[(-120, 0), (120, 0)], [(0, -120), (0, 120)]]
        dots = [(0, 0, 10)] if shape == "junction" else []
        return strokes, dots, [], (-12, -12, 12, 12), (-120, -120, 120, 120)
    if shape == "ground":
        strokes = [[(0, -120), (0, 0)], [(-50, 0), (50, 0)], [(-32, 16), (32, 16)], [(-14, 32), (14, 32)]]  # fmt: skip
        return strokes, [], [], (-50, 0, 50, 32), (-50, -120, 50, 40)
    raise ValueError(f"unknown shape {shape!r}: not in SHAPES")


# How far short of an inline or cross body a "body" cut puts the crop edge, in local units: past
# the drawn pen and a junction's dot, so that no part of the body is left in the crop.
BODY_GAP = 8


def proposed_window(shape, cut):
    """The window an upstream step proposes around the symbol, in local units: the whole symbol,
    or for a cut that box shifted along one axis so that, once ``helpers.CROP_MARGIN`` widens it,
    the crop edge lands on a lead (``lead``) or, for ``body``, short of an inline or cross body by
    ``BODY_GAP`` and through the middle of a ground symbol's bars.

    An inline or cross ``body`` cut leaves none of the body in the crop, not part of it: a crop
    that kept half of a junction's dot would still show the dot, and its gold label `unknown`
    would contradict what the crop shows. A ground symbol is the exception because its stem
    already names it, so part of its bars is left as the visible evidence."""
    layout = SHAPES[shape][0]
    _strokes, _dots, _rings, body, whole = shape_geometry(shape)
    x0, y0, x1, y1 = whole
    if cut is None:
        return whole
    if cut not in CUTS:
        raise ValueError(f"unknown cut {cut!r}")
    margin = helpers.CROP_MARGIN
    if layout == "stem":
        # A ground symbol's leads run along y. "body": the bottom crop edge runs through the
        # bars, so the crop keeps the stem and the top of the bars, which only a ground symbol
        # has; "lead": the top crop edge cuts the stem.
        length = y1 - y0
        if cut == "body":
            shift = round((body[1] + body[3]) / 2 - y1 - margin * length)
        else:
            shift = round(-60 - y0 + margin * length)
        return (x0, y0 + shift, x1, y1 + shift)
    # Inline and cross shapes: the right crop edge lands left of the body, or on the right lead.
    length = x1 - x0
    edge = body[0] - BODY_GAP if cut == "body" else 85
    shift = round(edge - x1 - margin * length)
    return (x0 + shift, y0, x1 + shift, y1)


def _to_sheet(cx, cy, scale, turn):
    """The function that places a local point on the sheet: a quarter turn, then the scale."""

    def place(x, y):
        if turn == 90:
            x, y = -y, x
        return cx + x * scale // 100, cy + y * scale // 100

    return place


def _box_to_sheet(box, place):
    corners = [place(box[0], box[1]), place(box[2], box[3])]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    return (min(xs), min(ys), max(xs), max(ys))


def draw_sheet(*, shape, condition, turn, cx, cy, scale, seed):
    """The whole sheet: paper (with a grid for "grid", grey for "scan") and one symbol on it."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    if turn not in (0, 90):
        raise ValueError(f"turn must be 0 or 90, got {turn!r}")
    paper = si.mix("paper", "grey", 45) if condition == "scan" else "white"
    canvas = si.Canvas(*SHEET, paper, seed=seed)
    if condition == "grid":
        rule = si.mix("white", "teal", 22)
        for x in range(0, SHEET[0], 40):
            canvas.rect(x, 0, 1, SHEET[1], rule)
        for y in range(0, SHEET[1], 40):
            canvas.rect(0, y, SHEET[0], 1, rule)
    pen = 6 if condition == "bold" else 3
    place = _to_sheet(cx, cy, scale, turn)
    strokes, dots, rings, _body, _whole = shape_geometry(shape)
    for line in strokes:
        points = [place(x, y) for x, y in line]
        for (ax, ay), (bx, by) in zip(points, points[1:], strict=False):
            canvas.line(ax, ay, bx, by, "ink", pen)
    for x, y, radius in rings:
        px, py = place(x, y)
        r = radius * scale // 100 + pen // 2
        canvas.ellipse(px - r, py - r, 2 * r, 2 * r, paper, outline="ink", outline_width=pen - 1)
    for x, y, radius in dots:
        px, py = place(x, y)
        r = radius * scale // 100 + pen // 2
        canvas.ellipse(px - r, py - r, 2 * r, 2 * r, "ink")
    return canvas


def crop_parts(*, shape, cut, condition, turn, cx, cy, scale, seed):
    """``(canvas, transform, body, whole)``: the saved crop as a canvas, the transform from the
    sheet to it, and the body and whole-symbol boxes in sheet pixels (with the pen's width)."""
    sheet = draw_sheet(
        shape=shape, condition=condition, turn=turn, cx=cx, cy=cy, scale=scale, seed=seed
    )
    place = _to_sheet(cx, cy, scale, turn)
    _strokes, _dots, _rings, body, whole = shape_geometry(shape)
    window = _box_to_sheet(proposed_window(shape, cut), place)
    crop, transform = helpers.cut_crop(sheet.image, window)
    canvas = si.Canvas(*crop.size, "white", seed=seed)
    canvas.image.paste(crop, (0, 0))
    if condition == "scan":
        canvas.noise(8)
        canvas.blur(1)
    pen = 6 if condition == "bold" else 3

    def padded(box):
        x0, y0, x1, y1 = _box_to_sheet(box, place)
        return (x0 - pen, y0 - pen, x1 + pen + 1, y1 + pen + 1)

    return canvas, transform, padded(body), padded(whole)


def draw_crop(*, shape, cut, condition, turn, cx, cy, scale, seed):
    """The saved crop of one example, with the provenance the manifest records."""
    canvas, _transform, _body, _whole = crop_parts(
        shape=shape, cut=cut, condition=condition, turn=turn, cx=cx, cy=cy, scale=scale, seed=seed
    )
    return canvas.provenance(
        "build_fixtures.py:draw_crop",
        {
            "shape": shape,
            "cut": cut,
            "condition": condition,
            "turn": turn,
            "cx": cx,
            "cy": cy,
            "scale": scale,
            "seed": seed,
        },
    )


def parameters_of(row):
    """The keyword arguments of :func:`draw_crop` for one row."""
    ident, _split, _sheet, shape, cut, condition, turn, seed, _answer = row
    if shape not in SHAPES:
        raise ValueError(f"row {ident!r}: unknown shape {shape!r}, not in SHAPES")
    cx, cy, scale = placement(seed)
    return {
        "shape": shape,
        "cut": cut,
        "condition": condition,
        "turn": turn,
        "cx": cx,
        "cy": cy,
        "scale": scale,
        "seed": seed,
    }


def visible_of(row):
    """What a row's crop shows of its symbol: the layout, and the body or None when the crop
    edge cuts it. Raises if the crop does not show what the row's ``cut`` says it should."""
    parameters = parameters_of(row)
    _canvas, transform, body, whole = crop_parts(**parameters)
    seen = helpers.body_is_visible(transform, body, SHEET)
    body_shown = helpers.visible_fraction(transform, body, SHEET)
    shown = helpers.visible_fraction(transform, whole, SHEET)
    cut = parameters["cut"]
    expected = {None: (True, 1.0), "lead": (True, None), "body": (False, None)}[cut]
    if seen != expected[0] or (expected[1] is not None and shown != expected[1]):
        raise ValueError(
            f"row {row[0]!r}: the crop shows the body {seen} and {shown:.3f} of the symbol, "
            f"which does not fit cut={cut!r}"
        )
    if cut == "body" and SHAPES[parameters["shape"]][0] != "stem" and body_shown != 0.0:
        raise ValueError(
            f"row {row[0]!r}: cut='body' but the crop still shows {body_shown:.3f} of the body"
        )
    if cut == "lead" and shown == 1.0:
        raise ValueError(f"row {row[0]!r}: cut='lead' but the crop shows the whole symbol")
    layout, drawn_body = SHAPES[parameters["shape"]]
    return {"layout": layout, "body": drawn_body if seen else None}


def crop_path(ident):
    """Where the crop of example ``ident`` is saved, relative to the recipe."""
    return f"assets/crop-{ident}.png"


def describe(row):
    """What a crop shows, for the manifest."""
    ident, _split, _sheet, shape, cut, condition, turn, seed, _answer = row
    article = "an" if shape[0] in "aeiou" else "a"
    name = shape.replace("_", " ")
    how = {
        None: "the whole symbol",
        "lead": "the symbol with one lead cut by the crop edge",
        "body": "the symbol with the crop edge cutting off its body",
    }[cut]
    if cut == "body" and SHAPES[shape][0] == "stem":
        how = "the symbol with the crop edge running through its bars"
    turned = ", turned a quarter turn" if turn else ""
    return (
        f"A crop of an invented schematic sheet showing {how}: {article} {name} symbol{turned}, "
        f"drawn under {condition!r} conditions (seed {seed})."
    )


def render_images(rows):
    """``[(row, canvas)]``, each crop drawn once so the collision check and the writer see the
    same pictures."""
    return [(row, draw_crop(**parameters_of(row))) for row in rows]


def write_images(rows, overwrite, rendered=None):
    """Save every crop under the byte policy; return the manifest entries by path.

    Raises ``si.RegenerationMismatch`` (and saves nothing more) for a picture that differs from
    the committed file, unless ``overwrite`` is true. ``rendered`` is :func:`render_images`'s
    result when the caller already drew the pictures; without it they are drawn here."""
    crops = rendered if rendered is not None else render_images(rows)
    if not overwrite:
        # Compare every file that already exists with the bytes it would be given, before any
        # file is created: a mismatch anywhere raises here, so "nothing else was written" holds.
        for row, canvas in crops:
            if (HERE / crop_path(row[0])).exists():
                canvas.write(HERE, crop_path(row[0]), overwrite=False)
    entries = []
    for row, canvas in crops:
        path = crop_path(row[0])
        status = canvas.write(HERE, path, overwrite=overwrite)
        print(f"{status}: {path}")
        entries.append(canvas.manifest_entry(HERE, path, describe(row)))
    return sorted(entries, key=lambda entry: entry["path"])


def _fields(row):
    return {"sheet": row[2], "image": crop_path(row[0]), "condition": row[5]}


def check_rows_are_distinct(rows, rendered=None):
    """Raise ValueError naming both rows when two rows share an ident (they would share a file and
    an id) or draw the same picture (their requests would share one replay key). Checked before
    ``main`` writes anything. ``rendered`` is :func:`render_images`'s result."""
    idents = set()
    for index, row in enumerate(rows):
        if row[0] in idents:
            first = next(i for i, other in enumerate(rows) if other[0] == row[0])
            raise ValueError(
                f"rows {first} and {index} share the ident {row[0]!r}; each ident names one picture"
            )
        idents.add(row[0])
    crops = rendered if rendered is not None else render_images(rows)
    pictures = {}
    for row, canvas in crops:
        data = canvas.png()
        if data in pictures:
            raise ValueError(
                f"rows {pictures[data]!r} and {row[0]!r} draw the same picture, so their replay "
                "keys collide"
            )
        pictures[data] = row[0]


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
    been recorded. A gold label is derived from what was drawn and what the crop shows."""
    questions = helpers.build_questions()
    inputs, labels = [], []
    for row in rows:
        ident, split = row[0], row[1]
        fields = _fields(row)
        state, assets = helpers.build_request(fields)
        key = replay_key(state, questions, assets=assets)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            labels.append({"id": ident, "label": helpers.gold_label(visible_of(row))})
    _check_distinct_keys(rows, [item["replay_keys"][0] for item in inputs])
    return inputs, labels


def answers_for(row, provenance: Provenance):
    """{question name: answer} for one row, from the integer weights ``row`` names."""
    top, top_weight, second, second_weight = row[-1]
    for option in (top, second):
        if option not in helpers.OPTIONS:
            raise ValueError(f"row {row[0]!r}: {option!r} is not one of {helpers.OPTIONS}")
    if top == second:
        raise ValueError(f"row {row[0]!r}: the top and runner-up options are both {top!r}")
    if type(top_weight) is not int or type(second_weight) is not int or second_weight < 1:
        raise ValueError(f"row {row[0]!r}: answer weights must be positive integers")
    if top_weight <= second_weight:
        raise ValueError(
            f"row {row[0]!r}: the top weight {top_weight} must exceed the runner-up's {second_weight}"
        )
    weights = dict.fromkeys(helpers.OPTIONS, 1)
    weights[top], weights[second] = top_weight, second_weight
    total = 0  # integers, so any order gives the same total
    for weight in weights.values():
        total += weight
    probabilities = {option: weight / total for option, weight in weights.items()}
    return {"symbol": ChoiceAnswer.from_probabilities(probabilities, provenance)}


def build_responses(rows, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response.

    ``keys`` is each row's replay key, in order, when the caller already computed them (``main``
    takes them from the inputs it just built); without it they are computed here."""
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
    # Reject bad authored answers and crops that do not show what their row says before any
    # image or replay key can change on disk.
    provenance = Provenance.synthetic()
    for row in ROWS:
        answers_for(row, provenance)
        if row[1] != "demo":
            visible_of(row)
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
