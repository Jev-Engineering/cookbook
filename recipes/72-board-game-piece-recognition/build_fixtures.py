"""Write assets/, assets-manifest.json and fixtures/ for recipe 72.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # replace a regular responses.json even if recorded or invalid
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are pieces of an invented tabletop game drawn here with jev_cookbook.synthetic_images
primitives (docs/synthetic-images.md): no photograph, real game, brand, person or third-party
artwork. Six of them are the reference images of the game's piece categories (helpers.CATEGORIES
says which design each shows), and the rest are the photographs to identify. The gold label of a
photograph is derived from the design that was drawn and from what the picture shows of it
(helpers.gold_label), never typed in. The responses are synthetic and deliberately imperfect. The
replay keys come from the same ``build_request`` and ``build_questions`` the notebook uses, and
cover the bytes of every image a request carries, the references in the criteria included. See
docs/fixtures.md and docs/vision.md.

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

WIDTH, HEIGHT = 320, 360  # every image: at least 280 pixels on each side
SQUARE = 40  # the side of one square of the game board behind a piece in the "board" condition

# What was drawn for each example.
#   design    a category's name, or a dict of form/colour/mark for a piece the game does not
#             have, or None for a frame with no piece in it
#   cover     None, "mark" or "edge": a grey marker lies on the piece, over its mark, or over
#             one side of it, away from the mark
#   condition how the picture was taken: "table" (the reference's own conditions, the piece only
#             shifted in the frame), "dim", "noisy", "far" (the piece drawn at 70 percent of its
#             size) or "board" (the piece standing on a checked game board)
# and what the stored answer is: (option with the most weight, its weight, the runner-up, its
# weight). Every other option has weight 1, and a probability is a weight over the total, so the
# stored answers are plain integers over an integer total.
ROWS = [
    ("v01", "validation", "P-1001", "SEFA", None, "table", 11, ("SEFA", 86, "NOTUN", 8)),
    ("v02", "validation", "P-1002", "NOTUN", None, "dim", 12, ("NOTUN", 68, "SEFA", 22)),
    ("v03", "validation", "P-1003", "DOMOX", None, "board", 13, ("DOMOX", 84, "RAGOS", 6)),
    ("v04", "validation", "P-1004", "VIKAN", None, "far", 14, ("VIKAN", 80, "unknown", 8)),
    ("v05", "validation", "P-1005", "BAKUM", "edge", "noisy", 15, ("BAKUM", 64, "unknown", 16)),
    ("v06", "validation", "P-1006", "RAGOS", None, "dim", 16, ("RAGOS", 72, "DOMOX", 14)),
    ("v07", "validation", "P-1007", "SEFA", None, "board", 17, ("NOTUN", 36, "SEFA", 30)),
    ("v08", "validation", "P-1008", "NOTUN", None, "far", 18, ("NOTUN", 42, "SEFA", 38)),
    (
        "v09",
        "validation",
        "P-1009",
        {"form": "token", "colour": "amber", "mark": "cross"},
        None,
        "table",
        19,
        ("unknown", 66, "DOMOX", 12),
    ),
    (
        "v10",
        "validation",
        "P-1010",
        {"form": "tile", "colour": "teal", "mark": "bars"},
        None,
        "board",
        20,
        ("DOMOX", 56, "unknown", 26),
    ),
    ("v11", "validation", "P-1011", "SEFA", "mark", "table", 21, ("unknown", 55, "SEFA", 22)),
    ("v12", "validation", "P-1012", "DOMOX", "mark", "dim", 22, ("DOMOX", 62, "unknown", 20)),
    ("t01", "test", "P-2001", "SEFA", None, "far", 31, ("SEFA", 78, "NOTUN", 10)),
    ("t02", "test", "P-2002", "NOTUN", None, "table", 32, ("NOTUN", 84, "SEFA", 8)),
    ("t03", "test", "P-2003", "DOMOX", None, "noisy", 33, ("DOMOX", 70, "RAGOS", 16)),
    ("t04", "test", "P-2004", "VIKAN", None, "dim", 34, ("VIKAN", 76, "unknown", 10)),
    ("t05", "test", "P-2005", "BAKUM", None, "board", 35, ("BAKUM", 88, "VIKAN", 4)),
    ("t06", "test", "P-2006", "RAGOS", None, "far", 36, ("RAGOS", 54, "DOMOX", 26)),
    ("t07", "test", "P-2007", "SEFA", None, "dim", 37, ("SEFA", 46, "NOTUN", 40)),
    ("t08", "test", "P-2008", "NOTUN", None, "noisy", 38, ("SEFA", 72, "NOTUN", 12)),
    (
        "t09",
        "test",
        "P-2009",
        {"form": "card", "colour": "purple", "mark": "dot"},
        None,
        "table",
        39,
        ("unknown", 60, "BAKUM", 20),
    ),
    (
        "t10",
        "test",
        "P-2010",
        {"form": "figurine", "colour": "red", "mark": "dot"},
        None,
        "board",
        40,
        ("VIKAN", 52, "unknown", 32),
    ),
    (
        "t11",
        "test",
        "P-2011",
        {"form": "token", "colour": "green", "mark": "triangle"},
        None,
        "noisy",
        41,
        ("unknown", 70, "RAGOS", 10),
    ),
    ("t12", "test", "P-2012", "NOTUN", "mark", "board", 42, ("unknown", 64, "NOTUN", 14)),
    ("t13", "test", "P-2013", "SEFA", "mark", "far", 43, ("SEFA", 36, "unknown", 32)),
    ("t14", "test", "P-2014", "BAKUM", "mark", "table", 44, ("BAKUM", 70, "unknown", 16)),
    ("t15", "test", "P-2015", "VIKAN", "edge", "noisy", 45, ("VIKAN", 74, "unknown", 12)),
    ("d01", "demo", "P-3001", "VIKAN", None, "board", 50, ("VIKAN", 72, "unknown", 12)),
]

REFERENCE_SEED = 0
CONDITIONS = ("reference", "table", "dim", "noisy", "far", "board")


def jitter(seed):
    """The piece's shift in the frame, in pixels, from the picture's seed: the same seed always
    shifts it the same way. Both offsets can be 0, so this does not keep a photograph from being
    the reference's own picture: ``check_queries_differ_from_references`` does, before anything
    is written."""
    rng = si.Rng(seed)
    return rng.between(-24, 24), rng.between(-16, 16)


def design_of(design):
    """``{form, colour, mark}`` of a row's ``design`` (a category name or a dict), or None."""
    if design is None:
        return None
    if isinstance(design, str):
        for piece in helpers.CATEGORIES:
            if piece.name == design:
                return piece.design()
        raise ValueError(f"unknown category {design!r}: not in helpers.CATEGORIES")
    return dict(design)


def visible_of(design, cover):
    """What a picture shows of its piece: each feature, or None for the mark a marker covers. A
    marker over one edge hides no feature, because form, colour and mark all stay in view."""
    drawn = design_of(design)
    if drawn is None:
        return None
    return {a: None if (cover == "mark" and a == "mark") else drawn[a] for a in helpers.ATTRIBUTES}


def _draw_mark(canvas, mark, colour, cx, cy, size):
    """The white mark of a piece, ``size`` pixels across, centred on ``(cx, cy)``."""
    left, top = cx - size // 2, cy - size // 2
    unit = size // 5
    if mark == "dot":
        canvas.ellipse(left, top, size, size, "white")
    elif mark == "ring":
        canvas.ellipse(left, top, size, size, "white")
        inset = size // 4
        canvas.ellipse(left + inset, top + inset, size - 2 * inset, size - 2 * inset, colour)
    elif mark == "cross":
        bar = size // 3
        canvas.rect(left, cy - bar // 2, size, bar, "white")
        canvas.rect(cx - bar // 2, top, bar, size, "white")
    elif mark == "triangle":
        canvas.triangle(left, top, size, size, "white")
    elif mark == "bars":
        for index in range(3):
            canvas.rect(left + index * 2 * unit, top, unit, size, "white")
    else:
        raise ValueError(f"unknown mark {mark!r}")


def draw_piece(
    *,
    form,
    colour,
    mark,
    cover=None,
    condition="reference",
    dx=0,
    dy=0,
    seed=0,
    piece=True,
):
    """One game piece on a plain background, as an invented stand-in for a photograph of it.

    ``form`` is token, tile, figurine or card, ``colour`` a palette colour and ``mark`` one of
    dot, ring, cross, triangle or bars, drawn in white on the piece. ``cover`` ("mark" or "edge")
    lays a grey marker over the mark or over one side of the piece, away from the mark.
    ``condition`` is "reference" or "table" (plain background, even light), "dim" (a shadow),
    "noisy" (sensor noise and a soft blur), "far" (70 percent of the size) or "board" (a checked
    game board behind the piece). ``dx`` and ``dy`` shift the piece in the frame; ``piece=False``
    leaves it out. Every length is an integer, so the pixels are the same on every Python."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    if form not in helpers.FORMS:
        raise ValueError(f"unknown form {form!r}")
    percent = 70 if condition == "far" else 100
    canvas = si.Canvas(WIDTH, HEIGHT, "paper", seed=seed)
    if condition == "board":
        for row in range(0, HEIGHT, SQUARE):
            for column in range(0, WIDTH, SQUARE):
                if (row // SQUARE + column // SQUARE) % 2:
                    canvas.rect(column, row, SQUARE, SQUARE, "light")
                else:
                    canvas.rect(column, row, SQUARE, SQUARE, "grey")
    if piece:
        centre = WIDTH // 2 + dx
        base = (270 if condition == "far" else 300) + dy
        size = 40 * percent // 100  # the mark
        shadow = "mid" if condition == "board" else "grey"
        if form == "token":
            diameter = 130 * percent // 100
            half, height = diameter // 2, diameter
            canvas.ellipse(centre - half - 6, base - 8, diameter + 12, 16, shadow)
            canvas.ellipse(
                centre - half,
                base - height,
                diameter,
                height,
                colour,
                outline="ink",
                outline_width=2,
            )
            face = base - height // 2
        elif form == "tile":
            side = 124 * percent // 100
            half, height = side // 2, side
            canvas.ellipse(centre - half - 6, base - 8, side + 12, 16, shadow)
            canvas.rect(
                centre - half, base - height, side, height, colour, outline="ink", outline_width=2
            )
            face = base - height // 2
        elif form == "card":
            width, height = 100 * percent // 100, 150 * percent // 100
            half = width // 2
            canvas.ellipse(centre - half - 6, base - 8, width + 12, 16, shadow)
            canvas.rect(
                centre - half, base - height, width, height, colour, outline="ink", outline_width=2
            )
            inset = 8 * percent // 100
            canvas.rect(
                centre - half + inset,
                base - height + inset,
                width - 2 * inset,
                height - 2 * inset,
                colour,
                outline="white",
                outline_width=2,
            )
            face = base - height // 2
        else:  # figurine: a base plate, a cone of a body and a round head
            plate_w, plate_h = 110 * percent // 100, 18 * percent // 100
            body_w, body_h = 96 * percent // 100, 140 * percent // 100
            head = 56 * percent // 100
            half, height = plate_w // 2, plate_h + body_h + head * 3 // 4
            canvas.ellipse(centre - half - 6, base - 8, plate_w + 12, 16, shadow)
            canvas.rect(
                centre - half,
                base - plate_h,
                plate_w,
                plate_h,
                colour,
                outline="ink",
                outline_width=2,
            )
            body_top = base - plate_h - body_h
            canvas.triangle(centre - body_w // 2, body_top, body_w, body_h, colour)
            canvas.ellipse(
                centre - head // 2,
                body_top - head * 3 // 4,
                head,
                head,
                colour,
                outline="ink",
                outline_width=2,
            )
            face = base - plate_h - 45 * percent // 100
        _draw_mark(canvas, mark, colour, centre, face, size)
        margin = 10 * percent // 100
        if cover == "mark":
            canvas.rect(
                centre - size // 2 - margin,
                face - size // 2 - margin,
                size + 2 * margin,
                size + 2 * margin,
                "mid",
                outline="ink",
                outline_width=2,
            )
        elif cover == "edge":
            left = centre + size // 2 + margin
            canvas.rect(
                left,
                base - height - margin,
                centre + half + margin - left,
                height + margin,
                "mid",
                outline="ink",
                outline_width=2,
            )
        elif cover is not None:
            raise ValueError(f"unknown cover {cover!r}")
    if condition == "dim":
        canvas.lighting(55, gradient_percent=30)
    elif condition == "noisy":
        canvas.noise(12)
        canvas.blur(1)
    return canvas.provenance(
        "build_fixtures.py:draw_piece",
        {
            "form": form,
            "colour": colour,
            "mark": mark,
            "cover": cover,
            "condition": condition,
            "dx": dx,
            "dy": dy,
            "seed": seed,
            "piece": piece,
        },
    )


def query_path(ident):
    """Where the photograph of example ``ident`` is saved, relative to the recipe."""
    return f"assets/photo-{ident}.png"


def draw_reference(piece):
    """The reference image of category ``piece``: one piece centred, in even light."""
    return draw_piece(**piece.design(), condition="reference", seed=REFERENCE_SEED)


def draw(row):
    """The canvas of one photograph row."""
    ident, _split, _capture, design, cover, condition, seed, _answer = row
    dx, dy = jitter(seed)
    drawn = design_of(design)
    if drawn is None:
        # A frame with no piece: the same background, nothing on it. The design arguments are
        # placeholders that are never drawn.
        return draw_piece(
            form="token", colour="red", mark="dot", condition=condition, seed=seed, piece=False
        )
    return draw_piece(**drawn, cover=cover, condition=condition, dx=dx, dy=dy, seed=seed)


def describe(row):
    """What a photograph shows, for the manifest."""
    _ident, _split, _capture, design, cover, condition, seed, _answer = row
    drawn = design_of(design)
    if drawn is None:
        return (
            f"An invented empty background under {condition!r} conditions with no game piece "
            f"in it (seed {seed})."
        )
    marker = {
        None: "",
        "mark": ", a grey marker covering its mark",
        "edge": ", a grey marker covering one side of it",
    }[cover]
    return (
        f"An invented game piece, a {drawn['colour']} {drawn['form']} with a white "
        f"{drawn['mark']} mark{marker}, drawn under {condition!r} conditions (seed {seed})."
    )


def render_images(rows):
    """``(references, queries)``: each reference as ``(piece, canvas)`` and each query as
    ``(row, canvas)``, drawn once so the collision check and the writer see the same pictures."""
    references = [(piece, draw_reference(piece)) for piece in helpers.CATEGORIES]
    queries = [(row, draw(row)) for row in rows]
    return references, queries


def write_images(rows, overwrite, rendered=None):
    """Save every image under the byte policy; return the manifest entries by path.

    The six reference images come first, then the queries. Raises ``si.RegenerationMismatch``
    (and saves nothing more) for a picture that differs from the committed file, unless
    ``overwrite`` is true. ``rendered`` is :func:`render_images`'s result when the caller already
    drew the pictures (``main`` does, once, for the check as well); without it they are drawn here."""
    references, queries = rendered if rendered is not None else render_images(rows)
    if not overwrite:
        # Compare every file that already exists with the bytes it would be given, before any
        # file is created: a mismatch anywhere raises here, so "nothing else was written" holds.
        # ``canvas.write`` never changes an existing file when ``overwrite`` is false.
        for path, canvas in [(piece.reference_path, canvas) for piece, canvas in references] + [
            (query_path(row[0]), canvas) for row, canvas in queries
        ]:
            if (HERE / path).exists():
                canvas.write(HERE, path, overwrite=False)
    entries = []
    for piece, canvas in references:
        path = piece.reference_path
        status = canvas.write(HERE, path, overwrite=overwrite)
        print(f"{status}: {path}")
        description = (
            f"The reference image of the invented piece category {piece.name}: a "
            f"{piece.colour} {piece.form} with a white {piece.mark} mark, centred, in even light."
        )
        entries.append(canvas.manifest_entry(HERE, path, description))
    for row, canvas in queries:
        path = query_path(row[0])
        status = canvas.write(HERE, path, overwrite=overwrite)
        print(f"{status}: {path}")
        entries.append(canvas.manifest_entry(HERE, path, describe(row)))
    return sorted(entries, key=lambda entry: entry["path"])


def _fields(row):
    return {"capture": row[2], "image": query_path(row[0]), "condition": row[5]}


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
    _refs, queries = rendered if rendered is not None else render_images(rows)
    pictures = {}
    for row, canvas in queries:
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


def check_queries_differ_from_references(rows, rendered=None):
    """Raise ValueError if a query picture has the bytes of a reference image. That would be a
    fixture mistake (the query would be a category's own picture), so it is checked here and
    not in ``helpers.build_request``, which accepts any image a user submits. It compares the
    bytes the images would be saved with, drawn here, so ``main`` can run it before it writes
    anything. ``rendered`` is :func:`render_images`'s result, so the pictures checked are the
    ones written; without it they are drawn here."""
    refs, queries = rendered if rendered is not None else render_images(rows)
    references = {canvas.png(): piece.name for piece, canvas in refs}
    for row, canvas in queries:
        data = canvas.png()
        if data in references:
            raise ValueError(
                f"query {row[0]!r} has the bytes of the reference image of {references[data]}"
            )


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
            labels.append({"id": ident, "label": helpers.gold_label(visible_of(row[3], row[4]))})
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
    return {"piece": ChoiceAnswer.from_probabilities(probabilities, provenance)}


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
    # Reject bad authored answers before their images or replay keys can change on disk.
    provenance = Provenance.synthetic()
    for row in ROWS:
        answers_for(row, provenance)
    rendered = render_images(ROWS)
    check_queries_differ_from_references(ROWS, rendered)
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
