"""Write assets/, assets-manifest.json and fixtures/ for recipe 74.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # replace a regular responses.json even if recorded or invalid
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are invented material swatches drawn here with jev_cookbook.synthetic_images primitives
(docs/synthetic-images.md): no photograph, brand, person or third-party picture. Six of them are
the collection's reference images (helpers.COLLECTION says which appearance each shows), and the
rest are the queries, stand-ins for photographs of a material sample. The gold label of a query is
derived from the appearance that was drawn and from what the condition lets the picture show of it
(helpers.visible_features and helpers.gold_label), never typed in. The responses are synthetic and
deliberately imperfect. The replay keys come from the same ``build_request`` and
``build_questions`` the notebook uses, and cover the bytes of every image a request carries, the
references in the criteria included. See docs/fixtures.md and docs/vision.md.

The named colours are turned into pixels here and only here (``COLOURS``): the question never
carries a colour as a number.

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

# The pixels of each named colour. The collection's six colours come first, then the two that
# only the no_match queries use.
COLOURS = {
    "sage": (128, 158, 118),
    "clay": (190, 112, 82),
    "slate": (92, 106, 126),
    "walnut": (112, 76, 52),
    "oat": (214, 194, 158),
    "rose": (204, 122, 146),
    "mustard": (206, 168, 58),
}

# Each lighting condition multiplies the red, green and blue channels by these percentages.
TINTS = {"warm": (112, 100, 78), "cool": (84, 96, 114)}

# What was drawn for each example.
#   design    a swatch's name, or a dict of colour/pattern/texture for a material the collection
#             does not hold, or None for a photograph with no sample in it
#   condition how the photograph was taken (helpers.CONDITIONS): "studio" (the reference's own
#             even white light and plain background, the sample only shifted in the frame),
#             "warm" or "cool" (light of another colour), "dim" (a shadow), "table" (the sample
#             lying on a table) or "soft" (out of focus, which hides the fine texture)
# and what the stored answer is: (option with the most weight, its weight, the runner-up, its
# weight). Every other option has weight 1, and a probability is a weight over the total, so the
# stored answers are plain integers over an integer total.
ROWS = [
    ("v01", "validation", "Q-1001", "KESAX", "studio", 11, ("KESAX", 86, "NABAN", 8)),
    ("v02", "validation", "Q-1002", "NABAN", "warm", 12, ("NABAN", 66, "KESAX", 22)),
    ("v03", "validation", "Q-1003", "LIPIX", "cool", 13, ("LIPIX", 84, "NOTUN", 6)),
    ("v04", "validation", "Q-1004", "NOTUN", "dim", 14, ("NOTUN", 78, "no_match", 10)),
    ("v05", "validation", "Q-1005", "RINER", "table", 15, ("RINER", 80, "PRANIS", 8)),
    ("v06", "validation", "Q-1006", "PRANIS", "warm", 16, ("PRANIS", 62, "no_match", 20)),
    ("v07", "validation", "Q-1007", "KESAX", "dim", 17, ("NABAN", 34, "KESAX", 30)),
    ("v08", "validation", "Q-1008", "NABAN", "table", 18, ("NABAN", 42, "KESAX", 36)),
    ("v09", "validation", "Q-1009", "LIPIX", "studio", 19, ("LIPIX", 90, "NOTUN", 4)),
    (
        "v10",
        "validation",
        "Q-1010",
        {"colour": "rose", "pattern": "plain", "texture": "smooth"},
        "studio",
        20,
        ("no_match", 68, "LIPIX", 14),
    ),
    (
        "v11",
        "validation",
        "Q-1011",
        {"colour": "walnut", "pattern": "plank", "texture": "fleck"},
        "cool",
        21,
        ("RINER", 56, "no_match", 26),
    ),
    ("v12", "validation", "Q-1012", "KESAX", "soft", 22, ("uncertain", 55, "KESAX", 22)),
    ("v13", "validation", "Q-1013", "NABAN", "soft", 23, ("NABAN", 46, "uncertain", 36)),
    ("v14", "validation", "Q-1014", "LIPIX", "soft", 24, ("LIPIX", 66, "NOTUN", 18)),
    ("t01", "test", "Q-2001", "KESAX", "table", 31, ("KESAX", 78, "NABAN", 10)),
    ("t02", "test", "Q-2002", "NABAN", "studio", 32, ("NABAN", 84, "KESAX", 8)),
    ("t03", "test", "Q-2003", "LIPIX", "warm", 33, ("LIPIX", 70, "no_match", 14)),
    ("t04", "test", "Q-2004", "NOTUN", "cool", 34, ("NOTUN", 76, "LIPIX", 10)),
    ("t05", "test", "Q-2005", "RINER", "dim", 35, ("RINER", 88, "PRANIS", 4)),
    ("t06", "test", "Q-2006", "PRANIS", "cool", 36, ("PRANIS", 54, "RINER", 26)),
    ("t07", "test", "Q-2007", "KESAX", "warm", 37, ("KESAX", 46, "NABAN", 40)),
    ("t08", "test", "Q-2008", "NABAN", "dim", 38, ("KESAX", 72, "NABAN", 12)),
    ("t09", "test", "Q-2009", "RINER", "studio", 39, ("RINER", 90, "PRANIS", 4)),
    (
        "t10",
        "test",
        "Q-2010",
        {"colour": "sage", "pattern": "check", "texture": "weave"},
        "studio",
        40,
        ("no_match", 60, "KESAX", 20),
    ),
    ("t11", "test", "Q-2011", None, "table", 41, ("no_match", 92, "uncertain", 2)),
    (
        "t12",
        "test",
        "Q-2012",
        {"colour": "oat", "pattern": "plank", "texture": "smooth"},
        "warm",
        42,
        ("PRANIS", 52, "no_match", 32),
    ),
    ("t13", "test", "Q-2013", "KESAX", "soft", 43, ("uncertain", 64, "KESAX", 14)),
    ("t14", "test", "Q-2014", "NABAN", "soft", 44, ("KESAX", 36, "uncertain", 32)),
    ("t15", "test", "Q-2015", "NOTUN", "soft", 45, ("NOTUN", 70, "LIPIX", 16)),
    ("t16", "test", "Q-2016", "PRANIS", "table", 46, ("PRANIS", 82, "RINER", 6)),
    ("d01", "demo", "Q-3001", "RINER", "warm", 50, ("RINER", 72, "no_match", 12)),
]

REFERENCE_SEED = 0
# The fine texture of a material is the same in every picture of it, so the flecks and the grain
# are placed from these fixed seeds, never from the picture's own seed.
FLECK_SEED, GRAIN_SEED = 7, 9


def jitter(seed):
    """The sample's shift in the frame, in pixels, from the picture's seed: the same seed always
    shifts it the same way. Both offsets can be 0, so this does not keep a query from being the
    reference's own picture: ``check_queries_differ_from_references`` does, before anything is
    written."""
    rng = si.Rng(seed)
    return rng.between(-20, 20), rng.between(-14, 14)


def design_of(design):
    """``{colour, pattern, texture}`` of a row's ``design`` (a swatch name or a dict), or None."""
    if design is None:
        return None
    if isinstance(design, str):
        for swatch in helpers.COLLECTION:
            if swatch.name == design:
                return swatch.appearance()
        raise ValueError(f"unknown swatch {design!r}: not in helpers.COLLECTION")
    return dict(design)


def shade(colour, percent):
    """``colour`` mixed toward ink by ``percent`` (a darker line of the same material)."""
    return si.mix(COLOURS[colour], "ink", percent)


def tint(canvas, percents):
    """Multiply each channel of the whole canvas by its percentage, in place: the colour of the
    light. Integer tables, so the pixels are the same on every Python."""
    table = []
    for percent in percents:
        table.extend(min(255, (value * percent + 50) // 100) for value in range(256))
    canvas.image.paste(canvas.image.point(table))


def draw_pattern(canvas, left, top, size, colour, pattern):
    """The large repeat: vertical stripes, a check, planks with seams, or nothing (plain)."""
    dark = shade(colour, 30)
    if pattern == "plain":
        return
    if pattern in ("stripe", "check"):
        for x in range(left + 14, left + size - 16, 44):
            canvas.rect(x, top, 16, size, dark)
    if pattern == "check":
        for y in range(top + 14, top + size - 16, 44):
            canvas.rect(left, y, size, 16, dark)
        return
    if pattern == "stripe":
        return
    if pattern == "plank":
        seam = shade(colour, 60)
        for row, y in enumerate(range(top, top + size, 40)):
            if y > top:
                canvas.rect(left, y - 2, size, 4, seam)
            x = left + (60 if row % 2 else 130)
            canvas.rect(x, y, 4, min(40, top + size - y), seam)
        return
    raise ValueError(f"unknown pattern {pattern!r}")


def draw_texture(canvas, left, top, size, colour, texture):
    """The fine surface detail: a one-pixel woven grid, small flecks, wood grain, or nothing."""
    if texture == "smooth":
        return
    if texture == "weave":
        # darker warp threads and lighter weft threads, so the grid averages out to the colour
        warp, weft = shade(colour, 20), si.mix(COLOURS[colour], "white", 16)
        for offset in range(2, size, 4):
            canvas.rect(left + offset, top, 1, size, warp)
        for offset in range(2, size, 4):
            canvas.rect(left, top + offset, size, 1, weft)
        return
    if texture == "fleck":
        # light and dark flecks in turn, so the flecks average out to the colour
        flecks = (si.mix(COLOURS[colour], "white", 55), shade(colour, 40))
        rng = si.Rng(FLECK_SEED)
        count = 0
        for y in range(top + 4, top + size - 6, 8):
            for x in range(left + 4, left + size - 6, 8):
                canvas.rect(x + rng.between(0, 3), y + rng.between(0, 3), 2, 2, flecks[count % 2])
                count += 1
        return
    if texture == "grain":
        line = shade(colour, 22)
        rng = si.Rng(GRAIN_SEED)
        for y in range(top + 3, top + size - 1, 5):
            x = left + rng.between(0, 20)
            while x < left + size - 4:
                length = min(rng.between(20, 70), left + size - x)
                canvas.rect(x, y, length, 1, line)
                x += length + rng.between(6, 18)
        return
    raise ValueError(f"unknown texture {texture!r}")


def draw_swatch(
    *, colour, pattern, texture, condition="reference", dx=0, dy=0, seed=0, sample=True
):
    """One material sample card on a background, as an invented stand-in for a photograph.

    ``colour`` is a name in ``COLOURS``; ``pattern`` is plain, stripe, check or plank; ``texture``
    is smooth, weave, fleck or grain. ``condition`` is "reference" or one of
    ``helpers.CONDITIONS``: "studio" (plain background, even white light), "warm" and "cool" (the
    whole picture tinted by ``TINTS``), "dim" (a shadow), "table" (a table under the card) or
    "soft" (drawn without texture, then box blurred, so only colour and the large pattern stay). ``dx``
    and ``dy`` shift the card in the frame; ``sample=False`` leaves it out. Every length is an
    integer, so the pixels are the same on every Python."""
    if condition != "reference" and condition not in helpers.CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    if colour not in COLOURS:
        raise ValueError(f"unknown colour {colour!r}")
    background = si.mix("amber", "dark", 35) if condition == "table" else "paper"
    canvas = si.Canvas(WIDTH, HEIGHT, background, seed=seed)
    if condition == "table":
        for y in range(18, HEIGHT, 46):
            canvas.rect(0, y, WIDTH, 2, si.mix("amber", "dark", 50))
    if sample:
        size = 200
        left, top = (WIDTH - size) // 2 + dx, 100 + dy
        # the hanger tab with its punched hole, then the card's shadow and the card itself
        canvas.rect(
            left + size // 2 - 34, top - 30, 68, 34, "light", outline="mid", outline_width=2
        )
        canvas.ellipse(left + size // 2 - 7, top - 22, 14, 14, background)
        canvas.rect(left + 6, top + 6, size, size, "mid")
        canvas.rect(left, top, size, size, COLOURS[colour])
        draw_pattern(canvas, left, top, size, colour, pattern)
        if condition != "soft":
            # Out of focus, no texture survives. Weave and fleck cover different amounts of the
            # stripes, so blurring a textured card would leave a contrast cue that tells the
            # close pair apart; skipping the texture makes them blur to the same pixels.
            draw_texture(canvas, left, top, size, colour, texture)
        canvas.rect(left, top, size, size, outline="ink", outline_width=2)
    if condition in TINTS:
        tint(canvas, TINTS[condition])
    elif condition == "dim":
        canvas.lighting(55, gradient_percent=30)
    elif condition == "soft":
        canvas.blur(4)
    return canvas.provenance(
        "build_fixtures.py:draw_swatch",
        {
            "colour": colour,
            "pattern": pattern,
            "texture": texture,
            "condition": condition,
            "dx": dx,
            "dy": dy,
            "seed": seed,
            "sample": sample,
        },
    )


def query_path(ident):
    """Where the query image of example ``ident`` is saved, relative to the recipe."""
    return f"assets/query-{ident}.png"


def draw_reference(swatch):
    """The collection reference image of ``swatch``: the card centred, in even white light."""
    return draw_swatch(**swatch.appearance(), condition="reference", seed=REFERENCE_SEED)


def draw(row):
    """The canvas of one query row."""
    _ident, _split, _capture, design, condition, seed, _answer = row
    dx, dy = jitter(seed)
    drawn = design_of(design)
    if drawn is None:
        # A photograph with no sample: the same background, nothing on it. The appearance
        # arguments are placeholders that are never drawn.
        return draw_swatch(
            colour="sage",
            pattern="plain",
            texture="smooth",
            condition=condition,
            seed=seed,
            sample=False,
        )
    return draw_swatch(**drawn, condition=condition, dx=dx, dy=dy, seed=seed)


def visible_of(row):
    """What a query row's picture shows of its material (helpers.visible_features)."""
    return helpers.visible_features(design_of(row[3]), row[4])


def describe(row):
    """What a query picture shows, for the manifest."""
    _ident, _split, _capture, design, condition, seed, _answer = row
    drawn = design_of(design)
    if drawn is None:
        return (
            f"An invented empty background under {condition!r} conditions "
            f"with no material sample in it (seed {seed})."
        )
    return (
        f"An invented material sample card, {drawn['colour']} with a {drawn['pattern']} pattern "
        f"and a {drawn['texture']} texture, drawn under {condition!r} conditions (seed {seed})."
    )


def render_images(rows):
    """``(references, queries)``: each reference as ``(swatch, canvas)`` and each query as
    ``(row, canvas)``, drawn once so the collision check and the writer see the same pictures."""
    references = [(swatch, draw_reference(swatch)) for swatch in helpers.COLLECTION]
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
        for path, canvas in [(swatch.reference_path, canvas) for swatch, canvas in references] + [
            (query_path(row[0]), canvas) for row, canvas in queries
        ]:
            if (HERE / path).exists():
                canvas.write(HERE, path, overwrite=False)
    entries = []
    for swatch, canvas in references:
        path = swatch.reference_path
        status = canvas.write(HERE, path, overwrite=overwrite)
        print(f"{status}: {path}")
        description = (
            f"The reference image of the invented {swatch.material} swatch {swatch.name}: a "
            f"{swatch.colour} sample card with a {swatch.pattern} pattern and a "
            f"{swatch.texture} texture, centred, in even white light."
        )
        entries.append(canvas.manifest_entry(HERE, path, description))
    for row, canvas in queries:
        path = query_path(row[0])
        status = canvas.write(HERE, path, overwrite=overwrite)
        print(f"{status}: {path}")
        entries.append(canvas.manifest_entry(HERE, path, describe(row)))
    return sorted(entries, key=lambda entry: entry["path"])


def _fields(row):
    return {"capture": row[2], "image": query_path(row[0]), "condition": row[4]}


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
    fixture mistake (the query would be the collection's own picture), so it is checked here and
    not in ``helpers.build_request``, which accepts any image a user submits. It compares the
    bytes the images would be saved with, drawn here, so ``main`` can run it before it writes
    anything. ``rendered`` is :func:`render_images`'s result, so the pictures checked are the
    ones written; without it they are drawn here."""
    refs, queries = rendered if rendered is not None else render_images(rows)
    references = {canvas.png(): swatch.name for swatch, canvas in refs}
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
    return {"swatch": ChoiceAnswer.from_probabilities(probabilities, provenance)}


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
