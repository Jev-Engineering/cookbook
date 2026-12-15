"""Write assets/, assets-manifest.json and fixtures/ for recipe 76.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # replace a regular responses.json even if recorded or invalid
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are invented potted plants drawn here with jev_cookbook.synthetic_images primitives
(docs/synthetic-images.md): no photograph, real species, brand, person or third-party picture.
Eight of them are the groups' labeled examples (helpers.GROUPS says which appearance each shows,
and each group has a compact and a tall example), and the rest are the queries. The gold label of
a query is derived from the appearance that was drawn and from what the picture shows of it
(helpers.gold_label), never typed in. The responses are synthetic and deliberately imperfect. The
replay keys come from the same ``build_request`` and ``build_questions`` the notebook uses, and
cover the bytes of every image a request carries, the labeled examples in the criteria included.
See docs/fixtures.md and docs/vision.md.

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

# How many pairs of leaves each labeled example has: a compact plant and a taller one.
EXAMPLE_PAIRS = {"compact": 2, "tall": 4}

# What was drawn for each example.
#   design    a group's name, or a dict of leaf/colour/flower for a plant no group holds, or None
#             for a pot of soil with no plant in it
#   hidden    None or "flower": a white plant label stuck in the pot covers the top of the stem,
#             where the flower is (or, on a plant with no flower, would be)
#   condition how the picture was taken: "studio" (the examples' own conditions, the pot only
#             shifted in the frame), "dim", "noisy", "far" (the plant drawn at 70 percent of its
#             size) or "sill" (a tinted wall and a windowsill under the pot)
#   pairs     how many pairs of leaves the plant has, from 2 to 4
# and what the stored answer is: (option with the most weight, its weight, the runner-up, its
# weight). Every other option has weight 1, and a probability is a weight over the total, so the
# stored answers are plain integers over an integer total.
ROWS = [
    ("v01", "validation", "P-1001", "RAGOS", None, "studio", 11, 3, ("RAGOS", 86, "RIZOX", 6)),
    ("v02", "validation", "P-1002", "RIZOX", None, "dim", 12, 2, ("RIZOX", 70, "RAGOS", 20)),
    ("v03", "validation", "P-1003", "GEBIM", None, "sill", 13, 3, ("GEBIM", 85, "ROLAN", 6)),
    ("v04", "validation", "P-1004", "ROLAN", None, "far", 14, 4, ("ROLAN", 80, "unknown", 8)),
    ("v05", "validation", "P-1005", "GEBIM", None, "noisy", 15, 2, ("GEBIM", 62, "unknown", 18)),
    ("v06", "validation", "P-1006", "ROLAN", None, "dim", 16, 3, ("ROLAN", 74, "GEBIM", 14)),
    ("v07", "validation", "P-1007", "RAGOS", None, "sill", 17, 4, ("RIZOX", 34, "RAGOS", 30)),
    ("v08", "validation", "P-1008", "RIZOX", None, "far", 18, 3, ("RIZOX", 41, "RAGOS", 38)),
    ("v09", "validation", "P-1009", "RAGOS", None, "noisy", 19, 2, ("RAGOS", 90, "RIZOX", 4)),
    (
        "v10",
        "validation",
        "P-1010",
        {"leaf": "spiky", "colour": "purple", "flower": "pink"},
        None,
        "studio",
        20,
        3,
        ("unknown", 66, "ROLAN", 14),
    ),
    (
        "v11",
        "validation",
        "P-1011",
        {"leaf": "round", "colour": "green", "flower": "none"},
        None,
        "sill",
        21,
        3,
        ("RAGOS", 58, "unknown", 24),
    ),
    (
        "v12",
        "validation",
        "P-1012",
        "RAGOS",
        "flower",
        "studio",
        22,
        3,
        ("unknown", 55, "RAGOS", 22),
    ),
    ("v13", "validation", "P-1013", "RIZOX", "flower", "sill", 23, 2, ("RIZOX", 48, "unknown", 36)),
    ("v14", "validation", "P-1014", "GEBIM", "flower", "dim", 24, 4, ("GEBIM", 66, "unknown", 22)),
    ("t01", "test", "P-2001", "RAGOS", None, "far", 31, 3, ("RAGOS", 78, "RIZOX", 10)),
    ("t02", "test", "P-2002", "RIZOX", None, "studio", 32, 4, ("RIZOX", 84, "RAGOS", 8)),
    ("t03", "test", "P-2003", "GEBIM", None, "noisy", 33, 4, ("GEBIM", 70, "ROLAN", 16)),
    ("t04", "test", "P-2004", "ROLAN", None, "dim", 34, 2, ("ROLAN", 76, "unknown", 10)),
    ("t05", "test", "P-2005", "GEBIM", None, "studio", 35, 2, ("GEBIM", 88, "ROLAN", 4)),
    ("t06", "test", "P-2006", "ROLAN", None, "far", 36, 3, ("ROLAN", 54, "GEBIM", 26)),
    ("t07", "test", "P-2007", "RAGOS", None, "dim", 37, 2, ("RAGOS", 46, "RIZOX", 40)),
    ("t08", "test", "P-2008", "RIZOX", None, "noisy", 38, 3, ("RAGOS", 72, "RIZOX", 12)),
    ("t09", "test", "P-2009", "ROLAN", None, "studio", 39, 4, ("ROLAN", 90, "GEBIM", 4)),
    (
        "t10",
        "test",
        "P-2010",
        {"leaf": "narrow", "colour": "teal", "flower": "pink"},
        None,
        "studio",
        40,
        3,
        ("unknown", 60, "ROLAN", 20),
    ),
    ("t11", "test", "P-2011", None, None, "sill", 41, 3, ("unknown", 92, "GEBIM", 2)),
    (
        "t12",
        "test",
        "P-2012",
        {"leaf": "narrow", "colour": "purple", "flower": "pink"},
        None,
        "dim",
        42,
        3,
        ("ROLAN", 52, "unknown", 32),
    ),
    ("t13", "test", "P-2013", "RAGOS", "flower", "dim", 43, 3, ("unknown", 64, "RAGOS", 14)),
    ("t14", "test", "P-2014", "RIZOX", "flower", "far", 44, 2, ("RAGOS", 36, "unknown", 32)),
    ("t15", "test", "P-2015", "ROLAN", "flower", "studio", 45, 3, ("ROLAN", 70, "unknown", 16)),
    ("t16", "test", "P-2016", "GEBIM", None, "sill", 46, 4, ("GEBIM", 82, "ROLAN", 6)),
    ("d01", "demo", "P-3001", "RIZOX", None, "dim", 50, 3, ("RIZOX", 72, "RAGOS", 12)),
]

EXAMPLE_SEED = 0

# The pot, the soil and the stem are the same for every plant: only the leaves and the flower
# tell the groups apart.
POT = si.mix("red", "amber", 45)
SOIL = si.mix("dark", "amber", 20)
STEM = si.mix("green", "ink", 40)


def jitter(seed):
    """The pot's shift in the frame, in pixels, from the picture's seed: the same seed always
    shifts it the same way. Both offsets can be 0, so this does not keep a query from being a
    labeled example's own picture: ``check_queries_differ_from_examples`` does, before anything
    is written."""
    rng = si.Rng(seed)
    return rng.between(-24, 24), rng.between(-16, 16)


def design_of(design):
    """``{leaf, colour, flower}`` of a row's ``design`` (a group name or a dict), or None."""
    if design is None:
        return None
    if isinstance(design, str):
        for group in helpers.GROUPS:
            if group.name == design:
                return group.appearance()
        raise ValueError(f"unknown group {design!r}: not in helpers.GROUPS")
    return dict(design)


def visible_of(design, hidden):
    """What a picture shows of its plant: each trait, or None for the one a label covers."""
    drawn = design_of(design)
    if drawn is None:
        return None
    return {t: None if t == hidden else drawn[t] for t in helpers.TRAITS}


def _leaf(canvas, side, x, y, leaf, colour, percent):
    """One leaf on ``side`` ("left" or "right") of the stem at ``(x, y)``."""
    sign = -1 if side == "left" else 1
    if leaf == "round":
        w, h = 40 * percent // 100, 32 * percent // 100
    elif leaf == "narrow":
        w, h = 58 * percent // 100, 12 * percent // 100
    elif leaf == "spiky":
        w, h = 52 * percent // 100, 22 * percent // 100
    else:
        raise ValueError(f"unknown leaf shape {leaf!r}")
    left = x if sign > 0 else x - w
    top = y - h // 2
    if leaf == "spiky":
        canvas.triangle(left, top, w, h, colour, direction=side)
    else:
        canvas.ellipse(left, top, w, h, colour)


def draw_plant(
    *,
    leaf,
    colour,
    flower,
    pairs=3,
    hidden=None,
    condition="reference",
    dx=0,
    dy=0,
    seed=0,
    plant=True,
):
    """One potted plant on a plain background, as an invented stand-in for a plant photograph.

    ``leaf`` is round, narrow or spiky, ``colour`` is a palette colour for the leaves, and
    ``flower`` is a palette colour for the flower or "none". ``pairs`` is the number of pairs of
    leaves, from 2 to 4. ``hidden`` ("flower") covers the top of the stem with a white plant
    label. ``condition`` is "reference" or "studio" (plain background, even light), "dim" (a
    shadow), "noisy" (sensor noise and a soft blur), "far" (70 percent of the size) or "sill" (a
    tinted wall and a windowsill under the pot). ``dx`` and ``dy`` shift the pot in the frame;
    ``plant=False`` leaves the pot holding only soil. Every length is an integer, so the pixels
    are the same on every Python."""
    if condition not in ("reference", "studio", "dim", "noisy", "far", "sill"):
        raise ValueError(f"unknown condition {condition!r}")
    if pairs not in (2, 3, 4):
        raise ValueError(f"pairs must be 2, 3 or 4, got {pairs!r}")
    percent = 70 if condition == "far" else 100
    wall = si.mix("grey", "teal", 30) if condition == "sill" else "paper"
    canvas = si.Canvas(WIDTH, HEIGHT, wall, seed=seed)
    centre = WIDTH // 2 + dx
    base = (300 if condition == "far" else 320) + dy
    pot_w, pot_h = 96 * percent // 100, 70 * percent // 100
    rim_w, rim_h = 110 * percent // 100, 16 * percent // 100
    if condition == "sill":
        canvas.rect(0, base, WIDTH, 28, "light", outline="mid", outline_width=1)
    else:
        canvas.ellipse(centre - pot_w // 2 - 6, base - 8, pot_w + 12, 16, "grey")
    pot_x, pot_y = centre - pot_w // 2, base - pot_h
    canvas.rect(pot_x, pot_y, pot_w, pot_h, POT, outline="ink", outline_width=2)
    rim_x, rim_y = centre - rim_w // 2, pot_y - rim_h
    canvas.rect(rim_x, rim_y, rim_w, rim_h, POT, outline="ink", outline_width=2)
    canvas.rect(rim_x + 4, rim_y + 3, rim_w - 8, rim_h // 2, SOIL)
    if plant:
        gap = 44 * percent // 100
        stem_bottom = rim_y + 2
        stem_top = stem_bottom - gap * pairs - 30 * percent // 100
        canvas.line(centre, stem_bottom, centre, stem_top, STEM, 4 * percent // 100 + 1)
        for index in range(pairs):
            y = stem_bottom - gap // 2 - index * gap
            # Leaves get a little smaller towards the top of the stem.
            scale = percent * (100 - 8 * index) // 100
            _leaf(canvas, "left", centre - 2, y, leaf, colour, scale)
            _leaf(canvas, "right", centre + 2, y, leaf, colour, scale)
        if flower == "none":
            # A plant with no flower ends in a small bud of its own leaf colour.
            bud = 12 * percent // 100
            canvas.ellipse(centre - bud // 2, stem_top - bud // 2, bud, bud, colour)
        else:
            petal = 14 * percent // 100
            for px, py in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                canvas.ellipse(
                    centre + px * petal - petal,
                    stem_top + py * petal - petal,
                    2 * petal,
                    2 * petal,
                    flower,
                )
            core = 10 * percent // 100
            canvas.ellipse(centre - core // 2, stem_top - core // 2, core, core, "paper")
        if hidden == "flower":
            # The label is wider and taller than the flower (or the bud), so none of its colour
            # shows: the gold label reads the flower as hidden, not as seen.
            petal = 14 * percent // 100
            label_w, label_h = 4 * petal + 12, 4 * petal + 12
            label_x, label_y = centre - label_w // 2, stem_top - label_h // 2
            canvas.line(
                label_x + label_w - 6, label_y + label_h, label_x + label_w - 6, rim_y + 4, "mid", 2
            )
            tag = canvas.rect(
                label_x, label_y, label_w, label_h, "white", outline="ink", outline_width=2
            )
            canvas.centered_text(tag, "TAG", "ink", 2 if percent == 100 else 1)
        elif hidden is not None:
            raise ValueError(f"unknown hidden trait {hidden!r}")
    if condition == "dim":
        canvas.lighting(55, gradient_percent=30)
    elif condition == "noisy":
        canvas.noise(12)
        canvas.blur(1)
    return canvas.provenance(
        "build_fixtures.py:draw_plant",
        {
            "leaf": leaf,
            "colour": colour,
            "flower": flower,
            "pairs": pairs,
            "hidden": hidden,
            "condition": condition,
            "dx": dx,
            "dy": dy,
            "seed": seed,
            "plant": plant,
        },
    )


def query_path(ident):
    """Where the query image of example ``ident`` is saved, relative to the recipe."""
    return f"assets/query-{ident}.png"


def draw_example(group, size):
    """The ``size`` labeled example of ``group``: the plant centred, in even light."""
    return draw_plant(
        **group.appearance(),
        pairs=EXAMPLE_PAIRS[size],
        condition="reference",
        seed=EXAMPLE_SEED,
    )


def draw(row):
    """The canvas of one query row."""
    ident, _split, _capture, design, hidden, condition, seed, pairs, _answer = row
    dx, dy = jitter(seed)
    drawn = design_of(design)
    if drawn is None:
        # A pot of soil with no plant: the appearance arguments are placeholders that are never
        # drawn.
        return draw_plant(
            leaf="round",
            colour="green",
            flower="none",
            pairs=pairs,
            condition=condition,
            dx=dx,
            dy=dy,
            seed=seed,
            plant=False,
        )
    return draw_plant(
        **drawn, pairs=pairs, hidden=hidden, condition=condition, dx=dx, dy=dy, seed=seed
    )


def flower_phrase(flower):
    """How a description names a plant's flower: "no flower", "a pink flower", "an amber flower"."""
    if flower == "none":
        return "no flower"
    article = "an" if flower[0] in "aeiou" else "a"
    return f"{article} {flower} flower"


def describe(row):
    """What a query picture shows, for the manifest."""
    _ident, _split, _capture, design, hidden, condition, seed, pairs, _answer = row
    drawn = design_of(design)
    if drawn is None:
        return (
            f"An invented clay pot holding only soil, with no plant in it, drawn under "
            f"{condition!r} conditions (seed {seed})."
        )
    tag = f", a white plant label covering its {hidden}" if hidden else ""
    bloom = flower_phrase(drawn["flower"])
    return (
        f"An invented potted plant with {pairs} pairs of {drawn['colour']} {drawn['leaf']} "
        f"leaves and {bloom}{tag}, drawn under {condition!r} conditions (seed {seed})."
    )


def render_images(rows):
    """``(examples, queries)``: each labeled example as ``(group, size, canvas)`` and each query
    as ``(row, canvas)``, drawn once so the collision check and the writer see the same
    pictures."""
    examples = [
        (group, size, draw_example(group, size))
        for group in helpers.GROUPS
        for size in helpers.EXAMPLE_SIZES
    ]
    queries = [(row, draw(row)) for row in rows]
    return examples, queries


def write_images(rows, overwrite, rendered=None):
    """Save every image under the byte policy; return the manifest entries by path.

    The eight labeled examples come first, then the queries. Raises ``si.RegenerationMismatch``
    (and saves nothing more) for a picture that differs from the committed file, unless
    ``overwrite`` is true. ``rendered`` is :func:`render_images`'s result when the caller already
    drew the pictures (``main`` does, once, for the check as well); without it they are drawn here."""
    examples, queries = rendered if rendered is not None else render_images(rows)
    if not overwrite:
        # Compare every file that already exists with the bytes it would be given, before any
        # file is created: a mismatch anywhere raises here, so "nothing else was written" holds.
        # ``canvas.write`` never changes an existing file when ``overwrite`` is false.
        for path, canvas in [
            (group.example_path(size), canvas) for group, size, canvas in examples
        ] + [(query_path(row[0]), canvas) for row, canvas in queries]:
            if (HERE / path).exists():
                canvas.write(HERE, path, overwrite=False)
    entries = []
    for group, size, canvas in examples:
        path = group.example_path(size)
        status = canvas.write(HERE, path, overwrite=overwrite)
        print(f"{status}: {path}")
        bloom = flower_phrase(group.flower)
        description = (
            f"The {size} labeled example of the invented appearance group {group.name}: a potted "
            f"plant with {EXAMPLE_PAIRS[size]} pairs of {group.colour} {group.leaf} leaves and "
            f"{bloom}, centred, in even light."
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


def check_queries_differ_from_examples(rows, rendered=None):
    """Raise ValueError if a query picture has the bytes of a labeled example. That would be a
    fixture mistake (the query would be a group's own example), so it is checked here and
    not in ``helpers.build_request``, which accepts any image a user submits. It compares the
    bytes the images would be saved with, drawn here, so ``main`` can run it before it writes
    anything. ``rendered`` is :func:`render_images`'s result, so the pictures checked are the
    ones written; without it they are drawn here."""
    examples, queries = rendered if rendered is not None else render_images(rows)
    known = {canvas.png(): f"{group.name} {size}" for group, size, canvas in examples}
    for row, canvas in queries:
        data = canvas.png()
        if data in known:
            raise ValueError(f"query {row[0]!r} has the bytes of the labeled example {known[data]}")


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
    return {"group": ChoiceAnswer.from_probabilities(probabilities, provenance)}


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
    check_queries_differ_from_examples(ROWS, rendered)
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
