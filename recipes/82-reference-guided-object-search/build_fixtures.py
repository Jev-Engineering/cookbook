"""Write assets/, assets-manifest.json and fixtures/ for recipe 82.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are drawn here with jev_cookbook.synthetic_images (docs/synthetic-images.md): invented
products on an invented shelf, no photograph, brand, logo, person or third-party picture. Each
scene's gold Box label is derived from what was drawn, not typed in: the rectangle of the target
product's visible part, or ``present: false`` when it is not on the shelf. The responses are
synthetic and deliberately imperfect. The replay keys come from the same ``build_request`` and
``build_questions`` the notebook uses, and cover the images' bytes. See docs/fixtures.md and
docs/vision.md.

The hard cases are drawn on purpose: the target absent from the shelf, a
look-alike that differs from the target in one feature (alone, or beside the target), and the
target partly hidden behind a crate in front of it. A target placed twice is the case the
description cannot resolve, so its gold outcome is a review.

Images are saved under the byte policy of docs/synthetic-images.md. Their bytes are part of the
replay key of each request that carries them, so if a regenerated picture differs from the file
that is already there this script stops and writes nothing more, unless ``--overwrite-assets``
accepts the change.

Generating inputs and labels is kept separate from generating responses, on purpose: once
responses.json holds even one recorded answer (provenance "recorded", captured from a real Jev
call), running this script again must not silently replace it with a synthetic probability.
inputs.jsonl and labels.jsonl are always rewritten from ROWS, because neither ever holds a
model's answer; responses.json is rewritten only when it does not yet exist, holds only
synthetic answers, or --force is given. Duplicate JSON keys or missing, contradictory,
or unsupported answer provenance require --force too.
"""

import argparse
import json
from pathlib import Path

from jev_cookbook import (
    BoxAnswer,
    DecisionResult,
    NoulAnswer,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

SCENE_SIZE = (640, 400)
REFERENCE_SIZE = (320, 320)
SHELF_BOTTOMS = (196, 384)  # the top of each shelf board: items stand on it
SLOTS = 7  # items per shelf, left to right
PRODUCT_SIZE = (56, 88)
EMBLEM_TOP = 0.28  # the emblem starts this far down the box
VISIBLE = 0.62  # of an occluded box, the top share that stays visible above the crate in front
CLUTTER = {"crate": (64, 50), "can": (40, 62), "bottle": (28, 104)}
CASES = ("normal", "absent", "lookalike_only", "lookalike_pair", "occluded", "twice")

# (id, split, capture, target product, case, drawing seed, probability of yes for presence and
# for uniqueness, the drawn item Jev's rectangle is around, that rectangle's pixel offsets from
# the item (left, top, right, bottom), the rectangle's confidence or None for a Box answer that
# reports none). "target" is the target's visible part, "full" its whole extent including a
# hidden part, "lookalike" the one-feature look-alike and "decoy" another catalogue product.
ROWS = [
    (
        "v01",
        "validation",
        "C-8201",
        "RIZOX",
        "normal",
        101,
        0.96,
        0.95,
        "target",
        (1, 2, -1, -1),
        0.93,
    ),
    (
        "v02",
        "validation",
        "C-8202",
        "DALEM",
        "normal",
        102,
        0.92,
        0.90,
        "target",
        (-3, 2, 2, 1),
        0.88,
    ),
    (
        "v03",
        "validation",
        "C-8203",
        "PUBAM",
        "occluded",
        103,
        0.90,
        0.88,
        "target",
        (2, -1, -2, 4),
        0.80,
    ),
    (
        "v04",
        "validation",
        "C-8204",
        "DIZON",
        "absent",
        104,
        0.05,
        0.06,
        "decoy",
        (0, 0, 0, 0),
        0.90,
    ),
    (
        "v05",
        "validation",
        "C-8205",
        "RIZOX",
        "lookalike_only",
        105,
        0.08,
        0.10,
        "lookalike",
        (1, 0, 0, 1),
        0.92,
    ),
    (
        "v06",
        "validation",
        "C-8206",
        "DALEM",
        "lookalike_pair",
        106,
        0.93,
        0.62,
        "target",
        (0, 1, 1, 0),
        0.90,
    ),
    (
        "v07",
        "validation",
        "C-8207",
        "GEBIM",
        "normal",
        107,
        0.95,
        0.93,
        "decoy",
        (0, 0, 0, 0),
        0.70,
    ),
    (
        "v08",
        "validation",
        "C-8208",
        "PUBAM",
        "twice",
        108,
        0.94,
        0.08,
        "target",
        (0, 0, 0, 0),
        0.90,
    ),
    (
        "v09",
        "validation",
        "C-8209",
        "DIZON",
        "normal",
        109,
        0.60,
        0.90,
        "target",
        (1, 1, -1, -1),
        0.90,
    ),
    (
        "v10",
        "validation",
        "C-8210",
        "ZILIS",
        "occluded",
        110,
        0.91,
        0.90,
        "target",
        (-2, 0, 3, 6),
        0.78,
    ),
    (
        "v11",
        "validation",
        "C-8211",
        "GEBIM",
        "lookalike_only",
        111,
        0.70,
        0.80,
        "lookalike",
        (0, 0, 0, 0),
        0.90,
    ),
    ("t01", "test", "C-8221", "RIZOX", "normal", 201, 0.97, 0.95, "target", (2, 1, -1, -2), 0.94),
    ("t02", "test", "C-8222", "DALEM", "occluded", 202, 0.90, 0.90, "target", (0, -2, 2, 3), 0.85),
    ("t03", "test", "C-8223", "PUBAM", "absent", 203, 0.04, 0.05, "decoy", (0, 0, 0, 0), 0.95),
    (
        "t04",
        "test",
        "C-8224",
        "GEBIM",
        "lookalike_only",
        204,
        0.10,
        0.10,
        "lookalike",
        (1, 1, 0, 0),
        0.90,
    ),
    (
        "t05",
        "test",
        "C-8225",
        "ZILIS",
        "lookalike_pair",
        205,
        0.95,
        0.90,
        "target",
        (-1, 2, 1, 0),
        0.90,
    ),
    (
        "t06",
        "test",
        "C-8226",
        "DIZON",
        "lookalike_only",
        206,
        0.92,
        0.90,
        "lookalike",
        (0, 1, 0, 0),
        0.90,
    ),
    ("t07", "test", "C-8227", "RIZOX", "twice", 207, 0.93, 0.06, "target", (0, 0, 0, 0), 0.90),
    ("t08", "test", "C-8228", "DALEM", "normal", 208, 0.55, 0.90, "target", (0, 0, 0, 0), 0.90),
    ("t09", "test", "C-8229", "PUBAM", "normal", 209, 0.94, 0.92, "target", (1, 0, -1, 2), None),
    ("t10", "test", "C-8230", "GEBIM", "occluded", 210, 0.90, 0.88, "decoy", (0, 0, 0, 0), 0.92),
    ("t11", "test", "C-8231", "DIZON", "normal", 211, 0.96, 0.95, "target", (0, 0, 0, 0), 0.60),
    ("t12", "test", "C-8232", "ZILIS", "absent", 212, 0.03, 0.04, "decoy", (0, 0, 0, 0), 0.93),
    (
        "d01",
        "demo",
        "C-8241",
        "DALEM",
        "lookalike_pair",
        301,
        0.96,
        0.94,
        "target",
        (1, 1, -1, 0),
        0.95,
    ),
    (
        "d02",
        "demo",
        "C-8242",
        "RIZOX",
        "lookalike_only",
        302,
        0.05,
        0.06,
        "lookalike",
        (0, 0, 0, 0),
        0.93,
    ),
]


def scene_path(ident):
    """Where the scene of example ``ident`` is saved, relative to the recipe."""
    return f"assets/scene-{ident}.png"


def draw_product(canvas, x, y, w, h, product, *, name=None):
    """One box of ``product`` with its top-left at (x, y); returns the body's Drawn."""
    body = canvas.rect(x, y, w, h, product.body, outline="ink", outline_width=2, name=name)
    canvas.rect(x, y, w, round(h * 0.22), product.band, outline="ink", outline_width=2)
    side = w // 2
    ex, ey = x + (w - side) // 2, y + round(h * EMBLEM_TOP)
    if product.emblem == "disc":
        canvas.ellipse(ex, ey, side, side, "white")
    elif product.emblem == "ring":
        canvas.ellipse(ex, ey, side, side, product.body, outline="white", outline_width=side // 5)
    elif product.emblem == "triangle":
        canvas.triangle(ex, ey, side, side, "white")
    elif product.emblem == "bars":
        bar = max(1, side // 5)
        canvas.rect(ex, ey, bar, side, "white")
        canvas.rect(ex + (side - bar) // 2, ey + side // 3, bar, side - side // 3, "white")
        canvas.rect(ex + side - bar, ey + side // 2, bar, side - side // 2, "white")
    elif product.emblem == "stack":
        third = max(1, side // 3)
        canvas.rect(ex, ey, side, third, "white")
        canvas.rect(ex + side // 6, ey + (side - third) // 2, side - side // 3, third, "white")
        canvas.rect(ex, ey + side - third, side, third, "white")
    else:
        raise ValueError(f"unknown emblem {product.emblem!r}")
    return body


def draw_clutter(canvas, x, bottom, kind):
    """An unbranded shelf item of ``kind`` standing on ``bottom``; returns its width."""
    w, h = CLUTTER[kind]
    top = bottom - h
    if kind == "crate":
        canvas.rect(x, top, w, h, "mid", outline="dark", outline_width=2)
        canvas.rect(x + 2, top + h // 2, w - 4, 2, "dark")
    elif kind == "can":
        canvas.rect(x, top + 6, w, h - 6, "grey", outline="dark", outline_width=2)
        canvas.ellipse(x, top, w, 12, "light", outline="dark", outline_width=2)
    else:
        canvas.rect(x, top + 16, w, h - 16, "navy", outline="ink", outline_width=2)
        canvas.rect(x + w // 2 - 7, top, 14, 18, "pink", outline="ink", outline_width=2)
    return w


def layout(target, case, rng):
    """``[(shelf, slot, what), ...]`` for one scene: which item stands where.

    ``what`` is ``("product", name, object name or None)`` or ``("clutter", kind)``. The target,
    its look-alike, a second copy of the target and one other catalogue product (the decoy) are
    placed where the case wants them; every other slot is clutter or a product that is neither
    the target nor its look-alike.
    """
    twin = helpers.lookalike(target)
    others = [p.name for p in helpers.CATALOG if p.name not in (target, twin)]
    slots = [(shelf, slot) for shelf in range(len(SHELF_BOTTOMS)) for slot in range(SLOTS)]
    special = []
    if case != "absent" and case != "lookalike_only":
        special.append(("product", target, "target"))
    if case in ("lookalike_only", "lookalike_pair"):
        special.append(("product", twin, "lookalike"))
    if case == "twice":
        special.append(("product", target, "target_2"))
    special.append(("product", rng.choice(others), "decoy"))
    chosen = []
    for _ in special:
        while True:
            place = slots[rng.below(len(slots))]
            if place not in chosen:
                chosen.append(place)
                break
    if case == "twice":
        # Gold names the first copy in reading order (top shelf first, then left to right).
        first, second = sorted(chosen[:2])
        chosen[0], chosen[1] = first, second
    placed = dict(zip(chosen, special, strict=True))
    fillers = [("clutter", kind) for kind in CLUTTER] + [("product", name, None) for name in others]
    return [
        (shelf, slot, placed.get((shelf, slot)) or rng.choice(fillers)) for shelf, slot in slots
    ]


def draw_scene(*, target, case, seed):
    """A cluttered two-shelf scene for one example, and where its target stands."""
    if target not in helpers.TARGETS or case not in CASES:
        raise ValueError(f"unknown target {target!r} or case {case!r}")
    rng = si.Rng(seed)
    canvas = si.Canvas(*SCENE_SIZE, background="light")
    canvas.rect(0, 0, SCENE_SIZE[0], 10, "dark")
    for bottom in SHELF_BOTTOMS:
        canvas.rect(0, bottom, SCENE_SIZE[0], 10, "dark")
    items = layout(target, case, rng)
    for shelf, bottom in enumerate(SHELF_BOTTOMS):
        x = 12 + rng.between(0, 8)
        for _shelf, _slot, what in (item for item in items if item[0] == shelf):
            if what[0] == "product":
                w, h = PRODUCT_SIZE
                draw_product(canvas, x, bottom - h, w, h, helpers.PRODUCTS[what[1]], name=what[2])
            else:
                w = draw_clutter(canvas, x, bottom, what[1])
            x += w + rng.between(10, 22)
    if case == "occluded":
        hidden = canvas.objects["target"]
        crate_top = hidden.top + round(hidden.height * VISIBLE)
        crate = (hidden.left - 12, crate_top, hidden.width + 24, hidden.bottom - crate_top)
        canvas.rect(*crate, "mid", outline="dark", outline_width=2, name="front_crate")
        canvas.rect(crate[0] + 2, crate_top + crate[3] // 2, crate[2] - 4, 2, "dark")
    return canvas.provenance(
        "build_fixtures.py:draw_scene", {"target": target, "case": case, "seed": seed}
    )


def draw_reference(*, product):
    """The reference photo of one product: the product alone, large, on a plain background."""
    canvas = si.Canvas(*REFERENCE_SIZE, background="white")
    canvas.rect(0, 280, REFERENCE_SIZE[0], 40, "light")
    draw_product(canvas, 85, 40, 150, 236, helpers.PRODUCTS[product], name="product")
    return canvas.provenance("build_fixtures.py:draw_reference", {"product": product})


def visible_pixels(canvas):
    """The pixel rectangle of the target's visible part: above the front crate when there is one."""
    target = canvas.objects["target"]
    left, top, right, bottom = target.pixels
    if "front_crate" in canvas.objects:
        bottom = canvas.objects["front_crate"].top
    return (left, top, right, bottom)


def normalized(pixels, size):
    left, top, right, bottom = pixels
    width, height = size
    left, top = max(left, 0), max(top, 0)
    right, bottom = min(right, width), min(bottom, height)
    return {
        "top": top / height,
        "bottom": bottom / height,
        "left": left / width,
        "right": right / width,
    }


def gold_label(row, canvas):
    """The gold label of one scene: the Box label, whether exactly one item matches, the case."""
    case = row[4]
    if "target" in canvas.objects:
        target = {"present": True, "box": normalized(visible_pixels(canvas), canvas.size)}
    else:
        target = si.absent_label()
    return {
        "target": target,
        "unique": "target" in canvas.objects and case != "twice",
        "case": case,
    }


def describe_scene(row):
    target, case = row[3], row[4]
    product = helpers.PRODUCTS[target]
    what = {
        "normal": "is on the shelf once",
        "absent": "is not on the shelf",
        "lookalike_only": f"is not on the shelf, but {helpers.lookalike(target)} is",
        "lookalike_pair": f"is on the shelf beside {helpers.lookalike(target)}",
        "occluded": "is on the shelf, its lower part hidden behind a crate",
        "twice": "is on the shelf twice",
    }[case]
    return (
        f"An invented two-shelf scene with boxes, cans, bottles and crates; the invented product "
        f"{product.name} ({product.body} box, {product.band} band, {product.emblem} emblem) {what}."
    )


def describe_reference(name):
    product = helpers.PRODUCTS[name]
    return (
        f"The reference photo of the invented product {name}: a {product.body} box with a "
        f"{product.band} top band and a white {product.emblem} emblem, alone on a plain background."
    )


def _fields(row):
    return {
        "capture": row[2],
        "image": scene_path(row[0]),
        "reference": helpers.PRODUCTS[row[3]].reference_path,
    }


def _key(row):
    fields = _fields(row)
    state, assets = helpers.build_request(fields)
    return replay_key(state, helpers.build_questions(helpers.reference_of(fields)), assets=assets)


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    A validation error or ``si.RegenerationMismatch`` leaves all destination PNGs unchanged.
    Installation is atomic per file, not a rollback transaction for later I/O failures."""
    images = []
    for name in sorted({row[3] for row in rows}):
        product = helpers.PRODUCTS[name]
        images.append(
            (draw_reference(product=name), product.reference_path, describe_reference(name))
        )
    for row in rows:
        canvas = draw_scene(target=row[3], case=row[4], seed=row[5])
        images.append((canvas, scene_path(row[0]), describe_scene(row)))
        if canvases is not None:
            canvases[row[0]] = canvas
    written = si.write_assets(images, HERE, overwrite=overwrite)
    entries = []
    for (_canvas, path, _description), (status, entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
        if path.startswith("assets/reference-"):
            # A reference photo is the same product on every split on purpose: it is what the
            # search looks for, not an example, so it is declared as shared, never as a leak.
            entry = {**entry, "shared_across_splits": True}
        entries.append(entry)
    return sorted(entries, key=lambda entry: entry["path"])


def build_inputs_and_labels(rows, *, canvases=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. A gold label is derived from what was drawn."""
    inputs, labels = [], []
    for row in rows:
        ident, split = row[0], row[1]
        inputs.append(
            {"id": ident, "split": split, "fields": _fields(row), "replay_keys": [_key(row)]}
        )
        if split != "demo":
            canvas = (
                canvases[ident] if canvases else draw_scene(target=row[3], case=row[4], seed=row[5])
            )
            labels.append({"id": ident, "label": gold_label(row, canvas)})
    return inputs, labels


def answers_for(row, provenance, *, canvas=None):
    """{question name: answer} for one row: the two Noul probabilities and a rectangle around the
    item ``row`` names, moved by its offsets (the rectangle a model returns even when the target
    is absent)."""
    *_, p_present, p_unique, shown, offsets, confidence = row
    if canvas is None:
        canvas = draw_scene(target=row[3], case=row[4], seed=row[5])
    if shown == "target":
        pixels = visible_pixels(canvas)
    elif shown == "full":
        pixels = canvas.objects["target"].pixels
    else:
        pixels = canvas.objects[shown].pixels
    moved = tuple(edge + offset for edge, offset in zip(pixels, offsets, strict=True))
    return {
        "present": NoulAnswer(p_present, provenance),
        "unique": NoulAnswer(p_unique, provenance),
        "location": BoxAnswer(normalized(moved, canvas.size), confidence, provenance),
    }


def build_responses(rows, *, canvases=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    responses = {}
    for row in rows:
        canvas = canvases[row[0]] if canvases else None
        answers = answers_for(row, Provenance.synthetic(), canvas=canvas)
        responses[_key(row)] = DecisionResult(answers, "synthetic").to_dict()
    return responses


def _has_synthetic_provenance(entry) -> bool:
    """Prove the result and every answer synthetic without validating answer mathematics."""
    if not isinstance(entry, dict) or entry.get("model") != "synthetic":
        return False
    if entry.keys() - {"model", "usage", "answers"}:
        return False
    answers = entry.get("answers")
    if not isinstance(answers, dict) or not answers:
        return False
    for answer in answers.values():
        if not isinstance(answer, dict):
            return False
        try:
            provenance = Provenance.from_dict(answer.get("provenance"))
        except ValueError:
            return False
        if provenance.source != "synthetic":
            return False
    return True


def _is_recorded(path: Path) -> bool:
    """True when an existing response cannot be proved synthetic; refuse ambiguous JSON.

    An empty response map contains nothing to preserve. Every entry in a nonempty map
    must have a synthetic model and consistent synthetic provenance on every answer.
    """
    if not path.exists():
        return False

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    except (ValueError, OSError, UnicodeError, RecursionError):
        raise SystemExit(
            f"refusing to overwrite {path}: cannot read responses.json to check for recorded "
            "responses (pass --force to overwrite it anyway)"
        ) from None
    if not isinstance(data, dict):
        raise SystemExit(
            f"refusing to overwrite {path}: responses.json is not a JSON object, so its "
            "provenance cannot be checked (pass --force to overwrite it anyway)"
        )
    return any(not _has_synthetic_provenance(entry) for entry in data.values())


def _unresolved_keys(inputs, responses_file: Path) -> list[str]:
    """Replay keys the just-rewritten ``inputs`` ask for that ``responses_file`` does not have,
    used only to warn when a ROWS edit has desynchronised the two."""
    if not responses_file.exists():
        return []
    try:
        data = json.loads(responses_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(data, dict):
        return []
    return [key for row in inputs for key in row["replay_keys"] if key not in data]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write this recipe's assets/ and fixtures/.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite responses.json even if recorded or its provenance cannot be checked",
    )
    parser.add_argument(
        "--overwrite-assets",
        action="store_true",
        help="accept an image that differs from the committed file (its replay keys change)",
    )
    args = parser.parse_args()
    if not ROWS:
        raise SystemExit("TODO: add examples to ROWS in build_fixtures.py")
    responses_file = HERE / "fixtures" / "responses.json"
    if args.overwrite_assets and not args.force and _is_recorded(responses_file):
        # A redrawn picture changes the replay key of every request that carries it, which would
        # orphan the recorded answers kept in responses.json; refuse before any file is touched.
        raise SystemExit(
            f"refusing --overwrite-assets: {responses_file} holds a recorded response or ambiguous provenance, and a "
            "changed picture changes its replay keys (pass --force too to rewrite both); "
            "nothing was written"
        )
    # Retain only this run's canvases; independent helper calls redraw them.
    canvases = {}
    try:
        entries = write_images(ROWS, args.overwrite_assets, canvases=canvases)
    except si.RegenerationMismatch as error:
        raise SystemExit(
            f"refused: {error}\nnothing else was written; to accept the redrawn picture, run "
            "python build_fixtures.py --overwrite-assets (if fixtures/responses.json holds a "
            "recorded response, that is refused too unless you pass --force as well: "
            "python build_fixtures.py --overwrite-assets --force)"
        ) from None
    assert set(canvases) == {row[0] for row in ROWS}, "write_images must draw one canvas per row"
    manifest = {"schema": 1, "assets": entries}
    (HERE / "assets-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    inputs, labels = build_inputs_and_labels(ROWS, canvases=canvases)
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    responses_file = folder / "responses.json"
    if not args.force and _is_recorded(responses_file):
        message = (
            f"refusing to overwrite {responses_file}: it holds a recorded response or ambiguous provenance "
            "(pass --force to overwrite it anyway)"
        )
        if _unresolved_keys(inputs, responses_file):
            message += (
                "\ninputs.jsonl and labels.jsonl above were rewritten from ROWS; "
                "responses.json was not, and at least one of the keys the rewritten inputs "
                "ask for is missing from it. The three files are desynchronised until you "
                "--force a rewrite or record the missing answers."
            )
        raise SystemExit(message)
    responses = build_responses(ROWS, canvases=canvases)
    # dump_responses is the serialization the recorder writes with (top-level keys sorted, each
    # response keeping the field order DecisionResult.to_dict() emits), so a recording's diff
    # stays limited to the values that actually changed.
    responses_file.write_text(dump_responses(responses), encoding="utf-8", newline="\n")
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(responses)} responses")


if __name__ == "__main__":
    main()
