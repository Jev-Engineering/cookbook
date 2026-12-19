"""Write assets/, assets-manifest.json and fixtures/ for recipe 83.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The pictures are drawn here with jev_cookbook.synthetic_images (docs/synthetic-images.md) by
``draw_board``: shapes on a plain board, no photograph, brand, person or third-party picture. The
gold Box label of each is derived from what was drawn, not typed in. The responses are synthetic
and deliberately imperfect.

The recipe's requests depend on earlier answers (the tile answer decides whether a tile is sent,
and which), so this script does not list requests by hand. It runs the notebook's own
``helpers.search`` against a scripted stand-in for Jev that answers from ROWS and writes down each
request's replay key. On validation it searches with both gates at 0, as the notebook does; it
then chooses the gates from those answers with the notebook's own pools and
``select_confidence_threshold`` call, and searches test and the demo with the frozen gates. So the
fixtures hold exactly the requests the notebook makes, in its order.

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
import math
from pathlib import Path

from jev_cookbook import (
    BoxAnswer,
    ChoiceAnswer,
    DecisionResult,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

WIDTH, HEIGHT = helpers.IMAGE_SIZE
TARGET = "target"  # the drawn object whose rectangle is the gold box, when the picture has it
DECOY_SHAPES = (  # look-alikes: (kind, colour, direction)
    ("triangle", "red", "down"),
    ("triangle", "blue", "up"),
    ("rect", "red", None),
    ("ellipse", "red", None),
)
GATE_ACCURACY = 1.0  # the notebook's target_accuracy for both gates

# (id, split, drawing seed, target (x, y, width, height) in pixels or None, the tile answer's
# probabilities (the rest is shared evenly by the other options), what the two rectangles are
# drawn around ("target", or "decoy" for the first look-alike wholly inside the chosen tile),
# the coarse rectangle's pixel offsets (left, top, right, bottom), the final rectangle's pixel
# offsets, and the final rectangle's confidence or None for an answer that reports none).
# Offsets are in full-picture pixels; the confidence of a coarse rectangle is not used by any rule.
ROWS = [
    # validation: searched with both gates at 0, then the gates are chosen and frozen
    (
        "v01",
        "validation",
        101,
        (200, 150, 36, 32),
        {"tile_1": 0.95},
        "target",
        (-3, -2, 4, 3),
        (1, 0, -1, 1),
        0.91,
    ),
    (
        "v02",
        "validation",
        102,
        (590, 300, 36, 32),
        {"tile_2": 0.5, "tile_1": 0.42},
        "target",
        (-2, -3, 3, 2),
        (0, 1, 1, 0),
        0.88,
    ),
    ("v03", "validation", 103, None, {"no_match": 0.9}, None, None, None, None),
    ("v04", "validation", 104, None, {"tile_3": 0.6}, "decoy", (-2, -2, 2, 2), (0, 0, 0, 0), 0.7),
    (
        "v05",
        "validation",
        105,
        (548, 180, 16, 14),
        {"tile_1": 0.8},
        "target",
        (-2, -2, 2, 2),
        (8, 6, 10, 8),
        0.6,
    ),
    ("v06", "validation", 106, (900, 650, 36, 32), {"uncertain": 0.55}, None, None, None, None),
    (
        "v07",
        "validation",
        107,
        (300, 700, 36, 32),
        {"tile_3": 0.7},
        "target",
        (-4, -3, 2, 4),
        (-1, 1, 0, -1),
        0.93,
    ),
    ("v08", "validation", 108, (1000, 200, 36, 32), {"no_match": 0.62}, None, None, None, None),
    # test: searched once with the frozen gates
    (
        "t01",
        "test",
        201,
        (150, 550, 36, 32),
        {"tile_3": 0.93},
        "target",
        (-3, -3, 3, 3),
        (0, -1, 1, 0),
        0.95,
    ),
    (
        "t02",
        "test",
        202,
        (628, 250, 30, 28),
        {"tile_1": 0.78},
        "target",
        (-2, -2, 0, 2),
        None,
        None,
    ),
    ("t03", "test", 203, None, {"no_match": 0.92}, None, None, None, None),
    ("t04", "test", 204, None, {"tile_2": 0.8}, "decoy", (-3, -2, 2, 3), (0, 1, 0, -1), 0.9),
    (
        "t05",
        "test",
        205,
        (470, 452, 16, 14),
        {"tile_1": 0.85},
        "target",
        (-2, -2, 2, 2),
        (1, 1, 2, 1),
        0.7,
    ),
    ("t06", "test", 206, (900, 150, 36, 32), {"uncertain": 0.6}, None, None, None, None),
    ("t07", "test", 207, (800, 700, 36, 32), {"no_match": 0.75}, None, None, None, None),
    (
        "t08",
        "test",
        208,
        (350, 250, 36, 32),
        {"tile_1": 0.9},
        "target",
        (-2, -2, 2, 2),
        (10, 6, 10, 6),
        0.9,
    ),
    (
        "t09",
        "test",
        209,
        (600, 430, 36, 32),
        {"tile_4": 0.7, "tile_3": 0.2},
        "target",
        (-3, -2, 3, 2),
        (1, 0, 0, 1),
        0.92,
    ),
    ("t10", "test", 210, None, {"no_match": 0.55}, None, None, None, None),
    # demo: the walk-through of one search, request by request
    (
        "d01",
        "demo",
        301,
        (700, 600, 24, 22),
        {"tile_4": 0.9},
        "target",
        (-3, -3, 3, 3),
        (1, 0, 0, 1),
        0.93,
    ),
]


def image_path(ident):
    """Where the picture of example ``ident`` is saved, relative to the recipe."""
    return f"assets/board-{ident}.png"


def _free(box, taken, margin):
    """Is the pixel box (left, top, right, bottom) clear of every box in ``taken`` by ``margin``?"""
    left, top, right, bottom = box
    return all(
        right + margin <= x0 or x1 + margin <= left or bottom + margin <= y0 or y1 + margin <= top
        for x0, y0, x1, y1 in taken
    )


def draw_board(seed, target):
    """One picture: a plain board of look-alike shapes, and the target when ``target`` (its
    pixel ``[x, y, width, height]``) is given. The look-alikes' places come from ``seed`` and
    keep clear of the target and of each other, so the gold box holds only the target."""
    canvas = si.Canvas(WIDTH, HEIGHT, "paper", seed=seed)
    canvas.provenance("build_fixtures.py:draw_board", {"seed": seed, "target": target})
    rng = si.Rng(seed)
    taken = []
    if target is not None:
        x, y, w, h = target
        canvas.triangle(x, y, w, h, "red", direction="up", name=TARGET)
        taken.append((x, y, x + w, y + h))
    for index in range(12):
        kind, colour, direction = DECOY_SHAPES[index % len(DECOY_SHAPES)]
        for _attempt in range(200):
            size = rng.between(26, 40)
            x, y = rng.between(20, WIDTH - size - 20), rng.between(20, HEIGHT - size - 20)
            box = (x, y, x + size, y + size)
            if _free(box, taken, 30):
                break
        else:
            raise ValueError(f"no room for look-alike {index} on seed {seed}")
        taken.append(box)
        name = f"decoy_{index + 1}"
        if kind == "triangle":
            canvas.triangle(x, y, size, size, colour, direction=direction, name=name)
        elif kind == "rect":
            canvas.rect(x, y, size, size, colour, name=name)
        else:
            canvas.ellipse(x, y, size, size, colour, name=name)
    return canvas


def draw(row):
    """The canvas of one row."""
    _ident, _split, seed, target, *_answers = row
    return draw_board(seed, None if target is None else list(target))


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    A validation error or ``si.RegenerationMismatch`` leaves all destination PNGs unchanged.
    Installation is atomic per file, not a rollback transaction for later I/O failures."""
    images = []
    for row in rows:
        path = image_path(row[0])
        canvas = draw(row)
        shown = "with" if row[3] is not None else "without"
        description = (
            f"An invented board of look-alike shapes {shown} a small red triangle pointing up "
            f"(seed {row[2]})."
        )
        images.append((canvas, path, description))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
        if canvases is not None:
            canvases.append(canvas)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def _fields(row):
    return {"picture": f"P-{row[0].upper()}", "image": image_path(row[0])}


def _probabilities(spec):
    """Every option's probability: the named ones as given, the rest shared evenly."""
    rest = [name for name in helpers.OPTIONS if name not in spec]
    share = (1.0 - math.fsum(spec.values())) / len(rest)
    return {name: spec.get(name, share) for name in helpers.OPTIONS}


class _ScriptedJev:
    """A stand-in for Jev with one example's answers, written down request by request.

    ``helpers.search`` sends it exactly the requests the notebook sends; it answers from the
    row and keeps each request's replay key and stored response."""

    def __init__(self, row, canvas):
        self.row = row
        self.canvas = canvas
        self.keys = []
        self.responses = {}
        self._chosen = None
        self._coarse = None

    def _drawn_box(self, offsets):
        """The pixel box (left, top, right, bottom) the row's rectangles are drawn around,
        moved by ``offsets``, as a normalized full-picture box."""
        shown = self.row[5]
        if shown == TARGET:
            pixels = self.canvas.objects[TARGET].pixels
        else:
            pixels = self._decoy_in(self._chosen)
        left, top, right, bottom = (
            edge + offset for edge, offset in zip(pixels, offsets, strict=True)
        )
        return {
            "top": top / HEIGHT,
            "bottom": bottom / HEIGHT,
            "left": left / WIDTH,
            "right": right / WIDTH,
        }

    def _decoy_in(self, tile):
        x0, y0, x1, y1 = tile.bounds
        margin = 3 * helpers.EDGE_MARGIN
        for name, drawn in sorted(self.canvas.objects.items()):
            left, top, right, bottom = drawn.pixels
            if name.startswith("decoy_") and (
                x0 + margin <= left
                and right <= x1 - margin
                and y0 + margin <= top
                and bottom <= y1 - margin
            ):
                return drawn.pixels
        raise ValueError(f"{self.row[0]}: no look-alike lies wholly inside {tile.name}")

    def decide(self, state, questions, *, assets=None):
        key = replay_key(state, questions, assets=assets)
        _ident, _split, _seed, _target, spec, _shown, coarse, fine, confidence = self.row
        provenance = Provenance.synthetic()
        (name,) = questions
        if name == "tile":
            answer = ChoiceAnswer.from_probabilities(_probabilities(spec), provenance)
            if answer.choice in helpers.TILES:
                tiles = helpers.cut_tiles(self.canvas.image)
                self._chosen = tiles[helpers.TILES.index(answer.choice)]
        elif name == "region":
            box = self._chosen.transform.to_derived(self._drawn_box(coarse))
            self._coarse = box
            answer = BoxAnswer(box, 0.8, provenance)
        else:
            closeup = helpers.cut_closeup(self._chosen, self._coarse)
            box = closeup.transform.to_derived(self._drawn_box(fine))
            answer = BoxAnswer(box, confidence, provenance)
        result = DecisionResult({name: answer}, "synthetic")
        self.keys.append(key)
        self.responses[key] = result.to_dict()
        return result


def gold_label(canvas):
    """The gold Box label, derived from what was drawn."""
    drawn = canvas.objects.get(TARGET)
    return drawn.label() if drawn else si.absent_label()


def _frozen_gate(pool):
    """The gate the notebook freezes for ``pool``: ``helpers.NO_GATE`` when the pool is empty or
    no confidence has only right answers at or above it, as in its python-rule cell."""
    try:
        return select_confidence_threshold(*pool, target_accuracy=GATE_ACCURACY)
    except ValueError:
        return helpers.NO_GATE


def simulate(rows, *, canvases=None):
    """Search every row as the notebook does; return ``(keys per row, responses per row)``."""
    if canvases is None:
        canvases = [draw(row) for row in rows]
    by_split = {}
    for index, row in enumerate(rows):
        by_split.setdefault(row[1], []).append(index)
    keys, responses = [None] * len(rows), [None] * len(rows)

    def run(indices, tile_gate, box_gate):
        found = []
        for index in indices:
            jev = _ScriptedJev(rows[index], canvases[index])
            found.append(helpers.search(jev, image_path(rows[index][0]), tile_gate, box_gate))
            keys[index], responses[index] = jev.keys, jev.responses
        return found

    validation = by_split.get("validation", [])
    searches = run(validation, 0.0, 0.0)
    labels = [gold_label(canvases[index]) for index in validation]
    tile_gate = _frozen_gate(helpers.tile_pool(searches, labels))
    box_gate = _frozen_gate(helpers.box_pool(searches, labels))
    run(by_split.get("test", []), tile_gate, box_gate)
    run(by_split.get("demo", []), 0.0, 0.0)
    return keys, responses


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. A gold Box label is derived from what was drawn."""
    if canvases is None:
        canvases = [draw(row) for row in rows]
    row_keys, _responses = simulate(rows, canvases=canvases)
    inputs, labels = [], []
    for index, row in enumerate(rows):
        ident, split = row[0], row[1]
        if keys is not None:
            keys.append(row_keys[index])
        inputs.append(
            {"id": ident, "split": split, "fields": _fields(row), "replay_keys": row_keys[index]}
        )
        if split != "demo":
            labels.append({"id": ident, "label": gold_label(canvases[index])})
    return inputs, labels


def build_responses(rows, *, canvases=None, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    row_keys, row_responses = simulate(rows, canvases=canvases)
    if keys is not None and keys != row_keys:
        raise ValueError("the requests changed between writing inputs and responses")
    responses = {}
    for stored in row_responses:
        for key, value in stored.items():
            if key in responses:
                raise ValueError("two requests share one replay key; no example is decided twice")
            responses[key] = value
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
    # Retain only this run's canvases and keys; independent helper calls recompute them.
    canvases = []
    try:
        entries = write_images(ROWS, args.overwrite_assets, canvases=canvases)
    except si.RegenerationMismatch as error:
        raise SystemExit(
            f"refused: {error}\nnothing else was written; to accept the redrawn picture, run "
            "python build_fixtures.py --overwrite-assets (if fixtures/responses.json holds a "
            "recorded response, that is refused too unless you pass --force as well: "
            "python build_fixtures.py --overwrite-assets --force)"
        ) from None
    # Later steps index canvases[index] by row, so write_images must add one per row, in order.
    assert len(canvases) == len(ROWS), "write_images must add exactly one canvas per row, in order"
    manifest = {"schema": 1, "assets": entries}
    (HERE / "assets-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    keys = []
    inputs, labels = build_inputs_and_labels(ROWS, canvases=canvases, keys=keys)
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
    responses = build_responses(ROWS, canvases=canvases, keys=keys)
    # dump_responses is the serialization the recorder writes with (top-level keys sorted, each
    # response keeping the field order DecisionResult.to_dict() emits), so a recording's diff
    # stays limited to the values that actually changed.
    responses_file.write_text(dump_responses(responses), encoding="utf-8", newline="\n")
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(responses)} responses")


if __name__ == "__main__":
    main()
