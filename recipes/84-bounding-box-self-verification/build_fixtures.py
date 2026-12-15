"""Write assets/, assets-manifest.json and fixtures/ for recipe 84.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The pictures are drawn here with jev_cookbook.synthetic_images (docs/synthetic-images.md) by
``draw_board``: planks and discs on a plain board, no photograph, brand, person or third-party
picture. The gold Box label of each is derived from what was drawn, not typed in. The responses
are synthetic and deliberately imperfect.

The recipe's requests depend on earlier answers (the rectangle decides the first crop, and each
edge answer decides whether, and where, the next crop is cut), so this script does not list
requests by hand. It runs the notebook's own ``helpers.verify`` against a scripted stand-in for
Jev that answers from ROWS and writes down each request's replay key. On validation it checks
with both gates at 0, as the notebook does; it then chooses the gates from those answers with the
notebook's own pools and ``select_confidence_threshold`` call, and checks test and the demo with
the frozen gates. So the fixtures hold exactly the requests the notebook makes, in its order.

The scripted stand-in answers each edge question from the edge's derived gold (the gold box
against the crop Python cut), unless the row overrides that answer, which is how the wrong and
unsure answers below are written.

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
from jev_cookbook.evaluation import select_confidence_threshold

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

WIDTH, HEIGHT = helpers.IMAGE_SIZE
TARGET = "target"  # the drawn plank whose rectangle is the gold box, when the picture has it
DECOY = "decoy_1"  # the look-alike a rectangle on an absent picture is drawn around
GATE_ACCURACY = 1.0  # the notebook's target_accuracy for both gates
YES, NO = 0.94, 0.06  # an edge answer that agrees with the edge's derived gold

# (id, split, drawing seed, target plank (x, y, width, height) in pixels or None, the presence
# answer's probability of yes, what the rectangle is drawn around ("target", or "decoy" for the
# first look-alike), the rectangle's pixel offsets from it (left, top, right, bottom; a positive
# left or top, or a negative right or bottom, moves that edge inward, cutting the plank), and
# the edge answers that do not follow the derived gold, as {(check, edge): probability of yes}.
ROWS = [
    # validation: checked with both gates at 0, then the gates are chosen and frozen
    ("v01", "validation", 101, (420, 300, 340, 90), 0.95, "target", (-8, -6, 7, 6), {}),
    ("v02", "validation", 102, (300, 520, 360, 90), 0.93, "target", (150, -6, 6, 5), {}),
    ("v03", "validation", 103, (380, 200, 400, 100), 0.9, "target", (90, -5, -90, 6), {}),
    ("v04", "validation", 104, None, 0.07, "decoy", (-4, -4, 4, 4), {}),
    ("v05", "validation", 105, None, 0.7, "decoy", (-5, -5, 5, 5), {}),
    ("v06", "validation", 106, (520, 360, 240, 210), 0.92, "target", (90, 80, 6, 6), {}),
    (
        "v07",
        "validation",
        107,
        (200, 260, 340, 90),
        0.94,
        "target",
        (-6, -6, -120, 6),
        {(1, "right"): 0.3},
    ),
    ("v08", "validation", 108, (760, 180, 100, 380), 0.96, "target", (-6, -6, 6, -150), {}),
    ("v09", "validation", 109, (480, 340, 220, 200), 0.9, "target", (55, 50, -55, -50), {}),
    ("v10", "validation", 110, (300, 150, 100, 380), 0.95, "target", (-6, 150, 6, 6), {}),
    ("v11", "validation", 111, (600, 300, 260, 220), 0.93, "target", (-6, 90, -100, 6), {}),
    ("v12", "validation", 112, (300, 300, 440, 150), 0.91, "target", (100, -6, -100, -50), {}),
    # test: checked once with the frozen gates
    ("t01", "test", 201, (560, 420, 320, 90), 0.95, "target", (-6, -5, 6, 7), {}),
    ("t02", "test", 202, (260, 330, 380, 90), 0.92, "target", (-6, -6, -140, 6), {}),
    ("t03", "test", 203, (640, 150, 100, 420), 0.94, "target", (-6, 110, 6, -110), {}),
    ("t04", "test", 204, None, 0.05, "decoy", (-4, -4, 4, 4), {}),
    ("t05", "test", 205, None, 0.9, "decoy", (-5, -5, 5, 5), {}),
    ("t06", "test", 206, (420, 420, 340, 90), 0.6, "target", (-6, -6, 6, 6), {}),
    ("t07", "test", 207, (300, 260, 360, 90), 0.93, "target", (120, -6, 6, 6), {(1, "left"): 0.62}),
    (
        "t08",
        "test",
        208,
        (500, 500, 360, 90),
        0.94,
        "target",
        (140, -6, 6, 6),
        {(2, "left"): 0.97, (3, "left"): 0.97},
    ),
    ("t09", "test", 209, (300, 300, 500, 100), 0.93, "target", (200, -6, -200, 6), {}),
    ("t10", "test", 210, (360, 360, 420, 140), 0.92, "target", (150, 40, 6, -40), {}),
    (
        "t11",
        "test",
        211,
        (240, 560, 380, 90),
        0.94,
        "target",
        (-6, -6, -120, 6),
        {(1, "right"): 0.03},
    ),
    ("t12", "test", 212, (700, 240, 300, 90), 0.08, "target", (-6, -6, 6, 6), {}),
    ("t13", "test", 213, (420, 280, 260, 220), 0.94, "target", (100, -6, 6, -90), {}),
    ("t14", "test", 214, (560, 380, 260, 220), 0.92, "target", (-6, -6, -100, -90), {}),
    ("t15", "test", 215, (320, 420, 440, 150), 0.95, "target", (100, 50, -100, 6), {}),
    ("t16", "test", 216, (520, 160, 200, 420), 0.93, "target", (-6, 120, -80, -120), {}),
    # demo: the walk-through of one picture, request by request
    ("d01", "demo", 301, (340, 380, 380, 100), 0.94, "target", (-6, -6, -150, 6), {}),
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
    """One picture: a plain board of look-alikes, and the target plank when ``target`` (its
    pixel ``[x, y, width, height]``) is given. Look-alikes are blue planks with the same outline
    and green discs; their places come from ``seed`` and keep clear of the target and of each
    other, so the gold box holds only the target."""
    canvas = si.Canvas(WIDTH, HEIGHT, "paper", seed=seed)
    canvas.provenance("build_fixtures.py:draw_board", {"seed": seed, "target": target})
    rng = si.Rng(seed)
    taken = []
    if target is not None:
        x, y, w, h = target
        canvas.rect(x, y, w, h, "green", outline="ink", outline_width=4, name=TARGET)
        taken.append((x, y, x + w, y + h))
    for index in range(10):
        plank = index % 2 == 0
        for _attempt in range(400):
            if plank:
                long, short = rng.between(90, 150), rng.between(36, 50)
                w, h = (long, short) if rng.below(2) else (short, long)
            else:
                w = h = rng.between(40, 70)
            x, y = rng.between(20, WIDTH - w - 20), rng.between(20, HEIGHT - h - 20)
            box = (x, y, x + w, y + h)
            if _free(box, taken, 40):
                break
        else:
            raise ValueError(f"no room for look-alike {index} on seed {seed}")
        taken.append(box)
        name = f"decoy_{index + 1}"
        if plank:
            canvas.rect(x, y, w, h, "blue", outline="ink", outline_width=4, name=name)
        else:
            canvas.ellipse(x, y, w, h, "green", name=name)
    return canvas


def draw(row):
    """The canvas of one row."""
    return draw_board(row[2], None if row[3] is None else list(row[3]))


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
            "An invented board of blue planks and green discs "
            f"{shown} a green plank with a dark outline (seed {row[2]})."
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


def gold_label(canvas):
    """The gold Box label, derived from what was drawn."""
    drawn = canvas.objects.get(TARGET)
    return drawn.label() if drawn else si.absent_label()


class _ScriptedJev:
    """A stand-in for Jev with one example's answers, written down request by request.

    ``helpers.verify`` sends it exactly the requests the notebook sends; it answers from the
    row and keeps each request's replay key and stored response. To answer an edge question
    from the edge's derived gold it needs the crop's bounds, so it follows the rectangle as
    Python moves it, with the helpers' own ``adjust``, and checks that the crop it was sent is
    the one ``helpers.cut_crop`` cuts around that rectangle."""

    def __init__(self, row, canvas):
        self.row = row
        self.picture = canvas.image
        self.label = gold_label(canvas)
        self.drawn = canvas.objects[TARGET if row[5] == "target" else DECOY].pixels
        self.keys = []
        self.responses = {}
        self.checks = 0
        self.box = None

    def _box(self):
        """The row's rectangle: the drawn object's pixels moved by the row's offsets."""
        left, top, right, bottom = (
            edge + offset for edge, offset in zip(self.drawn, self.row[6], strict=True)
        )
        return {
            "top": top / HEIGHT,
            "bottom": bottom / HEIGHT,
            "left": left / WIDTH,
            "right": right / WIDTH,
        }

    def _edge_answers(self, state):
        self.checks += 1
        crop = helpers.cut_crop(self.picture, self.box)
        sent, _assets = helpers.single_image_request("crop", crop.image)
        if sent != state:
            raise ValueError(f"{self.row[0]}: the crop sent is not the one the rules cut")
        gold = helpers.edge_gold(self.label, crop.bounds)
        overrides = self.row[7]
        provenance = Provenance.synthetic()
        answers = {
            f"continues_{edge}": NoulAnswer(
                overrides.get((self.checks, edge), YES if gold[edge] else NO), provenance
            )
            for edge in helpers.EDGES
        }
        self.box = helpers.adjust(self.box, helpers.continuing_edges(answers))
        return answers

    def decide(self, state, questions, *, assets=None):
        key = replay_key(state, questions, assets=assets)
        provenance = Provenance.synthetic()
        if "present" in questions:
            box = self._box()
            self.box = helpers.to_pixels(box)
            answers = {
                "present": NoulAnswer(self.row[4], provenance),
                "location": BoxAnswer(box, 0.8, provenance),
            }
        else:
            answers = self._edge_answers(state)
        result = DecisionResult(answers, "synthetic")
        self.keys.append(key)
        self.responses[key] = result.to_dict()
        return result


def simulate(rows, *, canvases=None):
    """Check every row as the notebook does; return ``(keys per row, responses per row)``."""
    if canvases is None:
        canvases = [draw(row) for row in rows]
    by_split = {}
    for index, row in enumerate(rows):
        by_split.setdefault(row[1], []).append(index)
    keys, responses = [None] * len(rows), [None] * len(rows)

    def run(indices, presence_gate, edge_gate):
        found = []
        for index in indices:
            jev = _ScriptedJev(rows[index], canvases[index])
            path = image_path(rows[index][0])
            found.append(helpers.verify(jev, path, presence_gate, edge_gate))
            keys[index], responses[index] = jev.keys, jev.responses
        return found

    validation = by_split.get("validation", [])
    searches = run(validation, 0.0, 0.0)
    labels = [gold_label(canvases[index]) for index in validation]
    presence_gate = select_confidence_threshold(
        *helpers.presence_pool(searches, labels), target_accuracy=GATE_ACCURACY
    )
    edge_gate = select_confidence_threshold(
        *helpers.edge_pool(searches, labels), target_accuracy=GATE_ACCURACY
    )
    run(by_split.get("test", []), presence_gate, edge_gate)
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
