"""Write assets/, assets-manifest.json and fixtures/ for recipe 81.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are inspection photographs of an invented part drawn here with
jev_cookbook.synthetic_images (docs/synthetic-images.md): a metal plate held by four screws, with
an amber connector that has four dark pins and a printed unit number. They show no real product,
brand, logo or person, and no captured photograph. ``inspection_photo`` draws the part and applies
the named defects and benign look-alike marks of ``MARKS`` to it. The gold Box label of an example
is derived from the drawn object of its target defect, never typed in. The responses are synthetic
and deliberately imperfect. The replay keys come from the same ``build_request`` and
``build_questions`` the notebook uses, and cover the images' bytes. See docs/fixtures.md and
docs/vision.md.

Each split has its own plate colours (validation a and b, test c and d, the demo e) and every
example its own unit number, so no picture's bytes are shared between the scored splits.

Images are saved under the byte policy of docs/synthetic-images.md. Their bytes are part of the
replay key of each request that carries them, so if a regenerated picture differs from the file that is already there this script
stops and writes nothing more, unless ``--overwrite-assets`` accepts the change.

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

WIDTH, HEIGHT = 480, 360  # every photograph

# The plate colour of each base, an RGB triple.
BASES = {
    "a": (150, 156, 166),
    "b": (166, 150, 140),
    "c": (140, 160, 150),
    "d": (158, 158, 146),
    "e": (146, 152, 170),
}
PINS = 4
# Four squares of bare plate between the screws and beside the connector, left and right.
PLATE_AREAS = ((316, 104, 384, 172), (316, 180, 384, 248), (96, 104, 164, 172), (96, 180, 164, 248))
# Scratches across the connector, (start, end) in pixels; each crosses it at an angle.
CONNECTOR_LINES = (
    ((178, 196), (302, 142)),
    ((180, 144), (300, 194)),
    ((184, 186), (296, 138)),
    ((178, 160), (302, 200)),
)
SEAM_Y = 170  # the connector's moulding seam: a straight, level line from edge to edge

# What can be drawn on a part: the defects an inspector asks for, other defects, and benign
# look-alike marks. Each defect is recorded under its own name, so its rectangle is the gold box.
DEFECTS = {
    "connector_scratch": "connector_scratch",  # name: the target it counts towards
    "connector_scratch_2": "connector_scratch",
    "plate_dent": "plate_dent",
    "plate_dent_2": "plate_dent",
    "broken_pin": "broken_pin",
    "plate_scratch": None,  # a scratch on the plate, outside the connector: another defect
    "missing_screw": None,  # a screw missing from the plate: another defect
}
LOOKALIKES = ("seam", "paint_dot", "pin_shadow")
MARKS = (*DEFECTS, *LOOKALIKES)

# (id, split, capture, target, marks drawn, base, seed, probability of yes for presence, for
# uniqueness, the drawn object Jev's rectangle is around, that rectangle's pixel offsets from the
# object (left, top, right, bottom), the rectangle's confidence or None for a Box answer that
# reports none). Every row carries a Box answer, absent targets included: the single request asks
# for the rectangle whether or not the target is there. Several answers are wrong on purpose.
ROWS = [
    # validation: a and b plates
    (
        "v01",
        "validation",
        "K-5101",
        "connector_scratch",
        ("connector_scratch",),
        "a",
        1,
        0.96,
        0.95,
        "connector_scratch",
        (-2, -1, 3, 2),
        0.93,
    ),
    (
        "v02",
        "validation",
        "K-5102",
        "plate_dent",
        ("plate_dent",),
        "b",
        2,
        0.93,
        0.92,
        "plate_dent",
        (3, -2, -1, 4),
        0.9,
    ),
    (
        "v03",
        "validation",
        "K-5103",
        "broken_pin",
        ("broken_pin",),
        "a",
        3,
        0.95,
        0.94,
        "broken_pin",
        (0, 0, 0, 0),
        0.91,
    ),
    (
        "v04",
        "validation",
        "K-5104",
        "connector_scratch",
        (),
        "b",
        4,
        0.04,
        0.05,
        "connector",
        (0, 0, 0, 0),
        0.6,
    ),
    (
        "v05",
        "validation",
        "K-5105",
        "plate_dent",
        ("paint_dot",),
        "a",
        5,
        0.12,
        0.1,
        "paint_dot",
        (0, 0, 0, 0),
        0.88,
    ),
    (
        "v06",
        "validation",
        "K-5106",
        "connector_scratch",
        ("seam",),
        "b",
        6,
        0.62,
        0.6,
        "seam",
        (0, -3, 0, 3),
        0.85,
    ),
    (
        "v07",
        "validation",
        "K-5107",
        "connector_scratch",
        ("connector_scratch", "plate_dent"),
        "a",
        7,
        0.94,
        0.9,
        "connector_scratch",
        (1, 2, -2, -1),
        0.9,
    ),
    (
        "v08",
        "validation",
        "K-5108",
        "plate_dent",
        ("plate_dent", "connector_scratch"),
        "b",
        8,
        0.9,
        0.88,
        "connector_scratch",
        (0, 0, 0, 0),
        0.7,
    ),
    (
        "v09",
        "validation",
        "K-5109",
        "broken_pin",
        ("missing_screw",),
        "a",
        9,
        0.08,
        0.07,
        "missing_screw",
        (0, 0, 0, 0),
        0.8,
    ),
    (
        "v10",
        "validation",
        "K-5110",
        "broken_pin",
        ("pin_shadow",),
        "b",
        10,
        0.3,
        0.2,
        "pin_shadow",
        (0, 0, 0, 0),
        0.75,
    ),
    (
        "v11",
        "validation",
        "K-5111",
        "plate_dent",
        ("plate_dent", "plate_dent_2"),
        "a",
        11,
        0.95,
        0.2,
        "plate_dent",
        (0, 0, 0, 0),
        0.9,
    ),
    (
        "v12",
        "validation",
        "K-5112",
        "connector_scratch",
        ("connector_scratch",),
        "b",
        12,
        0.9,
        0.9,
        "connector_scratch",
        (0, 0, 0, 0),
        None,
    ),
    (
        "v13",
        "validation",
        "K-5113",
        "broken_pin",
        ("broken_pin", "plate_scratch"),
        "a",
        13,
        0.93,
        0.9,
        "broken_pin",
        (-1, 1, 1, -1),
        0.95,
    ),
    (
        "v14",
        "validation",
        "K-5114",
        "plate_dent",
        ("plate_scratch",),
        "b",
        14,
        0.1,
        0.1,
        "plate_scratch",
        (0, 0, 0, 0),
        0.7,
    ),
    # test: c and d plates
    (
        "t01",
        "test",
        "K-5201",
        "connector_scratch",
        ("connector_scratch",),
        "c",
        21,
        0.97,
        0.95,
        "connector_scratch",
        (2, 1, -2, 1),
        0.95,
    ),
    (
        "t02",
        "test",
        "K-5202",
        "plate_dent",
        ("plate_dent",),
        "d",
        22,
        0.94,
        0.93,
        "plate_dent",
        (-3, 2, 2, -2),
        0.92,
    ),
    (
        "t03",
        "test",
        "K-5203",
        "broken_pin",
        ("broken_pin",),
        "c",
        23,
        0.9,
        0.9,
        "broken_pin",
        (0, 0, 0, 0),
        0.93,
    ),
    ("t04", "test", "K-5204", "plate_dent", (), "d", 24, 0.03, 0.04, "part", (0, 0, 0, 0), 0.7),
    (
        "t05",
        "test",
        "K-5205",
        "connector_scratch",
        ("seam",),
        "c",
        25,
        0.91,
        0.9,
        "seam",
        (0, -2, 0, 2),
        0.94,
    ),
    (
        "t06",
        "test",
        "K-5206",
        "plate_dent",
        ("paint_dot",),
        "d",
        26,
        0.55,
        0.5,
        "paint_dot",
        (0, 0, 0, 0),
        0.9,
    ),
    (
        "t07",
        "test",
        "K-5207",
        "broken_pin",
        ("pin_shadow",),
        "c",
        27,
        0.06,
        0.05,
        "pin_shadow",
        (0, 0, 0, 0),
        0.8,
    ),
    (
        "t08",
        "test",
        "K-5208",
        "connector_scratch",
        ("connector_scratch", "plate_scratch"),
        "d",
        28,
        0.92,
        0.9,
        "plate_scratch",
        (0, 0, 0, 0),
        0.93,
    ),
    (
        "t09",
        "test",
        "K-5209",
        "plate_dent",
        ("plate_dent", "broken_pin"),
        "c",
        29,
        0.9,
        0.88,
        "plate_dent",
        (2, 2, -1, -3),
        0.91,
    ),
    (
        "t10",
        "test",
        "K-5210",
        "connector_scratch",
        ("connector_scratch", "connector_scratch_2"),
        "d",
        30,
        0.95,
        0.15,
        "connector_scratch",
        (0, 0, 0, 0),
        0.9,
    ),
    (
        "t11",
        "test",
        "K-5211",
        "broken_pin",
        ("missing_screw",),
        "c",
        31,
        0.1,
        0.1,
        "missing_screw",
        (0, 0, 0, 0),
        0.85,
    ),
    (
        "t12",
        "test",
        "K-5212",
        "plate_dent",
        ("plate_dent",),
        "d",
        32,
        0.88,
        0.9,
        "plate_dent",
        (0, 0, 0, 0),
        0.6,
    ),
    (
        "t13",
        "test",
        "K-5213",
        "broken_pin",
        ("broken_pin",),
        "c",
        33,
        0.2,
        0.2,
        "broken_pin",
        (0, 0, 0, 0),
        0.9,
    ),
    (
        "t14",
        "test",
        "K-5214",
        "connector_scratch",
        ("plate_dent",),
        "d",
        34,
        0.07,
        0.06,
        "plate_dent",
        (0, 0, 0, 0),
        0.75,
    ),
    # demo: one located target and one suppressed rectangle
    (
        "d01",
        "demo",
        "K-5301",
        "connector_scratch",
        ("connector_scratch", "plate_dent"),
        "e",
        41,
        0.95,
        0.93,
        "connector_scratch",
        (-1, 2, 2, -1),
        0.94,
    ),
    (
        "d02",
        "demo",
        "K-5302",
        "plate_dent",
        ("paint_dot",),
        "e",
        42,
        0.08,
        0.06,
        "paint_dot",
        (0, 0, 0, 0),
        0.9,
    ),
]


def inspection_photo(*, base, unit, marks=(), seed=0):
    """One 480x360 photograph of an invented part from ``base`` with ``marks`` drawn on it.

    ``base`` is a key of ``BASES``; ``unit`` is printed on the plate; ``marks`` names entries of
    ``MARKS``; ``seed`` picks where each mark lands and seeds the canvas's own random stream,
    which places a dent inside its area. Every length is an integer, so the pixels are the same on
    every Python. A mark this scene does not know raises before anything is drawn.
    """
    unknown = sorted(set(marks) - set(MARKS))
    if unknown:
        raise ValueError(f"inspection_photo does not draw {unknown}")
    c = si.Canvas(WIDTH, HEIGHT, "grey", seed=seed)
    plate = BASES[base]
    c.rect(90, 50, 300, 250, plate, outline="dark", outline_width=3, name="part")
    for key, (sx, sy) in {
        "tl": (110, 70),
        "tr": (346, 70),
        "bl": (110, 256),
        "br": (346, 256),
    }.items():
        c.ellipse(sx, sy, 24, 24, "mid", outline="ink", name=f"screw_{key}")
        c.line(sx + 5, sy + 12, sx + 18, sy + 12, "ink", 2)
    c.rect(170, 130, 140, 80, "amber", outline="ink", outline_width=2, name="connector")
    for pin in range(PINS):
        c.rect(186 + pin * 30, 146, 14, 48, "ink", name=f"pin_{pin}")
    c.text(190, 226, f"UNIT {unit}", "ink", 2, name="serial")
    if "seam" in marks:
        seam = si.mix("amber", "white", 45)
        c.line(173, SEAM_Y, 306, SEAM_Y, seam, 2, name="seam")
    if "pin_shadow" in marks:
        x = 186 + ((seed + 1) % PINS) * 30
        c.lighting(58, region=(x - 5, 140, x + 19, 200), name="pin_shadow")
    if "broken_pin" in marks:
        c.missing_part(f"pin_{seed % PINS}", "amber", name="broken_pin")
    if "connector_scratch" in marks:
        start, end = CONNECTOR_LINES[seed % len(CONNECTOR_LINES)]
        c.scratch(
            "connector", colour="white", width=2, start=start, end=end, name="connector_scratch"
        )
    if "connector_scratch_2" in marks:
        start, end = CONNECTOR_LINES[(seed + 1) % len(CONNECTOR_LINES)]
        c.scratch(
            "connector", colour="white", width=2, start=start, end=end, name="connector_scratch_2"
        )
    if "plate_scratch" in marks:
        c.scratch(
            "part", colour="white", width=2, start=(102, 112), end=(158, 244), name="plate_scratch"
        )
    if "plate_dent" in marks:
        c.dent(PLATE_AREAS[seed % 4], depth_percent=45, size_percent=75, name="plate_dent")
    if "plate_dent_2" in marks:
        c.dent(PLATE_AREAS[(seed + 2) % 4], depth_percent=45, size_percent=75, name="plate_dent_2")
    if "paint_dot" in marks:
        left, top, _right, _bottom = PLATE_AREAS[(seed + 1) % 4]
        c.ellipse(left + 12, top + 12, 44, 44, si.mix(plate, "ink", 22), name="paint_dot")
    if "missing_screw" in marks:
        c.missing_part("screw_br", plate, name="missing_screw")
    parameters = {"base": base, "unit": unit, "marks": list(marks), "seed": seed}
    return c.provenance("build_fixtures.py:inspection_photo", parameters)


def image_path(ident):
    """Where the image of example ``ident`` is saved, relative to the recipe."""
    return f"assets/part-{ident}.png"


def draw(row):
    """The canvas of one row."""
    _ident, _split, capture, _target, marks, base, seed, *_answer = row
    return inspection_photo(base=base, unit=capture.removeprefix("K-"), marks=marks, seed=seed)


def describe(row):
    """One honest sentence for the manifest: a drawing, what is drawn on it."""
    marks = ", ".join(m.replace("_", " ") for m in row[4]) or "no marks"
    return f"A drawn inspection photograph of an invented part, plate {row[5]}, with {marks}."


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    A validation error or ``si.RegenerationMismatch`` leaves all destination PNGs unchanged.
    Installation is atomic per file, not a rollback transaction for later I/O failures."""
    images = []
    for row in rows:
        images.append((draw(row), image_path(row[0]), describe(row)))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
        if canvases is not None:
            canvases.append(canvas)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def _fields(row):
    return {"capture": row[2], "image": image_path(row[0]), "target": row[3]}


def gold_label(row, canvas):
    """The gold label, read from what was drawn: the Box label of the first drawn instance of the
    target (``absent_label`` when none was drawn), whether exactly one instance was drawn, and the
    marks on the part."""
    target, marks = row[3], row[4]
    instances = [name for name in marks if DEFECTS.get(name) == target]
    drawn = canvas.objects.get(instances[0]) if instances else None
    return {
        "target": drawn.label() if drawn else si.absent_label(),
        "unique": len(instances) == 1,
        "marks": list(marks),
    }


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. A gold Box label is derived from what was drawn."""
    inputs, labels = [], []
    for index, row in enumerate(rows):
        ident, split = row[0], row[1]
        fields = _fields(row)
        state, assets = helpers.build_request(fields)
        key = replay_key(state, helpers.build_questions(fields["target"]), assets=assets)
        if keys is not None:
            keys.append(key)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            canvas = draw(row) if canvases is None else canvases[index]
            labels.append({"id": ident, "label": gold_label(row, canvas)})
    return inputs, labels


def answers_for(row, provenance: Provenance, *, canvas=None):
    """{question name: answer} for one row: the two probabilities and a rectangle around the
    object ``row`` names, moved by its offsets (the rectangle a model returns even when the
    target is absent)."""
    *_drawing, p_present, p_unique, shown, offsets, confidence = row
    if canvas is None:
        canvas = draw(row)
    width, height = canvas.size
    left, top, right, bottom = (
        edge + offset for edge, offset in zip(canvas.objects[shown].pixels, offsets, strict=True)
    )
    box = {
        "top": top / height,
        "bottom": bottom / height,
        "left": left / width,
        "right": right / width,
    }
    return {
        "present": NoulAnswer(p_present, provenance),
        "unique": NoulAnswer(p_unique, provenance),
        "defect_box": BoxAnswer(box, confidence, provenance),
    }


def build_responses(rows, *, canvases=None, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    responses = {}
    for index, row in enumerate(rows):
        if keys is None:
            fields = _fields(row)
            state, assets = helpers.build_request(fields)
            key = replay_key(state, helpers.build_questions(fields["target"]), assets=assets)
        else:
            key = keys[index]
        if canvases is None:
            answers = answers_for(row, Provenance.synthetic())
        else:
            answers = answers_for(row, Provenance.synthetic(), canvas=canvases[index])
        responses[key] = DecisionResult(answers, "synthetic").to_dict()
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
        raise SystemExit("add examples to ROWS in build_fixtures.py")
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
