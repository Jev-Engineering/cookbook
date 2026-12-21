"""Write assets/, assets-manifest.json and fixtures/ for recipe 96.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses file holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are invented photo-like drawings of a corridor wall with a door and a sign, drawn here
by ``draw_scene`` with jev_cookbook.synthetic_images (docs/synthetic-images.md): no photograph,
brand, person or third-party picture. The sign's words are drawn in the project's own bitmap
capitals in English, Russian (Cyrillic) or Greek, from ``helpers.SIGNS``. The gold label of an
example is read from what was drawn and what the instruction means (``helpers.gold_label``),
never typed in beside the example.

Each example is answered twice, once per comparison lane (``helpers.ARMS``): responses.json for
the jev-1.14.0 lane and responses-jev-1.13.0.json for the saved jev-1.13.0 lane. Both files hold
synthetic answers written for this recipe, deliberately imperfect, with different mistakes in
each. They say nothing about either model version. The replay keys come from the same
``build_request`` and ``build_questions`` the notebook uses, cover the images' bytes, and are the
same for both lanes, because both get the identical request. See docs/fixtures.md
("Comparison recipes") and docs/vision.md.

Images are saved under the byte policy of docs/synthetic-images.md. Their bytes are part of the
replay key of each request that carries them, so if a regenerated picture differs from the file
that is already there this script stops and writes nothing more, unless ``--overwrite-assets``
accepts the change.

Generating inputs and labels is kept separate from generating responses, on purpose: once a
responses file holds even one recorded answer (provenance "recorded", captured from a real Jev
call), running this script again must not silently replace it with a synthetic probability.
inputs.jsonl and labels.jsonl are always rewritten from ROWS, because neither ever holds a
model's answer; each responses file is rewritten only when it does not yet exist, holds only
synthetic answers, or --force is given. Duplicate JSON keys or missing, contradictory, or
unsupported answer provenance require --force too.
"""

import argparse
import json
from pathlib import Path

from jev_cookbook import (
    ChoiceAnswer,
    DecisionResult,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)
QUESTIONS = helpers.build_questions()

WIDTH, HEIGHT = 640, 440
WALL, FLOOR, DOOR, COVER = (214, 206, 190), (150, 140, 128), (122, 86, 58), (225, 222, 214)
PANEL = (50, 110, 290, 170)  # x, y, width, height of the sign on the wall
TEXT_AREA = (250, 120)  # the most the sign's words may take inside the panel
LARGEST_SCALE = 6

EL, EN, RU = helpers.GREEK, helpers.ENGLISH, helpers.RUSSIAN
EXIT_LEFT, EXIT_RIGHT = helpers.EXIT_LEFT, helpers.EXIT_RIGHT
PUSH, PULL, ENTRY, NO_ENTRY = helpers.PUSH, helpers.PULL, helpers.ENTRY, helpers.NO_ENTRY

# How a drawing hides part of the sign: (side, fraction of the words covered). Each hides the
# part a reader needs, so the gold label of a covered sign is uncertain:
# - the direction line of a two-line exit sign, leaving only the word for exit;
# - the start of the Greek push or pull word, leaving the ending the two words share;
# - the first line of the Greek no-entry sign, leaving "Η ΕΙΣΟΔΟΣ" (the entrance), which on its
#   own reads like a permission: the prohibition is what was hidden.
HIDE_DIRECTION = ("bottom", 0.5)
HIDE_WORD_START = ("left", 0.6)
HIDE_PROHIBITION = ("top", 0.5)

# (id, split, capture, instruction meaning, instruction language, sign meaning, sign language,
#  how the sign is hidden or None, drawing seed, the jev-1.14.0 lane's stored probabilities,
#  the saved jev-1.13.0 lane's stored probabilities)
# Probabilities are (supports, contradicts, uncertain). Both lanes are deliberately wrong on some
# rows, and on different rows, so the comparison has something to show; neither lane is better
# by design, and the numbers say nothing about either model version.
# fmt: off
ROWS = [
    ("v01", "validation", "P-1001", EXIT_LEFT, EN, EXIT_LEFT, RU, None, 101, (0.88, 0.05, 0.07), (0.74, 0.10, 0.16)),
    ("v02", "validation", "P-1002", PUSH, RU, PUSH, EL, None, 102, (0.80, 0.08, 0.12), (0.30, 0.10, 0.60)),
    ("v03", "validation", "P-1003", ENTRY, EL, ENTRY, EN, None, 103, (0.70, 0.10, 0.20), (0.82, 0.06, 0.12)),
    ("v04", "validation", "P-1004", PULL, EN, PULL, EN, None, 104, (0.92, 0.04, 0.04), (0.90, 0.05, 0.05)),
    ("v05", "validation", "P-1005", EXIT_RIGHT, RU, EXIT_LEFT, EL, None, 105, (0.10, 0.78, 0.12), (0.12, 0.70, 0.18)),
    ("v06", "validation", "P-1006", NO_ENTRY, EN, ENTRY, RU, None, 106, (0.12, 0.66, 0.22), (0.50, 0.35, 0.15)),
    ("v07", "validation", "P-1007", PUSH, EL, PULL, RU, None, 107, (0.55, 0.30, 0.15), (0.10, 0.80, 0.10)),
    ("v08", "validation", "P-1008", EXIT_LEFT, EL, EXIT_RIGHT, RU, HIDE_DIRECTION, 108, (0.20, 0.15, 0.65), (0.62, 0.08, 0.30)),
    ("v09", "validation", "P-1009", PULL, EN, PUSH, EL, HIDE_WORD_START, 109, (0.60, 0.10, 0.30), (0.20, 0.15, 0.65)),
    ("v10", "validation", "P-1010", ENTRY, RU, EXIT_RIGHT, EN, None, 110, (0.15, 0.10, 0.75), (0.45, 0.15, 0.40)),
    ("v11", "validation", "P-1011", NO_ENTRY, EL, NO_ENTRY, RU, None, 111, (0.84, 0.06, 0.10), (0.66, 0.08, 0.26)),
    ("v12", "validation", "P-1012", EXIT_RIGHT, EN, PULL, RU, None, 112, (0.20, 0.45, 0.35), (0.10, 0.20, 0.70)),
    ("t01", "test", "P-2001", EXIT_RIGHT, EL, EXIT_RIGHT, RU, None, 201, (0.86, 0.06, 0.08), (0.80, 0.08, 0.12)),
    ("t02", "test", "P-2002", PULL, RU, PULL, EL, None, 202, (0.58, 0.12, 0.30), (0.25, 0.10, 0.65)),
    ("t03", "test", "P-2003", NO_ENTRY, RU, NO_ENTRY, EN, None, 203, (0.74, 0.10, 0.16), (0.60, 0.15, 0.25)),
    ("t04", "test", "P-2004", ENTRY, EN, ENTRY, EL, None, 204, (0.30, 0.05, 0.65), (0.78, 0.06, 0.16)),
    ("t05", "test", "P-2005", EXIT_LEFT, RU, EXIT_RIGHT, EL, None, 205, (0.08, 0.82, 0.10), (0.10, 0.76, 0.14)),
    ("t06", "test", "P-2006", ENTRY, EL, NO_ENTRY, RU, None, 206, (0.20, 0.52, 0.28), (0.14, 0.70, 0.16)),
    ("t07", "test", "P-2007", PULL, EN, PUSH, RU, None, 207, (0.62, 0.28, 0.10), (0.12, 0.58, 0.30)),
    ("t08", "test", "P-2008", EXIT_RIGHT, RU, EXIT_LEFT, EN, HIDE_DIRECTION, 208, (0.25, 0.10, 0.65), (0.15, 0.66, 0.19)),
    ("t09", "test", "P-2009", PUSH, RU, PULL, EL, HIDE_WORD_START, 209, (0.15, 0.60, 0.25), (0.20, 0.20, 0.60)),
    ("t10", "test", "P-2010", NO_ENTRY, EN, PUSH, EL, None, 210, (0.10, 0.12, 0.78), (0.15, 0.15, 0.70)),
    ("t11", "test", "P-2011", PUSH, EN, PUSH, EN, None, 211, (0.90, 0.04, 0.06), (0.88, 0.05, 0.07)),
    ("t12", "test", "P-2012", ENTRY, RU, NO_ENTRY, EL, HIDE_PROHIBITION, 212, (0.72, 0.08, 0.20), (0.30, 0.10, 0.60)),
    ("d01", "demo", "P-3001", EXIT_LEFT, EN, EXIT_LEFT, EL, None, 301, (0.84, 0.06, 0.10), (0.76, 0.08, 0.16)),
]
# fmt: on

# Which stored probabilities belong to which lane's responses file.
LANE_COLUMN = {helpers.LIVE_ARM.responses: 9, helpers.SAVED_ARM.responses: 10}


def image_path(ident):
    """Where the image of example ``ident`` is saved, relative to the recipe."""
    return f"assets/photo-{ident}.png"


def draw_scene(*, sign, language, seed, hide=None):
    """A photo-like drawing of a wall, a door and a sign that says ``sign`` in ``language``.

    ``hide`` is ``None`` or ``[side, fraction]``: a pale patch over that share of the sign's
    words, from that side. The canvas's own random stream adds sensor noise, and a shadow falls
    from the left, so the picture is not a flat diagram. A pure function of its JSON arguments,
    so the manifest's ``generator`` and ``parameters`` redraw it.
    """
    lines = list(helpers.check_sign_wording(sign, language))
    canvas = si.Canvas(WIDTH, HEIGHT, WALL, seed=seed)
    canvas.rect(0, 380, WIDTH, 60, FLOOR, name="floor")
    canvas.rect(380, 70, 190, 310, DOOR, outline="ink", outline_width=3, name="door")
    canvas.rect(400, 230, 36, 10, "grey", name="handle")
    x, y, w, h = PANEL
    border = "green" if sign in (EXIT_LEFT, EXIT_RIGHT) else "blue"
    canvas.rect(x, y, w, h, "white", outline=border, outline_width=6, name="panel")
    scale = min(
        LARGEST_SCALE,
        min(si.fit_scale(line, TEXT_AREA[0], TEXT_AREA[1] // len(lines)) for line in lines),
    )
    leading = 3
    block_height = len(lines) * si.GLYPH_HEIGHT * scale + (len(lines) - 1) * leading * scale
    block_width = max(si.text_width(line, scale) for line in lines)
    canvas.text_block(
        x + (w - block_width) // 2,
        y + (h - block_height) // 2,
        lines,
        "ink",
        scale,
        leading=leading,
        name="sign_text",
    )
    if hide is not None:
        side, fraction = hide
        canvas.occlude("sign_text", fraction=fraction, side=side, fill=COVER, name="cover")
    canvas.noise(6)
    canvas.lighting(92, gradient_percent=20)
    parameters = {"sign": sign, "language": language, "seed": seed, "hide": hide}
    return canvas.provenance("build_fixtures.py:draw_scene", parameters)


def draw(row):
    """The canvas of one row."""
    hide = row[7]
    return draw_scene(
        sign=row[5], language=row[6], seed=row[8], hide=None if hide is None else list(hide)
    )


def gold(row):
    """The gold option of one row, from what was drawn and what the instruction means."""
    return helpers.gold_label(row[3], row[5], row[7] is None)


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    A validation error or ``si.RegenerationMismatch`` leaves all destination PNGs unchanged.
    Installation is atomic per file, not a rollback transaction for later I/O failures."""
    images = []
    for row in rows:
        canvas = draw(row)
        hidden = (
            ""
            if row[7] is None
            else f", with {row[7][1]:.0%} of its words covered from the {row[7][0]}"
        )
        description = (
            f"An invented photo-like drawing of a wall, a door and a sign in "
            f"{helpers.SCRIPT_OF[row[6]]} capitals{hidden} (seed {row[8]})."
        )
        images.append((canvas, image_path(row[0]), description))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
        if canvases is not None:
            canvases.append(canvas)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def fields_of(row):
    """The fields of one row: the capture identifier, the photo's path and the instruction."""
    return {
        "capture": row[2],
        "image": image_path(row[0]),
        "instruction": helpers.INSTRUCTIONS[row[3]][row[4]],
    }


def build_inputs_and_labels(rows, *, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after a responses file has been
    recorded. A gold label is derived from what was drawn."""
    inputs, labels = [], []
    for row in rows:
        ident, split = row[0], row[1]
        fields = fields_of(row)
        state, assets = helpers.build_request(fields)
        key = replay_key(state, QUESTIONS, assets=assets)
        if keys is not None:
            keys.append(key)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            labels.append({"id": ident, "label": gold(row)})
    return inputs, labels


def answer_for(probabilities, provenance: Provenance):
    """The stored ``Choice`` answer for ``(supports, contradicts, uncertain)`` probabilities."""
    return ChoiceAnswer.from_probabilities(
        dict(zip(helpers.OPTIONS, probabilities, strict=True)), provenance
    )


def build_responses(rows, *, keys=None, column=LANE_COLUMN[helpers.LIVE_ARM.responses]):
    """``{replay_key: stored response}`` for one lane, the probabilities taken from ``column``.

    The default is the live-capable lane, whose file is ``fixtures/responses.json``. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    responses = {}
    for index, row in enumerate(rows):
        if keys is None:
            state, assets = helpers.build_request(fields_of(row))
            key = replay_key(state, QUESTIONS, assets=assets)
        else:
            key = keys[index]
        answer = answer_for(row[column], Provenance.synthetic())
        responses[key] = DecisionResult({"verdict": answer}, "synthetic").to_dict()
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
            f"refusing to overwrite {path}: cannot read the responses file to check for recorded "
            "responses (pass --force to overwrite it anyway)"
        ) from None
    if not isinstance(data, dict):
        raise SystemExit(
            f"refusing to overwrite {path}: the responses file is not a JSON object, so its "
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
        help="overwrite a responses file even if recorded or its provenance cannot be checked",
    )
    parser.add_argument(
        "--overwrite-assets",
        action="store_true",
        help="accept an image that differs from the committed file (its replay keys change)",
    )
    args = parser.parse_args()
    response_files = [HERE / name for name in LANE_COLUMN]
    recorded = [] if args.force else [path for path in response_files if _is_recorded(path)]
    if args.overwrite_assets and recorded:
        # A redrawn picture changes the replay key of every request that carries it, which would
        # orphan the recorded answers; refuse before any file is touched.
        raise SystemExit(
            f"refusing --overwrite-assets: {', '.join(map(str, recorded))} holds a recorded "
            "response or ambiguous provenance, and a changed picture changes its replay keys "
            "(pass --force too to rewrite both); nothing was written"
        )
    canvases = []
    try:
        entries = write_images(ROWS, args.overwrite_assets, canvases=canvases)
    except si.RegenerationMismatch as error:
        raise SystemExit(
            f"refused: {error}\nnothing else was written; to accept the redrawn picture, run "
            "python build_fixtures.py --overwrite-assets (if a responses file holds a recorded "
            "response, that is refused too unless you pass --force as well)"
        ) from None
    assert len(canvases) == len(ROWS), "write_images must add exactly one canvas per row, in order"
    manifest = {"schema": 1, "assets": entries}
    (HERE / "assets-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    keys = []
    inputs, labels = build_inputs_and_labels(ROWS, keys=keys)
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    if recorded:
        message = (
            f"refusing to overwrite {', '.join(map(str, recorded))}: it holds a recorded "
            "response or ambiguous provenance (pass --force to overwrite it anyway)"
        )
        if any(_unresolved_keys(inputs, path) for path in recorded):
            message += (
                "\ninputs.jsonl and labels.jsonl above were rewritten from ROWS; the responses "
                "file was not, and at least one of the keys the rewritten inputs ask for is "
                "missing from it. The files are desynchronised until you --force a rewrite or "
                "record the missing answers."
            )
        raise SystemExit(message)
    for name, column in LANE_COLUMN.items():
        responses = build_responses(ROWS, keys=keys, column=column)
        # dump_responses is the serialization the recorder writes with, so a recording's diff
        # stays limited to the values that actually changed.
        (HERE / name).write_text(dump_responses(responses), encoding="utf-8", newline="\n")
        print(f"wrote {name}: {len(responses)} responses")
    print(f"wrote {len(inputs)} examples, {len(labels)} labels")


if __name__ == "__main__":
    main()
