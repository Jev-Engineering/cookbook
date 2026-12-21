"""Write assets/, assets-manifest.json and fixtures/ for recipe 79.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

Each image is an invented piping diagram drawn here with jev_cookbook.synthetic_images
(docs/synthetic-images.md): two process lines, eight component slots, tag labels and a title
block. No real plant, drawing, brand, person or third-party picture. The gold Box label of each
diagram is derived from the symbol that was drawn, not typed in. The responses are synthetic and
deliberately imperfect. The replay keys come from the same ``request_data`` and
``build_questions`` the notebook uses, and cover the images' bytes. See docs/fixtures.md and
docs/vision.md.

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

SIZE = (640, 400)
# Eight component slots: five on the upper process line, three on the lower one, in reading
# order (top row left to right, then the bottom row), so "first in reading order" is slot order.
LINES = {"upper": 150, "lower": 270}
SLOTS = [
    (90, 150),
    (200, 150),
    (310, 150),
    (420, 150),
    (530, 150),
    (110, 270),
    (230, 270),
    (350, 270),
]
# A globe valve is never a target; it is drawn only as a distractor that resembles a gate valve.
PREFIX = {
    "gate valve": "V",
    "check valve": "CV",
    "pressure gauge": "PI",
    "flange": "FL",
    "globe valve": "GV",
}

# (id, split, drawing number, kind, tag, situation, target slot, other slot,
#  probability of presence, probability of uniqueness, the object Jev's rectangle is around
#  ("target" or "other"), that rectangle's pixel offsets (left, top, right, bottom),
#  the rectangle's confidence or None for a Box answer that reports none)
# Situations: "normal" (one match), "absent" (no match; a same-kind symbol with a near tag sits
# in the other slot), "lookalike" (the match plus a same-kind symbol with a near tag in the other
# slot), "overlap" (the match crossed by a signal line and a note), "duplicate" (two symbols
# with the same kind and tag, a drafting error; the first in reading order is the gold box).
# Every row carries a Box answer: the single request asks for the rectangle whether or not the
# component is there, and on an absent row it is drawn around the near-tag symbol.
ROWS = [
    ("v01", "validation", "CW-301", "gate valve", "V-204", "normal", 1, 3, 0.97, 0.96, "target", (1, 1, -1, 0), 0.95),
    ("v02", "validation", "CW-302", "pressure gauge", "PI-302", "normal", 2, 4, 0.96, 0.95, "target", (2, -1, 1, 2), 0.92),
    ("v03", "validation", "CW-303", "check valve", "CV-117", "normal", 5, 1, 0.95, 0.94, "target", (4, 3, -6, -2), 0.88),
    ("v04", "validation", "CW-304", "flange", "FL-08", "normal", 3, 0, 0.97, 0.95, "other", (0, 0, 0, 0), 0.62),
    ("v05", "validation", "CW-305", "gate valve", "V-311", "absent", 0, 2, 0.04, 0.05, "other", (0, 0, 0, 0), 0.97),
    ("v06", "validation", "CW-306", "pressure gauge", "PI-115", "absent", 0, 6, 0.62, 0.60, "other", (0, 0, 0, 0), 0.90),
    ("v07", "validation", "CW-307", "gate valve", "V-122", "lookalike", 2, 3, 0.95, 0.93, "target", (1, 0, 0, 1), 0.93),
    ("v08", "validation", "CW-308", "check valve", "CV-140", "lookalike", 6, 7, 0.94, 0.55, "target", (0, 0, 0, 0), 0.91),
    ("v09", "validation", "CW-309", "gate valve", "V-415", "overlap", 4, 1, 0.93, 0.94, "target", (3, 2, 4, -2), 0.84),
    ("v10", "validation", "CW-310", "pressure gauge", "PI-208", "overlap", 6, 2, 0.90, 0.92, "target", (0, 0, 0, 0), None),
    ("v11", "validation", "CW-311", "flange", "FL-12", "duplicate", 1, 4, 0.96, 0.08, "target", (0, 0, 0, 0), 0.94),
    ("v12", "validation", "CW-312", "check valve", "CV-131", "normal", 3, 5, 0.58, 0.93, "target", (0, 0, 0, 0), 0.90),
    ("t01", "test", "CW-401", "gate valve", "V-230", "normal", 2, 0, 0.96, 0.95, "target", (1, 1, 0, -1), 0.94),
    ("t02", "test", "CW-402", "pressure gauge", "PI-410", "normal", 1, 5, 0.95, 0.94, "target", (2, 2, -1, -1), 0.91),
    ("t03", "test", "CW-403", "flange", "FL-21", "normal", 6, 3, 0.94, 0.93, "target", (-3, -2, 4, 3), 0.90),
    ("t04", "test", "CW-404", "check valve", "CV-152", "absent", 0, 4, 0.05, 0.04, "other", (0, 0, 0, 0), 0.97),
    ("t05", "test", "CW-405", "pressure gauge", "PI-122", "absent", 0, 3, 0.70, 0.72, "other", (0, 0, 0, 0), 0.92),
    ("t06", "test", "CW-406", "gate valve", "V-316", "lookalike", 5, 6, 0.95, 0.94, "other", (0, 0, 0, 0), 0.90),
    ("t07", "test", "CW-407", "check valve", "CV-209", "lookalike", 3, 4, 0.94, 0.92, "target", (0, 1, -1, 0), 0.89),
    ("t08", "test", "CW-408", "check valve", "CV-118", "overlap", 1, 6, 0.92, 0.93, "target", (2, -2, 3, 2), 0.86),
    ("t09", "test", "CW-409", "flange", "FL-30", "overlap", 7, 2, 0.94, 0.95, "target", (0, 0, 0, 0), 0.70),
    ("t10", "test", "CW-410", "gate valve", "V-127", "duplicate", 0, 4, 0.97, 0.10, "target", (0, 0, 0, 0), 0.95),
    ("t11", "test", "CW-411", "pressure gauge", "PI-305", "duplicate", 2, 7, 0.96, 0.72, "target", (0, 0, 0, 0), 0.90),
    ("t12", "test", "CW-412", "flange", "FL-17", "normal", 4, 1, 0.08, 0.06, "other", (0, 0, 0, 0), 0.93),
    ("d01", "demo", "CW-501", "gate valve", "V-118", "normal", 1, 6, 0.98, 0.97, "target", (1, 1, -1, -1), 0.96),
    ("d02", "demo", "CW-502", "pressure gauge", "PI-220", "absent", 0, 3, 0.03, 0.04, "other", (0, 0, 0, 0), 0.97),
]  # fmt: skip


def near_tag(tag):
    """A same-prefix tag that differs from ``tag`` only in its last two digits."""
    prefix, number = tag.split("-")
    swapped = number[:-2] + number[-1] + number[-2]
    if swapped == number:
        swapped = number[:-1] + str((int(number[-1]) + 5) % 10)
    return f"{prefix}-{swapped}"


def _union(drawn):
    return (
        min(d.left for d in drawn),
        min(d.top for d in drawn),
        max(d.right for d in drawn),
        max(d.bottom for d in drawn),
    )


def draw_symbol(canvas, kind, tag, cx, cy):
    """Draw one component symbol centred on the pipe at ``(cx, cy)`` with its tag above it.

    Returns the pixel rectangle ``(left, top, right, bottom)`` of the symbol itself, without its
    tag label or the pipe: that rectangle is the gold box when this symbol is the target.
    """
    if kind == "gate valve":
        parts = [
            canvas.triangle(cx - 22, cy - 14, 22, 28, "ink", direction="right"),
            canvas.triangle(cx, cy - 14, 22, 28, "ink", direction="left"),
        ]
    elif kind == "globe valve":
        parts = [
            canvas.triangle(cx - 22, cy - 14, 22, 28, "ink", direction="right"),
            canvas.triangle(cx, cy - 14, 22, 28, "ink", direction="left"),
            canvas.ellipse(cx - 6, cy - 6, 12, 12, "paper", outline="ink", outline_width=2),
        ]
    elif kind == "check valve":
        parts = [
            canvas.triangle(cx - 18, cy - 14, 30, 28, "ink", direction="right"),
            canvas.rect(cx + 13, cy - 14, 4, 28, "ink"),
        ]
    elif kind == "pressure gauge":
        stem = canvas.line(cx, cy - 16, cx, cy - 1, "ink", 2)
        dial = canvas.ellipse(cx - 16, cy - 48, 32, 32, "paper", outline="ink", outline_width=2)
        canvas.centered_text(dial, "PI", "ink", 1)
        parts = [stem, dial]
    elif kind == "flange":
        parts = [
            canvas.rect(cx - 8, cy - 16, 4, 32, "ink"),
            canvas.rect(cx + 4, cy - 16, 4, 32, "ink"),
        ]
    else:
        raise ValueError(f"unknown symbol kind {kind!r}")
    rect = _union(parts)
    width = si.text_width(tag, 2)
    canvas.text(cx - width // 2, rect[1] - 20, tag, "ink", 2)
    return rect


def layout(kind, tag, situation, slot, other_slot, seed):
    """``{slot: (kind, tag)}`` for every slot: the target, the other symbol and distractors."""
    filled = {}
    if situation != "absent":
        filled[slot] = (kind, tag)
    if situation in ("absent", "lookalike"):
        filled[other_slot] = (kind, near_tag(tag))
    elif situation == "duplicate":
        filled[other_slot] = (kind, tag)
    # Distractors are of the other kinds (a globe valve included), so only the rows that ask
    # for a look-alike or a duplicate hold a second symbol of the target's kind.
    others = [k for k in PREFIX if k != kind]
    rng = si.Rng(seed)
    for index in range(len(SLOTS)):
        if index in filled:
            continue
        if situation in ("normal", "overlap") and index == other_slot:
            # The slot the rows' misplaced rectangles point at always holds a symbol.
            pass
        elif rng.below(4) == 0:
            continue
        other = others[(index + seed) % len(others)]
        filled[index] = (other, f"{PREFIX[other]}-{100 + rng.below(400)}")
    return filled


def draw_diagram(*, drawing, kind, tag, situation, slot, other_slot, seed):
    """One invented piping diagram, with the ledger of every symbol drawn on it."""
    canvas = si.Canvas(*SIZE, seed=seed)
    canvas.rect(6, 6, SIZE[0] - 12, SIZE[1] - 12, None, outline="ink", outline_width=2)
    canvas.line(30, LINES["upper"], 610, LINES["upper"], "ink", 3)
    canvas.line(30, LINES["lower"], 420, LINES["lower"], "ink", 3)
    canvas.line(30, LINES["upper"], 30, LINES["lower"], "ink", 3)
    canvas.text(40, 166, "CWS", "dark", 2)
    canvas.text(440, 262, "CWR", "dark", 2)
    canvas.rect(446, 334, 182, 48, None, outline="ink", outline_width=2)
    canvas.text(456, 342, f"DWG {drawing}", "ink", 2)
    canvas.text(456, 362, "COOLING LOOP", "ink", 2)
    symbols = {}
    for index, (symbol_kind, symbol_tag) in sorted(
        layout(kind, tag, situation, slot, other_slot, seed).items()
    ):
        cx, cy = SLOTS[index]
        symbols[index] = (
            symbol_kind,
            symbol_tag,
            draw_symbol(canvas, symbol_kind, symbol_tag, cx, cy),
        )
    if situation == "overlap":
        left, top, right, bottom = symbols[slot][2]
        middle = (left + right) // 2 + 4
        canvas.line(middle, top - 30, middle, bottom + 30, "dark", 2)
        canvas.text(left - 6, bottom - 6, "NOTE 2", "dark", 2)
    canvas.provenance(
        "build_fixtures.py:draw_diagram",
        {
            "drawing": drawing,
            "kind": kind,
            "tag": tag,
            "situation": situation,
            "slot": slot,
            "other_slot": other_slot,
            "seed": seed,
        },
    )
    return canvas, symbols


def image_path(row):
    """Where the image of ``row`` is saved, relative to the recipe."""
    return f"assets/{row[2].lower()}.png"


def draw(row):
    """``(canvas, symbols)`` of one row; the seed is the row's position-free drawing number."""
    _ident, _split, drawing, kind, tag, situation, slot, other_slot, *_answer = row
    seed = int(drawing.split("-")[1])
    return draw_diagram(
        drawing=drawing,
        kind=kind,
        tag=tag,
        situation=situation,
        slot=slot,
        other_slot=other_slot,
        seed=seed,
    )


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    A validation error or ``si.RegenerationMismatch`` leaves all destination PNGs unchanged.
    Installation is atomic per file, not a rollback transaction for later I/O failures."""
    images = []
    drawn = []
    for row in rows:
        canvas, symbols = draw(row)
        drawn.append((canvas, symbols))
        description = (
            f"An invented piping diagram {row[2]} with a {row[3]} tagged {row[4]} "
            f"in the {row[5]!r} situation."
        )
        images.append((canvas, image_path(row), description))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (_canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
    if canvases is not None:
        canvases.extend(drawn)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def _fields(row):
    return {"image": image_path(row), "drawing": row[2], "kind": row[3], "tag": row[4]}


def _normalized(rect):
    left, top, right, bottom = rect
    return {
        "top": top / SIZE[1],
        "bottom": bottom / SIZE[1],
        "left": left / SIZE[0],
        "right": right / SIZE[0],
    }


def gold(row, symbols):
    """The gold label: the Box label of the target (the first match in reading order), whether
    exactly one symbol matches the kind and tag, and the boxes of every match."""
    kind, tag = row[3], row[4]
    matches = [rect for index, (k, t, rect) in sorted(symbols.items()) if (k, t) == (kind, tag)]
    target = {"present": True, "box": _normalized(matches[0])} if matches else si.absent_label()
    return {
        "target": target,
        "unique": len(matches) == 1,
        "instances": [_normalized(rect) for rect in matches],
    }


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. A gold Box label is derived from what was drawn."""
    inputs, labels = [], []
    for index, row in enumerate(rows):
        ident, split = row[0], row[1]
        fields = _fields(row)
        state, assets = helpers.request_data(fields, HERE)
        key = replay_key(state, helpers.build_questions(state), assets=assets)
        if keys is not None:
            keys.append(key)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            _canvas, symbols = draw(row) if canvases is None else canvases[index]
            labels.append({"id": ident, "label": gold(row, symbols)})
    return inputs, labels


def answers_for(row, provenance: Provenance, *, canvas=None):
    """{question name: answer} for one row: the two probabilities and a rectangle around the
    symbol ``row`` names, moved by its offsets (the rectangle a model returns even when the
    component is absent)."""
    _ident, _split, _drawing, _kind, _tag, _situation, slot, other_slot = row[:8]
    p_present, p_unique, around, offsets, confidence = row[8:]
    _canvas, symbols = draw(row) if canvas is None else canvas
    rect = symbols[slot if around == "target" else other_slot][2]
    moved = tuple(edge + offset for edge, offset in zip(rect, offsets, strict=True))
    return {
        "present": NoulAnswer(p_present, provenance),
        "unique": NoulAnswer(p_unique, provenance),
        "component_box": BoxAnswer(_normalized(moved), confidence, provenance),
    }


def build_responses(rows, *, canvases=None, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    responses = {}
    for index, row in enumerate(rows):
        if keys is None:
            state, assets = helpers.request_data(_fields(row), HERE)
            key = replay_key(state, helpers.build_questions(state), assets=assets)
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
