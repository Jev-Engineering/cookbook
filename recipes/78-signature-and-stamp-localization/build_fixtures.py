"""Draw synthetic scanned forms with fictional marks, and deliberately imperfect synthetic answers."""

import argparse
import json
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from jev_cookbook import (
    BoxAnswer,
    DecisionResult,
    NoulAnswer,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import (
    synthetic_images as si,
)
from jev_cookbook.fixtures import FixtureFileError, load_responses

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)
SIZE = (384, 512)
PAPER = "#FBFAF6"
INK = {"signature": "#1F3A7A", "stamp": "#B8322A", "decoy_stamp": "#2D5FA8"}
FAINT = {"signature": "#A9B8D8", "stamp": "#E6A9A3"}

# Fictional forms, authored independently of split and response correctness. Each example has
# its own form number and invented signer names, so no picture is shared between splits.
DOCUMENTS = {
    "v01": ("PA-2041", "Odile Varn", "Teodor Brisk"),
    "v02": ("PA-2042", "Mirel Oakes", "Sanna Pell"),
    "v03": ("PA-2043", "Corin Halde", "Ines Morrow"),
    "v04": ("PA-2044", "Pell Ardent", "Yara Fenn"),
    "v05": ("PA-2045", "Lio Brandt", "Wren Calloway"),
    "v06": ("PA-2046", "Ansel Rook", "Dara Quill"),
    "v07": ("PA-2047", "Marit Seldon", "Joss Weller"),
    "v08": ("PA-2048", "Tamsin Vey", "Orrin Lake"),
    "v09": ("PA-2049", "Fenna Holt", "Cass Arden"),
    "v10": ("PA-2050", "Bram Ellery", "Noor Vance"),
    "t01": ("PA-3101", "Ilse Marrow", "Kit Danning"),
    "t02": ("PA-3102", "Rhea Collet", "Soren Pike"),
    "t03": ("PA-3103", "Edda Farrow", "Milo Strand"),
    "t04": ("PA-3104", "Juno Harrell", "Piet Lowry"),
    "t05": ("PA-3105", "Ottoline Sabe", "Vic Arnott"),
    "t06": ("PA-3106", "Lark Denholm", "Ada Penrose"),
    "t07": ("PA-3107", "Tova Kestrel", "Remy Gault"),
    "t08": ("PA-3108", "Nils Corwen", "Isa Marchetti"),
    "t09": ("PA-3109", "Hale Trevin", "Mae Orsini"),
    "t10": ("PA-3110", "Sef Albright", "Una Calder"),
    "t11": ("PA-3111", "Dov Pemberly", "Lena Hask"),
    "t12": ("PA-3112", "Wynn Castell", "Bea Tolland"),
    "d01": ("PA-9001", "Agna Merrit", "Ruben Sollis"),
    "d02": ("PA-9002", "Cato Wilder", "Elin Barrow"),
}

# Hand-authored pen strokes, offsets within a 140 x 40 signature area. Each signature is two
# strokes: a looping name and an underline flourish. Integer points keep the drawing exact.
STROKES = (
    (
        ((4, 30), (14, 6), (22, 28), (30, 10), (40, 30), (52, 14), (60, 28), (74, 8), (84, 30)),
        ((88, 22), (100, 12), (110, 26), (122, 16), (134, 24)),
    ),
    (
        ((6, 26), (18, 4), (24, 32), (36, 16), (44, 28), (58, 6), (66, 30), (80, 18), (92, 28)),
        ((10, 36), (50, 33), (96, 34), (130, 30)),
    ),
    (
        ((2, 18), (12, 32), (22, 8), (34, 30), (46, 12), (56, 30), (70, 14), (82, 30), (98, 10)),
        ((100, 26), (112, 18), (124, 28), (136, 20)),
    ),
    (
        ((8, 32), (16, 10), (28, 30), (38, 6), (48, 28), (62, 16), (72, 32), (86, 12), (104, 30)),
        ((20, 37), (70, 34), (118, 36)),
    ),
)

# id, split, kind, layout, situation, presence probability, box confidence, box error.
# Every row, absent marks included, carries a Box answer: the single request asks for the
# rectangle whether or not the mark is there. "exact" on an absent row draws it around the
# look-alike (the Witness signature or the RECEIVED stamp), a confident rectangle the presence
# rule must suppress. "decoy" points the rectangle at the look-alike on a present row, and
# "blank" at empty paper.
ROWS = [
    ("v01", "validation", "signature", "standard", "normal", 0.98, 0.97, "small"),
    ("v02", "validation", "stamp", "shifted", "normal", 0.97, 0.96, "small"),
    ("v03", "validation", "signature", "shifted", "faint", 0.90, 0.93, "small"),
    ("v04", "validation", "stamp", "standard", "decoy", 0.98, 0.82, "decoy"),
    ("v05", "validation", "signature", "standard", "absent", 0.86, 0.97, "exact"),
    ("v06", "validation", "stamp", "standard", "absent", 0.03, 0.98, "exact"),
    ("v07", "validation", "signature", "shifted", "duplicate", 0.98, 0.98, "exact"),
    ("v08", "validation", "stamp", "clipped", "normal", 0.96, None, "exact"),
    ("v09", "validation", "signature", "standard", "decoy", 0.98, 0.95, "exact"),
    ("v10", "validation", "stamp", "shifted", "faint", 0.62, 0.94, "exact"),
    ("t01", "test", "signature", "standard", "normal", 0.98, 0.98, "small"),
    ("t02", "test", "stamp", "shifted", "normal", 0.97, 0.97, "small"),
    ("t03", "test", "stamp", "clipped", "normal", 0.96, 0.95, "small"),
    ("t04", "test", "signature", "shifted", "decoy", 0.98, 0.96, "decoy"),
    ("t05", "test", "signature", "standard", "absent", 0.04, 0.98, "exact"),
    ("t06", "test", "stamp", "shifted", "absent", 0.05, 0.99, "exact"),
    ("t07", "test", "signature", "clipped", "faint", 0.06, 0.97, "exact"),
    ("t08", "test", "stamp", "standard", "duplicate", 0.98, 0.98, "exact"),
    ("t09", "test", "stamp", "standard", "decoy", 0.97, 0.96, "blank"),
    ("t10", "test", "signature", "standard", "faint", 0.95, None, "exact"),
    ("t11", "test", "signature", "shifted", "normal", 0.97, 0.80, "small"),
    ("t12", "test", "stamp", "standard", "absent", 0.04, 0.98, "exact"),
    ("d01", "demo", "stamp", "standard", "normal", 0.98, 0.97, "small"),
    ("d02", "demo", "signature", "shifted", "absent", 0.04, 0.98, "exact"),
]

# Rows whose stored answers contradict themselves: a confident no on presence with a yes on
# uniqueness, which the rule must send to review rather than read as absent.
CONTRADICTIONS = {"t12"}


def fonts():
    return {
        "title": ImageFont.load_default(size=18),
        "body": ImageFont.load_default(size=13),
        "small": ImageFont.load_default(size=11),
        "stamp": ImageFont.load_default(size=17),
    }


def layout_geometry(layout):
    """Where the stamp and the two signature lines sit for each form layout."""
    if layout == "shifted":
        return {
            "stamp": (220, 420, 356, 476),
            "lines": {"Witness": (24, 330, 176), "Approver": (208, 330, 360)},
        }
    if layout == "clipped":
        return {
            "stamp": (292, 206, 428, 262),
            "lines": {"Approver": (-36, 420, 116), "Witness": (208, 420, 360)},
        }
    return {
        "stamp": (220, 206, 356, 262),
        "lines": {"Approver": (24, 420, 176), "Witness": (208, 420, 360)},
    }


def smooth(points, rounds=3):
    """Round the corners of a pen stroke (Chaikin's method) in exact integer steps."""
    for _ in range(rounds):
        smoothed = [points[0]]
        for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
            smoothed.append(((3 * x0 + x1) // 4, (3 * y0 + y1) // 4))
            smoothed.append(((x0 + 3 * x1) // 4, (y0 + 3 * y1) // 4))
        smoothed.append(points[-1])
        points = smoothed
    return points


def draw_signature(draw, mask, line, strokes, colour):
    """Pen strokes above a signature line; the mask records exactly where the ink fell."""
    left, y, _right = line
    origin = (left + 6, y - 42)
    for stroke in strokes:
        points = smooth([(origin[0] + x, origin[1] + v) for x, v in stroke])
        draw.line(points, fill=colour, width=2, joint="curve")
        if mask is not None:
            mask.line(points, fill=255, width=2, joint="curve")


def draw_stamp(draw, mask, rect, word, colour, font, small):
    """A rectangular rubber stamp with a double border, its word and a date."""
    left, top, right, bottom = rect
    for target, ink in ((draw, colour), (mask, 255)):
        if target is None:
            continue
        target.rectangle((left, top, right - 1, bottom - 1), outline=ink, width=3)
        target.rectangle((left + 6, top + 6, right - 7, bottom - 7), outline=ink, width=1)
        target.text((left + 18, top + 12), word, font=font, fill=ink)
        target.text((left + 34, top + 34), "03 DEC 2026", font=small, fill=ink)


def gold_from(mask_image):
    box = mask_image.getbbox()
    return None if box is None else normalized(box)


def normalized(rect):
    left, top, right, bottom = rect
    left, top = max(left, 0), max(top, 0)
    right, bottom = min(right, SIZE[0]), min(bottom, SIZE[1])
    return {
        "top": top / SIZE[1],
        "bottom": bottom / SIZE[1],
        "left": left / SIZE[0],
        "right": right / SIZE[0],
    }


def render(kind, layout, situation, document):
    """Return PNG-ready pixels and the gold geometry read from the ink actually drawn."""
    number, approver, witness = document
    font = fonts()
    image = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, SIZE[0] - 1, 47), fill="#2B2B2B")
    draw.text((20, 14), "PURCHASE APPROVAL", font=font["title"], fill="white")
    draw.text((24, 60), f"Form {number}", font=font["body"], fill="#333333")
    draw.text((24, 80), "Department: Facilities", font=font["body"], fill="#333333")
    # Printed body text, drawn as grey bars so no real wording is needed.
    for row in range(7):
        width = (300, 322, 286, 330, 254, 312, 198)[row]
        draw.rectangle((24, 112 + 13 * row, 24 + width, 115 + 13 * row), fill="#B5B5B5")
    geometry = layout_geometry(layout)

    # One mask per candidate mark of the requested kind, in reading order.
    target_masks = []

    def new_mask():
        layer = Image.new("L", SIZE, 0)
        target_masks.append(layer)
        return ImageDraw.Draw(layer)

    # The stamp area.
    stamp_rect = geometry["stamp"]
    if kind == "stamp":
        colour = FAINT["stamp"] if situation == "faint" else INK["stamp"]
        if situation == "duplicate":
            second = (40, stamp_rect[1], 176, stamp_rect[3])
            for rect in sorted((second, stamp_rect)):
                draw_stamp(draw, new_mask(), rect, "APPROVED", colour, font["stamp"], font["small"])
        elif situation == "absent":
            draw_stamp(
                draw, None, stamp_rect, "RECEIVED", INK["decoy_stamp"], font["stamp"], font["small"]
            )
        else:
            if situation == "decoy":
                decoy = (40, stamp_rect[1], 176, stamp_rect[3])
                draw_stamp(
                    draw, None, decoy, "RECEIVED", INK["decoy_stamp"], font["stamp"], font["small"]
                )
            draw_stamp(
                draw, new_mask(), stamp_rect, "APPROVED", colour, font["stamp"], font["small"]
            )
    else:
        draw_stamp(draw, None, stamp_rect, "APPROVED", INK["stamp"], font["stamp"], font["small"])

    # The signature lines.
    signers = {"Approver": approver, "Witness": witness}
    lines = dict(geometry["lines"])
    if kind == "signature" and situation == "duplicate":
        lines = {
            "Approver": geometry["lines"]["Approver"],
            "Approver ": geometry["lines"]["Witness"],
        }
        signers = {"Approver": approver, "Approver ": witness}
    ordered = sorted(lines.items(), key=lambda item: (item[1][1], item[1][0]))
    style = 0
    for character in number:
        style += ord(character)
    style %= len(STROKES)
    for position, (name, line) in enumerate(ordered):
        left, y, right = line
        draw.line((max(left, 0), y, right, y), fill="#555555", width=1)
        draw.text((max(left, 0), y + 6), name.strip(), font=font["small"], fill="#555555")
        draw.text((max(left, 0), y + 22), signers[name], font=font["body"], fill="#333333")
        strokes = STROKES[(style + position) % len(STROKES)]
        is_approver = name.strip() == "Approver"
        if kind != "signature":
            if is_approver:
                draw_signature(draw, None, line, strokes, INK["signature"])
            continue
        if is_approver and situation == "absent":
            continue  # The Approver line is left blank; only the Witness signed.
        if not is_approver and situation not in ("decoy", "absent"):
            continue  # The Witness line is blank unless it is the look-alike.
        colour = FAINT["signature"] if situation == "faint" and is_approver else INK["signature"]
        mask = new_mask() if is_approver else None
        draw_signature(draw, mask, line, strokes, colour)

    boxes = [gold_from(layer) for layer in target_masks]
    target = {"present": True, "box": boxes[0]} if boxes else {"present": False}
    gold = {"target": target, "unique": len(boxes) == 1, "boxes": boxes}
    return image, gold


def look_alike(kind, layout, situation):
    """Pixel rectangle of the look-alike mark that a wrong answer points at."""
    geometry = layout_geometry(layout)
    if kind == "stamp":
        rect = geometry["stamp"]
        if situation == "absent":
            return rect
        return (40, rect[1], 176, rect[3])
    left, y, _right = geometry["lines"]["Witness"]
    return (left + 4, y - 40, left + 146, y)


def image_path(ident):
    return f"assets/{DOCUMENTS[ident][0].lower()}.png"


def fixture_parts(row, root, *, overwrite=False):
    ident, _split, kind, layout, situation, probability, confidence, error = row
    image, gold = render(kind, layout, situation, DOCUMENTS[ident])
    path = image_path(ident)
    si.write_asset(image, root, path, overwrite=overwrite)
    fields = {"image": path, "kind": kind, "target": helpers.TARGETS[kind]}
    provenance = Provenance.synthetic()
    claims_absence = probability <= 0.5 and ident not in CONTRADICTIONS
    judgments = {
        "present": NoulAnswer(probability, provenance),
        "unique": NoulAnswer(
            0.06 if claims_absence or situation == "duplicate" else 0.97, provenance
        ),
    }
    if gold["boxes"]:
        left, top, right, bottom = (
            round(gold["boxes"][0][edge] * SIZE[0 if edge in ("left", "right") else 1])
            for edge in ("left", "top", "right", "bottom")
        )
    else:
        left, top, right, bottom = look_alike(kind, layout, situation)
    if error == "decoy":
        left, top, right, bottom = look_alike(kind, layout, situation)
    elif error == "blank":
        left, top, right, bottom = (230, 300, 360, 350)
    elif error == "small":
        left, top, right, bottom = left + 3, top + 2, right - 2, bottom - 3
    location = BoxAnswer(
        box=normalized((left, top, right, bottom)), confidence=confidence, provenance=provenance
    )
    return fields, gold, helpers.Observation(judgments, location)


def prepare(rows, root, *, overwrite=False):
    # Compare existing images first, before writing any newly added picture.
    ordered = sorted(rows, key=lambda row: not (root / image_path(row[0])).exists())
    return {row[0]: fixture_parts(row, root, overwrite=overwrite) for row in ordered}


def requests(rows, parts, root):
    """One request per document: the two Noul propositions and the Box share it."""
    for row in rows:
        ident, split = row[:2]
        fields, gold, observation = parts[ident]
        state, assets = helpers.request_data(fields, root)
        questions = helpers.build_questions(state)
        answers = {**observation.judgments, "mark_box": observation.location}
        yield ident, split, fields, gold, [(replay_key(state, questions, assets=assets), answers)]


def build_inputs_and_labels(rows, root=HERE, *, parts=None):
    parts = prepare(rows, root) if parts is None else parts
    inputs, labels = [], []
    for ident, split, fields, gold, items in requests(rows, parts, root):
        inputs.append(
            {
                "id": ident,
                "split": split,
                "fields": fields,
                "replay_keys": [key for key, _ in items],
            }
        )
        if split != "demo":
            labels.append({"id": ident, "label": gold})
    return inputs, labels


def build_responses(rows, root=HERE, *, parts=None):
    parts = prepare(rows, root) if parts is None else parts
    return {
        key: DecisionResult(answers, "synthetic").to_dict()
        for *_ignored, items in requests(rows, parts, root)
        for key, answers in items
    }


def asset_manifest(rows, root):
    entries = []
    for ident, _split, kind, layout, situation, *_answer in rows:
        parameters = {
            "document": DOCUMENTS[ident][0],
            "kind": kind,
            "layout": layout,
            "situation": situation,
        }
        entries.append(
            si.manifest_entry(
                root,
                image_path(ident),
                "build_fixtures.py:render",
                parameters,
                f"A fictional scanned purchase approval form, {layout} layout, "
                f"with the requested {kind} {situation}.",
            )
        )
    return {"schema": 1, "assets": sorted(entries, key=lambda entry: entry["path"])}


def protected(recipe_dir):
    """Allow automatic replacement only for strictly validated synthetic responses."""
    try:
        data = load_responses(recipe_dir)
    except FixtureFileError:
        return True
    return any(value["model"] != "synthetic" for value in data.values())


def existing_output_mode(path, expected_type):
    """Validate an output itself rather than following a link to another file."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SystemExit(f"refusing to write: cannot inspect {path.name}") from exc
    if not expected_type(mode):
        raise SystemExit(f"refusing to write: unexpected output type at {path.name}")
    return mode


def write_text(path, text, *, should_replace=None):
    """Replace the output without modifying other links to its previous file."""
    with TemporaryDirectory(dir=path.parent) as staging_dir:
        staged = Path(staging_dir) / path.name
        staged.write_text(text, encoding="utf-8", newline="\n")
        current_mode = existing_output_mode(path, stat.S_ISREG)
        if current_mode is not None:
            staged.chmod(stat.S_IMODE(current_mode))
        if should_replace is not None and not should_replace():
            return False
        staged.replace(path)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="replace protected responses explicitly"
    )
    parser.add_argument(
        "--overwrite-assets", action="store_true", help="accept changed authored images"
    )
    args = parser.parse_args()
    folder = HERE / "fixtures"
    response_path = folder / "responses.json"
    manifest_path = HERE / "assets-manifest.json"
    existing_output_mode(folder, stat.S_ISDIR)
    for path in (folder / "inputs.jsonl", folder / "labels.jsonl", manifest_path):
        existing_output_mode(path, stat.S_ISREG)
    response_exists = existing_output_mode(response_path, stat.S_ISREG) is not None
    response_is_protected = response_exists and not args.force and protected(HERE)
    if response_is_protected and args.overwrite_assets:
        raise SystemExit(
            "refusing --overwrite-assets with recorded or malformed responses; use --force"
        )
    try:
        parts = prepare(ROWS, HERE, overwrite=args.overwrite_assets)
    except si.RegenerationMismatch as exc:
        raise SystemExit(
            f"refused: {exc}\nnothing else was written; use --overwrite-assets to accept the changes"
        ) from exc

    write_text(manifest_path, json.dumps(asset_manifest(ROWS, HERE), indent=2) + "\n")
    folder.mkdir(parents=True, exist_ok=True)
    inputs, labels = build_inputs_and_labels(ROWS, parts=parts)
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        write_text(folder / name, "".join(json.dumps(row) + "\n" for row in rows))
    protected_message = (
        f"refusing to overwrite {response_path}: it holds recorded or malformed responses; "
        "use --force explicitly. "
        "Inputs, labels and the asset manifest were regenerated."
    )
    if response_is_protected:
        raise SystemExit(protected_message)

    responses = build_responses(ROWS, parts=parts)
    response_text = dump_responses(responses)
    response_bytes = response_text.encode("utf-8")

    def should_replace_response():
        if existing_output_mode(response_path, stat.S_ISREG) is None:
            return True
        try:
            if response_path.read_bytes() == response_bytes:
                return False
        except OSError:
            pass  # Let the provenance check handle unreadable files.
        if not args.force and protected(HERE):
            raise SystemExit(protected_message)
        return True

    replaced = write_text(response_path, response_text, should_replace=should_replace_response)
    response_status = (
        f"{len(responses)} responses" if replaced else f"kept {len(responses)} responses"
    )
    print(f"wrote {len(inputs)} scanned forms, {len(labels)} labels, {response_status}")


if __name__ == "__main__":
    main()
