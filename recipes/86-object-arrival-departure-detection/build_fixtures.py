"""Authored synthetic porch frames and intentionally imperfect replay answers; no inference.

Default regeneration keeps the cookbook scaffold contract: preflight image drift first,
regenerate assets/manifest/inputs/labels, then protect recorded or unknown responses.
Use --preserve-all-on-refusal to validate both responses and images before any writes.
That preflight is not a filesystem transaction and cannot protect against later I/O failure.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from jev_cookbook import (
    ChoiceAnswer,
    DecisionResult,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
    synthetic_images,
)

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

# id, split, what each frame shows, visual nuisance, gold, synthetic winner, top probability.
# P = the specified parcel (tan, blue tape stripe); E = empty mat; C = a brown slatted crate, a
# look-alike that is not the specified object; O = a grey screen standing over the mat, hiding
# whatever is on it. These per-example drawing parameters never enter inference state or baseline
# inputs. The baseline's fixed mat region (helpers.MAT_REGION) stands in for a one-time
# calibration of where a fixed camera sees the delivery mat.
# The option criteria count an object hidden in one middle frame, visible before and after, as
# `remained`; the gold for "POP" follows that rule. A view blocked at the first or last frame
# hides whether the parcel is there, so its gold is `indeterminate` (correct answer `uncertain`).
ROWS = [
    ("v01", "validation", "EPP", "clear", "appeared", "appeared", .94),
    ("v02", "validation", "PPE", "clear", "disappeared", "disappeared", .93),
    ("v03", "validation", "PPP", "move", "remained", "remained", .90),
    ("v04", "validation", "EEE", "plant", "remained", "remained", .89),
    ("v05", "validation", "ECC", "clear", "remained", "appeared", .62),
    ("v06", "validation", "POP", "clear", "remained", "remained", .82),
    ("v07", "validation", "POO", "clear", "indeterminate", "uncertain", .94),
    ("v08", "validation", "OOO", "plant", "indeterminate", "uncertain", .91),
    ("v09", "validation", "PPE", "dim", "disappeared", "disappeared", .80),
    ("v10", "validation", "EEP", "shift", "appeared", "appeared", .86),
    ("v11", "validation", "PEE", "plant", "disappeared", "remained", .60),
    ("v12", "validation", "EEP", "small", "appeared", "appeared", .72),
    ("t01", "test", "EEP", "clear", "appeared", "appeared", .92),
    ("t02", "test", "PEE", "clear", "disappeared", "disappeared", .91),
    ("t03", "test", "PPP", "plant", "remained", "remained", .90),
    ("t04", "test", "EEE", "ball", "remained", "remained", .89),
    # Accepted confident error: a look-alike crate arrives, but the specified parcel never does.
    ("t05", "test", "ECC", "plant", "remained", "appeared", .95),
    ("t06", "test", "POP", "plant", "remained", "uncertain", .70),
    ("t07", "test", "OOP", "clear", "indeterminate", "uncertain", .96),
    ("t08", "test", "OOO", "clear", "indeterminate", "uncertain", .92),
    ("t09", "test", "EEP", "dim", "appeared", "appeared", .84),
    ("t10", "test", "PPE", "large_shift", "disappeared", "disappeared", .88),
    ("t11", "test", "CCE", "clear", "remained", "disappeared", .66),
    ("t12", "test", "EPP", "small", "appeared", "appeared", .58),
    ("d01", "demo", "PEPEP", "clear", None, "remained", .93),
]  # fmt: skip

TARGET = "Tan cardboard parcel with a blue vertical tape stripe, on the dark delivery mat."
MAX_PAN = 40
WIDTH, HEIGHT = 480, 360


def _box(draw, x, y, size, front, top, side, outline):
    height = int(size * 0.72)
    draw.rectangle((x, y, x + size, y + height), fill=front, outline=outline, width=3)
    draw.polygon([(x, y), (x + 14, y - 16), (x + size + 14, y - 16), (x + size, y)], fill=top)
    draw.polygon(
        [
            (x + size, y),
            (x + size + 14, y - 16),
            (x + size + 14, y + height - 16),
            (x + size, y + height),
        ],
        fill=side,
    )
    return height


def draw_frame(kind, nuisance, frame_index, variant):
    """Draw a porch with a delivery mat; every sequence has its own small scene differences."""
    wall = (214 + variant % 9, 222 - variant % 7, 224 - variant % 11)
    # The scene is drawn wider than the frame; a camera pan crops it further right each frame,
    # so the wall, the mat and anything on it move together.
    image = Image.new("RGB", (WIDTH + MAX_PAN, HEIGHT), wall)
    draw = ImageDraw.Draw(image)
    draw.rectangle((45 + variant % 7, 16, 86 + variant % 7, 86), fill=(55, 78, 88))
    draw.rectangle((345, 10, 416, 96), fill=(120, 135, 146))
    for y in (24, 48, 72, 96):
        draw.line((0, y, WIDTH + MAX_PAN, y), fill=(175, 185, 187), width=2)
    draw.rectangle((0, 145, WIDTH + MAX_PAN, HEIGHT), fill=(170, 179, 184))
    draw.polygon([(90, 172), (387, 172), (416, 330), (65, 330)], fill=(66, 76, 85))
    for y in range(185, 325, 15):
        draw.line((95, y, 382, y), fill=(85, 94, 101), width=2)
    if nuisance == "plant":
        draw.rectangle((35, 231, 73, 278), fill=(113, 122, 129))
        draw.ellipse((25, 179, 83, 240), fill=(47, 119, 79))
    if nuisance == "ball":
        x = 108 + frame_index * 90
        draw.ellipse((x, 280, x + 40, 320), fill=(40, 105, 212))
    if kind in "PC":
        x = 180 + (variant % 5) * 9
        if nuisance == "move":
            x += frame_index * 18
        size = 42 if nuisance == "small" else 88
        y = 232 - size // 3
        if kind == "P":
            height = _box(
                draw, x, y, size, (193, 143, 85), (218, 171, 109), (143, 98, 54), (72, 62, 51)
            )
            draw.rectangle((x + size * 0.43, y, x + size * 0.57, y + height), fill=(44, 106, 209))
            draw.polygon(
                [
                    (x + size * 0.43, y),
                    (x + size * 0.43 + 14, y - 16),
                    (x + size * 0.57 + 14, y - 16),
                    (x + size * 0.57, y),
                ],
                fill=(65, 124, 219),
            )
        else:
            height = _box(
                draw, x, y, size, (168, 112, 57), (196, 140, 80), (128, 84, 42), (72, 62, 51)
            )
            for dx in (15, 38, 61):
                draw.line((x + dx, y + 4, x + dx, y + height - 6), fill=(95, 70, 44), width=3)
    if kind == "O":
        # A freestanding screen in front of the mat. In this generator a parcel may stand behind
        # it, but no pixel of the parcel is drawn, so the frame cannot show whether it is there.
        draw.rectangle((125, 158, 350, 307), fill=(110, 123, 139), outline=(49, 58, 72), width=4)
        draw.line((145, 166, 145, 300), fill=(155, 166, 179), width=5)
    pan = 0
    if nuisance in ("shift", "large_shift"):
        pan = frame_index * (5 if nuisance == "shift" else 18)
    image = image.crop((pan, 0, pan + WIDTH, HEIGHT))
    if nuisance == "dim" and frame_index:
        image = ImageEnhance.Brightness(image).enhance((1.0, 0.62, 0.40)[frame_index])
    return image


def scene_note(nuisance, frame_index):
    """This one frame's visible scene condition; never a change that a single frame cannot show."""
    if nuisance == "dim" and frame_index:
        return ("the whole scene is dim; ", "the whole scene is very dark; ")[frame_index - 1]
    if nuisance == "plant":
        return "a potted plant stands to the left of the mat; "
    if nuisance == "ball":
        return (
            f"a blue ball lies on the porch floor {108 + frame_index * 90} px from the left edge; "
        )
    if nuisance == "large_shift" and frame_index == 2:
        return "the dark wall panel at the top left is near the left edge; "
    return ""


def what_is_on_the_mat(kind, nuisance):
    if kind == "P":
        size = "a small" if nuisance == "small" else "a"
        return f"{size} tan parcel with a blue tape stripe stands on the mat"
    if kind == "C":
        return "a brown slatted crate with no tape stands on the mat"
    if kind == "O":
        return "a grey screen stands over the mat and hides whatever is on it"
    return "the mat is empty"


def describe(kind, nuisance, frame_index):
    """What this one frame shows, for a reader who cannot see the image."""
    return (
        f"Invented porch and delivery mat; {what_is_on_the_mat(kind, nuisance)}; "
        f"{scene_note(nuisance, frame_index)}frame {frame_index}."
    )


def fields_for(row):
    ident, _split, kinds, *_ = row
    times = [3.0 + i * 0.9 for i in range(len(kinds))]
    return {
        "target": TARGET,
        "frames": [
            {"timestamp_seconds": t, "path": f"assets/{ident}-{i}.png"} for i, t in enumerate(times)
        ],
    }


def build_assets(rows, *, overwrite=False):
    """Precompute all bytes and reject image drift before writing any of them.

    The serialization is unchanged. The shared byte policy then selects the bytes to keep, so
    another encoder that compresses the same pixels differently keeps the committed bytes, which
    are not rewritten. The manifest hash describes the selected bytes.
    """
    pending, entries = [], []
    for variant, row in enumerate(rows):
        ident, _split, kinds, nuisance, *_ = row
        for i, kind in enumerate(kinds):
            path = f"assets/{ident}-{i}.png"
            image = draw_frame(kind, nuisance, i, variant)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            target = HERE / path
            try:
                existing = target.read_bytes()
            except FileNotFoundError:
                existing = None
            except OSError as error:
                raise ValueError(f"cannot read {path}: {error}") from error
            try:
                data = synthetic_images.select_png_bytes(
                    buffer.getvalue(), existing, overwrite=overwrite, label=path
                )
            except synthetic_images.RegenerationMismatch as error:
                raise ValueError(
                    f"refusing changed image {path}; use --overwrite-assets ({error})"
                ) from error
            except ValueError as error:
                raise ValueError(f"refusing invalid image {path}: {error}") from error
            if data != existing:
                pending.append((target, data))
            entries.append(
                {
                    "path": path,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "format": "PNG",
                    "width": image.width,
                    "height": image.height,
                    "origin": "generated",
                    "generator": "build_fixtures.py:draw_frame",
                    "parameters": {
                        "kind": kind,
                        "nuisance": nuisance,
                        "frame_index": i,
                        "variant": variant,
                    },
                    "licence": "CC0-1.0",
                    "description": describe(kind, nuisance, i),
                    "attestations": {
                        "synthetic": True,
                        "real_photo": False,
                        "real_brand": False,
                        "real_person": False,
                        "third_party_content": False,
                    },
                }
            )
    for target, data in pending:
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(data)
    return sorted(entries, key=lambda entry: entry["path"])


def build_inputs_and_labels(rows):
    inputs, labels = [], []
    for row in rows:
        ident, split, _kinds, _nuisance, gold, *_ = row
        fields = fields_for(row)
        keys = []
        if helpers.preflight_reason(fields) is None:
            state, questions, assets = helpers.build_request(fields, HERE)
            keys.append(replay_key(state, questions, assets=assets))
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": keys})
        if gold is not None:
            labels.append({"id": ident, "label": {"transition": gold}})
    return inputs, labels


def build_responses(rows):
    responses = {}
    for row in rows:
        fields = fields_for(row)
        if helpers.preflight_reason(fields) is not None:
            continue
        state, questions, assets = helpers.build_request(fields, HERE)
        winner, top = row[-2:]
        probabilities = {
            option: top if option == winner else (1 - top) / 3 for option in helpers.OPTIONS
        }
        answer = ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())
        key = replay_key(state, questions, assets=assets)
        responses[key] = DecisionResult({"presence": answer}, "synthetic").to_dict()
    return responses


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"nonfinite JSON constant {value}")


def preserve_responses(path):
    """Validate permission to replace responses; this pure guard writes nothing.

    The explicit preservation mode calls it before generation. Validate raw shapes first: typed readers may accept absent optional fields or normalize
    scalars, which is useful at API boundaries but insufficient permission to erase evidence.
    """
    if not path.exists():
        return
    try:
        data = json.loads(
            path.read_text("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_invalid_constant,
        )
        if type(data) is not dict or not data:
            raise ValueError("response file must be a nonempty object")
        for key, result in data.items():
            if (
                type(key) is not str
                or len(key) != 64
                or any(c not in "0123456789abcdef" for c in key)
            ):
                raise ValueError("unknown replay key shape")
            if type(result) is not dict or set(result) != {"model", "usage", "answers"}:
                raise ValueError("unknown result shape")
            if result["model"] != "synthetic":
                raise ValueError("recorded or unknown model")
            usage = result["usage"]
            if type(usage) is not dict or set(usage) != {"input_tokens", "output_tokens"}:
                raise ValueError("unknown usage shape")
            if any(value is not None for value in usage.values()):
                raise ValueError("synthetic evidence unexpectedly carries usage")
            answers = result["answers"]
            if type(answers) is not dict or set(answers) != {"presence"}:
                raise ValueError("unknown answers shape")
            answer = answers["presence"]
            if type(answer) is not dict or set(answer) != {
                "type",
                "choice",
                "probabilities",
                "confidence",
                "provenance",
            }:
                raise ValueError("unknown Choice answer shape")
            if answer["type"] != "choice" or type(answer["choice"]) is not str:
                raise ValueError("invalid Choice answer")
            probs = answer["probabilities"]
            if type(probs) is not dict or set(probs) != set(helpers.OPTIONS):
                raise ValueError("unknown Choice options")
            if any(type(p) not in (int, float) for p in probs.values()):
                raise ValueError("probabilities must be raw numbers")
            if type(answer["confidence"]) not in (int, float):
                raise ValueError("confidence must be a raw number")
            provenance = answer["provenance"]
            if type(provenance) is not dict or set(provenance) != {"source", "model", "date"}:
                raise ValueError("unknown provenance shape")
            if provenance != {"source": "synthetic", "model": None, "date": None}:
                raise ValueError("recorded or unknown provenance")
            DecisionResult.from_dict(
                result
            )  # after raw checks: validate finite probabilities/formula
    except (ValueError, TypeError, KeyError, OSError) as error:
        raise ValueError(
            f"refusing to overwrite {path}: recorded, malformed or unknown evidence "
            f"({error}); pass --force explicitly"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Write synthetic porch assets and fixtures.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="explicitly replace recorded, malformed or unknown response evidence",
    )
    parser.add_argument(
        "--overwrite-assets",
        action="store_true",
        help="explicitly accept changed pixels and their changed replay keys",
    )
    parser.add_argument(
        "--preserve-all-on-refusal",
        action="store_true",
        help="validate response evidence and image bytes before any generated file is written",
    )
    args = parser.parse_args()
    responses_file = HERE / "fixtures" / "responses.json"
    if not args.force and (args.preserve_all_on_refusal or args.overwrite_assets):
        try:
            preserve_responses(responses_file)
        except ValueError as error:
            raise SystemExit(f"{error}; nothing was written") from None
    try:
        entries = build_assets(ROWS, overwrite=args.overwrite_assets)
    except ValueError as error:
        raise SystemExit(f"refused: {error}; nothing else was written") from None
    (HERE / "assets-manifest.json").write_text(
        json.dumps({"schema": 1, "assets": entries}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    inputs, labels = build_inputs_and_labels(ROWS)
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        (folder / name).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
        )
    if not args.force:
        try:
            preserve_responses(responses_file)
        except ValueError as error:
            raise SystemExit(
                f"{error}; responses.json was protected; assets/manifest/inputs/labels "
                "were regenerated under the default contract (use --preserve-all-on-refusal "
                "for validation before any writes)"
            ) from None
    responses_file.write_text(dump_responses(build_responses(ROWS)), encoding="utf-8", newline="\n")
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(entries)} synthetic images")


if __name__ == "__main__":
    main()
