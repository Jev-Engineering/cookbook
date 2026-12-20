"""Authored synthetic door frames and intentionally imperfect replay answers; no inference.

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
)
from jev_cookbook.synthetic_images import bytes_are_canonical, png_pixels_equal

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

# id, split, panel openness per frame, visual nuisance, gold, synthetic winner, top probability.
# These per-example drawing parameters never enter inference state or baseline inputs. The
# baseline's fixed door region (helpers.DOOR_REGION) is this generator's door rectangle, standing
# in for a one-time calibration of where a fixed camera sees the doorway.
ROWS = [
    ("v01", "validation", (0, .5, 1), "clear", "opened", "opened", .94),
    ("v02", "validation", (1, .5, 0), "clear", "closed", "closed", .92),
    ("v03", "validation", (0, 0, 0), "light", "unchanged", "unchanged", .88),
    ("v04", "validation", (1, 1, 1), "shift", "unchanged", "unchanged", .86),
    ("v05", "validation", (0, 0, 0), "clear", "unchanged", "unchanged", .90),
    ("v06", "validation", (0, .5, 1), "dim", "opened", "opened", .81),
    ("v07", "validation", (0, .5, 1), "occluded", "indeterminate", "uncertain", .95),
    ("v08", "validation", (0, 0, 0), "absent", "indeterminate", "uncertain", .91),
    ("v09", "validation", (0, .5, 1), "partial", "indeterminate", "uncertain", .84),
    ("v10", "validation", (0, 0, 0), "outside", "unchanged", "opened", .60),
    ("v11", "validation", (1, .5, 0), "covered_last", "indeterminate", "closed", .63),
    ("v12", "validation", (1, .5, 0), "shift", "closed", "closed", .80),
    ("t01", "test", (0, .5, 1), "clear", "opened", "opened", .94),
    ("t02", "test", (1, .5, 0), "clear", "closed", "closed", .92),
    ("t03", "test", (0, 0, 0), "dim", "unchanged", "unchanged", .91),
    ("t04", "test", (1, 1, 1), "shift", "unchanged", "unchanged", .89),
    ("t05", "test", (0, 0, 0), "large_shift", "unchanged", "unchanged", .88),
    ("t06", "test", (0, .5, 1), "occluded", "indeterminate", "uncertain", .96),
    ("t07", "test", (0, 0, 0), "absent", "indeterminate", "uncertain", .92),
    ("t08", "test", (0, .5, 1), "partial", "indeterminate", "opened", .58),
    ("t09", "test", (0, 0, 1), "clear", "opened", "unchanged", .71),
    ("t10", "test", (0, 0, 0), "shadow", "unchanged", "opened", .97),
    ("t11", "test", (0, .3, .7), "clear", "opened", "opened", .84),
    ("t12", "test", (0, 0, 0), "outside", "unchanged", "unchanged", .68),
    ("d01", "demo", (0, 1, 0, 1, 0), "clear", None, "unchanged", .93),
]  # fmt: skip


MAX_PAN = 40


def draw_frame(openness, nuisance, frame_index, variant):
    """Draw a hinged panel and dark doorway; every sequence has its own scene geometry."""
    wall = (215 + variant % 12, 219 - variant % 13, 224 - variant % 17)
    # The scene is drawn wider than the frame; a camera pan crops it further right each frame,
    # so the wall, the picture, the box and the door all move together.
    image = Image.new("RGB", (400 + MAX_PAN, 320), wall)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 290, 399 + MAX_PAN, 319), fill=(155, 155, 160))
    draw.line((0, 289, 399 + MAX_PAN, 289), fill=(80, 80, 85), width=3)
    draw.rectangle((25, 45, 85, 110), fill=(248, 246, 230), outline=(85, 88, 94), width=3)
    draw.line((36, 66 + variant % 7, 74, 66 + variant % 7), fill=(80, 90, 100), width=3)
    draw.rectangle((306, 218, 351, 287), fill=(97, 116, 133))
    pan = 0
    if nuisance in ("shift", "large_shift"):
        pan = frame_index * (5 if nuisance == "shift" else 18)
    left, top, right, bottom = 132, 48, 278, 290
    if nuisance != "absent":
        draw.rectangle((left - 8, top - 8, right + 8, bottom), fill=(75, 76, 81))
        draw.rectangle((left, top, right, bottom), fill=(27, 32, 39))
        width = int((right - left) * (1 - 0.76 * openness))
        brown = (152 + variant % 16, 104 + variant % 9, 69 + variant % 8)
        draw.polygon(
            [
                (left, top),
                (left + width, top + int(openness * 24)),
                (left + width, bottom - int(openness * 14)),
                (left, bottom),
            ],
            fill=brown,
            outline=(60, 43, 33),
            width=3,
        )
        if width > 35:
            draw.rectangle(
                (left + 12, top + 25, left + width - 12, bottom - 30),
                outline=(114, 75, 48),
                width=3,
            )
        x = left + width - 14
        draw.ellipse((x - 4, 164, x + 4, 172), fill=(236, 209, 121))
    if nuisance == "outside":
        draw.rectangle((25 + frame_index * 20, 170, 42 + frame_index * 20, 280), fill=(44, 86, 116))
    if nuisance == "partial":
        # A near cabinet leaves only a hinge-side strip of the doorway in view. The panel always
        # covers that strip, and its edges, inner trim and handle stay hidden, so the open/shut
        # state cannot be told from these pixels.
        cabinet = (96, 108, 92)
        draw.rectangle((left + 10, top - 12, right + 14, bottom), fill=cabinet)
        draw.rectangle((left - 12, top - 12, left + 10, top + 12), fill=cabinet)
        draw.rectangle((left - 12, bottom - 12, left + 10, bottom), fill=cabinet)
    if nuisance == "occluded" or (nuisance == "covered_last" and frame_index == 2):
        draw.rectangle((113, 30, 295, 294), fill=(108, 130, 148))
        draw.line((119, 40, 289, 280), fill=(157, 176, 189), width=8)
    if nuisance == "shadow" and frame_index > 0:
        shadow_bounds = (194, 48, 278, 290)
        shaded = ImageEnhance.Brightness(image.crop(shadow_bounds)).enhance(0.43)
        image.paste(shaded, shadow_bounds)
    image = image.crop((pan, 0, pan + 400, 320))
    if nuisance in ("light", "dim"):
        factor = (
            (1.0, 1.15, 1.3)[frame_index] if nuisance == "light" else (1.0, 0.62, 0.40)[frame_index]
        )
        image = ImageEnhance.Brightness(image).enhance(factor)
    return image


def scene_note(nuisance, frame_index):
    """This one frame's visible scene condition; never a change that a single frame cannot show."""
    if nuisance == "light" and frame_index:
        return ("the whole scene is pale; ", "the whole scene is pale and washed out; ")[
            frame_index - 1
        ]
    if nuisance == "dim" and frame_index:
        return ("the whole scene is dim; ", "the whole scene is very dark; ")[frame_index - 1]
    if nuisance == "large_shift" and frame_index == 2:
        return "the picture at the left edge is partly cut off; "
    if nuisance == "outside":
        return (
            f"a dark-blue upright bar on the wall {25 + frame_index * 20} px from the left edge; "
        )
    if nuisance == "shadow" and frame_index > 0:
        return "the right part of the door is much darker, with the panel outline still visible; "
    return ""


def door_state(openness):
    if openness == 0:
        return "shut"
    if openness >= 0.7:
        return "open, a wide gap visible"
    return "partly open, a gap visible"


def describe(openness, nuisance, frame_index):
    """What this one frame shows, for a reader who cannot see the image."""
    if nuisance == "absent":
        return f"Invented wall, floor, picture and box with no door in view; frame {frame_index}."
    if nuisance == "occluded" or (nuisance == "covered_last" and frame_index == 2):
        return (
            "Invented scene where a grey-blue panel covers the area a door would occupy; no door "
            f"state is visible; frame {frame_index}."
        )
    if nuisance == "partial":
        return (
            "Invented scene where a green cabinet hides most of the doorway; only a hinge-side "
            f"strip of a door shows, so no door state is visible; frame {frame_index}."
        )
    return (
        f"Invented door, {door_state(openness)}; "
        f"{scene_note(nuisance, frame_index)}frame {frame_index}."
    )


def fields_for(row):
    ident, _split, positions, nuisance, *_ = row
    times = [8.0 + i * 0.7 for i in range(len(positions))]
    return {
        "frames": [
            {"timestamp_seconds": t, "path": f"assets/{ident}-{i}.png"} for i, t in enumerate(times)
        ]
    }


def select_bytes(target, data, overwrite):
    """The bytes to keep for one picture, following docs/synthetic-images.md.

    Equal bytes are kept. Different bytes with equal decoded pixels keep the committed file where
    this environment's encoder is not the canonical one; anywhere else a difference is refused
    unless ``overwrite`` replaces the picture deliberately.
    """
    if not target.exists() or overwrite:
        return data
    existing = target.read_bytes()
    if existing == data:
        return existing
    if not bytes_are_canonical() and png_pixels_equal(existing, data):
        return existing
    raise ValueError(f"refusing changed image {target.name}; use --overwrite-assets")


def build_assets(rows, *, overwrite=False):
    """Precompute all bytes and reject image drift before writing any of them."""
    pending, entries = [], []
    for variant, row in enumerate(rows):
        ident, _split, positions, nuisance, *_ = row
        for i, openness in enumerate(positions):
            path = f"assets/{ident}-{i}.png"
            image = draw_frame(openness, nuisance, i, variant)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            target = HERE / path
            data = select_bytes(target, buffer.getvalue(), overwrite)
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
                        "openness": openness,
                        "nuisance": nuisance,
                        "frame_index": i,
                        "variant": variant,
                    },
                    "licence": "CC0-1.0",
                    "description": describe(openness, nuisance, i),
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
        if target.exists() and target.read_bytes() == data:
            continue
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(data)
    return sorted(entries, key=lambda entry: entry["path"])


def build_inputs_and_labels(rows):
    inputs, labels = [], []
    for row in rows:
        ident, split, _positions, _nuisance, gold, *_ = row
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
        responses[key] = DecisionResult({"transition": answer}, "synthetic").to_dict()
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
            if type(answers) is not dict or set(answers) != {"transition"}:
                raise ValueError("unknown answers shape")
            answer = answers["transition"]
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
    parser = argparse.ArgumentParser(description="Write synthetic door assets and fixtures.")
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
