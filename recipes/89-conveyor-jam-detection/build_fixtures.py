"""Authored synthetic conveyor frames and intentionally imperfect replay answers; no inference.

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
    DecisionResult,
    NoulAnswer,
    Provenance,
    ScoreAnswer,
    dump_responses,
    load_helpers,
    replay_key,
    synthetic_images,
)

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

# Authored distributions over the four evidence levels (0 to 3) for the synthetic answers.
E3 = (0.02, 0.03, 0.15, 0.8)
E2 = (0.03, 0.12, 0.6, 0.25)
E1 = (0.15, 0.6, 0.2, 0.05)
E0 = (0.7, 0.2, 0.07, 0.03)
E1_READ_AS_2 = (0.05, 0.3, 0.45, 0.2)

# id, split, scene, gold blocked, gold halted, gold evidence level, gold event,
# synthetic probability of yes for blocked and for halted, synthetic evidence distribution.
# The scene names a drawing in draw_frame; it never enters inference state.
ROWS = [
    ("v01", "validation", "running", False, False, 3, "clear", .06, .08, E3),
    ("v02", "validation", "jam", True, True, 3, "jam", .93, .9, E3),
    ("v03", "validation", "blockage", True, False, 3, "blockage", .64, .12, E3),
    ("v04", "validation", "halt", False, True, 3, "halt", .07, .91, E3),
    ("v05", "validation", "empty", False, False, 3, "clear", .04, .1, E3),
    ("v06", "validation", "dim_running", False, False, 2, "clear", .1, .22, E2),
    ("v07", "validation", "dark", False, False, 0, "indeterminate", .2, .35, E0),
    ("v08", "validation", "halt_onset", False, True, 3, "halt", .09, .72, E3),
    ("v09", "validation", "guard", False, False, 3, "clear", .55, .07, E3),
    ("v10", "validation", "short_halt", False, False, 3, "clear", .05, .48, E3),
    ("v11", "validation", "haze", False, False, 1, "indeterminate", .3, .4, E1),
    ("v12", "validation", "dim_jam", True, True, 2, "jam", .86, .84, E2),
    ("v13", "validation", "lone_halt", False, True, 3, "halt", .05, .45, E3),
    ("t01", "test", "running", False, False, 3, "clear", .05, .06, E3),
    ("t02", "test", "jam", True, True, 3, "jam", .91, .88, E3),
    ("t03", "test", "blockage", True, False, 3, "blockage", .78, .1, E3),
    ("t04", "test", "halt", False, True, 3, "halt", .06, .89, E3),
    ("t05", "test", "short_halt", False, False, 3, "clear", .07, .52, E3),
    ("t06", "test", "dark", False, False, 0, "indeterminate", .15, .3, E0),
    ("t07", "test", "halt_onset", False, True, 3, "halt", .08, .75, E3),
    ("t08", "test", "glare_blockage", True, False, 2, "blockage", .7, .14, E2),
    ("t09", "test", "shadow", False, False, 3, "clear", .88, .07, E3),
    ("t10", "test", "haze", False, False, 1, "indeterminate", .12, .3, E1_READ_AS_2),
    ("t11", "test", "empty", False, False, 3, "clear", .03, .09, E3),
    ("t12", "test", "guard", False, False, 3, "clear", .6, .05, E3),
    ("d01", "demo", "short_halt", False, False, 3, None, .06, .45, E3),
]  # fmt: skip

N_FRAMES = 5
FRAME_SECONDS = 0.35
WIDTH, HEIGHT = 400, 320
LANE = (28, 158, 372, 232)  # the dark belt lane, left, top, right, bottom
EXIT_LEFT = 334  # where the drawn obstruction starts; the lane ends at LANE[2]
PARCEL_W, PARCEL_H = 34, 38
STEP = 22  # pixels a moving parcel advances per source frame

# Parcel left edges per scene at source frame 0, and each parcel's advance in steps per frame.
# A parcel's position at frame i is start + STEP * offsets[i]; offsets are per scene.
MOVING = (0, 1, 2, 3, 4)
STILL = (0, 0, 0, 0, 0)
ONSET = (0, 1, 2, 2, 2)  # stops before the fourth frame and stays stopped
SHORT = (0, 1, 1, 2, 3)  # stops for one source interval between frames that are never compared


def parcels(scene, frame_index):
    """``[(left, offsets)]``: every parcel's left edge in this frame, from the scene alone."""
    if scene == "empty":
        return []
    if scene in ("jam", "dim_jam"):
        # Three touching parcels pressed against the obstruction, none moving.
        return [EXIT_LEFT - PARCEL_W * k - 2 * k - PARCEL_W - 1 for k in range(3)]
    if scene in ("blockage", "glare_blockage"):
        # One parcel pressed against the obstruction; two upstream parcels keep moving.
        stuck = EXIT_LEFT - PARCEL_W - 1
        return [stuck] + [start + STEP * MOVING[frame_index] for start in (40, 120)]
    if scene == "lone_halt":
        # A single parcel standing still mid-belt: the only evidence of a halt is one box.
        return [150]
    offsets = {
        "halt": STILL,
        "halt_onset": ONSET,
        "short_halt": SHORT,
    }.get(scene, MOVING)
    return [start + STEP * offsets[frame_index] for start in (40, 130, 220)]


def draw_frame(scene, frame_index, variant):
    """One fixed-camera drawing: belt, parcels, an optional obstruction and nuisances."""
    wall = (222 + variant % 9, 224 - variant % 7, 228 - variant % 11)
    image = Image.new("RGB", (WIDTH, HEIGHT), wall)
    draw = ImageDraw.Draw(image)
    # Floor, belt frame, rollers and the exit chute at the right end of the lane.
    draw.rectangle((0, 268, WIDTH - 1, HEIGHT - 1), fill=(150, 152, 156))
    draw.rectangle((LANE[0] - 8, LANE[1] - 8, LANE[2] + 4, LANE[3] + 8), fill=(88, 92, 98))
    draw.rectangle(LANE, fill=(46, 50, 56))
    for x in range(LANE[0] + 6, LANE[2], 24):
        draw.line((x, LANE[3] + 9, x, LANE[3] + 15), fill=(176, 180, 186), width=2)
    draw.rectangle((LANE[2] + 5, LANE[1] + 6, WIDTH - 1, LANE[3] - 6), fill=(120, 126, 134))
    for leg in (LANE[0] + 20, LANE[2] - 30):
        draw.rectangle((leg, LANE[3] + 16, leg + 12, 268), fill=(96, 100, 108))
    # A status lamp that steps along a strip each frame, outside the lane: two frames of a still
    # belt therefore never share bytes, so a stopped belt is not mistaken for a frozen feed.
    draw.rectangle((26, 36, 146, 48), fill=(200, 204, 210), outline=(110, 114, 120))
    lamp = 30 + 22 * frame_index
    draw.ellipse((lamp, 38, lamp + 8, 46), fill=(60, 160, 100))
    if scene == "guard":
        # A red bar mounted above the belt: not in the lane, a decoy for the blocked statement.
        draw.rectangle((EXIT_LEFT - 10, 104, LANE[2], 122), fill=(196, 52, 58))
    if scene in ("jam", "dim_jam", "blockage", "glare_blockage"):
        # A fallen crate lying across the whole lane at the exit.
        crate = (EXIT_LEFT, LANE[1] + 2, LANE[2] - 2, LANE[3] - 2)
        draw.rectangle(crate, fill=(142, 46, 44), outline=(70, 24, 22), width=3)
        draw.line((crate[0], crate[1], crate[2], crate[3]), fill=(96, 30, 28), width=4)
        draw.line((crate[0], crate[3], crate[2], crate[1]), fill=(96, 30, 28), width=4)
    top = 176 + variant % 7
    for left in parcels(scene, frame_index):
        box = (left, top, left + PARCEL_W, top + PARCEL_H)
        draw.rectangle(box, fill=(196 + variant % 13, 142, 82), outline=(92, 64, 36), width=2)
        draw.line(
            (left + 17, top + 2, left + 17, top + PARCEL_H - 2), fill=(236, 214, 160), width=3
        )
    if scene == "shadow" and frame_index > 0:
        # A shadow falls over the exit end of the lane; nothing is placed there.
        bounds = (EXIT_LEFT - 20, LANE[1] - 8, WIDTH, LANE[3] + 8)
        image.paste(ImageEnhance.Brightness(image.crop(bounds)).enhance(0.35), bounds)
    if scene == "haze" and frame_index == N_FRAMES - 1:
        # Steam drifts in front of the camera and hides the exit end of the lane.
        bounds = (250, 60, WIDTH, 290)
        image.paste(
            Image.blend(image.crop(bounds), Image.new("RGB", (150, 230), (236, 238, 240)), 0.93),
            bounds,
        )
    if scene == "glare_blockage":
        # Glare washes out the left half of every frame; the whole lane stays in view.
        bounds = (0, 0, 200, HEIGHT)
        image.paste(ImageEnhance.Brightness(image.crop(bounds)).enhance(1.45), bounds)
    if scene in ("dim_running", "dim_jam"):
        image = ImageEnhance.Brightness(image).enhance(0.45)
    if scene == "dark" and frame_index == N_FRAMES - 1:
        image = ImageEnhance.Brightness(image).enhance(0.06)
    return image


def describe(scene, frame_index):
    """What this one frame shows, for a reader who cannot see the image."""
    count = len(parcels(scene, frame_index))
    if scene == "dark" and frame_index == N_FRAMES - 1:
        return f"Invented conveyor scene, almost black: the lights are out; frame {frame_index}."
    if scene == "haze" and frame_index == N_FRAMES - 1:
        return (
            "Invented conveyor belt where pale steam hides the right third of the frame, the exit "
            f"end of the belt included; frame {frame_index}."
        )
    parts = [f"Invented conveyor belt with {count} parcel{'s' if count != 1 else ''}"]
    if scene in ("jam", "dim_jam"):
        parts.append("pressed together against a red crate lying across the exit")
    if scene in ("blockage", "glare_blockage"):
        parts.append("one of them against a red crate lying across the exit")
    if scene == "guard":
        parts.append("and a red bar mounted above the belt near the exit")
    if scene == "shadow" and frame_index > 0:
        parts.append("and a dark shadow over the exit end of the belt")
    if scene in ("dim_running", "dim_jam"):
        parts.append("in dim light")
    if scene == "glare_blockage":
        parts.append("with glare washing out the left half of the frame")
    return f"{' '.join(parts)}; frame {frame_index}."


def fields_for(row):
    ident = row[0]
    return {
        "frames": [
            {"timestamp_seconds": 8.0 + i * FRAME_SECONDS, "path": f"assets/{ident}-{i}.png"}
            for i in range(N_FRAMES)
        ]
    }


def build_assets(rows, *, overwrite=False):
    """Precompute all bytes and reject image drift before writing any of them.

    The serialization is unchanged. The shared byte policy then selects the bytes to keep, so
    another encoder that compresses the same pixels differently keeps the committed bytes, which
    are not rewritten. The manifest hash describes the selected bytes.
    """
    pending, entries = [], []
    for variant, row in enumerate(rows):
        ident, _split, scene, *_ = row
        for i in range(N_FRAMES):
            path = f"assets/{ident}-{i}.png"
            image = draw_frame(scene, i, variant)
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
                    "parameters": {"scene": scene, "frame_index": i, "variant": variant},
                    "licence": "CC0-1.0",
                    "description": describe(scene, i),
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


def gold_label(row):
    _ident, _split, _scene, blocked, halted, evidence, event, *_ = row
    if event is None:
        return None
    return {
        "blocked": blocked,
        "halted": halted,
        "evidence": evidence,
        "event": {"transition": event},
    }


def build_inputs_and_labels(rows):
    inputs, labels = [], []
    for row in rows:
        ident, split = row[:2]
        fields = fields_for(row)
        keys = []
        if helpers.preflight_reason(fields) is None:
            state, questions, assets = helpers.build_request(fields, HERE)
            keys.append(replay_key(state, questions, assets=assets))
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": keys})
        label = gold_label(row)
        if label is not None:
            labels.append({"id": ident, "label": label})
    return inputs, labels


def build_responses(rows):
    responses = {}
    for row in rows:
        fields = fields_for(row)
        if helpers.preflight_reason(fields) is not None:
            continue
        state, questions, assets = helpers.build_request(fields, HERE)
        p_blocked, p_halted, evidence = row[-3:]
        answers = {
            "blocked": NoulAnswer(p_blocked, Provenance.synthetic()),
            "halted": NoulAnswer(p_halted, Provenance.synthetic()),
            "evidence": ScoreAnswer.from_probabilities(
                evidence, helpers.EVIDENCE_LEVELS, Provenance.synthetic()
            ),
        }
        key = replay_key(state, questions, assets=assets)
        responses[key] = DecisionResult(answers, "synthetic").to_dict()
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


SYNTHETIC = {"source": "synthetic", "model": None, "date": None}


def _check_noul(answer):
    if type(answer) is not dict or set(answer) != {"type", "noul", "provenance"}:
        raise ValueError("unknown Noul answer shape")
    if answer["type"] != "noul" or type(answer["noul"]) not in (int, float):
        raise ValueError("invalid Noul answer")
    if answer["provenance"] != SYNTHETIC:
        raise ValueError("recorded or unknown provenance")


def _check_score(answer):
    keys = {"type", "score", "probabilities", "confidence", "legend", "provenance"}
    if type(answer) is not dict or set(answer) != keys:
        raise ValueError("unknown Score answer shape")
    if answer["type"] != "score" or type(answer["score"]) not in (int, float):
        raise ValueError("invalid Score answer")
    levels = {str(i) for i in range(len(helpers.EVIDENCE_LEVELS))}
    probs = answer["probabilities"]
    if type(probs) is not dict or set(probs) != levels:
        raise ValueError("unknown Score levels")
    if any(type(p) not in (int, float) for p in probs.values()):
        raise ValueError("probabilities must be raw numbers")
    if type(answer["confidence"]) not in (int, float):
        raise ValueError("confidence must be a raw number")
    if answer["legend"] != {str(i): text for i, text in enumerate(helpers.EVIDENCE_LEVELS)}:
        raise ValueError("unknown Score legend")
    if answer["provenance"] != SYNTHETIC:
        raise ValueError("recorded or unknown provenance")


def preserve_responses(path):
    """Validate permission to replace responses; this pure guard writes nothing.

    The explicit preservation mode calls it before generation. Validate raw shapes first: typed
    readers may accept absent optional fields or normalize scalars, which is useful at API
    boundaries but insufficient permission to erase evidence.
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
            if type(answers) is not dict or set(answers) != {"blocked", "halted", "evidence"}:
                raise ValueError("unknown answers shape")
            _check_noul(answers["blocked"])
            _check_noul(answers["halted"])
            _check_score(answers["evidence"])
            DecisionResult.from_dict(result)  # after raw checks: validate ranges and formulas
    except (ValueError, TypeError, KeyError, OSError) as error:
        raise ValueError(
            f"refusing to overwrite {path}: recorded, malformed or unknown evidence "
            f"({error}); pass --force explicitly"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Write synthetic conveyor assets and fixtures.")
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
