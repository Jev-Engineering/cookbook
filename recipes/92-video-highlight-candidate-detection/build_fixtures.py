"""Authored synthetic clips and intentionally imperfect replay answers; no inference.

    python build_fixtures.py                     # writes next to this file
    python build_fixtures.py --force             # also replace recorded or unknown responses
    python build_fixtures.py --overwrite-assets  # accept changed pixels (replay keys change too)

Every frame is drawn here: invented rooms, outdoor scenes and a stage, with a drawn stick figure.
No photograph, real person, brand or third-party picture. Gold rubric levels are derived from
what was drawn in each window's sampled frames, using the windows and sampling in helpers.py.

Default regeneration keeps the cookbook scaffold contract: preflight image drift first,
regenerate assets/manifest/inputs/labels, then protect recorded or unknown responses.
Use --preserve-all-on-refusal to validate both responses and images before any writes.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from jev_cookbook import (
    DecisionResult,
    Provenance,
    ScoreAnswer,
    dump_responses,
    load_helpers,
    replay_key,
    synthetic_images,
)

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

FRAMES = 9
FRAME_SECONDS = 0.5
WIDTH, HEIGHT = 320, 240
# Frames are drawn on a 320 x 240 grid and saved at 400 x 300, inside the image-size rules.
SAVED_SIZE = (400, 300)

# id, split, arm posture per frame (d down, o one arm up, u both arms up), setting per frame
# (A room, B outdoors, C stage), nuisance, and authored answers that differ from the default.
# The default answer for a window and signal peaks at the gold level. An override is
# (window, signal): (peak level, peak probability, level that gets the rest). Drawing
# parameters and overrides never enter inference state or the baseline.
ROWS = [
    ("v01", "validation", "ddddddddd", "AAAAAAAAA", "", {}),
    ("v02", "validation", "ddddddduu", "AAAAAAAAA", "", {}),
    ("v03", "validation", "ddddddddd", "AABBBBBBB", "", {}),
    ("v04", "validation", "ddddddddd", "AAAAAAAAA", "flash", {}),
    ("v05", "validation", "doooooodd", "AAAAAAAAA", "", {}),
    ("v06", "validation", "ddduuuudd", "AAAAAAAAA", "", {}),
    ("v07", "validation", "ddddddudd", "AAAAAAAAA", "", {(1, "reaction"): (2, 0.66, 1)}),
    ("v08", "validation", "ddddddddd", "AAAAAAAAA", "cover0", {}),
    ("v09", "validation", "ddddddddd", "AAAAAAAAA", "pan", {(0, "scene_change"): (2, 0.62, 1)}),
    ("v10", "validation", "dddddduuu", "AAAAAABBB", "", {}),
    ("t01", "test", "ddddddddd", "BBBBBBBBB", "", {}),
    ("t02", "test", "duuuudddd", "AAAAAAAAA", "", {}),
    ("t03", "test", "ddddddddd", "AAAAABBBB", "", {}),
    ("t04", "test", "ddddddddd", "BBBBBBBBB", "flash", {}),
    ("t05", "test", "ddddddddd", "AAABBBBBB", "", {}),
    ("t06", "test", "ddduuuddd", "AAAAAAAAA", "", {(1, "reaction"): (2, 0.58, 3)}),
    ("t07", "test", "duuuudddd", "AAAAAAAAA", "cover1", {}),
    ("t08", "test", "doooooodd", "AAAAAAAAA", "", {(0, "reaction"): (2, 0.88, 1)}),
    ("t09", "test", "ddddddddd", "AAAAAACAA", "", {(1, "scene_change"): (1, 0.72, 2)}),
    ("t10", "test", "ddddddddd", "AAAAAAAAA", "pan", {}),
    ("d01", "demo", "dddududdd", "AAAAAAAAA", "", {}),
]  # fmt: skip

PAN_STEP = 8
COVERED = {"cover0": range(0, 4), "cover1": range(5, 9)}
FLASHED = (2, 6)
SETTING_NAMES = {"A": "an indoor room", "B": "an outdoor field", "C": "a dark stage"}
POSTURES = {
    "d": "both arms down",
    "o": "one arm raised above its head, the other down",
    "u": "both arms raised above its head",
}


def frame_condition(row, index):
    """What is drawn in one frame: posture, setting, and whether a flash, pan or cover applies."""
    _ident, _split, arms, settings, nuisance, _overrides = row
    return {
        "arms": arms[index],
        "setting": settings[index],
        "flash": nuisance == "flash" and index in FLASHED,
        "pan": PAN_STEP * index if nuisance == "pan" else 0,
        "covered": index in COVERED.get(nuisance, ()),
    }


def _draw_setting(draw, setting, width, variant):
    if setting == "A":
        draw.rectangle((0, 0, width, 185), fill=(230 - variant, 214, 186 + variant // 2))
        draw.rectangle((0, 185, width, HEIGHT), fill=(150, 120, 92))
        draw.rectangle((30, 40, 100, 110), fill=(170, 205, 230), outline=(90, 80, 70), width=4)
        draw.line((65, 40, 65, 110), fill=(90, 80, 70), width=3)
        draw.rectangle((270, 150, 292, 185), fill=(160, 90, 60))
        draw.ellipse((262, 118, 300, 156), fill=(70, 140, 80))
    elif setting == "B":
        draw.rectangle((0, 0, width, 175), fill=(140 + variant, 200, 240 - variant))
        draw.rectangle((0, 175, width, HEIGHT), fill=(92, 160, 82))
        draw.ellipse((40, 30, 80, 70), fill=(250, 215, 90))
        draw.rectangle((276, 120, 288, 178), fill=(110, 80, 50))
        draw.ellipse((252, 80, 312, 136), fill=(60, 130, 60))
    else:
        draw.rectangle((0, 0, width, 190), fill=(28 + variant, 34, 70))
        draw.rectangle((0, 190, width, HEIGHT), fill=(110, 72, 50))
        draw.polygon([(150, 0), (190, 0), (260, 190), (90, 190)], fill=(70, 72, 110))


def _draw_figure(draw, x, arms):
    ink = (40, 40, 48)
    draw.ellipse((x - 12, 108, x + 12, 132), outline=ink, width=4, fill=(235, 220, 200))
    draw.line((x, 132, x, 172), fill=ink, width=5)
    draw.line((x, 172, x - 14, 200), fill=ink, width=5)
    draw.line((x, 172, x + 14, 200), fill=ink, width=5)
    left_up = arms == "u"
    right_up = arms in ("u", "o")
    draw.line((x, 142, x - 22, 100 if left_up else 172), fill=ink, width=5)
    draw.line((x, 142, x + 22, 100 if right_up else 172), fill=ink, width=5)


def draw_frame(condition, variant):
    """One invented frame. The scene is drawn wider than the frame so a pan can crop it, and
    ``variant`` (the row's position) gives every clip its own colours and figure position, so
    no picture is shared between splits."""
    width = WIDTH + PAN_STEP * FRAMES
    image = Image.new("RGB", (width, HEIGHT), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    _draw_setting(draw, condition["setting"], width, variant)
    _draw_figure(draw, 140 + 2 * variant, condition["arms"])
    image = image.crop((condition["pan"], 0, condition["pan"] + WIDTH, HEIGHT))
    if condition["flash"]:
        image = ImageEnhance.Brightness(image).enhance(1.7)
    if condition["covered"]:
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, WIDTH, HEIGHT), fill=(118, 124, 132))
        for offset in range(-HEIGHT + 2 * variant, WIDTH, 40):
            draw.line((offset, HEIGHT, offset + HEIGHT, 0), fill=(150, 156, 164), width=8)
    return image.resize(SAVED_SIZE, Image.Resampling.BICUBIC)


def describe(condition, index):
    """What this one frame shows, for a reader who cannot see the image."""
    if condition["covered"]:
        return (
            f"A grey striped panel covers the whole frame; nothing behind it shows; frame {index}."
        )
    extras = ""
    if condition["flash"]:
        extras = " The whole frame is much brighter than usual."
    if condition["pan"]:
        extras = f" The view is shifted {condition['pan'] * SAVED_SIZE[0] // WIDTH} px to the right of the scene's left edge."
    return (
        f"Invented {SETTING_NAMES[condition['setting']]} with a drawn stick figure that has "
        f"{POSTURES[condition['arms']]}.{extras} Frame {index}."
    )


def image_path(ident, index):
    return f"assets/{ident}-{index}.png"


def fields_for(row):
    ident = row[0]
    return {
        "frames": [
            {"timestamp_seconds": index * FRAME_SECONDS, "path": image_path(ident, index)}
            for index in range(FRAMES)
        ]
    }


def gold_levels(row):
    """Each window's rubric level per signal, from what was drawn in its sampled frames."""
    out = []
    for window in helpers.clip_windows(fields_for(row)):
        frames = [frame_condition(row, i) for i in window["sampled_indices"]]
        if any(frame["covered"] for frame in frames):
            out.append({name: helpers.INDETERMINATE for name in helpers.SIGNALS})
            continue
        arms = [frame["arms"] for frame in frames]
        held = any(a == b == "u" for a, b in zip(arms, arms[1:], strict=False))
        reaction = 3 if held else 2 if "u" in arms else 1 if "o" in arms else 0
        settings = [frame["setting"] for frame in frames]
        if len(set(settings)) == 1:
            nuisance = any(frame["flash"] or frame["pan"] for frame in frames)
            scene = 1 if nuisance else 0
        else:
            lasting = any(
                a == b != settings[0] for a, b in zip(settings, settings[1:], strict=False)
            )
            scene = 3 if lasting else 2
        out.append({"reaction": reaction, "scene_change": scene})
    return out


def gold_label(row):
    """The clip's gold: per-window levels and the clip event in the transition-label shape.

    A highlight's ``seconds`` is the time of the first full-rate frame that shows a signal
    (both arms up, or a setting other than the first), the convention of frames.transition_time.
    """
    levels = gold_levels(row)
    windows = helpers.window_events(levels)
    if helpers.CANDIDATE in windows:
        _ident, _split, arms, settings, *_ = row
        onset = next(i for i in range(FRAMES) if arms[i] == "u" or settings[i] != settings[0])
        event = {"transition": helpers.HIGHLIGHT, "seconds": onset * FRAME_SECONDS}
    elif helpers.INDETERMINATE in windows:
        event = {"transition": helpers.INDETERMINATE}
    else:
        event = {"transition": helpers.NO_HIGHLIGHT}
    return {"windows": levels, "event": event}


def build_assets(rows, *, overwrite=False):
    """Precompute all bytes and reject image drift before writing any of them.

    The serialization is unchanged. The shared byte policy then selects the bytes to keep, so
    another encoder that compresses the same pixels differently keeps the committed bytes, which
    are not rewritten. The manifest hash describes the selected bytes.
    """
    pending, entries = [], []
    for variant, row in enumerate(rows):
        for index in range(FRAMES):
            path = image_path(row[0], index)
            condition = frame_condition(row, index)
            image = draw_frame(condition, variant)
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
                    "parameters": {**condition, "frame_index": index, "variant": variant},
                    "licence": "CC0-1.0",
                    "description": describe(condition, index),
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
        ident, split = row[0], row[1]
        fields = fields_for(row)
        keys = []
        for window in helpers.clip_windows(fields):
            state, questions, assets = helpers.build_request(fields, window["position"], HERE)
            keys.append(replay_key(state, questions, assets=assets))
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": keys})
        if split != "demo":
            labels.append({"id": ident, "label": gold_label(row)})
    return inputs, labels


def answer_probabilities(row, row_index, position, signal, level):
    """The authored distribution for one window and signal."""
    override = row[5].get((position, signal))
    if level == helpers.INDETERMINATE:
        return (0.45, 0.35, 0.15, 0.05) if signal == "reaction" else (0.4, 0.4, 0.15, 0.05)
    if override is None:
        peak = level
        top = 0.80 + 0.03 * ((2 * row_index + position) % 5)
        lean = level - 1 if level > 0 else 1
    else:
        peak, top, lean = override
    probabilities = [0.0] * helpers.LEVELS
    probabilities[peak] = top
    probabilities[lean] = round(1 - top, 10)
    return probabilities


def build_responses(rows):
    responses = {}
    questions = helpers.build_questions()
    for row_index, row in enumerate(rows):
        fields = fields_for(row)
        for window, levels in zip(helpers.clip_windows(fields), gold_levels(row), strict=True):
            state, _questions, assets = helpers.build_request(fields, window["position"], HERE)
            answers = {
                signal: ScoreAnswer.from_probabilities(
                    answer_probabilities(
                        row, row_index, window["position"], signal, levels[signal]
                    ),
                    questions[signal].criteria,
                    Provenance.synthetic(),
                )
                for signal in helpers.SIGNALS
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


def preserve_responses(path):
    """Validate permission to replace responses; this pure guard writes nothing.

    Raw shapes are checked first: typed readers may accept absent optional fields or normalize
    scalars, which is not permission to erase evidence.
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
            if type(answers) is not dict or set(answers) != set(helpers.SIGNALS):
                raise ValueError("unknown answers shape")
            for answer in answers.values():
                if type(answer) is not dict or set(answer) != {
                    "type",
                    "score",
                    "probabilities",
                    "confidence",
                    "legend",
                    "provenance",
                }:
                    raise ValueError("unknown Score answer shape")
                if answer["type"] != "score":
                    raise ValueError("invalid Score answer")
                if type(answer["probabilities"]) is not dict:
                    raise ValueError("probabilities must be an object")
                provenance = answer["provenance"]
                if provenance != {"source": "synthetic", "model": None, "date": None}:
                    raise ValueError("recorded or unknown provenance")
            DecisionResult.from_dict(result)  # after raw checks: probabilities and formulas
    except (ValueError, TypeError, KeyError, OSError) as error:
        raise ValueError(
            f"refusing to overwrite {path}: recorded, malformed or unknown evidence "
            f"({error}); pass --force explicitly"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Write synthetic clip frames and fixtures.")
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
    print(f"wrote {len(inputs)} clips, {len(labels)} labels, {len(entries)} synthetic images")


if __name__ == "__main__":
    main()
