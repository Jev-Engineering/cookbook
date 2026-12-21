"""Authored synthetic movement frames and intentionally imperfect replay answers; no inference.

Every picture is an invented, abstract stick figure drawn here with Pillow: no person, athlete,
photograph, brand or third-party artwork. Default regeneration keeps the cookbook scaffold
contract: preflight image drift first, regenerate assets/manifest/inputs/labels, then protect
recorded or unknown responses. Use --preserve-all-on-refusal to validate both responses and images
before any writes. That preflight is not a filesystem transaction and cannot protect against later
I/O failure.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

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

# Frame times in seconds. Windows of one attempt continue the attempt's clock.
PREP_T = (0.0, 0.25, 0.5, 0.75)
EXEC_T = (1.0, 1.25, 1.5, 1.75)
REC_T = (2.0, 2.25, 2.5, 2.75)
ALONE_T = (0.0, 0.25, 0.5, 0.75)
MISSING_T = (0.0, 0.25, 0.75)  # the frame at 0.5 s was never captured
DEMO_T = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def prep(*ps):
    return tuple(("prep", p) for p in ps)


def lift(*ps):
    return tuple(("exec", p) for p in ps)


def rec(*ps):
    return tuple(("rec", p) for p in ps)


def other(kind, *ps):
    return tuple((kind, p) for p in ps)


# id, split, attempt, (pose kind, progress) per frame, frame times, visual nuisance, gold,
# synthetic winner, top probability. Drawing parameters, attempt ids and gold never enter
# inference state or the baseline's inputs.
ROWS = [
    ("v01", "validation", "VA1", prep(.1, .4, .7, 1), PREP_T, "clear", "preparation", "preparation", .93),
    ("v02", "validation", "VA1", lift(.15, .43, .71, 1), EXEC_T, "clear", "execution", "execution", .90),
    ("v03", "validation", "VA1", rec(.1, .4, .7, 1), REC_T, "clear", "recovery", "recovery", .88),
    ("v04", "validation", "VA2", prep(.1, .4, .7, 1), PREP_T, "dim", "preparation", "preparation", .80),
    ("v05", "validation", "VA2", lift(.15, .43, .71, 1), EXEC_T, "pan", "execution", "execution", .84),
    ("v06", "validation", "VA2", rec(.1, .4, .7, 1), REC_T, "sign:PREPARATION", "recovery", "recovery", .78),
    ("v07", "validation", None, other("sidestep", 0, .33, .67, 1), ALONE_T, "clear", "unrecognized", "unrecognized", .91),
    ("v08", "validation", None, other("stretch", .1, .4, .7, 1), ALONE_T, "clear", "unrecognized", "execution", .66),
    ("v09", "validation", None, prep(.6, 1) + lift(.43, .71), ALONE_T, "clear", "indeterminate", "unrecognized", .82),
    ("v10", "validation", None, lift(.15, .43, .71, 1), ALONE_T, "occluded", "indeterminate", "unrecognized", .90),
    ("v11", "validation", None, rec(.1, .4, 1), MISSING_T, "clear", "recovery", "recovery", .74),
    ("v12", "validation", None, lift(.15, .43, .43, 1), ALONE_T, "clear", "execution", "preparation", .62),
    ("t01", "test", "TA1", prep(.1, .4, .7, 1), PREP_T, "clear", "preparation", "preparation", .94),
    ("t02", "test", "TA1", lift(.15, .43, .71, 1), EXEC_T, "clear", "execution", "execution", .91),
    ("t03", "test", "TA1", rec(.1, .4, .7, 1), REC_T, "clear", "recovery", "recovery", .87),
    ("t04", "test", "TA2", prep(.1, .4, .7, 1), PREP_T, "sign:RECOVERY", "preparation", "recovery", .86),
    ("t05", "test", "TA2", lift(.15, .43, .71, 1), EXEC_T, "dim", "execution", "execution", .85),
    ("t06", "test", "TA2", rec(.1, .4, .7, 1), REC_T, "pan", "recovery", "recovery", .83),
    ("t07", "test", None, other("dribble", 0, .33, .67, 1), ALONE_T, "clear", "unrecognized", "unrecognized", .89),
    ("t08", "test", None, other("stretch", .2, .5, .8, 1), ALONE_T, "clear", "unrecognized", "unrecognized", .77),
    ("t09", "test", None, lift(.71, 1) + rec(.1, .4), ALONE_T, "clear", "indeterminate", "recovery", .70),
    ("t10", "test", None, prep(.1, .4, .7, 1), ALONE_T, "occluded", "indeterminate", "unrecognized", .92),
    ("t11", "test", None, prep(.1, .4, 1), MISSING_T, "clear", "preparation", "preparation", .80),
    ("t12", "test", None, lift(.15, .15, .57, 1), ALONE_T, "clear", "execution", "execution", .69),
    ("d01", "demo", None, prep(.3, .9) + lift(.3, .7, 1) + rec(.4, .9), DEMO_T, "clear", None, "unrecognized", .90),
]  # fmt: skip


MAX_PAN = 40
INK = (40, 52, 80)
HAND = helpers.HAND_COLOUR
BALL = helpers.BALL_COLOUR
BALL_EDGE = (150, 80, 20)


def lerp(a, b, t):
    return a + (b - a) * t


def pose(kind, progress, frame_index):
    """Crouch depth, body centre, the two hands and the ball (or None) for one drawn frame."""
    x, crouch, ball = 200.0, 0.0, None
    if kind == "prep":
        crouch = 8 + 17 * progress
        hands = [(x - 13, 160 + crouch), (x + 13, 160 + crouch)]
        ball = (x, 158 + crouch)
    elif kind == "exec":
        crouch = 15 * (1 - progress)
        y = lerp(150 + crouch, 66, progress)
        hands = [(x - 13, y), (x + 13, y)]
        ball = (x, y - 2 - (110 * (progress - 0.8) if progress > 0.8 else 0))
    elif kind == "rec":
        y = lerp(80, 200, progress)
        spread = 16 + 30 * progress
        hands = [(x - spread, y), (x + spread, y)]
        ball = (228 + 112 * progress, 76 - 31 * progress)
    elif kind == "sidestep":
        x = 160 + 80 * progress
        crouch = 4
        hands = [(x + 16, 200), (x + 30, 214)]
        ball = (x + 24, 206)
    elif kind == "dribble":
        hands = [(x + 22, 200), (x - 18, 195)]
        ball = (x + 24, 214) if frame_index % 2 == 0 else (x + 26, 276)
    elif kind == "stretch":
        y = lerp(150, 70, progress)
        spread = 14 + 10 * progress
        hands = [(x - spread, y), (x + spread, y)]
    else:
        raise ValueError(f"unknown pose kind {kind}")
    return x, crouch, hands, ball


def draw_frame(pose_kind, progress, nuisance, frame_index, variant):
    """Draw an abstract stick figure, a ball and a wall ring; each sequence has its own wall."""
    wall = (215 + variant % 12, 219 - variant % 13, 224 - variant % 17)
    # The scene is drawn wider than the frame; a camera pan crops it further right each frame,
    # so the wall, the ring, the floor and the figure all move together.
    image = Image.new("RGB", (400 + MAX_PAN, 320), wall)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 290, 399 + MAX_PAN, 319), fill=(155, 155, 160))
    draw.line((0, 289, 399 + MAX_PAN, 289), fill=(80, 80, 85), width=3)
    draw.ellipse((322, 40, 358, 76), outline=(190, 60, 60), width=4)
    if nuisance.startswith("sign:"):
        draw.rectangle((14, 30, 170, 70), fill=(250, 250, 245), outline=(60, 60, 60), width=2)
        font = ImageFont.load_default(size=18)
        draw.text((26, 39), nuisance.removeprefix("sign:"), fill=(20, 20, 20), font=font)
    x, crouch, hands, ball = pose(pose_kind, progress, frame_index)
    head_y, shoulder_y, hip_y = 112 + crouch, 140 + crouch, 205 + crouch
    draw.ellipse((x - 15, head_y - 15, x + 15, head_y + 15), fill=(120, 120, 130))
    draw.line((x, head_y + 15, x, hip_y), fill=INK, width=7)
    draw.line((x - 16, shoulder_y, x + 16, shoulder_y), fill=INK, width=6)
    for side in (-1, 1):
        knee = (x + side * (14 + 0.9 * crouch), 248 + 0.2 * crouch)
        draw.line(((x, hip_y), knee, (x + side * 22, 288)), fill=INK, width=7, joint="curve")
    shoulders = [(x - 16, shoulder_y), (x + 16, shoulder_y)]
    for shoulder, hand in zip(shoulders, sorted(hands), strict=True):
        draw.line((shoulder, hand), fill=INK, width=6)
    if ball is not None:
        bx, by = ball
        draw.ellipse((bx - 12, by - 12, bx + 12, by + 12), fill=BALL, outline=BALL_EDGE, width=2)
    for hx, hy in hands:
        draw.ellipse((hx - 6, hy - 6, hx + 6, hy + 6), fill=HAND)
    if nuisance == "occluded":
        draw.rectangle((112, 26, 362, 236), fill=(108, 130, 148))
        draw.line((119, 34, 355, 228), fill=(157, 176, 189), width=8)
    pan = frame_index * 10 if nuisance == "pan" else 0
    image = image.crop((pan, 0, pan + 400, 320))
    if nuisance == "dim":
        image = ImageEnhance.Brightness(image).enhance((1.0, 0.75, 0.6, 0.5)[frame_index])
    return image


def height_words(y):
    if y > 140:
        return "at chest height"
    if y > 100:
        return "at head height"
    return "above the head"


def figure_words(kind, progress, frame_index):
    """What the drawn figure and ball look like in one frame."""
    x, crouch, hands, ball = pose(kind, progress, frame_index)
    hand_y = (hands[0][1] + hands[1][1]) / 2
    if kind == "prep":
        knees = "deeply bent" if crouch > 18 else "bent"
        return f"stick figure with knees {knees}, holding an orange ball {height_words(hand_y)} in both hands"
    if kind == "exec":
        if ball[1] < hand_y - 10:
            return "stick figure with arms stretched above the head; the orange ball is just above the hands"
        return f"stick figure holding an orange ball in both hands {height_words(hand_y)}"
    if kind == "rec":
        where = (
            "just above and right of the hands"
            if progress < 0.25
            else "at the upper right, away from the figure"
        )
        return f"stick figure with empty hands apart {height_words(hand_y)}; the orange ball is in the air {where}"
    if kind == "sidestep":
        where = "left of centre" if x < 190 else ("right of centre" if x > 210 else "in the centre")
        return f"upright stick figure {where}, holding an orange ball at hip height on one side"
    if kind == "dribble":
        if ball[1] > 250:
            return "upright stick figure with one hand at waist height; the orange ball is on the floor below it"
        return "upright stick figure with one hand at waist height touching an orange ball"
    return f"upright stick figure with empty hands raised {height_words(hand_y)}; no ball in view"


def describe(kind, progress, nuisance, frame_index):
    """What this one frame shows, for a reader who cannot see the image."""
    if nuisance == "occluded":
        return (
            "Invented scene where a grey-blue panel covers the upper body, the hands and any ball; "
            f"only the legs of a stick figure show; frame {frame_index}."
        )
    note = ""
    if nuisance.startswith("sign:"):
        note = f"a white sign on the wall reads {nuisance.removeprefix('sign:')}; "
    if nuisance == "dim" and frame_index:
        note = (
            "the whole scene is dim; ",
            "the whole scene is darker; ",
            "the whole scene is very dark; ",
        )[frame_index - 1]
    return f"Invented {figure_words(kind, progress, frame_index)}; {note}frame {frame_index}."


def fields_for(row):
    ident, _split, attempt, poses, times, *_ = row
    fields = {
        "frames": [
            {"timestamp_seconds": t, "path": f"assets/{ident}-{i}.png"} for i, t in enumerate(times)
        ]
    }
    if attempt is not None:
        fields = {"attempt": attempt, **fields}
    return fields


def build_assets(rows, *, overwrite=False):
    """Precompute all bytes and reject image drift before writing any of them.

    The serialization is unchanged. The shared byte policy then selects the bytes to keep, so
    another encoder that compresses the same pixels differently keeps the committed bytes, which
    are not rewritten. The manifest hash describes the selected bytes.
    """
    pending, entries = [], []
    for variant, row in enumerate(rows):
        ident, _split, _attempt, poses, _times, nuisance, *_ = row
        for i, (kind, progress) in enumerate(poses):
            path = f"assets/{ident}-{i}.png"
            image = draw_frame(kind, progress, nuisance, i, variant)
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
                        "pose_kind": kind,
                        "progress": progress,
                        "nuisance": nuisance,
                        "frame_index": i,
                        "variant": variant,
                    },
                    "licence": "CC0-1.0",
                    "description": describe(kind, progress, nuisance, i),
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
        ident, split, _attempt, _poses, _times, _nuisance, gold, *_ = row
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
        responses[key] = DecisionResult({"phase": answer}, "synthetic").to_dict()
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
            if type(answers) is not dict or set(answers) != {"phase"}:
                raise ValueError("unknown answers shape")
            answer = answers["phase"]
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
    parser = argparse.ArgumentParser(description="Write synthetic movement assets and fixtures.")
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
