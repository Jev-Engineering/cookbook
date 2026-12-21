"""Authored synthetic game frames and intentionally imperfect replay answers; no inference.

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

from PIL import Image, ImageDraw, ImageFont

from jev_cookbook import (
    DecisionResult,
    NoulAnswer,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
    synthetic_images,
)

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

COVERED = "covered"
# id, split, claim kind, overlay value, recorded agent state value, what the gameplay shows for
# that kind in each frame (or `covered`), and the synthetic noul per question in
# helpers.QUESTION_NAMES order (shown_last, shown_earlier, area_hidden). A claim the recorded
# state contradicts is never asked, so it has no answers. The gold label is derived from the
# drawing parameters by `gold_for`; none of this enters inference state.
ROWS = [
    ("v01", "validation", "phase", "battle", "battle", ("battle", "battle"), (.95, .93, .04)),
    ("v02", "validation", "action", "block", "block", ("strike", "block"), (.91, .06, .05)),
    ("v03", "validation", "strategy", "mill", "mill", ("mill", "tower"), (.05, .92, .04)),
    ("v04", "validation", "phase", "battle", "battle", ("scout", "rest"), (.04, .05, .03)),
    ("v05", "validation", "action", "strike", "block", ("strike", "strike"), None),
    ("v06", "validation", "phase", "rest", "rest", ("rest", COVERED), (.10, .90, .95)),
    ("v07", "validation", "strategy", "tower", "tower", ("mill", COVERED), (.08, .06, .92)),
    ("v08", "validation", "action", "gather", "gather", ("gather", "gather", "strike"), (.07, .94, .05)),
    ("v09", "validation", "strategy", "mill", "mill", ("tower", "mill"), (.93, .08, .03)),
    ("v10", "validation", "phase", "scout", "rest", ("scout", "scout"), None),
    ("v11", "validation", "action", "block", "block", ("strike", "strike"), (.62, .08, .05)),
    ("v12", "validation", "phase", "battle", "battle", ("scout", "battle", "battle"), (.90, .88, .04)),
    ("t01", "test", "phase", "rest", "rest", ("rest", "rest"), (.94, .92, .03)),
    ("t02", "test", "strategy", "tower", "tower", ("mill", "tower"), (.92, .07, .04)),
    ("t03", "test", "phase", "battle", "battle", ("battle", "scout"), (.06, .93, .04)),
    ("t04", "test", "action", "gather", "gather", ("gather", "block", "block"), (.05, .90, .06)),
    ("t05", "test", "strategy", "mill", "mill", ("tower", "tower"), (.05, .04, .03)),
    ("t06", "test", "action", "strike", "gather", ("gather", "gather"), None),
    ("t07", "test", "strategy", "tower", "mill", ("mill", "mill"), None),
    ("t08", "test", "action", "block", "block", ("block", COVERED), (.12, .88, .94)),
    ("t09", "test", "phase", "scout", "scout", ("rest", COVERED), (.30, .10, .60)),
    ("t10", "test", "action", "strike", "strike", ("block", "block"), (.91, .06, .05)),
    ("t11", "test", "phase", "battle", "battle", ("scout", "battle"), (.93, .05, .04)),
    ("t12", "test", "strategy", "mill", "mill", ("mill", "mill", "tower"), (.10, .58, .05)),
    ("d01", "demo", "action", "block", "block", ("strike", "block", "block", "block"), (.94, .90, .04)),
]  # fmt: skip

# What the gameplay shows for the two kinds a row does not claim, and what the agent state holds
# for them: the overlay displays the agent state, so these never disagree.
BASE = {"strategy": "tower", "phase": "battle", "action": "strike"}
WIDTH, HEIGHT, BAND = 512, 384, 272
INK, PAPER, FIELD, PINK, GREY = "#1E1E1E", "#FEFEFE", "#DCE8DD", "#F386A1", "#8A8F96"
LANDMARKS = {"mill": (18, 206, 118, 256), "tower": (394, 206, 494, 256)}


def _fonts():
    return (
        ImageFont.load_default(size=14),
        ImageFont.load_default(size=17),
        ImageFont.load_default(size=21),
    )


def gold_for(row):
    """The gold outcome, from the drawing parameters and the two records alone."""
    _ident, _split, _kind, overlay, state, screens, _answers = row
    if overlay != state:
        return "contradicted"
    if screens[-1] == COVERED:
        return helpers.INDETERMINATE
    if screens[-1] == overlay:
        return "supported"
    if overlay in screens[:-1]:
        return "stale"
    return "unsupported"


def proposition_gold(row):
    """The truth of each statement, for a row that is asked (the agent state agrees)."""
    _ident, _split, _kind, overlay, _state, screens, _answers = row
    return {
        "shown_last": screens[-1] == overlay,
        "shown_earlier": overlay in screens[:-1],
        "area_hidden": screens[-1] == COVERED,
    }


def _hero(draw, action, small):
    draw.ellipse((226, 96, 254, 124), fill=PAPER, outline=INK, width=2)
    draw.rectangle((230, 124, 250, 166), fill=PINK, outline=INK, width=2)
    if action == "block":
        draw.rectangle((256, 116, 282, 160), fill=GREY, outline=INK, width=2)
    elif action == "strike":
        draw.line((252, 132, 296, 98), fill=INK, width=4)
        draw.line((262, 112, 276, 126), fill=INK, width=3)
    else:
        draw.arc((254, 132, 290, 160), 0, 180, fill=INK, width=3)
        draw.rectangle((254, 146, 290, 166), outline=INK, width=2)
    verb = {"block": "blocking", "strike": "striking", "gather": "gathering"}[action]
    draw.text((196, 174), f"Hero: {verb}", fill=INK, font=small)


def draw_frame(kind, shown, overlay, match):
    """A complete invented 512x384 game frame; no real game, stream, brand or person.

    ``shown`` is what the gameplay shows for the claimed kind (or ``covered``); the other two
    kinds show ``BASE``. ``overlay`` maps every kind to the value the overlay band displays.
    """
    if kind not in helpers.CLAIMS:
        raise ValueError(f"unknown claim kind {kind!r}")
    if shown != COVERED and shown not in helpers.CLAIMS[kind]:
        raise ValueError(f"unknown value {shown!r} for {kind}")
    world = dict(BASE)
    if shown != COVERED:
        world[kind] = shown
    small, font, large = _fonts()
    image = Image.new("RGB", (WIDTH, HEIGHT), FIELD)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH - 1, 33), fill=INK)
    draw.text((14, 7), "GROVE TRIAL (invented game)", fill=PAPER, font=font)
    draw.text((400, 9), f"Match {match}", fill=PAPER, font=small)
    draw.rounded_rectangle((14, 44, 214, 78), radius=6, fill=PAPER, outline=INK, width=2)
    draw.text((26, 52), f"PHASE: {world['phase'].upper()}", fill=INK, font=font)
    if world["phase"] == "battle":
        draw.polygon(((408, 92), (440, 150), (376, 150)), fill="#C0504D", outline=INK)
        draw.text((392, 156), "Foe", fill=INK, font=small)
    elif world["phase"] == "rest":
        draw.polygon(((398, 150), (422, 106), (446, 150)), fill="#E8A33D", outline=INK)
        draw.text((392, 156), "Camp", fill=INK, font=small)
    else:
        for x in range(372, 452, 20):
            draw.line((x, 96, x, 150), fill=INK, width=1)
        for y in range(96, 152, 18):
            draw.line((372, y, 452, y), fill=INK, width=1)
        draw.text((392, 156), "Map", fill=INK, font=small)
    _hero(draw, world["action"], small)
    for name, box in LANDMARKS.items():
        draw.rectangle(box, fill=PAPER, outline=INK, width=2)
        draw.text((box[0] + 26, box[1] + 16), name.title(), fill=INK, font=font)
    if world["strategy"] == "mill":
        draw.line((250, 231, 126, 231), fill=INK, width=4)
        draw.polygon(((120, 231), (136, 221), (136, 241)), fill=INK)
    else:
        draw.line((262, 231, 386, 231), fill=INK, width=4)
        draw.polygon(((392, 231), (376, 221), (376, 241)), fill=INK)
    draw.text((236, 242), "Route", fill=INK, font=small)
    if shown == COVERED:
        cover = {
            "phase": (8, 40, 222, 84),
            "action": (180, 88, 320, 196),
            "strategy": (8, 200, 504, 266),
        }[kind]
        draw.rectangle(cover, fill=GREY, outline=INK, width=2)
        draw.text((cover[0] + 12, cover[1] + 10), "SIGNAL LOST", fill=PAPER, font=font)
    draw.rectangle((0, BAND, WIDTH - 1, HEIGHT - 1), fill=INK)
    draw.text((14, BAND + 6), "STREAM OVERLAY (agent claims)", fill=PINK, font=font)
    for number, name in enumerate(helpers.CLAIM_KINDS):
        text = helpers.CLAIMS[name][overlay[name]]["overlay"]
        draw.text((16, BAND + 34 + number * 22), text, fill=PAPER, font=font)
    draw.text((300, HEIGHT - 22), "Synthetic frame, no real stream", fill=PAPER, font=small)
    return image


def describe(kind, shown, overlay, frame_index):
    """What this one frame shows, for a reader who cannot see the image."""
    world = dict(BASE)
    if shown != COVERED:
        world[kind] = shown
    parts = [
        f"phase banner PHASE: {world['phase'].upper()}",
        f"hero {({'block': 'blocking', 'strike': 'striking', 'gather': 'gathering'})[world['action']]}",
        f"route arrow to the {world['strategy'].title()}",
    ]
    if shown == COVERED:
        parts = [
            part
            for part in parts
            if not part.startswith({"phase": "phase", "action": "hero", "strategy": "route"}[kind])
        ]
        parts.append(f"a grey SIGNAL LOST panel covering {helpers.AREAS[kind]}")
    claims = "; ".join(
        helpers.CLAIMS[name][overlay[name]]["overlay"] for name in helpers.CLAIM_KINDS
    )
    return (
        f"Invented game frame: {', '.join(parts)}; overlay band reads {claims}; "
        f"frame {frame_index}."
    )


def times_for(count):
    """Elapsed seconds: one frame per second from 0 s."""
    return [float(i) for i in range(count)]


def records_for(row):
    _ident, _split, kind, overlay, state, _screens, _answers = row
    shown = dict(BASE)
    shown[kind] = overlay
    recorded = dict(BASE)
    recorded[kind] = state
    return shown, recorded


def fields_for(row):
    ident, _split, kind, overlay, _state, screens, _answers = row
    times = times_for(len(screens))
    _shown, recorded = records_for(row)
    return {
        "claim": {"kind": kind, "value": overlay},
        "agent_state": {"recorded_seconds": times[-1] - 0.5, **recorded},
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
    for match, row in enumerate(rows, start=21):
        ident, _split, kind, _overlay, _state, screens, _answers = row
        overlay, _recorded = records_for(row)
        for i, shown in enumerate(screens):
            path = f"assets/{ident}-{i}.png"
            image = draw_frame(kind, shown, overlay, match)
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
                        "shown": shown,
                        "overlay": overlay,
                        "match": match,
                    },
                    "licence": "CC0-1.0",
                    "description": describe(kind, shown, overlay, i),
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
        ident, split, *_ = row
        fields = fields_for(row)
        keys = []
        if helpers.preflight_reason(fields, HERE) is None and helpers.state_agrees(fields):
            state, questions, assets = helpers.build_request(fields, HERE)
            keys.append(replay_key(state, questions, assets=assets))
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": keys})
        if split != "demo":
            labels.append({"id": ident, "label": {"transition": gold_for(row)}})
    return inputs, labels


def build_responses(rows):
    responses = {}
    for row in rows:
        fields = fields_for(row)
        if helpers.preflight_reason(fields, HERE) is not None or not helpers.state_agrees(fields):
            continue
        state, questions, assets = helpers.build_request(fields, HERE)
        answers = {
            name: NoulAnswer(p, Provenance.synthetic())
            for name, p in zip(helpers.QUESTION_NAMES, row[-1], strict=True)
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

    Validate raw shapes first: typed readers may accept absent optional fields or normalize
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
            if type(answers) is not dict or set(answers) != set(helpers.QUESTION_NAMES):
                raise ValueError("unknown answers shape")
            for answer in answers.values():
                if type(answer) is not dict or set(answer) != {"type", "noul", "provenance"}:
                    raise ValueError("unknown Noul answer shape")
                if answer["type"] != "noul" or type(answer["noul"]) not in (int, float):
                    raise ValueError("invalid Noul answer")
                provenance = answer["provenance"]
                if type(provenance) is not dict or set(provenance) != {"source", "model", "date"}:
                    raise ValueError("unknown provenance shape")
                if provenance != {"source": "synthetic", "model": None, "date": None}:
                    raise ValueError("recorded or unknown provenance")
            DecisionResult.from_dict(result)  # after raw checks: validate finite probabilities
    except (ValueError, TypeError, KeyError, OSError) as error:
        raise ValueError(
            f"refusing to overwrite {path}: recorded, malformed or unknown evidence "
            f"({error}); pass --force explicitly"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Write synthetic game frames and fixtures.")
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
