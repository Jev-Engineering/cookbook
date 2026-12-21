"""Authored synthetic app screenshots and intentionally imperfect replay answers; no inference.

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

# id, split, intent, screen per frame, gold, synthetic noul per question in
# helpers.QUESTION_NAMES order (intended_after, intended_before, other_change, area_hidden).
# These drawing parameters and gold labels never enter inference state or baseline inputs.
ROWS = [
    ("v01", "validation", "open_export", ("base", "dialog"), "intended_change", (.96, .03, .06, .03)),
    ("v02", "validation", "save_notifications", ("off", "saved"), "intended_change", (.93, .05, .08, .04)),
    ("v03", "validation", "tick_task", ("unticked", "ticked"), "intended_change", (.78, .08, .12, .05)),
    ("v04", "validation", "open_export", ("base", "base"), "no_change", (.04, .03, .05, .02)),
    ("v05", "validation", "open_export", ("base", "banner"), "other_change", (.07, .03, .94, .04)),
    ("v06", "validation", "save_notifications", ("off", "loading"), "other_change", (.12, .04, .88, .06)),
    ("v07", "validation", "open_export", ("dialog", "dialog"), "no_change", (.97, .95, .05, .03)),
    ("v08", "validation", "open_export", ("base", "covered"), "indeterminate", (.10, .03, .70, .93)),
    ("v09", "validation", "save_notifications", ("off", "loading", "saved"), "intended_change", (.91, .04, .10, .04)),
    ("v10", "validation", "tick_task", ("unticked", "unticked"), "no_change", (.64, .06, .09, .04)),
    ("v11", "validation", "tick_task", ("unticked", "wrong_ticked"), "other_change", (.20, .06, .85, .05)),
    ("v12", "validation", "save_notifications", ("off", "covered"), "indeterminate", (.30, .05, .40, .90)),
    ("t01", "test", "open_export", ("base", "dialog"), "intended_change", (.95, .04, .07, .03)),
    ("t02", "test", "save_notifications", ("off", "saved"), "intended_change", (.94, .04, .06, .05)),
    ("t03", "test", "tick_task", ("unticked", "ticked"), "intended_change", (.70, .07, .10, .05)),
    ("t04", "test", "open_export", ("base", "base"), "no_change", (.05, .04, .06, .03)),
    ("t05", "test", "tick_task", ("unticked", "unticked"), "no_change", (.06, .05, .08, .04)),
    ("t06", "test", "open_export", ("base", "banner"), "other_change", (.06, .03, .92, .04)),
    ("t07", "test", "save_notifications", ("off", "loading"), "other_change", (.90, .04, .15, .05)),
    ("t08", "test", "open_export", ("dialog", "dialog"), "no_change", (.96, .94, .04, .03)),
    ("t09", "test", "open_export", ("base", "covered"), "indeterminate", (.08, .03, .75, .92)),
    ("t10", "test", "save_notifications", ("off", "loading", "saved"), "intended_change", (.92, .05, .09, .04)),
    ("t11", "test", "tick_task", ("unticked", "wrong_ticked"), "other_change", (.15, .05, .90, .04)),
    ("t12", "test", "save_notifications", ("off", "covered"), "indeterminate", (.35, .05, .55, .40)),
    ("d01", "demo", "save_notifications", ("off", "loading", "loading", "saved"), None, (.93, .04, .07, .04)),
]  # fmt: skip

WIDTH, HEIGHT = 512, 384
INK, PAPER, PANEL, PINK, GREY = "#1E1E1E", "#FEFEFE", "#F2F2F2", "#F386A1", "#DEDEDE"
TASKS = ("Send invoices", "Book venue", "Order supplies")
SCREENS = {
    "open_export": ("base", "dialog", "banner", "covered"),
    "save_notifications": ("off", "loading", "saved", "covered"),
    "tick_task": ("unticked", "ticked", "wrong_ticked"),
}


def _fonts():
    return (
        ImageFont.load_default(size=15),
        ImageFont.load_default(size=18),
        ImageFont.load_default(size=23),
    )


def _tick(draw, box):
    left, top, right, bottom = box
    draw.line((left + 4, top + 10, left + 8, bottom - 4), fill=INK, width=3)
    draw.line((left + 8, bottom - 4, right - 3, top + 4), fill=INK, width=3)


def draw_screen(intent, screen, workspace):
    """A complete invented 512x384 app screen; no browser, real account or third-party design."""
    if screen not in SCREENS[intent]:
        raise ValueError(f"unknown screen {screen!r} for {intent}")
    small, font, large = _fonts()
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH - 1, 49), fill=INK)
    draw.text((22, 13), "PAPER DESK", fill=PAPER, font=large)
    draw.text((340, 18), f"Workspace {workspace}", fill=PAPER, font=small)
    if intent == "open_export":
        draw.text((24, 66), "Reports", fill=INK, font=large)
        draw.rounded_rectangle((24, 112, 487, 244), radius=8, fill=PANEL)
        draw.text((40, 130), "Monthly overview", fill=INK, font=font)
        draw.text((40, 163), "Your report is ready to preview.", fill=INK, font=small)
        draw.rounded_rectangle((38, 194, 239, 228), radius=6, fill=PINK)
        draw.text((52, 201), "Export report", fill=INK, font=font)
        if screen == "banner":
            draw.rectangle((24, 318, 487, 350), fill=GREY)
            draw.text((40, 324), "New help article available", fill=INK, font=font)
        if screen == "dialog":
            draw.rectangle((64, 88, 447, 314), fill=PAPER, outline=INK, width=3)
            draw.text((88, 113), "Export report", fill=INK, font=large)
            draw.text((88, 164), "Choose a format", fill=INK, font=font)
            draw.rounded_rectangle((88, 198, 420, 237), radius=5, outline="#777777", width=2)
            draw.text((102, 206), "PDF document", fill=INK, font=font)
            draw.rounded_rectangle((280, 261, 421, 298), radius=5, fill=PINK)
            draw.text((302, 270), "Continue", fill=INK, font=font)
        if screen == "covered":
            draw.rectangle((42, 80, 469, 325), fill=GREY, outline="#777777", width=2)
            draw.text((122, 190), "Loading workspace", fill=INK, font=large)
    elif intent == "save_notifications":
        draw.text((24, 66), "Settings", fill=INK, font=large)
        draw.rounded_rectangle((24, 112, 487, 304), radius=8, fill=PANEL)
        draw.text((40, 131), "Notifications", fill=INK, font=large)
        on = screen != "off"
        draw.rounded_rectangle((357, 128, 456, 165), radius=18, fill=PINK if on else GREY)
        knob = 416 if on else 361
        draw.ellipse((knob, 132, knob + 34, 161), fill=PAPER, outline=INK)
        draw.text((41, 182), "Enabled" if on else "Disabled", fill=INK, font=font)
        status = {"off": "Saved: disabled", "loading": "Saving...", "saved": "Saved: enabled"}
        draw.text((41, 217), status.get(screen, "Saving..."), fill=INK, font=font)
        draw.rounded_rectangle((350, 255, 460, 290), radius=5, fill=PINK)
        draw.text((382, 263), "Save", fill=INK, font=font)
        if screen == "covered":
            draw.rectangle((16, 100, 495, 316), fill=GREY, outline="#777777", width=2)
            draw.text((150, 196), "Syncing settings", fill=INK, font=large)
    else:
        draw.text((24, 66), "Tasks", fill=INK, font=large)
        draw.rounded_rectangle((24, 112, 487, 280), radius=8, fill=PANEL)
        ticked = {"ticked": 0, "wrong_ticked": 1}.get(screen)
        for row, name in enumerate(TASKS):
            top = 145 + row * 40
            box = (40, top, 60, top + 20)
            draw.rectangle(box, fill=PAPER, outline=INK, width=2)
            if row == ticked:
                _tick(draw, box)
            draw.text((74, top), name, fill=INK, font=font)
    draw.text((24, 362), "Synthetic interface - no browser is connected", fill=INK, font=small)
    return image


def describe(intent, screen, frame_index):
    """What this one screenshot shows, for a reader who cannot see the image."""
    text = {
        ("open_export", "base"): "a Reports page with an Export report button and no dialog",
        ("open_export", "dialog"): (
            "a Reports page with an open Export report dialog offering PDF document"
        ),
        ("open_export", "banner"): (
            "a Reports page with no dialog and a grey banner reading New help article available"
        ),
        ("open_export", "covered"): (
            "a Reports page whose middle is covered by a grey Loading workspace panel"
        ),
        ("save_notifications", "off"): "a Notifications panel, switch off, reading Saved: disabled",
        ("save_notifications", "loading"): "a Notifications panel, switch on, reading Saving...",
        ("save_notifications", "saved"): "a Notifications panel, switch on, reading Saved: enabled",
        ("save_notifications", "covered"): (
            "a Settings page whose Notifications panel is covered by a grey Syncing settings panel"
        ),
        ("tick_task", "unticked"): "a task list of three items, no check box ticked",
        ("tick_task", "ticked"): "a task list of three items, Send invoices ticked",
        ("tick_task", "wrong_ticked"): "a task list of three items, Book venue ticked",
    }[(intent, screen)]
    return f"Invented app screenshot: {text}; frame {frame_index}."


def times_for(count):
    """Elapsed seconds: one screenshot at 0 s, the action at 0.4 s, the rest after it."""
    return [0.0] + [round(1.0 + 0.6 * i, 1) for i in range(count - 1)]


def fields_for(row):
    ident, _split, intent, screens, *_ = row
    return {
        "action": {"id": f"act-{ident}", "intent": intent, "timestamp_seconds": 0.4},
        "frames": [
            {"timestamp_seconds": t, "path": f"assets/{ident}-{i}.png"}
            for i, t in enumerate(times_for(len(screens)))
        ],
    }


def build_assets(rows, *, overwrite=False):
    """Precompute all bytes and reject image drift before writing any of them.

    The serialization is unchanged. The shared byte policy then selects the bytes to keep, so
    another encoder that compresses the same pixels differently keeps the committed bytes, which
    are not rewritten. The manifest hash describes the selected bytes.
    """
    pending, entries = [], []
    for workspace, row in enumerate(rows, start=11):
        ident, _split, intent, screens, *_ = row
        for i, screen in enumerate(screens):
            path = f"assets/{ident}-{i}.png"
            image = draw_screen(intent, screen, workspace)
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
                    "generator": "build_fixtures.py:draw_screen",
                    "parameters": {"intent": intent, "screen": screen, "workspace": workspace},
                    "licence": "CC0-1.0",
                    "description": describe(intent, screen, i),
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
        ident, split, _intent, _screens, gold, _answers = row
        fields = fields_for(row)
        keys = []
        if helpers.preflight_reason(fields, HERE) is None:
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
        if helpers.preflight_reason(fields, HERE) is not None:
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
    parser = argparse.ArgumentParser(description="Write synthetic screenshots and fixtures.")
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
