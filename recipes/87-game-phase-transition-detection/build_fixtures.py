"""Authored synthetic game screens and intentionally imperfect replay answers; no inference.

Default regeneration keeps the cookbook scaffold contract: preflight image drift first,
regenerate assets/manifest/inputs/labels, then protect recorded or unknown responses.
Use --preserve-all-on-refusal to validate both responses and images before any writes.
That preflight is not a filesystem transaction and cannot protect against later I/O failure.

The game is invented for this recipe: an unnamed tile skirmish drawn from rectangles, circles and
polygons, with no text, logo or artwork from any real game.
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

# id, split, screen per frame, gold, synthetic winner per frame, top probability per frame.
# A screen is a phase ("combat"), the pause menu over a phase ("menu:combat"), a phase with a
# bright hit flash ("combat+flash"), or a half-finished fade between two phases
# ("fade:combat:rewards"). These drawing parameters never enter inference state or baseline inputs.
ROWS = [
    ("v01", "validation", ("map", "combat", "combat"), "map_to_combat",
     ("map", "combat", "combat"), (.93, .90, .92)),
    ("v02", "validation", ("combat", "combat", "rewards"), "combat_to_rewards",
     ("combat", "combat", "rewards"), (.91, .89, .94)),
    ("v03", "validation", ("rewards", "map", "map"), "rewards_to_map",
     ("rewards", "map", "map"), (.90, .92, .88)),
    ("v04", "validation", ("combat", "combat+flash", "combat"), "unchanged",
     ("combat", "combat", "combat"), (.88, .80, .90)),
    ("v05", "validation", ("map", "map", "map"), "unchanged",
     ("map", "map", "map"), (.94, .93, .95)),
    ("v06", "validation", ("combat", "menu:combat", "menu:combat"), "combat_to_menu",
     ("combat", "menu", "menu"), (.92, .86, .87)),
    ("v07", "validation", ("menu:map", "menu:map", "map"), "menu_to_map",
     ("menu", "menu", "map"), (.85, .84, .91)),
    ("v08", "validation", ("combat", "fade:combat:rewards", "rewards"), "combat_to_rewards",
     ("combat", "uncertain", "rewards"), (.90, .70, .92)),
    ("v09", "validation", ("combat", "combat", "fade:combat:rewards"), "indeterminate",
     ("combat", "combat", "uncertain"), (.92, .90, .66)),
    ("v10", "validation", ("map", "map", "rewards"), "map_to_rewards",
     ("map", "map", "rewards"), (.91, .90, .89)),
    ("v11", "validation", ("rewards", "rewards", "map"), "rewards_to_map",
     ("rewards", "rewards", "combat"), (.88, .86, .55)),
    ("v12", "validation", ("combat", "combat", "combat"), "unchanged",
     ("combat", "rewards", "rewards"), (.90, .60, .62)),
    ("t01", "test", ("map", "combat", "combat"), "map_to_combat",
     ("map", "combat", "combat"), (.92, .91, .90)),
    ("t02", "test", ("combat", "rewards", "rewards"), "combat_to_rewards",
     ("combat", "rewards", "rewards"), (.90, .93, .91)),
    ("t03", "test", ("rewards", "rewards", "map"), "rewards_to_map",
     ("rewards", "rewards", "map"), (.89, .88, .93)),
    ("t04", "test", ("combat", "combat+flash", "combat"), "unchanged",
     ("combat", "combat", "combat"), (.87, .78, .89)),
    ("t05", "test", ("map", "menu:map", "menu:map"), "map_to_menu",
     ("map", "menu", "menu"), (.91, .84, .86)),
    ("t06", "test", ("menu:combat", "combat", "combat"), "menu_to_combat",
     ("menu", "combat", "combat"), (.86, .90, .92)),
    ("t07", "test", ("combat", "fade:combat:rewards", "rewards"), "combat_to_rewards",
     ("combat", "uncertain", "rewards"), (.91, .72, .90)),
    ("t08", "test", ("map", "map", "fade:map:combat"), "indeterminate",
     ("map", "map", "combat"), (.93, .92, .74)),
    ("t09", "test", ("combat", "combat", "map"), "combat_to_map",
     ("combat", "combat", "map"), (.92, .91, .90)),
    ("t10", "test", ("rewards", "rewards", "rewards"), "unchanged",
     ("rewards", "rewards", "rewards"), (.90, .91, .89)),
    ("t11", "test", ("menu:rewards", "menu:rewards", "rewards"), "menu_to_rewards",
     ("menu", "menu", "rewards"), (.84, .86, .65)),
    ("t12", "test", ("combat", "combat", "fade:combat:rewards"), "indeterminate",
     ("combat", "combat", "uncertain"), (.90, .90, .68)),
    ("d01", "demo", ("combat", "menu:combat", "combat", "menu:combat", "combat"), None,
     ("combat", "combat", "combat"), (.93, .91, .92)),
]  # fmt: skip

WIDTH, HEIGHT = 400, 320
BACKGROUND = (28, 31, 42)


def _bar(draw, phase):
    draw.rectangle(helpers.STATUS_BAR[:2] + (WIDTH - 1, helpers.STATUS_BAR[3] - 1),
                   fill=helpers.BAR_COLOURS[phase])  # fmt: skip


def _combat(draw, frame_index, variant):
    hero_hp = 0.9 - 0.12 * frame_index - 0.01 * (variant % 5)
    foe_hp = 0.8 - 0.2 * frame_index + 0.01 * (variant % 7)
    shift = 6 * frame_index
    draw.rectangle((70, 130 + variant % 9, 130, 210 + variant % 9), fill=(70, 120, 190))
    draw.ellipse((250 - shift, 120, 330 - shift, 200), fill=(150, 70, 120))
    for left, value in ((60, hero_hp), (240 - shift, foe_hp)):
        draw.rectangle((left, 100, left + 90, 110), fill=(60, 60, 66))
        draw.rectangle((left, 100, left + int(90 * max(value, 0.05)), 110), fill=(90, 190, 100))
    draw.rectangle((0, 262, WIDTH - 1, HEIGHT - 1), fill=(48, 52, 66))
    for i in range(3):
        x = 140 + 60 * i
        draw.ellipse((x, 274, x + 36, 310), fill=(205, 180, 90) if i == frame_index % 3 else
                     (120, 126, 140))  # fmt: skip


def _map(draw, frame_index, variant):
    nodes = [
        (60 + 70 * col + (variant * 7 + row * 13) % 18, 70 + 70 * row + (variant * 5 + col) % 15)
        for row in range(3)
        for col in range(5)
    ]
    for i, (x, y) in enumerate(nodes):
        if i % 5 < 4:
            draw.line((x, y, *nodes[i + 1]), fill=(96, 104, 120), width=3)
        if i < 10:
            draw.line((x, y, *nodes[i + 5]), fill=(96, 104, 120), width=3)
    selected = (variant + frame_index * 2) % len(nodes)
    for i, (x, y) in enumerate(nodes):
        colour = (230, 210, 110) if i == selected else (150, 160, 176)
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=colour)
        if i == selected:
            draw.ellipse((x - 16, y - 16, x + 16, y + 16), outline=(230, 210, 110), width=3)


def _rewards(draw, frame_index, variant):
    dx = 2 * (variant % 11) - 10
    draw.rectangle((70 + dx, 60, 330 + dx, 280), fill=(70, 66, 84), outline=(186, 150, 54), width=4)
    gems = ((90, 200, 230), (220, 90, 110), (130, 210, 120))
    gems = gems[variant % 3 :] + gems[: variant % 3]
    for i in range(3):
        left = 92 + 76 * i + dx
        draw.rectangle((left, 92, left + 62, 170), fill=(46, 44, 58), outline=(140, 130, 160),
                       width=2)  # fmt: skip
        lift = 4 if i == (variant + frame_index) % 3 else 0
        cx, cy = left + 31, 131 - lift
        draw.polygon([(cx, cy - 22), (cx + 18, cy), (cx, cy + 22), (cx - 18, cy)], fill=gems[i])
    draw.rounded_rectangle((140 + dx, 208, 260 + dx, 248), radius=10, fill=(80, 170, 100))


DRAWERS = {"combat": _combat, "map": _map, "rewards": _rewards}


def draw_phase(phase, frame_index, variant):
    background = tuple(min(255, c + variant % 6) for c in BACKGROUND)
    image = Image.new("RGB", (WIDTH, HEIGHT), background)
    draw = ImageDraw.Draw(image)
    DRAWERS[phase](draw, frame_index, variant)
    _bar(draw, phase)
    return image


def draw_menu(paused, frame_index, variant):
    """The pause menu: the paused screen dimmed, its own status bar and a centred panel."""
    image = ImageEnhance.Brightness(draw_phase(paused, frame_index, variant)).enhance(0.4)
    draw = ImageDraw.Draw(image)
    _bar(draw, "menu")
    draw.rectangle((120, 70, 280, 270), fill=(52, 46, 72), outline=(104, 78, 150), width=4)
    for row in range(4):
        top = 92 + 44 * row
        colour = (150, 130, 200) if row == frame_index % 4 else (92, 86, 116)
        draw.rectangle((140, top, 260, top + 26), fill=colour)
    return image


def draw_screen(screen, frame_index, variant):
    if screen.startswith("fade:"):
        _, before, after = screen.split(":")
        return Image.blend(
            draw_screen(before, frame_index, variant), draw_screen(after, frame_index, variant), 0.5
        )
    if screen.startswith("menu:"):
        return draw_menu(screen.split(":")[1], frame_index, variant)
    phase, _, nuisance = screen.partition("+")
    image = draw_phase(phase, frame_index, variant)
    if nuisance == "flash":
        image = Image.blend(image, Image.new("RGB", image.size, (255, 255, 255)), 0.45)
    return image


SHOWS = {
    "combat": "an encounter: a blue square figure and a purple round figure with health bars, "
    "and a row of three round action buttons",
    "map": "a route map: a grid of connected round nodes with one node ringed in yellow",
    "rewards": "a rewards panel with three gem slots and a green collect button",
}


def describe(screen, frame_index):
    """What this one frame shows, for a reader who cannot see the image."""
    if screen.startswith("fade:"):
        _, before, after = screen.split(":")
        return (
            f"Invented game screen half-way through a fade: {SHOWS[before]} and {SHOWS[after]} "
            f"show at once, each at half strength, so no single phase shows; frame {frame_index}."
        )
    if screen.startswith("menu:"):
        return (
            "Invented game screen with the pause menu open: a purple status bar and a centred "
            f"panel of four menu rows over a dimmed screen behind it; frame {frame_index}."
        )
    phase, _, nuisance = screen.partition("+")
    flash = ", the whole screen washed pale by a bright flash" if nuisance == "flash" else ""
    return f"Invented game screen showing {SHOWS[phase]}{flash}; frame {frame_index}."


def fields_for(row):
    ident, _split, screens, *_ = row
    times = [12.0 + i * 0.6 for i in range(len(screens))]
    return {
        "frames": [
            {"timestamp_seconds": round(t, 2), "path": f"assets/{ident}-{i}.png"}
            for i, t in enumerate(times)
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
        ident, _split, screens, *_ = row
        for i, screen in enumerate(screens):
            path = f"assets/{ident}-{i}.png"
            image = draw_screen(screen, i, variant)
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
                    "parameters": {"screen": screen, "frame_index": i, "variant": variant},
                    "licence": "CC0-1.0",
                    "description": describe(screen, i),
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
        ident, split, _screens, gold, *_ = row
        fields = fields_for(row)
        keys = []
        if helpers.preflight_reason(fields) is None:
            state, questions, assets = helpers.build_request(fields, HERE)
            keys.append(replay_key(state, questions, assets=assets))
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": keys})
        if gold is not None:
            labels.append({"id": ident, "label": {"transition": gold}})
    return inputs, labels


def synthetic_answer(winner, top):
    others = (1 - top) / (len(helpers.OPTIONS) - 1)
    probabilities = {option: top if option == winner else others for option in helpers.OPTIONS}
    return ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())


def build_responses(rows):
    responses = {}
    for row in rows:
        fields = fields_for(row)
        if helpers.preflight_reason(fields) is not None:
            continue
        state, questions, assets = helpers.build_request(fields, HERE)
        winners, tops = row[-2:]
        answers = {
            name: synthetic_answer(winner, top)
            for name, winner, top in zip(questions, winners, tops, strict=True)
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


def _check_answer(answer):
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
            if type(answers) is not dict or set(answers) != set(helpers.question_names()):
                raise ValueError("unknown answers shape")
            for answer in answers.values():
                _check_answer(answer)
            # After raw checks: validate finite probabilities and the confidence formula.
            DecisionResult.from_dict(result)
    except (ValueError, TypeError, KeyError, OSError) as error:
        raise ValueError(
            f"refusing to overwrite {path}: recorded, malformed or unknown evidence "
            f"({error}); pass --force explicitly"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Write synthetic game screens and fixtures.")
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
