"""Write assets/, assets-manifest.json and fixtures/ for recipe 80.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The screenshots are drawn here by ``hud_screen``, a scene of an invented, unbranded deck-building
game built from jev_cookbook.synthetic_images primitives (docs/synthetic-images.md): no real game,
brand, artwork, photograph or screenshot. Each example requests one HUD element (an energy meter,
a card, an action button or an enemy intent indicator), and its gold label is derived from what
was drawn: ``present`` with the element's box when it is drawn once, ``absent`` when it is not
drawn, and ``ambiguous`` when it is drawn more than once (the box of the first in reading order
is kept as the geometric reference, and every matching box is listed). The hard cases are an
absent element, two of the requested element, a look-alike of a different kind and a partly
covered element.

The responses are synthetic and deliberately imperfect: a presence ``Choice`` with a probability
per option, and the rectangle a ``Box`` returns, which exists even when the element is absent.
The replay keys come from the same ``build_request`` and ``build_questions`` the notebook uses,
and cover the images' bytes. See docs/fixtures.md and docs/vision.md.

Images are saved under the byte policy of docs/synthetic-images.md. Their bytes are part of the
replay key of each request that carries them, so if a regenerated picture differs from the file
that is already there this script stops and writes nothing more, unless ``--overwrite-assets``
accepts the change.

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
from fractions import Fraction
from pathlib import Path

from jev_cookbook import (
    BoxAnswer,
    ChoiceAnswer,
    DecisionResult,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

# The screen most rows start from; a row's scene overrides some of these keys.
BASE = {
    "hand": ["JAB", "BRACE", "SURGE"],
    "energy": 3,
    "potion": False,
    "button": "END TURN",
    "intents": ["ATTACK 7"],
    "relic": None,
    "cover": None,
}


def scene(seed, **changes):
    """The scene parameters of one screenshot: ``BASE`` with ``changes`` and a drawing seed."""
    unknown = set(changes) - set(BASE)
    if unknown:
        raise ValueError(f"unknown scene keys {sorted(unknown)}")
    return {**BASE, **changes, "seed": seed}


# (id, split, capture, element kind, element name, scene, presence probabilities (present,
# absent, ambiguous), the drawn object Jev's rectangle is around, that rectangle's pixel offsets
# from the object (left, top, right, bottom), the rectangle's confidence or None). Every row has a
# rectangle: the one request asks for it whether or not the element is there, and on an absent
# row it lands on a look-alike or another object, a rectangle the presence rule must discard.
ROWS = [
    ("v01", "validation", "H-1001", "card", "SURGE", scene(11, hand=["JAB", "SURGE", "BRACE"]),
     (0.92, 0.04, 0.04), "card_1", (2, 1, -1, 2), 0.95),
    ("v02", "validation", "H-1002", "energy_meter", None, scene(12),
     (0.90, 0.06, 0.04), "energy", (0, 0, 0, 0), 0.93),
    ("v03", "validation", "H-1003", "action_button", "END TURN", scene(13),
     (0.93, 0.04, 0.03), "button", (3, -2, -4, 3), 0.90),
    ("v04", "validation", "H-1004", "enemy_indicator", "ATTACK",
     scene(14, intents=["BLOCK 6", "ATTACK 9"]),
     (0.86, 0.06, 0.08), "enemy_1.intent", (-2, -2, 2, 2), 0.92),
    ("v05", "validation", "H-1005", "card", "SURGE", scene(15, hand=["SURGE", "JAB", "SURGE"]),
     (0.12, 0.04, 0.84), "card_2", (0, 0, 0, 0), 0.90),
    ("v06", "validation", "H-1006", "card", "PARRY", scene(16),
     (0.05, 0.90, 0.05), "card_2", (0, 0, 0, 0), 0.88),
    ("v07", "validation", "H-1007", "energy_meter", None, scene(17, energy=None, potion=True),
     (0.06, 0.88, 0.06), "potion", (0, 0, 0, 0), 0.90),
    ("v08", "validation", "H-1008", "action_button", "END TURN", scene(18, button="MAP"),
     (0.55, 0.40, 0.05), "button", (0, 0, 0, 0), 0.91),
    ("v09", "validation", "H-1009", "card", "SURGE",
     scene(19, hand=["BRACE", "SURGE", "VOLLEY"], cover="card_1"),
     (0.82, 0.10, 0.08), "card_1", (0, 0, -40, 0), 0.72),
    ("v10", "validation", "H-1010", "enemy_indicator", "ATTACK",
     scene(20, intents=["ATTACK 5", "ATTACK 8"]),
     (0.30, 0.05, 0.65), "enemy_0.intent", (0, 0, 0, 0), 0.85),
    ("v11", "validation", "H-1011", "enemy_indicator", "ATTACK", scene(21, intents=[]),
     (0.04, 0.92, 0.04), "player", (0, 0, 0, 0), 0.80),
    ("v12", "validation", "H-1012", "card", "VOLLEY",
     scene(22, hand=["JAB", "VOLLEY", "PARRY"], energy=2),
     (0.90, 0.05, 0.05), "card_2", (0, 0, 0, 0), 0.60),
    ("t01", "test", "H-2001", "card", "VOLLEY",
     scene(31, hand=["VOLLEY", "JAB", "BRACE"], energy=1),
     (0.90, 0.05, 0.05), "card_0", (2, 2, -2, -1), 0.94),
    ("t02", "test", "H-2002", "energy_meter", None, scene(32, energy=2),
     (0.88, 0.07, 0.05), "energy", (2, 2, -3, -1), 0.91),
    ("t03", "test", "H-2003", "action_button", "END TURN", scene(33),
     (0.92, 0.05, 0.03), "button", (0, 0, 0, 0), 0.93),
    ("t04", "test", "H-2004", "enemy_indicator", "ATTACK", scene(34, intents=["ATTACK 11"]),
     (0.85, 0.08, 0.07), "enemy_0.intent", (-3, -3, 3, 3), 0.65),
    ("t05", "test", "H-2005", "card", "JAB",
     scene(35, hand=["JAB", "SURGE", "JAB", "BRACE"]),
     (0.10, 0.05, 0.85), "card_0", (0, 0, 0, 0), 0.90),
    ("t06", "test", "H-2006", "card", "PARRY", scene(36, relic="PARRY"),
     (0.08, 0.86, 0.06), "relic", (0, 0, 0, 0), 0.87),
    ("t07", "test", "H-2007", "energy_meter", None, scene(37, energy=None, potion=True),
     (0.78, 0.18, 0.04), "potion", (0, 0, 0, 0), 0.90),
    ("t08", "test", "H-2008", "action_button", "END TURN", scene(38, button="MAP"),
     (0.07, 0.89, 0.04), "button", (0, 0, 0, 0), 0.92),
    ("t09", "test", "H-2009", "card", "SURGE",
     scene(39, hand=["SURGE", "PARRY", "JAB"], cover="card_0"),
     (0.80, 0.12, 0.08), "card_0", (0, 0, -40, 0), 0.80),
    ("t10", "test", "H-2010", "enemy_indicator", "ATTACK",
     scene(40, intents=["ATTACK 6", "ATTACK 10"]),
     (0.50, 0.06, 0.44), "enemy_1.intent", (0, 0, 0, 0), 0.86),
    ("t11", "test", "H-2011", "enemy_indicator", "ATTACK", scene(41, intents=[]),
     (0.05, 0.90, 0.05), "player", (0, 0, 0, 0), 0.82),
    ("t12", "test", "H-2012", "card", "BRACE", scene(42, hand=["BRACE", "VOLLEY", "JAB"]),
     (0.90, 0.05, 0.05), "card_1", (0, 0, 0, 0), 0.85),
    ("d01", "demo", "H-3001", "card", "SURGE",
     scene(51, hand=["JAB", "BRACE", "SURGE", "PARRY"]),
     (0.93, 0.04, 0.03), "card_2", (1, 2, -2, 1), 0.95),
    ("d02", "demo", "H-3002", "action_button", "END TURN", scene(52, button="MAP"),
     (0.04, 0.93, 0.03), "button", (0, 0, 0, 0), 0.97),
]  # fmt: skip


def hud_screen(*, hand, energy, potion, button, intents, relic, cover, seed):
    """An 800x450 HUD of an invented deck-building game, drawn from primitives.

    ``hand`` is the card titles left to right (one to five); ``energy`` the energy shown in the
    round meter at the bottom left, or None for a screen without the meter; ``potion`` draws a
    blue round potion slot at the top right, a look-alike of the meter; ``button`` the label of
    the bottom-right button, or None; ``intents`` the intent text above each enemy (zero to
    three); ``relic`` the word on a badge in the top bar, a look-alike of a card title; ``cover``
    the name of a card that a tooltip panel partly covers (40 percent of it, from the right).

    Objects: player, player_hp, enemy_i (+ .intent, .hp), energy, potion, card_i (+ .cost),
    button, relic and tooltip, each only when drawn. No existing game's art, names or layout is
    reproduced.
    """
    c = si.Canvas(800, 450, "navy", seed=seed)
    c.rect(0, 300, 800, 150, (40, 46, 68))
    c.rect(0, 0, 800, 36, "dark")
    c.text(12, 10, f"FLOOR {2 + seed % 5}", "white", 2, name="floor_label")
    c.text(620, 10, f"GOLD {40 + seed * 3}", "amber", 2, name="gold_label")
    if relic is not None:
        c.labelled_object(300, 4, 120, 28, "amber", name="relic", label=relic, text_colour="ink")
    c.labelled_object(80, 170, 90, 110, "teal", name="player", shape="ellipse")
    c.bar(70, 290, 110, 12, Fraction(4, 5), name="player_hp")
    for i, intent in enumerate(intents):
        x = 440 + i * 120
        shape = c.rng.choice(["ellipse", "triangle"])
        fill = c.rng.choice(["red", "purple", "pink"])
        c.labelled_object(x, 120, 100, 120, fill, name=f"enemy_{i}", shape=shape)
        c.text(x, 90, intent, "white", 2, name=f"enemy_{i}.intent")
        c.bar(x, 254, 100, 12, Fraction(c.rng.between(2, 10), 10), fill="red", name=f"enemy_{i}.hp")
    if energy is not None:
        c.ellipse(20, 330, 80, 80, "blue", outline="white", outline_width=3, name="energy")
        c.centered_text((26, 336, 94, 404), f"{energy}/3", "white", 3)
    if potion:
        c.ellipse(708, 44, 64, 64, "blue", outline="white", outline_width=3, name="potion")
        c.centered_text((714, 50, 766, 102), "HP", "white", 2)
    for i, title in enumerate(hand):
        x = 130 + i * 110
        c.rect(x, 300, 100, 140, "white", outline="ink", outline_width=2, name=f"card_{i}")
        cost = c.ellipse(x + 6, 306, 26, 26, "blue", name=f"card_{i}.cost")
        c.centered_text(cost, str(helpers.CARD_COSTS[title]), "white", 2)
        c.text(x + 8, 344, title, "ink", 2)
        c.text(x + 8, 372, f"DEAL {c.rng.between(3, 12)}", "dark", 1)
    if button is not None:
        c.button(676, 386, 112, 48, button, name="button")
    if cover is not None:
        c.occlude(cover, fraction=Fraction(2, 5), side="right", fill="dark", name="tooltip")
    return c.provenance(
        "build_fixtures.py:hud_screen",
        {
            "hand": hand,
            "energy": energy,
            "potion": potion,
            "button": button,
            "intents": intents,
            "relic": relic,
            "cover": cover,
            "seed": seed,
        },
    )


def image_path(ident):
    """Where the image of example ``ident`` is saved, relative to the recipe."""
    return f"assets/hud-{ident}.png"


def draw(row):
    """The canvas of one row."""
    return hud_screen(**row[5])


def matches(canvas, parameters, kind, name):
    """The drawn objects that fit the requested element, in reading order (top, then left)."""
    objects = canvas.objects
    if kind == "card":
        found = [
            objects[f"card_{i}"] for i, title in enumerate(parameters["hand"]) if title == name
        ]
    elif kind == "energy_meter":
        found = [objects["energy"]] if "energy" in objects else []
    elif kind == "action_button":
        found = [objects["button"]] if parameters["button"] == name else []
    elif kind == "enemy_indicator":
        found = [
            objects[f"enemy_{i}.intent"]
            for i, intent in enumerate(parameters["intents"])
            if intent.split()[0] == name
        ]
    else:
        raise ValueError(f"unknown element kind {kind!r}")
    return sorted(found, key=lambda drawn: (drawn.top, drawn.left))


def visible_box(canvas, parameters, drawn):
    """The normalized box of the part of ``drawn`` that can be seen. The Box question asks for
    the visible outer rectangle, so a card the tooltip covers from the right is cut at the
    tooltip's left edge; every other object is fully visible."""
    box = dict(drawn.box)
    cover = parameters["cover"]
    if cover is not None and canvas.objects[cover] is drawn:
        width, _height = canvas.size
        box["right"] = canvas.objects["tooltip"].left / width
    return box


def gold_label(canvas, row):
    """The gold label of one row, derived from what was drawn: the visible part of each fit."""
    found = matches(canvas, row[5], row[3], row[4])
    if not found:
        return {"presence": "absent", "target": si.absent_label(), "boxes": []}
    boxes = [visible_box(canvas, row[5], drawn) for drawn in found]
    return {
        "presence": "present" if len(found) == 1 else "ambiguous",
        "target": {"present": True, "box": boxes[0]},
        "boxes": boxes,
    }


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    A validation error or ``si.RegenerationMismatch`` leaves all destination PNGs unchanged.
    Installation is atomic per file, not a rollback transaction for later I/O failures."""
    images = []
    for row in rows:
        path = image_path(row[0])
        canvas = draw(row)
        description = (
            f"An invented deck-building game HUD with cards {', '.join(row[5]['hand'])} "
            f"(seed {row[5]['seed']})."
        )
        images.append((canvas, path, description))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
        if canvases is not None:
            canvases.append(canvas)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def _fields(row):
    ident, _split, capture, kind, name, parameters = row[:6]
    fields = {"capture": capture, "image": image_path(ident), "kind": kind}
    if name is not None:
        fields["name"] = name
    fields["game"] = {
        "energy": BASE["energy"] if parameters["energy"] is None else parameters["energy"]
    }
    return fields


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. A gold label is derived from what was drawn."""
    inputs, labels = [], []
    for index, row in enumerate(rows):
        ident, split = row[0], row[1]
        fields = _fields(row)
        state, assets = helpers.build_request(fields)
        key = replay_key(state, helpers.build_questions(fields), assets=assets)
        if keys is not None:
            keys.append(key)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            canvas = draw(row) if canvases is None else canvases[index]
            labels.append({"id": ident, "label": gold_label(canvas, row)})
    return inputs, labels


def answers_for(row, provenance: Provenance, *, canvas=None):
    """{question name: answer} for one row: the presence Choice and a rectangle around the object
    ``row`` names, moved by its offsets (the rectangle a model returns even when the element is
    absent)."""
    probabilities, shown, offsets, confidence = row[6:10]
    if canvas is None:
        canvas = draw(row)
    width, height = canvas.size
    left, top, right, bottom = (
        edge + offset for edge, offset in zip(canvas.objects[shown].pixels, offsets, strict=True)
    )
    box = {
        "top": top / height,
        "bottom": bottom / height,
        "left": left / width,
        "right": right / width,
    }
    options = dict(zip(helpers.PRESENCE_OPTIONS, probabilities, strict=True))
    return {
        "presence": ChoiceAnswer.from_probabilities(options, provenance),
        "location": BoxAnswer(box, confidence, provenance),
    }


def build_responses(rows, *, canvases=None, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    responses = {}
    for index, row in enumerate(rows):
        if keys is None:
            fields = _fields(row)
            state, assets = helpers.build_request(fields)
            key = replay_key(state, helpers.build_questions(fields), assets=assets)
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
        raise SystemExit("ROWS is empty: add examples to ROWS in build_fixtures.py")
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
