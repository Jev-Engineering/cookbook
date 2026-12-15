"""Write assets/, assets-manifest.json and fixtures/ for recipe 68.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are an invented app screen drawn here with jev_cookbook.synthetic_images
(docs/synthetic-images.md): no real application, brand, person or captured screen, and no
product name at all. ``app_screen`` draws the screen from one of five bases (the values in its
fields) and applies the named changes of ``helpers.CHANGES`` and ``helpers.HELP_STYLES`` to it.
The gold label of a screenshot is read from the changes that were drawn (``helpers.gold_label``),
never typed in beside the example; low contrast is read from the contrast ratio of the colours
the help text was drawn in. The responses are synthetic and deliberately imperfect. The replay
keys come from the same ``build_request`` and ``build_questions`` the notebook uses, and cover
the images' bytes. See docs/fixtures.md and docs/vision.md.

Each split has its own bases (validation a and b, test c and d, the demo e), and every screenshot
carries its own capture stamp, so no two screenshots have the same bytes and no picture is shared
between the scored splits.

Images are saved under the byte policy of docs/synthetic-images.md. Their bytes are part of the
replay key of each request that carries them, so if a regenerated picture differs from the file that is already there this script
stops and writes nothing more, unless ``--overwrite-assets`` accepts the change.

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
from pathlib import Path

from jev_cookbook import (
    DecisionResult,
    NoulAnswer,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)
QUESTIONS = helpers.build_questions()

CLIP, LOW, CROWD, OVER = helpers.CLIPPING, helpers.LOW_CONTRAST, helpers.CROWDING, helpers.OVERLAP

# (id, split, capture identifier, base, the changes drawn, answer overrides)
# The overrides replace the default stored answer of a concern with a probability of yes. Every
# other answer comes from the defaults in ``answers_for``. Several are wrong on purpose, so the
# evaluation has errors to find.
ROWS = [
    ("v01", "validation", "A-1001", "a", (), {}),
    ("v02", "validation", "A-1002", "b", ("title_ellipsis", "chips_compact"), {CLIP: 0.62}),
    ("v03", "validation", "A-1003", "a", ("help_tinted", "badge_beside_field"), {OVER: 0.41}),
    ("v04", "validation", "A-1004", "b", ("help_on_accent",), {LOW: 0.36}),
    ("v05", "validation", "A-1005", "a", ("title_clipped",), {}),
    ("v06", "validation", "A-1006", "b", ("help_muted",), {LOW: 0.67}),
    ("v07", "validation", "A-1007", "a", ("buttons_crowded",), {}),
    ("v08", "validation", "A-1008", "b", ("tooltip_over_field",), {}),
    ("v09", "validation", "A-1009", "a", ("value_clipped", "help_faint"), {}),
    ("v10", "validation", "A-1010", "b", ("title_clipped", "chips_crowded"), {CROWD: 0.45}),
    ("v11", "validation", "A-1011", "a", ("value_clipped", "badge_over_value"), {}),
    ("v12", "validation", "A-1012", "b", ("help_muted", "buttons_crowded"), {}),
    ("v13", "validation", "A-1013", "a", ("help_faint", "tooltip_over_field"), {OVER: 0.6}),
    ("v14", "validation", "A-1014", "b", ("chips_crowded", "badge_over_value"), {}),
    (
        "v15",
        "validation",
        "A-1015",
        "a",
        ("title_clipped", "help_muted", "buttons_crowded"),
        {},
    ),
    (
        "v16",
        "validation",
        "A-1016",
        "b",
        ("value_clipped", "help_faint", "tooltip_over_field"),
        {CLIP: 0.44},
    ),
    (
        "v17",
        "validation",
        "A-1017",
        "a",
        ("title_clipped", "chips_crowded", "badge_over_value"),
        {},
    ),
    (
        "v18",
        "validation",
        "A-1018",
        "b",
        ("help_muted", "buttons_crowded", "tooltip_over_field"),
        {},
    ),
    (
        "v19",
        "validation",
        "A-1019",
        "a",
        ("value_clipped", "help_faint", "chips_crowded", "badge_over_value"),
        {},
    ),
    (
        "v20",
        "validation",
        "A-1020",
        "b",
        ("title_ellipsis", "help_faint", "chips_compact"),
        {CROWD: 0.38},
    ),
    ("t01", "test", "A-2001", "c", (), {}),
    ("t02", "test", "A-2002", "d", ("title_ellipsis", "badge_beside_field"), {CLIP: 0.35}),
    ("t03", "test", "A-2003", "c", ("help_on_accent", "chips_compact"), {LOW: 0.88}),
    ("t04", "test", "A-2004", "d", ("help_tinted",), {}),
    ("t05", "test", "A-2005", "c", ("value_clipped",), {}),
    ("t06", "test", "A-2006", "d", ("help_faint",), {}),
    ("t07", "test", "A-2007", "c", ("chips_crowded",), {CROWD: 0.57}),
    ("t08", "test", "A-2008", "d", ("badge_over_value",), {}),
    ("t09", "test", "A-2009", "c", ("title_clipped", "help_muted"), {LOW: 0.42}),
    ("t10", "test", "A-2010", "d", ("value_clipped", "buttons_crowded"), {}),
    ("t11", "test", "A-2011", "c", ("title_clipped", "tooltip_over_field"), {}),
    ("t12", "test", "A-2012", "d", ("help_faint", "chips_crowded"), {}),
    ("t13", "test", "A-2013", "c", ("help_muted", "badge_over_value"), {}),
    ("t14", "test", "A-2014", "d", ("buttons_crowded", "tooltip_over_field"), {OVER: 0.64}),
    ("t15", "test", "A-2015", "c", ("value_clipped", "help_faint", "chips_crowded"), {}),
    ("t16", "test", "A-2016", "d", ("title_clipped", "help_muted", "badge_over_value"), {}),
    (
        "t17",
        "test",
        "A-2017",
        "c",
        ("value_clipped", "buttons_crowded", "tooltip_over_field"),
        {},
    ),
    ("t18", "test", "A-2018", "d", ("help_faint", "chips_crowded", "badge_over_value"), {}),
    (
        "t19",
        "test",
        "A-2019",
        "c",
        ("title_clipped", "help_muted", "buttons_crowded", "tooltip_over_field"),
        {},
    ),
    (
        "t20",
        "test",
        "A-2020",
        "d",
        ("title_ellipsis", "buttons_crowded", "badge_beside_field"),
        {},
    ),
    ("d01", "demo", "A-3001", "e", ("title_clipped", "help_faint", "badge_over_value"), {}),
]

# Default stored answers. A concern that is true gets a probability of yes from PRESENT, one that
# is false from ABSENT, each picked by the row's position so the values vary.
PRESENT = (0.93, 0.86, 0.9, 0.84, 0.95)
ABSENT = (0.06, 0.11, 0.08, 0.13, 0.04, 0.09)

# The values each base screen shows: (display name, phone, team, the team's long name). The names
# are invented initials and surnames for a demo account, not people; the phone numbers use the
# 555 01xx range set aside for fiction.
BASES = {
    "a": ("JO PARK", "555 0142", "NORTH DESK", "NORTHERN REGION SUPPORT DESK"),
    "b": ("RI TANAKA", "555 0178", "WEST DESK", "WESTERN REGION SUPPORT DESK"),
    "c": ("MO EVANS", "555 0113", "SOUTH DESK", "SOUTHERN REGION SUPPORT DESK"),
    "d": ("LU SANTOS", "555 0196", "EAST DESK", "EASTERN REGION SUPPORT DESK"),
    "e": ("KAI DIAZ", "555 0127", "HARBOUR DESK", "HARBOUR REGION SUPPORT DESK"),
}

WIDTH, HEIGHT = 640, 480  # every screenshot

# Where the parts of the screen are drawn, in pixels.
TITLE_BOX = (40, 58, 290, 38)  # x, y, width, height of the box that holds the title
TITLE_X, TITLE_Y = 52, 67  # the title's first letter, at scale 3
TITLES = {
    None: "ALERTS",
    "title_clipped": "ALERTS AND REMINDERS",  # runs past the box; the box cuts it mid-letter
    "title_ellipsis": "ALERTS AND...",  # shortened on purpose, inside the box
}
LABEL_X, FIELD_X, FIELD_W, VALUE_X, ROW_Y, ROW_STEP = 44, 230, 300, 238, 120, 44
CLIP_W = 89  # from the field's right edge to the window's inner edge
CHIPS = ("DAILY", "WEEKLY", "MONTHLY", "URGENT")
CHIP_Y, CHIP_H = 256, 26
CHIP_GAPS = {None: 16, "chips_compact": 6, "chips_crowded": 0}
HELP_X, HELP_Y = 44, 304
HELP_LINES = ("NOTICES ARRIVE ON EVERY DEVICE", "SIGNED IN TO THIS ACCOUNT.")
BUTTONS = (("SAVE", 110, "primary"), ("PREVIEW", 130, "secondary"), ("CANCEL", 120, "secondary"))
BUTTON_Y, BUTTON_H = 384, 40
BUTTON_GAPS = {None: 16, "buttons_crowded": 0}


def _one(changes, names):
    """The one change of ``names`` in ``changes``, or None."""
    found = [name for name in changes if name in names]
    return found[0] if found else None


def app_screen(*, base, capture, changes=()):
    """One 640x480 invented settings screen, drawn from ``base`` with ``changes`` applied.

    ``base`` is a key of ``BASES``; ``changes`` names entries of ``helpers.CHANGES`` and
    ``helpers.HELP_STYLES``. A change the screen does not know how to draw raises before
    anything is saved, and so do two changes that touch one part of the screen. Every length is
    an integer, so the pixels are the same on every Python.
    """
    helpers.gold_label(changes)  # refuses an unknown change, or two that touch one part
    name, phone, team, long_team = BASES[base]
    c = si.Canvas(WIDTH, HEIGHT, "light")
    c.window(20, 20, 600, 440, "DELIVERY SETTINGS", name="window")

    x, y, w, h = TITLE_BOX
    c.rect(x, y, w, h, "white", outline="mid", name="title box")
    c.text(TITLE_X, TITLE_Y, TITLES[_one(changes, TITLES)], "ink", 3, name="title")
    # The box clips what runs past its right edge: everything beyond it is painted over with the
    # window's own white, so a letter that crosses the edge is cut where the edge is.
    c.rect(x + w, y + 1, 100, h - 2, "white", name="title clip")

    labels = ("DISPLAY NAME", "PHONE", "TEAM")
    values = [name, phone, long_team if "value_clipped" in changes else team]
    for row, (label, value) in enumerate(zip(labels, values, strict=True)):
        top = ROW_Y + row * ROW_STEP
        c.text(LABEL_X, top, label, "dark", 2, name=f"label{row}")
        c.rect(FIELD_X, top - 9, FIELD_W, 32, "white", outline="mid", name=f"field{row}")
        c.text(VALUE_X, top, value, "ink", 2, name=f"value{row}")
        # The field clips its value at its right edge, as the title box does.
        c.rect(FIELD_X + FIELD_W, top - 9, CLIP_W, 32, "white", name=f"value{row} clip")
    if "tooltip_over_field" in changes:
        tip = c.rect(262, ROW_Y - 12, 210, 30, "navy", name="tooltip")
        c.centered_text(tip, "TAP A FIELD TO EDIT", "white", 1)
    badge_x = {"badge_over_value": 270, "badge_beside_field": 540}.get(
        _one(changes, ("badge_over_value", "badge_beside_field"))
    )
    if badge_x is not None:
        badge = c.rect(badge_x, ROW_Y + ROW_STEP - 7, 46, 20, "red", name="badge")
        c.centered_text(badge, "NEW", "white", 1)

    left = LABEL_X
    gap = CHIP_GAPS[_one(changes, CHIP_GAPS)]
    for label in CHIPS:
        chip_w = si.text_width(label, 2) + 20
        chip = c.rect(left, CHIP_Y, chip_w, CHIP_H, "white", outline="dark", name=f"chip {label}")
        c.centered_text(chip, label, "ink", 2)
        left += chip_w + gap

    ink, paper = helpers.help_colours(changes)
    if paper != "white":
        c.rect(HELP_X - 8, HELP_Y - 8, 380, 48, paper, name="help panel")
    c.text_block(HELP_X, HELP_Y, list(HELP_LINES), ink, 2, leading=4, name="help")

    left = LABEL_X
    gap = BUTTON_GAPS[_one(changes, BUTTON_GAPS)]
    for label, button_w, style in BUTTONS:
        c.button(left, BUTTON_Y, button_w, BUTTON_H, label, style=style, name=f"button {label}")
        left += button_w + gap

    c.text(LABEL_X, 444, f"SCREEN {capture}", "dark", 1, name="stamp")
    parameters = {"base": base, "capture": capture, "changes": list(changes)}
    return c.provenance("build_fixtures.py:app_screen", parameters)


def screenshot_path(ident):
    """Where the screenshot of example ``ident`` is saved, relative to the recipe."""
    return f"assets/screen-{ident}.png"


def describe(base, changes):
    """What the manifest says a screenshot shows."""
    shown = ", ".join(changes) if changes else "no change"
    return f"An invented app settings screen, base {base!r}, drawn with: {shown}."


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    ``canvases`` receives one screenshot canvas per row, in row order. A validation error or
    ``si.RegenerationMismatch`` leaves all destination PNGs unchanged. Installation is atomic per
    file, not a rollback transaction for later I/O failures."""
    images, drawn = [], []
    for row in rows:
        ident, _split, capture, base, changes, _answers = row
        helpers.gold_label(changes)  # an unlabelled change raises here, before any file is written
        canvas = app_screen(base=base, capture=capture, changes=changes)
        drawn.append(canvas)
        images.append((canvas, screenshot_path(ident), describe(base, changes)))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (_canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
    if canvases is not None:
        canvases.extend(drawn)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def _fields(row):
    return {"capture": row[2], "screenshot": screenshot_path(row[0])}


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. The gold label is read from the changes that were drawn; the demo example
    has none."""
    inputs, labels = [], []
    for row in rows:
        ident, split = row[0], row[1]
        fields = _fields(row)
        state, assets = helpers.build_request(fields)
        key = replay_key(state, QUESTIONS, assets=assets)
        if keys is not None:
            keys.append(key)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            labels.append({"id": ident, "label": helpers.gold_label(row[4])})
    return inputs, labels


def answers_for(row, provenance: Provenance):
    """{concern: answer} for one row: a probability of yes per concern, from the defaults above
    with the row's overrides applied."""
    index = ROWS.index(row) if row in ROWS else 0
    _ident, _split, _capture, _base, changes, overrides = row
    unknown = sorted(set(overrides) - set(helpers.CONCERNS))
    if unknown:
        raise ValueError(f"row {row[0]!r}: {unknown} are not question names")
    label = helpers.gold_label(changes)
    answers = {}
    for position, concern in enumerate(helpers.CONCERNS):
        if label[concern]:
            default = PRESENT[(index + position) % len(PRESENT)]
        else:
            default = ABSENT[(index + position) % len(ABSENT)]
        answers[concern] = NoulAnswer(overrides.get(concern, default), provenance)
    return answers


def build_responses(rows, *, canvases=None, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    responses = {}
    for index, row in enumerate(rows):
        if keys is None:
            state, assets = helpers.build_request(_fields(row))
            key = replay_key(state, QUESTIONS, assets=assets)
        else:
            key = keys[index]
        answers = answers_for(row, Provenance.synthetic())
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
