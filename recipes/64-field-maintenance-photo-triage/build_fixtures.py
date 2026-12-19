"""Write assets/, assets-manifest.json and fixtures/ for recipe 64.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are an invented outdoor equipment cabinet drawn here with
jev_cookbook.synthetic_images (docs/synthetic-images.md): no photograph, real site, product,
brand or person. ``cabinet_photo`` draws the cabinet with one status panel from
``helpers.PANELS`` and the marks of ``helpers.MARKS`` the row names. The gold label of a
photograph is read from the panel and marks that were drawn (``helpers.gold_label``), never typed
in beside the example. The responses are synthetic and deliberately imperfect. The replay keys
come from the same ``build_request`` and ``build_questions`` the notebook uses, and cover the
images' bytes. See docs/fixtures.md and docs/vision.md.

Every photograph carries its own unit number, so no picture's bytes are shared between the
splits.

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
    ChoiceAnswer,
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

WIDTH, HEIGHT = 640, 480  # every photograph

# (id, split, visit identifier, status panel, marks drawn, answer overrides)
# The overrides replace a default stored answer: "condition" maps to (top option, its weight,
# runner-up option, its weight), integer weights with every other option at 1; a flag name maps
# to its probability of yes. Every other answer comes from the defaults in ``answers_for``.
# Several are wrong on purpose, so the evaluation has errors to find.
ROWS = [
    ("v01", "validation", "V-1001", "panel_running", (), {}),
    ("v02", "validation", "V-1002", "panel_running", ("rust_patches",), {}),
    ("v03", "validation", "V-1003", "panel_running", ("drip_puddle",), {}),
    ("v04", "validation", "V-1004", "panel_running", ("cable_unplugged",), {}),
    ("v05", "validation", "V-1005", "panel_alarm", (), {}),
    ("v06", "validation", "V-1006", "panel_off", (), {}),
    ("v07", "validation", "V-1007", "panel_covered", (), {}),
    (
        "v08",
        "validation",
        "V-1008",
        "photo_dark",
        (),
        {"condition": ("powered_off", 6, "unknown", 5)},
    ),
    ("v09", "validation", "V-1009", "panel_running", ("warning_label",), {"corrosion": 0.62}),
    ("v10", "validation", "V-1010", "panel_running", ("dry_stain",), {"leak": 0.55}),
    ("v11", "validation", "V-1011", "panel_running", ("cable_loop",), {"disconnected_cable": 0.31}),
    (
        "v12",
        "validation",
        "V-1012",
        "panel_running",
        ("door_glare",),
        {"condition": ("running", 9, "alarm", 5)},
    ),
    ("v13", "validation", "V-1013", "panel_alarm", ("rust_patches", "drip_puddle"), {}),
    (
        "v14",
        "validation",
        "V-1014",
        "panel_off",
        ("rust_patches", "cable_unplugged"),
        {"disconnected_cable": 0.66},
    ),
    ("v15", "validation", "V-1015", "panel_running", ("drip_puddle", "cable_unplugged"), {}),
    (
        "v16",
        "validation",
        "V-1016",
        "panel_covered",
        ("rust_patches", "drip_puddle", "cable_unplugged"),
        {},
    ),
    ("v17", "validation", "V-1017", "panel_covered", ("rust_patches",), {"corrosion": 0.71}),
    ("v18", "validation", "V-1018", "panel_alarm", ("cable_unplugged", "door_glare"), {}),
    ("v19", "validation", "V-1019", "panel_off", ("drip_puddle", "dry_stain"), {"leak": 0.69}),
    ("v20", "validation", "V-1020", "panel_running", ("rust_patches", "warning_label"), {}),
    ("v21", "validation", "V-1021", "panel_alarm", (), {"condition": ("alarm", 16, "running", 3)}),
    (
        "v22",
        "validation",
        "V-1022",
        "panel_running",
        (),
        {"condition": ("alarm", 12, "running", 6)},
    ),
    ("t01", "test", "V-2001", "panel_running", (), {}),
    ("t02", "test", "V-2002", "panel_running", ("rust_patches",), {}),
    ("t03", "test", "V-2003", "panel_running", ("drip_puddle",), {}),
    ("t04", "test", "V-2004", "panel_running", ("cable_unplugged",), {"disconnected_cable": 0.35}),
    ("t05", "test", "V-2005", "panel_alarm", (), {}),
    ("t06", "test", "V-2006", "panel_off", (), {}),
    ("t07", "test", "V-2007", "panel_covered", (), {}),
    ("t08", "test", "V-2008", "photo_dark", (), {"condition": ("powered_off", 40, "unknown", 4)}),
    ("t09", "test", "V-2009", "panel_running", ("warning_label",), {"corrosion": 0.4}),
    ("t10", "test", "V-2010", "panel_running", ("dry_stain",), {"leak": 0.84}),
    ("t11", "test", "V-2011", "panel_running", ("cable_loop",), {}),
    (
        "t12",
        "test",
        "V-2012",
        "panel_running",
        ("door_glare",),
        {"condition": ("alarm", 8, "running", 6)},
    ),
    ("t13", "test", "V-2013", "panel_off", ("rust_patches", "drip_puddle"), {}),
    ("t14", "test", "V-2014", "panel_alarm", ("rust_patches", "cable_unplugged"), {}),
    ("t15", "test", "V-2015", "panel_running", ("drip_puddle", "cable_unplugged"), {}),
    (
        "t16",
        "test",
        "V-2016",
        "panel_alarm",
        ("rust_patches", "drip_puddle", "cable_unplugged"),
        {},
    ),
    ("t17", "test", "V-2017", "panel_covered", ("drip_puddle",), {}),
    ("t18", "test", "V-2018", "panel_off", ("cable_unplugged", "dry_stain"), {}),
    ("t19", "test", "V-2019", "panel_covered", ("cable_unplugged",), {}),
    ("t20", "test", "V-2020", "panel_running", ("rust_patches", "dry_stain"), {}),
    ("t21", "test", "V-2021", "panel_alarm", (), {"condition": ("alarm", 13, "running", 3)}),
    ("t22", "test", "V-2022", "panel_running", ("door_glare", "warning_label"), {}),
    ("d01", "demo", "V-3001", "panel_running", ("rust_patches", "cable_loop"), {}),
]

# Default stored answers. A flag that is there gets a probability of yes from PRESENT, one that is
# not from ABSENT, each picked by the row's position so the values vary. The condition puts a
# weight from TOP on the gold option and 3 on a runner-up (RUNNER_UP), over 1 for the others.
PRESENT = (0.93, 0.86, 0.9, 0.81, 0.88)
ABSENT = (0.06, 0.12, 0.09, 0.15, 0.04, 0.1)
TOP = (40, 32, 48, 36, 44)
RUNNER_UP = {
    helpers.RUNNING: helpers.ALARM,
    helpers.ALARM: helpers.RUNNING,
    helpers.POWERED_OFF: helpers.UNKNOWN,
    helpers.UNKNOWN: helpers.POWERED_OFF,
}

# Colours of the scene that the shared palette does not have, as RGB.
WALL, GROUND, PAD = (198, 192, 178), (150, 150, 146), (176, 176, 172)
CABINET, BOARD = (150, 164, 170), (140, 104, 62)
RUST, RUST_DARK, WATER, STAIN = (176, 92, 40), (128, 62, 28), (70, 118, 190), (128, 122, 108)
UNLIT = (60, 66, 82)

# Where the parts of the scene are drawn, in pixels.
CABINET_BOX = (170, 70, 300, 300)  # x, y, width, height
PANEL_BOX = (200, 100, 150, 90)
PORT = (178, 318, 22, 18)
FITTING = (492, 238, 34, 18)


def _status_panel(c, panel):
    """The status panel: three lamps, their labels and a display, lit as ``panel`` says."""
    x, y, w, h = PANEL_BOX
    c.rect(x, y, w, h, "navy", outline="ink", outline_width=2, name="panel")
    lit = {
        "panel_running": ("green", "green", UNLIT, "OK", "green"),
        "panel_alarm": ("green", UNLIT, "red", "E-17", "red"),
        "panel_off": (UNLIT, UNLIT, UNLIT, None, None),
    }
    power, run, alarm, reading, colour = lit[
        "panel_running" if panel in ("panel_covered", "photo_dark") else panel
    ]
    for index, (label, fill) in enumerate((("PWR", power), ("RUN", run), ("ALM", alarm))):
        lamp_x = x + 16 + index * 44
        c.ellipse(lamp_x, y + 10, 18, 18, fill, outline="black", name=f"lamp_{label.lower()}")
        c.text(lamp_x - 1, y + 32, label, "white", 1)
    c.rect(x + 14, y + 50, 122, 30, "black", outline="dark", name="display")
    if reading is not None:
        c.text(x + 24, y + 58, reading, colour, 2, name="reading")


def _cable(c, marks):
    """The cable from the left edge to the cabinet's port, plugged in unless it is unplugged."""
    if "cable_unplugged" in marks and "cable_loop" in marks:
        raise ValueError("an unplugged cable has no loop at its port to draw")
    px, py, pw, ph = PORT
    c.rect(px, py, pw, ph, "black", outline="ink", outline_width=2, name="port")
    if "cable_unplugged" in marks:
        c.line(0, 444, 120, 444, "ink", 6)
        c.line(120, 444, 150, 418, "ink", 6)
        c.rect(146, 408, 18, 14, "amber", outline="ink", name="plug")
        return
    c.line(0, 444, 140, 444, "ink", 6)
    c.line(140, 444, 140, py + ph // 2, "ink", 6)
    c.line(140, py + ph // 2, px + 4, py + ph // 2, "ink", 6)
    c.rect(px + 2, py + 3, 16, 12, "amber", outline="ink", name="plug")
    if "cable_loop" in marks:
        c.ellipse(96, 392, 48, 48, GROUND, outline="ink", outline_width=6, name="cable_loop")


def _pipe(c, marks):
    """The pipe down the right side into the cabinet, and the leak when there is one."""
    c.rect(500, 0, 20, 244, "mid", outline="dark", name="pipe")
    c.rect(470, 226, 50, 18, "mid", outline="dark", name="pipe_elbow")
    fx, fy, fw, fh = FITTING
    c.rect(fx, fy, fw, fh, "dark", outline="ink", name="fitting")
    if "drip_puddle" in marks:
        for index, drop_y in enumerate((266, 298, 330, 362)):
            c.ellipse(505, drop_y, 8, 12, WATER, name=f"drop_{index}")
        c.ellipse(462, 390, 120, 26, WATER, outline=(48, 86, 150), name="puddle")
        c.ellipse(500, 396, 30, 6, "light")


def _rust(c):
    """Five flaking patches on the lower front of the cabinet, placed by the canvas's own rng."""
    for index in range(5):
        w = c.rng.between(14, 34)
        h = c.rng.between(10, 24)
        x = c.rng.between(214, 440 - w)
        y = c.rng.between(252, 352 - h)
        c.ellipse(x, y, w, h, RUST, name=f"rust_{index}")
        c.ellipse(x + w // 4, y + h // 4, w // 2, h // 2, RUST_DARK)


def cabinet_photo(*, panel, marks=(), unit, seed, dark_percent=0):
    """One 640x480 invented photograph of an outdoor equipment cabinet.

    ``panel`` is a key of ``helpers.PANELS``; ``marks`` names entries of ``helpers.MARKS``;
    ``unit`` is the number stencilled on the cabinet; ``seed`` places the rust; a ``photo_dark``
    panel is the running panel with the whole picture dimmed to ``dark_percent``. Every length is
    an integer, so the pixels are the same on every Python. A panel or mark the scene does not
    know how to draw raises before anything is saved.
    """
    helpers.gold_label(panel, marks)  # an unlabelled panel or mark raises here
    if (panel == "photo_dark") != (dark_percent > 0):
        raise ValueError("dark_percent is given exactly when the panel is photo_dark")
    c = si.Canvas(WIDTH, HEIGHT, WALL, seed=seed)
    c.rect(0, 380, WIDTH, 100, GROUND, name="ground")
    c.rect(140, 366, 380, 22, PAD, outline="mid", name="pad")
    x, y, w, h = CABINET_BOX
    c.rect(x, y, w, h, CABINET, outline="dark", outline_width=3, name="cabinet")
    c.line(x + w // 2 + 40, y + 4, x + w // 2 + 40, y + h - 4, "dark", 2)
    c.rect(x + w // 2 + 52, y + 140, 10, 40, "dark", name="handle")
    c.text(204, 212, f"UNIT {unit}", "ink", 2, name="unit")
    _status_panel(c, panel)
    if panel == "panel_covered":
        bx, by = PANEL_BOX[0] - 12, PANEL_BOX[1] - 10
        c.rect(bx, by, PANEL_BOX[2] + 24, PANEL_BOX[3] + 20, BOARD, outline="ink", name="board")
        for bolt_x in (bx + 8, bx + PANEL_BOX[2] + 8):
            c.ellipse(bolt_x, by + 8, 8, 8, "mid")
    if "warning_label" in marks:
        label = c.rect(374, 104, 82, 54, "amber", outline="ink", outline_width=2, name="label")
        c.triangle(label.left + 30, label.top + 4, 22, 18, "ink")
        c.text(label.left + 25, label.top + 26, "HIGH", "ink", 1)
        c.text(label.left + 13, label.top + 38, "VOLTAGE", "ink", 1)
    if "rust_patches" in marks:
        _rust(c)
    if "dry_stain" in marks:
        c.ellipse(40, 404, 120, 34, STAIN, name="stain")
        c.ellipse(62, 412, 70, 16, (138, 132, 116))
    _cable(c, marks)
    _pipe(c, marks)
    if "door_glare" in marks:
        c.lighting(160, gradient_percent=60, region=(x + w // 2 + 44, y + 4, x + w - 4, y + h - 4))
    if panel == "photo_dark":
        c.lighting(dark_percent, name="darkness")
    parameters = {"panel": panel, "marks": list(marks), "unit": unit, "seed": seed}
    if dark_percent:
        parameters["dark_percent"] = dark_percent
    return c.provenance("build_fixtures.py:cabinet_photo", parameters)


def image_path(ident):
    """Where the photograph of example ``ident`` is saved, relative to the recipe."""
    return f"assets/photo-{ident}.png"


def _scene(row):
    """The ``cabinet_photo`` arguments of ``row``: its unit number, seed and darkness follow its position."""
    index = ROWS.index(row) if row in ROWS else 0
    ident, _split, _visit, panel, marks, _answers = row
    dark = 6 + (index * 3) % 4 if panel == "photo_dark" else 0
    return {
        "panel": panel,
        "marks": marks,
        "unit": 4100 + index * 13,
        "seed": 64000 + index,
        "dark_percent": dark,
    }


def describe(panel, marks):
    """What the manifest says a photograph shows."""
    shown = ", ".join(marks) if marks else "no mark"
    return f"An invented outdoor equipment cabinet, status panel {panel!r}, drawn with: {shown}."


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    ``canvases`` receives one canvas per row, in row order. A validation error or
    ``si.RegenerationMismatch`` leaves all destination PNGs unchanged. Installation is atomic
    per file, not a rollback transaction for later I/O failures."""
    images = []
    for row in rows:
        scene = _scene(row)
        images.append((cabinet_photo(**scene), image_path(row[0]), describe(row[3], row[4])))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (_canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
    if canvases is not None:
        canvases.extend(canvas for canvas, _path, _description in images)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def _fields(row):
    return {"visit": row[2], "image": image_path(row[0])}


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. The gold label is read from the panel and marks that were drawn; the demo
    example has none."""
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
            labels.append({"id": ident, "label": helpers.gold_label(row[3], row[4])})
    return inputs, labels


def _condition(row, spec, provenance):
    """A Choice answer from ``(top, top weight, runner-up, runner-up weight)``; others weigh 1."""
    top, top_weight, second, second_weight = spec
    for option in (top, second):
        if option not in helpers.OPTIONS:
            raise ValueError(f"row {row[0]!r}: {option!r} is not one of {helpers.OPTIONS}")
    if top == second:
        raise ValueError(f"row {row[0]!r}: the top and runner-up options are both {top!r}")
    if type(top_weight) is not int or type(second_weight) is not int or second_weight < 1:
        raise ValueError(f"row {row[0]!r}: answer weights must be positive integers")
    if top_weight <= second_weight:
        raise ValueError(
            f"row {row[0]!r}: the top weight {top_weight} must exceed the runner-up's {second_weight}"
        )
    weights = dict.fromkeys(helpers.OPTIONS, 1)
    weights[top], weights[second] = top_weight, second_weight
    total = 0  # integers, so any order gives the same total
    for weight in weights.values():
        total += weight
    probabilities = {option: weight / total for option, weight in weights.items()}
    return ChoiceAnswer.from_probabilities(probabilities, provenance)


def answers_for(row, provenance: Provenance):
    """{question name: answer} for one row: the condition and a probability of yes per flag,
    from the defaults above with the row's overrides applied."""
    index = ROWS.index(row) if row in ROWS else 0
    _ident, _split, _visit, panel, marks, overrides = row
    unknown = sorted(set(overrides) - set(QUESTIONS))
    if unknown:
        raise ValueError(f"row {row[0]!r}: {unknown} are not question names")
    label = helpers.gold_label(panel, marks)
    gold = label["condition"]
    spec = overrides.get("condition", (gold, TOP[index % len(TOP)], RUNNER_UP[gold], 3))
    answers = {"condition": _condition(row, spec, provenance)}
    for position, flag in enumerate(helpers.FLAGS):
        default = (
            PRESENT[(index + position) % len(PRESENT)]
            if label[flag]
            else ABSENT[(index + position) % len(ABSENT)]
        )
        answers[flag] = NoulAnswer(overrides.get(flag, default), provenance)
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
