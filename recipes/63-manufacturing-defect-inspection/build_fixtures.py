"""Write assets/, assets-manifest.json and fixtures/ for recipe 63.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are photographs of an invented manufactured unit drawn here with
jev_cookbook.synthetic_images (docs/synthetic-images.md): a plate held by four screws, with a cover
and a connector. They show no real product, brand, logo or person, and no captured photograph.
``unit_photo`` draws one unit from one of five bases (the plate colour) with its serial number
printed on it and applies the named defects of ``helpers.DEFECTS`` to it. The gold label of a
unit is read from the defects that were drawn (``helpers.gold_label``), never typed in beside the
example. The responses are synthetic and deliberately imperfect. The replay keys come from the
same ``build_request`` and ``build_questions`` the notebook uses, and cover the image's bytes.
See docs/fixtures.md and docs/vision.md.

Each split has its own bases (validation a and b, test c and d, the demo e) and every unit its
own serial number, so no picture's bytes are shared between the scored splits.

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
    ScoreAnswer,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)
QUESTIONS = helpers.build_questions()

WIDTH, HEIGHT = 480, 360  # every photograph

# The plate colour of each base, an RGB triple. Every unit also prints its own serial number.
BASES = {
    "a": (150, 156, 166),
    "b": (166, 150, 140),
    "c": (140, 160, 150),
    "d": (158, 158, 146),
    "e": (146, 152, 170),
}

# (id, split, unit identifier, base, the defects drawn on the unit, answer overrides)
# The overrides replace the default stored answer of a question: a defect kind maps to a
# probability of yes; "severity" maps to the four integer weights of the Score's levels. Every
# other answer comes from the defaults in ``answers_for``. Several are wrong on purpose, so the
# evaluation has errors to find.
ROWS = [
    ("v01", "validation", "U-4101", "a", (), {}),
    ("v02", "validation", "U-4102", "b", ("glare_streak",), {"scratch": 0.62}),
    ("v03", "validation", "U-4103", "a", ("corner_shadow",), {"dent": 0.57}),
    ("v04", "validation", "U-4104", "b", ("scratch_fine",), {}),
    ("v05", "validation", "U-4105", "a", ("scratch_long",), {}),
    ("v06", "validation", "U-4106", "b", ("scratch_boundary",), {"severity": (4, 40, 44, 4)}),
    ("v07", "validation", "U-4107", "a", ("dent_large",), {}),
    ("v08", "validation", "U-4108", "b", ("dent_shallow",), {"dent": 0.44}),
    ("v09", "validation", "U-4109", "a", ("screw_missing",), {}),
    ("v10", "validation", "U-4110", "b", ("cover_reversed",), {"incorrect_assembly": 0.58}),
    ("v11", "validation", "U-4111", "a", ("scratch_medium", "dent_shallow"), {}),
    ("v12", "validation", "U-4112", "b", ("scratch_fine", "screw_missing"), {}),
    ("v13", "validation", "U-4113", "a", ("scratch_medium", "cover_reversed"), {}),
    ("v14", "validation", "U-4114", "b", ("dent_wide", "connector_missing"), {}),
    (
        "v15",
        "validation",
        "U-4115",
        "a",
        ("dent_shallow", "connector_reversed"),
        {"missing_component": 0.66},
    ),
    ("v16", "validation", "U-4116", "b", ("screw_missing", "cover_reversed"), {}),
    (
        "v17",
        "validation",
        "U-4117",
        "a",
        ("scratch_fine", "dent_wide", "screw_missing"),
        {"missing_component": 0.47},
    ),
    (
        "v18",
        "validation",
        "U-4118",
        "b",
        ("scratch_boundary", "dent_shallow", "cover_reversed"),
        {"severity": (4, 44, 40, 4)},
    ),
    (
        "v19",
        "validation",
        "U-4119",
        "a",
        ("scratch_medium", "connector_missing", "cover_reversed"),
        {"scratch": 0.48},
    ),
    (
        "v20",
        "validation",
        "U-4120",
        "b",
        ("dent_shallow", "screw_missing", "connector_reversed"),
        {},
    ),
    (
        "v21",
        "validation",
        "U-4121",
        "a",
        ("scratch_fine", "dent_wide", "screw_missing", "cover_reversed"),
        {},
    ),
    ("t01", "test", "U-4201", "c", (), {}),
    ("t02", "test", "U-4202", "d", ("corner_shadow",), {"dent": 0.6}),
    ("t03", "test", "U-4203", "c", ("glare_streak",), {"scratch": 0.71}),
    ("t04", "test", "U-4204", "d", ("scratch_medium",), {"scratch": 0.35}),
    ("t05", "test", "U-4205", "c", ("scratch_long",), {}),
    ("t06", "test", "U-4206", "d", ("scratch_boundary",), {"severity": (4, 8, 56, 12)}),
    ("t07", "test", "U-4207", "c", ("dent_wide",), {}),
    ("t08", "test", "U-4208", "d", ("dent_large",), {}),
    ("t09", "test", "U-4209", "c", ("connector_missing",), {}),
    ("t10", "test", "U-4210", "d", ("connector_reversed",), {"incorrect_assembly": 0.3}),
    ("t11", "test", "U-4211", "c", ("scratch_fine", "dent_wide"), {}),
    ("t12", "test", "U-4212", "d", ("scratch_long", "screw_missing"), {}),
    (
        "t13",
        "test",
        "U-4213",
        "c",
        ("scratch_fine", "connector_reversed"),
        {"severity": (4, 30, 40, 26)},
    ),
    ("t14", "test", "U-4214", "d", ("dent_shallow", "screw_missing"), {}),
    ("t15", "test", "U-4215", "c", ("dent_wide", "cover_reversed"), {"dent": 0.52}),
    ("t16", "test", "U-4216", "d", ("connector_missing", "cover_reversed"), {}),
    (
        "t17",
        "test",
        "U-4217",
        "c",
        ("scratch_medium", "dent_shallow", "connector_missing"),
        {},
    ),
    (
        "t18",
        "test",
        "U-4218",
        "d",
        ("scratch_fine", "dent_large", "cover_reversed"),
        {"severity": (4, 48, 40, 4)},
    ),
    (
        "t19",
        "test",
        "U-4219",
        "c",
        ("scratch_boundary", "screw_missing", "connector_reversed"),
        {},
    ),
    (
        "t20",
        "test",
        "U-4220",
        "d",
        ("dent_wide", "screw_missing", "cover_reversed"),
        {"missing_component": 0.35},
    ),
    (
        "t21",
        "test",
        "U-4221",
        "c",
        ("scratch_medium", "dent_shallow", "connector_missing", "cover_reversed"),
        {},
    ),
    ("d01", "demo", "U-4301", "e", ("scratch_fine", "screw_missing"), {}),
]

# Default stored answers. A kind that is there gets a probability of yes from PRESENT, one that
# is not from ABSENT, each picked by the row's position so the values vary. The Score's weights
# put PEAKS on the most severe gold level (on the first level when the unit has no defect) and 6
# on each neighbour, over a floor of 4.
PRESENT = (0.93, 0.86, 0.9, 0.81, 0.88)
ABSENT = (0.06, 0.12, 0.09, 0.15, 0.04, 0.1)
PEAKS = (60, 48, 70, 54, 64)

# Where the parts of the unit are drawn, in pixels: the plate, the four screws (top-left x, y),
# the cover and its arrow, the connector and its key tab in both orientations.
PLATE = (90, 50, 300, 250)
SCREWS = {"tl": (110, 70), "tr": (346, 70), "bl": (110, 256), "br": (346, 256)}
COVER, ARROW = (200, 62, 80, 50), (228, 70, 24, 34)
CONNECTOR = (170, 130, 140, 80)
KEY_TAB = {"right": (170, 120, 22, 10), "reversed": (288, 210, 22, 10)}
# Free areas of the plate that the surface defects are drawn in: left, right and bottom.
LEFT, RIGHT, BOTTOM = (95, 100, 165, 246), (318, 100, 386, 246), (140, 250, 340, 296)
# The scratches, start and end points: 16, 50, 68 and 111 pixels long (rounded to the pixel).
SCRATCHES = {
    "scratch_fine": ((112, 170), (126, 178)),
    "scratch_medium": ((160, 262), (208, 276)),
    "scratch_boundary": ((160, 262), (226, 278)),
    "scratch_long": ((155, 258), (263, 282)),
}
# The dents: the rectangle each is drawn in (left, top, right, bottom) and its size in percent of
# that rectangle. A dent of under 100 percent lands at a place the canvas's seeded stream picks.
DENTS = {
    "dent_shallow": ((330, 150, 370, 190), 50),
    "dent_wide": ((325, 120, 373, 156), 100),
    "dent_large": ((330, 130, 370, 220), 100),
}


def unit_photo(*, base, serial, defects=(), seed=0):
    """One 480x360 photograph of an invented unit, drawn from ``base`` with ``defects`` applied.

    ``base`` is a key of ``BASES``; ``serial`` is printed on the plate; ``defects`` names entries of
    ``helpers.DEFECTS``; ``seed`` seeds the canvas's own random stream, which only places a small
    dent. Every length is an integer, so the pixels are the same on every Python. A defect the
    photograph does not know how to draw raises before anything is saved.
    """
    unknown = sorted(set(defects) - set(helpers.DEFECTS))
    if unknown:
        raise ValueError(f"unit_photo does not draw {unknown}")
    c = si.Canvas(WIDTH, HEIGHT, "grey", seed=seed)
    plate = BASES[base]
    c.rect(*PLATE, plate, outline="dark", outline_width=3, name="plate")
    for key, (sx, sy) in SCREWS.items():
        c.ellipse(sx + 6, sy + 6, 12, 12, "ink", name=f"hole_{key}")
        if key == "br" and "screw_missing" in defects:
            continue
        c.ellipse(sx, sy, 24, 24, "mid", outline="ink", name=f"screw_{key}")
        c.line(sx + 5, sy + 12, sx + 18, sy + 12, "ink", 2)
    c.rect(*COVER, "light", outline="ink", outline_width=2, name="cover")
    arrow = "down" if "cover_reversed" in defects else "up"
    c.triangle(*ARROW, "ink", direction=arrow, name="arrow")
    x, y, w, h = CONNECTOR
    c.rect(x - 4, y - 4, w + 8, h + 8, None, outline="dark", name="footprint")
    for pin in range(4):
        c.rect(188 + pin * 30, 166, 10, 10, "mid", name=f"pad{pin}")
    if "connector_missing" not in defects:
        c.rect(*CONNECTOR, "amber", outline="ink", outline_width=2, name="connector")
        for pin in range(4):
            c.rect(186 + pin * 30, 146, 14, 48, "ink")
        tab = "reversed" if "connector_reversed" in defects else "right"
        c.rect(*KEY_TAB[tab], "ink", name="key_tab")
    c.text(190, 226, f"UNIT {serial}", "ink", 2, name="serial")
    for name, (start, end) in SCRATCHES.items():
        if name in defects:
            area = BOTTOM if start[1] >= BOTTOM[1] else LEFT
            c.scratch(area, colour="white", width=2, start=start, end=end, name=name)
    for name, (area, size) in DENTS.items():
        if name in defects:
            c.dent(area, depth_percent=45, size_percent=size, name=name)
    if "glare_streak" in defects:
        c.lighting(122, region=(128, 0, 140, HEIGHT), name="glare_streak")
    if "corner_shadow" in defects:
        c.lighting(72, gradient_percent=24, region=(300, 220, WIDTH, HEIGHT), name="corner_shadow")
    parameters = {"base": base, "serial": serial, "defects": list(defects), "seed": seed}
    return c.provenance("build_fixtures.py:unit_photo", parameters)


def photo_path(ident):
    """Where the photograph of example ``ident`` is saved, relative to the recipe."""
    return f"assets/unit-{ident}.png"


def serial_of(unit):
    """The serial number printed on a unit: its identifier without the ``U-`` prefix."""
    return unit.removeprefix("U-")


def seed_of(row):
    """The canvas seed of a row: fixed by its position in ``ROWS``."""
    return 6300 + ROWS.index(row) if row in ROWS else 6300


def describe(base, defects):
    """What the manifest says a photograph shows."""
    shown = ", ".join(defects) if defects else "no defect"
    return f"An invented manufactured unit, base {base!r}, drawn with: {shown}."


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    ``canvases`` receives one canvas per row, in row order. A validation error or
    ``si.RegenerationMismatch`` leaves all destination PNGs unchanged. Installation is atomic per
    file, not a rollback transaction for later I/O failures."""
    images = []
    for row in rows:
        ident, _split, unit, base, defects, _answers = row
        helpers.gold_label(defects)  # an unlabelled defect raises here, before any file is written
        canvas = unit_photo(base=base, serial=serial_of(unit), defects=defects, seed=seed_of(row))
        images.append((canvas, photo_path(ident), describe(base, defects)))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (_canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
    if canvases is not None:
        canvases.extend(canvas for canvas, _path, _description in images)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def _fields(row):
    return {"unit": row[2], "photo": photo_path(row[0])}


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. The gold label is read from the defects that were drawn; the demo example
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


def _weights(level, peak):
    """Integer weights for the four Score levels: 4 each, plus ``peak`` on ``level`` and 6 beside it."""
    weights = [4] * len(helpers.LEVELS)
    weights[level] += peak
    for neighbour in (level - 1, level + 1):
        if 0 <= neighbour < len(weights):
            weights[neighbour] += 6
    return tuple(weights)


def answers_for(row, provenance: Provenance):
    """{question name: answer} for one row: a probability of yes per defect kind and one Score,
    from the defaults above with the row's overrides applied."""
    index = ROWS.index(row) if row in ROWS else 0
    _ident, _split, _unit, _base, defects, overrides = row
    unknown = sorted(set(overrides) - set(QUESTIONS))
    if unknown:
        raise ValueError(f"row {row[0]!r}: {unknown} are not question names")
    label = helpers.gold_label(defects)
    answers = {}
    for position, kind in enumerate(helpers.KINDS):
        present = label[kind]
        default = (
            PRESENT[index % len(PRESENT)] if present else ABSENT[(index + position) % len(ABSENT)]
        )
        answers[kind] = NoulAnswer(overrides.get(kind, default), provenance)
    worst = helpers.worst_level(label)
    weights = overrides.get(helpers.SEVERITY) or _weights(worst or 0, PEAKS[index % len(PEAKS)])
    if len(weights) != len(helpers.LEVELS) or any(type(w) is not int or w < 1 for w in weights):
        raise ValueError(f"row {row[0]!r}: severity needs four positive integer weights")
    total = 0  # integers, so any order gives the same total
    for weight in weights:
        total += weight
    answers[helpers.SEVERITY] = ScoreAnswer.from_probabilities(
        [weight / total for weight in weights], list(helpers.LEVELS), provenance
    )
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
