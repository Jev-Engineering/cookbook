"""Write assets/, assets-manifest.json and fixtures/ for recipe 97.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

Each row is one work order: a unit from the equipment register, the photograph of its control
panel taken for the fault, and the parameters of the service library Jev reads. The library text
is not stored: ``fields["library"]`` holds a seed, a target size in characters and where each
guidance section sits, and ``helpers.build_library`` writes the text from them, so inputs.jsonl
stays readable. The photographs are drawings: ``draw_panel`` composes them from
``jev_cookbook.synthetic_images`` primitives, with no photograph, brand, person or third-party
picture. The gold check comes from the symptoms that were drawn and the unit's model, through
``helpers.gold_check``, the same tables that write the library; it is not typed in. The responses
are synthetic and deliberately imperfect. The replay keys come from the same ``build_request`` the
notebook uses, and cover the images' bytes. See docs/fixtures.md, docs/vision.md and
docs/offline-and-live.md.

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
import math
from pathlib import Path

from jev_cookbook import (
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

# Library placements, as fractions of the sections: (guide, KV-210 section, KV-310 section,
# service bulletin). DEEP puts the bulletin halfway through and the model sections far from it.
EARLY = (0.05, 0.3, 0.7, 0.9)
LATE = (0.85, 0.1, 0.2, 0.15)
DEEP = (0.03, 0.08, 0.95, 0.5)

# (id, split, case, unit the work order names, symptoms drawn, day the fault was reported, unit
# the photograph's metadata names, day it was taken, drawing and library seed, library target
# characters, library placements, synthetic answer as (top option, its probability, runner-up,
# its probability); the rest is spread evenly over the other options)
ROWS = [
    (
        "v01",
        "validation",
        "plain",
        "U-11",
        ("gauge_high",),
        "2026-04-06",
        "U-11",
        "2026-04-06",
        101,
        40000,
        EARLY,
        ("pressure_switch", 0.9, "drain_valve", 0.04),
    ),
    (
        "v02",
        "validation",
        "plain",
        "U-21",
        ("gauge_low",),
        "2026-04-07",
        "U-21",
        "2026-04-07",
        102,
        40000,
        LATE,
        ("drain_valve", 0.88, "pressure_switch", 0.05),
    ),
    (
        "v03",
        "validation",
        "conflicting_models",
        "U-12",
        ("amber_lamp",),
        "2026-04-07",
        "U-12",
        "2026-04-08",
        103,
        80000,
        EARLY,
        ("thermal_overload", 0.85, "intake_filter", 0.1),
    ),
    (
        "v04",
        "validation",
        "conflicting_models",
        "U-22",
        ("amber_lamp",),
        "2026-04-08",
        "U-22",
        "2026-04-08",
        104,
        80000,
        LATE,
        ("intake_filter", 0.8, "thermal_overload", 0.15),
    ),
    (
        "v05",
        "validation",
        "deep_bulletin",
        "U-21",
        ("red_lamp", "gauge_low"),
        "2026-04-08",
        "U-21",
        "2026-04-09",
        105,
        160000,
        DEEP,
        ("drain_valve", 0.7, "thermal_overload", 0.25),
    ),
    (
        "v06",
        "validation",
        "no_listed_check",
        "U-11",
        ("glass_cracked",),
        "2026-04-09",
        "U-11",
        "2026-04-09",
        106,
        40000,
        EARLY,
        ("no_listed_check", 0.82, "pressure_switch", 0.1),
    ),
    (
        "v07",
        "validation",
        "plain",
        "U-23",
        ("oil_low",),
        "2026-04-09",
        "U-23",
        "2026-04-10",
        107,
        40000,
        LATE,
        ("oil_level", 0.9, "drain_valve", 0.03),
    ),
    (
        "v08",
        "validation",
        "plain",
        "U-12",
        ("red_lamp",),
        "2026-04-10",
        "U-12",
        "2026-04-10",
        108,
        80000,
        EARLY,
        ("thermal_overload", 0.92, "drain_valve", 0.03),
    ),
    (
        "v09",
        "validation",
        "plain",
        "U-22",
        ("red_lamp",),
        "2026-04-10",
        "U-22",
        "2026-04-13",
        109,
        40000,
        LATE,
        ("thermal_overload", 0.55, "drain_valve", 0.35),
    ),
    (
        "v10",
        "validation",
        "conflicting_models",
        "U-11",
        ("amber_lamp",),
        "2026-04-13",
        "U-11",
        "2026-04-13",
        110,
        80000,
        LATE,
        ("intake_filter", 0.6, "thermal_overload", 0.3),
    ),
    (
        "v11",
        "validation",
        "metadata",
        "U-21",
        ("gauge_high",),
        "2026-04-13",
        "U-22",
        "2026-04-14",
        111,
        40000,
        EARLY,
        ("pressure_switch", 0.9, "drain_valve", 0.04),
    ),
    (
        "v12",
        "validation",
        "no_listed_check",
        "U-23",
        ("glass_cracked",),
        "2026-04-14",
        "U-23",
        "2026-04-14",
        112,
        40000,
        LATE,
        ("no_listed_check", 0.5, "pressure_switch", 0.3),
    ),
    (
        "t01",
        "test",
        "plain",
        "U-12",
        ("gauge_low",),
        "2026-05-04",
        "U-12",
        "2026-05-04",
        201,
        40000,
        EARLY,
        ("drain_valve", 0.91, "pressure_switch", 0.03),
    ),
    (
        "t02",
        "test",
        "plain",
        "U-22",
        ("gauge_high",),
        "2026-05-04",
        "U-22",
        "2026-05-05",
        202,
        40000,
        LATE,
        ("pressure_switch", 0.87, "drain_valve", 0.05),
    ),
    (
        "t03",
        "test",
        "conflicting_models",
        "U-11",
        ("amber_lamp",),
        "2026-05-05",
        "U-11",
        "2026-05-05",
        203,
        80000,
        LATE,
        ("thermal_overload", 0.84, "intake_filter", 0.1),
    ),
    (
        "t04",
        "test",
        "conflicting_models",
        "U-23",
        ("amber_lamp",),
        "2026-05-05",
        "U-23",
        "2026-05-06",
        204,
        80000,
        EARLY,
        ("intake_filter", 0.86, "thermal_overload", 0.08),
    ),
    (
        "t05",
        "test",
        "deep_bulletin",
        "U-22",
        ("red_lamp", "gauge_low"),
        "2026-05-06",
        "U-22",
        "2026-05-06",
        205,
        160000,
        DEEP,
        ("drain_valve", 0.78, "thermal_overload", 0.18),
    ),
    (
        "t06",
        "test",
        "deep_bulletin",
        "U-21",
        ("red_lamp", "gauge_low"),
        "2026-05-06",
        "U-21",
        "2026-05-07",
        206,
        160000,
        DEEP,
        ("thermal_overload", 0.8, "drain_valve", 0.15),
    ),
    (
        "t07",
        "test",
        "no_listed_check",
        "U-12",
        ("glass_cracked",),
        "2026-05-07",
        "U-12",
        "2026-05-07",
        207,
        40000,
        EARLY,
        ("no_listed_check", 0.83, "pressure_switch", 0.08),
    ),
    (
        "t08",
        "test",
        "no_listed_check",
        "U-21",
        ("glass_cracked",),
        "2026-05-07",
        "U-21",
        "2026-05-08",
        208,
        40000,
        LATE,
        ("no_listed_check", 0.52, "pressure_switch", 0.4),
    ),
    (
        "t09",
        "test",
        "plain",
        "U-11",
        ("oil_low",),
        "2026-05-08",
        "U-11",
        "2026-05-08",
        209,
        40000,
        EARLY,
        ("oil_level", 0.88, "drain_valve", 0.04),
    ),
    (
        "t10",
        "test",
        "plain",
        "U-23",
        ("red_lamp",),
        "2026-05-08",
        "U-23",
        "2026-05-11",
        210,
        80000,
        LATE,
        ("thermal_overload", 0.9, "drain_valve", 0.05),
    ),
    (
        "t11",
        "test",
        "metadata",
        "U-12",
        ("red_lamp",),
        "2026-05-11",
        "U-12",
        "2026-05-08",
        211,
        40000,
        EARLY,
        ("thermal_overload", 0.9, "drain_valve", 0.04),
    ),
    (
        "t12",
        "test",
        "conflicting_models",
        "U-22",
        ("amber_lamp",),
        "2026-05-11",
        "U-22",
        "2026-05-11",
        212,
        80000,
        EARLY,
        ("thermal_overload", 0.55, "intake_filter", 0.4),
    ),
    (
        "d01",
        "demo",
        "deep_bulletin",
        "U-23",
        ("red_lamp", "gauge_low"),
        "2026-05-12",
        "U-23",
        "2026-05-12",
        301,
        120000,
        DEEP,
        ("drain_valve", 0.8, "thermal_overload", 0.15),
    ),
]

# Where the needle points, in degrees anticlockwise from the right, for each gauge reading.
NEEDLE = {"low": 165, "normal": 90, "high": 25}
GAUGE_CENTRE, GAUGE_RADIUS = (135, 205), 75


def image_path(ident):
    """Where the photograph of example ``ident`` is saved, relative to the recipe."""
    return f"assets/panel-{ident}.png"


def _point(angle, radius):
    """The pixel at ``angle`` degrees and ``radius`` pixels from the gauge centre."""
    x, y = GAUGE_CENTRE
    return (
        x + round(radius * math.cos(math.radians(angle))),
        y - round(radius * math.sin(math.radians(angle))),
    )


def draw_panel(model, unit, symptoms, seed):
    """An invented drawing of a bench air compressor's control panel, standing in for a
    photograph: a nameplate with the model and unit, a pressure gauge with a green and a red
    band, three indicator lamps (green, amber, red) and an oil sight glass with MAX and MIN marks.
    ``symptoms`` are the abnormal things it shows (see ``helpers.SYMPTOMS``); everything else is
    drawn normal: needle in the green band, only the green lamp lit, oil between the marks."""
    found = set(symptoms)
    if not found or not found <= set(helpers.SYMPTOMS):
        raise ValueError(f"symptoms must be a non-empty subset of {sorted(helpers.SYMPTOMS)}")
    if {"gauge_low", "gauge_high"} <= found:
        raise ValueError("the needle cannot be both low and high")
    canvas = si.Canvas(480, 360, "paper", seed=seed)
    canvas.rect(14, 14, 452, 332, "light", outline="ink", outline_width=2, name="cabinet")
    canvas.rect(36, 32, 168, 58, "white", outline="ink", name="nameplate")
    canvas.text(46, 40, model, "ink", 2, name="model_text")
    canvas.text(46, 64, f"UNIT {unit}", "ink", 2, name="unit_text")
    left, top = GAUGE_CENTRE[0] - GAUGE_RADIUS, GAUGE_CENTRE[1] - GAUGE_RADIUS
    canvas.ellipse(
        left,
        top,
        2 * GAUGE_RADIUS,
        2 * GAUGE_RADIUS,
        "white",
        outline="ink",
        outline_width=2,
        name="gauge",
    )
    for index, angle in enumerate(range(70, 114, 4)):
        canvas.line(*_point(angle, 56), *_point(angle, 68), "green", 3, name=f"green_band_{index}")
    for index, angle in enumerate(range(10, 42, 4)):
        canvas.line(*_point(angle, 56), *_point(angle, 68), "red", 3, name=f"red_band_{index}")
    reading = "low" if "gauge_low" in found else "high" if "gauge_high" in found else "normal"
    canvas.line(*GAUGE_CENTRE, *_point(NEEDLE[reading], 58), "ink", 3, name="needle")
    canvas.ellipse(GAUGE_CENTRE[0] - 6, GAUGE_CENTRE[1] - 6, 12, 12, "ink", name="hub")
    if "glass_cracked" in found:
        points = [(78, 160), (104, 186), (96, 204), (128, 230), (122, 250), (160, 268)]
        for index, (start, end) in enumerate(zip(points, points[1:], strict=False)):
            canvas.line(*start, *end, "dark", 2, name=f"crack_{index}")
    lamps = (("green", True), ("amber", "amber_lamp" in found), ("red", "red_lamp" in found))
    for index, (colour, lit) in enumerate(lamps):
        x = 262 + 62 * index
        canvas.ellipse(
            x,
            44,
            40,
            40,
            colour if lit else "grey",
            outline="ink",
            outline_width=2,
            name=f"lamp_{colour}",
        )
    canvas.rect(300, 136, 44, 130, "white", outline="ink", outline_width=2, name="sight_glass")
    oil_top = 246 if "oil_low" in found else 170
    canvas.rect(302, oil_top, 40, 264 - oil_top, "amber", name="oil")
    canvas.line(296, 160, 348, 160, "ink", 2, name="max_mark")
    canvas.line(296, 232, 348, 232, "ink", 2, name="min_mark")
    canvas.text(356, 154, "MAX", "ink", 2, name="max_text")
    canvas.text(356, 226, "MIN", "ink", 2, name="min_text")
    canvas.lighting(90 + seed % 12, gradient_percent=10)
    canvas.noise(2)
    return canvas.provenance(
        "build_fixtures.py:draw_panel",
        {"model": model, "unit": unit, "symptoms": sorted(found), "seed": seed},
    )


def draw(row):
    """The canvas of one row: the drawing shows the unit its metadata names."""
    unit = row[6]
    return draw_panel(helpers.REGISTER[unit], unit, row[4], row[8])


def describe(row):
    """What the drawing of ``row`` shows, in words, for the manifest."""
    unit = row[6]
    shown = " and ".join(helpers.SYMPTOMS[s] for s in row[4])
    return (
        f"An invented drawing of the control panel of a {helpers.REGISTER[unit]} bench air "
        f"compressor, unit {unit}, standing in for a photograph; it shows {shown} (seed {row[8]})."
    )


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    A validation error or ``si.RegenerationMismatch`` leaves all destination PNGs unchanged.
    Installation is atomic per file, not a rollback transaction for later I/O failures."""
    images = []
    for row in rows:
        images.append((draw(row), image_path(row[0]), describe(row)))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
        if canvases is not None:
            canvases.append(canvas)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def _fields(row):
    ident, _split, _case, unit, _symptoms, reported, photo_unit, taken, seed, target, at = row[:11]
    library = {
        "seed": seed,
        "target_characters": target,
        "at": dict(zip(helpers.PARTS, at, strict=True)),
    }
    order = {"unit": unit, "reported": reported}
    photo = {"path": image_path(ident), "unit": photo_unit, "taken": taken}
    return {"order": order, "library": library, "photo": photo}


def gold_label(row):
    """The gold label of one row: the check the library prescribes for what was drawn on the
    unit's model, and the outcome a correct selection records."""
    fields = _fields(row)
    check = helpers.gold_check(helpers.REGISTER[row[6]], row[4])
    return {
        "check": check,
        "outcome": helpers.gold_outcome(fields, check),
        "case": row[2],
        "symptoms": sorted(row[4]),
    }


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. ``canvases`` is accepted for the scaffold's interface; the gold label comes
    from the row's drawn symptoms, which are the same values the drawing was made from."""
    del canvases
    inputs, labels = [], []
    for row in rows:
        ident, split = row[0], row[1]
        fields = _fields(row)
        state, questions, assets = helpers.build_request(fields, root=HERE)
        key = replay_key(state, questions, assets=assets)
        if keys is not None:
            keys.append(key)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            labels.append({"id": ident, "label": gold_label(row)})
    return inputs, labels


def probabilities(spec):
    """``{option: probability}`` from ``(top, p, runner-up, p2)``: the rest is spread evenly."""
    top, p_top, runner, p_runner = spec
    others = [name for name in helpers.OPTIONS if name not in (top, runner)]
    rest = round((1 - p_top - p_runner) / len(others), 4)
    values = {name: rest for name in others}
    values[top], values[runner] = p_top, p_runner
    return {name: values[name] for name in helpers.OPTIONS}


def answers_for(row, provenance: Provenance, *, canvas=None):
    """{question name: answer} for one row: its synthetic Choice distribution."""
    del canvas
    return {helpers.QUESTION: ChoiceAnswer.from_probabilities(probabilities(row[11]), provenance)}


def build_responses(rows, *, canvases=None, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    responses = {}
    for index, row in enumerate(rows):
        if keys is None:
            state, questions, assets = helpers.build_request(_fields(row), root=HERE)
            key = replay_key(state, questions, assets=assets)
        else:
            key = keys[index]
        canvas = None if canvases is None else canvases[index]
        answers = answers_for(row, Provenance.synthetic(), canvas=canvas)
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
        raise SystemExit("ROWS in build_fixtures.py is empty: add examples first")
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
