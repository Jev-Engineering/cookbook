"""Write assets/, assets-manifest.json and fixtures/ for recipe 94.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

Each row audits one statement in a long shutdown inspection report against one inspection
drawing. The report text is not stored: ``fields["report"]`` holds the parameters that generate it
with ``helpers.build_report`` (a seed, a target size in characters, the statement and where any
entry that bears on it sits), so inputs.jsonl stays readable. The drawings stand in for
photographs: ``draw_photo`` composes them from ``jev_cookbook.synthetic_images`` primitives, with no
photograph, brand, person or third-party picture, and the gold tags of the two photograph
propositions come from the view that was drawn, not typed in. The gold tag of the report
proposition comes from the kind of entry the generator placed. The responses are synthetic and
deliberately imperfect. The replay keys come from the same ``build_request`` the notebook uses,
and cover the images' bytes. See docs/fixtures.md, docs/vision.md and docs/offline-and-live.md.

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

# What a drawn view says about the condition the statement asserts.
SHOWS = {"guard": "fitted", "tray": "dry"}
CONTRADICTS = {"guard": "missing", "tray": "wet"}
COVERED = "covered"

# (id, split, audited asset, claim, drawn view of the claimed part, entry that bears on the
# statement as (kind, position, named by register description) or None, target characters,
# statement position, the asset the photograph's metadata names, the day it was taken, drawing
# and report seed, synthetic probabilities of yes for photo_shows, photo_contradicts and
# record_supports)
ROWS = [
    (
        "v01",
        "validation",
        "PUMP-07",
        "guard",
        "fitted",
        ("observed", 0.15, False),
        40000,
        0.9,
        "PUMP-07",
        "2026-03-12",
        101,
        (0.94, 0.04, 0.91),
    ),
    (
        "v02",
        "validation",
        "PUMP-04",
        "tray",
        "dry",
        None,
        40000,
        0.7,
        "PUMP-04",
        "2026-03-11",
        102,
        (0.92, 0.06, 0.08),
    ),
    (
        "v03",
        "validation",
        "PUMP-09",
        "guard",
        "missing",
        ("observed", 0.5, True),
        80000,
        0.95,
        "PUMP-09",
        "2026-03-13",
        103,
        (0.05, 0.93, 0.88),
    ),
    (
        "v04",
        "validation",
        "PUMP-03",
        "tray",
        "wet",
        ("planned", 0.4, False),
        40000,
        0.8,
        "PUMP-03",
        "2026-03-10",
        104,
        (0.07, 0.95, 0.78),
    ),
    (
        "v05",
        "validation",
        "PUMP-07",
        "guard",
        COVERED,
        ("observed", 0.5, True),
        160000,
        0.97,
        "PUMP-07",
        "2026-03-13",
        105,
        (0.08, 0.06, 0.86),
    ),
    (
        "v06",
        "validation",
        "PUMP-11",
        "tray",
        COVERED,
        ("planned", 0.2, False),
        80000,
        0.85,
        "PUMP-11",
        "2026-03-12",
        106,
        (0.1, 0.05, 0.3),
    ),
    (
        "v07",
        "validation",
        "PUMP-04",
        "guard",
        COVERED,
        None,
        40000,
        0.6,
        "PUMP-04",
        "2026-03-11",
        107,
        (0.06, 0.04, 0.07),
    ),
    (
        "v08",
        "validation",
        "PUMP-09",
        "tray",
        COVERED,
        ("observed", 0.95, False),
        80000,
        0.3,
        "PUMP-09",
        "2026-03-10",
        108,
        (0.1, 0.08, 0.9),
    ),
    (
        "v09",
        "validation",
        "PUMP-07",
        "guard",
        "fitted",
        ("observed", 0.3, False),
        40000,
        0.9,
        "PUMP-04",
        "2026-03-12",
        109,
        (0.1, 0.05, 0.88),
    ),
    (
        "v10",
        "validation",
        "PUMP-03",
        "tray",
        "dry",
        None,
        40000,
        0.75,
        "PUMP-03",
        "2026-03-11",
        110,
        (0.62, 0.1, 0.06),
    ),
    (
        "v11",
        "validation",
        "PUMP-11",
        "guard",
        "missing",
        None,
        80000,
        0.9,
        "PUMP-11",
        "2026-03-13",
        111,
        (0.08, 0.35, 0.05),
    ),
    (
        "v12",
        "validation",
        "PUMP-07",
        "tray",
        "dry",
        ("observed", 0.5, True),
        40000,
        0.9,
        "PUMP-07",
        "2026-02-20",
        112,
        (0.9, 0.05, 0.85),
    ),
    (
        "t01",
        "test",
        "PUMP-04",
        "guard",
        "fitted",
        ("planned", 0.3, False),
        40000,
        0.9,
        "PUMP-04",
        "2026-03-12",
        201,
        (0.93, 0.05, 0.1),
    ),
    (
        "t02",
        "test",
        "PUMP-07",
        "tray",
        "dry",
        ("observed", 0.6, False),
        80000,
        0.92,
        "PUMP-07",
        "2026-03-13",
        202,
        (0.95, 0.03, 0.9),
    ),
    (
        "t03",
        "test",
        "PUMP-03",
        "guard",
        "missing",
        ("observed", 0.5, True),
        160000,
        0.96,
        "PUMP-03",
        "2026-03-13",
        203,
        (0.04, 0.9, 0.84),
    ),
    (
        "t04",
        "test",
        "PUMP-09",
        "tray",
        "wet",
        None,
        40000,
        0.8,
        "PUMP-09",
        "2026-03-11",
        204,
        (0.06, 0.92, 0.05),
    ),
    (
        "t05",
        "test",
        "PUMP-11",
        "guard",
        COVERED,
        ("observed", 0.5, True),
        160000,
        0.97,
        "PUMP-11",
        "2026-03-13",
        205,
        (0.07, 0.05, 0.83),
    ),
    (
        "t06",
        "test",
        "PUMP-07",
        "tray",
        COVERED,
        ("observed", 0.05, False),
        80000,
        0.9,
        "PUMP-07",
        "2026-03-12",
        206,
        (0.05, 0.04, 0.92),
    ),
    (
        "t07",
        "test",
        "PUMP-04",
        "guard",
        COVERED,
        ("planned", 0.6, False),
        40000,
        0.85,
        "PUMP-04",
        "2026-03-12",
        207,
        (0.05, 0.06, 0.1),
    ),
    (
        "t08",
        "test",
        "PUMP-09",
        "tray",
        COVERED,
        None,
        40000,
        0.7,
        "PUMP-09",
        "2026-03-10",
        208,
        (0.04, 0.05, 0.04),
    ),
    (
        "t09",
        "test",
        "PUMP-03",
        "guard",
        COVERED,
        ("observed", 0.45, True),
        160000,
        0.97,
        "PUMP-03",
        "2026-03-13",
        209,
        (0.06, 0.05, 0.2),
    ),
    (
        "t10",
        "test",
        "PUMP-11",
        "tray",
        COVERED,
        None,
        80000,
        0.8,
        "PUMP-11",
        "2026-03-12",
        210,
        (0.91, 0.06, 0.07),
    ),
    (
        "t11",
        "test",
        "PUMP-07",
        "guard",
        "fitted",
        ("observed", 0.2, False),
        40000,
        0.9,
        "PUMP-07",
        "2026-03-12",
        211,
        (0.58, 0.08, 0.9),
    ),
    (
        "t12",
        "test",
        "PUMP-09",
        "guard",
        "missing",
        None,
        40000,
        0.85,
        "PUMP-11",
        "2026-03-11",
        212,
        (0.05, 0.09, 0.06),
    ),
    (
        "d01",
        "demo",
        "PUMP-07",
        "guard",
        COVERED,
        ("observed", 0.5, True),
        120000,
        0.96,
        "PUMP-07",
        "2026-03-13",
        301,
        (0.06, 0.05, 0.9),
    ),
]


def image_path(ident):
    """Where the drawing of example ``ident`` is saved, relative to the recipe."""
    return f"assets/photo-{ident}.png"


def draw_photo(tag, claim, view, seed):
    """An invented inspection drawing of a belt-driven pump on a base frame, standing in for a
    photograph: a motor with an asset tag, a pump casing, a belt drive above them and a drip tray
    in front. ``view`` is what the drawing shows of the part ``claim`` names (``fitted``,
    ``missing`` or ``covered`` for the belt guard; ``dry``, ``wet`` or ``covered`` for the drip
    tray). The other part is drawn uncovered, in a state the seed picks."""
    if claim not in SHOWS:
        raise ValueError(f"unknown claim {claim!r}")
    allowed = (SHOWS[claim], CONTRADICTS[claim], COVERED)
    if view not in allowed:
        raise ValueError(f"view for {claim!r} must be one of {allowed}, got {view!r}")
    canvas = si.Canvas(480, 360, "paper", seed=seed)
    guard = view if claim == "guard" else ("fitted", "missing")[seed % 2]
    tray = view if claim == "tray" else ("dry", "wet")[(seed // 2) % 2]
    canvas.rect(0, 250, 480, 110, "light", name="floor")
    canvas.rect(50, 236, 380, 16, "dark", name="base")
    canvas.rect(70, 150, 140, 86, "blue", outline="ink", name="motor")
    for index, x in enumerate(range(80, 200, 18)):
        canvas.line(x, 156, x, 190, "navy", 3, name=f"fin_{index}")
    canvas.rect(84, 198, 112, 28, "white", outline="ink", name="tag")
    canvas.text(99, 205, tag, "ink", 2, name="tag_text")
    canvas.ellipse(285, 148, 120, 88, "teal", outline="ink", name="pump")
    canvas.rect(400, 176, 70, 18, "mid", outline="ink", name="outlet")
    canvas.line(140, 106, 140, 150, "dark", 6, name="motor_shaft")
    canvas.line(342, 112, 342, 148, "dark", 6, name="pump_shaft")
    if guard == COVERED:
        canvas.rect(88, 30, 312, 112, "grey", outline="dark", outline_width=2, name="cloth")
        for index, x in enumerate((150, 230, 320)):
            canvas.line(x, 34, x + 24, 138, "mid", 3, name=f"fold_{index}")
    else:
        canvas.ellipse(118, 62, 44, 44, "mid", outline="ink", name="motor_pulley")
        canvas.ellipse(314, 56, 56, 56, "mid", outline="ink", name="pump_pulley")
        canvas.line(140, 62, 342, 56, "black", 5, name="belt_top")
        canvas.line(140, 106, 342, 112, "black", 5, name="belt_bottom")
        if guard == "fitted":
            canvas.rect(104, 44, 280, 82, "amber", outline="ink", outline_width=2, name="guard")
            for index, x in enumerate(range(120, 380, 16)):
                canvas.line(x, 47, x, 122, "dark", 1, name=f"mesh_{index}")
    if tray == COVERED:
        canvas.rect(250, 250, 205, 52, "mid", outline="ink", name="pallet")
        for index, y in enumerate((262, 276, 290)):
            canvas.line(252, y, 452, y, "dark", 2, name=f"plank_{index}")
    else:
        canvas.rect(270, 262, 170, 26, "grey", outline="ink", outline_width=2, name="tray")
        canvas.rect(276, 266, 158, 18, "mid", name="tray_inside")
        if tray == "wet":
            canvas.ellipse(296, 267, 104, 15, "blue", name="puddle")
            canvas.ellipse(338, 240, 6, 12, "blue", name="drip")
    canvas.lighting(92 + seed % 12, gradient_percent=10)
    canvas.noise(2)
    return canvas.provenance(
        "build_fixtures.py:draw_photo", {"tag": tag, "claim": claim, "view": view, "seed": seed}
    )


def draw(row):
    """The canvas of one row: the drawing names the asset its metadata names."""
    _ident, _split, _asset, claim, view, *_rest = row
    return draw_photo(row[8], claim, view, row[10])


def describe(row):
    """What the drawing of ``row`` shows, in words, for the manifest."""
    _ident, _split, _asset, claim, view, *_rest = row
    part = {"guard": "belt guard", "tray": "drip tray"}[claim]
    shown = {
        "fitted": "fitted over the belt drive",
        "missing": "missing, with the belt and pulleys exposed",
        "dry": "dry",
        "wet": "wet, with a blue puddle and a drip",
        COVERED: "hidden under a cover",
    }[view]
    return (
        f"An invented inspection drawing of a belt-driven pump tagged {row[8]}, standing in for "
        f"a photograph; the {part} is {shown} (seed {row[10]})."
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
    ident, _split, asset, claim, _view, evidence, target, statement_at, photo_asset, taken = row[
        :10
    ]
    seed = row[10]
    if evidence is not None:
        kind, at, by_description = evidence
        evidence = {"kind": kind, "at": at, "by_description": by_description}
    report = {
        "seed": seed,
        "target_characters": target,
        "asset": asset,
        "claim": claim,
        "statement_at": statement_at,
        "evidence": evidence,
    }
    photo = {"path": image_path(ident), "asset": photo_asset, "taken": taken}
    return {"report": report, "photo": photo}


def gold_claims(row):
    """The gold tag of each proposition, from what was drawn and which entry was placed.

    A photograph of another asset shows nothing about the audited asset, whatever state the
    drawn part is in, so both photograph tags are false for it."""
    asset, claim, view, evidence, photo_asset = row[2], row[3], row[4], row[5], row[8]
    same_asset = photo_asset == asset
    return {
        "photo_shows": same_asset and view == SHOWS[claim],
        "photo_contradicts": same_asset and view == CONTRADICTS[claim],
        "record_supports": evidence is not None and evidence[0] == "observed",
    }


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. ``canvases`` is accepted for the scaffold's interface; the gold tags come
    from the row's drawn view, which is the same value the drawing was made from."""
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
            claims = gold_claims(row)
            outcome = helpers.gold_outcome(fields, claims)
            labels.append({"id": ident, "label": {"claims": claims, "outcome": outcome}})
    return inputs, labels


def answers_for(row, provenance: Provenance, *, canvas=None):
    """{question name: answer} for one row: its three synthetic probabilities of yes."""
    del canvas
    return {
        name: NoulAnswer(value, provenance)
        for name, value in zip(helpers.CLAIMS, row[11], strict=True)
    }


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
