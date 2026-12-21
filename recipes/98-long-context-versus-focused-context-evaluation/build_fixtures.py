"""Write assets/, assets-manifest.json and fixtures/ for recipe 98.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses file holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

Every task is an invented maintenance record for an invented bottling line (built by
``helpers.build_record`` from the fields written here) and an invented control panel drawn here
by ``render_panel`` with ``jev_cookbook.synthetic_images`` primitives: no photograph, brand,
person or third-party picture. The gold Box label of each panel comes from what was drawn, not
typed in. The gold cause, isolation and severity of each incident are written in ``GOLD``,
next to nothing but the incident's own words in ``helpers.INCIDENTS``.

The responses are synthetic and deliberately imperfect. An arm whose request does not hold the
incident entry gets an unsure answer that cannot know the tag, cause or impact; an arm whose
request holds it gets a confident answer, except where ``OVERRIDES`` authors a confident slip, an
unsure answer or a misplaced rectangle. The three arms differ in both the number and the kinds of overrides.
The resulting scores illustrate the pipeline and cannot rank the arms. The replay keys come from
the same request builders the notebook uses and cover the panel's bytes. See docs/fixtures.md
and docs/vision.md.

Images are saved under the byte policy of docs/synthetic-images.md. Their bytes are part of the
replay key of each request that carries them, so if a regenerated picture differs from the file
that is already there this script stops and writes nothing more, unless ``--overwrite-assets``
accepts the change.

There are two response files, one per comparison lane. ``responses.json`` is the live-capable
``main`` lane's file. ``responses-saved.json`` is the ``saved`` lane's frozen snapshot. Both are
written here from the same synthetic answer definitions (``arm_requests``), so in the committed
run the two files hold identical answers. That equality is forced by how they are written and
is not a finding about any method. The saved snapshot is never presented as newly recorded
inference.

Generating inputs and labels is kept separate from generating responses, on purpose: once
either responses file holds even one recorded answer (provenance "recorded", captured from a
real Jev call), running this script again must not silently replace it with a synthetic
probability. inputs.jsonl and labels.jsonl are always rewritten from ROWS, because neither ever
holds a model's answer. The two responses files are rewritten together, and only when each of
them does not yet exist or holds only synthetic answers, or --force is given. If either one
holds a recorded or unprovable answer, neither is written. Duplicate JSON keys or missing,
contradictory, or unsupported answer provenance in either file require --force too, and so
does --overwrite-assets, because a redrawn picture changes the replay keys of both files.
"""

import argparse
import json
from pathlib import Path

from jev_cookbook import (
    BoxAnswer,
    ChoiceAnswer,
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

MAIN_RESPONSES = "responses.json"
SAVED_RESPONSES = "responses-saved.json"
RESPONSES_FILES = (MAIN_RESPONSES, SAVED_RESPONSES)

# What each incident entry says, read by hand from its words in helpers.INCIDENTS:
# (cause, isolated before work, severity level 0-3).
GOLD = {
    "pump-winding": ("electrical", True, 2),
    "valve-stem": ("mechanical", False, 1),
    "belt-overload": ("process", True, 3),
    "heater-unknown": ("not_stated", False, 2),
    "mixer-wear": ("mechanical", True, 0),
    "fan-supply": ("electrical", False, 1),
    "compressor-setting": ("process", True, 2),
    "sensor-signal": ("electrical", False, 3),
    "pump-seal": ("mechanical", True, 2),
    "valve-coil": ("electrical", False, 0),
    "conveyor-bearing": ("mechanical", True, 3),
    "heater-scale": ("process", True, 2),
    "mixer-unknown": ("not_stated", False, 1),
    "fan-relay": ("electrical", True, 1),
    "compressor-product": ("process", False, 3),
    "sensor-bracket": ("mechanical", True, 0),
    "pump-cable": ("electrical", True, 2),
}

# (id, split, incident, seed, target characters, sections, evidence section, summary names the
#  day, panel shows the tag). The hard cases: v04 and t04 put the entry near the end of a long
# record (about 240,000 and 400,000 characters); v03, v08, t03 and t08 word their entry without
# any retrieval keyword; v06 and t06 have a summary that does not name the entry's day, so the
# staged arm's first answer cannot point to it; and every row whose last field is False asks for
# a tag the panel does not show. A summary entry (section 0) needs no dependent request.
ROWS = [
    ("v01", "validation", "pump-winding", 101, 20_000, 8, 5, True, True),
    ("v02", "validation", "valve-stem", 102, 14_000, 5, 0, True, True),
    ("v03", "validation", "belt-overload", 103, 30_000, 6, 3, True, False),
    ("v04", "validation", "heater-unknown", 104, 240_000, 10, 9, True, True),
    ("v05", "validation", "mixer-wear", 105, 12_000, 5, 2, True, False),
    ("v06", "validation", "fan-supply", 106, 40_000, 7, 6, False, False),
    ("v07", "validation", "compressor-setting", 107, 18_000, 6, 0, True, True),
    ("v08", "validation", "sensor-signal", 108, 50_000, 9, 4, True, True),
    ("t01", "test", "pump-seal", 201, 24_000, 6, 4, True, True),
    ("t02", "test", "valve-coil", 202, 16_000, 5, 0, True, False),
    ("t03", "test", "conveyor-bearing", 203, 36_000, 8, 7, True, True),
    ("t04", "test", "heater-scale", 204, 400_000, 12, 11, True, True),
    ("t05", "test", "mixer-unknown", 205, 15_000, 5, 3, True, True),
    ("t06", "test", "fan-relay", 206, 22_000, 4, 2, False, False),
    ("t07", "test", "compressor-product", 207, 20_000, 6, 0, True, True),
    ("t08", "test", "sensor-bracket", 208, 28_000, 7, 5, True, False),
    ("d01", "demo", "pump-cable", 301, 15_000, 5, 3, True, True),
]

# Authored departures from "confident when the entry was sent", by (row, arm).
# The README gives the breakdown of these unequal counts by arm and split.
OVERRIDES = {
    ("v01", "full"): "slip_severity",
    ("v02", "retrieved"): "unsure",
    ("v04", "full"): "unsure",
    ("v05", "staged"): "slip_cause",
    ("v07", "retrieved"): "box_off",
    ("v08", "staged"): "slip_isolated",
    ("t01", "staged"): "slip_severity",
    ("t02", "full"): "slip_isolated",
    ("t04", "full"): "unsure",
    ("t05", "retrieved"): "slip_cause",
    ("t03", "staged"): "box_unsure",
    ("t07", "full"): "box_off",
    ("t01", "retrieved"): "box_unsure",
}

SIZE = (512, 384)
CELL_W, CELL_H = 144, 132
SLOTS = [(24 + col * 164, 64 + row * 156) for row in range(2) for col in range(3)]
SYMBOL_COLOURS = {
    "P": "blue",
    "V": "teal",
    "C": "amber",
    "H": "red",
    "M": "purple",
    "F": "green",
    "K": "pink",
    "T": "navy",
}
OTHER_TAGS = (
    "P-109", "V-230", "C-420", "H-511", "M-302", "F-124", "K-251", "T-633", "P-122", "V-215",
    "C-408", "H-527", "M-318", "F-137", "K-240", "T-648",
)  # fmt: skip


def panel_path(ident):
    """Where the panel image of task ``ident`` is saved, relative to the recipe."""
    return f"assets/panel-{ident}.png"


def panel_tags(row):
    """The six tags drawn on a row's panel, left to right and top to bottom.

    When the panel shows the record's tag it sits in a slot chosen from the seed. When it does
    not, the tag with its last two digits swapped stands in that slot instead, a near miss that
    only reading the tag tells apart."""
    _ident, _split, incident, seed, *_rest, shows = row
    tag = helpers.INCIDENTS[incident][0]
    rng = si.Rng(seed)
    others = [t for t in OTHER_TAGS if t[0] != tag[0]]
    tags = [others[rng.below(len(others))] for _ in range(6)]
    while len(set(tags)) < 6:
        tags = [others[rng.below(len(others))] for _ in range(6)]
    slot = seed % 6
    tags[slot] = (
        tag if shows else f"{tag[:3]}{tag[4]}{tag[3]}" if tag[3] != tag[4] else f"{tag[:4]}9"
    )
    return tags


def render_panel(tags, title):
    """Draw an invented control panel: a title bar and six labelled components.

    Each component is a named rectangle (its tag plate and symbol together, the gold Box) holding
    a coloured symbol and the tag in the built-in font."""
    canvas = si.Canvas(*SIZE, background="light", seed=0)
    canvas.rect(0, 0, SIZE[0], 44, "navy")
    canvas.text(18, 14, title, "white", 2)
    for (x, y), tag in zip(SLOTS, tags, strict=True):
        canvas.rect(x, y, CELL_W, CELL_H, "white", outline="dark", outline_width=2, name=tag)
        colour = SYMBOL_COLOURS[tag[0]]
        if tag[0] in "PMF":
            canvas.ellipse(x + 42, y + 14, 60, 60, colour, outline="ink")
        else:
            canvas.rect(x + 42, y + 18, 60, 52, colour, outline="ink")
        canvas.rect(x + 14, y + 86, CELL_W - 28, 32, "paper", outline="ink")
        canvas.centered_text((x + 14, y + 86, x + CELL_W - 14, y + 118), tag, "ink", 3)
    return canvas.provenance("build_fixtures.py:render_panel", {"tags": tags, "title": title})


def draw(row):
    return render_panel(panel_tags(row), "LINE 3 PANEL")


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    A validation error or ``si.RegenerationMismatch`` leaves all destination PNGs unchanged.
    Installation is atomic per file, not a rollback transaction for later I/O failures."""
    images = []
    for row in rows:
        canvas = draw(row)
        description = "An invented Line 3 control panel with six tagged components."
        images.append((canvas, panel_path(row[0]), description))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
        if canvases is not None:
            canvases.append(canvas)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def fields_of(row):
    ident, _split, incident, seed, size, sections, where, points, _shows = row
    return {
        "seed": seed,
        "target_characters": size,
        "sections": sections,
        "evidence_section": where,
        "summary_points": points,
        "incident": incident,
        "panel": panel_path(ident),
    }


def gold_of(row, canvas):
    """The gold label of one scored task, the Box part read from what was drawn."""
    _ident, _split, incident, *_rest, shows = row
    cause, isolated, severity = GOLD[incident]
    tag = helpers.INCIDENTS[incident][0]
    component = canvas.objects[tag].label() if shows else si.absent_label()
    return {
        "cause": cause,
        "isolated": isolated,
        "severity": severity,
        "panel_shows": shows,
        "component": component,
    }


def staged_section(row):
    """The section the staged arm's synthetic first answer names, and its probability.

    The summary itself when it holds the entry; the entry's day when the summary names it; and
    otherwise the first section that is not the entry's, an unsure guess."""
    where, points = row[6], row[7]
    if where == 0:
        return helpers.SUMMARY, 0.86
    if points:
        return f"s{where:02d}", 0.82
    return ("s01" if where != 1 else "s02"), 0.31


def section_answer(row, question, provenance):
    picked, top = staged_section(row)
    options = list(question.criteria)
    rest = (1.0 - top) / (len(options) - 1)
    return ChoiceAnswer.from_probabilities(
        {option: top if option == picked else rest for option in options}, provenance
    )


def _peaked(options, picked, top):
    rest = (1.0 - top) / (len(options) - 1)
    return {option: top if option == picked else rest for option in options}


def _box(pixels, inset=3):
    left, top, right, bottom = pixels
    width, height = SIZE
    return {
        "top": (top + inset) / height,
        "bottom": (bottom - inset) / height,
        "left": (left + inset) / width,
        "right": (right - inset) / width,
    }


def decision_answers(row, mode, canvas, provenance):
    """The five decision answers for one request. ``mode`` is ``good`` (the entry was sent),
    ``blind`` (it was not), ``unsure`` or one of the authored slips in ``OVERRIDES``."""
    incident, slot, shows = row[2], row[3] % 6, row[8]
    cause, isolated, severity = GOLD[incident]
    causes = list(helpers.CAUSES)
    levels = len(helpers.SEVERITY)
    tags = panel_tags(row)
    # The slot holds the record's tag, or its near-miss stand-in when the panel does not show it.
    slot_pixels = canvas.objects[tags[slot]].pixels
    if mode == "blind":
        cause_p = _peaked(causes, "not_stated", 0.4)
        return {
            "cause": ChoiceAnswer.from_probabilities(cause_p, provenance),
            "isolated": NoulAnswer(0.46, provenance),
            "severity": ScoreAnswer.from_probabilities(
                [0.3, 0.3, 0.2, 0.2], helpers.SEVERITY, provenance
            ),
            "panel_shows": NoulAnswer(0.55, provenance),
            "component": BoxAnswer(_box(canvas.objects[tags[0]].pixels, 6), 0.32, provenance),
        }
    unsure = mode == "unsure"
    wrong_cause = causes[(causes.index(cause) + 1) % len(causes)]
    cause_p = _peaked(
        causes, wrong_cause if mode == "slip_cause" else cause, 0.5 if unsure else 0.87
    )
    yes = 0.72 if unsure else 0.93
    believed = (not isolated) if mode == "slip_isolated" else isolated
    level = severity
    if mode == "slip_severity":
        level = severity + 1 if severity < levels - 1 else severity - 1
    score_p = [0.0] * levels
    peak = 0.46 if unsure else 0.85
    for index in range(levels):
        score_p[index] = peak if index == level else (1.0 - peak) / (levels - 1)
    # Without the tag on the panel the rectangle goes round the near miss: confident, and ignored.
    presence = (0.7 if unsure else 0.94) if shows else (0.3 if unsure else 0.05)
    pixels = slot_pixels
    confidence = 0.5 if unsure or mode == "box_unsure" else 0.9
    if mode == "box_off":
        pixels = canvas.objects[tags[(slot + 1) % 6]].pixels
        confidence = 0.88
    return {
        "cause": ChoiceAnswer.from_probabilities(cause_p, provenance),
        "isolated": NoulAnswer(yes if believed else 1.0 - yes, provenance),
        "severity": ScoreAnswer.from_probabilities(score_p, helpers.SEVERITY, provenance),
        "panel_shows": NoulAnswer(presence, provenance),
        "component": BoxAnswer(_box(pixels), confidence, provenance),
    }


def arm_requests(row, canvas):
    """``[(arm, request, answers)]`` for one task, in the order the notebook sends them."""
    fields = fields_of(row)
    provenance = Provenance.synthetic()
    out = []
    for arm in helpers.ARMS:
        picked = staged_section(row)[0] if arm == "staged" else None
        requests = helpers.requests_for(fields, arm, picked)
        for index, request in enumerate(requests):
            final = index == len(requests) - 1
            sent = helpers.evidence_sent(fields, request)
            mode = "good" if sent else "blind"
            if final and sent:
                mode = OVERRIDES.get((row[0], arm), mode)
            answers = decision_answers(row, mode, canvas, provenance)
            if "section" in request.questions:
                answers = {
                    "section": section_answer(row, request.questions["section"], provenance),
                    **answers,
                }
            out.append((arm, request, answers))
    return out


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. A gold Box label is derived from what was drawn."""
    inputs, labels = [], []
    for index, row in enumerate(rows):
        ident, split = row[0], row[1]
        canvas = draw(row) if canvases is None else canvases[index]
        row_keys = [
            replay_key(request.state, request.questions, assets=request.assets)
            for _arm, request, _answers in arm_requests(row, canvas)
        ]
        if keys is not None:
            keys.append(row_keys)
        inputs.append(
            {"id": ident, "split": split, "fields": fields_of(row), "replay_keys": row_keys}
        )
        if split != "demo":
            labels.append({"id": ident, "label": gold_of(row, canvas)})
    return inputs, labels


def build_responses(rows, *, canvases=None, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    responses = {}
    for index, row in enumerate(rows):
        canvas = draw(row) if canvases is None else canvases[index]
        for _arm, request, answers in arm_requests(row, canvas):
            key = replay_key(request.state, request.questions, assets=request.assets)
            responses[key] = DecisionResult(answers, "synthetic").to_dict()
    return responses


def build_saved_responses(rows, *, canvases=None):
    """``{replay_key: stored response}`` for the saved lane's snapshot, with the images saved.

    It is written from the same ``arm_requests`` definitions as ``build_responses``, so the
    saved file holds the same synthetic answers for the same keys in the committed run, and
    the equality is forced by construction. Always synthetic, like ``build_responses``.
    """
    return build_responses(rows, canvases=canvases)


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


def _protected(folder: Path) -> list[Path]:
    """The responses files in ``folder`` that hold a recorded answer or cannot be proved synthetic.

    Both lanes' files are checked by the same rule. A file that does not exist holds nothing to
    protect, and one that cannot be read or has ambiguous JSON stops the script in
    ``_is_recorded``.
    """
    return [folder / name for name in RESPONSES_FILES if _is_recorded(folder / name)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write this recipe's assets/ and fixtures/.")
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "overwrite both responses files even if either is recorded or its provenance "
            "cannot be checked"
        ),
    )
    parser.add_argument(
        "--overwrite-assets",
        action="store_true",
        help="accept an image that differs from the committed file (its replay keys change)",
    )
    args = parser.parse_args()
    if not ROWS:
        raise SystemExit("ROWS in build_fixtures.py is empty")
    if args.overwrite_assets and not args.force and (held := _protected(HERE / "fixtures")):
        # A redrawn picture changes the replay key of every request that carries it, which would
        # orphan the recorded answers kept in either responses file; refuse before any file is
        # touched.
        raise SystemExit(
            f"refusing --overwrite-assets: {', '.join(str(path) for path in held)} holds a "
            "recorded response or ambiguous provenance, and a changed picture changes its "
            "replay keys (pass --force too to rewrite both responses files); nothing was written"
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
    held = [] if args.force else _protected(folder)
    if held:
        message = (
            f"refusing to overwrite {', '.join(str(path) for path in held)}: it holds a "
            "recorded response or ambiguous provenance (pass --force to overwrite it anyway). "
            "Neither responses file was written."
        )
        stale = [
            folder / name for name in RESPONSES_FILES if _unresolved_keys(inputs, folder / name)
        ]
        if stale:
            message += (
                "\ninputs.jsonl and labels.jsonl above were rewritten from ROWS, "
                "the responses files were not, and at least one of the keys the rewritten "
                f"inputs ask for is missing from {', '.join(str(path) for path in stale)}. "
                "The files are desynchronised until you --force a rewrite or record the "
                "missing answers."
            )
        raise SystemExit(message)
    responses = build_responses(ROWS, canvases=canvases, keys=keys)
    saved = build_saved_responses(ROWS, canvases=canvases)
    # dump_responses is the serialization the recorder writes with (top-level keys sorted, each
    # response keeping the field order DecisionResult.to_dict() emits), so a recording's diff
    # stays limited to the values that actually changed.
    for name, data in ((MAIN_RESPONSES, responses), (SAVED_RESPONSES, saved)):
        (folder / name).write_text(dump_responses(data), encoding="utf-8", newline="\n")
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(responses)} responses")
    print(f"wrote {len(saved)} saved responses (a synthetic snapshot, never newly recorded)")


if __name__ == "__main__":
    main()
