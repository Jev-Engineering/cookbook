"""Write assets/, assets-manifest.json and fixtures/ for recipe 65.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are an invented shelf bay drawn here with jev_cookbook.synthetic_images
(docs/synthetic-images.md): no real store, product, brand or captured photograph. The product
groups' names are invented (``helpers.GROUPS``). ``planogram`` draws the approved planogram of a
bay from ``helpers.PLANOGRAMS``; ``shelf_photo`` draws a photograph of the same bay and applies the
named changes of ``helpers.CHANGES`` to it. The gold label of a photograph is read from the
changes that were drawn (``helpers.gold_label``), never typed in beside the example. The
responses are synthetic and deliberately imperfect. The replay keys come from the same
``build_request`` the notebook uses, and cover the images' bytes. See docs/fixtures.md and
docs/vision.md.

Each split photographs its own bays (validation a and b, test c and d, the demo e), so no
planogram and no photograph is shared between the scored splits. Every photograph carries its
own capture stamp, so no two photographs have the same bytes.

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

MISPLACED, MISSING = helpers.MISPLACED, helpers.MISSING

# (id, split, capture identifier, bay, the changes drawn in the photograph, answer overrides)
# The overrides replace the default stored answer of a proposition with a probability of yes.
# Every other answer comes from the defaults in ``answers_for``. Several are wrong on purpose, so
# the evaluation has errors to find.
ROWS = [
    ("v01", "validation", "S-1001", "a", (), {}),
    ("v02", "validation", "S-1002", "b", (), {}),
    ("v03", "validation", "S-1003", "a", ("dim_light",), {MISSING: 0.68}),
    ("v04", "validation", "S-1004", "b", ("nudged", "price_changed"), {MISPLACED: 0.6}),
    ("v05", "validation", "S-1005", "a", ("turned_package",), {}),
    ("v06", "validation", "S-1006", "b", ("price_changed", "dim_light"), {}),
    ("v07", "validation", "S-1007", "a", ("swap_neighbours",), {}),
    ("v08", "validation", "S-1008", "b", ("swap_shelves",), {}),
    ("v09", "validation", "S-1009", "a", ("swap_neighbours", "dim_light"), {MISPLACED: 0.47}),
    ("v10", "validation", "S-1010", "b", ("empty_top",), {}),
    ("v11", "validation", "S-1011", "a", ("empty_bottom",), {}),
    ("v12", "validation", "S-1012", "b", ("empty_top", "nudged"), {MISPLACED: 0.55}),
    ("v13", "validation", "S-1013", "a", ("empty_bottom", "turned_package"), {MISSING: 0.52}),
    ("v14", "validation", "S-1014", "b", ("swap_neighbours", "empty_top"), {}),
    ("v15", "validation", "S-1015", "a", ("swap_shelves", "empty_bottom"), {}),
    ("v16", "validation", "S-1016", "b", ("swap_shelves", "empty_top", "dim_light"), {}),
    ("t01", "test", "S-2001", "c", (), {}),
    ("t02", "test", "S-2002", "d", (), {}),
    ("t03", "test", "S-2003", "c", ("dim_light",), {MISSING: 0.33}),
    ("t04", "test", "S-2004", "d", ("turned_package", "price_changed"), {}),
    ("t05", "test", "S-2005", "c", ("nudged",), {MISPLACED: 0.89}),
    ("t06", "test", "S-2006", "d", ("dim_light", "nudged"), {MISSING: 0.58}),
    ("t07", "test", "S-2007", "c", ("swap_shelves",), {}),
    ("t08", "test", "S-2008", "d", ("swap_neighbours",), {}),
    ("t09", "test", "S-2009", "c", ("swap_neighbours", "nudged"), {MISPLACED: 0.52}),
    ("t10", "test", "S-2010", "d", ("empty_bottom",), {}),
    ("t11", "test", "S-2011", "c", ("empty_top",), {}),
    ("t12", "test", "S-2012", "d", ("empty_bottom", "dim_light"), {}),
    ("t13", "test", "S-2013", "c", ("empty_top", "price_changed"), {MISSING: 0.61}),
    ("t14", "test", "S-2014", "d", ("swap_neighbours", "empty_bottom"), {}),
    ("t15", "test", "S-2015", "c", ("swap_shelves", "empty_top"), {}),
    ("t16", "test", "S-2016", "d", ("swap_shelves", "empty_bottom", "turned_package"), {}),
    ("d01", "demo", "S-3001", "e", ("swap_neighbours", "empty_top"), {}),
]

# Default stored answers. A proposition that is true gets a probability of yes from PRESENT, one
# that is false from ABSENT, each picked by the row's position so the values vary.
PRESENT = (0.93, 0.86, 0.9, 0.84, 0.95)
ABSENT = (0.06, 0.11, 0.08, 0.13, 0.04, 0.09)

PHOTO_WIDTH, PHOTO_HEIGHT = 640, 480  # every shelf photograph
PLAN_WIDTH, PLAN_HEIGHT = 640, 360  # every planogram

# Where the parts of the bay are drawn in a photograph, in pixels: the left edge of the first
# slot, the width of a slot, the top of each shelf's packages, and a package's size.
SLOT_X, SLOT_WIDTH = 60, 130
SHELF_TOP = (74, 254)
FACINGS, FACING_WIDTH, FACING_GAP, FACING_HEIGHT = 3, 36, 4, 104
NUDGE = 6  # how far "nudged" moves slot 1-3's packages; they stay inside their slot
NEW_PRICE = "0.79"  # what the tag under slot 2-3 shows after "price_changed"


def emblem(c, kind, x, y, size, colour):
    """A group's emblem, ``size`` pixels square, with its top-left at ``(x, y)``."""
    if kind == "disc":
        c.ellipse(x, y, size, size, colour)
    elif kind == "ring":
        c.ellipse(x, y, size, size, "white", outline=colour, outline_width=max(2, size // 5))
    elif kind == "triangle":
        c.triangle(x, y, size, size, colour)
    elif kind == "square":
        c.rect(x + size // 8, y + size // 8, size - size // 4, size - size // 4, colour)
    elif kind == "bars":
        bar = max(2, size // 4)
        c.rect(x, y, bar, size, colour)
        c.rect(x + size - bar, y, bar, size, colour)
    else:
        raise ValueError(f"no emblem {kind!r}")


def planogram(*, bay):
    """The approved planogram of ``bay``: a flat diagram of two shelves of four slots each."""
    c = si.Canvas(PLAN_WIDTH, PLAN_HEIGHT, "paper")
    c.text(24, 14, f"PLANOGRAM BAY {bay.upper()}", "ink", 2)
    assigned = zip(helpers.SLOTS, helpers.PLANOGRAMS[bay], strict=True)
    for index, (slot, name) in enumerate(assigned):
        group = helpers.GROUPS[name]
        row, column = divmod(index, helpers.SLOTS_PER_SHELF)
        x, y = 24 + column * 150, 40 + row * 158
        c.rect(x, y, 142, 150, "white", outline="ink")
        c.rect(x + 16, y + 10, 110, 72, group.colour, outline="ink")
        c.rect(x + 51, y + 26, 40, 40, "white")
        emblem(c, group.emblem, x + 57, y + 32, 28, group.colour)
        c.centered_text((x, y + 90, x + 142, y + 108), name, "ink", 2)
        c.centered_text((x, y + 120, x + 142, y + 134), f"SLOT {slot}", "dark", 1)
    return c.provenance("build_fixtures.py:planogram", {"bay": bay})


def package(c, group, x, top, *, name, turned=False):
    """One package of ``group`` on the shelf, recorded on the canvas as ``name``; ``turned`` draws
    it side-on, as a narrow strip."""
    if turned:
        c.rect(x + 11, top, 14, FACING_HEIGHT, group.colour, outline="ink", name=name)
        return
    c.rect(x, top, FACING_WIDTH, FACING_HEIGHT, group.colour, outline="ink", name=name)
    c.rect(x + 2, top + 24, FACING_WIDTH - 4, 46, "white")
    emblem(c, group.emblem, x + 8, top + 28, 20, group.colour)
    c.centered_text((x + 2, top + 54, x + FACING_WIDTH - 2, top + 66), group.name, "ink", 1)


def shelf_photo(*, bay, capture, stamp, changes=()):
    """One 640x480 photograph of ``bay`` with ``changes`` applied and a capture stamp.

    ``changes`` names entries of ``helpers.CHANGES``; a change the photograph does not know how to
    draw raises before anything is saved, and so do two changes that touch one slot. The tags
    under the slots always show the planogram, because a shelf-edge tag stays where it is put.
    Every length is an integer, so the pixels are the same on every Python.
    """
    unknown = sorted(set(changes) - set(helpers.CHANGES))
    if unknown:
        raise ValueError(f"shelf_photo does not draw {unknown}")
    helpers.gold_label(changes)  # refuses two changes that touch one slot
    placed = dict(zip(helpers.SLOTS, helpers.PLANOGRAMS[bay], strict=True))
    for change in ("swap_neighbours", "swap_shelves"):
        if change in changes:
            first, second = helpers.CHANGES[change][1]
            placed[first], placed[second] = placed[second], placed[first]
    for change in ("empty_top", "empty_bottom"):
        if change in changes:
            placed[helpers.CHANGES[change][1][0]] = None
    c = si.Canvas(PHOTO_WIDTH, PHOTO_HEIGHT, "light")
    c.rect(40, 30, 560, 420, "dark")
    c.rect(52, 42, 536, 396, "grey")
    for shelf, top in enumerate(SHELF_TOP, start=1):
        c.rect(52, top + FACING_HEIGHT, 536, 14, "mid", outline="dark")
        for position in range(1, helpers.SLOTS_PER_SHELF + 1):
            slot = f"{shelf}-{position}"
            slot_x = SLOT_X + (position - 1) * SLOT_WIDTH
            planned = helpers.GROUPS[helpers.PLANOGRAMS[bay][helpers.SLOTS.index(slot)]]
            price = NEW_PRICE if "price_changed" in changes and slot == "2-3" else planned.price
            tag = c.rect(slot_x + 24, top + FACING_HEIGHT + 18, 82, 22, "white", outline="ink")
            c.centered_text(tag, f"{planned.name} {price}", "ink", 1, name=f"tag {slot}")
            if placed[slot] is None:
                continue
            group = helpers.GROUPS[placed[slot]]
            left = slot_x + 8 + (NUDGE if "nudged" in changes and slot == "1-3" else 0)
            for facing in range(FACINGS):
                turned = "turned_package" in changes and slot == "1-1" and facing == 1
                x = left + facing * (FACING_WIDTH + FACING_GAP)
                package(c, group, x, top, name=f"package {slot} {facing + 1}", turned=turned)
    c.lighting(100, gradient_percent=12)
    if "dim_light" in changes:
        c.lighting(70, gradient_percent=36)
    c.blur(1)
    c.text(44, 458, stamp, "dark", 1)
    parameters = {"bay": bay, "capture": capture, "stamp": stamp, "changes": list(changes)}
    return c.provenance("build_fixtures.py:shelf_photo", parameters)


def stamp_for(row):
    """The capture stamp printed on a row's photograph: camera, capture identifier and time."""
    index = ROWS.index(row) if row in ROWS else 0
    return f"CAM 2  {row[2]}  {9 + index % 9:02d}:{(index * 7) % 60:02d}"


def photo_path(ident):
    """Where the photograph of example ``ident`` is saved, relative to the recipe."""
    return f"assets/shelf-{ident}.png"


def describe_planogram(bay):
    """What the manifest says a planogram shows."""
    return f"The approved planogram of invented shelf bay {bay!r}, with invented product groups."


def describe_photo(bay, changes):
    """What the manifest says a photograph shows."""
    shown = ", ".join(changes) if changes else "no change"
    return f"An invented shelf bay {bay!r} with invented product groups, drawn with: {shown}."


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    The planogram of each bay the rows use is saved once, then each row's photograph.
    ``canvases`` receives one photograph canvas per row, in row order. A validation error or
    ``si.RegenerationMismatch`` leaves all destination PNGs unchanged. Installation is atomic per
    file, not a rollback transaction for later I/O failures."""
    bays = sorted({row[3] for row in rows})
    images = [
        (planogram(bay=bay), helpers.planogram_path(bay), describe_planogram(bay)) for bay in bays
    ]
    photos = []
    for row in rows:
        ident, _split, capture, bay, changes, _answers = row
        helpers.gold_label(changes)  # an unlabelled change raises here, before any file is written
        canvas = shelf_photo(bay=bay, capture=capture, stamp=stamp_for(row), changes=changes)
        photos.append(canvas)
        images.append((canvas, photo_path(ident), describe_photo(bay, changes)))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (_canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
    if canvases is not None:
        canvases.extend(photos)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def _fields(row):
    return {"capture": row[2], "bay": row[3], "photo": photo_path(row[0])}


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. The gold label is read from the changes that were drawn; the demo example
    has none."""
    inputs, labels = [], []
    for row in rows:
        ident, split = row[0], row[1]
        fields = _fields(row)
        state, questions, assets = helpers.build_request(fields)
        key = replay_key(state, questions, assets=assets)
        if keys is not None:
            keys.append(key)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            labels.append({"id": ident, "label": helpers.gold_label(row[4])})
    return inputs, labels


def answers_for(row, provenance: Provenance):
    """{proposition: answer} for one row: a probability of yes per proposition, from the defaults
    above with the row's overrides applied."""
    index = ROWS.index(row) if row in ROWS else 0
    _ident, _split, _capture, _bay, changes, overrides = row
    unknown = sorted(set(overrides) - set(helpers.PROPOSITIONS))
    if unknown:
        raise ValueError(f"row {row[0]!r}: {unknown} are not question names")
    label = helpers.gold_label(changes)
    answers = {}
    for position, proposition in enumerate(helpers.PROPOSITIONS):
        if label[proposition]:
            default = PRESENT[(index + position) % len(PRESENT)]
        else:
            default = ABSENT[(index + position) % len(ABSENT)]
        answers[proposition] = NoulAnswer(overrides.get(proposition, default), provenance)
    return answers


def build_responses(rows, *, canvases=None, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    responses = {}
    for index, row in enumerate(rows):
        if keys is None:
            state, questions, assets = helpers.build_request(_fields(row))
            key = replay_key(state, questions, assets=assets)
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
