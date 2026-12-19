"""Write assets/, assets-manifest.json and fixtures/ for recipe 71.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are invented bracket assemblies drawn here with jev_cookbook.synthetic_images
primitives (docs/synthetic-images.md): no photograph, product, brand, person or third-party
picture. Four of them are the rubric's reference images, one per level (helpers.REFERENCES says
which faults each shows), and the rest are the queries. The gold level of a query is derived from
the faults that were drawn and the bracket's offset (helpers.gold_level), never typed in. The
responses are synthetic and deliberately imperfect. The replay keys come from the same
``build_request`` and ``build_questions`` the notebook uses, and cover the bytes of every image a
request carries, the references in the criteria included. See docs/fixtures.md and docs/vision.md.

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
    Provenance,
    ScoreAnswer,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

WIDTH, HEIGHT = 400, 300  # every image: at least 280 pixels on each side
CONDITIONS = ("reference", "bench", "dim", "noisy")

# What was drawn for each example, and what the stored answer is.
#   faults    names from helpers.FAULTS: what is wrong with the assembly (empty: nothing)
#   offset    how far, in pixels, the bracket sits right (+) or left (-) of its rail's centre
#   condition how the picture was taken: "bench" (the references' even light, the assembly only
#             shifted on the bench), "dim" (a shadow across it) or "noisy" (sensor noise and a
#             soft blur)
#   weights   the stored answer's weight for each level, lowest first; a probability is a weight
#             over their total of 100, so the stored answers are plain integers over 100
# (id, split, capture, faults, offset, condition, seed, weights)
ROWS = [
    ("v01", "validation", "A-1001", (), 0, "bench", 11, (1, 1, 6, 92)),
    ("v02", "validation", "A-1002", (), 0, "dim", 12, (1, 2, 9, 88)),
    ("v03", "validation", "A-1003", (), 4, "noisy", 13, (2, 3, 15, 80)),
    ("v04", "validation", "A-1004", (), 24, "bench", 14, (2, 6, 80, 12)),
    ("v05", "validation", "A-1005", (), -22, "dim", 15, (3, 8, 70, 19)),
    ("v06", "validation", "A-1006", ("bolt_br",), 0, "bench", 16, (5, 85, 7, 3)),
    ("v07", "validation", "A-1007", ("bolt_tl",), 0, "noisy", 17, (6, 72, 14, 8)),
    ("v08", "validation", "A-1008", ("clip_missing",), 0, "dim", 18, (8, 58, 20, 14)),
    ("v09", "validation", "A-1009", ("bracket_reversed",), 0, "bench", 19, (88, 8, 2, 2)),
    ("v10", "validation", "A-1010", ("bracket_reversed",), 0, "noisy", 20, (70, 20, 6, 4)),
    ("v11", "validation", "A-1011", (), 10, "bench", 21, (2, 4, 44, 50)),
    ("v12", "validation", "A-1012", (), -13, "dim", 22, (2, 5, 40, 53)),
    ("v13", "validation", "A-1013", ("loose_washer",), 0, "bench", 23, (4, 46, 20, 30)),
    ("v14", "validation", "A-1014", ("bolt_br",), 24, "noisy", 24, (10, 60, 25, 5)),
    ("t01", "test", "A-2001", (), 0, "bench", 31, (1, 1, 4, 94)),
    ("t02", "test", "A-2002", (), -3, "dim", 32, (1, 3, 10, 86)),
    ("t03", "test", "A-2003", (), 0, "noisy", 33, (2, 2, 16, 80)),
    ("t04", "test", "A-2004", (), 26, "noisy", 34, (2, 8, 76, 14)),
    ("t05", "test", "A-2005", (), -28, "bench", 35, (3, 6, 82, 9)),
    ("t06", "test", "A-2006", ("bolt_tr",), 0, "dim", 36, (4, 80, 10, 6)),
    ("t07", "test", "A-2007", ("bolt_bl",), 0, "bench", 37, (3, 86, 7, 4)),
    ("t08", "test", "A-2008", ("clip_missing",), 0, "noisy", 38, (6, 40, 34, 20)),
    ("t09", "test", "A-2009", ("bracket_reversed",), 0, "dim", 39, (84, 10, 4, 2)),
    ("t10", "test", "A-2010", ("bracket_missing",), 0, "bench", 40, (78, 16, 4, 2)),
    ("t11", "test", "A-2011", (), 10, "noisy", 41, (2, 4, 52, 42)),
    ("t12", "test", "A-2012", (), -12, "bench", 42, (2, 4, 48, 46)),
    ("t13", "test", "A-2013", ("loose_washer",), 0, "dim", 43, (1, 8, 6, 85)),
    ("t14", "test", "A-2014", ("bracket_reversed", "bolt_tl"), 0, "noisy", 44, (66, 28, 4, 2)),
    ("t15", "test", "A-2015", (), 7, "bench", 45, (1, 2, 20, 77)),
    ("t16", "test", "A-2016", ("bolt_br", "clip_missing"), 0, "dim", 46, (12, 70, 12, 6)),
    ("d01", "demo", "A-3001", ("bolt_br",), 0, "dim", 50, (4, 74, 14, 8)),
]

REFERENCE_SEED = 0

# Where the parts sit on an assembly that is not shifted on the bench.
PLATE = (40, 30, 320, 240)  # left, top, width, height
BOLT_CENTRES = {
    "bolt_tl": (66, 56),
    "bolt_tr": (334, 56),
    "bolt_bl": (66, 244),
    "bolt_br": (334, 244),
}
RAIL = (80, 142, 240, 16)
BRACKET_W, BRACKET_H = 80, 44
RAIL_CENTRE = (200, 150)
CLIP = (282, 72, 30, 18)
WASHER = (108, 196, 24, 24)


def jitter(seed):
    """The assembly's shift on the bench, in pixels, from the picture's seed: the same seed always
    shifts it the same way. Both offsets can be 0, so this does not keep a query from being a
    reference's own picture: ``check_queries_differ_from_references`` does, before anything is
    written."""
    rng = si.Rng(seed)
    return rng.between(-12, 12), rng.between(-8, 8)


def draw_assembly(*, faults=(), offset=0, condition="reference", dx=0, dy=0, seed=0):
    """One invented bracket assembly seen from above, as a stand-in for an inspection photo.

    A plate with four corner bolts, a rail across it with two dark alignment marks, an amber
    bracket on the rail with an arrow on it, and a green cable clip. ``faults`` are names from
    ``helpers.FAULTS``: each removes or changes one part, or adds a loose washer. ``offset`` moves
    the bracket along its rail; the marks stay ``helpers.TOLERANCE`` pixels outside a centred
    bracket's ends. ``condition`` is "reference" or "bench" (even light), "dim" (a shadow) or
    "noisy" (sensor noise and a soft blur); ``dx`` and ``dy`` shift the whole assembly on the
    bench. Every length is an integer, so the pixels are the same on every Python."""
    faults = tuple(faults)
    unknown = [name for name in faults if name not in helpers.FAULTS]
    if unknown:
        raise ValueError(f"unknown faults {unknown}")
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    canvas = si.Canvas(WIDTH, HEIGHT, "paper", seed=seed)
    px, py, pw, ph = PLATE
    canvas.rect(
        px + dx, py + dy, pw, ph, si.mix("light", "teal", 20), outline="ink", outline_width=2
    )
    for name, (cx, cy) in BOLT_CENTRES.items():
        cx, cy = cx + dx, cy + dy
        if name in faults:
            canvas.ellipse(cx - 6, cy - 6, 12, 12, "dark")
        else:
            canvas.ellipse(cx - 10, cy - 10, 20, 20, "mid", outline="ink", outline_width=2)
            canvas.line(cx - 6, cy, cx + 6, cy, "ink", 2)
    rx, ry, rw, rh = RAIL
    canvas.rect(rx + dx, ry + dy, rw, rh, "grey", outline="ink", outline_width=1)
    centre_x, centre_y = RAIL_CENTRE[0] + dx, RAIL_CENTRE[1] + dy
    reach = BRACKET_W // 2 + helpers.TOLERANCE
    for mark_x in (centre_x - reach, centre_x + reach):
        canvas.rect(mark_x - 1, centre_y - 34, 3, 68, "ink")
    if helpers.NO_BRACKET not in faults:
        left = centre_x + offset - BRACKET_W // 2
        top = centre_y - BRACKET_H // 2
        canvas.rect(left, top, BRACKET_W, BRACKET_H, "amber", outline="ink", outline_width=2)
        direction = "left" if helpers.REVERSED in faults else "right"
        canvas.triangle(left + 22, top + 10, 36, 24, "ink", direction=direction)
    if helpers.NO_CLIP not in faults:
        x, y, w, h = CLIP
        canvas.rect(x + dx, y + dy, w, h, "green", outline="ink", outline_width=2)
    if helpers.WASHER in faults:
        x, y, w, h = WASHER
        canvas.ellipse(x + dx, y + dy, w, h, "white", outline="ink", outline_width=1)
        canvas.ellipse(x + dx + 7, y + dy + 7, w - 14, h - 14, si.mix("light", "teal", 20))
    if condition == "dim":
        canvas.lighting(55, gradient_percent=30)
    elif condition == "noisy":
        canvas.noise(12)
        canvas.blur(1)
    return canvas.provenance(
        "build_fixtures.py:draw_assembly",
        {
            "faults": list(faults),
            "offset": offset,
            "condition": condition,
            "dx": dx,
            "dy": dy,
            "seed": seed,
        },
    )


def query_path(ident):
    """Where the query image of example ``ident`` is saved, relative to the recipe."""
    return f"assets/query-{ident}.png"


def draw_reference(reference):
    """The reference image of one rubric level: the assembly centred on the bench, in even light."""
    return draw_assembly(
        faults=reference.faults, offset=reference.offset, condition="reference", seed=REFERENCE_SEED
    )


def draw(row):
    """The canvas of one query row."""
    _ident, _split, _capture, faults, offset, condition, seed, _weights = row
    dx, dy = jitter(seed)
    return draw_assembly(faults=faults, offset=offset, condition=condition, dx=dx, dy=dy, seed=seed)


def _describe_faults(faults, offset):
    parts = []
    if helpers.NO_BRACKET in faults:
        parts.append("no bracket on its rail")
    elif helpers.REVERSED in faults:
        parts.append("the bracket fitted the wrong way round")
    bolts = [name.removeprefix("bolt_") for name in helpers.BOLTS if name in faults]
    if bolts:
        parts.append(f"missing corner bolts {', '.join(bolts)}")
    if helpers.NO_CLIP in faults:
        parts.append("no cable clip")
    if helpers.WASHER in faults:
        parts.append("a loose washer on the plate")
    if helpers.NO_BRACKET not in faults:
        parts.append(f"the bracket {offset:+d} pixels from its rail's centre")
    return "; ".join(parts)


def render_images(rows):
    """``(references, queries)``: each reference as ``(reference, canvas)`` and each query as
    ``(row, canvas)``, drawn once so the checks and the writer see the same pictures."""
    references = [(reference, draw_reference(reference)) for reference in helpers.REFERENCES]
    queries = [(row, draw(row)) for row in rows]
    return references, queries


def write_images(rows, overwrite, *, rendered=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    The four reference images come first, then the queries. A validation error or
    ``si.RegenerationMismatch`` leaves all destination PNGs unchanged. Installation is atomic per
    file, not a rollback transaction for later I/O failures."""
    references, queries = rendered if rendered is not None else render_images(rows)
    images = []
    for reference, canvas in references:
        description = (
            f"The rubric's reference image for level {reference.level} "
            f"({helpers.LEVEL_NAMES[reference.level]}): an invented bracket assembly with "
            f"{_describe_faults(reference.faults, reference.offset)}, centred, in even light."
        )
        images.append((canvas, reference.path, description))
    for row, canvas in queries:
        description = (
            f"An invented bracket assembly with {_describe_faults(row[3], row[4])}, photographed "
            f"under {row[5]!r} conditions (seed {row[6]})."
        )
        images.append((canvas, query_path(row[0]), description))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (_canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def check_rows_are_distinct(rows, rendered=None):
    """Raise ValueError naming both rows when two rows share an ident (they would share a file and
    an id) or draw the same picture (their requests would share one replay key). Checked before
    ``main`` writes anything. ``rendered`` is :func:`render_images`'s result."""
    idents = {}
    for row in rows:
        if row[0] in idents:
            raise ValueError(f"two rows share the ident {row[0]!r}; each ident names one picture")
        idents[row[0]] = row
    _refs, queries = rendered if rendered is not None else render_images(rows)
    pictures = {}
    for row, canvas in queries:
        data = canvas.png()
        if data in pictures:
            raise ValueError(
                f"rows {pictures[data]!r} and {row[0]!r} draw the same picture, so their replay "
                "keys collide"
            )
        pictures[data] = row[0]


def check_queries_differ_from_references(rows, rendered=None):
    """Raise ValueError if a query picture has the bytes of a reference image: the query would be
    the rubric's own picture. ``rendered`` is :func:`render_images`'s result."""
    refs, queries = rendered if rendered is not None else render_images(rows)
    references = {canvas.png(): reference.name for reference, canvas in refs}
    for row, canvas in queries:
        data = canvas.png()
        if data in references:
            raise ValueError(f"query {row[0]!r} has the bytes of the reference {references[data]}")


def _fields(row):
    return {"capture": row[2], "image": query_path(row[0]), "condition": row[5]}


def _questions():
    """The question every request asks. It is built from the reference images on disk, so it is
    built only once they are saved."""
    return helpers.build_questions()


def build_inputs_and_labels(rows, *, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. A gold level is derived from what was drawn."""
    questions = _questions()
    inputs, labels = [], []
    seen = {}
    for row in rows:
        ident, split = row[0], row[1]
        fields = _fields(row)
        state, assets = helpers.build_request(fields)
        key = replay_key(state, questions, assets=assets)
        if key in seen:
            raise ValueError(f"rows {seen[key]!r} and {ident!r} have the same replay key {key}")
        seen[key] = ident
        if keys is not None:
            keys.append(key)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            labels.append({"id": ident, "label": helpers.gold_level(row[3], row[4])})
    return inputs, labels


def probabilities_for(row):
    """The stored answer's probability per level for one row, lowest level first, from the
    integer weights ``row`` names; raises for weights that are not one positive whole number per
    level adding up to 100."""
    weights = row[-1]
    if len(weights) != len(helpers.LEVELS):
        raise ValueError(f"row {row[0]!r}: give one weight per level, {len(helpers.LEVELS)} in all")
    if any(type(weight) is not int or weight < 1 for weight in weights):
        raise ValueError(f"row {row[0]!r}: answer weights must be positive integers")
    total = 0  # integers, so any order gives the same total
    for weight in weights:
        total += weight
    if total != 100:
        raise ValueError(f"row {row[0]!r}: the weights add up to {total}, not 100")
    return [weight / total for weight in weights]


def answers_for(row, provenance: Provenance, *, questions=None):
    """{question name: answer} for one row. The answer's legend is the question's own criteria,
    which is what a recorded answer carries."""
    legend = list((questions or _questions())["conformity"].criteria)
    return {
        "conformity": ScoreAnswer.from_probabilities(probabilities_for(row), legend, provenance)
    }


def build_responses(rows, *, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    questions = _questions()
    responses = {}
    for index, row in enumerate(rows):
        if keys is None:
            state, assets = helpers.build_request(_fields(row))
            key = replay_key(state, questions, assets=assets)
        else:
            key = keys[index]
        answers = answers_for(row, Provenance.synthetic(), questions=questions)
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
        raise SystemExit("ROWS is empty: add examples to build_fixtures.py")
    responses_file = HERE / "fixtures" / "responses.json"
    if args.overwrite_assets and not args.force and _is_recorded(responses_file):
        # A redrawn picture changes the replay key of every request that carries it, which would
        # orphan the recorded answers kept in responses.json; refuse before any file is touched.
        raise SystemExit(
            f"refusing --overwrite-assets: {responses_file} holds a recorded response or ambiguous provenance, and a "
            "changed picture changes its replay keys (pass --force too to rewrite both); "
            "nothing was written"
        )
    # Reject bad authored answers and colliding pictures before any image can change on disk.
    for row in ROWS:
        if row[5] not in CONDITIONS[1:]:
            raise SystemExit(f"row {row[0]!r}: {row[5]!r} is not one of {CONDITIONS[1:]}")
        helpers.gold_level(row[3], row[4])
        probabilities_for(row)
    rendered = render_images(ROWS)
    check_queries_differ_from_references(ROWS, rendered)
    check_rows_are_distinct(ROWS, rendered)
    try:
        entries = write_images(ROWS, args.overwrite_assets, rendered=rendered)
    except si.RegenerationMismatch as error:
        raise SystemExit(
            f"refused: {error}\nnothing else was written; to accept the redrawn picture, run "
            "python build_fixtures.py --overwrite-assets (if fixtures/responses.json holds a "
            "recorded response, that is refused too unless you pass --force as well: "
            "python build_fixtures.py --overwrite-assets --force)"
        ) from None
    manifest = {"schema": 1, "assets": entries}
    (HERE / "assets-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    keys = []
    inputs, labels = build_inputs_and_labels(ROWS, keys=keys)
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
    responses = build_responses(ROWS, keys=keys)
    # dump_responses is the serialization the recorder writes with (top-level keys sorted, each
    # response keeping the field order DecisionResult.to_dict() emits), so a recording's diff
    # stays limited to the values that actually changed.
    responses_file.write_text(dump_responses(responses), encoding="utf-8", newline="\n")
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(responses)} responses")


if __name__ == "__main__":
    main()
