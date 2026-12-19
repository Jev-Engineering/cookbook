"""Write assets/, assets-manifest.json and fixtures/ for recipe 73.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # replace a regular responses.json even if recorded or invalid
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are invented interface buttons drawn by ``helpers.render_crop`` with
jev_cookbook.synthetic_images primitives (docs/synthetic-images.md): no screenshot, product,
brand, person or third-party picture. Each one is drawn on a small settings panel, cropped out with
the margin its condition names and scaled up to the image limits by ``helpers.prepare_crop``. Five
of them are the examples in the question's criteria (``helpers.render_example`` draws one per
listed state), and the rest are the components to classify. The gold label of a component is
derived from the state that was drawn (``helpers.gold_label``), never typed in. The responses are
synthetic and deliberately imperfect. The replay keys come from the same ``build_request`` and
``build_questions`` the notebook uses, and cover the bytes of every image a request carries, the
examples in the criteria included. See docs/fixtures.md and docs/vision.md.

Images are saved under the byte policy of docs/synthetic-images.md. Their bytes are part of the
replay key of each request that carries them, so if a regenerated picture differs from the file
that is already there this script stops and writes nothing more, unless ``--overwrite-assets``
accepts the change.

Generating inputs and labels is kept separate from generating responses, on purpose: once
responses.json holds even one recorded answer (provenance "recorded", captured from a real Jev
call), running this script again must not silently replace it with a synthetic probability.
inputs.jsonl and labels.jsonl are always rewritten from ROWS, because neither ever holds a
model's answer; responses.json is rewritten only when it does not yet exist, holds only
valid synthetic answers, or is a regular file and --force is given. For every generated text
file, the script refuses symlinks, special files and paths it cannot inspect.
"""

import argparse
import json
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

from jev_cookbook import (
    ChoiceAnswer,
    DecisionResult,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.fixtures import FixtureFileError, load_responses, responses_path

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

# What was drawn for each example:
#   state      the state the button is drawn in: one of helpers.STATES, or default, loading or
#              focused, which the legend does not list (gold label unknown)
#   label      the button's text, and width its width in pixels of the scene
#   condition  how the crop was made (helpers.MARGINS): "plain" (the examples' own panel and
#              margin, another label, width and position), "tight" (no margin at all) or "panel"
#              (a tinted panel, a wide margin and a neighbouring button at the crop's edge)
# and what the stored answer is: (option with the most weight, its weight, the runner-up, its
# weight). Every other option has weight 1, and a probability is a weight over the total, so the
# stored answers are plain integers over an integer total.
ROWS = [
    (
        "v01",
        "validation",
        "C-1001",
        "selected",
        "SAVE",
        160,
        "plain",
        11,
        ("selected", 88, "active", 6),
    ),
    (
        "v02",
        "validation",
        "C-1002",
        "disabled",
        "SEND",
        170,
        "panel",
        12,
        ("disabled", 72, "unknown", 14),
    ),
    (
        "v03",
        "validation",
        "C-1003",
        "active",
        "APPLY",
        180,
        "plain",
        13,
        ("active", 60, "hovered", 30),
    ),
    (
        "v04",
        "validation",
        "C-1004",
        "hovered",
        "NEXT",
        150,
        "tight",
        14,
        ("hovered", 50, "active", 40),
    ),
    (
        "v05",
        "validation",
        "C-1005",
        "error",
        "SUBMIT",
        200,
        "plain",
        15,
        ("error", 85, "unknown", 6),
    ),
    (
        "v06",
        "validation",
        "C-1006",
        "hovered",
        "OPEN",
        160,
        "panel",
        16,
        ("hovered", 66, "active", 20),
    ),
    (
        "v07",
        "validation",
        "C-1007",
        "active",
        "CLOSE",
        170,
        "tight",
        17,
        ("hovered", 46, "active", 40),
    ),
    (
        "v08",
        "validation",
        "C-1008",
        "selected",
        "FILTER",
        190,
        "tight",
        18,
        ("selected", 80, "active", 8),
    ),
    (
        "v09",
        "validation",
        "C-1009",
        "default",
        "SAVE",
        170,
        "plain",
        19,
        ("unknown", 58, "hovered", 26),
    ),
    (
        "v10",
        "validation",
        "C-1010",
        "loading",
        "UPLOAD",
        200,
        "plain",
        20,
        ("error", 44, "unknown", 40),
    ),
    (
        "v11",
        "validation",
        "C-1011",
        "error",
        "RESET",
        160,
        "tight",
        21,
        ("error", 70, "unknown", 18),
    ),
    (
        "v12",
        "validation",
        "C-1012",
        "disabled",
        "DELETE",
        180,
        "plain",
        22,
        ("disabled", 84, "unknown", 6),
    ),
    (
        "v13",
        "validation",
        "C-1013",
        "focused",
        "SEARCH",
        190,
        "panel",
        23,
        ("active", 52, "unknown", 34),
    ),
    (
        "v14",
        "validation",
        "C-1014",
        "hovered",
        "EXPORT",
        190,
        "plain",
        24,
        ("hovered", 74, "active", 14),
    ),
    ("t01", "test", "C-2001", "selected", "SHARE", 170, "panel", 31, ("selected", 82, "active", 6)),
    ("t02", "test", "C-2002", "disabled", "SAVE", 160, "tight", 32, ("disabled", 76, "unknown", 8)),
    ("t03", "test", "C-2003", "active", "SEND", 170, "plain", 33, ("active", 56, "hovered", 34)),
    ("t04", "test", "C-2004", "hovered", "APPLY", 180, "plain", 34, ("hovered", 70, "active", 18)),
    ("t05", "test", "C-2005", "error", "LOGIN", 160, "panel", 35, ("error", 80, "unknown", 8)),
    ("t06", "test", "C-2006", "active", "NEXT", 150, "panel", 36, ("hovered", 68, "active", 20)),
    ("t07", "test", "C-2007", "hovered", "CLOSE", 170, "tight", 37, ("hovered", 48, "active", 42)),
    (
        "t08",
        "test",
        "C-2008",
        "selected",
        "PRINT",
        170,
        "plain",
        38,
        ("selected", 86, "hovered", 4),
    ),
    ("t09", "test", "C-2009", "default", "OPEN", 160, "panel", 39, ("unknown", 62, "hovered", 22)),
    ("t10", "test", "C-2010", "loading", "SYNC", 160, "tight", 40, ("unknown", 48, "error", 36)),
    ("t11", "test", "C-2011", "focused", "EDIT", 150, "plain", 41, ("active", 46, "unknown", 40)),
    ("t12", "test", "C-2012", "error", "RENAME", 190, "tight", 42, ("error", 64, "unknown", 22)),
    ("t13", "test", "C-2013", "disabled", "COPY", 150, "panel", 43, ("disabled", 78, "hovered", 6)),
    ("t14", "test", "C-2014", "active", "MOVE", 150, "tight", 44, ("active", 58, "hovered", 30)),
    ("t15", "test", "C-2015", "hovered", "UNDO", 150, "panel", 45, ("hovered", 62, "active", 26)),
    ("t16", "test", "C-2016", "selected", "TAG", 150, "tight", 46, ("selected", 74, "active", 14)),
    ("d01", "demo", "C-3001", "error", "SAVE", 170, "plain", 50, ("error", 72, "unknown", 12)),
]


def jitter(seed):
    """The button's shift on the panel, in pixels, from the picture's seed: the same seed always
    shifts it the same way. Both offsets can be 0, so this does not keep a component from being an
    example's own picture: ``check_queries_differ_from_references`` does, before anything is
    written."""
    rng = si.Rng(seed)
    return rng.between(-12, 12), rng.between(-8, 8)


def query_path(ident):
    """Where the cropped component of example ``ident`` is saved, relative to the recipe."""
    return f"assets/component-{ident}.png"


def draw(row):
    """The prepared crop of one row."""
    _ident, _split, _component, state, label, width, condition, seed, _answer = row
    dx, dy = jitter(seed)
    return helpers.render_crop(
        state=state, label=label, width=width, condition=condition, dx=dx, dy=dy, seed=seed
    )


CONDITION_WORDS = {
    "plain": "on a plain panel with a narrow margin",
    "tight": "cropped to its own edge, with no margin",
    "panel": "on a tinted panel with a wide margin and part of a neighbouring button",
}


def describe(row, crop):
    """What a component picture shows, for the manifest."""
    _ident, _split, _component, state, label, width, condition, seed, _answer = row
    return (
        f"An invented interface button labelled {label!r}, {width} pixels wide, drawn in the "
        f"{state!r} state {CONDITION_WORDS[condition]} (seed {seed}); the "
        f"{crop.crop_size[0]}x{crop.crop_size[1]} crop is scaled up to "
        f"{crop.image.size[0]}x{crop.image.size[1]}."
    )


def render_images(rows):
    """``(references, queries)``: each example as ``(state, crop)`` and each component as
    ``(row, crop)``, drawn once so the collision check and the writer see the same pictures."""
    references = [(state, helpers.render_example(state)) for state in helpers.STATES]
    queries = [(row, draw(row)) for row in rows]
    return references, queries


def write_images(rows, overwrite, rendered=None):
    """Save every image under the byte policy; return the manifest entries by path.

    The five examples come first, then the components. Raises ``si.RegenerationMismatch`` (and
    saves nothing more) for a picture that differs from the committed file, unless ``overwrite``
    is true. ``rendered`` is :func:`render_images`'s result when the caller already drew the
    pictures (``main`` does, once, for the check as well); without it they are drawn here."""
    references, queries = rendered if rendered is not None else render_images(rows)
    if not overwrite:
        # Compare every file that already exists with the bytes it would be given, before any
        # file is created: a mismatch anywhere raises here, so "nothing else was written" holds.
        # ``crop.write`` never changes an existing file when ``overwrite`` is false.
        for path, crop in [(helpers.example_path(state), crop) for state, crop in references] + [
            (query_path(row[0]), crop) for row, crop in queries
        ]:
            if (HERE / path).exists():
                crop.write(HERE, path, overwrite=False)
    entries = []
    for state, crop in references:
        path = helpers.example_path(state)
        status = crop.write(HERE, path, overwrite=overwrite)
        print(f"{status}: {path}")
        description = (
            f"The example image of the {state!r} state: an invented interface button labelled "
            f"{helpers.REFERENCE_LABEL!r} on a plain panel; the {crop.crop_size[0]}x"
            f"{crop.crop_size[1]} crop is scaled up to {crop.image.size[0]}x{crop.image.size[1]}."
        )
        entries.append(crop.manifest_entry(HERE, path, description))
    for row, crop in queries:
        path = query_path(row[0])
        status = crop.write(HERE, path, overwrite=overwrite)
        print(f"{status}: {path}")
        entries.append(crop.manifest_entry(HERE, path, describe(row, crop)))
    return sorted(entries, key=lambda entry: entry["path"])


def _fields(row, crop):
    """What Python keeps about one component: its identifier, the file, how it was cropped and
    the crop's size before it was prepared. None of it is sent; the state holds only the image."""
    return {
        "component": row[2],
        "image": query_path(row[0]),
        "condition": row[6],
        "crop_size": list(crop.crop_size),
    }


def check_rows_are_distinct(rows, rendered=None):
    """Raise ValueError naming both rows when two rows share an ident (they would share a file and
    an id) or draw the same picture (their requests would share one replay key). Checked before
    ``main`` writes anything. ``rendered`` is :func:`render_images`'s result."""
    idents = set()
    for index, row in enumerate(rows):
        if row[0] in idents:
            first = next(i for i, other in enumerate(rows) if other[0] == row[0])
            raise ValueError(
                f"rows {first} and {index} share the ident {row[0]!r}; each ident names one picture"
            )
        idents.add(row[0])
    _refs, queries = rendered if rendered is not None else render_images(rows)
    pictures = {}
    for row, crop in queries:
        data = crop.png()
        if data in pictures:
            raise ValueError(
                f"rows {pictures[data]!r} and {row[0]!r} draw the same picture, so their replay "
                "keys collide"
            )
        pictures[data] = row[0]


def _check_distinct_keys(rows, keys):
    """Raise ValueError naming both rows when two rows have the same replay key."""
    seen = {}
    for row, key in zip(rows, keys, strict=True):
        if key in seen:
            raise ValueError(f"rows {seen[key]!r} and {row[0]!r} have the same replay key {key}")
        seen[key] = row[0]


def check_queries_differ_from_references(rows, rendered=None):
    """Raise ValueError if a component picture has the bytes of an example image. That would be a
    fixture mistake (the component would be the criteria's own picture), so it is checked here and
    not in ``helpers.build_request``, which accepts any image a user submits. It compares the
    bytes the images would be saved with, drawn here, so ``main`` can run it before it writes
    anything. ``rendered`` is :func:`render_images`'s result, so the pictures checked are the
    ones written; without it they are drawn here."""
    refs, queries = rendered if rendered is not None else render_images(rows)
    references = {crop.png(): state for state, crop in refs}
    for row, crop in queries:
        data = crop.png()
        if data in references:
            raise ValueError(
                f"component {row[0]!r} has the bytes of the example image of {references[data]}"
            )


def build_inputs_and_labels(rows, rendered=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. A gold label is derived from the state that was drawn."""
    _refs, queries = rendered if rendered is not None else render_images(rows)
    questions = helpers.build_questions()
    inputs, labels = [], []
    for row, crop in queries:
        ident, split = row[0], row[1]
        fields = _fields(row, crop)
        state, assets = helpers.build_request(fields)
        key = replay_key(state, questions, assets=assets)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            labels.append({"id": ident, "label": helpers.gold_label(row[3])})
    _check_distinct_keys(rows, [item["replay_keys"][0] for item in inputs])
    return inputs, labels


def answers_for(row, provenance: Provenance):
    """{question name: answer} for one row, from the integer weights ``row`` names."""
    top, top_weight, second, second_weight = row[-1]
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
    return {"state": ChoiceAnswer.from_probabilities(probabilities, provenance)}


def build_responses(rows, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response.

    ``keys`` is each row's replay key, in order, when the caller already computed them (``main``
    takes them from the inputs it just built); without it they are computed here."""
    if keys is None:
        keys = [item["replay_keys"][0] for item in build_inputs_and_labels(rows)[0]]
    _check_distinct_keys(rows, keys)
    responses = {}
    for row, key in zip(rows, keys, strict=True):
        answers = answers_for(row, Provenance.synthetic())
        responses[key] = DecisionResult(answers, "synthetic").to_dict()
    return responses


def _output_file_exists(path: Path) -> bool:
    """Check the destination without following a symlink, even for a forced rewrite."""
    try:
        if not stat.S_ISDIR(path.parent.lstat().st_mode):
            raise SystemExit(f"refusing to write {path}: its parent must be a real directory")
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    except OSError:
        raise SystemExit(f"refusing to write {path}: the path cannot be inspected") from None
    if not stat.S_ISREG(mode):
        raise SystemExit(f"refusing to write {path}: the existing file is not a regular file")
    return True


def _write_generated_text(path: Path, contents: str) -> None:
    # Replace the directory entry rather than opening the destination for writing, so a symlink
    # appearing between inspection and replacement cannot redirect the write.
    _output_file_exists(path)
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        staged.write_text(contents, encoding="utf-8", newline="\n")
        _output_file_exists(path)
        staged.replace(path)


def _response_protection(recipe_dir: Path) -> str | None:
    """Explain why the contents of an existing regular file require an explicit override."""
    try:
        data = load_responses(recipe_dir)
    except FixtureFileError:
        return "the existing file cannot be validated as synthetic and may contain recorded answers"
    if any(entry["model"] != "synthetic" for entry in data.values()):
        return "it holds a recorded response"
    return None


def _unresolved_keys(inputs, responses_file: Path) -> list[str]:
    """Replay keys the just-rewritten ``inputs`` ask for that ``responses_file`` does not have,
    used only to warn when a ROWS edit has desynchronised the two."""
    try:
        data = json.loads(responses_file.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return []
    if not isinstance(data, dict):
        return []
    return [key for row in inputs for key in row["replay_keys"] if key not in data]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write this recipe's assets/ and fixtures/.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace a regular responses.json even if it is recorded or invalid",
    )
    parser.add_argument(
        "--overwrite-assets",
        action="store_true",
        help="accept an image that differs from the committed file (its replay keys change)",
    )
    args = parser.parse_args()
    if not ROWS:
        raise SystemExit("ROWS is empty: add examples to build_fixtures.py")
    responses_file = responses_path(HERE)
    folder = responses_file.parent
    manifest_file = HERE / "assets-manifest.json"
    inputs_file = folder / "inputs.jsonl"
    labels_file = folder / "labels.jsonl"
    response_exists = _output_file_exists(responses_file)
    for path in (manifest_file, inputs_file, labels_file):
        _output_file_exists(path)
    protection = (
        _response_protection(HERE)
        if response_exists and args.overwrite_assets and not args.force
        else None
    )
    if protection:
        # A redrawn picture changes the replay key of every request that carries it, which would
        # orphan the recorded answers kept in responses.json; refuse before any file is touched.
        raise SystemExit(
            f"refusing --overwrite-assets for {responses_file}: {protection}. A changed picture "
            "changes its replay keys (pass --force too to rewrite both); "
            "nothing was written"
        )
    # Reject bad authored answers before their images or replay keys can change on disk.
    provenance = Provenance.synthetic()
    for row in ROWS:
        answers_for(row, provenance)
    rendered = render_images(ROWS)
    check_queries_differ_from_references(ROWS, rendered)
    check_rows_are_distinct(ROWS, rendered)
    try:
        entries = write_images(ROWS, args.overwrite_assets, rendered)
    except si.RegenerationMismatch as error:
        raise SystemExit(
            f"refused: {error}\nnothing else was written; to accept the redrawn picture, run "
            "python build_fixtures.py --overwrite-assets"
        ) from None
    manifest = {"schema": 1, "assets": entries}
    _write_generated_text(manifest_file, json.dumps(manifest, indent=2) + "\n")
    folder.mkdir(exist_ok=True)
    inputs, labels = build_inputs_and_labels(ROWS, rendered)
    for path, rows in ((inputs_file, inputs), (labels_file, labels)):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        _write_generated_text(path, text)
    response_exists = _output_file_exists(responses_file)
    protection = _response_protection(HERE) if response_exists and not args.force else None
    if protection:
        message = (
            f"refusing to overwrite {responses_file}: {protection} "
            "(pass --force to overwrite it anyway)"
        )
        if protection == "it holds a recorded response" and _unresolved_keys(
            inputs, responses_file
        ):
            message += (
                "\ninputs.jsonl and labels.jsonl above were rewritten from ROWS; "
                "responses.json was not, and at least one of the keys the rewritten inputs "
                "ask for is missing from it. The three files are desynchronised until you "
                "--force a rewrite or record the missing answers."
            )
        raise SystemExit(message)
    responses = build_responses(ROWS, [row["replay_keys"][0] for row in inputs])
    # dump_responses is the serialization the recorder writes with (top-level keys sorted, each
    # response keeping the field order DecisionResult.to_dict() emits), so a recording's diff
    # stays limited to the values that actually changed.
    _write_generated_text(responses_file, dump_responses(responses))
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(responses)} responses")


if __name__ == "__main__":
    main()
