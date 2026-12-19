"""Write assets/, assets-manifest.json and fixtures/ for recipe 67.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The images are invented product panels in a light box, drawn here with
jev_cookbook.synthetic_images (docs/synthetic-images.md): no real product, brand, person or
photograph. ``product_photo`` draws one panel of a finish specification (``helpers.SPECS``) with
each criterion at a similarity level to the approved finish (3, ``the_same``, down to 0,
``different``) and under one imaging condition. A specification's reference photograph is the
same panel with every criterion at ``the_same`` under standard light, tagged as the reference. The
gold label of a capture is read from the levels that were drawn (``helpers.gold_label``), never
typed in beside the example. The responses are synthetic and deliberately imperfect. The replay
keys come from the same ``build_request`` and ``build_questions`` the notebook uses, and cover the
images' bytes. See docs/fixtures.md and docs/vision.md.

The light box's record of each capture's imaging conditions (``CONDITIONS``) is a field Python
reads, not something drawn for Jev. A capture whose record is outside ``helpers.CONTROLLED`` is
sent for a retake before any question is built (``helpers.precheck``), so it has no replay key
and no stored response; its photograph is still drawn, so the notebook can show it.

The three reference photographs are part of the questions and are shared by both scored splits,
as a production specification would be. Every capture photograph is its own file, so no capture's
bytes are shared between `validation` and `test`.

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

from PIL import Image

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

WIDTH, HEIGHT = 480, 360  # every photograph

# The light box's record of each imaging condition: (colour temperature in kelvin, exposure in EV).
# "dim" and "bright" are within helpers.CONTROLLED; "warm" is not, so it is sent for a retake.
CONDITIONS = {
    "standard": (5000, 0.0),
    "dim": (5000, -0.2),
    "bright": (5000, 0.2),
    "warm": (3400, 0.0),
}
# What each condition does to the picture: a brightness percent, then per-channel percents.
EXPOSURE = {"standard": 100, "dim": 87, "bright": 115, "warm": 100}
CHANNELS = {"standard": None, "dim": None, "bright": None, "warm": (112, 100, 80)}

# How each specification is drawn at each similarity level, from level 3 (the approved finish)
# down to level 0. Colours are RGB triples and stay here, in the generator: no question carries
# one. A material is (kind, spacing in pixels, contrast percent); a finish is (kind, reflection
# width in pixels, reflection strength percent), with kind "matte" drawing no strip reflection
# unless its strength is above 0 (a faint sheen).
SAGE, NAVY, TERRACOTTA = (122, 150, 112), (44, 58, 104), (186, 96, 68)
DRAWN = {
    "A": {
        "colour": {
            3: SAGE,
            2: si.mix(SAGE, "white", 6),
            1: si.mix(SAGE, "white", 38),
            0: TERRACOTTA,
        },
        "material": {
            3: ("wood", 12, 22),
            2: ("wood", 15, 22),
            1: ("wood", 26, 40),
            0: ("plain", 0, 0),
        },
        "finish": {
            3: ("satin", 64, 22),
            2: ("satin", 64, 30),
            1: ("satin", 40, 46),
            0: ("gloss", 16, 72),
        },
    },
    "B": {
        "colour": {3: NAVY, 2: si.mix(NAVY, "white", 6), 1: si.mix(NAVY, "white", 38), 0: SAGE},
        "material": {
            3: ("brushed", 3, 12),
            2: ("brushed", 4, 12),
            1: ("brushed", 8, 30),
            0: ("wood", 12, 22),
        },
        "finish": {
            3: ("gloss", 16, 72),
            2: ("gloss", 16, 60),
            1: ("gloss", 32, 44),
            0: ("matte", 0, 0),
        },
    },
    "C": {
        "colour": {
            3: TERRACOTTA,
            2: si.mix(TERRACOTTA, "white", 6),
            1: si.mix(TERRACOTTA, "white", 38),
            0: NAVY,
        },
        "material": {
            3: ("linen", 8, 16),
            2: ("linen", 10, 16),
            1: ("linen", 16, 32),
            0: ("brushed", 3, 12),
        },
        "finish": {
            3: ("matte", 0, 0),
            2: ("matte", 64, 6),
            1: ("matte", 64, 14),
            0: ("gloss", 16, 72),
        },
    },
}

# (id, split, capture identifier, spec, (colour, material, finish) levels, imaging, overrides)
# The overrides replace the default stored answer of a question: a criterion name maps to a
# probability of yes; "<criterion>_similarity" maps to the four integer weights of the Score's
# levels. Every other answer comes from the defaults in ``answers_for``. Several are wrong on
# purpose, so the evaluation has errors to find.
ROWS = [
    ("v01", "validation", "C-1001", "A", (3, 3, 3), "standard", {}),
    ("v02", "validation", "C-1002", "B", (3, 3, 3), "dim", {"colour": 0.62}),
    ("v03", "validation", "C-1003", "C", (3, 3, 3), "warm", {}),
    ("v04", "validation", "C-1004", "A", (1, 3, 3), "standard", {}),
    (
        "v05",
        "validation",
        "C-1005",
        "B",
        (2, 3, 3),
        "standard",
        {"colour_similarity": (4, 40, 44, 4)},
    ),
    ("v06", "validation", "C-1006", "C", (3, 0, 3), "standard", {}),
    ("v07", "validation", "C-1007", "A", (3, 2, 3), "standard", {"material": 0.45}),
    ("v08", "validation", "C-1008", "B", (3, 3, 0), "standard", {}),
    ("v09", "validation", "C-1009", "C", (3, 3, 2), "standard", {}),
    ("v10", "validation", "C-1010", "A", (3, 1, 1), "standard", {}),
    ("v11", "validation", "C-1011", "B", (0, 2, 3), "standard", {}),
    (
        "v12",
        "validation",
        "C-1012",
        "C",
        (2, 3, 1),
        "standard",
        {"finish_similarity": (4, 40, 44, 4)},
    ),
    ("v13", "validation", "C-1013", "A", (2, 2, 2), "standard", {}),
    ("v14", "validation", "C-1014", "B", (0, 0, 0), "standard", {}),
    ("v15", "validation", "C-1015", "C", (1, 2, 3), "standard", {"colour": 0.55}),
    ("v16", "validation", "C-1016", "A", (3, 0, 2), "standard", {}),
    ("v17", "validation", "C-1017", "B", (2, 1, 0), "standard", {}),
    ("v18", "validation", "C-1018", "C", (3, 1, 3), "standard", {"material": 0.3}),
    ("t01", "test", "C-2001", "B", (3, 3, 3), "standard", {}),
    ("t02", "test", "C-2002", "C", (3, 3, 3), "bright", {"finish": 0.66}),
    ("t03", "test", "C-2003", "A", (3, 3, 3), "dim", {}),
    ("t04", "test", "C-2004", "B", (3, 3, 3), "warm", {}),
    ("t05", "test", "C-2005", "C", (1, 3, 3), "standard", {}),
    ("t06", "test", "C-2006", "A", (2, 3, 3), "standard", {"colour_similarity": (4, 60, 10, 4)}),
    ("t07", "test", "C-2007", "B", (3, 1, 3), "standard", {}),
    ("t08", "test", "C-2008", "C", (3, 2, 3), "standard", {"material_similarity": (4, 44, 40, 4)}),
    ("t09", "test", "C-2009", "A", (3, 3, 1), "standard", {"finish": 0.3}),
    ("t10", "test", "C-2010", "B", (3, 3, 2), "standard", {"finish": 0.4}),
    ("t11", "test", "C-2011", "C", (3, 0, 1), "standard", {}),
    ("t12", "test", "C-2012", "A", (1, 2, 3), "standard", {"colour_similarity": (4, 44, 40, 4)}),
    ("t13", "test", "C-2013", "B", (2, 3, 0), "standard", {}),
    ("t14", "test", "C-2014", "C", (2, 2, 2), "standard", {}),
    ("t15", "test", "C-2015", "A", (0, 1, 0), "standard", {}),
    ("t16", "test", "C-2016", "B", (3, 2, 1), "standard", {}),
    ("t17", "test", "C-2017", "C", (1, 1, 3), "standard", {"colour": 0.35}),
    ("t18", "test", "C-2018", "A", (2, 0, 2), "standard", {}),
    ("d01", "demo", "C-3001", "A", (3, 2, 1), "standard", {}),
]

# Default stored answers. A criterion that clearly differs (level 0 or 1) gets a probability of
# yes from CLEAR, a slight difference (level 2) one from SLIGHT, and no difference one from
# ABSENT, each picked by the row's position so the values vary; its Score weights put PEAKS on
# the gold level and 6 on each neighbour, over a floor of 4.
CLEAR = (0.93, 0.86, 0.9, 0.81, 0.88)
SLIGHT = (0.74, 0.68, 0.79, 0.71)
ABSENT = (0.06, 0.12, 0.09, 0.15, 0.04, 0.1)
PEAKS = (60, 48, 70, 54, 64)

# Where the parts of the photograph are drawn, in pixels.
PANEL = (150, 40, 180, 250)  # x, y, width, height of the product panel
CARD = (388, 288, 56, 44)  # the neutral grey card in the lower right corner
LIGHT_BOX, TABLE, CARD_GREY = (226, 226, 222), (206, 206, 202), (128, 128, 128)
# The wave a wood grain line follows, in pixels, one value every 4 pixels across the panel.
WAVE = (0, 1, 2, 2, 1, 0, -1, -2, -2, -1)


def _texture(c, colour, material):
    """Draw ``material`` over the panel in shades of ``colour``."""
    kind, spacing, contrast = material
    x, y, w, h = PANEL
    if kind == "plain":
        return
    if kind == "wood":
        shade = si.mix(colour, "black", contrast)
        for row, line_y in enumerate(range(y + spacing // 2, y + h - 3, spacing)):
            for step in range(w // 4):
                y0 = line_y + WAVE[(step + 3 * row) % len(WAVE)]
                y1 = line_y + WAVE[(step + 1 + 3 * row) % len(WAVE)]
                c.line(x + 1 + 4 * step, y0, min(x + w - 2, x + 5 + 4 * step), y1, shade)
    elif kind == "brushed":
        for row, line_y in enumerate(range(y + 2, y + h - 2, spacing)):
            shade = si.mix(colour, "white" if row % 2 else "black", contrast)
            c.line(x + 2, line_y, x + w - 3, line_y, shade)
    elif kind == "linen":
        shade = si.mix(colour, "black", contrast)
        for line_y in range(y + spacing // 2, y + h - 2, spacing):
            c.line(x + 2, line_y, x + w - 3, line_y, shade)
        for line_x in range(x + spacing // 2, x + w - 2, spacing):
            c.line(line_x, y + 2, line_x, y + h - 3, shade)
    else:
        raise ValueError(f"no material {kind!r}")


def _blend_towards_white(c, box, percent):
    """Mix every pixel in ``box`` (left, top, right, bottom) ``percent`` of the way to white."""
    if percent <= 0:
        return
    patch = c.image.crop(box)
    data = bytes((v * (100 - percent) + 255 * percent + 50) // 100 for v in patch.tobytes())
    c.image.paste(Image.frombytes("RGB", patch.size, data), box[:2])


def _reflection(c, finish):
    """Draw the light box's upright strip light reflected in the panel, as ``finish`` shows it.

    Gloss is a narrow, bright strip with hard edges; satin and a faint matte sheen are wider and
    softer, with a half-strength edge band on each side.
    """
    kind, width, strength = finish
    if kind not in ("gloss", "satin", "matte"):
        raise ValueError(f"no finish {kind!r}")
    if strength == 0:
        return
    x, y, w, h = PANEL
    left = x + 36
    top, bottom = y + 2, y + h - 2
    if kind == "gloss":
        _blend_towards_white(c, (left, top, left + width, bottom), strength)
        return
    edge = width // 5
    _blend_towards_white(c, (left, top, left + edge, bottom), strength // 2)
    _blend_towards_white(c, (left + edge, top, left + width - edge, bottom), strength)
    _blend_towards_white(c, (left + width - edge, top, left + width, bottom), strength // 2)


def _imaging(c, imaging):
    """Apply an imaging condition to the whole photograph: exposure, then colour balance."""
    if EXPOSURE[imaging] != 100:
        c.lighting(EXPOSURE[imaging])
    channels = CHANNELS[imaging]
    if channels is not None:
        bands = [
            band.point([min(255, (v * percent + 50) // 100) for v in range(256)])
            for band, percent in zip(c.image.split(), channels, strict=True)
        ]
        c.image.paste(Image.merge("RGB", bands), (0, 0))


def product_photo(*, spec, colour=3, material=3, finish=3, imaging="standard", tag):
    """One 480x360 photograph of an invented product panel in a light box.

    ``spec`` is a key of ``helpers.SPECS``; ``colour``, ``material`` and ``finish`` are the
    similarity levels drawn (3 is the approved finish); ``imaging`` is a key of ``CONDITIONS``;
    ``tag`` is the capture slate printed in the top left corner. Every length is an integer, so
    the pixels are the same on every Python.
    """
    levels = {"colour": colour, "material": material, "finish": finish}
    helpers.gold_label(levels)  # an undrawable level raises here, before anything is saved
    if imaging not in CONDITIONS:
        raise ValueError(f"no imaging condition {imaging!r}")
    drawn = DRAWN[spec]
    c = si.Canvas(WIDTH, HEIGHT, LIGHT_BOX)
    c.rect(0, 300, WIDTH, 60, TABLE, name="table")
    c.text(16, 14, tag, "ink", 2, name="slate")
    x, y, w, h = PANEL
    paint = drawn["colour"][colour]
    c.rect(x, y, w, h, paint, outline="dark", outline_width=2, name="panel")
    _texture(c, paint, drawn["material"][material])
    _reflection(c, drawn["finish"][finish])
    c.rect(x + w - 34, y + 92, 10, 66, (168, 170, 174), outline="dark", name="handle")
    cx, cy, cw, ch = CARD
    c.rect(cx, cy, cw, ch, CARD_GREY, outline="dark", name="grey_card")
    _imaging(c, imaging)
    parameters = {"spec": spec, "colour": colour, "material": material, "finish": finish}
    parameters.update({"imaging": imaging, "tag": tag})
    return c.provenance("build_fixtures.py:product_photo", parameters)


def photo_path(ident):
    """Where the photograph of example ``ident`` is saved, relative to the recipe."""
    return f"assets/photo-{ident}.png"


def reference_tag(spec):
    """The slate printed on a specification's reference photograph."""
    return f"REFERENCE {spec}"


def describe(spec, levels, imaging):
    """What the manifest says a photograph shows."""
    named = ", ".join(
        f"{criterion} {helpers.LEVEL_NAMES[level]}"
        for criterion, level in zip(helpers.CRITERIA, levels, strict=True)
    )
    return (
        f"An invented product panel of specification {spec!r} in a light box, drawn with "
        f"{named} to the approved finish, under {imaging} imaging conditions."
    )


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    The reference photograph of each specification is saved first, then each row's photograph.
    ``canvases`` receives one photograph canvas per row, in row order. A validation error or
    ``si.RegenerationMismatch`` leaves all destination PNGs unchanged. Installation is atomic
    per file, not a rollback transaction for later I/O failures."""
    images = []
    for spec in sorted(helpers.SPECS):
        canvas = product_photo(spec=spec, tag=reference_tag(spec))
        description = (
            f"The reference photograph of invented specification {spec!r}: the approved "
            "finish, drawn under standard imaging conditions."
        )
        images.append((canvas, helpers.SPECS[spec].reference_path, description))
    photos = []
    for row in rows:
        ident, _split, capture, spec, levels, imaging, _answers = row
        colour, material, finish = levels
        canvas = product_photo(
            spec=spec, colour=colour, material=material, finish=finish, imaging=imaging, tag=capture
        )
        photos.append(canvas)
        images.append((canvas, photo_path(ident), describe(spec, levels, imaging)))
    written = si.write_assets(images, HERE, overwrite=overwrite)
    for (_canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
    if canvases is not None:
        canvases.extend(photos)
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def _fields(row):
    ident, _split, capture, spec, _levels, imaging, _answers = row
    temperature, exposure = CONDITIONS[imaging]
    return {
        "capture": capture,
        "spec": spec,
        "photo": photo_path(ident),
        "conditions": {"colour_temperature_k": temperature, "exposure_ev": exposure},
    }


def _levels(row):
    return dict(zip(helpers.CRITERIA, row[4], strict=True))


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. The gold label is read from the levels that were drawn; the demo example
    has none. A capture outside the controlled imaging range lists no replay key, because the
    notebook asks nothing about it (``keys`` then receives ``None`` for that row)."""
    inputs, labels = [], []
    questions = {spec: helpers.build_questions(spec) for spec in helpers.SPECS}
    for row in rows:
        ident, split = row[0], row[1]
        fields = _fields(row)
        replay_keys = []
        if helpers.precheck(fields["capture"], fields["conditions"]) is None:
            state, assets = helpers.build_request(fields)
            replay_keys.append(replay_key(state, questions[fields["spec"]], assets=assets))
        if keys is not None:
            keys.append(replay_keys[0] if replay_keys else None)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": replay_keys})
        if split != "demo":
            labels.append({"id": ident, "label": helpers.gold_label(_levels(row))})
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
    """{question name: answer} for one row: a probability of yes per criterion and a Score per
    criterion, from the defaults above with the row's overrides applied."""
    index = ROWS.index(row) if row in ROWS else 0
    overrides = row[6]
    names = set(helpers.CRITERIA) | {helpers.similarity_key(c) for c in helpers.CRITERIA}
    unknown = sorted(set(overrides) - names)
    if unknown:
        raise ValueError(f"row {row[0]!r}: {unknown} are not question names")
    label = helpers.gold_label(_levels(row))
    answers = {}
    for position, criterion in enumerate(helpers.CRITERIA):
        level = label["similarity"][criterion]
        if level < helpers.TOLERANCE:
            default = CLEAR[index % len(CLEAR)]
        elif level < helpers.THE_SAME:
            default = SLIGHT[(index + position) % len(SLIGHT)]
        else:
            default = ABSENT[(index + position) % len(ABSENT)]
        answers[criterion] = NoulAnswer(overrides.get(criterion, default), provenance)
    for position, criterion in enumerate(helpers.CRITERIA):
        key = helpers.similarity_key(criterion)
        level = label["similarity"][criterion]
        weights = overrides.get(key) or _weights(level, PEAKS[(index + position) % len(PEAKS)])
        if len(weights) != len(helpers.LEVELS) or any(type(w) is not int or w < 1 for w in weights):
            raise ValueError(f"row {row[0]!r}: {key} needs four positive integer weights")
        total = 0  # integers, so any order gives the same total
        for weight in weights:
            total += weight
        answers[key] = ScoreAnswer.from_probabilities(
            [weight / total for weight in weights], list(helpers.LEVELS), provenance
        )
    return answers


def build_responses(rows, *, canvases=None, keys=None):
    """``{replay_key: stored response}`` for every row the notebook asks about, with the images
    already saved. Always synthetic: this script never calls Jev, so it can never produce a
    recorded response. A row outside the controlled imaging range has no response."""
    if keys is None:
        keys = []
        build_inputs_and_labels(rows, keys=keys)
    responses = {}
    for row, key in zip(rows, keys, strict=True):
        if key is None:
            continue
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
