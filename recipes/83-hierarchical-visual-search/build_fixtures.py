"""Write assets/, assets-manifest.json and fixtures/ for recipe 83.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

The pictures are drawn here with jev_cookbook.synthetic_images (docs/synthetic-images.md) by
``draw_board``: shapes on a plain board, no photograph, brand, person or third-party picture. The
gold Box label of each is derived from what was drawn, not typed in. The responses are synthetic
and deliberately imperfect.

The recipe's requests depend on earlier answers (the tile answer decides whether a tile is sent,
and which), so this script does not list requests by hand. It runs the notebook's own
``helpers.search`` against a scripted stand-in for Jev that answers from ROWS and writes down each
request's replay key. On validation it searches with both gates at 0, as the notebook does; it
then chooses the gates from those answers with the notebook's own pools and
``select_confidence_threshold`` call, and searches test and the demo with the frozen gates. So the
fixtures hold exactly the requests the notebook makes, in its order.

Images are saved under the byte policy of docs/synthetic-images.md. Their bytes are part of the
replay key of each request that carries them, so if a regenerated picture differs from the file
that is already there this script stops and writes nothing more, unless ``--overwrite-assets``
accepts the change.

Two kinds of image are saved, in one batch. The 19 boards are the pictures of the first searches.
The tiles and close-ups are cut at run time from the decisions, so a dry pass first runs the same
``simulate`` (so ``helpers.search``, the scripted answers and the gates chosen on validation) on
the boards still in memory (``helpers.planning``) to learn which tiles and close-ups the searches
actually cut. Each distinct one is saved once under ``assets/derived/``, named from its pixels
alone (``helpers.derived_path``), with provenance that ``draw_tile`` or ``draw_closeup`` rebuilds
from the board's seed and target and the cut's geometry. Every planned image is checked before any
file is saved, with the stricter selection ``helpers.derived_asset`` applies at run time. The
notebook and the tests then find a saved file's bytes by its pixels, so the replay keys hold on
an encoder that writes other bytes for the same pixels.

An entry under ``assets/`` that the complete plan does not name makes this script refuse before it
writes anything, with or without ``--overwrite-assets`` or ``--force``. That covers an old PNG
under ``assets/derived/`` after a change to a scripted crop, an old board directly under
``assets/`` after a change to the ids in ROWS, and any other entry. It lists the unlisted paths in
sorted order and neither removes nor changes them. To recover, move them aside outside the recipe
folder, keeping them as evidence, then run this script again. Each folder is read once per run,
without following a link or junction. A missing folder is a clean rebuild.

``assets/`` and ``assets/derived/`` are written to, so each must be a real folder. A symbolic
link, a Windows junction or any reparse point that may redirect, in the place of either one, is
refused even when it points at an existing folder inside the recipe, and neither flag changes
that. Only a Windows reparse point that holds no redirect, such as a cloud-sync placeholder, is
read as a folder. The notebook can read through a link within the recipe. To regenerate,
replace the link with a real folder inside the recipe first.

What is saved is the bytes for the tiles and close-ups of the current scripted searches only. The
plan comes from ROWS, not from responses.json or from any live request. A recorded answer can
lead to a close-up that no scripted search cuts. That cut has no saved file, so the local encoder
writes its bytes and a replay key made on another encoder can miss. This script does not cut
those close-ups or rebuild their bytes from responses.json, which holds answers and keys but no
images. It also refuses to replace a recording. To keep such a close-up portable, save the
original request PNGs separately with the opt-in ``record_search.py`` companion.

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
import os
import stat
from pathlib import Path

from jev_cookbook import (
    BoxAnswer,
    ChoiceAnswer,
    DecisionResult,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

WIDTH, HEIGHT = helpers.IMAGE_SIZE
TARGET = "target"  # the drawn object whose rectangle is the gold box, when the picture has it
DECOY_SHAPES = (  # look-alikes: (kind, colour, direction)
    ("triangle", "red", "down"),
    ("triangle", "blue", "up"),
    ("rect", "red", None),
    ("ellipse", "red", None),
)
GATE_ACCURACY = 1.0  # the notebook's target_accuracy for both gates
ASSETS_FOLDER = "assets"  # the folder of the boards, with ``helpers.DERIVED_FOLDER`` inside it

# (id, split, drawing seed, target (x, y, width, height) in pixels or None, the tile answer's
# probabilities (the rest is shared evenly by the other options), what the two rectangles are
# drawn around ("target", or "decoy" for the first look-alike wholly inside the chosen tile),
# the coarse rectangle's pixel offsets (left, top, right, bottom), the final rectangle's pixel
# offsets, and the final rectangle's confidence or None for an answer that reports none).
# Offsets are in full-picture pixels; the confidence of a coarse rectangle is not used by any rule.
ROWS = [
    # validation: searched with both gates at 0, then the gates are chosen and frozen
    (
        "v01",
        "validation",
        101,
        (200, 150, 36, 32),
        {"tile_1": 0.95},
        "target",
        (-3, -2, 4, 3),
        (1, 0, -1, 1),
        0.91,
    ),
    (
        "v02",
        "validation",
        102,
        (590, 300, 36, 32),
        {"tile_2": 0.5, "tile_1": 0.42},
        "target",
        (-2, -3, 3, 2),
        (0, 1, 1, 0),
        0.88,
    ),
    ("v03", "validation", 103, None, {"no_match": 0.9}, None, None, None, None),
    ("v04", "validation", 104, None, {"tile_3": 0.6}, "decoy", (-2, -2, 2, 2), (0, 0, 0, 0), 0.7),
    (
        "v05",
        "validation",
        105,
        (548, 180, 16, 14),
        {"tile_1": 0.8},
        "target",
        (-2, -2, 2, 2),
        (8, 6, 10, 8),
        0.6,
    ),
    ("v06", "validation", 106, (900, 650, 36, 32), {"uncertain": 0.55}, None, None, None, None),
    (
        "v07",
        "validation",
        107,
        (300, 700, 36, 32),
        {"tile_3": 0.7},
        "target",
        (-4, -3, 2, 4),
        (-1, 1, 0, -1),
        0.93,
    ),
    ("v08", "validation", 108, (1000, 200, 36, 32), {"no_match": 0.62}, None, None, None, None),
    # test: searched once with the frozen gates
    (
        "t01",
        "test",
        201,
        (150, 550, 36, 32),
        {"tile_3": 0.93},
        "target",
        (-3, -3, 3, 3),
        (0, -1, 1, 0),
        0.95,
    ),
    (
        "t02",
        "test",
        202,
        (628, 250, 30, 28),
        {"tile_1": 0.78},
        "target",
        (-2, -2, 0, 2),
        None,
        None,
    ),
    ("t03", "test", 203, None, {"no_match": 0.92}, None, None, None, None),
    ("t04", "test", 204, None, {"tile_2": 0.8}, "decoy", (-3, -2, 2, 3), (0, 1, 0, -1), 0.9),
    (
        "t05",
        "test",
        205,
        (470, 452, 16, 14),
        {"tile_1": 0.85},
        "target",
        (-2, -2, 2, 2),
        (1, 1, 2, 1),
        0.7,
    ),
    ("t06", "test", 206, (900, 150, 36, 32), {"uncertain": 0.6}, None, None, None, None),
    ("t07", "test", 207, (800, 700, 36, 32), {"no_match": 0.75}, None, None, None, None),
    (
        "t08",
        "test",
        208,
        (350, 250, 36, 32),
        {"tile_1": 0.9},
        "target",
        (-2, -2, 2, 2),
        (10, 6, 10, 6),
        0.9,
    ),
    (
        "t09",
        "test",
        209,
        (600, 430, 36, 32),
        {"tile_4": 0.7, "tile_3": 0.2},
        "target",
        (-3, -2, 3, 2),
        (1, 0, 0, 1),
        0.92,
    ),
    ("t10", "test", 210, None, {"no_match": 0.55}, None, None, None, None),
    # demo: the walk-through of one search, request by request
    (
        "d01",
        "demo",
        301,
        (700, 600, 24, 22),
        {"tile_4": 0.9},
        "target",
        (-3, -3, 3, 3),
        (1, 0, 0, 1),
        0.93,
    ),
]


def image_path(ident):
    """Where the picture of example ``ident`` is saved, relative to the recipe."""
    return f"assets/board-{ident}.png"


def _free(box, taken, margin):
    """Is the pixel box (left, top, right, bottom) clear of every box in ``taken`` by ``margin``?"""
    left, top, right, bottom = box
    return all(
        right + margin <= x0 or x1 + margin <= left or bottom + margin <= y0 or y1 + margin <= top
        for x0, y0, x1, y1 in taken
    )


def draw_board(seed, target):
    """One picture: a plain board of look-alike shapes, and the target when ``target`` (its
    pixel ``[x, y, width, height]``) is given. The look-alikes' places come from ``seed`` and
    keep clear of the target and of each other, so the gold box holds only the target."""
    canvas = si.Canvas(WIDTH, HEIGHT, "paper", seed=seed)
    canvas.provenance("build_fixtures.py:draw_board", {"seed": seed, "target": target})
    rng = si.Rng(seed)
    taken = []
    if target is not None:
        x, y, w, h = target
        canvas.triangle(x, y, w, h, "red", direction="up", name=TARGET)
        taken.append((x, y, x + w, y + h))
    for index in range(12):
        kind, colour, direction = DECOY_SHAPES[index % len(DECOY_SHAPES)]
        for _attempt in range(200):
            size = rng.between(26, 40)
            x, y = rng.between(20, WIDTH - size - 20), rng.between(20, HEIGHT - size - 20)
            box = (x, y, x + size, y + size)
            if _free(box, taken, 30):
                break
        else:
            raise ValueError(f"no room for look-alike {index} on seed {seed}")
        taken.append(box)
        name = f"decoy_{index + 1}"
        if kind == "triangle":
            canvas.triangle(x, y, size, size, colour, direction=direction, name=name)
        elif kind == "rect":
            canvas.rect(x, y, size, size, colour, name=name)
        else:
            canvas.ellipse(x, y, size, size, colour, name=name)
    return canvas


def _target(row):
    """The row's target as the JSON list ``draw_board`` takes, or ``None``."""
    return None if row[3] is None else list(row[3])


def draw(row):
    """The canvas of one row."""
    return draw_board(row[2], _target(row))


def piece_canvas(image, generator, parameters):
    """The canvas holding ``image`` (a tile or close-up), with the provenance its generator
    rebuilds it from. The pixels are ``image``'s, pasted."""
    canvas = si.Canvas(image.width, image.height, "paper")
    canvas.image.paste(image.convert("RGB"), (0, 0))
    return canvas.provenance(generator, parameters)


def tile_canvas(seed, target, tile):
    """The canvas of ``tile`` (a ``helpers.Tile``) of the board of ``seed`` and ``target``."""
    parameters = {"seed": seed, "target": target, "tile": list(tile.bounds)}
    return piece_canvas(tile.image, "build_fixtures.py:draw_tile", parameters)


def closeup_canvas(seed, target, tile, closeup):
    """The canvas of ``closeup`` (a ``helpers.Closeup``) cut from ``tile`` of that board."""
    parameters = {
        "seed": seed,
        "target": target,
        "tile": list(tile.bounds),
        "crop": list(closeup.crop),
    }
    return piece_canvas(closeup.image, "build_fixtures.py:draw_closeup", parameters)


def _tile_at(board, bounds):
    """The tile of ``board`` at the pixel ``bounds`` (left, top, right, bottom)."""
    for tile in helpers.cut_tiles(board.image):
        if list(tile.bounds) == list(bounds):
            return tile
    raise ValueError(f"the board has no tile at {list(bounds)}")


def draw_tile(seed, target, tile):
    """One saved tile, rebuilt from its manifest parameters: the tile of ``draw_board(seed,
    target)`` at the pixel bounds ``tile``, cut by the helpers' own ``cut_tiles``."""
    return tile_canvas(seed, target, _tile_at(draw_board(seed, target), tile))


def draw_closeup(seed, target, tile, crop):
    """One saved close-up, rebuilt from its manifest parameters: the part ``crop`` (left, top,
    right, bottom in pixels of the tile) of the tile at the pixel bounds ``tile`` of
    ``draw_board(seed, target)``, scaled up by the helpers' own ``closeup_at``."""
    chosen = _tile_at(draw_board(seed, target), tile)
    return closeup_canvas(seed, target, chosen, helpers.closeup_at(chosen, tuple(crop)))


def board_description(row):
    shown = "with" if row[3] is not None else "without"
    return (
        f"An invented board of look-alike shapes {shown} a small red triangle pointing up "
        f"(seed {row[2]})."
    )


def tile_description(row, tile):
    return (
        f"A tile of the invented board of seed {row[2]}, the part at {tile.bounds}, cut by the "
        "recipe's helpers.cut_tiles for the first request of a search. Rebuilt from the board's "
        "parameters and those bounds."
    )


def closeup_description(row, tile, closeup):
    # A search cuts these pixels with helpers.cut_closeup, from a coarse rectangle. The saved
    # file is rebuilt by draw_closeup with helpers.closeup_at, from the stored part. Both give the
    # same pixels, and the text below names cut_closeup because a search is what cut them.
    return (
        f"An enlarged close-up of the part {closeup.crop} of the tile at {tile.bounds} of the "
        f"invented board of seed {row[2]}, cut and scaled by the recipe's helpers.cut_closeup for "
        "the last request of a search. Rebuilt from the board's parameters, the tile's bounds "
        "and that part."
    )


def cut_pieces(rows, canvases):
    """Every search the rows lead to, as ``(row index, helpers.Search)``, in the order the
    searches run. A dry pass of the one ``simulate`` on the boards still in memory, so with the
    real search rules, the scripted answers and the gates chosen on validation. Nothing is read
    from disk, and no saved file is looked up, so stale files cannot block regenerating."""
    pictures = {
        image_path(row[0]): canvas.image for row, canvas in zip(rows, canvases, strict=True)
    }
    cuts = []
    with helpers.planning(pictures):
        simulate(rows, canvases=canvases, cuts=cuts)
    return cuts


def plan_images(rows, canvases, cuts=None):
    """The one batch for ``si.write_assets``: the board of every row, then every distinct tile
    and close-up the searches in ``cuts`` (``cut_pieces`` when not given) actually cut. A tile or
    close-up is named by its pixels, so one cut twice, or sent in two requests, is planned once,
    with the provenance of its first cut."""
    if cuts is None:
        cuts = cut_pieces(rows, canvases)
    images = [
        (canvas, image_path(row[0]), board_description(row))
        for row, canvas in zip(rows, canvases, strict=True)
    ]
    planned = set()
    for index, found in cuts:
        row = rows[index]
        seed, target = row[2], _target(row)
        for tile in found.tiles:
            path = helpers.derived_path(tile.image)
            if path not in planned:
                planned.add(path)
                images.append((tile_canvas(seed, target, tile), path, tile_description(row, tile)))
        if found.closeup is not None:
            path = helpers.derived_path(found.closeup.image)
            if path not in planned:
                planned.add(path)
                canvas = closeup_canvas(seed, target, found.chosen, found.closeup)
                description = closeup_description(row, found.chosen, found.closeup)
                images.append((canvas, path, description))
    return images


def preflight(images, overwrite, folder):
    """Refuse, before any file is saved, a saved tile or close-up that ``helpers.derived_asset``
    would refuse when it runs.

    ``si.write_assets`` keeps an existing file with the same pixels on an encoder that is not the
    canonical one, whatever its format. ``si.select_png_bytes``, which ``derived_asset`` applies,
    also requires 8-bit RGB, so it refuses a transparent or 16-bit file. Applying it here to
    every planned tile and close-up means no late refusal can follow a write. ``overwrite``
    replaces an existing regular file, so no saved PNG is read or checked then.

    This function checks individual files. Before calling it, ``write_plan`` refuses links and
    redirects at ``assets`` and ``assets/derived``, even when the linked folder is in the recipe.

    In both modes, every planned destination, board or cut, that is missing is checked for a link
    whose target is missing, on the file or on a folder above it inside the recipe. Saving would
    otherwise create that target. A file link to something that exists is not refused here. An
    existing destination that cannot be examined or is not a regular file is refused in both
    modes."""
    for canvas, path, _description in images:
        if not overwrite and path.startswith(helpers.DERIVED_FOLDER + "/"):
            saved = helpers.saved_bytes(path, folder)  # also refuses a dangling link
            if saved is not None:
                si.select_png_bytes(si.encode_png(canvas.image), saved, label=path)
            continue
        try:
            info = helpers.resolve_asset_path(path, root=folder).stat()
        except FileNotFoundError:
            helpers._refuse_dangling_link(folder, path)
            continue
        except OSError as error:
            raise si.RegenerationMismatch(f"{path}: the saved evidence cannot be read") from error
        if not stat.S_ISREG(info.st_mode):
            raise si.RegenerationMismatch(f"{path}: the saved evidence is not a regular file")


class UnlistedDerivedAssets(si.RegenerationMismatch):
    """Entries under ``assets/`` that the complete plan does not name, old boards and old tiles or
    close-ups alike. ``paths`` holds them as sorted recipe-relative names with forward slashes."""

    def __init__(self, paths):
        self.paths = tuple(paths)
        listing = "\n".join(f"  {path}" for path in self.paths)
        super().__init__(
            f"The following paths are not in the plan\n{listing}\nNothing was written, removed "
            "or changed. Move them aside outside the recipe folder, then run python "
            "build_fixtures.py again. --overwrite-assets and --force do not remove them."
        )


class UnwritableAssetFolder(si.RegenerationMismatch):
    """``assets`` or ``assets/derived`` is a link, a reparse point that may redirect, or a file.
    ``name`` holds that recipe-relative path. The message says how to recover, and it does not
    advise ``--overwrite-assets``, which changes nothing here."""

    def __init__(self, name, problem):
        self.name = name
        super().__init__(
            f"{name}: {problem} Nothing was written, removed or changed. Replace it with a real "
            "folder inside the recipe, then run python build_fixtures.py again. "
            "--overwrite-assets and --force do not change this."
        )


# Windows reparse tags. A tag with the name-surrogate bit set stands for another named entity,
# so it redirects, like the two named below. Cloud-sync and deduplication tags do not.
_REPARSE_TAG_MOUNT_POINT = 0xA0000003
_REPARSE_TAG_SYMLINK = 0xA000000C
_REPARSE_NAME_SURROGATE = 0x20000000


def _is_linked(info):
    """Is this ``lstat`` result a link that may redirect? That is a symbolic link or, on Windows,
    a reparse point that is a symbolic link or junction, has the name-surrogate bit, or has a
    tag that is missing, not an integer or outside 1 to 0xFFFFFFFF, so it fails closed. A
    reparse point with any other tag, such as a cloud-sync placeholder, holds no redirect. The
    tag is read from the result and nothing is followed. ``st_file_attributes`` and
    ``st_reparse_tag`` exist on Windows only."""
    if stat.S_ISLNK(info.st_mode):
        return True
    if not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    tag = getattr(info, "st_reparse_tag", None)
    if type(tag) is not int or not 0 < tag <= 0xFFFFFFFF:
        return True
    redirects = (_REPARSE_TAG_SYMLINK, _REPARSE_TAG_MOUNT_POINT)
    return tag in redirects or bool(tag & _REPARSE_NAME_SURROGATE)


def _checked_folder(folder, parts):
    """The path of the folder ``parts`` (names from ``folder`` down) or ``None`` when it or a
    folder above it is missing. Each name is read with ``lstat``, never followed. A link or
    reparse point that may redirect, or a file where a folder belongs, raises
    ``UnwritableAssetFolder``, so nothing behind it is listed. Nothing is created or changed."""
    current = Path(folder)
    for depth, part in enumerate(parts, 1):
        current = current / part
        name = "/".join(parts[:depth])
        try:
            info = current.lstat()
        except FileNotFoundError:
            return None
        except OSError as error:
            raise si.RegenerationMismatch(f"{name}: the saved evidence cannot be read") from error
        if _is_linked(info):
            raise UnwritableAssetFolder(
                name,
                "is a link or a reparse point that may redirect, whether or not its target "
                f"exists, so the output under {ASSETS_FOLDER}/ cannot be checked or written "
                "without following it.",
            )
        if not stat.S_ISDIR(info.st_mode):
            raise UnwritableAssetFolder(
                name,
                f"is a file, not a folder, so the output under {ASSETS_FOLDER}/ cannot be "
                "checked or written.",
            )
    return current


def _entries(directory, name):
    """The recipe-relative paths of the entries of ``directory`` (listed once, flat, never
    opened, so a subfolder is named and not entered) under the recipe-relative ``name``."""
    try:
        with os.scandir(directory) as entries:
            return [f"{name}/{entry.name}" for entry in entries]
    except OSError as error:
        raise si.RegenerationMismatch(f"{name}: the saved evidence cannot be read") from error


def unlisted_derived(images, folder):
    """The entries of ``assets/derived/`` under ``folder`` that no planned path names, as sorted
    recipe-relative paths. A missing ``assets`` or ``assets/derived`` is a clean rebuild. A link
    or file on the way is refused, because the folder cannot be checked without following it."""
    planned = {path for _canvas, path, _description in images}
    directory = _checked_folder(folder, helpers.DERIVED_FOLDER.split("/"))
    if directory is None:
        return []
    return sorted(
        path for path in _entries(directory, helpers.DERIVED_FOLDER) if path not in planned
    )


def unlisted_boards(images, folder):
    """The entries directly under ``assets/`` that no planned path names, as sorted
    recipe-relative paths. This is where an old board is left when an id in ROWS changes.
    ``assets/derived`` is not listed here, since ``unlisted_derived`` reads it."""
    planned = {path for _canvas, path, _description in images}
    directory = _checked_folder(folder, [ASSETS_FOLDER])
    if directory is None:
        return []
    return sorted(
        path
        for path in _entries(directory, ASSETS_FOLDER)
        if path not in planned and path != helpers.DERIVED_FOLDER
    )


def unlisted_assets(images, folder):
    """Every entry under ``assets/`` that no planned path names, old boards and old tiles or
    close-ups together, as sorted recipe-relative paths. Nothing is opened, followed, created or
    changed. A link, a reparse point that may redirect, or a file where ``assets`` or
    ``assets/derived`` belongs raises ``UnwritableAssetFolder`` first."""
    return sorted(unlisted_boards(images, folder) + unlisted_derived(images, folder))


def write_plan(images, overwrite, *, folder=None):
    """Validate every planned image and its provenance before saving any; return manifest
    entries by path.

    A validation error or ``si.RegenerationMismatch`` on any image, a late tile or close-up
    included, leaves all destination PNGs unchanged. So does ``UnlistedDerivedAssets``, raised
    in both modes when ``assets/`` or ``assets/derived/`` holds an entry the plan does not name,
    which is neither removed nor changed. So does ``UnwritableAssetFolder``, raised in both
    modes for a link, a reparse point that may redirect, or a file where either folder belongs.
    Installation is atomic per file, not a rollback transaction for later I/O failures."""
    root = HERE if folder is None else folder
    # The listing comes first. It refuses a linked output folder before any PNG behind it is
    # opened, and it names unlisted files before preflight can advise an overwrite for a corrupt
    # tile. Those folder checks are separate from the per-file checks in preflight.
    unlisted = unlisted_assets(images, root)
    if unlisted:
        raise UnlistedDerivedAssets(unlisted)
    preflight(images, overwrite, root)
    written = si.write_assets(images, root, overwrite=overwrite)
    for (_canvas, path, _description), (status, _entry) in zip(images, written, strict=True):
        print(f"{status}: {path}")
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def write_images(rows, overwrite, *, canvases=None):
    """Plan the boards and every tile and close-up they lead to, then save them in one validated
    batch. Return manifest entries by path. ``canvases``, when a list, gets each row's board."""
    boards = [draw(row) for row in rows]
    entries = write_plan(plan_images(rows, boards), overwrite)
    if canvases is not None:
        canvases.extend(boards)
    return entries


def _fields(row):
    return {"picture": f"P-{row[0].upper()}", "image": image_path(row[0])}


def _probabilities(spec):
    """Every option's probability: the named ones as given, the rest shared evenly."""
    rest = [name for name in helpers.OPTIONS if name not in spec]
    share = (1.0 - math.fsum(spec.values())) / len(rest)
    return {name: spec.get(name, share) for name in helpers.OPTIONS}


class _ScriptedJev:
    """A stand-in for Jev with one example's answers, written down request by request.

    ``helpers.search`` sends it exactly the requests the notebook sends; it answers from the
    row and keeps each request's replay key and stored response."""

    def __init__(self, row, canvas):
        self.row = row
        self.canvas = canvas
        self.keys = []
        self.responses = {}
        self._chosen = None
        self._coarse = None

    def _drawn_box(self, offsets):
        """The pixel box (left, top, right, bottom) the row's rectangles are drawn around,
        moved by ``offsets``, as a normalized full-picture box."""
        shown = self.row[5]
        if shown == TARGET:
            pixels = self.canvas.objects[TARGET].pixels
        else:
            pixels = self._decoy_in(self._chosen)
        left, top, right, bottom = (
            edge + offset for edge, offset in zip(pixels, offsets, strict=True)
        )
        return {
            "top": top / HEIGHT,
            "bottom": bottom / HEIGHT,
            "left": left / WIDTH,
            "right": right / WIDTH,
        }

    def _decoy_in(self, tile):
        x0, y0, x1, y1 = tile.bounds
        margin = 3 * helpers.EDGE_MARGIN
        for name, drawn in sorted(self.canvas.objects.items()):
            left, top, right, bottom = drawn.pixels
            if name.startswith("decoy_") and (
                x0 + margin <= left
                and right <= x1 - margin
                and y0 + margin <= top
                and bottom <= y1 - margin
            ):
                return drawn.pixels
        raise ValueError(f"{self.row[0]}: no look-alike lies wholly inside {tile.name}")

    def decide(self, state, questions, *, assets=None):
        key = replay_key(state, questions, assets=assets)
        _ident, _split, _seed, _target, spec, _shown, coarse, fine, confidence = self.row
        provenance = Provenance.synthetic()
        (name,) = questions
        if name == "tile":
            answer = ChoiceAnswer.from_probabilities(_probabilities(spec), provenance)
            if answer.choice in helpers.TILES:
                tiles = helpers.cut_tiles(self.canvas.image)
                self._chosen = tiles[helpers.TILES.index(answer.choice)]
        elif name == "region":
            box = self._chosen.transform.to_derived(self._drawn_box(coarse))
            self._coarse = box
            answer = BoxAnswer(box, 0.8, provenance)
        else:
            closeup = helpers.cut_closeup(self._chosen, self._coarse)
            box = closeup.transform.to_derived(self._drawn_box(fine))
            answer = BoxAnswer(box, confidence, provenance)
        result = DecisionResult({name: answer}, "synthetic")
        self.keys.append(key)
        self.responses[key] = result.to_dict()
        return result


def gold_label(canvas):
    """The gold Box label, derived from what was drawn."""
    drawn = canvas.objects.get(TARGET)
    return drawn.label() if drawn else si.absent_label()


def _frozen_gate(pool):
    """The gate the notebook freezes for ``pool``: ``helpers.NO_GATE`` when the pool is empty or
    no confidence has only right answers at or above it, as in its python-rule cell."""
    try:
        return select_confidence_threshold(*pool, target_accuracy=GATE_ACCURACY)
    except ValueError:
        return helpers.NO_GATE


def simulate(rows, *, canvases=None, cuts=None):
    """Search every row as the notebook does; return ``(keys per row, responses per row)``.

    When ``cuts`` is a list, each search's ``(row index, helpers.Search)`` is added to it as the
    searches run, which is how ``cut_pieces`` learns the tiles and close-ups without a second
    routing of its own."""
    if canvases is None:
        canvases = [draw(row) for row in rows]
    by_split = {}
    for index, row in enumerate(rows):
        by_split.setdefault(row[1], []).append(index)
    keys, responses = [None] * len(rows), [None] * len(rows)

    def run(indices, tile_gate, box_gate):
        found = []
        for index in indices:
            jev = _ScriptedJev(rows[index], canvases[index])
            found.append(helpers.search(jev, image_path(rows[index][0]), tile_gate, box_gate))
            keys[index], responses[index] = jev.keys, jev.responses
        if cuts is not None:
            cuts.extend(zip(indices, found, strict=True))
        return found

    validation = by_split.get("validation", [])
    searches = run(validation, 0.0, 0.0)
    labels = [gold_label(canvases[index]) for index in validation]
    tile_gate = _frozen_gate(helpers.tile_pool(searches, labels))
    box_gate = _frozen_gate(helpers.box_pool(searches, labels))
    run(by_split.get("test", []), tile_gate, box_gate)
    run(by_split.get("demo", []), 0.0, 0.0)
    return keys, responses


def build_inputs_and_labels(rows, *, canvases=None, keys=None, simulated=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. A gold Box label is derived from what was drawn. ``simulated`` is a
    ``simulate`` result to reuse instead of running the searches again."""
    if canvases is None:
        canvases = [draw(row) for row in rows]
    row_keys, _responses = simulate(rows, canvases=canvases) if simulated is None else simulated
    inputs, labels = [], []
    for index, row in enumerate(rows):
        ident, split = row[0], row[1]
        if keys is not None:
            keys.append(row_keys[index])
        inputs.append(
            {"id": ident, "split": split, "fields": _fields(row), "replay_keys": row_keys[index]}
        )
        if split != "demo":
            labels.append({"id": ident, "label": gold_label(canvases[index])})
    return inputs, labels


def build_responses(rows, *, canvases=None, keys=None, simulated=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response.
    ``simulated`` is a ``simulate`` result to reuse instead of running the searches again."""
    if simulated is None:
        simulated = simulate(rows, canvases=canvases)
    row_keys, row_responses = simulated
    if keys is not None and keys != row_keys:
        raise ValueError("the requests changed between writing inputs and responses")
    responses = {}
    for stored in row_responses:
        for key, value in stored.items():
            if key in responses:
                raise ValueError("two requests share one replay key; no example is decided twice")
            responses[key] = value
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
        raise SystemExit("TODO: add examples to ROWS in build_fixtures.py")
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
    except (UnlistedDerivedAssets, UnwritableAssetFolder) as error:
        raise SystemExit(f"refused: {error}") from None
    except si.RegenerationMismatch as error:
        raise SystemExit(
            f"refused: {error}\nnothing else was written; to accept the redrawn or replaced "
            "image, run python build_fixtures.py --overwrite-assets (if fixtures/responses.json "
            "holds a recorded response, that is refused too unless you pass --force as well: "
            "python build_fixtures.py --overwrite-assets --force); a broken link or a folder "
            "where an image belongs cannot be repaired that way, so fix it separately first"
        ) from None
    # Later steps index canvases[index] by row, so write_images must add one per row, in order.
    assert len(canvases) == len(ROWS), "write_images must add exactly one canvas per row, in order"
    # The saved boards, tiles and close-ups now exist, so this one run of the searches finds each
    # saved file's bytes, as the notebook and the tests do, and its keys are the ones the fixtures
    # keep. Both builders below reuse it. The searches therefore run twice in all, once in the dry
    # pass that plans which files to write and once here against the saved files, and neither
    # builder searches again. A saved file the lookup rejects is refused here, before the
    # manifest or any fixture is written. Planning checks them already.
    try:
        simulated = simulate(ROWS, canvases=canvases)
    except si.RegenerationMismatch as error:
        raise SystemExit(
            f"refused: {error}\nthe manifest and fixtures were not written; replace the saved "
            "image deliberately with python build_fixtures.py --overwrite-assets"
        ) from None
    manifest = {"schema": 1, "assets": entries}
    (HERE / "assets-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    keys = []
    inputs, labels = build_inputs_and_labels(
        ROWS, canvases=canvases, keys=keys, simulated=simulated
    )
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
    responses = build_responses(ROWS, canvases=canvases, keys=keys, simulated=simulated)
    # dump_responses is the serialization the recorder writes with (top-level keys sorted, each
    # response keeping the field order DecisionResult.to_dict() emits), so a recording's diff
    # stays limited to the values that actually changed.
    responses_file.write_text(dump_responses(responses), encoding="utf-8", newline="\n")
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(responses)} responses")


if __name__ == "__main__":
    main()
