"""Python's half of recipe 83: the tiles, the three requests and every rule between them.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the tiles, the questions and the rules come from one place.

The search runs in up to three requests, each one built from the answer before it:

1. Python cuts the full picture into four overlapping tiles and asks one ``Choice``: which tile
   shows the whole target, or ``no_match``, or ``uncertain``. That answer is the presence check.
2. Python sends the chosen tile alone and asks a ``Box`` for a first, coarse rectangle.
3. Python cuts a close-up around that rectangle, scales it up with ``prepare_image`` and asks a
   second ``Box`` for the final rectangle.

Python then maps the final rectangle through the close-up's preparation, the close-up crop and
the tile crop back to the full picture with one ``ImageTransform`` chain, and scores it there.

Python cuts every tile and close-up at run time. Two PNG encoders can write different bytes for the
same pixels, which changes the replay key. The tiles and close-ups that the current scripted
searches cut are also saved under ``assets/derived/``. ``derived_asset`` sends a saved file's
bytes for the same pixels, so those replay keys do not depend on the PNG encoder of the machine.

That covers only those scripted searches. A different answer, such as a recorded or live one, can
lead to a close-up that was never cut and has no saved file. It is encoded fresh by the local
encoder and may carry other bytes on another encoder, so its replay key can miss. Reproducing
those exact requests elsewhere needs the actual request PNGs kept when recording. Nothing here
does that, and ``derived_asset`` writes no files while a notebook runs.
"""

import base64
import io
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Box, Choice
from jev_cookbook import synthetic_images as si
from jev_cookbook.simulation import ReviewQueue, fill_review_queue
from jev_cookbook.vision import (
    IMAGE_LIMITS,
    ImageTransform,
    box_confidence,
    box_iou,
    crop_bounds,
    generate_tiles,
    gold_box,
    image_asset,
    image_reference,
    image_request_profile,
    normalized_box,
    normalized_to_pixels,
    preflight_image_request,
    prepare_image,
    resolve_asset_path,
)

# No ``from __future__ import annotations`` here: load_helpers removes this module from
# ``sys.modules``, so typing.get_type_hints cannot resolve postponed annotations on a dataclass.

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

LOCATED, ABSENT, REVIEW = "located", "absent", "review"  # what localization_report counts

# Four tiles, 640 x 480, overlapping by 80 pixels both ways, on a 1200 x 880 picture. Every tile
# clears the 280 pixel minimum and the cap allows exactly these four, so a picture of another
# size is refused rather than silently cut into more tiles.
IMAGE_SIZE = (1200, 880)
TILE_SIZE = (640, 480)
OVERLAP = 80
MAX_TILES = 4
TILES = ("tile_1", "tile_2", "tile_3", "tile_4")  # row-major: top left, top right, ...
TILE_PLACES = ("top left", "top right", "bottom left", "bottom right")
NO_MATCH, UNCERTAIN = "no_match", "uncertain"
OPTIONS = (*TILES, NO_MATCH, UNCERTAIN)

# The close-up adds this fraction of the coarse rectangle's width and height to each side, so a
# coarse rectangle that is off by a little still holds the whole target.
CLOSEUP_EXPAND = 1.0
# How far, in tile pixels, a coarse rectangle may come to an edge the tile shares with its
# neighbour before Python treats the target as cut by that edge.
EDGE_MARGIN = 2
# A located rectangle counts as a hit at this intersection over union with the gold box.
IOU_TARGET = 0.5

TARGET = "small red triangle pointing up"
LOOK_ALIKES = (
    "a red triangle pointing down, a blue triangle pointing up, "
    "a red square or a red circle is not the target"
)


# -- the questions ---------------------------------------------------------------------------


def tile_question() -> Choice:
    """Stage 1: which tile shows the whole target. ``no_match`` and ``uncertain`` are the
    presence check: Python never asks for a rectangle after either."""
    criteria = {
        name: f"The {place} part, `{name}`, shows the whole of the target."
        for name, place in zip(TILES, TILE_PLACES, strict=True)
    }
    criteria[NO_MATCH] = "None of the four parts shows the target anywhere."
    criteria[UNCERTAIN] = (
        "The parts do not settle it: the only candidate is cut by an edge, or it cannot be "
        "told apart from a look-alike."
    )
    return Choice(
        instructions=(
            "`tile_1`, `tile_2`, `tile_3` and `tile_4` are four overlapping parts of one "
            f"picture. The target is a {TARGET}; {LOOK_ALIKES}. Which part shows the whole "
            "target? If two parts both show all of it, either one is right."
        ),
        criteria=criteria,
    )


def region_question() -> Box:
    """Stage 2: a first rectangle inside the chosen tile."""
    return Box(instructions=f"The {TARGET} in `tile`; {LOOK_ALIKES}.")


def closeup_question() -> Box:
    """Stage 3: the final rectangle inside the enlarged close-up."""
    return Box(instructions=f"The {TARGET} in `closeup`; {LOOK_ALIKES}.")


def build_questions() -> dict[str, dict[str, Any]]:
    """Every request's questions, by stage. Each stage is its own request because it cannot be
    built until the answer before it is known."""
    return {
        "tiles": {"tile": tile_question()},
        "region": {"region": region_question()},
        "closeup": {"location": closeup_question()},
    }


# -- images ----------------------------------------------------------------------------------


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def load_picture(path: str) -> Image.Image:
    """The full picture of one example, checked with ``image_asset`` and for its size."""
    planned = _PLANNED_PICTURES.get()
    if planned is not None:  # the builder's dry pass: the boards are still in memory
        image = planned[path]
    else:
        image_asset(path, root=ROOT)  # the image-file contract, before any tile is cut
        image = open_image(path)
    if image.size != IMAGE_SIZE:
        raise ValueError(f"{path} is {image.size}, this recipe tiles {IMAGE_SIZE} pictures")
    return image


def png_bytes(image: Image.Image) -> bytes:
    """``image`` as PNG bytes, for ``IPython.display.Image(data=..., format="png")``."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# Python cuts every tile and close-up at run time, but the ones the committed requests carry are
# also saved, once each, under this folder of the recipe and named from their pixels alone
# (``derived_path``). Their bytes are the evidence a replay key was made from. A different PNG
# encoder writes other bytes for the same pixels, and the bytes are part of the key
# (docs/synthetic-images.md).
DERIVED_FOLDER = "assets/derived"
# Set only inside ``planning``, which the fixture builder's dry pass uses (see build_fixtures.py).
# It belongs to the execution context that is planning, so another context never sees it and
# nothing is assigned to a module global.
_PLANNED_PICTURES: ContextVar[Mapping[str, Image.Image] | None] = ContextVar(
    "recipe83_planned_pictures", default=None
)


@contextmanager
def planning(pictures: Mapping[str, Image.Image]) -> Iterator[None]:
    """Run ``search`` on boards that are not saved yet. ``pictures`` maps each asset path to its
    image. Inside, the boards come from memory and no saved tile or close-up is looked up, so a
    stale file cannot get in the way of regenerating. Nothing is read from or written to disk.
    The builder uses it once, to learn which tiles and close-ups the searches cut, before any
    file is written. The plan lives only in the calling execution context and is restored on
    exit, even on error."""
    if _PLANNED_PICTURES.get() is not None:
        raise RuntimeError("planning cannot be nested")
    token = _PLANNED_PICTURES.set(dict(pictures))
    try:
        yield
    finally:
        _PLANNED_PICTURES.reset(token)


def derived_path(image: Image.Image) -> str:
    """Where the saved PNG of a tile or close-up is, relative to the recipe (``DERIVED_FOLDER``,
    then ``img-<w>x<h>.<digest>.png``).

    The name comes from the decoded RGB pixels and the size alone (``si.pixels_sha256``) and never
    from a picture id, a gold label or an answer. Two cuts with the same pixels share one file,
    and a file is found again whatever encoder wrote its bytes. The size and the full digest are
    separated by ``.``, not ``-``, so the digest stands alone as a hexadecimal run. Joined to
    the size by ``-`` it would read to ``tools/check_hygiene.py`` as one long token, and the
    entropy rule flags that for some digests."""
    rgb = image.convert("RGB")
    return f"{DERIVED_FOLDER}/img-{rgb.width}x{rgb.height}.{si.pixels_sha256(rgb)}.png"


def _refuse_dangling_link(base: str | Path, path: str) -> None:
    """For a ``path`` under ``base`` that is known to be missing, as ``saved_bytes`` and the
    builder's ``preflight`` find it. Walk its names from ``base``
    down and refuse a link whose target is missing, whether it is the file or a folder above it.
    A link to something that exists is not refused here. The walk stops at the first name that
    does not exist, since nothing below it can be a link. A name that cannot be examined raises
    ``si.RegenerationMismatch``."""
    current = Path(base)
    for part in Path(path).parts:
        current = current / part
        is_link = False
        try:
            is_link = stat.S_ISLNK(current.lstat().st_mode)
            if is_link:
                current.stat()
        except FileNotFoundError:
            if is_link:
                raise si.RegenerationMismatch(
                    f"{path}: the saved evidence is behind a link to something that is missing"
                ) from None
            return
        except OSError as error:
            raise si.RegenerationMismatch(f"{path}: the saved evidence cannot be read") from error


def saved_bytes(path: str, root: str | Path | None = None) -> bytes | None:
    """The saved bytes at ``path`` under ``root`` (the recipe by default), or ``None`` when
    there is no file.

    The path goes through ``resolve_asset_path``, so a link that leaves the folder is refused.
    Only a file that is genuinely missing gives ``None``. A link whose target is missing, at the
    evidence name or on any folder above it inside the recipe, and any other unreadable
    evidence, raises ``si.RegenerationMismatch``, so it is never taken for a cut with no saved
    file. A file that is not a regular file, or is
    over the shared size cap, raises it too, before anything is read. At most one byte over the
    cap is read, so a file that grew meanwhile is still refused by the PNG check and never
    loaded whole. Nothing else is validated here and no manifest is needed."""
    base = ROOT if root is None else root
    target = resolve_asset_path(path, root=base)
    try:
        info = target.stat()
    except FileNotFoundError:
        _refuse_dangling_link(base, path)
        return None
    except OSError as error:
        raise si.RegenerationMismatch(f"{path}: the saved evidence cannot be read") from error
    if not stat.S_ISREG(info.st_mode):
        raise si.RegenerationMismatch(f"{path}: the saved evidence is not a regular file")
    size = info.st_size
    if size > si.MAX_ASSET_BYTES:
        raise si.RegenerationMismatch(
            f"{path}: the saved evidence is {size} bytes, over the {si.MAX_ASSET_BYTES} byte cap"
        )
    try:
        with target.open("rb") as handle:
            return handle.read(si.MAX_ASSET_BYTES + 1)
    except OSError as error:
        raise si.RegenerationMismatch(f"{path}: the saved evidence cannot be read") from error


def derived_asset(image: Image.Image) -> dict[str, str]:
    """A tile or close-up Python cut, as a request asset.

    ``si.encode_png`` writes only the IHDR, IDAT and IEND chunks and checks the API's limits,
    and ``image_reference`` re-validates the bytes. Like a saved picture's, these bytes are part
    of each request's replay key (docs/synthetic-images.md, byte policy).

    When the recipe holds a saved file with the same pixels (``derived_path``), the bytes used
    are the ones ``si.select_png_bytes`` keeps. That is the saved file, when the fresh encoding
    is identical or, where this environment's encoder is not the canonical one, differs only in
    compression. Changed pixels, a file that is not an 8-bit RGB PNG (transparent, 16-bit,
    truncated, corrupt, oversized) and, on the canonical encoder, any other bytes raise
    ``si.RegenerationMismatch``. An image with no saved file is encoded fresh and nothing is
    written. That includes a close-up that a recorded or live answer leads to, when the current
    scripted searches never cut it. Its bytes then come from the local encoder alone."""
    data = si.encode_png(image)
    if _PLANNED_PICTURES.get() is None:
        path = derived_path(image)
        saved = saved_bytes(path)
        if saved is not None:
            data = si.select_png_bytes(data, saved, label=path)
    return {"type": "image", "format": "png", "data_base64": base64.b64encode(data).decode("ascii")}


@dataclass(frozen=True)
class Tile:
    """One tile: its option name, its pixels and how a box on it maps to the full picture."""

    name: str
    image: Image.Image
    bounds: tuple[int, int, int, int]
    transform: ImageTransform
    picture_size: tuple[int, int]


def cut_tiles(picture: Image.Image) -> list[Tile]:
    """The four tiles of ``picture``, in ``TILES`` order, each with its crop transform."""
    tiles = generate_tiles(
        picture,
        tile_size=TILE_SIZE,
        overlap=OVERLAP,
        max_tiles=MAX_TILES,
        min_side=IMAGE_LIMITS["min_side"],
    )
    if len(tiles) != len(TILES):
        raise ValueError(f"expected {len(TILES)} tiles, got {len(tiles)}")
    width, height = picture.size
    return [
        Tile(
            name,
            tile.image,
            tile.bounds,
            ImageTransform.crop(tile.bounds, width, height),
            (width, height),
        )
        for name, tile in zip(TILES, tiles, strict=True)
    ]


@dataclass(frozen=True)
class Closeup:
    """The enlarged close-up sent in stage 3, and how a box on it maps to the full picture."""

    image: Image.Image
    crop: tuple[int, int, int, int]  # pixel bounds inside the tile
    transform: ImageTransform  # full picture -> tile -> crop -> prepared close-up


def cut_closeup(tile: Tile, coarse: Any) -> Closeup:
    """Cut around ``coarse`` (a box on the tile), widen it by ``CLOSEUP_EXPAND`` and scale it up
    with ``prepare_image(upscale=True)``, keeping the transform of every step."""
    width, height = tile.image.size
    bounds = crop_bounds(normalized_box(coarse), width, height, expand=CLOSEUP_EXPAND)
    return closeup_at(tile, bounds)


def closeup_at(tile: Tile, bounds: tuple[int, int, int, int]) -> Closeup:
    """The close-up of the pixel ``bounds`` inside ``tile``, scaled up with ``prepare_image``.
    ``cut_closeup`` finds the bounds from a coarse rectangle. The fixture builder records them
    and calls this to rebuild a saved close-up from its stored geometry."""
    width, height = tile.image.size
    cropped = tile.image.crop(bounds)
    prepared, prepare_step = prepare_image(cropped, upscale=True)
    chain = tile.transform.then(ImageTransform.crop(bounds, width, height)).then(prepare_step)
    return Closeup(prepared, bounds, chain)


# -- the three requests ----------------------------------------------------------------------


def tile_request(tiles: list[Tile]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` of stage 1: the four tile references, each once."""
    state, assets = {}, {}
    for tile in tiles:
        asset = derived_asset(tile.image)
        reference = image_reference(asset)
        state[tile.name] = reference
        assets[reference] = asset
    return state, assets


def single_image_request(
    key: str, image: Image.Image
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` of stage 2 (``key="tile"``) or stage 3 (``key="closeup"``)."""
    asset = derived_asset(image)
    reference = image_reference(asset)
    return {key: reference}, {reference: asset}


def image_decide(backend, state, questions, assets):
    """Check the request's aggregate image size before it is sent, then decide it once."""
    preflight_image_request(image_request_profile(state, questions, assets))
    return backend.decide(state, questions, assets=assets)


# -- Python's rules --------------------------------------------------------------------------


@dataclass(frozen=True)
class Localized:
    """What Python decided for one picture: a rectangle, an absence, or a review, and why."""

    kind: str
    box: dict[str, float] | None
    reason: str

    @property
    def outcome(self) -> tuple[str, dict[str, float] | None]:
        """The pair ``jev_cookbook.vision.localization_report`` takes for this picture."""
        return (self.kind, self.box)


NO_GATE = None  # no threshold reached the target on validation: every such answer is reviewed


def gate_text(gate: float | None) -> str:
    """A frozen gate as the notebook prints it."""
    return "none (every answer goes to review)" if gate is None else f"{gate:.4f}"


def _check_gate(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}")


def tile_step(answer: Any, tile_gate: float | None) -> Localized | str:
    """The tile answer's verdict: the chosen tile's name, or a final absence or review.

    ``uncertain`` is a deferral, so it always goes to review, whatever its confidence. Any
    other answer below ``tile_gate`` goes to review too, ``no_match`` included: a confident
    ``no_match`` is an absence, an unconfident one is not evidence either way. A ``tile_gate``
    of ``None`` means validation could not choose one, so every answer goes to review.
    """
    _check_gate("tile_gate", tile_gate)
    if answer.choice not in OPTIONS:
        return Localized(REVIEW, None, "the tile answer is not one of the options")
    if answer.choice == UNCERTAIN:
        return Localized(REVIEW, None, "the tile answer is uncertain")
    if tile_gate is None:
        return Localized(REVIEW, None, "no tile threshold could be chosen on validation")
    if answer.confidence < tile_gate:
        return Localized(REVIEW, None, "confidence below the threshold")
    if answer.choice == NO_MATCH:
        return Localized(ABSENT, None, "no tile shows the target")
    return answer.choice


def tile_acted(answer: Any, tile_gate: float | None) -> bool:
    """Did the tile rule act on ``answer`` (an absence or a tile), rather than send it to review?"""
    verdict = tile_step(answer, tile_gate)
    return not (isinstance(verdict, Localized) and verdict.kind == REVIEW)


def profile_line(state: Any, questions: Any, assets: Any) -> str:
    """One line on what a request's images expand to: copies, distinct images and their bytes."""
    profile = image_request_profile(state, questions, assets)
    return (
        f"{profile.copies} image copies of {profile.distinct_assets} distinct images, "
        f"{profile.distinct_bytes:,} bytes uploaded, {profile.expanded_bytes:,} bytes expanded"
    )


def touches_inner_edge(tile: Tile, box: Any) -> bool:
    """Does ``box`` (on the tile) come within ``EDGE_MARGIN`` pixels of an edge the tile shares
    with a neighbour? An edge of the full picture does not count: nothing lies beyond it."""
    width, height = tile.image.size
    left, top, right, bottom = normalized_to_pixels(normalized_box(box), width, height)
    full_width, full_height = tile.picture_size
    x0, y0, x1, y1 = tile.bounds
    return (
        (x0 > 0 and left <= EDGE_MARGIN)
        or (y0 > 0 and top <= EDGE_MARGIN)
        or (x1 < full_width and right >= width - EDGE_MARGIN)
        or (y1 < full_height and bottom >= height - EDGE_MARGIN)
    )


def region_step(tile: Tile, answer: Any) -> Localized | None:
    """``None`` when the coarse rectangle may be refined; otherwise the review it causes.

    A coarse rectangle against an inner tile edge means the target may be cut there, and a
    close-up of a cut target would return a rectangle around part of it, so Python sends the
    picture to review rather than ask for the close-up."""
    try:
        box = normalized_box(answer.box)
    except (TypeError, ValueError, KeyError, AttributeError):
        return Localized(REVIEW, None, "the coarse rectangle is not a valid box")
    if touches_inner_edge(tile, box):
        return Localized(REVIEW, None, "the rectangle touches a tile edge inside the picture")
    return None


def touches_closeup_edge(closeup: Closeup, box: Any) -> bool:
    """Does ``box`` (on the close-up) come within ``EDGE_MARGIN`` pixels of an edge of the
    close-up's content that cuts the full picture? A close-up cut around part of the target
    returns a rectangle against that edge. An edge of the full picture does not count, and
    neither does padding: the content window of the transform is what is compared."""
    width, height = closeup.image.size
    left, top, right, bottom = normalized_to_pixels(normalized_box(box), width, height)
    o_left, o_top, o_right, o_bottom = closeup.transform.original_window
    d_left, d_top, d_right, d_bottom = closeup.transform.derived_window
    return (
        (o_left > 0 and left <= d_left * width + EDGE_MARGIN)
        or (o_top > 0 and top <= d_top * height + EDGE_MARGIN)
        or (o_right < 1 and right >= d_right * width - EDGE_MARGIN)
        or (o_bottom < 1 and bottom >= d_bottom * height - EDGE_MARGIN)
    )


def closeup_step(closeup: Closeup, answer: Any, box_gate: float | None) -> Localized:
    """The final verdict from the close-up's rectangle, mapped back to the full picture."""
    _check_gate("box_gate", box_gate)
    confidence = box_confidence(answer)
    if confidence is None:
        return Localized(REVIEW, None, "the rectangle has no confidence")
    if box_gate is None:
        return Localized(REVIEW, None, "no box threshold could be chosen on validation")
    if confidence < box_gate:
        return Localized(REVIEW, None, "confidence below the threshold")
    try:
        mapped = closeup.transform.to_original(normalized_box(answer.box))
    except (TypeError, ValueError, KeyError, AttributeError):
        return Localized(REVIEW, None, "the final rectangle is not a valid box")
    if mapped is None:
        return Localized(REVIEW, None, "the final rectangle lies only in padding")
    if touches_closeup_edge(closeup, answer.box):
        return Localized(
            REVIEW, None, "the final rectangle touches a close-up edge inside the picture"
        )
    return Localized(LOCATED, mapped, "confident rectangle, mapped to the full picture")


# -- one picture, end to end -----------------------------------------------------------------


@dataclass(frozen=True)
class Search:
    """Everything one picture's search asked and decided, request by request."""

    tiles: list[Tile]
    tile_answer: Any
    chosen: Tile | None
    region_answer: Any
    closeup: Closeup | None
    closeup_answer: Any
    result: Localized
    profiles: tuple[Any, ...]  # the image_request_profile of every request sent, in order

    @property
    def requests(self) -> int:
        return len(self.profiles)

    @property
    def image_copies(self) -> int:
        return sum(profile.copies for profile in self.profiles)

    @property
    def request_bytes(self) -> tuple[int, ...]:
        """The image bytes each request uploaded, in order."""
        return tuple(profile.distinct_bytes for profile in self.profiles)

    @property
    def latest_answer(self) -> Any:
        """The last answer received: the one the final verdict was decided on."""
        for answer in (self.closeup_answer, self.region_answer, self.tile_answer):
            if answer is not None:
                return answer
        raise ValueError("a search always has a tile answer")


def search(backend, path: str, tile_gate: float | None, box_gate: float | None) -> Search:
    """Search one picture with up to three requests, stopping as soon as a rule decides.

    Each request is sent once. Stage 2 is sent only for a tile answer that names a tile and
    clears ``tile_gate``; stage 3 only for a coarse rectangle that keeps clear of the inner tile
    edges. The gates are frozen numbers: pass ``0.0`` for both to collect every answer the
    other rules allow, as the notebook does on validation before choosing them. ``None`` for a
    gate sends every answer it would judge to review."""
    _check_gate("tile_gate", tile_gate)
    _check_gate("box_gate", box_gate)
    questions = build_questions()
    profiles = []

    def send(stage, state, assets):
        profile = image_request_profile(state, questions[stage], assets)
        preflight_image_request(profile)
        profiles.append(profile)
        return backend.decide(state, questions[stage], assets=assets).answers

    tiles = cut_tiles(load_picture(path))
    tile_answer = send("tiles", *tile_request(tiles))["tile"]
    verdict = tile_step(tile_answer, tile_gate)
    if isinstance(verdict, Localized):
        return Search(tiles, tile_answer, None, None, None, None, verdict, tuple(profiles))
    chosen = tiles[TILES.index(verdict)]
    region_answer = send("region", *single_image_request("tile", chosen.image))["region"]
    stopped = region_step(chosen, region_answer)
    if stopped is not None:
        return Search(
            tiles, tile_answer, chosen, region_answer, None, None, stopped, tuple(profiles)
        )
    closeup = cut_closeup(chosen, region_answer.box)
    closeup_answer = send("closeup", *single_image_request("closeup", closeup.image))["location"]
    result = closeup_step(closeup, closeup_answer, box_gate)
    return Search(
        tiles,
        tile_answer,
        chosen,
        region_answer,
        closeup,
        closeup_answer,
        result,
        tuple(profiles),
    )


# -- gold, scoring and the review queue ------------------------------------------------------


def correct_options(label: Any, tiles: list[Tile]) -> frozenset[str]:
    """The tile options that are right for ``label``, derived from the gold box, never stored.

    ``no_match`` alone for an absent target; otherwise every tile that shows the whole gold box
    (``visible_fraction`` exactly 1). Two tiles are right for a target inside the overlap of a
    pair, and all four for one inside the central square where the four tiles overlap.
    With an 80 pixel overlap and a target under 80 pixels wide and tall, at least one is."""
    box = gold_box(label)
    if box is None:
        return frozenset({NO_MATCH})
    whole = frozenset(tile.name for tile in tiles if tile.transform.visible_fraction(box) == 1.0)
    if not whole:
        raise ValueError("no tile shows the whole gold box; make the target smaller")
    return whole


def tile_correct(answer: Any, label: Any, tiles: list[Tile]) -> bool:
    """Is the tile answer right? ``uncertain`` is never right: it is a deferral."""
    return answer.choice in correct_options(label, tiles)


def box_hit(result: Localized, label: Any) -> bool:
    """Is a located rectangle a hit (IoU at least ``IOU_TARGET`` with a present gold box)?"""
    box = gold_box(label)
    return result.kind == LOCATED and box is not None and box_iou(result.box, box) >= IOU_TARGET


def final_correct(result: Localized, label: Any) -> bool:
    """Right for the picture: a hit on a present target, or an absence on an absent one."""
    if gold_box(label) is None:
        return result.kind == ABSENT
    return box_hit(result, label)


def tile_pool(searches: list[Search], labels: list[Any]) -> tuple[list[bool], list[float]]:
    """``(correct, confidence)`` of every tile answer that is not ``uncertain``, for choosing the
    tile gate. An ``uncertain`` answer goes to review at any gate, so it cannot inform one."""
    correct, confidence = [], []
    for found, label in zip(searches, labels, strict=True):
        if found.tile_answer.choice != UNCERTAIN:
            correct.append(tile_correct(found.tile_answer, label, found.tiles))
            confidence.append(found.tile_answer.confidence)
    return correct, confidence


def box_pool(searches: list[Search], labels: list[Any]) -> tuple[list[bool], list[float]]:
    """``(correct, confidence)`` of every close-up rectangle that carries a confidence and that
    the other close-up rules let through, for choosing the box gate. Collect with both gates at
    0, so the result is ``LOCATED`` exactly when no other rule stopped the rectangle; one that is
    invalid, only in padding or against an inner close-up edge goes to review at any gate, so
    it cannot inform one."""
    correct, confidence = [], []
    for found, label in zip(searches, labels, strict=True):
        if found.closeup_answer is None or found.result.kind != LOCATED:
            continue
        value = box_confidence(found.closeup_answer)
        if value is not None:
            correct.append(box_hit(found.result, label))
            confidence.append(value)
    return correct, confidence


def queue_reviews(queue: ReviewQueue, ids: list[str], searches: list[Search]):
    """Submit every picture the rules sent to review, with its reason and the last answer, the
    one that reason is about. A simulated write only:
    nothing leaves the notebook."""
    pairs = list(zip(ids, searches, strict=True))
    return fill_review_queue(
        queue,
        pairs,
        needs_review=lambda pair: pair[1].result.kind == REVIEW,
        item=lambda pair: {"picture": pair[0], "requests": pair[1].requests},
        reason=lambda pair: pair[1].result.reason,
        answer=lambda pair: pair[1].latest_answer.to_dict(),
        key=lambda pair: pair[0],
    )
