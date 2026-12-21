"""Python's half of recipe 84: the questions, the crops and every rule between the requests.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the questions, the crops and the rules come from one place.

One picture is checked in up to four requests:

1. Python sends the whole picture and asks two independent questions together: a ``Noul``,
   is the target there (the Companion Noul of docs/vision.md), and a ``Box``, where is it. The
   rectangle counts only when the presence answer allows it.
2. Python cuts a crop around that rectangle and asks four independent ``Noul`` questions
   together, one per crop edge: does the target continue past this edge? If none does, the
   rectangle is final. If some do, Python moves those edges of the rectangle outward by a fixed
   step and asks again about a new crop, at most ``MAX_CHECKS`` times in all, and never lets the
   rectangle grow past ``MAX_GROWTH`` times the first one's width or height.

The model never decides how many checks remain or how far an edge moves: Python owns the crop
geometry, the step, the retry limit and the size limit. A crop is cut, padded with
``vision.expand_box`` (through ``crop_bounds``) and scaled up with ``prepare_image``, keeping an
``ImageTransform`` for every step, as recipe 83 does for its close-up.
"""

import base64
import io
import math
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Box, Noul
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import noul_confidence
from jev_cookbook.simulation import ReviewQueue, fill_review_queue
from jev_cookbook.vision import (
    ImageRequestProfile,
    ImageTransform,
    box_iou,
    crop_bounds,
    draw_boxes,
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
BELOW_GATE = "confidence below the threshold"  # the reason every gate's review carries
# The reasons of the other reviews an edge check can end in, and what each outcome is called.
BORDER = "an edge on the picture's border cannot move"
RETRY_LIMIT = "the retry limit is reached and an edge still cuts it"
SIZE_LIMIT = "moving the edges would pass the size limit"
ADJUSTED, ACCEPTED = "adjusted", "accepted"  # an edge check that moved edges, or left the box final
OUTCOMES = (ACCEPTED, ADJUSTED, "gate", "border", "retry", "size")  # every edge check's outcome

IMAGE_SIZE = (1200, 880)
EDGES = ("left", "top", "right", "bottom")

# Python's fixed limits. None of them is a confidence gate, so none is chosen on data.
# Each side of the crop adds this fraction of the rectangle's width or height, so an edge that
# sits a little inside the target still leaves a strip of the target running out of the crop,
# and one that sits a little outside leaves a strip of background before the crop's edge.
CROP_PAD = 0.15
# A crop is widened along its short side until it is at most this many times longer than it is
# wide, so that prepare_image can scale it up without padding: the crop's edges are then the
# edges of the image Jev sees, and the questions are about those edges.
MAX_ASPECT = 4
# An edge said to cut the target moves outward by this fraction of the rectangle's current width
# (left and right) or height (top and bottom).
STEP = 0.5
# At most this many crop checks per picture: the first, and two more after an adjustment each.
MAX_CHECKS = 3
# The rectangle may never be wider or taller than this many times the first rectangle.
MAX_GROWTH = 3.0
# Derived gold: the target continues past a crop edge when it reaches more than this many
# pixels beyond it.
EDGE_TOLERANCE = 2
# A located rectangle counts as a hit at this intersection over union with the gold box.
IOU_TARGET = 0.5

TARGET = "green plank with a dark outline"
LOOK_ALIKES = "a blue plank or a green disc is not the target"


# -- the questions ---------------------------------------------------------------------------


def presence_question() -> Noul:
    """Is the target in the picture? The Box's rectangle counts only when this allows it."""
    return Noul(
        instructions=f"`picture` shows a {TARGET}; {LOOK_ALIKES}.",
        criteria={
            "true": f"At least part of a {TARGET} is visible in `picture`.",
            "false": f"No {TARGET} is visible in `picture`, only look-alikes or nothing.",
        },
    )


def location_question() -> Box:
    """Where is the target? A ``Box`` has no criteria, so the target is described here."""
    return Box(instructions=f"The whole {TARGET} in `picture`; {LOOK_ALIKES}.")


def edge_question(edge: str) -> Noul:
    """Does the target continue past one edge of the crop? A high value means Python acts:
    it moves that edge of the rectangle outward."""
    if edge not in EDGES:
        raise ValueError(f"edge must be one of {EDGES}, got {edge!r}")
    return Noul(
        instructions=(
            f"`crop` is cut out of a larger picture. The {TARGET} in `crop` continues past the "
            f"{edge} edge of `crop`: that edge cuts through it, so part of it lies outside `crop`."
        ),
        criteria={
            "true": f"The {edge} edge of `crop` cuts through the {TARGET}.",
            "false": (
                f"The {edge} edge of `crop` does not touch the {TARGET}: background lies between "
                "them, or no such plank is in `crop`."
            ),
        },
    )


def build_questions() -> dict[str, dict[str, Any]]:
    """Every request's questions, by request. The two in ``locate`` are independent, so they
    share one request; so are the four in ``edges``. A crop cannot be cut until the rectangle is
    known, so ``edges`` is always a later request."""
    return {
        "locate": {"present": presence_question(), "location": location_question()},
        "edges": {f"continues_{edge}": edge_question(edge) for edge in EDGES},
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
        image_asset(path, root=ROOT)  # the image-file contract, before any crop is cut
        image = open_image(path)
    if image.size != IMAGE_SIZE:
        raise ValueError(f"{path} is {image.size}, this recipe checks {IMAGE_SIZE} pictures")
    return image


def png_bytes(image: Image.Image) -> bytes:
    """``image`` as PNG bytes, for ``IPython.display.Image(data=..., format="png")``."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# Python cuts every crop at run time, but the crops the committed requests carry are also saved,
# once each, under this folder of the recipe, named from their pixels alone (``crop_path``).
# Their bytes are the evidence a replay key was made from: a different PNG encoder writes other
# bytes for the same pixels, and the bytes are part of the key (docs/synthetic-images.md).
CROP_FOLDER = "assets/crops"
# Set only inside ``planning``, which the fixture builder's dry pass uses (see build_fixtures.py).
# It belongs to the execution context that is planning, so another context or concurrent user
# never sees it, and nothing is assigned to a module global.
_PLANNED_PICTURES: ContextVar[Mapping[str, Image.Image] | None] = ContextVar(
    "recipe84_planned_pictures", default=None
)


@contextmanager
def planning(pictures: Mapping[str, Image.Image]) -> Iterator[None]:
    """Run ``verify`` on boards that are not saved yet: ``pictures`` maps each asset path to its
    image. Inside, the pictures come from memory and no saved crop is looked up, so a stale file
    cannot get in the way of regenerating. Nothing is read from or written to disk. The
    builder uses it once, to learn which crops the checks cut, before any file is written.
    The plan lives only in the calling execution context and is restored on exit, even on error."""
    if _PLANNED_PICTURES.get() is not None:
        raise RuntimeError("planning cannot be nested")
    token = _PLANNED_PICTURES.set(dict(pictures))
    try:
        yield
    finally:
        _PLANNED_PICTURES.reset(token)


def crop_path(image: Image.Image) -> str:
    """Where the crop's saved PNG is, relative to the recipe (``CROP_FOLDER``, then
    ``crop-<w>x<h>.<digest>.png``).

    The name comes from the decoded RGB pixels and the size alone (``si.pixels_sha256``): never
    from a picture id, a gold label or an answer, so two pictures that cut the same pixels share
    one file, and a crop is found again whatever encoder wrote its bytes. The size prefix and the
    full digest are separated by ``.``, not ``-``, so the digest stands alone as a hexadecimal
    run: joined to the prefix by ``-`` it would read to ``tools/check_hygiene.py`` as one long
    token, and the entropy rule flags that for some digests."""
    rgb = image.convert("RGB")
    return f"{CROP_FOLDER}/crop-{rgb.width}x{rgb.height}.{si.pixels_sha256(rgb)}.png"


def _refuse_dangling_link(base: str | Path, path: str) -> None:
    """For a ``path`` under ``base`` that is known to be missing, as ``saved_bytes`` and the
    builder's ``preflight`` find it. Walk its names from ``base`` down and refuse a link whose
    target is missing, whether it is the file or a folder above it. A link to something that
    exists is not refused here. The walk stops at the first name that does not exist, since
    nothing below it can be a link. A name that cannot be examined raises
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
    evidence, raises ``si.RegenerationMismatch``, so it is never taken for a crop with no saved
    file. A file that is not a regular file, or is over the shared size cap, raises it too,
    before anything is read. At most one byte over the cap is read, so a file that grew
    meanwhile is still refused by the PNG check and never loaded whole. Nothing else is
    validated here and no manifest is needed."""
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
    if info.st_size > si.MAX_ASSET_BYTES:
        raise si.RegenerationMismatch(
            f"{path}: the saved evidence is {info.st_size} bytes, over the "
            f"{si.MAX_ASSET_BYTES} byte cap"
        )
    try:
        with target.open("rb") as handle:
            return handle.read(si.MAX_ASSET_BYTES + 1)
    except OSError as error:
        raise si.RegenerationMismatch(f"{path}: the saved evidence cannot be read") from error


def saved_crop(image: Image.Image) -> bytes | None:
    """The saved bytes for ``image``'s pixels, or ``None`` when the recipe holds none.

    Inside ``planning`` no saved crop is looked up. Otherwise this is ``saved_bytes`` at
    ``crop_path(image)``, so a link that leaves the recipe, a link with a missing target and
    any evidence that is not a readable regular file within the size cap are refused, and only
    a crop that is genuinely absent gives ``None``. ``derived_asset`` checks the bytes."""
    if _PLANNED_PICTURES.get() is not None:
        return None
    return saved_bytes(crop_path(image))


def derived_asset(image: Image.Image) -> dict[str, str]:
    """A crop Python cut, as a request asset. ``si.encode_png`` writes only the IHDR, IDAT and
    IEND chunks and checks the API's limits; like a saved picture's, these bytes are part of
    each request's replay key (docs/synthetic-images.md, byte policy).

    When the recipe holds a saved crop with the same pixels (``crop_path``), the bytes used are
    the ones ``si.select_png_bytes`` keeps: the saved file, when the fresh encoding is identical
    or, where this environment's encoder is not the canonical one, differs only in compression.
    Changed pixels, a file that is not an 8-bit RGB PNG (transparent, 16-bit, truncated,
    corrupt, oversized) and, on the canonical encoder, any other bytes raise
    ``si.RegenerationMismatch``. So does evidence that is not a regular file, cannot be read or
    sits behind a link with a missing target (``saved_crop``).

    This covers the crops of the committed scripted checks only. A crop with no saved file, such
    as one a recorded or live answer leads to, is encoded fresh and nothing is written. Its
    bytes then come from the local encoder alone, so on another encoder its replay key can
    differ. Keeping that request's exact PNG bytes is a job for the moment it is recorded,
    because the keys and answers alone cannot give them back. Nothing here does that."""
    data = si.encode_png(image)
    saved = saved_crop(image)
    if saved is not None:
        data = si.select_png_bytes(data, saved, label=crop_path(image))
    return {"type": "image", "format": "png", "data_base64": base64.b64encode(data).decode("ascii")}


def single_image_request(
    key: str, image: Image.Image
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` holding one image reference under ``key``, once."""
    asset = derived_asset(image)
    reference = image_reference(asset)
    return {key: reference}, {reference: asset}


def picture_request(path: str) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` of the first request: the saved picture's reference, once."""
    planned = _PLANNED_PICTURES.get()
    if planned is not None:  # the builder's dry pass: encode the board in memory
        data = si.encode_png(planned[path])
        asset = {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(data).decode("ascii"),
        }
    else:
        asset = image_asset(path, root=ROOT)
    reference = image_reference(asset)
    return {"picture": reference}, {reference: asset}


def image_decide(backend, state, questions, assets, profiles=None):
    """Check the request's aggregate image size before it is sent, then decide it once.

    The request's ``image_request_profile`` is computed once, checked with
    ``preflight_image_request`` and, when ``profiles`` is a list, appended to it before the
    request is decided, so every request the backend is asked to decide keeps its profile. The
    profile is counted from the request alone: it adds no request."""
    profile = image_request_profile(state, questions, assets)
    preflight_image_request(profile)
    if profiles is not None:
        profiles.append(profile)
    return backend.decide(state, questions, assets=assets)


def profile_line(state: Any, questions: Any, assets: Any) -> str:
    """One line on what a request's images expand to: copies, distinct images and their bytes.
    These are the counts a live request would carry; an offline replay sends nothing."""
    profile = image_request_profile(state, questions, assets)
    return (
        f"{profile.copies} image copies of {profile.distinct_assets} distinct images, "
        f"{profile.distinct_bytes:,} distinct bytes, {profile.expanded_bytes:,} bytes expanded "
        "(what a live request would carry)"
    )


def stage_name(index: int) -> str:
    """The stage of a picture's ``index``-th request (from 0): ``locate``, then ``check 1``..."""
    return "locate" if index == 0 else f"check {index}"


def request_profiles(
    ids: list[str], searches: list["Verification"]
) -> list[tuple[str, str, ImageRequestProfile]]:
    """``(picture id, stage, profile)`` of every request the pictures' checks sent, in order.

    Read from the profiles ``verify`` kept; nothing is sent to produce them."""
    rows = []
    for ident, found in zip(ids, searches, strict=True):
        if len(found.profiles) != found.requests:
            raise ValueError(
                f"{ident}: {len(found.profiles)} profiles for {found.requests} requests"
            )
        for index, profile in enumerate(found.profiles):
            rows.append((ident, stage_name(index), profile))
    return rows


def profile_totals(rows: list[tuple[str, str, ImageRequestProfile]]) -> dict[str, int]:
    """Requests, image copies, distinct images and both byte counts summed over ``rows``."""
    return {
        "requests": len(rows),
        "copies": sum(p.copies for _i, _s, p in rows),
        "distinct_images": sum(p.distinct_assets for _i, _s, p in rows),
        "distinct_bytes": sum(p.distinct_bytes for _i, _s, p in rows),
        "expanded_bytes": sum(p.expanded_bytes for _i, _s, p in rows),
    }


# -- rectangles in pixels --------------------------------------------------------------------

Pixels = tuple[int, int, int, int]  # (left, top, right, bottom), right and bottom exclusive


def to_pixels(box: Any, size: tuple[int, int] = IMAGE_SIZE) -> Pixels:
    """A normalized box as enclosing pixel bounds on a ``size`` picture."""
    return normalized_to_pixels(normalized_box(box), *size)


def to_normalized(pixels: Pixels, size: tuple[int, int] = IMAGE_SIZE) -> dict[str, float]:
    """Pixel bounds as a normalized box. ``None`` is no rectangle (an absent or unusable first
    prediction): there is nothing to normalize, so it is an error here, never a silent default."""
    if pixels is None:
        raise ValueError("there is no rectangle to normalize")
    width, height = size
    left, top, right, bottom = pixels
    return normalized_box(
        {
            "left": left / width,
            "top": top / height,
            "right": right / width,
            "bottom": bottom / height,
        }
    )


def _widen(low: int, high: int, wanted: int, limit: int) -> tuple[int, int]:
    """Grow the span ``low..high`` to ``wanted`` pixels about its middle, shifted to stay inside
    ``0..limit`` (never longer than ``limit``)."""
    wanted = min(wanted, limit)
    extra = wanted - (high - low)
    if extra <= 0:
        return low, high
    low -= extra // 2
    high += extra - extra // 2
    if low < 0:
        low, high = 0, high - low
    if high > limit:
        low, high = low - (high - limit), limit
    return low, high


def crop_window(box: Pixels, size: tuple[int, int] = IMAGE_SIZE) -> Pixels:
    """The crop Python cuts around ``box``: padded by ``CROP_PAD`` on each side with
    ``expand_box`` (clipped to the picture), then widened along its short side until it is at
    most ``MAX_ASPECT`` times longer than wide. There is no crop without a rectangle."""
    if box is None:
        raise ValueError("there is no rectangle to crop around")
    width, height = size
    left, top, right, bottom = crop_bounds(to_normalized(box, size), width, height, expand=CROP_PAD)
    crop_w, crop_h = right - left, bottom - top
    if crop_w > MAX_ASPECT * crop_h:
        top, bottom = _widen(top, bottom, math.ceil(crop_w / MAX_ASPECT), height)
    elif crop_h > MAX_ASPECT * crop_w:
        left, right = _widen(left, right, math.ceil(crop_h / MAX_ASPECT), width)
    return left, top, right, bottom


@dataclass(frozen=True)
class Crop:
    """One crop sent in an edge check: its bounds on the picture, the image sent, and the
    transform from the picture to that image (crop, then ``prepare_image``)."""

    bounds: Pixels
    image: Image.Image
    transform: ImageTransform


def cut_crop(picture: Image.Image, box: Pixels) -> Crop:
    """Cut ``crop_window(box)`` out of ``picture`` and scale it up with
    ``prepare_image(upscale=True)``; ``MAX_ASPECT`` keeps that from adding any padding."""
    if box is None:
        raise ValueError("there is no rectangle to crop around")
    width, height = picture.size
    bounds = crop_window(box, picture.size)
    prepared, prepare_step = prepare_image(picture.crop(bounds), upscale=True)
    transform = ImageTransform.crop(bounds, width, height).then(prepare_step)
    return Crop(bounds, prepared, transform)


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


def _check_gate(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}")


def says_yes(answer: Any) -> bool:
    """A Noul's tag: does it lean to true? Exactly one half leans to neither, so it is not yes."""
    return answer.noul > 0.5


def answer_confidence(answer: Any) -> float:
    """A Noul answer's confidence, ``noul_confidence``: ``|2p - 1|``."""
    return noul_confidence([answer.noul])[0]


def confident(answer: Any, gate: float) -> bool:
    """Does a Noul answer clear ``gate``?"""
    return answer_confidence(answer) >= gate


def locate_step(present: Any, location: Any, presence_gate: float) -> Localized | Pixels:
    """The first request's verdict: the first rectangle in pixels, or a final absence or review.

    The presence answer decides first: below ``presence_gate`` it goes to review (an unconfident
    "not there" is not evidence of absence), a confident no is an absence, and only a confident
    yes lets the rectangle be used."""
    _check_gate("presence_gate", presence_gate)
    presence_confidence = answer_confidence(present)
    if presence_confidence < presence_gate:
        return Localized(REVIEW, None, BELOW_GATE)
    if not says_yes(present):
        return Localized(ABSENT, None, "the presence answer says the target is not there")
    try:
        box = to_pixels(location.box)
    except (TypeError, ValueError, KeyError, AttributeError):
        return Localized(REVIEW, None, "the rectangle is not a valid box")
    return box


def continuing_edges(answers: dict[str, Any]) -> tuple[str, ...]:
    """The edges whose answer says the target continues past them, in ``EDGES`` order."""
    return tuple(edge for edge in EDGES if says_yes(answers[f"continues_{edge}"]))


def adjust(box: Pixels, edges: tuple[str, ...], size: tuple[int, int] = IMAGE_SIZE) -> Pixels:
    """Move each of ``edges`` outward by ``STEP`` of the rectangle's current width or height,
    rounded up to a whole pixel and clipped to the picture."""
    width, height = size
    left, top, right, bottom = box
    dx, dy = math.ceil(STEP * (right - left)), math.ceil(STEP * (bottom - top))
    return (
        max(0, left - dx) if "left" in edges else left,
        max(0, top - dy) if "top" in edges else top,
        min(width, right + dx) if "right" in edges else right,
        min(height, bottom + dy) if "bottom" in edges else bottom,
    )


def at_border(box: Pixels, edge: str, size: tuple[int, int] = IMAGE_SIZE) -> bool:
    """Is that edge of the rectangle on the picture's own border, where nothing lies beyond?"""
    width, height = size
    left, top, right, bottom = box
    return {
        "left": left <= 0,
        "top": top <= 0,
        "right": right >= width,
        "bottom": bottom >= height,
    }[edge]


def within_size_limit(box: Pixels, first: Pixels) -> bool:
    """Is ``box`` at most ``MAX_GROWTH`` times as wide and as tall as the first rectangle?"""
    wide = box[2] - box[0] <= MAX_GROWTH * (first[2] - first[0])
    tall = box[3] - box[1] <= MAX_GROWTH * (first[3] - first[1])
    return wide and tall


def edge_step(
    box: Pixels,
    first: Pixels,
    answers: dict[str, Any],
    check: int,
    edge_gate: float,
    *,
    max_checks: int | None = None,
    gated: tuple[str, ...] = EDGES,
) -> Localized | Pixels:
    """One edge check's verdict: the final rectangle, a review, or the adjusted rectangle to
    check again. ``check`` counts from 1. In order:

    1. Any gated edge answer below ``edge_gate``: review, since Python cannot tell which way to
       go. The gate is joint: one answer below it is enough, whichever edges are confident.
    2. No edge continues: the rectangle is final.
    3. An edge said to continue is already on the picture's border: review.
    4. This was check ``max_checks`` (``MAX_CHECKS`` unless given): review (the retry limit).
    5. Moving the edges would pass ``MAX_GROWTH``: review (the size limit).
    6. Otherwise the adjusted rectangle, to be checked again.

    ``max_checks`` and ``gated`` are for replays and measurements, which ask what this rule
    would do on answers already held: ``max_checks`` replaces the retry limit for that one call,
    and ``gated`` names the edges whose answer is held to ``edge_gate`` (the default is all four;
    an edge left out is ungated, which is how one edge's gate is measured on and off with every
    other reply fixed). Neither sends a request, and ``verify`` uses neither.
    """
    _check_gate("edge_gate", edge_gate)
    limit = MAX_CHECKS if max_checks is None else max_checks
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"max_checks must be a whole number of at least 1, got {limit!r}")
    if not set(gated) <= set(EDGES):
        raise ValueError(f"gated must name edges from {EDGES}, got {gated!r}")
    if any(answer_confidence(answers[f"continues_{edge}"]) < edge_gate for edge in gated):
        return Localized(REVIEW, None, BELOW_GATE)
    edges = continuing_edges(answers)
    if not edges:
        return Localized(LOCATED, to_normalized(box), "no crop edge cuts the target")
    if any(at_border(box, edge) for edge in edges):
        return Localized(REVIEW, None, BORDER)
    if check >= limit:
        return Localized(REVIEW, None, RETRY_LIMIT)
    adjusted = adjust(box, edges)
    if not within_size_limit(adjusted, first):
        return Localized(REVIEW, None, SIZE_LIMIT)
    return adjusted


def edge_outcome(verdict: Localized | Pixels) -> str:
    """What an ``edge_step`` verdict was: one of ``OUTCOMES``. ``adjusted`` is a rectangle to
    check again, ``accepted`` a final rectangle, and the rest the review each rule gives."""
    if not isinstance(verdict, Localized):
        return ADJUSTED
    if verdict.kind == LOCATED:
        return ACCEPTED
    names = {BELOW_GATE: "gate", BORDER: "border", RETRY_LIMIT: "retry", SIZE_LIMIT: "size"}
    return names[verdict.reason]


# -- one picture, end to end -----------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    """One edge check: the rectangle it was about, the crop sent and the four answers."""

    box: Pixels
    crop: Crop
    answers: dict[str, Any]


@dataclass(frozen=True)
class Verification:
    """Everything one picture's check asked and decided, request by request."""

    present: Any
    location: Any
    first: Pixels | None
    checks: list[Check]
    result: Localized
    # The image profile of each request, in order: the first request, then one per edge check.
    profiles: tuple[ImageRequestProfile, ...] = ()

    @property
    def requests(self) -> int:
        """Requests sent for this picture: the first, and one per edge check."""
        return 1 + len(self.checks)

    @property
    def before(self) -> tuple[str, dict[str, float] | None]:
        """The outcome before any adjustment: the first rectangle wherever the presence rule let
        it stand, the presence rule's verdict otherwise."""
        if self.first is not None:
            return (LOCATED, to_normalized(self.first))
        return self.result.outcome


def verify(backend, path: str, presence_gate: float, edge_gate: float) -> Verification:
    """Check one picture with up to ``1 + MAX_CHECKS`` requests, stopping as soon as a rule
    decides. Each request is sent once. Pass ``0.0`` for both gates to collect every answer the
    other rules allow, as the notebook does on validation before choosing the gates."""
    _check_gate("presence_gate", presence_gate)
    _check_gate("edge_gate", edge_gate)
    questions = build_questions()
    profiles: list[ImageRequestProfile] = []
    state, assets = picture_request(path)
    answers = image_decide(backend, state, questions["locate"], assets, profiles)
    present, location = answers["present"], answers["location"]
    verdict = locate_step(present, location, presence_gate)
    if isinstance(verdict, Localized):
        # An absence, or a review: no first rectangle, so nothing is normalized, drawn or cropped.
        return Verification(present, location, None, [], verdict, tuple(profiles))
    picture = load_picture(path)
    first = box = verdict
    checks = []
    for number in range(1, MAX_CHECKS + 1):
        crop = cut_crop(picture, box)
        state, assets = single_image_request("crop", crop.image)
        result = image_decide(backend, state, questions["edges"], assets, profiles)
        edge_answers = {name: result[name] for name in questions["edges"]}
        checks.append(Check(box, crop, edge_answers))
        verdict = edge_step(box, first, edge_answers, number, edge_gate)
        if isinstance(verdict, Localized):
            return Verification(present, location, first, checks, verdict, tuple(profiles))
        box = verdict
    raise AssertionError("edge_step always decides by check MAX_CHECKS")


def first_rectangle_line(found: Verification) -> str:
    """The walk-through's line on the first rectangle: its pixels, or why there is none."""
    if found.first is None:
        return (
            f"no first rectangle: Python decided {found.result.kind} "
            f"({found.result.reason}), so nothing is normalized, drawn or cropped"
        )
    return f"first rectangle, in pixels of the full picture: {found.first}"


def annotation_boxes(found: Verification, *, final: bool = True) -> dict[str, dict[str, float]]:
    """The labelled rectangles to draw for one picture: the first, and, with ``final``, the final
    one when the edge checks left one. Empty when the picture has no first rectangle (an absence
    or a review at the presence step), so an annotation is never drawn without a first box."""
    if found.first is None:
        return {}
    boxes = {"first": to_normalized(found.first)}
    if final and found.result.box is not None:
        boxes["final"] = found.result.box
    return boxes


def annotated_png(picture: Image.Image, found: Verification, *, final: bool = True) -> bytes | None:
    """``picture`` with ``annotation_boxes(found, final=final)`` drawn on it as PNG bytes, or
    ``None`` when there is nothing to draw."""
    boxes = annotation_boxes(found, final=final)
    return png_bytes(draw_boxes(picture, boxes)) if boxes else None


# -- gold, scoring and the review queue ------------------------------------------------------


def edge_gold(label: Any, bounds: Pixels, size: tuple[int, int] = IMAGE_SIZE) -> dict[str, bool]:
    """Which crop edges the target truly continues past, derived from the gold box and the crop
    Python cut, never stored.

    Two rules, both about what the crop shows. Overlap: the gold box has to overlap the crop
    (share at least a pixel of area with it); a target the crop misses entirely, or an absent
    one, is not cut by any edge, because no edge of this crop touches it. Tolerance: an edge
    is cut only when the gold box reaches more than ``EDGE_TOLERANCE`` (2) pixels beyond it, so
    a gold box that ends within two pixels of an edge, which is rounding of the enclosing pixel
    bounds and not a strip of target running out of the crop, does not count as cut.

    The synthetic edge answers are written from this same function (``build_fixtures.py``
    answers yes or no from it, then overrides a few), so on the committed answers it is the
    truth they were built to agree with, except at the overrides; it is not an independent
    check of a model."""
    box = gold_box(label)
    if box is None:
        return dict.fromkeys(EDGES, False)
    g_left, g_top, g_right, g_bottom = to_pixels(box, size)
    c_left, c_top, c_right, c_bottom = bounds
    if g_right <= c_left or c_right <= g_left or g_bottom <= c_top or c_bottom <= g_top:
        return dict.fromkeys(EDGES, False)
    return {
        "left": g_left < c_left - EDGE_TOLERANCE,
        "top": g_top < c_top - EDGE_TOLERANCE,
        "right": g_right > c_right + EDGE_TOLERANCE,
        "bottom": g_bottom > c_bottom + EDGE_TOLERANCE,
    }


def presence_correct(found: Verification, label: Any) -> bool:
    """Is the presence answer's tag right for the picture?"""
    return says_yes(found.present) == (gold_box(label) is not None)


def presence_pool(
    searches: list[Verification], labels: list[Any]
) -> tuple[list[bool], list[float]]:
    """``(correct, confidence)`` of every presence answer, for choosing the presence gate."""
    correct = [
        presence_correct(found, label) for found, label in zip(searches, labels, strict=True)
    ]
    return correct, noul_confidence([found.present.noul for found in searches])


def edge_rows(searches: list[Verification], labels: list[Any]) -> list[tuple[str, Any, bool]]:
    """``(edge, answer, gold)`` for every edge answer of every check, in order."""
    rows = []
    for found, label in zip(searches, labels, strict=True):
        for check in found.checks:
            gold = edge_gold(label, check.crop.bounds)
            for edge in EDGES:
                rows.append((edge, check.answers[f"continues_{edge}"], gold[edge]))
    return rows


def edge_pool(searches: list[Verification], labels: list[Any]) -> tuple[list[bool], list[float]]:
    """``(correct, confidence)`` of every edge answer, for choosing the one edge gate shared by
    all four edges. Collect with both gates at 0, so every check the other rules allow ran."""
    rows = edge_rows(searches, labels)
    correct = [says_yes(answer) == gold for _edge, answer, gold in rows]
    return correct, noul_confidence([answer.noul for _edge, answer, _gold in rows])


def edge_combinations(
    searches: list[Verification], labels: list[Any]
) -> dict[tuple[str, ...], int]:
    """How many checks had each combination of truly continuing edges (derived gold), keyed by
    the tuple of those edges in ``EDGES`` order; ``()`` is a crop that cuts nothing."""
    counts: dict[tuple[str, ...], int] = {}
    for found, label in zip(searches, labels, strict=True):
        for check in found.checks:
            gold = edge_gold(label, check.crop.bounds)
            key = tuple(edge for edge in EDGES if gold[edge])
            counts[key] = counts.get(key, 0) + 1
    return counts


def _flipped(answer: Any) -> Any:
    """The same answer with ``p`` turned to ``1 - p``: the opposite tag, the same confidence."""
    return type(answer)(1.0 - answer.noul, answer.provenance)


def edge_decides(found: Verification, edge_gate: float) -> dict[str, int]:
    """For each edge, in how many of this picture's checks flipping that edge's answer alone
    changes what Python does next."""
    counts = dict.fromkeys(EDGES, 0)
    for number, check in enumerate(found.checks, start=1):
        actual = edge_step(check.box, found.first, check.answers, number, edge_gate)
        for edge in EDGES:
            name = f"continues_{edge}"
            changed = {**check.answers, name: _flipped(check.answers[name])}
            if edge_step(check.box, found.first, changed, number, edge_gate) != actual:
                counts[edge] += 1
    return counts


def presence_decides(found: Verification, presence_gate: float) -> bool:
    """Does flipping the presence answer alone change the first request's verdict?"""
    actual = locate_step(found.present, found.location, presence_gate)
    flipped = locate_step(_flipped(found.present), found.location, presence_gate)
    return actual != flipped


SIDES = ("yes", "no")  # the two sides of a Noul's boundary: p above 0.5, and p at or below it


def side(answer: Any) -> str:
    """Which side of its 0.5 boundary a Noul answer is on: ``yes`` (``says_yes``) or ``no``."""
    return "yes" if says_yes(answer) else "no"


def _tally(counts: dict[str, list[int]], answer: Any, changed: bool) -> None:
    counts[side(answer)][0] += 1
    counts[side(answer)][1] += changed


def presence_gate_effect(
    searches: list[Verification], presence_gate: float
) -> dict[str, tuple[int, int]]:
    """For each side of the presence Noul's boundary, a pair: the answers on that side, and how
    many of them have a different ``locate_step`` outcome with the gate on and off, every other
    reply held fixed. On is ``presence_gate``, off is ``0.0``; both calls are the real
    ``locate_step`` on the committed presence and location answers. Nothing is sent: the later
    requests a changed outcome would have led to are not part of this measurement."""
    counts = {name: [0, 0] for name in SIDES}
    for found in searches:
        on = locate_step(found.present, found.location, presence_gate)
        off = locate_step(found.present, found.location, 0.0)
        _tally(counts, found.present, on != off)
    return {name: (total, changed) for name, (total, changed) in counts.items()}


def edge_gate_effect(
    searches: list[Verification], edge_gate: float
) -> dict[str, dict[str, tuple[int, int]]]:
    """The same measurement for each edge's Noul: ``{edge: {side: (answers, changed)}}``.

    Every check that ran is replayed through the real ``edge_step`` with the gate on for all four
    edges and with it off for that one edge (``gated`` leaves it out), every other answer, the
    rectangle, the first rectangle and the check number held fixed. An edge's gate changes the
    outcome only where that edge's answer is the one below the gate; where another edge's answer
    is also below it the review stands either way. Nothing is sent."""
    counts = {edge: {name: [0, 0] for name in SIDES} for edge in EDGES}
    for found in searches:
        for number, check in enumerate(found.checks, start=1):
            on = edge_step(check.box, found.first, check.answers, number, edge_gate)
            for edge in EDGES:
                others = tuple(name for name in EDGES if name != edge)
                off = edge_step(
                    check.box, found.first, check.answers, number, edge_gate, gated=others
                )
                _tally(counts[edge], check.answers[f"continues_{edge}"], on != off)
    return {
        edge: {name: (total, changed) for name, (total, changed) in sides.items()}
        for edge, sides in counts.items()
    }


def edge_clearance(searches: list[Verification], edge_gate: float) -> dict[str, Any]:
    """How the edge answers clear the one edge gate, individually and jointly, over every check
    that ran: ``{"checks": n, "per_edge": {edge: answers clearing}, "joint": checks in which all
    four clear}``. The rule needs the joint count (one answer below the gate sends the picture to
    review), so it is never the same figure as the individual one: ``4 * checks`` answers can
    clear at the pooled individual rate while fewer checks clear jointly."""
    per_edge = dict.fromkeys(EDGES, 0)
    joint = checks = 0
    for found in searches:
        for check in found.checks:
            checks += 1
            cleared = {
                edge: confident(check.answers[f"continues_{edge}"], edge_gate) for edge in EDGES
            }
            for edge, clear in cleared.items():
                per_edge[edge] += clear
            joint += all(cleared.values())
    return {"checks": checks, "per_edge": per_edge, "joint": joint}


def edge_outcomes(searches: list[Verification], edge_gate: float) -> dict[str, int]:
    """How many edge checks ended in each outcome of ``OUTCOMES``, by the real ``edge_step`` on
    the committed answers: gate, border, retry-limit and size-limit reviews, adjustments and
    accepted rectangles, each counted separately."""
    counts = dict.fromkeys(OUTCOMES, 0)
    for found in searches:
        for number, check in enumerate(found.checks, start=1):
            verdict = edge_step(check.box, found.first, check.answers, number, edge_gate)
            counts[edge_outcome(verdict)] += 1
    return counts


def box_hit(box: dict[str, float] | None, label: Any) -> bool:
    """Is ``box`` a hit (IoU at least ``IOU_TARGET`` with a present gold box)?"""
    target = gold_box(label)
    return box is not None and target is not None and box_iou(box, target) >= IOU_TARGET


def queue_reviews(queue: ReviewQueue, ids: list[str], searches: list[Verification]):
    """Submit every picture the rules sent to review, with its reason. A simulated write only:
    nothing leaves the notebook."""
    pairs = list(zip(ids, searches, strict=True))
    return fill_review_queue(
        queue,
        pairs,
        needs_review=lambda pair: pair[1].result.kind == REVIEW,
        item=lambda pair: {"picture": pair[0], "requests": pair[1].requests},
        reason=lambda pair: pair[1].result.reason,
        answer=lambda pair: pair[1].present.to_dict(),
        key=lambda pair: pair[0],
    )
