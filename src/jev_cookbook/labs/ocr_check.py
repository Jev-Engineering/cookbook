"""Check a proposed drawer number against two views of the same plate."""

from __future__ import annotations

from collections.abc import Mapping
from math import isclose
from typing import Any

from PIL import Image, ImageDraw

from jev_cookbook import Backend, Box, BoxAnswer, Noul, Provenance
from jev_cookbook.labs.trial import Trial, picture
from jev_cookbook.vision import (
    ImageTransform,
    box_iou,
    crop_bounds,
    normalized_to_pixels,
    prepare_image,
)


def draw_drawer() -> Image.Image:
    """Draw a parts drawer with a single number plate, without system fonts."""
    image = Image.new("RGB", (640, 384), "#183349")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((22, 18, 617, 365), 24, "#2c6979", outline="#50989b", width=6)
    draw.rounded_rectangle((194, 61, 445, 99), 15, "#183349")
    draw.rounded_rectangle((204, 65, 435, 80), 7, "#98c5bf")
    draw.rectangle((170, 134, 469, 249), "#183349")
    draw.rectangle((180, 144, 459, 239), "#ffdc78")
    for x in (198, 442):
        draw.ellipse((x - 6, 186, x + 6, 198), "#58697a")
    # Each row is a three-bit mask for the strokes of one digit.
    for x, rows in zip(
        (236, 296, 356), ((7, 1, 7, 1, 7), (2, 6, 2, 2, 7), (7, 5, 7, 5, 7)), strict=True
    ):
        for y, mask in enumerate(rows):
            for col in range(3):
                if mask & (4 >> col):
                    left, top = x + 12 * col, 162 + 12 * y
                    draw.rectangle((left, top, left + 11, top + 11), "#183349")
    return image


# A plate box is trusted only with a reported confidence of at least 0.80 (a missing one is not
# certainty), and only if it covers at most half the photo: a plate is a small part of a drawer.
MIN_PLATE_CONFIDENCE = 0.8
MAX_PLATE_SHARE = 0.5
# The three digits span 156 pixels across and five rows of digits span 60 pixels down this photo,
# so a plate box smaller than that cannot hold the whole number.
MIN_PLATE_WIDTH = 156
MIN_PLATE_HEIGHT = 60


def _confident(plate: BoxAnswer) -> bool:
    return plate.confidence is not None and plate.confidence >= MIN_PLATE_CONFIDENCE


def _share(box: Mapping[str, float]) -> float:
    return (box["right"] - box["left"]) * (box["bottom"] - box["top"])


def dspy_round_trip(edges: Mapping[str, float]) -> dict[str, float]:
    """Validate normalized edges through DSPy 3.5. Only this optional exercise imports DSPy."""
    import dspy

    return dspy.BoundingBox(**edges).model_dump()


def close_up(plate: Any, drawer: Image.Image) -> tuple[Image.Image, ImageTransform]:
    """The padded close-up of a plate box, and the transform between it and the drawer.

    The crop keeps a quarter of the plate's size on each side, then pads it to the API's limits.
    """
    bounds = crop_bounds(plate, *drawer.size, expand=0.25)
    crop, padding = prepare_image(drawer.crop(bounds))
    return crop, ImageTransform.crop(bounds, *drawer.size).then(padding)


def verify_location(
    transform: ImageTransform, plate: BoxAnswer, detail: BoxAnswer
) -> tuple[list[int] | None, float | None]:
    """Map the second rectangle to the drawer. Refuse any padding in the prediction."""
    mapped = transform.to_original(detail)
    if mapped is None or _share(mapped) > MAX_PLATE_SHARE:
        return None, None
    # Mapping to the drawer clips padding. Reproject to detect even a partly clipped box.
    restored = transform.to_derived(mapped)
    if restored is None or not isclose(box_iou(restored, detail), 1.0):
        return None, None
    return list(normalized_to_pixels(mapped, *transform.original_size)), box_iou(plate, mapped)


def plate_too_small(pixels: list[int]) -> bool:
    """True when a mapped plate box cannot hold the whole number (see the constants above)."""
    return pixels[2] - pixels[0] < MIN_PLATE_WIDTH or pixels[3] - pixels[1] < MIN_PLATE_HEIGHT


def run(
    *,
    challenge: bool = False,
    backend: Backend | None = None,
    top_edges: Mapping[str, float] | None = None,
) -> dict:
    """Check a proposed OCR reading, never asking the model to transcribe text.

    ``top_edges`` maps a view, ``"drawer"`` or ``"close-up"``, to a plate top edge that replaces
    the scripted one for that view only. Views not named keep their scripted edge.
    """
    candidate = "316" if challenge else "318"
    tops = {"drawer": 0.375, "close-up": 0.325, **(top_edges or {})}

    def script(state, questions, rng):
        full = state["photo"] == "<drawer>"
        if full:
            edges = dict(left=0.28125, top=tops["drawer"], right=0.71875, bottom=0.625)
            match = {"318": 0.97, "316": 0.84}
        else:
            edges = dict(left=0.17, top=tops["close-up"], right=0.83, bottom=0.675)
            match = {"318": 0.99, "316": 0.12}
        return {
            "visible": 0.98,
            "matches": match[state["candidate"]],
            "plate": BoxAnswer(edges, confidence=0.91, provenance=Provenance.synthetic()),
        }

    trial = Trial(backend, script)
    questions = {
        "visible": Noul(instructions="Is a complete yellow number plate visible in photo?"),
        "matches": Noul(
            instructions="Do all digits on the yellow plate in photo match candidate exactly?"
        ),
        "plate": Box(
            instructions="Locate the entire yellow plate in photo, including both screws."
        ),
    }
    drawer = draw_drawer()
    full = trial.decide(
        {"candidate": candidate, "photo": "<drawer>"},
        questions,
        assets={"<drawer>": picture(drawer)},
        describe={
            "<drawer>": f"bounds (0, 0, {drawer.width}, {drawer.height}) of the {drawer.width} x "
            f"{drawer.height} photo, unscaled; column u of this image is column u of the photo"
        },
    )
    if full["visible"].noul < 0.8:
        return trial.finish("Review plate visibility", candidate=candidate)

    crop, transform = close_up(full["plate"], drawer)
    # The close-up is cut from these photo pixels, then centred on padding to the API's size.
    window = crop_bounds(full["plate"], *drawer.size, expand=0.25)
    pad_x = (crop.width - (window[2] - window[0])) // 2
    pad_y = (crop.height - (window[3] - window[1])) // 2
    detail = trial.decide(
        {"candidate": candidate, "photo": "<crop>"},
        questions,
        assets={"<crop>": picture(crop)},
        describe={
            "<crop>": f"bounds {window} (left, top, right, bottom) of the {drawer.width} x "
            f"{drawer.height} photo, cut out and centred on padding to {crop.width} x "
            f"{crop.height}; crop pixel (u, v) is photo pixel ({window[0]} + u - {pad_x}, "
            f"{window[1]} + v - {pad_y}), where it is not padding"
        },
    )
    pixels, overlap = None, None
    located = _confident(full["plate"]) and _confident(detail["plate"])
    if detail["visible"].noul >= 0.8 and located and _share(full["plate"].box) <= MAX_PLATE_SHARE:
        pixels, overlap = verify_location(transform, full["plate"], detail["plate"])
    matches = [full["matches"].noul, detail["matches"].noul]
    if overlap is None or overlap < 0.75 or (pixels is not None and plate_too_small(pixels)):
        outcome = "Review plate location"
    elif min(matches) < 0.8:
        outcome = "Review OCR candidate"
    else:
        outcome = "Accept OCR candidate"
    return trial.finish(
        outcome,
        candidate=candidate,
        matches=matches,
        drawer_box=dict(full["plate"].box),
        crop_size=list(crop.size),
        mapped_pixels=pixels,
        overlap=round(overlap, 4) if overlap is not None else None,
    )


def _outline(axis, box: Mapping[str, float], size: tuple[int, int], color: str) -> None:
    import matplotlib.pyplot as plt

    width, height = size
    axis.add_patch(
        plt.Rectangle(
            (box["left"] * width, box["top"] * height),
            (box["right"] - box["left"]) * width,
            (box["bottom"] - box["top"]) * height,
            fill=False,
            edgecolor=color,
            lw=2,
        )
    )


def plate_figure(drawer: Image.Image, plate: Mapping[str, float]):
    """The full drawer above its padded close-up, with the plate outlined in each view."""
    import matplotlib.pyplot as plt

    crop, transform = close_up(plate, drawer)
    figure, axes = plt.subplots(2, 1, figsize=(4.5, 6.2), layout="constrained")
    axes[0].imshow(drawer)
    _outline(axes[0], plate, drawer.size, "#ff3ea5")
    axes[0].set_title("Full drawer, plate outlined", fontsize=10, loc="left")
    axes[1].imshow(crop)
    _outline(axes[1], transform.to_derived(plate), crop.size, "#ff3ea5")
    axes[1].set_title(
        f"Padded close-up, {crop.size[0]} by {crop.size[1]} pixels.\n"
        "The grey bands are padding, not part of the photo.",
        fontsize=10,
        loc="left",
    )
    for axis in axes:
        axis.axis("off")
    return figure


def edge_figure(drawer: Image.Image, plate: Mapping[str, float], top: float):
    """The padded close-up with a dashed line at a proposed top edge, and the plate's own top edge.

    The two lines are named in a legend, not on the picture, so no label covers a line.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    crop, transform = close_up(plate, drawer)
    plate_top = transform.to_derived(plate)["top"]
    figure, axis = plt.subplots(figsize=(4.5, 3.8), layout="constrained")
    axis.imshow(crop)
    axis.axhline(plate_top * crop.size[1], color="#ffdc78", lw=2, zorder=2)
    axis.axhline(top * crop.size[1], color="#b00020", ls="--", lw=2, zorder=3)
    handles = [
        Line2D([], [], color="#b00020", ls="--", lw=2, label=f"edited top {top:g}"),
        Line2D([], [], color="#ffdc78", lw=2, label="plate's own top edge"),
    ]
    axis.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=9
    )
    axis.set_title("Padded close-up: grey bands are padding", fontsize=10, loc="left")
    axis.axis("off")
    return figure
