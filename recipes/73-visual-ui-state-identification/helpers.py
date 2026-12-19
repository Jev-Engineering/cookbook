"""Python's half of recipe 73: the states, the crops, the request Jev sees, the question and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the state legend, the drawing and cropping code, the question and
the rules come from one place.

The pattern this file shows (one visual example per option, inside fixed ``Choice`` criteria):

* Python owns the state legend. ``STYLES`` says how each state is drawn, and ``STATES`` is the
  fixed option list Jev chooses from, with ``unknown`` added for a component whose state is none
  of them.
* ``draw_scene`` draws a small invented settings panel with one button in it, ``crop_component``
  cuts the button out with the margin the example asks for, and ``prepare_crop`` scales the crop
  up to the image limits the API accepts. ``render_crop`` does all three, and it is the generator
  every committed picture names in ``assets-manifest.json``.
* ``build_questions`` puts each listed state's example image into that option's criteria with
  ``image_reference``, so the examples are part of the question, not of the request's state.
* ``build_request`` puts the cropped component in the state once and returns every asset the
  request needs: the crop and all the examples. Every place an image appears adds a copy of it to
  the request (docs/vision.md), so the criteria's examples repeat on every call.
* ``gold_label`` and ``decide_state`` are rules that hold whatever the model answers.

No ``from __future__ import annotations`` here: ``load_helpers`` removes this module from
``sys.modules``, so ``typing.get_type_hints`` cannot resolve postponed annotations on a dataclass.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Choice, ChoiceAnswer
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.simulation import ReviewQueue, Routed, fill_review_queue
from jev_cookbook.vision import (
    IMAGE_LIMITS,
    image_asset,
    image_reference,
    prepare_image,
    resolve_asset_path,
)

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

UNKNOWN = "unknown"
ANSWERED, REVIEW = "answered", "review"  # what decide_state returns

# The states this use case names, in the order the question lists them. Python owns the list.
STATES = ("selected", "disabled", "active", "hovered", "error")
OPTIONS = STATES + (UNKNOWN,)

# How each state is drawn: fill, border colour, border width, label colour and the mark beside the
# label. The first five are the listed states; the last three are states the legend does not
# list, so a component drawn in one of them has the gold label ``unknown``. ``hovered`` and
# ``active`` differ only in fill and border, and ``focused`` adds a ring that is easy to read as an
# active border: those are the look-alikes this recipe is about.
STYLES = {
    "selected": {"fill": "blue", "border": "blue", "width": 2, "ink": "white", "mark": "check"},
    "disabled": {"fill": "light", "border": "grey", "width": 2, "ink": "mid", "mark": None},
    "active": {
        "fill": si.mix("white", "blue", 45),
        "border": "navy",
        "width": 4,
        "ink": "ink",
        "mark": None,
    },
    "hovered": {
        "fill": si.mix("white", "blue", 15),
        "border": "blue",
        "width": 2,
        "ink": "ink",
        "mark": None,
    },
    "error": {"fill": "white", "border": "red", "width": 3, "ink": "red", "mark": "alert"},
    "default": {"fill": "white", "border": "mid", "width": 2, "ink": "ink", "mark": None},
    "loading": {"fill": "white", "border": "mid", "width": 2, "ink": "mid", "mark": "spinner"},
    "focused": {"fill": "white", "border": "mid", "width": 2, "ink": "ink", "mark": "ring"},
}
UNLISTED = tuple(state for state in STYLES if state not in STATES)

# How much of the panel around the button each crop keeps, in pixels of the drawn scene.
#   reference  the examples in the criteria: a plain panel, a 14 pixel margin
#   plain      the same plain panel and margin, a different label, width and position
#   tight      no margin: the crop is the button's own rectangle, the least context there is
#   panel      a tinted panel with a neighbouring default button that reaches into a wide margin
MARGINS = {"reference": 14, "plain": 14, "tight": 0, "panel": 30}
SCENE = (420, 280)  # the drawn panel, before any crop
HEIGHT = 48  # every button's height, in pixels of the scene
REFERENCE_LABEL, REFERENCE_WIDTH = "BUTTON", 180


def gold_label(drawn_state: str) -> str:
    """The right option for a crop, derived from the state that was drawn.

    A listed state is its own label. A state the legend does not list (``default``, ``loading``,
    ``focused``) is ``unknown``: none of the options describes it.
    """
    if drawn_state not in STYLES:
        raise ValueError(f"{drawn_state!r} is not a drawn state: {sorted(STYLES)}")
    return drawn_state if drawn_state in STATES else UNKNOWN


def example_path(state: str) -> str:
    """Where the example image of a listed state is saved, relative to the recipe."""
    if state not in STATES:
        raise ValueError(f"{state!r} has no example image: only {STATES} do")
    return f"assets/example-{state}.png"


def _button(canvas: si.Canvas, x: int, y: int, width: int, label: str, state: str) -> None:
    style = STYLES[state]
    canvas.rect(x, y, width, HEIGHT, style["fill"])
    for inset in range(style["width"]):
        canvas.rect(
            x + inset, y + inset, width - 2 * inset, HEIGHT - 2 * inset, outline=style["border"]
        )
    mark = style["mark"]
    if mark == "ring":
        # A focus ring: a second, separate outline 5 to 6 pixels outside the button.
        for inset in range(2):
            canvas.rect(
                x - 6 + inset,
                y - 6 + inset,
                width + 12 - 2 * inset,
                HEIGHT + 12 - 2 * inset,
                outline="navy",
            )
    text_left = x + (width - si.text_width(label, 2)) // 2
    middle = y + HEIGHT // 2
    if mark == "check":
        canvas.line(x + 14, middle, x + 20, middle + 7, "white", 3)
        canvas.line(x + 20, middle + 7, x + 32, middle - 8, "white", 3)
        text_left = max(text_left, x + 40)
    elif mark == "alert":
        canvas.ellipse(x + width - 32, middle - 10, 20, 20, "red")
        canvas.rect(x + width - 23, middle - 6, 3, 8, "white")
        canvas.rect(x + width - 23, middle + 4, 3, 3, "white")
        text_left = min(text_left, x + width - 40 - si.text_width(label, 2))
    elif mark == "spinner":
        canvas.spinner(x + 24, middle, 11, phase=3, colour="mid", track="light")
        text_left = max(text_left, x + 44)
    canvas.text(text_left, middle - si.GLYPH_HEIGHT, label, style["ink"], 2)


def button_box(width: int, dx: int, dy: int) -> tuple[int, int, int, int]:
    """``(left, top, right, bottom)`` of the button in the scene, in pixels."""
    left, top = 60 + dx, 116 + dy
    return left, top, left + width, top + HEIGHT


def draw_scene(
    *, state: str, label: str, width: int, condition: str, dx: int, dy: int, seed: int
) -> si.Canvas:
    """An invented settings panel with one button drawn in ``state``; returns the canvas.

    ``condition`` sets the panel: ``panel`` tints it and draws a neighbouring button in the
    default state just right of the one that is cropped; every other condition is a plain panel.
    Every length is an integer, so the pixels are the same on every Python.
    """
    if state not in STYLES:
        raise ValueError(f"unknown state {state!r}")
    if condition not in MARGINS:
        raise ValueError(f"unknown condition {condition!r}")
    if not 120 <= width <= 240:
        raise ValueError(f"width must be 120 to 240 pixels, got {width}")
    if not (-20 <= dx <= 20 and -20 <= dy <= 20):
        raise ValueError(f"the shift must be at most 20 pixels each way, got {(dx, dy)}")
    if si.text_width(label, 2) > width - 90:
        raise ValueError(f"the label {label!r} does not fit a {width} pixel button with its mark")
    panel = si.mix("light", "teal", 12) if condition == "panel" else "paper"
    canvas = si.Canvas(*SCENE, panel, seed=seed)
    left, top, right, _bottom = button_box(width, dx, dy)
    canvas.text(left, top - 34, "SETTINGS", "dark", 2)
    if condition == "panel":
        _button(canvas, right + 16, top, 120, "LATER", "default")
    _button(canvas, left, top, width, label, state)
    return canvas


def crop_component(scene: Image.Image, width: int, dx: int, dy: int, margin: int) -> Image.Image:
    """The button's rectangle in ``scene`` plus ``margin`` pixels on each side, clipped to it."""
    left, top, right, bottom = button_box(width, dx, dy)
    scene_w, scene_h = scene.size
    return scene.crop(
        (
            max(0, left - margin),
            max(0, top - margin),
            min(scene_w, right + margin),
            min(scene_h, bottom + margin),
        )
    )


def prepare_crop(crop: Image.Image) -> Image.Image:
    """Scale a crop up so both sides are inside the API's limits; nothing is cut off.

    A cropped button is far smaller than the 280 pixel minimum on its short side. The recipe's one
    choice, made once and kept for every image, is ``upscale=True``: the crop is enlarged until
    its short side is 280 (not past 1568 on its long side), so the button fills the picture
    instead of sitting in a mostly grey pad. Which of the two works better with Jev has not been
    measured. The result is checked against ``IMAGE_LIMITS`` before it is returned.
    """
    prepared, _transform = prepare_image(crop, upscale=True)
    width, height = prepared.size
    if not (
        IMAGE_LIMITS["min_side"] <= min(width, height)
        and max(width, height) <= IMAGE_LIMITS["max_side"]
        and IMAGE_LIMITS["min_area"] <= width * height <= IMAGE_LIMITS["max_area"]
    ):
        raise ValueError(f"a prepared crop of {width}x{height} is outside the image limits")
    return prepared


def prepared_size(crop_size: tuple[int, int]) -> tuple[int, int]:
    """The size ``prepare_crop`` gives a crop of ``crop_size``, computed on a blank image."""
    width, height = crop_size
    return prepare_crop(Image.new("RGB", (width, height), "white")).size


@dataclass(frozen=True)
class Crop:
    """A prepared crop and how it was made: what is saved, sent and listed in the manifest."""

    image: Image.Image = field(repr=False, compare=False)
    parameters: dict[str, Any]
    crop_size: tuple[int, int]

    def png(self) -> bytes:
        return si.encode_png(self.image)

    def write(self, recipe_dir: Any, path: str, *, overwrite: bool = False) -> str:
        return si.write_asset(self.image, recipe_dir, path, overwrite=overwrite)

    def manifest_entry(self, recipe_dir: Any, path: str, description: str) -> dict[str, Any]:
        return si.manifest_entry(
            recipe_dir, path, "helpers.py:render_crop", self.parameters, description
        )


def render_crop(
    *, state: str, label: str, width: int, condition: str, dx: int = 0, dy: int = 0, seed: int = 0
) -> Crop:
    """Draw the scene, crop the button with its condition's margin and prepare the crop."""
    scene = draw_scene(
        state=state, label=label, width=width, condition=condition, dx=dx, dy=dy, seed=seed
    )
    crop = crop_component(scene.image, width, dx, dy, MARGINS[condition])
    parameters = {
        "state": state,
        "label": label,
        "width": width,
        "condition": condition,
        "dx": dx,
        "dy": dy,
        "seed": seed,
    }
    return Crop(prepare_crop(crop), parameters, crop.size)


def render_example(state: str) -> Crop:
    """The example image of a listed state: the reference button on a plain panel."""
    if state not in STATES:
        raise ValueError(f"{state!r} has no example image: only {STATES} do")
    return render_crop(
        state=state, label=REFERENCE_LABEL, width=REFERENCE_WIDTH, condition="reference"
    )


def example_assets() -> dict[str, tuple[str, dict[str, Any]]]:
    """``{state: (reference, asset)}`` for every listed state, in option order.

    The five files are read and validated on every call, so the result always follows the files
    on disk and every call returns fresh dictionaries.
    """
    found = {}
    for state in STATES:
        asset = image_asset(example_path(state), root=ROOT)
        found[state] = (image_reference(asset), asset)
    if len({reference for reference, _ in found.values()}) != len(found):
        raise ValueError("two states share one example image, which cannot tell them apart")
    return found


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one example: what Jev sees and every image that goes with it.

    ``fields`` names the prepared crop by a path relative to the recipe and also carries the
    component identifier, the crop condition and the crop's size before it was prepared. Python
    keeps those; the state holds only the crop's reference, once. The assets hold the crop and
    every example the question's criteria use, because a reference with no asset would be plain
    text.
    """
    asset = image_asset(fields["image"], root=ROOT)
    reference = image_reference(asset)
    assets = {ref: found for ref, found in example_assets().values()}
    assets[reference] = asset
    return {"component": reference}, assets


# The visual cue each listed state's criteria name beside its example image.
CUES = {
    "selected": "a solid blue fill, white label text and a white check mark before the label",
    "disabled": "a pale grey fill, a grey border and faded grey label text",
    "active": (
        "a medium blue fill and a thick dark navy border drawn on the button's own edge "
        "(the pressed look)"
    ),
    "hovered": "a very pale blue tint and a thin blue border (the pointer-over look)",
    "error": "a white fill, a red border, red label text and a red alert dot after the label",
}


def build_questions() -> dict[str, Any]:
    """The one question asked about every example: which state is the cropped component in?

    Each listed state's criteria hold its example image and the visual cue that marks it; the
    ``unknown`` option is words only. The same ``Choice`` is asked of every example, so the
    examples sit in the criteria and not in the state.
    """
    criteria: dict[str, Any] = {}
    for state, (reference, _asset) in example_assets().items():
        criteria[state] = (
            f"The {state} state. Its example image is {reference}. The component is in this "
            f"state when it shows the same cue as the example: {CUES[state]}."
        )
    criteria[UNKNOWN] = (
        "The component matches none of the examples above: it shows a cue no example has (a "
        "spinner, or a separate ring drawn around the button), or the plain look of a button in "
        "none of these states (a white fill with a thin grey border)."
    )
    return {
        "state": Choice(
            instructions=(
                "Which state is the button in the `component` image in? Each state option's "
                "criteria hold an example of a button in that state, cropped from a plain panel. "
                "Compare the state's cues, not the button: the component can have another "
                "label, another width, another panel behind it, more or less of the panel "
                "around it, or part of a neighbouring control at its edge, and none of that "
                "changes its state. Judge only the button that fills most of the image."
            ),
            criteria=criteria,
        )
    }


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def contact_sheet(items: Iterable[tuple[str, str]], *, cell: tuple[int, int] = (240, 110)) -> bytes:
    """PNG bytes of a grid of small pictures, three to a row, each with its label above it.

    ``items`` are ``(label, path)`` pairs, the path relative to the recipe. The sheet is only for
    looking at in the notebook; nothing sent to Jev comes from it.
    """
    pairs = list(items)
    if not pairs:
        raise ValueError("a contact sheet needs at least one picture")
    columns = min(3, len(pairs))
    rows = (len(pairs) + columns - 1) // columns
    width = max(280, cell[0] * columns)
    height = max(280, (cell[1] + 24) * rows)
    sheet = si.Canvas(width, height, "paper")
    for index, (label, path) in enumerate(pairs):
        left = (index % columns) * cell[0]
        top = (index // columns) * (cell[1] + 24)
        thumbnail = open_image(path)
        thumbnail.thumbnail((cell[0] - 8, cell[1]))
        sheet.image.paste(thumbnail, (left + 4, top + 22))
        sheet.text(left + 6, top + 6, label, "ink", 1)
    return sheet.png()


@dataclass(frozen=True)
class Outcome:
    """What Python decided for one example: an answer or a review, with the reason.

    ``choice`` is what Jev chose and is kept even when the example goes to review, so a review
    shows what triggered it. ``label`` is the delivered state, or ``None`` for a review.
    """

    component: str
    kind: str
    choice: str
    label: str | None
    reason: str
    answer: Any = field(default=None, repr=False, compare=False)


def choose_threshold(
    answers: Iterable[ChoiceAnswer], gold: Iterable[str], *, target_accuracy: float
) -> tuple[float | None, int]:
    """Freeze a validation cutoff and count its candidates. None means withhold all deliveries."""
    eligible = [
        (a.choice == g, a.confidence)
        for a, g in zip(answers, gold, strict=True)
        if a.choice != UNKNOWN
    ]
    if not eligible:
        return None, 0
    try:
        threshold = select_confidence_threshold(
            [right for right, _ in eligible],
            [confidence for _, confidence in eligible],
            target_accuracy=target_accuracy,
        )
    except ValueError as error:
        if str(error) != f"no threshold reaches accuracy {target_accuracy}":
            raise
        return None, len(eligible)
    return threshold, len(eligible)


def decide_state(component: str, answer: Any, threshold: float | None) -> Outcome:
    """Deliver a state only when Jev is confident; otherwise queue a review.

    ``unknown`` is a deferral ("ask a person"), so it is always a review, whatever its
    confidence. Every listed state is delivered when the answer's confidence is at least
    ``threshold`` and is a review below it. With no validated threshold, every listed state goes
    to review. The rule is code, so it holds whatever the model answers: an option that is not in
    the list raises instead of being delivered.
    """
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold!r}")
    if answer.choice not in OPTIONS:
        raise ValueError(f"{answer.choice!r} is not one of {OPTIONS}")
    if answer.choice == UNKNOWN:
        return Outcome(component, REVIEW, answer.choice, None, "the state is unknown", answer)
    if threshold is None:
        return Outcome(component, REVIEW, answer.choice, None, "no validated threshold", answer)
    # Written so that a NaN confidence (every comparison with it is False) is a review, not a delivery.
    if not answer.confidence >= threshold:
        return Outcome(
            component, REVIEW, answer.choice, None, "confidence below the threshold", answer
        )
    return Outcome(component, ANSWERED, answer.choice, answer.choice, "confident answer", answer)


def queue_reviews(queue: ReviewQueue, outcomes: Iterable[Outcome]) -> Routed:
    """Submit every outcome that is a review to ``queue`` with its reason; nothing else happens.

    A delivered state writes nothing: no log entry, no click and no change to the interface. The
    item keeps the component identifier and what Jev chose.
    """
    return fill_review_queue(
        queue,
        outcomes,
        needs_review=lambda o: o.kind == REVIEW,
        item=lambda o: {"component": o.component, "model_choice": o.choice},
        reason=lambda o: o.reason,
        answer=lambda o: o.answer,
        key=lambda o: o.component,
    )
