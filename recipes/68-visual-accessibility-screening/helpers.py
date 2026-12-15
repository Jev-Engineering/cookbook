"""Python's half of recipe 68: the concerns, the request Jev sees, the questions and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the concerns, the gold labels, the questions and the rules come
from one place.

The pattern this file shows (independent ``Noul`` propositions about one screenshot, and a list
of candidates that only Python composes):

* Python owns the four concerns. ``CONCERNS`` is a fixed tuple, and every gold label is read from
  what the generator drew (``CHANGES`` and ``HELP_STYLES``), never typed beside the example.
* Low contrast is measured in Python, never asked as a number. ``contrast_ratio`` computes the
  WCAG 2 contrast ratio of the help text from the generator's own colours, and that ratio sets
  the gold label only: no question carries a colour value or a ratio, and no output reports one
  as a conformance result. Jev is asked whether text *appears* hard to read.
* ``build_request`` puts the screenshot in the state once, as an image reference, so a request
  carries one image copy.
* ``build_questions`` asks one ``Noul`` per concern. None needs another's answer to be built, so
  all four go in one request.
* ``choose_thresholds`` and ``choose_gate`` freeze the settings on ``validation``; ``screen``
  composes the four answers into a list of candidates for further accessibility testing, and
  ``queue_reviews`` is the one simulated side effect. These rules hold whatever the model answers.

Nothing here decides whether a screen conforms to an accessibility standard. A flag is a
candidate for a person to test; a screen with no flag has not been shown to be accessible.

No ``from __future__ import annotations`` here: ``load_helpers`` removes this module from
``sys.modules``, so ``typing.get_type_hints`` cannot resolve postponed annotations on a dataclass.
"""

import io
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Noul
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold, select_threshold
from jev_cookbook.simulation import ReviewQueue, Routed, fill_review_queue
from jev_cookbook.vision import image_asset, image_reference, resolve_asset_path

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

# The four concerns, in a fixed order. Each is one Noul proposition.
CLIPPING, LOW_CONTRAST, CROWDING, OVERLAP = "clipping", "low_contrast", "crowding", "overlap"
CONCERNS = (CLIPPING, LOW_CONTRAST, CROWDING, OVERLAP)

# The three outcomes; ``review`` is the review outcome. ``flagged`` names the candidates for
# further accessibility testing; ``not_flagged`` means no concern was read with confidence, which
# is not an accessibility result.
FLAGGED, NOT_FLAGGED, REVIEW = "flagged", "not_flagged", "review"

# The parts of the invented screen a change can touch. Two changes in one screenshot never touch
# the same part, so each part shows at most one change.
REGIONS = ("title", "field0", "field1", "field2", "chips", "help", "buttons")

# What each named geometric change does to the screen, which concern it makes true, and which
# part it touches. The generator in build_fixtures.py draws these by name, and the gold label is
# read from this table. A change whose concern is None is a benign look-alike: it alters pixels
# and can look like a concern, but it is none.
CHANGES: dict[str, tuple[str | None, str]] = {
    "title_clipped": (CLIPPING, "title"),  # a longer title runs past its box and is cut mid-letter
    "value_clipped": (CLIPPING, "field2"),  # the third field's value is cut at the field's edge
    "title_ellipsis": (None, "title"),  # a longer title shortened with "..." inside its box
    "chips_crowded": (CROWDING, "chips"),  # the filter chips are drawn with no gap, edges touching
    "buttons_crowded": (CROWDING, "buttons"),  # the three buttons are drawn edge to edge
    "chips_compact": (None, "chips"),  # the chips sit closer together, with a clear 6 pixel gap
    "tooltip_over_field": (OVERLAP, "field0"),  # a tooltip covers the first field's value
    "badge_over_value": (OVERLAP, "field1"),  # a NEW badge covers part of the second field's value
    "badge_beside_field": (None, "field1"),  # the NEW badge sits beside the field, covering nothing
}

# The help paragraph's text colour and the colour behind it, by named style (PALETTE names in
# jev_cookbook.synthetic_images). Every style touches the "help" part. Whether a style is a
# low-contrast concern is not typed here: ``gold_low_contrast`` computes it from these colours.
DEFAULT_HELP = ("dark", "white")
HELP_STYLES: dict[str, tuple[str, str]] = {
    "help_muted": ("mid", "white"),  # mid grey text on the white window
    "help_faint": ("grey", "white"),  # pale grey text on the white window
    "help_tinted": ("dark", "light"),  # look-alike: dark text on a pale grey panel
    "help_on_accent": ("white", "blue"),  # look-alike: white text on a blue panel
}

# The WCAG 2 contrast ratio below which normal-size text counts as low contrast for the gold
# label (success criterion 1.4.3, level AA). It sets the gold label of the drawn screenshots and
# nothing else: no question carries it and no output reports a ratio as a conformance result.
AA_MINIMUM = 4.5


def _channel(value: int) -> float:
    """One sRGB channel (0 to 255) as linear light, as the WCAG 2 relative luminance defines it."""
    c = value / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(colour: str | tuple[int, int, int]) -> float:
    """The WCAG 2 relative luminance of a PALETTE name or an RGB triple, from 0 to 1."""
    r, g, b = si.PALETTE[colour] if isinstance(colour, str) else colour
    return 0.2126 * _channel(r) + 0.7152 * _channel(g) + 0.0722 * _channel(b)


def contrast_ratio(first: Any, second: Any) -> float:
    """The WCAG 2 contrast ratio of two colours, from 1 (the same) to 21 (black and white)."""
    a, b = sorted((relative_luminance(first), relative_luminance(second)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def help_colours(changes: Iterable[str]) -> tuple[str, str]:
    """The help paragraph's text and background colours for a screenshot drawn with ``changes``."""
    styles = [name for name in changes if name in HELP_STYLES]
    if len(styles) > 1:
        raise ValueError("two changes touch help")
    return HELP_STYLES[styles[0]] if styles else DEFAULT_HELP


def gold_low_contrast(changes: Iterable[str]) -> bool:
    """Whether the help text is low contrast, from the ratio of the colours it is drawn in."""
    return contrast_ratio(*help_colours(changes)) < AA_MINIMUM


def gold_label(changes: Iterable[str]) -> dict[str, bool]:
    """The gold label of a screenshot drawn with ``changes``: one boolean per concern.

    The geometric concerns are read from ``CHANGES`` and low contrast from the help text's
    computed contrast ratio. An unlisted change raises, and so do two changes that touch one part
    of the screen: a drawing nobody has labelled must not receive a default label.
    """
    changes = list(changes)
    label = dict.fromkeys(CONCERNS, False)
    touched: set[str] = set()
    for name in changes:
        if name in HELP_STYLES:
            region, concern = "help", None
        elif name in CHANGES:
            concern, region = CHANGES[name]
        else:
            raise ValueError(f"{name!r} is not one of {sorted({**CHANGES, **HELP_STYLES})}")
        if region in touched:
            raise ValueError(f"two changes touch {region}")
        touched.add(region)
        if concern is not None:
            label[concern] = True
    label[LOW_CONTRAST] = gold_low_contrast(changes)
    return label


def gold_flags(label: Mapping[str, bool]) -> tuple[str, ...]:
    """The concerns that are true in a gold label, in ``CONCERNS`` order."""
    return tuple(c for c in CONCERNS if label[c])


def gold_outcome(label: Mapping[str, bool]) -> str:
    """``flagged`` when the gold label has any concern, else ``not_flagged``."""
    return FLAGGED if gold_flags(label) else NOT_FLAGGED


def truth_combination(label: Mapping[str, bool]) -> tuple[bool, ...]:
    """The gold truth value of every proposition, in ``CONCERNS`` order."""
    return tuple(bool(label[c]) for c in CONCERNS)


def decisive_concerns(label: Mapping[str, bool]) -> list[str]:
    """The concerns whose gold tag alone changes the gold outcome of this label.

    A true tag is decisive when setting it false turns ``flagged`` into ``not_flagged``: no other
    concern on the screen would still send it for further testing.
    """
    decisive = []
    for concern in CONCERNS:
        if label[concern]:
            rest = {c: (label[c] and c != concern) for c in CONCERNS}
            if gold_outcome(rest) != gold_outcome(label):
                decisive.append(concern)
    return decisive


def build_request(fields: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one screenshot: what Jev sees and the image that goes with it.

    ``fields`` names the screenshot by a path relative to the recipe and also carries the capture
    identifier. Python keeps the identifier; the state holds only the screenshot's reference,
    once. Which changes were drawn, the gold label and any contrast ratio stay in the fixture
    generator and in Python.
    """
    asset = image_asset(fields["screenshot"], root=ROOT)
    reference = image_reference(asset)
    return {"screenshot": reference}, {reference: asset}


# Shared by every question: what the image is, and which styles are not a problem. The four
# statements after it are each worded so that a high probability of yes means the concern is
# there.
CONTEXT = (
    "The `screenshot` image is a screenshot of one screen of an app. This check looks only at "
    "what is visible. Text that ends in three dots inside its box has been shortened on purpose; "
    "light text on a strong, dark coloured panel and dark text on a pale tinted panel are styles; "
    "controls that sit close together with a clear gap between them are compact; and an element "
    "that sits beside another without covering it is placed. None of these is a problem here."
)
STATEMENTS = {
    CLIPPING: (
        "Some text on the screen appears cut off at the edge of the box or area that holds it, "
        "so part of a letter or a word is missing."
    ),
    LOW_CONTRAST: (
        "Some text on the screen appears hard to read because its colour is too close to the "
        "colour behind it."
    ),
    CROWDING: (
        "Some neighbouring controls on the screen are packed so tightly that their edges touch, "
        "so it is hard to see where one control ends and the next begins."
    ),
    OVERLAP: "One element on the screen is drawn on top of another element and covers part of it.",
}


def build_questions() -> dict[str, Noul]:
    """The four questions asked about every screenshot: one Noul per concern.

    None needs another's answer to be built, so all four share one request. No question carries
    a colour value, a contrast ratio or a count.
    """
    return {c: Noul(instructions=f"{CONTEXT} {STATEMENTS[c]}") for c in CONCERNS}


def confidence_of(noul: float) -> float:
    """A Noul answer's derived confidence, ``|2p - 1|``, through the shared helper."""
    return noul_confidence([noul])[0]


def choose_thresholds(
    results: Iterable[Mapping[str, Any]], golds: Iterable[Mapping[str, bool]]
) -> dict[str, float]:
    """One business threshold per concern, chosen on validation by F1 and then frozen."""
    results, golds = list(results), list(golds)
    return {
        c: select_threshold([g[c] for g in golds], [r[c].noul for r in results], objective="f1")
        for c in CONCERNS
    }


def choose_gate(
    results: Iterable[Mapping[str, Any]],
    golds: Iterable[Mapping[str, bool]],
    thresholds: Mapping[str, float],
    *,
    target_accuracy: float,
) -> tuple[float | None, int]:
    """Freeze the shared confidence gate on validation, and count the answers it was chosen from.

    The pool is every (screenshot, concern) answer: whether the answer lands on the right side of
    its frozen business threshold, and its derived confidence. ``None`` means no gate reaches
    ``target_accuracy``, and every screenshot then goes to review.
    """
    right, confidence = [], []
    for result, gold in zip(results, golds, strict=True):
        for c in CONCERNS:
            value = result[c].noul
            right.append((value >= thresholds[c]) == bool(gold[c]))
            confidence.append(confidence_of(value))
    if not right:
        return None, 0
    try:
        gate = select_confidence_threshold(right, confidence, target_accuracy=target_accuracy)
    except ValueError as error:
        if str(error) != f"no threshold reaches accuracy {target_accuracy}":
            raise
        return None, len(right)
    return gate, len(right)


@dataclass(frozen=True)
class Policy:
    """The settings frozen on validation: a business threshold per concern and the gate."""

    thresholds: Mapping[str, float]
    gate: float | None


@dataclass(frozen=True)
class Reading:
    """What Python read from one concern's answer."""

    concern: str
    noul: float
    detected: bool
    confidence: float
    confident: bool


@dataclass(frozen=True)
class Screening:
    """What Python decided for one screenshot: ``flagged``, ``not_flagged`` or ``review``.

    ``flags`` lists the concerns read as true, the candidates for further accessibility testing,
    and is kept for a review too, so a person sees what the answers said. ``readings`` holds all
    four concerns.
    """

    capture: str
    kind: str
    flags: tuple[str, ...]
    reason: str
    readings: tuple[Reading, ...]
    result: Any = field(default=None, repr=False, compare=False)


def screen(capture: str, result: Mapping[str, Any], policy: Policy) -> Screening:
    """Compose the four answers about one screenshot into a list of candidates.

    A concern is read as true when its ``noul`` is at least its frozen business threshold, and it
    is trusted when its derived confidence ``|2p - 1|`` is at least the gate. The gate guards both
    sides: the list is delivered only when all four concerns are trusted, whether each is read as
    true or false, because a tester plans from the whole list and an unsure "no" would quietly
    drop a candidate. Then any concern makes the screen ``flagged``, naming every concern, and
    none makes it ``not_flagged``. A concern that is not trusted sends the screenshot to review.
    A NaN fails every comparison, so it is never trusted.
    """
    if policy.gate is not None and not 0.0 <= policy.gate <= 1.0:
        raise ValueError(f"the gate must be between 0 and 1, got {policy.gate!r}")
    for c in CONCERNS:
        if not 0.0 <= policy.thresholds[c] <= 1.0:
            raise ValueError(f"the {c} threshold must be between 0 and 1")
    readings = []
    for c in CONCERNS:
        value = result[c].noul
        confidence = confidence_of(value)
        confident = policy.gate is not None and confidence >= policy.gate
        readings.append(Reading(c, value, value >= policy.thresholds[c], confidence, confident))
    readings = tuple(readings)
    flags = tuple(r.concern for r in readings if r.detected)
    if policy.gate is None:
        return Screening(capture, REVIEW, flags, "no validated threshold", readings, result)
    if not all(r.confident for r in readings):
        reason = "confidence below the threshold"
        return Screening(capture, REVIEW, flags, reason, readings, result)
    if flags:
        reason = "candidates for further accessibility testing"
        return Screening(capture, FLAGGED, flags, reason, readings, result)
    reason = "every concern confidently false"
    return Screening(capture, NOT_FLAGGED, flags, reason, readings, result)


def screening_is_right(screening: Screening, label: Mapping[str, bool]) -> bool:
    """A delivered list is right when it names exactly the gold concerns (none if not flagged)."""
    return screening.flags == gold_flags(label)


def queue_reviews(queue: ReviewQueue, screenings: Iterable[Screening]) -> Routed:
    """Submit every screening that is a review to ``queue`` with its reason; nothing else happens.

    A flagged or not-flagged screen writes nothing: no ticket, no message and no change to any
    system. The queued item keeps the capture identifier and each concern's probability of yes,
    so a person sees what the answers said.
    """
    return fill_review_queue(
        queue,
        screenings,
        needs_review=lambda s: s.kind == REVIEW,
        item=lambda s: {
            "capture": s.capture,
            "noul": {r.concern: round(r.noul, 2) for r in s.readings},
        },
        reason=lambda s: s.reason,
        answer=lambda s: s.result,
        key=lambda s: s.capture,
    )


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def contact_sheet(rows: Iterable[tuple[str, str]], *, width: int = 300, columns: int = 2) -> bytes:
    """PNG bytes of screenshots side by side, each with its caption above.

    ``rows`` are ``(caption, screenshot path)``. The sheet is only for looking at in the
    notebook; nothing sent to Jev comes from it.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("a contact sheet needs at least one screenshot")
    height = width * 3 // 4
    lines = (len(rows) + columns - 1) // columns
    sheet = si.Canvas(columns * (width + 12) + 12, max(280, lines * (height + 24) + 8), "paper")
    for index, (caption, path) in enumerate(rows):
        line, column = divmod(index, columns)
        top = line * (height + 24) + 4
        left = column * (width + 12) + 6
        sheet.text(left, top, caption, "ink", 1)
        picture = open_image(path)
        picture.thumbnail((width - 4, height))
        sheet.image.paste(picture, (left, top + 14))
    buffer = io.BytesIO()
    sheet.image.save(buffer, format="PNG")
    return buffer.getvalue()
