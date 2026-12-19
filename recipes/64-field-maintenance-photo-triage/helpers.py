"""Python's half of recipe 64: the options, the flags, the request Jev sees, the questions and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the gold labels, the questions and the rules come from one place.

The pattern this file shows (one ``Choice`` and independent ``Noul`` flags about one photograph):

* Python owns the option list and the flag list. ``OPTIONS`` is a fixed tuple whose last member
  is the fallback ``unknown``, and ``FLAGS`` names the three concerns, each one proposition.
  Every gold label is read from what the generator drew (``PANELS`` and ``MARKS``), never typed
  beside the example.
* ``build_request`` puts the photograph in the state once, as an image reference, so a request
  carries one image copy.
* ``build_questions`` asks the ``Choice`` about the operating condition and one ``Noul`` per
  flag. None of the four needs another's answer to be built, so all four go in one request.
* ``choose_flag_thresholds`` and ``choose_condition_gate`` freeze the settings on
  ``validation``; ``decide`` composes the answers into an outcome and ``queue_work`` is the one
  simulated side effect. These rules hold whatever the model answers.

No ``from __future__ import annotations`` here: ``load_helpers`` removes this module from
``sys.modules``, so ``typing.get_type_hints`` cannot resolve postponed annotations on a dataclass.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Choice, Noul
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold, select_threshold
from jev_cookbook.simulation import ReviewQueue, Routed, fill_review_queue
from jev_cookbook.vision import image_asset, image_reference, resolve_asset_path

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

# The operating conditions, then the fallback this use case names. The order is fixed and carries
# no meaning, so no position statistic is reported.
RUNNING, ALARM, POWERED_OFF, UNKNOWN = "running", "alarm", "powered_off", "unknown"
OPTIONS = (RUNNING, ALARM, POWERED_OFF, UNKNOWN)

# The three independent flags, in a fixed order. Each is one Noul proposition.
CORROSION, LEAK, CABLE = "corrosion", "leak", "disconnected_cable"
FLAGS = (CORROSION, LEAK, CABLE)

# The three outcomes of ``decide``. ``dispatch`` queues a work order for a technician with its
# evidence, ``clear`` needs nothing, and ``review`` asks a person to look at the photograph.
CLEAR, DISPATCH, REVIEW = "clear", "dispatch", "review"
OUTCOMES = (CLEAR, DISPATCH, REVIEW)

# What the status panel in each drawing shows. The generator in build_fixtures.py draws one of
# these by name, and the gold condition is read from this table. A covered panel or a photograph
# too dark to read is the fallback: the condition cannot be told from the picture, whatever the
# equipment is really doing (the dark photograph is drawn over a running panel).
PANELS = {
    "panel_running": RUNNING,  # PWR and RUN lamps lit, the display reads OK
    "panel_alarm": ALARM,  # PWR and ALARM lamps lit, the display reads a fault code
    "panel_off": POWERED_OFF,  # every lamp and the display dark
    "panel_covered": UNKNOWN,  # a board hangs over the status panel
    "photo_dark": UNKNOWN,  # a running panel, but the whole photograph is too dark to read
}

# What each mark drawn on the cabinet is. A mark whose flag is None is a benign look-alike: it
# changes the picture, but it is none of the three concerns, so every flag stays false for it.
MARKS: dict[str, str | None] = {
    "rust_patches": CORROSION,  # rust-coloured flaking patches on the lower front panel
    "drip_puddle": LEAK,  # drops falling from the pipe fitting into a wet puddle below it
    "cable_unplugged": CABLE,  # the cable's plug hangs by the pad and its port is empty
    "warning_label": None,  # benign: an amber printed HIGH VOLTAGE label on the door
    "dry_stain": None,  # benign: an old dry stain on the pad, away from the pipe
    "door_glare": None,  # benign: a reflection of the sky across the door
    "cable_loop": None,  # benign: the cable bends in a tight loop but is still plugged in
}


def gold_label(panel: str, marks: Iterable[str]) -> dict[str, Any]:
    """The gold label of a photograph drawn with ``panel`` and ``marks``, read from the tables.

    ``condition`` is the option the status panel calls for, and each flag is true exactly when a
    mark of that concern was drawn. An unlisted panel or mark, or a mark repeated, raises: a
    drawing nobody has labelled must not receive a default label. A dark photograph may carry no
    mark of a concern, because nothing on it could be seen.
    """
    if panel not in PANELS:
        raise ValueError(f"{panel!r} is not one of {sorted(PANELS)}")
    marks = list(marks)
    if len(set(marks)) != len(marks):
        raise ValueError(f"a mark is drawn twice in {marks}")
    label: dict[str, Any] = {"condition": PANELS[panel], **dict.fromkeys(FLAGS, False)}
    for mark in marks:
        if mark not in MARKS:
            raise ValueError(f"{mark!r} is not one of {sorted(MARKS)}")
        flag = MARKS[mark]
        if flag is None:
            continue
        if panel == "photo_dark":
            raise ValueError(f"{mark!r} cannot be seen on a photograph too dark to read")
        label[flag] = True
    return label


def gold_outcome(label: Mapping[str, Any]) -> str:
    """The outcome a gold label calls for.

    Any concern that is really there needs a technician (``dispatch``), whatever the condition.
    With none, an ``alarm`` or ``powered_off`` condition needs one too, a ``running`` one needs
    nothing (``clear``), and an ``unknown`` one needs a person to look (``review``), so any
    delivered outcome for it is wrong.
    """
    if any(label[flag] for flag in FLAGS):
        return DISPATCH
    condition = label["condition"]
    if condition == RUNNING:
        return CLEAR
    if condition == UNKNOWN:
        return REVIEW
    return DISPATCH


def truth_combination(label: Mapping[str, Any]) -> tuple[bool, ...]:
    """The gold truth value of every flag, in ``FLAGS`` order."""
    return tuple(bool(label[flag]) for flag in FLAGS)


def decisive_flags(label: Mapping[str, Any]) -> list[str]:
    """The flags whose gold tag alone changes the gold outcome of this label.

    A true flag is decisive when setting it false changes the outcome: it is the only concern in
    the photograph and the condition alone would not dispatch a technician.
    """
    return [
        flag
        for flag in FLAGS
        if label[flag] and gold_outcome({**label, flag: False}) != gold_outcome(label)
    ]


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one photograph: what Jev sees and the image that goes with it.

    ``fields`` names the photograph by a path relative to the recipe and also carries the visit
    identifier. Python keeps the identifier and attaches it to the outcome; the state holds only
    the image's reference, once, so the request carries one copy of one image. What was drawn,
    the gold label, is in no field: it stays in the fixture generator.
    """
    asset = image_asset(fields["image"], root=ROOT)
    reference = image_reference(asset)
    return {"photo": reference}, {reference: asset}


# Shared by every question: what the image is.
CONTEXT = (
    "The `photo` image is a photograph of one outdoor equipment cabinet, taken by a field "
    "technician during a routine maintenance visit."
)

# Each flag's statement, worded so that a high probability of yes means the concern the code acts
# on is there, with the look-alike that does not make it true.
STATEMENTS = {
    CORROSION: (
        "The cabinet shows visible corrosion: rust-coloured, flaking patches on its metal. A "
        "printed or painted label is not corrosion, whatever its colour."
    ),
    LEAK: (
        "Fluid is visibly leaking from the equipment: drops falling from a pipe or fitting, or a "
        "wet puddle spreading from beneath one. A dry stain with no fluid and no source above "
        "it, or light reflected on the cabinet, is not a leak."
    ),
    CABLE: (
        "A cable is visibly disconnected: its plug hangs free and the port it belongs in is "
        "empty. A cable that bends or loops but is still plugged into its port is not "
        "disconnected."
    ),
}


def build_questions() -> dict[str, Any]:
    """The four questions asked about every photograph: the condition and one Noul per flag.

    The ``Choice`` reads only the status panel, and its criteria are words only. Each ``Noul``
    is a statement about one concern, independent of the panel and of the other two, so a
    photograph can show any combination of them. None of the four needs another's answer to be
    built, so they share one request.
    """
    criteria = {
        RUNNING: (
            "The status panel can be read and shows the equipment working: the green PWR and RUN "
            "lamps are lit and the display reads OK."
        ),
        ALARM: (
            "The status panel can be read and reports a fault: the red ALM (alarm) lamp is lit and the "
            "display shows a fault code."
        ),
        POWERED_OFF: (
            "The status panel can be read and the equipment has no power: every lamp is unlit "
            "and the display is blank, while the rest of the photograph is lit well enough to "
            "see them."
        ),
        UNKNOWN: (
            "The status panel cannot be read: it is covered, outside the picture, or the "
            "photograph is too dark to tell which lamps are lit."
        ),
    }
    questions: dict[str, Any] = {
        "condition": Choice(
            instructions=(
                f"{CONTEXT} Which option describes the operating condition shown on the "
                "cabinet's status panel? Judge only the panel's lamps and display, not the "
                "cabinet's surfaces, pipes or cables."
            ),
            criteria=criteria,
        )
    }
    for flag in FLAGS:
        questions[flag] = Noul(instructions=f"{CONTEXT} {STATEMENTS[flag]}")
    return questions


def choose_flag_thresholds(
    results: Iterable[Mapping[str, Any]], golds: Iterable[Mapping[str, Any]]
) -> dict[str, float]:
    """One business threshold per flag, chosen on validation by F1 and then frozen.

    The concerns differ in how easy they are to see and in their look-alikes, so each gets its
    own threshold rather than one shared cut-off.
    """
    results, golds = list(results), list(golds)
    return {
        flag: select_threshold(
            [bool(g[flag]) for g in golds], [r[flag].noul for r in results], objective="f1"
        )
        for flag in FLAGS
    }


def choose_condition_gate(
    answers: Iterable[Any], conditions: Iterable[str], *, target_accuracy: float
) -> tuple[float | None, int]:
    """Freeze the condition's confidence gate on validation, and count its candidates.

    Only an answer that can be delivered sets the bar, so every ``unknown`` answer is left out:
    ``settle_condition`` always withholds it, whatever its confidence. ``None`` means no cutoff
    reaches ``target_accuracy``, and every condition is then withheld.
    """
    eligible = [
        (a.choice == g, a.confidence)
        for a, g in zip(answers, conditions, strict=True)
        if a.choice != UNKNOWN
    ]
    if not eligible:
        return None, 0
    try:
        gate = select_confidence_threshold(
            [right for right, _ in eligible],
            [confidence for _, confidence in eligible],
            target_accuracy=target_accuracy,
        )
    except ValueError as error:
        if str(error) != f"no threshold reaches accuracy {target_accuracy}":
            raise
        return None, len(eligible)
    return gate, len(eligible)


@dataclass(frozen=True)
class Policy:
    """The settings frozen on validation: a threshold per flag and the condition's gate."""

    thresholds: Mapping[str, float]
    gate: float | None


def settle_condition(answer: Any, gate: float | None) -> tuple[str | None, str]:
    """``(delivered condition or None, reason)`` for one condition answer.

    ``unknown`` is a deferral ("ask a person"), so it is never delivered, whatever its
    confidence. Another option is delivered when its confidence is at least ``gate``; below it,
    or with no validated gate, it is withheld. An option outside ``OPTIONS`` raises instead of
    being delivered, and a NaN confidence fails every comparison, so it is never delivered.
    """
    if gate is not None and not 0.0 <= gate <= 1.0:
        raise ValueError(f"the gate must be between 0 and 1, got {gate!r}")
    if answer.choice not in OPTIONS:
        raise ValueError(f"{answer.choice!r} is not one of {OPTIONS}")
    if answer.choice == UNKNOWN:
        return None, "the condition answer is unknown"
    if gate is None:
        return None, "no validated threshold"
    if not answer.confidence >= gate:
        return None, "confidence below the threshold"
    return answer.choice, "confident condition"


@dataclass(frozen=True)
class Outcome:
    """What Python decided for one photograph, with the evidence the queue entry carries.

    ``condition`` is the delivered condition, or ``None`` when it was withheld; ``model_condition``
    is what Jev chose, kept either way so a person sees it. ``flags`` lists the raised flags.
    """

    visit: str
    kind: str
    reason: str
    condition: str | None
    model_condition: str
    flags: tuple[str, ...]
    result: Any = field(default=None, repr=False, compare=False)


def decide(visit: str, result: Mapping[str, Any], policy: Policy) -> Outcome:
    """Compose the four answers about one photograph into an outcome.

    A flag is raised when its ``noul`` is at least its frozen threshold (a NaN never is). Any
    raised flag dispatches a technician, whatever the condition, because the concern is enough
    on its own. With no flag raised, a withheld condition sends the photograph to review with the
    condition's reason; a delivered ``alarm`` or ``powered_off`` dispatches; a delivered
    ``running`` is clear.
    """
    for flag in FLAGS:
        if not 0.0 <= policy.thresholds[flag] <= 1.0:
            raise ValueError(f"the {flag} threshold must be between 0 and 1")
    condition, why = settle_condition(result["condition"], policy.gate)
    model_condition = result["condition"].choice
    flags = tuple(flag for flag in FLAGS if result[flag].noul >= policy.thresholds[flag])
    if flags:
        reason = f"flag raised: {', '.join(flags)}"
        return Outcome(visit, DISPATCH, reason, condition, model_condition, flags, result)
    if condition is None:
        return Outcome(visit, REVIEW, why, condition, model_condition, flags, result)
    if condition == RUNNING:
        reason = "running, no flag raised"
        return Outcome(visit, CLEAR, reason, condition, model_condition, flags, result)
    reason = f"condition {condition}"
    return Outcome(visit, DISPATCH, reason, condition, model_condition, flags, result)


def queue_work(queue: ReviewQueue, outcomes: Iterable[Outcome]) -> Routed:
    """Submit every dispatch and every review to ``queue`` with its reason; nothing else happens.

    A clear outcome writes nothing. Each entry keeps the visit identifier, its route (``dispatch``
    for a technician, ``review`` for a person to look at the photograph), the delivered condition
    or ``not settled``, what Jev chose, and the raised flags: the evidence a person acts on.
    Nothing is sent, booked or changed anywhere.
    """
    return fill_review_queue(
        queue,
        outcomes,
        needs_review=lambda o: o.kind != CLEAR,
        item=lambda o: {
            "visit": o.visit,
            "route": o.kind,
            "condition": o.condition or "not settled",
            "model_condition": o.model_condition,
            "flags": list(o.flags),
        },
        reason=lambda o: o.reason,
        answer=lambda o: o.result,
        key=lambda o: o.visit,
    )


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def contact_sheet(items: Iterable[tuple[str, str]], *, cell: tuple[int, int] = (240, 180)) -> bytes:
    """PNG bytes of a row of small pictures, each with its caption above it.

    ``items`` are ``(caption, path)`` pairs, the path relative to the recipe. The sheet is only
    for looking at in the notebook; nothing sent to Jev comes from it.
    """
    pairs = list(items)
    if not pairs:
        raise ValueError("a contact sheet needs at least one picture")
    width = max(280, cell[0] * len(pairs))
    height = max(280, cell[1] + 24)
    sheet = si.Canvas(width, height, "paper")
    for index, (caption, path) in enumerate(pairs):
        left = index * cell[0]
        thumbnail = open_image(path)
        thumbnail.thumbnail((cell[0] - 8, cell[1]))
        sheet.image.paste(thumbnail, (left + 4, 22))
        sheet.text(left + 6, 6, caption, "ink", 1)
    return sheet.png()
