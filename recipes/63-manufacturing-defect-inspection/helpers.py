"""Python's half of recipe 63: the defect catalogue, the request Jev sees, the questions and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the gold labels, the questions and the rules come from one place.

The pattern this file shows (independent ``Noul`` propositions plus one ``Score`` rubric):

* Python owns the defect kinds. ``KINDS`` is a fixed tuple, and every gold label is read from the
  defects the generator drew (``DEFECTS``), never typed beside the example.
* ``build_request`` puts the product photograph in the state once, as an image reference, so a
  request carries one image copy.
* ``build_questions`` asks one ``Noul`` per defect kind and one ``Score`` that rates the most
  severe defect on the unit against the rubric in ``LEVELS``. None of the five needs another's
  answer to be built, so all five go in one request; Python reads the severity only when at
  least one ``Noul`` says a defect is there.
* ``choose_noul_thresholds``, ``choose_severity_cutoff`` and ``choose_gate`` freeze the three
  settings on ``validation``; ``decide`` composes the answers into a disposition and
  ``queue_reviews`` is the one simulated side effect. These rules hold whatever the model answers.

No ``from __future__ import annotations`` here: ``load_helpers`` removes this module from
``sys.modules``, so ``typing.get_type_hints`` cannot resolve postponed annotations on a dataclass.
"""

import io
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Noul, Score
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import score_level, select_confidence_threshold, select_threshold
from jev_cookbook.simulation import ReviewQueue, Routed, fill_review_queue
from jev_cookbook.vision import image_asset, image_reference, resolve_asset_path

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

# The predefined defect kinds, in a fixed order. Each is one Noul proposition.
SCRATCH, DENT, MISSING, ASSEMBLY = "scratch", "dent", "missing_component", "incorrect_assembly"
KINDS = (SCRATCH, DENT, MISSING, ASSEMBLY)

# The three dispositions; ``review`` is the review outcome.
ACCEPT, REJECT, REVIEW = "accept", "reject", "review"

# How wide one screw head is drawn, in pixels. The rubric measures surface marks against it, so a
# person (or a model) can judge a mark's size from the photograph alone.
SCREW_HEAD = 24

# The severity rubric, lowest level first. TypeSafe judges every level on its own, without its
# number or its neighbours (https://docs.typesafe.ai/primitives/score), so each description stands
# alone: it names what is on the unit and what that means for shipping it, never "worse than the
# level below".
LEVEL_NAMES = ("cosmetic", "minor", "major", "critical")
LEVELS = (
    "No defect, or only surface marks that are hard to notice at arm's length: every scratch or "
    "dent is no longer and no wider than one screw head, and every screw, the cover and the "
    "connector are present and fitted the right way.",
    "A scratch or dent plain to see at arm's length, longer or wider than one screw head but no "
    "longer than three screw heads side by side, on a unit whose screws, cover and connector "
    "are all present and fitted the right way, so it works and is sealed but does not look new.",
    "The unit cannot be shipped, but it can still be connected: a scratch or dent longer than "
    "three screw heads side by side, a screw that is missing, or the cover fitted the wrong way "
    "round, while the connector is present and fitted the right way.",
    "The unit cannot be connected or used: the connector is missing or is fitted the wrong way "
    "round.",
)
# A unit whose most severe defect is at this level or above is rejected (the gold disposition).
MAJOR = LEVEL_NAMES.index("major")

# What each named defect is, by kind and gold severity level. The generator in build_fixtures.py
# draws these by name, and the gold label is read from this table. A defect whose kind is None is
# a benign look-alike: it alters pixels, but it is none of the predefined kinds, so every
# proposition is false for it. A mark's size is its longest side, against one screw head.
DEFECTS: dict[str, tuple[str | None, int | None]] = {
    "scratch_fine": (SCRATCH, 0),  # 16 pixels long, under one screw head
    "scratch_medium": (SCRATCH, 1),  # 50 pixels long, about two screw heads
    "scratch_boundary": (SCRATCH, 1),  # 68 pixels long, just under three screw heads (72)
    "scratch_long": (SCRATCH, 2),  # 111 pixels long, over four screw heads
    "dent_shallow": (DENT, 0),  # 20 by 20 pixels, under one screw head
    "dent_wide": (DENT, 1),  # 48 by 36 pixels, two screw heads at its longest
    "dent_large": (DENT, 2),  # 40 by 90 pixels, over three screw heads at its longest
    "screw_missing": (MISSING, 2),  # the bottom-right screw is not there; its hole shows
    "connector_missing": (MISSING, 3),  # the connector is not there; its footprint shows
    "cover_reversed": (ASSEMBLY, 2),  # the cover's arrow points down instead of up
    "connector_reversed": (ASSEMBLY, 3),  # the connector's key tab is bottom-right, not top-left
    "glare_streak": (None, None),  # benign: a light band from the lamp, across the whole frame
    "corner_shadow": (None, None),  # benign: a soft shadow over one corner of the frame
}


def gold_label(defects: Iterable[str]) -> dict[str, Any]:
    """The gold label of a unit photographed with ``defects``, read from ``DEFECTS``.

    One boolean per kind, and ``severity``: the level of each kind that is present. A unit holds
    at most one defect per kind, so a kind's severity is that defect's level. An unlisted defect,
    or two defects of one kind, raises: a drawing nobody has labelled must not receive a default
    label.

    A connector cannot be both absent and fitted in reverse, so ``connector_missing`` together
    with ``connector_reversed``, in either order, raises ``ValueError``: there is no connector
    whose key tab could be seen the wrong way round. The other pairs stay legal, among them
    ``connector_missing`` with ``cover_reversed`` and ``screw_missing`` with
    ``connector_reversed``. ``defects`` is read once, so a one-shot iterable works.
    """
    label: dict[str, Any] = dict.fromkeys(KINDS, False)
    severity: dict[str, int] = {}
    seen: set[str] = set()
    for name in defects:
        seen.add(name)
        if {"connector_missing", "connector_reversed"} <= seen:
            raise ValueError("connector_missing and connector_reversed cannot both be on one unit")
        if name not in DEFECTS:
            raise ValueError(f"{name!r} is not one of {sorted(DEFECTS)}")
        kind, level = DEFECTS[name]
        if kind is None:
            continue
        if label[kind]:
            raise ValueError(f"two {kind} defects on one unit")
        label[kind] = True
        severity[kind] = level
    label["severity"] = severity
    return label


def worst_level(label: Mapping[str, Any]) -> int | None:
    """The level of the most severe defect in a gold label, or ``None`` for a unit with none."""
    return max(label["severity"].values(), default=None)


def gold_disposition(label: Mapping[str, Any]) -> str:
    """``reject`` when the most severe defect in a gold label is ``MAJOR`` or above, else
    ``accept``."""
    worst = worst_level(label)
    return REJECT if worst is not None and worst >= MAJOR else ACCEPT


def truth_combination(label: Mapping[str, Any]) -> tuple[bool, ...]:
    """The gold truth value of every proposition, in ``KINDS`` order."""
    return tuple(bool(label[kind]) for kind in KINDS)


def decisive_kinds(label: Mapping[str, Any]) -> list[str]:
    """The kinds whose gold tag alone changes the gold disposition of this label.

    A true tag is decisive when setting it false (and dropping its severity) turns ``reject``
    into ``accept``: no other defect on the unit would reject it.
    """
    decisive = []
    for kind in KINDS:
        if not label[kind]:
            continue
        rest = {k: v for k, v in label["severity"].items() if k != kind}
        if gold_disposition({"severity": rest}) != gold_disposition(label):
            decisive.append(kind)
    return decisive


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one unit: what Jev sees and the image that goes with it.

    ``fields`` names the photograph by a path relative to the recipe and also carries the unit's
    identifier. The state contains only the image reference. The serial number is visible on
    the plate in the photograph even though the identifier is omitted as a separate field.
    Which defects were drawn, the gold label, is in no field: it stays in the fixture generator.
    """
    photo = image_asset(fields["photo"], root=ROOT)
    state = {"photo": image_reference(photo)}
    return state, {state["photo"]: photo}


# The assembly specification every question shares: what a correctly built unit looks like, so a
# missing or wrongly fitted part can be judged from one photograph, and what is not a defect.
CONTEXT = (
    "The `photo` image is a photograph of one manufactured unit: a rectangular metal plate held "
    "by four round screws, one at each corner, with a small cover near the top edge and an "
    "orange connector in the middle. On a correctly assembled unit all four screws and the "
    "connector are present, the arrow on the cover points up, and the connector's small dark key "
    "tab sits at its top-left corner. Light or shadow that also falls on the background around "
    "the plate comes from the lamp, not from the unit, and is not a defect."
)
# What each kind of defect is, as the statement its Noul asks about.
STATEMENTS = {
    SCRATCH: "The plate's surface has a scratch: a thin straight line cut into the surface.",
    DENT: "The plate's surface has a dent: a dark, rounded, shaded patch pressed into the surface.",
    MISSING: "A component of the unit is missing: a screw or the connector is not there.",
    ASSEMBLY: (
        "A component of the unit is fitted the wrong way round: the cover's arrow does not point "
        "up, or the connector is there and its key tab is not at its top-left corner. A missing "
        "connector alone does not make this true, and a cover with its arrow pointing down makes "
        "it true whether or not the connector is there."
    ),
}
# The kinds whose every entry in DEFECTS has a gold level of MAJOR or above. A detected one
# contradicts a trusted severity below the cutoff, and ``decide`` sends that conflict to review.
CONFLICT_KINDS = (MISSING, ASSEMBLY)
# The review reason of that conflict. It names the disagreement and says nothing of confidence,
# because the severity was trusted: the reason for the review is what the severity contradicts.
CONFLICT_REASON = "a detected missing or wrongly fitted part, severity below the cutoff"
# The name of the Score question.
SEVERITY = "severity"


def build_questions() -> dict[str, Any]:
    """The five questions asked about every unit: one Noul per defect kind and one Score.

    Each Noul is a statement that is true when its kind of defect is there, so a high ``noul``
    means the defect the code acts on is present. The Score rates the most severe defect on the
    unit on the rubric in ``LEVELS``. None of the five needs another's answer to be built, so
    they share one request; Python reads the Score only when a Noul reaches its threshold.
    """
    questions: dict[str, Any] = {}
    for kind in KINDS:
        questions[kind] = Noul(instructions=f"{CONTEXT} {STATEMENTS[kind]}")
    questions[SEVERITY] = Score(
        instructions=(
            f"{CONTEXT} Measure every scratch or dent by its longest side against the width of "
            "one screw head. How severe is the most severe defect on this unit?"
        ),
        criteria=list(LEVELS),
    )
    return questions


def severity_position(answer: Any) -> float:
    """A Score's ``score`` as a position from 0 (the first level) to 1 (the last).

    This is where the answer sits along the rubric, not a measured size: the cutoff that maps it
    to a disposition is chosen on ``validation`` and compared with it, nothing more.
    """
    return answer.score / (len(LEVELS) - 1)


def choose_noul_thresholds(
    results: Iterable[Mapping[str, Any]], golds: Iterable[Mapping[str, Any]]
) -> dict[str, float]:
    """One business threshold per defect kind, chosen on validation by F1 and then frozen.

    The kinds differ in how easy they are to see, so each gets its own threshold rather than one
    shared cut-off.
    """
    results, golds = list(results), list(golds)
    return {
        kind: select_threshold(
            [g[kind] for g in golds],
            [r[kind].noul for r in results],
            objective="f1",
        )
        for kind in KINDS
    }


def choose_severity_cutoff(
    results: Iterable[Mapping[str, Any]], golds: Iterable[Mapping[str, Any]]
) -> float:
    """The severity position at or above which a unit is rejected, chosen by F1.

    The pool is every unit in the split that really has a defect (any gold tag true): its Score
    answer's position, and whether its most severe gold level is ``MAJOR`` or above.
    """
    gold_rejects, positions = [], []
    for result, gold in zip(results, golds, strict=True):
        if worst_level(gold) is not None:
            gold_rejects.append(gold_disposition(gold) == REJECT)
            positions.append(severity_position(result[SEVERITY]))
    return select_threshold(gold_rejects, positions, objective="f1")


def detected(result: Mapping[str, Any], thresholds: Mapping[str, float]) -> list[str]:
    """The kinds whose ``noul`` is at least their frozen threshold, in ``KINDS`` order.

    A NaN probability fails the comparison, so it never counts as detected.
    """
    return [kind for kind in KINDS if result[kind].noul >= thresholds[kind]]


def severity_is_right(result: Mapping[str, Any], gold: Mapping[str, Any], cutoff: float) -> bool:
    """Whether the severity answer lands on the right side of the cutoff for this unit.

    Right means: the answer reaches the cutoff exactly when the unit's gold disposition is
    ``reject``. On a unit with no real defect it is right only when it stays below the cutoff,
    where it cannot reject the unit.
    """
    rejects = severity_position(result[SEVERITY]) >= cutoff
    return rejects == (gold_disposition(gold) == REJECT)


def choose_gate(
    results: Iterable[Mapping[str, Any]],
    golds: Iterable[Mapping[str, Any]],
    thresholds: Mapping[str, float],
    cutoff: float,
    *,
    target_accuracy: float,
) -> tuple[float | None, int]:
    """Freeze the severity confidence gate on validation, and count its candidates.

    The candidates are the units with at least one detected defect, because only their severity
    is ever read. ``None`` means no cutoff reaches ``target_accuracy``, and every unit with a
    detected defect then goes to review.
    """
    right, confidence = [], []
    for result, gold in zip(results, golds, strict=True):
        if detected(result, thresholds):
            right.append(severity_is_right(result, gold, cutoff))
            confidence.append(result[SEVERITY].confidence)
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
    """The settings frozen on validation: a threshold per kind, a cutoff and a gate."""

    thresholds: Mapping[str, float]
    cutoff: float
    gate: float | None


@dataclass(frozen=True)
class Disposition:
    """What Python decided for one unit: ``accept``, ``reject`` or ``review``, with the reason.

    ``found`` lists every detected defect kind. ``level`` is the most probable severity level,
    ``position`` the severity position and ``confidence`` its confidence; all three are ``None``
    when nothing was detected, because the severity is then never read. They are kept for a
    review too, so a person sees what triggered it.
    """

    unit: str
    kind: str
    reason: str
    found: tuple[str, ...]
    level: int | None
    position: float | None
    confidence: float | None
    result: Any = field(default=None, repr=False, compare=False)


def decide(unit: str, result: Mapping[str, Any], policy: Policy) -> Disposition:
    """Compose the five answers about one unit into a disposition.

    A kind counts as detected when its ``noul`` is at least its frozen threshold. No detected
    defect is an accept, and the severity is not read. Otherwise the rule applies these steps in
    order:

    1. With no validated gate (``None``) every unit with a detected defect is a review, reason
       ``no validated threshold``.
    2. The severity is trusted when its confidence is at least the gate. An untrusted one is a
       review, reason ``confidence below the threshold``. A NaN confidence fails the comparison,
       so it is never trusted. A gate of 0 trusts every severity, so it removes only this step.
    3. A trusted severity at or above the cutoff rejects the unit, whatever was detected.
    4. A trusted severity below the cutoff with a missing or wrongly fitted part detected
       (``CONFLICT_KINDS``) is a review, reason ``CONFLICT_REASON``. Every such defect is rated
       ``MAJOR`` or above, so the two answers contradict each other and Python does not pick one.
    5. Any other trusted severity below the cutoff accepts the unit.
    """
    if policy.gate is not None and not 0.0 <= policy.gate <= 1.0:
        raise ValueError(f"the gate must be between 0 and 1, got {policy.gate!r}")
    if not 0.0 <= policy.cutoff <= 1.0:
        raise ValueError(f"the cutoff must be between 0 and 1, got {policy.cutoff!r}")
    found = tuple(detected(result, policy.thresholds))
    if not found:
        return Disposition(unit, ACCEPT, "no defect detected", found, None, None, None, result)
    severity = result[SEVERITY]
    read = (found, int(score_level(severity)), severity_position(severity), severity.confidence)
    if policy.gate is None:
        return Disposition(unit, REVIEW, "no validated threshold", *read, result)
    if not severity.confidence >= policy.gate:
        return Disposition(unit, REVIEW, "confidence below the threshold", *read, result)
    if read[2] >= policy.cutoff:
        reason = "a confident severity at or above the cutoff"
        return Disposition(unit, REJECT, reason, *read, result)
    if any(kind in CONFLICT_KINDS for kind in found):
        return Disposition(unit, REVIEW, CONFLICT_REASON, *read, result)
    return Disposition(unit, ACCEPT, "a confident severity below the cutoff", *read, result)


def queue_reviews(queue: ReviewQueue, dispositions: Iterable[Disposition]) -> Routed:
    """Submit every disposition that is a review to ``queue`` with its reason; nothing else happens.

    An accept or a reject writes nothing: no log entry, no message, no stock movement and no
    change to any system. The queued item keeps the unit identifier, the detected defect kinds
    and the most probable severity level. Each review carries its own reason, so the queue shows
    whether a missing gate, a low confidence or a conflict between detection and severity sent
    the unit there, and the stored answer is the whole result, both the detections and the Score.
    """
    return fill_review_queue(
        queue,
        dispositions,
        needs_review=lambda d: d.kind == REVIEW,
        item=lambda d: {"unit": d.unit, "found": list(d.found), "severity": LEVEL_NAMES[d.level]},
        reason=lambda d: d.reason,
        answer=lambda d: d.result,
        key=lambda d: d.unit,
    )


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def photo_sheet(rows: Iterable[tuple[str, str]], *, columns: int = 2, width: int = 300) -> bytes:
    """PNG bytes of photographs in a grid, each with its caption above.

    ``rows`` are ``(caption, path)``. The sheet is only for looking at in the notebook; nothing
    sent to Jev comes from it.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("a photo sheet needs at least one photograph")
    height = width * 3 // 4
    lines = -(-len(rows) // columns)
    sheet = si.Canvas(
        max(280, columns * (width + 12)), max(280, lines * (height + 24) + 8), "paper"
    )
    for index, (caption, path) in enumerate(rows):
        left = (index % columns) * (width + 12) + 6
        top = (index // columns) * (height + 24) + 4
        sheet.text(left, top, caption, "ink", 1)
        picture = open_image(path)
        picture.thumbnail((width - 4, height))
        sheet.image.paste(picture, (left, top + 14))
    buffer = io.BytesIO()
    sheet.image.save(buffer, format="PNG")
    return buffer.getvalue()
