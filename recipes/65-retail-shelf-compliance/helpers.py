"""Python's half of recipe 65: the planograms, the request Jev sees, the questions and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the layouts, the gold labels, the questions and the rules come
from one place.

The pattern this file shows (an approved reference image inside each question, independent
``Noul`` propositions and a finding only Python composes):

* Python owns the planograms. ``PLANOGRAMS`` says which product group each slot of a bay is
  assigned, and the approved planogram image of each bay is a file under ``assets/``.
* ``build_request`` puts the shelf photograph in the state once and builds the questions for the
  photograph's bay. Each question carries that bay's planogram in its instructions with
  ``image_reference``, so the planogram is part of the question it is judged against, not of the
  example. Every place a reference appears adds a copy of that image to the request
  (docs/vision.md), so the planogram is sent once per question that names it.
* ``build_questions`` asks one ``Noul`` per kind of problem: a misplaced product group and a
  missing product group. Neither needs the other's answer to be built, so both go in one request.
* ``choose_thresholds`` and ``choose_gate`` freeze the settings on ``validation``; ``decide``
  composes the two answers into a compliance finding and ``queue_reviews`` is the one simulated
  side effect. These rules hold whatever the model answers.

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

# The two propositions, in a fixed order. Each is one Noul question.
MISPLACED, MISSING = "misplaced_group", "missing_group"
PROPOSITIONS = (MISPLACED, MISSING)

# The three findings; ``review`` is the review outcome.
COMPLIANT, NON_COMPLIANT, REVIEW = "compliant", "non_compliant", "review"

# A bay has two shelves of four slots each. A slot is named "<shelf>-<position>", top shelf
# first, left to right, so "2-3" is the third slot from the left on the lower shelf.
SHELVES = 2
SLOTS_PER_SHELF = 4
SLOTS = tuple(f"{s}-{p}" for s in range(1, SHELVES + 1) for p in range(1, SLOTS_PER_SHELF + 1))


@dataclass(frozen=True)
class Group:
    """One product group of the invented range: its name, package colour, emblem and tag price."""

    name: str
    colour: str
    emblem: str
    price: str


# The names are invented (jev_cookbook.synthetic_images.fictional_name seeds 9, 18, 20, 26, 28,
# 30, 31 and 33). Each group has its own package colour and emblem, so a group is recognisable
# from its packages without reading the name.
GROUPS = {
    g.name: g
    for g in (
        Group("DOBE", "blue", "disc", "1.29"),
        Group("NABAN", "teal", "ring", "2.49"),
        Group("KESAX", "green", "triangle", "0.99"),
        Group("RINER", "amber", "bars", "3.15"),
        Group("LIPIX", "red", "square", "1.75"),
        Group("SEFA", "purple", "disc", "2.05"),
        Group("NOTUN", "pink", "triangle", "4.20"),
        Group("DOMOX", "navy", "ring", "0.85"),
    )
}

# Which group each slot of a bay is assigned, in SLOTS order. Each split photographs its own bays
# (validation a and b, test c and d, the demo e), so no planogram is shared between the scored
# splits.
PLANOGRAMS = {
    "a": ("DOBE", "NABAN", "KESAX", "RINER", "LIPIX", "SEFA", "NOTUN", "DOMOX"),
    "b": ("SEFA", "DOMOX", "DOBE", "LIPIX", "NOTUN", "KESAX", "RINER", "NABAN"),
    "c": ("KESAX", "LIPIX", "NOTUN", "NABAN", "DOMOX", "DOBE", "SEFA", "RINER"),
    "d": ("RINER", "NOTUN", "SEFA", "DOBE", "NABAN", "DOMOX", "LIPIX", "KESAX"),
    "e": ("NABAN", "RINER", "DOMOX", "SEFA", "KESAX", "NOTUN", "DOBE", "LIPIX"),
}

# What each named change does to the photograph, and which proposition it makes true. The
# generator in build_fixtures.py draws these by name, and the gold label is read from this table.
# A change whose proposition is None is cosmetic: it alters pixels, but no group is in the wrong
# slot and none is absent, so both propositions stay false for it. The slots are the ones the
# change touches; two changes in one photograph never touch the same slot.
CHANGES: dict[str, tuple[str | None, tuple[str, ...]]] = {
    "swap_neighbours": (MISPLACED, ("2-2", "2-3")),  # two groups on the lower shelf trade slots
    "swap_shelves": (MISPLACED, ("1-4", "2-4")),  # the right-hand groups trade shelves
    "empty_top": (MISSING, ("1-2",)),  # slot 1-2 is bare: its group is not on the shelf
    "empty_bottom": (MISSING, ("2-1",)),  # slot 2-1 is bare
    "dim_light": (None, ()),  # the photograph is darker, with a shadow across it
    "nudged": (None, ("1-3",)),  # slot 1-3's packages sit to the right, still in their slot
    "turned_package": (None, ("1-1",)),  # one package in slot 1-1 is turned side-on
    "price_changed": (None, ("2-3",)),  # the shelf-edge tag under slot 2-3 shows a new price
}


def gold_label(changes: Iterable[str]) -> dict[str, bool]:
    """The gold label of a photograph that shows ``changes``, read from ``CHANGES``.

    One boolean per proposition. An unlisted change raises, and so do two changes that touch one
    slot: a drawing nobody has labelled must not receive a default label.
    """
    label = dict.fromkeys(PROPOSITIONS, False)
    touched: set[str] = set()
    for name in changes:
        if name not in CHANGES:
            raise ValueError(f"{name!r} is not one of {sorted(CHANGES)}")
        proposition, slots = CHANGES[name]
        clash = touched.intersection(slots)
        if clash:
            raise ValueError(f"two changes touch slot {sorted(clash)[0]}")
        touched.update(slots)
        if proposition is not None:
            label[proposition] = True
    return label


def gold_issues(label: Mapping[str, bool]) -> tuple[str, ...]:
    """The propositions that are true in a gold label, in ``PROPOSITIONS`` order."""
    return tuple(p for p in PROPOSITIONS if label[p])


def gold_finding(label: Mapping[str, bool]) -> str:
    """``non_compliant`` when the gold label has any issue, else ``compliant``."""
    return NON_COMPLIANT if gold_issues(label) else COMPLIANT


def truth_combination(label: Mapping[str, bool]) -> tuple[bool, ...]:
    """The gold truth value of every proposition, in ``PROPOSITIONS`` order."""
    return tuple(bool(label[p]) for p in PROPOSITIONS)


def decisive_propositions(label: Mapping[str, bool]) -> list[str]:
    """The propositions whose gold tag alone changes the gold finding of this label.

    A true tag is decisive when setting it false turns ``non_compliant`` into ``compliant``: no
    other issue in the photograph would keep the bay out of compliance.
    """
    decisive = []
    for proposition in PROPOSITIONS:
        if label[proposition]:
            rest = {p: (label[p] and p != proposition) for p in PROPOSITIONS}
            if gold_finding(rest) != gold_finding(label):
                decisive.append(proposition)
    return decisive


def planogram_path(bay: str) -> str:
    """Where the approved planogram image of ``bay`` is saved, relative to the recipe."""
    if bay not in PLANOGRAMS:
        raise ValueError(f"{bay!r} is not one of {sorted(PLANOGRAMS)}")
    return f"assets/planogram-{bay}.png"


# Shared by both questions: what the two images are, and which differences do not count. The
# planogram's reference is put where {planogram} stands.
CONTEXT = (
    "The approved planogram for this shelf bay is {planogram}. It is a flat diagram of the "
    "bay's two shelves with four slots each, and it shows in every slot the product group "
    "assigned to it: a coloured block with the group's emblem and name. The `photo` image is a "
    "photograph of the same bay in the store, with a shelf-edge tag under every slot. Lighting "
    "and exposure, packages that sit a little to one side of their own slot, a package turned "
    "on the shelf, and the prices printed on the tags are not differences that count here."
)
# What each proposition states, after the shared context. Each is worded so that a high
# probability of yes means the problem the code acts on is there.
STATEMENTS = {
    MISPLACED: (
        "Comparing the photograph with the planogram, at least one product group is on the "
        "shelf in a slot other than the one the planogram assigns to it."
    ),
    MISSING: (
        "Comparing the photograph with the planogram, at least one product group that the "
        "planogram assigns a slot is absent from the shelf in the photograph, leaving its slot "
        "empty."
    ),
}


def build_questions(bay: str) -> dict[str, Noul]:
    """The two questions asked about every photograph of ``bay``: one Noul per proposition.

    Each question's instructions hold the bay's planogram as an image reference, so each one
    adds a copy of the planogram to the request. Neither question needs the other's answer to be
    built, so both share one request.
    """
    reference = image_reference(image_asset(planogram_path(bay), root=ROOT))
    context = CONTEXT.format(planogram=reference)
    return {p: Noul(instructions=f"{context} {STATEMENTS[p]}") for p in PROPOSITIONS}


def build_request(
    fields: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, Noul], dict[str, dict[str, str]]]:
    """``(state, questions, assets)`` for one photograph: what Jev sees and every image with it.

    ``fields`` names the photograph by a path relative to the recipe, the bay it shows and the
    capture identifier. Python keeps the identifier and the bay; the state holds only the
    photograph's reference, once. The questions are the bay's (they carry its planogram), and
    the assets hold the photograph and the planogram, because a reference with no asset would be
    plain text. Which changes were drawn, the gold label, is in no field: it stays in the fixture
    generator.
    """
    photo = image_asset(fields["photo"], root=ROOT)
    planogram = image_asset(planogram_path(fields["bay"]), root=ROOT)
    state = {"photo": image_reference(photo)}
    assets = {state["photo"]: photo, image_reference(planogram): planogram}
    return state, build_questions(fields["bay"]), assets


def confidence_of(noul: float) -> float:
    """A Noul answer's derived confidence, ``|2p - 1|``, through the shared helper."""
    return noul_confidence([noul])[0]


def choose_thresholds(
    results: Iterable[Mapping[str, Any]], golds: Iterable[Mapping[str, bool]]
) -> dict[str, float]:
    """One business threshold per proposition, chosen on validation by F1 and then frozen."""
    results, golds = list(results), list(golds)
    return {
        p: select_threshold([g[p] for g in golds], [r[p].noul for r in results], objective="f1")
        for p in PROPOSITIONS
    }


def choose_gate(
    results: Iterable[Mapping[str, Any]],
    golds: Iterable[Mapping[str, bool]],
    thresholds: Mapping[str, float],
    *,
    target_accuracy: float,
) -> tuple[float | None, int]:
    """Freeze the shared confidence gate on validation, and count the answers it was chosen from.

    The pool is every (photograph, proposition) answer: whether the answer lands on the right
    side of its frozen business threshold, and its derived confidence. ``None`` means no gate
    reaches ``target_accuracy``, and every photograph then goes to review.
    """
    right, confidence = [], []
    for result, gold in zip(results, golds, strict=True):
        for p in PROPOSITIONS:
            value = result[p].noul
            right.append((value >= thresholds[p]) == bool(gold[p]))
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
    """The settings frozen on validation: a business threshold per proposition and the gate."""

    thresholds: Mapping[str, float]
    gate: float | None


@dataclass(frozen=True)
class Reading:
    """What Python read from one proposition's answer."""

    proposition: str
    noul: float
    detected: bool
    confidence: float
    confident: bool


@dataclass(frozen=True)
class Finding:
    """What Python decided for one photograph: ``compliant``, ``non_compliant`` or ``review``.

    ``issues`` lists the propositions read as true, and is kept for a review too, so a person
    sees what the answers said. ``readings`` holds both propositions.
    """

    capture: str
    kind: str
    issues: tuple[str, ...]
    reason: str
    readings: tuple[Reading, ...]
    result: Any = field(default=None, repr=False, compare=False)


def decide(capture: str, result: Mapping[str, Any], policy: Policy) -> Finding:
    """Compose the two answers about one photograph into a compliance finding.

    A proposition is read as true when its ``noul`` is at least its frozen business threshold,
    and it is trusted when its derived confidence ``|2p - 1|`` is at least the gate. The gate
    guards both sides: a finding is delivered only when both propositions are trusted, whether
    each is read as true or false, because a store team acts on the whole finding. Then no issue
    is ``compliant`` and any issue is ``non_compliant``, naming every issue. A proposition that is
    not trusted sends the photograph to review.
    """
    if policy.gate is not None and not 0.0 <= policy.gate <= 1.0:
        raise ValueError(f"the gate must be between 0 and 1, got {policy.gate!r}")
    for p in PROPOSITIONS:
        if not 0.0 <= policy.thresholds[p] <= 1.0:
            raise ValueError(f"the {p} threshold must be between 0 and 1")
    readings = []
    for p in PROPOSITIONS:
        value = result[p].noul
        confidence = confidence_of(value)
        confident = policy.gate is not None and confidence >= policy.gate
        readings.append(Reading(p, value, value >= policy.thresholds[p], confidence, confident))
    readings = tuple(readings)
    issues = tuple(r.proposition for r in readings if r.detected)
    if policy.gate is None:
        return Finding(capture, REVIEW, issues, "no validated threshold", readings, result)
    if not all(r.confident for r in readings):
        return Finding(capture, REVIEW, issues, "confidence below the threshold", readings, result)
    if issues:
        reason = "a confident misplaced or missing product group"
        return Finding(capture, NON_COMPLIANT, issues, reason, readings, result)
    reason = "both propositions confidently false"
    return Finding(capture, COMPLIANT, issues, reason, readings, result)


def finding_is_right(finding: Finding, label: Mapping[str, bool]) -> bool:
    """A delivered finding is right when it names exactly the gold issues (none for compliant)."""
    return finding.issues == gold_issues(label)


def queue_reviews(queue: ReviewQueue, findings: Iterable[Finding]) -> Routed:
    """Submit every finding that is a review to ``queue`` with its reason; nothing else happens.

    A compliant or non-compliant finding writes nothing: no task for the store, no message and
    no change to any system. The queued item keeps the capture identifier and each
    proposition's probability of yes, so a person sees what the answers said.
    """
    return fill_review_queue(
        queue,
        findings,
        needs_review=lambda f: f.kind == REVIEW,
        item=lambda f: {
            "capture": f.capture,
            "noul": {r.proposition: round(r.noul, 2) for r in f.readings},
        },
        reason=lambda f: f.reason,
        answer=lambda f: f.result,
        key=lambda f: f.capture,
    )


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def pair_sheet(rows: Iterable[tuple[str, str, str]], *, width: int = 300) -> bytes:
    """PNG bytes of planogram-and-photograph pairs, one pair per row, each with its caption.

    ``rows`` are ``(caption, planogram path, photograph path)``. The sheet is only for looking at
    in the notebook; nothing sent to Jev comes from it.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("a pair sheet needs at least one pair")
    height = width * 3 // 4
    sheet = si.Canvas(2 * width + 24, max(280, len(rows) * (height + 24) + 8), "paper")
    for index, (caption, left, right) in enumerate(rows):
        top = index * (height + 24) + 4
        sheet.text(6, top, caption, "ink", 1)
        for column, path in enumerate((left, right)):
            picture = open_image(path)
            picture.thumbnail((width - 4, height))
            sheet.image.paste(picture, (column * (width + 12) + 6, top + 14))
    buffer = io.BytesIO()
    sheet.image.save(buffer, format="PNG")
    return buffer.getvalue()
