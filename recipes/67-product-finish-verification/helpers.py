"""Python's half of recipe 67: the finish specifications, the request Jev sees, the questions and the rules.

The fixture generator, the notebook and the tests all load this file with
``jev_cookbook.load_helpers``, so the gold labels, the questions and the rules come from one place.

The pattern this file shows (independent ``Noul`` checks plus a ``Score`` similarity rubric per
criterion, with the reference image inside every question):

* Python owns the finish specifications. ``SPECS`` names each invented product's approved colour,
  material and finish and the reference photograph of it; every gold label is a similarity level
  per criterion that the generator drew (``gold_label``), never typed beside the example.
* Python owns the imaging conditions that are held controlled. Every capture carries the light
  box's own record of its colour temperature and exposure; ``imaging_problem`` checks that record
  against ``CONTROLLED`` before any question is built, and a capture outside the range is sent
  for a retake with no request at all (``precheck``).
* ``build_request`` puts the product photograph in the state once. ``build_questions`` puts the
  specification's reference photograph in the instructions of every question, with
  ``image_reference``: the reference belongs to the question, not to the example, so each of the
  six questions carries one copy of it (docs/vision.md, image copies).
* ``build_questions`` asks one ``Noul`` per criterion (colour, material, finish: does the photo
  differ from the reference?) and one ``Score`` per criterion on a four-level similarity rubric.
  None needs another's answer to be built, so all six go in one request.
* ``choose_noul_thresholds``, ``choose_tolerance_cutoff`` and ``choose_gate`` freeze the three
  settings on ``validation``; ``decide`` composes the answers into a verdict and
  ``queue_reviews`` is the one simulated side effect. These rules hold whatever the model answers.

No colour value, colour distance or measured number enters a question: the colour check is a
visual comparison of the photograph with the reference image (TypeSafe's jaggedness page, S07).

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

# The three criteria, in a fixed order. Each is one Noul proposition and one Score.
COLOUR, MATERIAL, FINISH = "colour", "material", "finish"
CRITERIA = (COLOUR, MATERIAL, FINISH)

# The three verdicts; ``review`` is the review outcome.
PASS, FAIL, REVIEW = "pass", "fail", "review"


@dataclass(frozen=True)
class Spec:
    """One invented product's approved finish and the reference photograph that shows it."""

    name: str
    colour: str
    material: str
    finish: str

    @property
    def reference_path(self) -> str:
        """Where the reference photograph is saved, relative to the recipe."""
        return f"assets/reference-{self.name}.png"


# The approved finishes. The names are invented and describe a drawn panel, not a real product.
SPECS = {
    "A": Spec("A", "sage green", "wood grain", "satin"),
    "B": Spec("B", "navy blue", "brushed metal", "gloss"),
    "C": Spec("C", "terracotta", "woven linen", "matte"),
}

# The similarity rubric, least similar first. TypeSafe judges every level on its own, without its
# number or its neighbours (https://docs.typesafe.ai/primitives/score), so each description stands
# alone and says what a person comparing the two would see, never "closer than the level below".
LEVEL_NAMES = ("different", "noticeably_different", "slightly_different", "the_same")
LEVELS = (
    "Clearly different: a person glancing at the two would describe this aspect with different "
    "words, for example a different colour, a different material or a different kind of finish.",
    "Noticeably different: both would be described with the same words, but the difference is "
    "plain at a glance, at arm's length, without placing the two side by side.",
    "Slightly different: a small difference is visible only when the two are compared side by "
    "side and closely; a person looking at the product on its own would not notice it.",
    "The same: no difference in this aspect can be seen, even with the two side by side.",
)
THE_SAME = LEVEL_NAMES.index("the_same")
# A criterion at this level or above is within the finish tolerance; below it the product is
# rejected. A slight difference ships, a noticeable one does not (the gold verdict).
TOLERANCE = LEVEL_NAMES.index("slightly_different")

# The imaging conditions the light box holds controlled, as (lowest, highest) inclusive. The light
# box records both for every capture; Python checks the record, and Jev never sees it.
CONTROLLED = {"colour_temperature_k": (4800, 5200), "exposure_ev": (-0.5, 0.5)}
RETAKE_REASON = "imaging condition outside the controlled range"


def imaging_problem(conditions: Mapping[str, Any]) -> str | None:
    """Which controlled imaging condition a capture's record breaks, or ``None`` when it is in range.

    A record that lacks a condition breaks it too: a capture nobody measured is not a controlled
    capture.
    """
    for name, (low, high) in CONTROLLED.items():
        value = conditions.get(name)
        if value is None:
            return f"{name} was not recorded"
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number, got {value!r}")
        if not low <= value <= high:
            return f"{name} {value} is outside {low} to {high}"
    return None


def gold_label(levels: Mapping[str, int]) -> dict[str, Any]:
    """The gold label of a photograph drawn at similarity ``levels`` to its reference.

    One boolean per criterion, true when the photograph differs from the reference in it (any
    level below ``the_same``), and ``similarity``: the level of every criterion. A missing
    criterion or a level outside the rubric raises: a drawing nobody has labelled must not
    receive a default label.
    """
    if set(levels) != set(CRITERIA):
        raise ValueError(f"a label needs a level for each of {CRITERIA}, got {sorted(levels)}")
    label: dict[str, Any] = {}
    for criterion in CRITERIA:
        level = levels[criterion]
        if isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= THE_SAME:
            raise ValueError(f"{criterion}: a level is an integer from 0 to {THE_SAME}")
        label[criterion] = level < THE_SAME
    label["similarity"] = {criterion: levels[criterion] for criterion in CRITERIA}
    return label


def gold_verdict(label: Mapping[str, Any]) -> str:
    """``fail`` when any criterion in a gold label is below ``TOLERANCE``, else ``pass``."""
    return FAIL if any(level < TOLERANCE for level in label["similarity"].values()) else PASS


def truth_combination(label: Mapping[str, Any]) -> tuple[bool, ...]:
    """The gold truth value of every proposition, in ``CRITERIA`` order."""
    return tuple(bool(label[criterion]) for criterion in CRITERIA)


def decisive_criteria(label: Mapping[str, Any]) -> list[str]:
    """The criteria whose gold tag alone changes the gold verdict of this label.

    A true tag is decisive when setting it false (the criterion drawn the same as the reference)
    turns ``fail`` into ``pass``: no other criterion is out of tolerance.
    """
    decisive = []
    for criterion in CRITERIA:
        if not label[criterion]:
            continue
        rest = dict(label["similarity"], **{criterion: THE_SAME})
        if gold_verdict({"similarity": rest}) != gold_verdict(label):
            decisive.append(criterion)
    return decisive


def reference_asset(spec: str) -> tuple[str, dict[str, Any]]:
    """``(reference, asset)`` of a specification's reference photograph, read from disk."""
    asset = image_asset(SPECS[spec].reference_path, root=ROOT)
    return image_reference(asset), asset


def build_request(fields: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """``(state, assets)`` for one capture: what Jev sees and every image that goes with it.

    ``fields`` names the photograph by a path relative to the recipe and also carries the capture
    identifier, the specification and the light box's record of the imaging conditions. Python
    keeps those; the state holds only the photograph's reference, once. The assets hold the
    photograph and the reference photograph that every question's instructions name, because a
    reference with no asset would be plain text. Which differences were drawn, the gold label,
    is in no field: it stays in the fixture generator.
    """
    photo = image_asset(fields["photo"], root=ROOT)
    state = {"photo": image_reference(photo)}
    reference, reference_image = reference_asset(fields["spec"])
    if reference == state["photo"]:
        raise ValueError("the photograph is the reference itself, which compares nothing")
    return state, {state["photo"]: photo, reference: reference_image}


# What each criterion covers, in the words both questions about it use.
DESCRIPTIONS = {
    COLOUR: "the colour of the product's surface: its hue and how light or dark it is",
    MATERIAL: (
        "the material the surface shows: its wood grain, brushed lines, woven threads or plain "
        "surface, and how fine or coarse that pattern is"
    ),
    FINISH: (
        "the surface finish: how strongly and how sharply the surface reflects the light box's "
        "upright strip light, from no reflection (matte) to a soft, wide sheen (satin) to a "
        "narrow, bright reflection (gloss)"
    ),
}


def context(reference: str) -> str:
    """The sentences every question starts with: what the two images are, and the grey card.

    ``reference`` appears once, so each question carries one copy of the reference photograph.
    """
    return (
        "The `photo` image is a photograph of a product panel in a light box. The reference "
        f"image {reference} shows the approved finish of the same product, photographed in the "
        "same light box at the same distance. The square grey card in the lower right corner of "
        "both photographs is the same neutral card: a small difference in exposure lightens or "
        "darkens the card along with the product, and is not a difference in the product, so "
        "judge the product against the card in its own photograph."
    )


def similarity_key(criterion: str) -> str:
    """The name of the Score question about ``criterion``."""
    return f"{criterion}_similarity"


def build_questions(spec: str) -> dict[str, Any]:
    """The six questions asked about every capture of ``spec``: a Noul and a Score per criterion.

    Each Noul is a statement that is true when the photograph differs from the reference in its
    criterion, so a high ``noul`` means the difference the code acts on is there. Each Score
    rates how similar the photograph is in that criterion on the rubric in ``LEVELS``. The
    specification's reference photograph is in every question's instructions, once. None of the
    six needs another's answer to be built, so they share one request; Python reads a criterion's
    similarity only when its Noul reaches its threshold.
    """
    reference, _asset = reference_asset(spec)
    questions: dict[str, Any] = {}
    for criterion in CRITERIA:
        questions[criterion] = Noul(
            instructions=(
                f"{context(reference)} Comparing the product in `photo` with the reference, "
                f"{DESCRIPTIONS[criterion]} differs visibly from the reference."
            )
        )
    for criterion in CRITERIA:
        questions[similarity_key(criterion)] = Score(
            instructions=(
                f"{context(reference)} Consider only {DESCRIPTIONS[criterion]}. How similar is "
                "the product in `photo` to the reference in this respect?"
            ),
            criteria=list(LEVELS),
        )
    return questions


def similarity_position(answer: Any) -> float:
    """A Score's ``score`` as a position from 0 (``different``) to 1 (``the_same``).

    This is where the answer sits along the rubric, not a measured difference: the cutoff that
    maps it to a verdict is chosen on ``validation`` and compared with it, nothing more.
    """
    return answer.score / (len(LEVELS) - 1)


def choose_noul_thresholds(
    results: Iterable[Mapping[str, Any]], golds: Iterable[Mapping[str, Any]]
) -> dict[str, float]:
    """One business threshold per criterion, chosen on validation by F1 and then frozen.

    The criteria differ in how easy a difference is to see, so each gets its own threshold
    rather than one shared cut-off.
    """
    results, golds = list(results), list(golds)
    return {
        criterion: select_threshold(
            [g[criterion] for g in golds],
            [r[criterion].noul for r in results],
            objective="f1",
        )
        for criterion in CRITERIA
    }


def choose_tolerance_cutoff(
    results: Iterable[Mapping[str, Any]], golds: Iterable[Mapping[str, Any]]
) -> float:
    """The similarity position at or above which a difference is within tolerance, chosen by F1.

    The pool is every difference that is really there (gold true) in the split: its Score
    answer's position, and whether its gold level is ``TOLERANCE`` or above (the positive class,
    a difference that ships).
    """
    within, positions = [], []
    for result, gold in zip(results, golds, strict=True):
        for criterion in CRITERIA:
            if gold[criterion]:
                within.append(gold["similarity"][criterion] >= TOLERANCE)
                positions.append(similarity_position(result[similarity_key(criterion)]))
    return select_threshold(within, positions, objective="f1")


def detected_difference_is_right(
    result: Mapping[str, Any], gold: Mapping[str, Any], criterion: str, cutoff: float
) -> bool:
    """Whether a detected difference lands on the right side of the tolerance cutoff.

    Right means: the answer reaches the cutoff exactly when the gold level is ``TOLERANCE`` or
    above. A detected difference that is not there (gold ``the_same``) is right only when its
    similarity reaches the cutoff, where it cannot fail the capture.
    """
    within = similarity_position(result[similarity_key(criterion)]) >= cutoff
    return within == (gold["similarity"][criterion] >= TOLERANCE)


def choose_gate(
    results: Iterable[Mapping[str, Any]],
    golds: Iterable[Mapping[str, Any]],
    thresholds: Mapping[str, float],
    cutoff: float,
    *,
    target_accuracy: float,
) -> tuple[float | None, int]:
    """Freeze the similarity confidence gate on validation, and count its candidates.

    The candidates are the detected differences (a Noul at or above its frozen threshold),
    because only their similarity is ever read. ``None`` means no cutoff reaches
    ``target_accuracy``, and every detected difference then goes to review.
    """
    right, confidence = [], []
    for result, gold in zip(results, golds, strict=True):
        for criterion in CRITERIA:
            if result[criterion].noul >= thresholds[criterion]:
                right.append(detected_difference_is_right(result, gold, criterion, cutoff))
                confidence.append(result[similarity_key(criterion)].confidence)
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
    """The settings frozen on validation: a threshold per criterion, a cutoff and a gate."""

    thresholds: Mapping[str, float]
    cutoff: float
    gate: float | None


@dataclass(frozen=True)
class Detected:
    """One difference Python reads as present, with what its Score said and what that is worth."""

    criterion: str
    noul: float
    level: int
    score: float
    confidence: float
    within_tolerance: bool
    confident: bool


@dataclass(frozen=True)
class Verdict:
    """What Python decided for one capture: ``pass``, ``fail`` or ``review``, with the reason.

    ``differences`` lists every detected difference and is kept for a review too, so a person
    sees what triggered it. A capture sent for a retake has no differences and no result,
    because no question was asked.
    """

    capture: str
    kind: str
    reason: str
    differences: tuple[Detected, ...]
    result: Any = field(default=None, repr=False, compare=False)


def precheck(capture: str, conditions: Mapping[str, Any]) -> Verdict | None:
    """The retake verdict for a capture outside the controlled imaging range, else ``None``.

    This runs before any question is built: a photograph taken under the wrong light cannot be
    compared with a reference taken under the right one, so Python sends it to review for a
    retake and spends no request on it. ``None`` means the capture is in range and is asked.
    """
    problem = imaging_problem(conditions)
    if problem is None:
        return None
    return Verdict(capture, REVIEW, RETAKE_REASON, ())


def decide(capture: str, result: Mapping[str, Any], policy: Policy) -> Verdict:
    """Compose the six answers about one capture into a verdict.

    A criterion counts as detected when its ``noul`` is at least its frozen threshold. No
    detected difference is a pass. A detected difference whose similarity confidence is at least
    the gate is trusted, and a trusted difference below the tolerance cutoff fails the capture
    whatever the others say. Otherwise any detected difference that is not trusted sends the
    capture to review, and a capture whose detected differences are all trusted and all within
    tolerance passes. A NaN confidence fails every comparison, so it is never trusted.
    """
    if policy.gate is not None and not 0.0 <= policy.gate <= 1.0:
        raise ValueError(f"the gate must be between 0 and 1, got {policy.gate!r}")
    if not 0.0 <= policy.cutoff <= 1.0:
        raise ValueError(f"the cutoff must be between 0 and 1, got {policy.cutoff!r}")
    differences = []
    for criterion in CRITERIA:
        noul = result[criterion].noul
        if not noul >= policy.thresholds[criterion]:
            continue
        similarity = result[similarity_key(criterion)]
        confident = policy.gate is not None and similarity.confidence >= policy.gate
        differences.append(
            Detected(
                criterion,
                noul,
                int(score_level(similarity)),
                similarity.score,
                similarity.confidence,
                similarity_position(similarity) >= policy.cutoff,
                confident,
            )
        )
    differences = tuple(differences)
    if not differences:
        return Verdict(capture, PASS, "no difference detected", differences, result)
    if any(d.confident and not d.within_tolerance for d in differences):
        reason = "a confident difference outside the tolerance"
        return Verdict(capture, FAIL, reason, differences, result)
    if policy.gate is None:
        return Verdict(capture, REVIEW, "no validated threshold", differences, result)
    if any(not d.confident for d in differences):
        return Verdict(capture, REVIEW, "confidence below the threshold", differences, result)
    reason = "every detected difference is within the tolerance"
    return Verdict(capture, PASS, reason, differences, result)


def queue_reviews(queue: ReviewQueue, verdicts: Iterable[Verdict]) -> Routed:
    """Submit every verdict that is a review to ``queue`` with its reason; nothing else happens.

    A pass or a fail writes nothing: no log entry, no message and no change to any system. The
    queued item keeps the capture identifier and the detected criteria with their most probable
    similarity levels (none for a retake, which asked nothing).
    """
    return fill_review_queue(
        queue,
        verdicts,
        needs_review=lambda v: v.kind == REVIEW,
        item=lambda v: {
            "capture": v.capture,
            "differences": {d.criterion: LEVEL_NAMES[d.level] for d in v.differences},
        },
        reason=lambda v: v.reason,
        answer=lambda v: v.result,
        key=lambda v: v.capture,
    )


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def photo_sheet(rows: Iterable[tuple[str, str, str]], *, width: int = 280) -> bytes:
    """PNG bytes of reference-and-photograph pairs, one pair per row, each with its caption above.

    ``rows`` are ``(caption, reference path, photo path)``. The sheet is only for looking at in
    the notebook; nothing sent to Jev comes from it.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("a photo sheet needs at least one pair")
    height = width * 3 // 4
    sheet = si.Canvas(2 * width + 24, max(280, len(rows) * (height + 24) + 8), "paper")
    for index, (caption, reference, photo) in enumerate(rows):
        top = index * (height + 24) + 4
        sheet.text(6, top, caption, "ink", 1)
        for column, path in enumerate((reference, photo)):
            picture = open_image(path)
            picture.thumbnail((width - 4, height))
            sheet.image.paste(picture, (column * (width + 12) + 6, top + 14))
    buffer = io.BytesIO()
    sheet.image.save(buffer, format="PNG")
    return buffer.getvalue()
