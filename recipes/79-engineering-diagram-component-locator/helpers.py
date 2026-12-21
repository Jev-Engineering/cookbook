"""Python's half of recipe 79: the request Jev sees, the questions and the rules.

Jev answers three narrow questions about one drawn engineering diagram: is the named component
there, is it the only symbol that fits its kind and tag, and where is it. Python decides whether
the rectangle may be used, converts its normalized edges to pixels, draws the annotation and
records it in a simulated markup log. The fixture generator, the notebook and the tests all load
this file with ``jev_cookbook.load_helpers``, so the drawings, the questions and the rules come
from one place.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Box, BoxAnswer, Noul, NoulAnswer, Provenance
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    noul_confidence,
    select_confidence_threshold,
    selective_curve,
)
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import (
    box_confidence,
    box_iou,
    draw_boxes,
    gold_box,
    image_asset,
    image_reference,
    image_request_profile,
    localization_report,
    normalized_box,
    normalized_to_pixels,
    preflight_image_request,
    resolve_asset_path,
)

# No ``from __future__ import annotations`` here: load_helpers removes this module from
# ``sys.modules``, so typing.get_type_hints cannot resolve postponed annotations on a dataclass.

# The recipe folder. The image paths in fixtures/inputs.jsonl are relative to it.
ROOT = Path(__file__).resolve().parent

LOCATED, ABSENT, REVIEW = "located", "absent", "review"  # what localization_report counts
NOUL_NAMES = ("present", "unique")
IOU_TARGET = 0.50
# The component kinds a request may name. Python owns this list; a fixture naming anything else
# is refused before a request is built.
KINDS = ("gate valve", "check valve", "pressure gauge", "flange")
# The review reason when validation offered no feasible cut for a gate: nothing may be settled or
# located without one. It is not a confidence comparison, so it is not the gate's own reason.
NO_GATE_REASON = "no feasible validation gate"


@dataclass(frozen=True)
class Policy:
    """The two settings frozen on validation: the Noul probability bound and the Box gate.

    ``noul`` is the probability bound ``(1 + g) / 2`` of the Noul confidence gate ``g``: a Noul
    answer is settled only when its probability is at or above ``noul`` or at or below
    ``1 - noul``. ``box`` is the lowest Box confidence whose rectangle may be used.

    ``None`` means validation offered no feasible cut for that gate (no samples, or no
    threshold at which every settled validation answer is right). It is a conservative
    fallback, never a number: a Noul gate of ``None`` settles nothing, so every drawing goes to
    review, and a Box gate of ``None`` uses no rectangle, so a drawing that would have been
    located goes to review instead.
    """

    noul: float | None
    box: float | None

    def __post_init__(self):
        if self.noul is not None and not 0.5 <= self.noul <= 1:
            raise ValueError("invalid policy thresholds")
        if self.box is not None and not 0 <= self.box <= 1:
            raise ValueError("invalid policy thresholds")

    @property
    def noul_gate(self) -> float | None:
        """The confidence ``|2p - 1|`` a Noul answer needs, or ``None`` with no frozen bound."""
        return None if self.noul is None else noul_confidence([self.noul])[0]

    @property
    def noul_text(self) -> str:
        """The frozen Noul gate as the notebook prints it."""
        if self.noul is None:
            return "Noul confidence gate=none (no feasible validation cut: all go to review)"
        return f"Noul confidence gate={self.noul_gate:.2f} (probability bound {self.noul:.2f})"

    @property
    def box_text(self) -> str:
        """The frozen Box gate as the notebook prints it."""
        if self.box is None:
            return "Box confidence gate=none (no feasible validation cut: no rectangle is used)"
        return f"Box confidence gate={self.box:.2f}"


@dataclass(frozen=True)
class Observation:
    """The typed answers of the one request about one drawing."""

    judgments: dict
    location: Any


@dataclass(frozen=True)
class Outcome:
    """What Python decided: a rectangle (normalized and in pixels), an absence, or a review."""

    status: str
    reason: str
    box: dict | None = None
    pixels: tuple | None = None

    @property
    def report_pair(self) -> tuple:
        """The pair ``jev_cookbook.vision.localization_report`` takes for this example."""
        return (self.status, self.box)


def request_data(fields: dict, recipe_dir: Path = ROOT) -> tuple[dict, dict]:
    """``(state, assets)`` for one example: the drawing's reference, the kind and the tag.

    The fixture names the image by a path relative to the recipe; Python loads it with
    ``image_asset`` and puts its content-derived reference in the state once, so the request
    carries one copy of the picture. The drawing number, the path and the gold label stay with
    Python.
    """
    if fields["kind"] not in KINDS:
        raise ValueError(f"unknown component kind {fields['kind']!r}")
    asset = image_asset(fields["image"], root=recipe_dir)
    reference = image_reference(asset)
    state = {"drawing": reference, "kind": fields["kind"], "tag": fields["tag"]}
    return state, {reference: asset}


def noul_questions() -> dict:
    """The two independent propositions about one drawing, each worded so that yes is acted on."""
    return {
        "present": Noul(
            instructions=(
                "The engineering diagram in `drawing` shows a symbol of the component kind in "
                "`kind` whose tag label reads exactly the text in `tag`."
            )
        ),
        "unique": Noul(
            instructions=(
                "Exactly one symbol in the engineering diagram in `drawing` is of the component "
                "kind in `kind` and carries the tag in `tag`; no second symbol matches both the "
                "kind and the tag."
            )
        ),
    }


def build_questions(state: dict) -> dict:
    """Independent questions about one drawing share a single request.

    The two propositions and the rectangle do not depend on one another's answers, so they are
    asked together. The Box describes the concrete target in its instructions (a Box has no
    criteria), naming both the kind and the tag so that only one symbol fits; Python decides
    afterwards whether the rectangle may be used.
    """
    return {
        **noul_questions(),
        "component_box": Box(
            instructions=(
                f"Locate the single {state['kind']} symbol tagged {state['tag']!r} in the "
                "engineering diagram. Return the rectangle around the symbol itself, excluding "
                "its tag label and the pipe line on either side of it."
            )
        ),
    }


def image_decide(backend, state: dict, questions: dict, assets: dict):
    """Check the aggregate image size before the request."""
    preflight_image_request(image_request_profile(state, questions, assets))
    return backend.decide(state, questions, assets=assets)


def observe(backend, fields: dict, recipe_dir: Path = ROOT) -> Observation:
    """One request per drawing: the two Noul propositions and the Box together."""
    state, assets = request_data(fields, recipe_dir)
    answers = image_decide(backend, state, build_questions(state), assets).answers
    return Observation({name: answers[name] for name in NOUL_NAMES}, answers["component_box"])


def classify_noul(answer, gate: float):
    """``True`` or ``False`` for one proposition, or ``None`` when its confidence is below gate."""
    if noul_confidence([answer.noul])[0] < gate:
        return None
    return answer.noul > 0.5


def first_gate(judgments: dict, bound: float | None, *, ungated: str | None = None):
    """Settle presence and uniqueness before any rectangle may be used.

    Returns an ``Outcome`` when the drawing is decided here (absent, or a review), or ``None``
    when the rectangle may be checked next. ``bound`` is the frozen probability bound, or
    ``None`` when validation offered no feasible one: nothing is settled then, so the drawing
    goes to review. The gate named by ``ungated`` is removed (gate 0), which the notebook uses to
    measure what each gate changes.
    """
    if bound is None:
        return Outcome(REVIEW, NO_GATE_REASON)
    gate = noul_confidence([bound])[0]
    present = classify_noul(judgments["present"], 0.0 if ungated == "present" else gate)
    if present is None:
        return Outcome(REVIEW, "confidence below the threshold")
    if not present:
        if judgments["unique"].noul > 0.5:
            return Outcome(REVIEW, "absence conflicts with a unique match")
        return Outcome(ABSENT, "component judged absent")
    unique = classify_noul(judgments["unique"], 0.0 if ungated == "unique" else gate)
    if unique is None:
        return Outcome(REVIEW, "confidence below the threshold")
    if not unique:
        return Outcome(REVIEW, "more than one symbol fits the kind and tag")
    return None


def to_pixels(edges, size: tuple) -> tuple:
    """Validated normalized edges to ``(box, (left, top, right, bottom))`` in pixels.

    Raises ``ValueError`` for a reversed, empty, nonfinite or out-of-image rectangle, or for
    image dimensions that are not positive integers; nothing is clamped into a plausible box.
    """
    box = normalized_box(edges)
    width, height = size
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("invalid image dimensions")
    left, top, right, bottom = normalized_to_pixels(box, width, height)
    if left >= right or top >= bottom:
        raise ValueError("box has no pixel area")
    return box, (left, top, right, bottom)


def use_box(answer, threshold: float | None, size: tuple) -> Outcome:
    """Accept a rectangle only with a reported confidence at or above ``threshold``.

    With no frozen threshold (``None``: validation offered no feasible cut) no rectangle is
    used, whatever its confidence.
    """
    if threshold is None:
        return Outcome(REVIEW, NO_GATE_REASON)
    if answer is None:
        return Outcome(REVIEW, "box answer missing")
    try:
        confidence = box_confidence(answer)
    except ValueError:
        return Outcome(REVIEW, "box confidence invalid")
    if confidence is None:
        return Outcome(REVIEW, "box confidence unavailable")
    if confidence < threshold:
        return Outcome(REVIEW, "confidence below the threshold")
    try:
        box, pixels = to_pixels(answer.box, size)
    except (TypeError, ValueError, KeyError):
        return Outcome(REVIEW, "box outside image bounds or invalid")
    return Outcome(LOCATED, "all gates passed", box, pixels)


def route(observation: Observation, policy: Policy, size: tuple) -> Outcome:
    """Presence and uniqueness first, then the Box gate, then the pixel conversion."""
    blocked = first_gate(observation.judgments, policy.noul)
    if blocked is not None:
        return blocked
    return use_box(observation.location, policy.box, size)


def box_only(observation: Observation, policy: Policy, size: tuple) -> Outcome:
    """The baseline without the Noul answers: the frozen Box gate alone decides.

    It reads the same stored answer to the same three-question request as ``route`` and ignores
    the two Noul answers; it makes no second request. It has no presence or uniqueness check,
    so it never answers absent: a confident rectangle around a decoy is used as if it were the
    component.
    """
    return use_box(observation.location, policy.box, size)


def dimensions(fields: dict, recipe_dir: Path = ROOT) -> tuple:
    """Read the actual image dimensions; never trust a size supplied by a model."""
    with Image.open(resolve_asset_path(fields["image"], root=recipe_dir)) as image:
        return image.size


def open_image(fields: dict, recipe_dir: Path = ROOT) -> Image.Image:
    """The drawing as an RGB Pillow image to draw on."""
    with Image.open(resolve_asset_path(fields["image"], root=recipe_dir)) as picture:
        return picture.convert("RGB")


def annotate(image: Image.Image, outcome: Outcome, tag: str) -> Image.Image:
    """Draw the located rectangle on a copy of the drawing; any other outcome draws nothing."""
    if outcome.status != LOCATED:
        return image.copy()
    return draw_boxes(image, {tag: outcome.box})


def evidence(observation: Observation) -> dict:
    """Every typed answer of the request, kept with the markup or the review."""
    kept = {name: answer.to_dict() for name, answer in observation.judgments.items()}
    if observation.location is not None:
        kept["component_box"] = observation.location.to_dict()
    return kept


def mark_up(example, observation, policy, recipe_dir=ROOT, markups=None, reviews=None):
    """Decide one drawing and write the simulated result; nothing touches a real drawing.

    A located component is recorded in the ``ActionLog`` as a proposed markup with its pixel
    rectangle (``executed=False``); a review goes to the ``ReviewQueue`` with its reason; a
    confident absence writes nothing, because nothing was found to mark.
    """
    markups = ActionLog() if markups is None else markups
    reviews = ReviewQueue() if reviews is None else reviews
    outcome = route(observation, policy, dimensions(example.fields, recipe_dir))
    if outcome.status == LOCATED:
        markups.record(
            "annotate_drawing",
            {
                "example": example.id,
                "drawing": example.fields["drawing"],
                "kind": example.fields["kind"],
                "tag": example.fields["tag"],
                "pixels": list(outcome.pixels),
            },
            answer=evidence(observation),
            rule="presence + unique + box confidence + bounds",
        )
    elif outcome.status == REVIEW:
        reviews.submit(
            {"example": example.id, "drawing": example.fields["drawing"]},
            outcome.reason,
            answer=evidence(observation),
        )
    return outcome, markups, reviews


def noul_gold(label: dict) -> dict:
    """The two proposition labels, read from the gold label alone."""
    return {"present": gold_box(label["target"]) is not None, "unique": label["unique"]}


def success(outcome: Outcome, label: dict) -> bool:
    """Absent for an absent component, review for an ambiguous one, else IoU >= ``IOU_TARGET``."""
    target = gold_box(label["target"])
    if target is None:
        return outcome.status == ABSENT
    if not label["unique"]:
        return outcome.status == REVIEW
    return outcome.box is not None and box_iou(outcome.box, target) >= IOU_TARGET


def cut_feasible(correct, confidence) -> bool:
    """Whether some confidence threshold leaves every answered validation item right.

    It is the test ``select_confidence_threshold(..., target_accuracy=1.0)`` applies before it
    raises, asked first so that no feasible cut (or no items at all) is a decision here, not an
    exception that stops the lesson.
    """
    if not len(correct):
        return False
    return bool((selective_curve(correct, confidence).accuracy >= 1.0).any())


def select_noul_bound(examples, observations, labels) -> float | None:
    """One confidence gate over both validation propositions, returned as a probability bound.

    ``target_accuracy=1.0`` picks the lowest gate at which every settled validation proposition
    is right, so the gate is as permissive as the validation answers allow. Only validation
    examples may fit it. With no examples, or no gate at which every settled proposition is
    right, there is nothing honest to freeze: the result is ``None`` and nothing will be settled.
    """
    if any(e.split != "validation" for e in examples):
        raise ValueError("policy selection requires only validation examples")
    probabilities, correct = [], []
    for example in examples:
        for name, expected in noul_gold(labels[example.id]).items():
            probability = observations[example.id].judgments[name].noul
            probabilities.append(probability)
            correct.append((probability > 0.5) == expected)
    if not probabilities:
        return None
    confidence = noul_confidence(probabilities)
    if not cut_feasible(correct, confidence):
        return None
    gate = select_confidence_threshold(correct, confidence, target_accuracy=1.0)
    return (1 + gate) / 2


def box_selection_rows(examples, observations, bound: float):
    """Validation rectangles the frozen Noul rule lets through and that report a confidence."""
    for example in examples:
        seen = observations[example.id]
        if first_gate(seen.judgments, bound) is not None:
            continue
        if seen.location is not None and box_confidence(seen.location) is not None:
            yield example, seen.location


def select_policy(examples, observations, labels) -> Policy:
    """Freeze the Noul bound first, then the Box gate over the rectangles that bound lets through.

    A rectangle counts as right when its component is present and unique and its IoU with the
    gold box is at least ``IOU_TARGET``; ``target_accuracy=1.0`` picks the lowest Box confidence
    at which every eligible validation rectangle is right.

    A gate with no feasible cut stays ``None`` in the returned ``Policy``: no validation
    samples or no Noul bound freezes ``Policy(None, None)``, which settles nothing; a Noul
    bound with no eligible rectangle, or none right at any confidence, freezes
    ``Policy(bound, None)``, which still answers absent but uses no rectangle. Either way a
    drawing that would have been located goes to review, never to a rectangle.
    """
    bound = select_noul_bound(examples, observations, labels)
    if bound is None:
        return Policy(None, None)
    confidences, correct = [], []
    for example, box in box_selection_rows(examples, observations, bound):
        gold = labels[example.id]
        target = gold_box(gold["target"])
        confidences.append(box.confidence)
        correct.append(
            target is not None and gold["unique"] and box_iou(box.box, target) >= IOU_TARGET
        )
    if not cut_feasible(correct, confidences):
        return Policy(bound, None)
    threshold = select_confidence_threshold(correct, confidences, target_accuracy=1.0)
    return Policy(bound, threshold)


def gate_effect(name: str, policy: Policy, size: tuple, grid=None) -> dict:
    """Run the rule over a probability grid for one Noul, with its gate frozen and removed.

    Every reply that is not varied is held at the most confident answer it can give, so that
    whatever bound validation froze (up to 1.0) passes it and only the named gate can act: the
    rectangle at confidence 1.0, the other statement at probability 1.0 or 0.0. For the
    uniqueness grid, presence is held at a yes. For the presence grid, uniqueness is held at the
    answer that agrees with the side of 0.5 the presence probability is on (1.0 above, 0.0 at or
    below), so a presence no is never turned into a conflict by the held value. A Box gate of
    ``None`` is replaced by 0 here, so that the rectangle never hides the Noul gate being
    measured. Returns, for each side of the business threshold 0.5, the
    ``(probability, ungated status, gated status)`` triples whose status changes; with no frozen
    Noul bound there is no gate to remove and both lists are empty.
    """
    if name not in NOUL_NAMES:
        raise ValueError(f"unknown proposition {name!r}")
    changed = {"above": [], "at_or_below": []}
    if policy.noul is None:
        return changed
    grid = [step / 100 for step in range(101)] if grid is None else grid
    measured = Policy(policy.noul, 0.0 if policy.box is None else policy.box)
    held = BoxAnswer(
        {"top": 0.25, "bottom": 0.5, "left": 0.25, "right": 0.5}, 1.0, Provenance.synthetic()
    )
    for p in grid:
        if name == "present":
            judgments = {"unique": NoulAnswer(1.0 if p > 0.5 else 0.0, Provenance.synthetic())}
        else:
            judgments = {"present": NoulAnswer(1.0, Provenance.synthetic())}
        judgments[name] = NoulAnswer(p, Provenance.synthetic())
        gated = route(Observation(judgments, held), measured, size).status
        blocked = first_gate(judgments, measured.noul, ungated=name)
        ungated = (
            blocked.status if blocked is not None else use_box(held, measured.box, size).status
        )
        if gated != ungated:
            changed["above" if p > 0.5 else "at_or_below"].append((p, ungated, gated))
    return changed


def zero_effect_note(name: str, side: str, policy: Policy) -> str:
    """Why the named gate changes nothing on one side of 0.5, from the gate that was frozen.

    A zero is not always forced by the rule: the frozen gate itself may be 0 (a learned zero) or
    absent (no feasible validation cut), and a gate above 0 can still miss every grid point on
    one side. Only a no on uniqueness is already a review without its gate.
    """
    if name not in NOUL_NAMES:
        raise ValueError(f"unknown proposition {name!r}")
    if side not in ("above", "at_or_below"):
        raise ValueError(f"unknown side {side!r}")
    if policy.noul is None:
        return (
            f"The {name} gate has no frozen value, because validation offered no feasible cut: "
            "nothing is settled, so there is no gate to remove."
        )
    if policy.noul <= 0.5:
        return (
            f"The frozen {name} gate is 0 (probability bound 0.50), so it settles every answer "
            "and removing it changes nothing."
        )
    if name == "unique" and side == "at_or_below":
        return (
            "The zero at p <= 0.5 is forced by the rule, not by the frozen uniqueness gate: "
            "without it a no on uniqueness already goes to review, so removing it cannot "
            "change that outcome."
        )
    return (
        f"No grid probability on this side falls inside the {name} band at the frozen bound "
        f"{policy.noul:.2f}, so removing the {name} gate changes nothing here."
    )


def summarize(examples, outcomes, labels) -> tuple:
    """Score every example, absent and ambiguous components included, through the shared report.

    Coverage, answered accuracy and answered risk are measured from what the rule actually did:
    an example is answered when its outcome is not a review. When nothing was answered the
    accuracy and risk are ``None`` (undefined), never NaN and never a made-up zero.
    """
    pairs = [(outcomes[e.id], labels[e.id]) for e in examples]
    if not pairs:
        raise ValueError("nothing to score: the split has no examples")
    accepted = [out.status != REVIEW for out, _ in pairs]
    correct = [success(out, gold) for out, gold in pairs]
    selective = evaluate_outcomes(accepted, correct)
    spatial = localization_report(
        [gold["target"] for _, gold in pairs],
        [out.report_pair for out, _ in pairs],
        iou_threshold=IOU_TARGET,
    )
    answered = sum(accepted)
    return spatial, {
        "N": len(pairs),
        "answered": answered,
        "reviewed": len(pairs) - answered,
        "task_success": sum(correct) / len(pairs),
        "coverage": selective.coverage,
        "answered_accuracy": selective.accuracy if answered else None,
        "answered_risk": selective.risk if answered else None,
    }


def noul_report(examples, observations, labels, policy: Policy) -> dict:
    """Per proposition: how many statements the frozen gate settled, and how many were right.

    A statement is settled when its probability is at or beyond the frozen bound on either side
    (``classify_noul``) and abstained otherwise; accuracy is over the settled statements only and
    ``None`` when none was settled. With no frozen bound nothing is settled. Pass validation
    examples for a selection step and test examples for the held-out report; never mix them.
    """
    gate = None if policy.noul is None else noul_confidence([policy.noul])[0]
    total = len(examples)
    report = {}
    for name in NOUL_NAMES:
        settled = correct = 0
        for example in examples:
            verdict = None
            if gate is not None:
                verdict = classify_noul(observations[example.id].judgments[name], gate)
            if verdict is None:
                continue
            settled += 1
            correct += int(verdict == noul_gold(labels[example.id])[name])
        report[name] = {
            "N": total,
            "settled": settled,
            "abstained": total - settled,
            "correct": correct,
            "accuracy": correct / settled if settled else None,
            "abstention_rate": (total - settled) / total if total else None,
        }
    return report


ERROR_KINDS = ("wrong_box", "false_positive", "false_absence", "duplicate_answered")


def answered_errors(examples, outcomes, labels) -> dict:
    """The ids of answered drawings that were wrong, by kind; a review is never an error here.

    ``false_positive``: a rectangle located on a component the gold label says is absent.
    ``false_absence``: answered absent while the component is on the drawing.
    ``duplicate_answered``: a rectangle used where two symbols fit, which only a review settles.
    ``wrong_box``: a rectangle on a unique component whose IoU with the gold box is too low.
    """
    errors = {kind: [] for kind in ERROR_KINDS}
    for example in examples:
        outcome, label = outcomes[example.id], labels[example.id]
        if outcome.status == REVIEW or success(outcome, label):
            continue
        if gold_box(label["target"]) is None:
            kind = "false_positive"
        elif outcome.status == ABSENT:
            kind = "false_absence"
        elif not label["unique"]:
            kind = "duplicate_answered"
        else:
            kind = "wrong_box"
        errors[kind].append(example.id)
    return errors


def error_boxes(outcome: Outcome, label: dict) -> dict:
    """The rectangles to draw for an answered error: ``Used``, and ``Gold`` when there is one.

    ``draw_boxes`` normalizes every box it is given, so an absent gold target (a located
    rectangle on a component that is not there) is left out instead of being passed as ``None``.
    """
    boxes = {}
    if outcome.box is not None:
        boxes["Used"] = outcome.box
    target = gold_box(label["target"])
    if target is not None:
        boxes["Gold"] = target
    return boxes
