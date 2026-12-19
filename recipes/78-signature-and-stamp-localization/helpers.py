"""Visual judgments propose a region; Python decides whether to crop it and file the crop."""

from dataclasses import dataclass

from PIL import Image

from jev_cookbook import Box, Noul
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    noul_confidence,
    select_confidence_threshold,
)
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import (
    box_confidence,
    box_iou,
    crop_box,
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

NOUL_NAMES = ("present", "unique")
IOU_TARGET = 0.50
REVIEW = "review"
# The requested mark, worded so that only the intended region fits it.
TARGETS = {
    "signature": "the handwritten signature on the line labelled Approver",
    "stamp": "the rubber stamp that reads APPROVED",
}
# A pixel counts as ink when any channel is at or below this value; the paper is near white.
INK_LEVEL = 200
# The share of ink pixels a crop must hold before Python files it: an empty crop is no mark.
MIN_INK_SHARE = 0.01
# Where the fixed form template puts each mark (pixels on a 384 x 512 scan).
BASELINE_PIXELS = {
    "signature": (30, 378, 172, 418),
    "stamp": (220, 206, 356, 262),
}


@dataclass(frozen=True)
class Policy:
    presence: float
    box: float

    def __post_init__(self):
        if not 0.5 <= self.presence <= 1 or not 0 <= self.box <= 1:
            raise ValueError("invalid policy thresholds")


@dataclass(frozen=True)
class Observation:
    judgments: dict
    location: object | None


@dataclass(frozen=True)
class Outcome:
    status: str
    reason: str
    box: dict | None = None
    pixels: tuple | None = None
    ink_share: float | None = None


def request_data(fields, recipe_dir):
    """Use only the requested mark and an opaque, content-derived image reference."""
    asset = image_asset(fields["image"], root=recipe_dir)
    ref = image_reference(asset)
    state = {"document": ref, "requested_mark": TARGETS[fields["kind"]]}
    return state, {ref: asset}


def noul_questions():
    """The two independent propositions about one scanned document."""
    return {
        "present": Noul(
            instructions=(
                "The scanned document visibly contains the requested mark. A printed name, an "
                "empty signature line, a signature on a differently labelled line, or a stamp "
                "with a different word is not the requested mark."
            )
        ),
        "unique": Noul(
            instructions=(
                "Exactly one visible region of the document fits the description of the "
                "requested mark; there is no second equally plausible region that fits it."
            )
        ),
    }


def build_questions(state):
    """Independent questions about one document share a single request.

    The two propositions and the rectangle do not depend on one another's answers, so they are
    asked together. The Box describes the requested mark in its instructions (a Box has no
    criteria); Python decides afterwards whether the rectangle may be used.
    """
    return {
        **noul_questions(),
        "mark_box": Box(
            instructions=(
                f"Locate {state['requested_mark']} in the scanned document. Return the "
                "rectangle around its visible ink only, excluding printed text, the signature "
                "line itself, and any other signature or stamp."
            )
        ),
    }


def classify_noul(answer, gate):
    """Classify one proposition or abstain when its derived confidence is too low."""
    if noul_confidence([answer.noul])[0] < gate:
        return None
    return answer.noul > 0.5


def presence_disposition(judgments, gate):
    """Resolve absence or a presence review before any rectangle may be used."""
    present = classify_noul(judgments["present"], gate)
    if present is None:
        return Outcome(REVIEW, "confidence below the threshold")
    if not present:
        if judgments["unique"].noul > 0.5:
            return Outcome(REVIEW, "absence conflicts with uniqueness")
        return Outcome("absent", "requested mark judged absent")
    return None


def first_gate(judgments, threshold, *, ungated=None):
    """Use the same validation-selected probability bound for both propositions."""
    gate = noul_confidence([threshold])[0]
    blocked = presence_disposition(judgments, 0.0 if ungated == "present" else gate)
    if blocked is not None:
        return blocked
    decision = classify_noul(judgments["unique"], 0.0 if ungated == "unique" else gate)
    if decision is None:
        return Outcome(REVIEW, "confidence below the threshold")
    if not decision:
        return Outcome(REVIEW, "more than one region fits the request")
    return None


def image_decide(backend, state, questions, assets):
    """Check the aggregate image size before the request."""
    preflight_image_request(image_request_profile(state, questions, assets))
    return backend.decide(state, questions, assets=assets)


def observe(backend, fields, recipe_dir):
    """One request per document: the presence questions and the Box together."""
    state, assets = request_data(fields, recipe_dir)
    answers = image_decide(backend, state, build_questions(state), assets).answers
    judgments = {name: answers[name] for name in NOUL_NAMES}
    return Observation(judgments, answers["mark_box"])


def ink_share(crop):
    """The fraction of a crop's pixels that are ink rather than paper, counted exactly."""
    data = crop.convert("RGB").tobytes()
    if not data:
        return 0.0
    pixels = [data[i : i + 3] for i in range(0, len(data), 3)]
    return sum(min(pixel) <= INK_LEVEL for pixel in pixels) / len(pixels)


def route(observation, policy, image):
    """Reject first, then convert validated normalized edges, crop and check the crop."""
    blocked = first_gate(observation.judgments, policy.presence)
    if blocked is not None:
        return blocked
    answer = observation.location
    if answer is None:
        return Outcome(REVIEW, "box confidence unavailable")
    try:
        confidence = box_confidence(answer)
    except ValueError:
        return Outcome(REVIEW, "box confidence invalid")
    if confidence is None:
        return Outcome(REVIEW, "box confidence unavailable")
    if confidence < policy.box:
        return Outcome(REVIEW, "confidence below the threshold")
    try:
        box = normalized_box(answer.box)
        width, height = image.size
        left, top, right, bottom = normalized_to_pixels(box, width, height)
    except (TypeError, ValueError, KeyError):
        return Outcome(REVIEW, "box outside image bounds or invalid")
    if left >= right or top >= bottom:
        return Outcome(REVIEW, "box has no pixel area")
    share = ink_share(image.crop((left, top, right, bottom)))
    if share < MIN_INK_SHARE:
        return Outcome(REVIEW, "crop holds no ink", None, None, share)
    return Outcome("located", "all gates passed", box, (left, top, right, bottom), share)


def load_image(fields, recipe_dir):
    """Read the actual scan; do not trust dimensions supplied by a model."""
    with Image.open(resolve_asset_path(fields["image"], root=recipe_dir)) as image:
        return image.convert("RGB")


def simulate(example, observation, policy, recipe_dir, actions=None, reviews=None):
    """Append an explicitly simulated filing of the crop, or a review; nothing is sent."""
    actions = ActionLog() if actions is None else actions
    reviews = ReviewQueue() if reviews is None else reviews
    outcome = route(observation, policy, load_image(example.fields, recipe_dir))
    evidence = {name: answer.to_dict() for name, answer in observation.judgments.items()}
    if observation.location is not None:
        evidence["mark_box"] = observation.location.to_dict()
    if outcome.status == "located":
        actions.record(
            "simulate_attach_crop",
            {
                "example": example.id,
                "mark": example.fields["kind"],
                "pixels": outcome.pixels,
            },
            answer=evidence,
            rule="presence + unique + box confidence + bounds + ink in crop",
        )
    elif outcome.status == "review":
        reviews.submit({"example": example.id}, outcome.reason, answer=evidence)
    return outcome, actions, reviews


def answerable(label):
    return gold_box(label["target"]) is not None and label["unique"]


def success(outcome, label):
    target = gold_box(label["target"])
    if target is None:
        return outcome.status == "absent"
    if not answerable(label):
        return outcome.status == "review"
    return outcome.box is not None and box_iou(outcome.box, target) >= IOU_TARGET


def summarize(examples, outcomes, labels):
    """Score every example, including duplicated and absent marks."""
    pairs = [(outcomes[e.id], labels[e.id]) for e in examples]
    accepted = [out.status != "review" for out, _ in pairs]
    correct = [success(out, gold) for out, gold in pairs]
    selective = evaluate_outcomes(accepted, correct)
    spatial = localization_report(
        [gold["target"] for _, gold in pairs],
        [(out.status, out.box) for out, _ in pairs],
        iou_threshold=IOU_TARGET,
    )
    return spatial, {
        "N": len(pairs),
        "answered": sum(accepted),
        "reviewed": len(pairs) - sum(accepted),
        "crops_filed": sum(out.box is not None for out, _ in pairs),
        "task_success": sum(correct) / len(pairs),
        "wrong_crops": sum(out.box is not None and not success(out, gold) for out, gold in pairs),
        "abstention": 1 - selective.coverage,
        "coverage": selective.coverage,
        "answered_accuracy": selective.accuracy,
        "answered_risk": selective.risk,
    }


def noul_gold(label):
    """Read the two concern labels independently of the inference state."""
    return {
        "present": gold_box(label["target"]) is not None,
        "unique": label["unique"],
    }


def select_noul_gate(examples, observations, labels):
    """Fit one confidence floor over both independent validation judgments."""
    if not examples or any(e.split != "validation" for e in examples):
        raise ValueError("policy selection requires only validation examples")
    probabilities, correct = [], []
    for example in examples:
        for name, expected in noul_gold(labels[example.id]).items():
            probability = observations[example.id].judgments[name].noul
            probabilities.append(probability)
            correct.append((probability > 0.5) == expected)
    return select_confidence_threshold(correct, noul_confidence(probabilities), min_coverage=0.7)


def box_selection_rows(examples, observations, presence):
    """Yield only proposals eligible for confidence calibration."""
    for example in examples:
        seen = observations[example.id]
        if first_gate(seen.judgments, presence) is not None:
            continue
        if seen.location is not None and seen.location.confidence is not None:
            yield example, seen.location


def select_policy(examples, observations, labels):
    """Freeze presence before selecting the Box gate from eligible validation proposals."""
    presence = (1 + select_noul_gate(examples, observations, labels)) / 2
    confidences, correct = [], []
    for example, box in box_selection_rows(examples, observations, presence):
        gold = labels[example.id]
        confidences.append(box.confidence)
        correct.append(
            answerable(gold) and box_iou(box.box, gold_box(gold["target"])) >= IOU_TARGET
        )
    if not confidences:
        raise ValueError("no eligible validation boxes with confidence; cannot freeze a Box gate")
    threshold = select_confidence_threshold(correct, confidences, min_coverage=0.5)
    return Policy(presence, threshold)


def measure_noul_gates(examples, observations, policy):
    """Remove each gate in turn and count changes on the original validation judgments."""
    if not examples or any(example.split != "validation" for example in examples):
        raise ValueError("gate ablation requires only validation examples")

    def disposition(outcome):
        return outcome.status if outcome is not None else "localize"

    rows = [observations[example.id].judgments for example in examples]
    full = [disposition(first_gate(judgments, policy.presence)) for judgments in rows]
    results = {}
    for name in NOUL_NAMES:
        changed, total = [0, 0], [0, 0]
        for judgments, original in zip(rows, full, strict=True):
            side = judgments[name].noul > 0.5
            without = first_gate(judgments, policy.presence, ungated=name)
            total[side] += 1
            changed[side] += disposition(without) != original
        results[name] = tuple(zip(changed, total, strict=True))
    return results


def baseline(fields, size):
    """A frozen form-template locator has no image interpretation or abstention."""
    width, height = size
    left, top, right, bottom = BASELINE_PIXELS[fields["kind"]]
    box = normalized_box(
        {
            "left": left / width,
            "top": top / height,
            "right": right / width,
            "bottom": bottom / height,
        }
    )
    return Outcome("located", "fixed form-template coordinates", box)


def show_location(fields, recipe_dir, outcome):
    """Annotated scan and the actual crop, displayed with the cookbook's figure style."""
    from matplotlib.figure import Figure

    image = load_image(fields, recipe_dir)
    fig = Figure(figsize=(9, 5), layout="constrained")
    full, close = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1]})
    overlay = draw_boxes(image, {"proposed mark": outcome.box}) if outcome.box else image
    fig.suptitle(f"Requested: {fields['target']}")
    full.imshow(overlay)
    full.set_title("Scan")
    full.axis("off")
    if outcome.box:
        close.imshow(crop_box(image, outcome.box))
        close.set_title("Crop Python filed")
    else:
        close.text(0.5, 0.5, outcome.reason, ha="center", va="center", wrap=True)
        close.set_title("Nothing filed")
    close.axis("off")
    return fig
