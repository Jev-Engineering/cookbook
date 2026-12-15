"""Bounded selection of externally supplied features; exact policy lives in Python.

The Bernoulli Naive Bayes and train-majority comparison follow recipe 35's pattern.
No fixture or fitted model is imported from that recipe.
"""

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from jev_cookbook import Noul, Score
from jev_cookbook.evaluation import (
    accuracy,
    noul_confidence,
    select_confidence_threshold,
    select_threshold,
)

SEED = 53
ALPHA = 1.0
MAX_VALIDATION_EVALUATIONS = 16
FEATURE35 = (
    "mentions_price",
    "expresses_frustration",
    "requests_refund_or_cancellation",
    "mentions_competitor",
    "reports_technical_issue",
    "expresses_satisfaction",
)
SCORE_FEATURE = "detail"
SCORE_CUT = 1.0  # rubric midpoint, fixed before selection, not fitted
REVIEW = "review"


def candidate_definitions():
    """Read externally supplied definitions from the first train input only.

    The first input is deliberately train. Neither test bytes nor labels are read.
    The generator supplies definitions explicitly and never calls this convenience loader.
    """
    with (Path(__file__).parent / "fixtures/inputs.jsonl").open(encoding="utf-8") as stream:
        first = json.loads(stream.readline())
    if first["split"] != "train":
        raise ValueError("first input must be train")
    return first["fields"]["candidate_features"]


def build_questions(definitions=None):
    """Independent statements and one verbal rubric, sent in a single request."""
    definitions = candidate_definitions() if definitions is None else definitions
    if tuple(definitions) != (*FEATURE35, SCORE_FEATURE):
        raise ValueError("candidate universe must match the supplied closed feature manifest")
    questions = {}
    for name, spec in definitions.items():
        if name in FEATURE35 and spec["type"] == "noul":
            questions[name] = Noul(instructions=spec["instructions"])
        elif name == SCORE_FEATURE and spec["type"] == "score":
            if len(spec["criteria"]) != 3 or any(not s.strip() for s in spec["criteria"]):
                raise ValueError("all three Score levels need verbal definitions")
            questions[name] = Score(instructions=spec["instructions"], criteria=spec["criteria"])
        else:
            raise ValueError("unsupported supplied feature type")
    return questions


def build_state(fields):
    """Only the text is judged; identifiers, definitions and gold remain in Python."""
    return {"text": fields["text"]}


@dataclass(frozen=True)
class Row:
    ident: str
    split: str
    fields: dict[str, Any]
    gold: dict[str, Any]
    answers: Any


class SplitReader:
    """Read only a split's byte spans; test needs the exact frozen study token.

    split_index.json carries offsets, counts and per-span hashes, never labels or text.
    _read_span seeks directly to the requested span, so loading train/validation does
    not parse or read held-out input/label bytes. The backend's replay inventory is
    loaded by the shared backend, but test requests are never decided until release.
    This is an accidental-leakage guard, not a security sandbox against hostile Python.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root / "split_index.json").read_text("utf-8"))
        self._permit = None
        self._test_used = False
        self.accesses = []

    def counts(self):
        return {split: entry["count"] for split, entry in self.index.items()}

    def _read_span(self, split, file):
        span = self.index[split][file]
        with (self.root / "fixtures" / file).open("rb") as stream:
            stream.seek(span["start"])
            raw = stream.read(span["length"])
        if hashlib.sha256(raw).hexdigest() != span["sha256"]:
            raise ValueError("fixture span hash differs from split_index.json")
        return [json.loads(line) for line in raw.splitlines()]

    def read(self, split, backend, definitions, *, frozen=None):
        if split not in self.index:
            raise ValueError("unknown split")
        if split == "test":
            if frozen is None or frozen is not self._permit:
                raise RuntimeError("test access requires this reader's frozen study")
            if (
                hashlib.sha256(json.dumps(definitions, sort_keys=True).encode()).hexdigest()
                != frozen.candidate_digest
            ):
                raise ValueError("frozen candidate definitions differ")
            if self._test_used:
                raise RuntimeError("test split already evaluated")
            # Consume before IO or backend decisions: a failed attempt cannot be retried
            # after seeing a partial test sample and selecting a different policy.
            self._test_used = True
        self.accesses.append(split)
        inputs = self._read_span(split, "inputs.jsonl")
        labels = {r["id"]: r["label"] for r in self._read_span(split, "labels.jsonl")}
        questions = build_questions(definitions)
        result = []
        for example in inputs:
            if example["split"] != split or example["fields"]["candidate_features"] != definitions:
                raise ValueError("split or candidate definition drift")
            answers = backend.decide(build_state(example["fields"]), questions)
            result.append(
                Row(example["id"], split, example["fields"], labels[example["id"]], answers)
            )
        return tuple(result)

    def release(self, frozen):
        if self._permit is not None or not isinstance(frozen, FrozenStudy):
            raise RuntimeError("reader release requires a fresh frozen study")
        self._permit = frozen


@dataclass(frozen=True)
class Trial:
    unit: int
    stage: str
    configuration: tuple[str, ...]
    value: float | None


class ValidationBudget:
    """Reserve before computation; failures spend their unit and never refund it."""

    def __init__(self, maximum):
        if type(maximum) is not int or maximum < 0:
            raise ValueError("budget must be a nonnegative integer")
        self.maximum = maximum
        self.spent = 0
        self.ledger = []

    def evaluate(self, stage, configuration, function):
        if self.spent >= self.maximum:
            raise RuntimeError("validation budget exhausted")
        self.spent += 1
        self.ledger.append(Trial(self.spent, stage, tuple(configuration), None))
        value = float(function())
        self.ledger[-1] = Trial(self.spent, stage, tuple(configuration), value)
        return value


def select_feature_threshold(gold, probabilities):
    """Validation-only F1 business threshold, distinct from the confidence diagnostic."""
    return select_threshold(gold, probabilities, objective="f1")


def select_diagnostic_gate(correct, confidence):
    """Pooled uncertainty diagnostic, never a classifier feature or abstention gate."""
    return select_confidence_threshold(correct, confidence, min_coverage=0.8)


def confidence_outcome(probability, confidence_gate):
    """A diagnostic review does not remove the bit from a classifier's input."""
    if not 0 <= probability <= 1 or not 0 <= confidence_gate <= 1:
        raise ValueError("probability and confidence_gate must lie in [0, 1]")
    if noul_confidence([probability])[0] < confidence_gate:
        return REVIEW, "confidence below the threshold"
    return "confident", "confidence at or above the threshold"


def vector(row, thresholds, score_cut):
    if not 0 <= score_cut <= 2:
        raise ValueError("score cutoff outside the supplied rubric")
    if set(row.answers) != {*FEATURE35, SCORE_FEATURE}:
        raise ValueError("answer must contain exactly the supplied candidate features")
    bits = []
    for name, threshold in zip(FEATURE35, thresholds, strict=True):
        p = row.answers[name].noul
        if not 0 <= p <= 1 or not 0 <= threshold <= 1:
            raise ValueError("probability or threshold outside [0, 1]")
        bits.append(p >= threshold)
    score = row.answers[SCORE_FEATURE].score
    if not 0 <= score <= 2:
        raise ValueError("score outside the supplied rubric")
    return (*bits, score >= score_cut)


@dataclass(frozen=True)
class Model:
    features: tuple[str, ...]
    # Each tuple belongs to False, True in that order; nested tuples are immutable.
    priors: tuple[float, ...]
    likelihoods: tuple[tuple[float, ...], ...]


def fit_classifier(rows, thresholds, features, *, score_cut, alpha):
    """Bernoulli NB with Laplace smoothing; accepts train rows only."""
    if not rows or any(row.split != "train" for row in rows):
        raise ValueError("classifier fitting requires nonempty train data only")
    universe = (*FEATURE35, SCORE_FEATURE)
    if not features or len(set(features)) != len(features) or not set(features) <= set(universe):
        raise ValueError("feature subset must be nonempty and inside supplied universe")
    positions = [universe.index(name) for name in features]
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("smoothing must be finite and positive")
    vectors = [vector(row, thresholds, score_cut) for row in rows]
    targets = [row.gold["follow_up"] for row in rows]
    priors, likelihoods = [], []
    for target in (False, True):
        selected = [v for v, y in zip(vectors, targets, strict=True) if y is target]
        if not selected:
            raise ValueError("train must contain both target classes")
        priors.append(len(selected) / len(rows))
        likelihoods.append(
            tuple(
                (sum(v[j] for v in selected) + alpha) / (len(selected) + 2 * alpha)
                for j in positions
            )
        )
    return Model(tuple(features), tuple(priors), tuple(likelihoods))


def predict(model, bits):
    universe = (*FEATURE35, SCORE_FEATURE)
    if len(bits) != len(universe) or any(type(bit) is not bool for bit in bits):
        raise ValueError("prediction requires all supplied feature bits")
    scores = []
    for prior, probabilities in zip(model.priors, model.likelihoods, strict=True):
        score = math.log(prior)
        for name, p in zip(model.features, probabilities, strict=True):
            score += math.log(p if bits[universe.index(name)] else 1 - p)
        scores.append(score)
    return scores[1] >= scores[0]  # explicit positive tie rule


def candidate_schedule(seed):
    """Finite, predeclared ablation search: full set, recipe35, six drops, Score only."""
    universe = (*FEATURE35, SCORE_FEATURE)
    subsets = [universe, FEATURE35]
    subsets.extend(tuple(name for name in universe if name != dropped) for dropped in FEATURE35)
    subsets.append((SCORE_FEATURE,))
    return _trial_order(f"53:feature-subsets:{seed}", subsets)


def _trial_order(key, items):
    """Seeded trial order for the search schedule (not a per-item option order).

    A Durstenfeld shuffle driven only by ``random.Random(seed).random()``, seeded from the
    first 64 bits of the SHA-256 of ``key``, so the order is the same on every supported Python.
    """
    order = list(items)
    rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
    for i in range(len(order) - 1, 0, -1):
        j = min(int(rng.random() * (i + 1)), i)
        order[i], order[j] = order[j], order[i]
    return tuple(order)


@dataclass(frozen=True)
class FrozenStudy:
    seed: int
    thresholds: tuple[float, ...]
    score_cut: float
    alpha: float
    diagnostic_gate: float
    selected: Model
    recipe35: Model
    majority: bool
    budget_maximum: int
    budget_spent: int
    ledger: tuple[Trial, ...]
    train_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    candidate_digest: str

    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def freeze_study(
    train,
    validation,
    definitions,
    *,
    seed=SEED,
    maximum=MAX_VALIDATION_EVALUATIONS,
    score_cut=None,
    alpha=None,
):
    """Selection has no reader, path, backend or test argument; everything freezes here."""
    if not train or any(r.split != "train" for r in train):
        raise ValueError("train data only")
    if not validation or any(r.split != "validation" for r in validation):
        raise ValueError("validation data only")
    build_questions(definitions)
    score_cut = float(SCORE_CUT if score_cut is None else score_cut)
    alpha = float(ALPHA if alpha is None else alpha)
    if not 0 <= score_cut <= 2 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("invalid mapping or smoothing configuration")
    budget = ValidationBudget(maximum)
    thresholds = tuple(
        budget.evaluate(
            "threshold_f1",
            (name,),
            lambda name=name: select_feature_threshold(
                [r.gold["features"][name] for r in validation],
                [r.answers[name].noul for r in validation],
            ),
        )
        for name in FEATURE35
    )
    correct, confidence = [], []
    for row in validation:
        for name, tag in zip(FEATURE35, vector(row, thresholds, score_cut)[:-1], strict=True):
            correct.append(tag == row.gold["features"][name])
            confidence.append(noul_confidence([row.answers[name].noul])[0])
    gate = budget.evaluate(
        "diagnostic_min_coverage", FEATURE35, lambda: select_diagnostic_gate(correct, confidence)
    )
    candidates, models = [], {}

    def fit_and_score(subset):
        # This entire operation runs inside the reserved classifier unit. Failed
        # fitting/scoring consumes that unit; successful fits are retained.
        model = fit_classifier(train, thresholds, subset, score_cut=score_cut, alpha=alpha)
        score = accuracy(
            [r.gold["follow_up"] for r in validation],
            [predict(model, vector(r, thresholds, score_cut)) for r in validation],
        )
        models[subset] = model
        return score

    for subset in candidate_schedule(seed):
        score = budget.evaluate(
            "classifier_accuracy",
            subset,
            lambda subset=subset: fit_and_score(subset),
        )
        candidates.append((score, models[subset]))
    # Highest validation accuracy, then fewer features, then lexical order; no test feedback.
    _score, selected = min(
        candidates, key=lambda item: (-item[0], len(item[1].features), item[1].features)
    )
    majority = sum(r.gold["follow_up"] for r in train) * 2 >= len(train)
    return FrozenStudy(
        seed,
        thresholds,
        score_cut,
        alpha,
        gate,
        selected,
        models[FEATURE35],
        majority,
        maximum,
        budget.spent,
        tuple(budget.ledger),
        tuple(r.ident for r in train),
        tuple(r.ident for r in validation),
        hashlib.sha256(json.dumps(definitions, sort_keys=True).encode()).hexdigest(),
    )


def evaluate_frozen(frozen, test):
    """All three policies share these exact test rows; nothing is fitted or selected."""
    if not test or any(row.split != "test" for row in test):
        raise ValueError("held-out evaluation requires test data only")
    gold = [r.gold["follow_up"] for r in test]
    vectors = [vector(r, frozen.thresholds, frozen.score_cut) for r in test]
    predictions = {
        "selected": [predict(frozen.selected, v) for v in vectors],
        "recipe35": [predict(frozen.recipe35, v) for v in vectors],
        "majority": [frozen.majority] * len(test),
    }
    return {name: accuracy(gold, values) for name, values in predictions.items()}, predictions


def sensitivity_witnesses(frozen, rows):
    """Identify a real row per Noul whose single-bit flip changes frozen prediction."""
    witnesses = {}
    for row in rows:
        bits = vector(row, frozen.thresholds, frozen.score_cut)
        original = predict(frozen.selected, bits)
        for j, name in enumerate(FEATURE35):
            changed = list(bits)
            changed[j] = not changed[j]
            counterfactual = predict(frozen.selected, tuple(changed))
            if counterfactual != original and name not in witnesses:
                witnesses[name] = {
                    "id": row.ident,
                    "before": original,
                    "after": counterfactual,
                    "bits": bits,
                    "flipped_bits": tuple(changed),
                }
    return witnesses
