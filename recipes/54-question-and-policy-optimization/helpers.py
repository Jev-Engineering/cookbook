"""Bounded validation search and a capability-separated, one-shot holdout controller."""

import copy
import hashlib
import json
from dataclasses import asdict, dataclass

from jev_cookbook import Choice, Noul, Score
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    select_confidence_threshold,
)
from jev_cookbook.fixtures import stable_shuffle
from jev_cookbook.simulation import fill_review_queue

OPTIONS = ("documentation", "specialist", "needs_review")
REVIEW = "review"
ANSWERED = "answered"
SEED = 54
NOUL_CUTS = (0.6, 0.8)
SCORE_FLOORS = (1.0, 1.75)
TARGET_ACCURACY = 0.8


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def build_state(fields):
    return {"message": fields["message"]}


def validate_variants(variants):
    """The external search space may revise prose, never types, labels or scale length."""
    if len(variants) != 2 or len({v["id"] for v in variants}) != 2:
        raise ValueError("exactly two distinct external variants required")
    for v in variants:
        if set(v) != {"id", "choice", "criteria", "single", "score", "rubric"}:
            raise ValueError("unknown variant field")
        if set(v["criteria"]) != set(OPTIONS) or len(v["rubric"]) != 3:
            raise ValueError("variant changed fixed options or rubric size")
        texts = [v["choice"], v["single"], v["score"], *v["criteria"].values(), *v["rubric"]]
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("every instruction and level needs words")
    return copy.deepcopy(variants)


def build_questions(variant):
    return {
        "route": Choice(
            instructions=variant["choice"], criteria={k: variant["criteria"][k] for k in OPTIONS}
        ),
        "single": Noul(instructions=variant["single"]),
        "evidence": Score(instructions=variant["score"], criteria=variant["rubric"]),
    }


@dataclass(frozen=True)
class Policy:
    variant: str
    noul_cut: float
    score_floor: float
    confidence_gate: float


@dataclass(frozen=True)
class Outcome:
    ident: str
    label: str
    outcome: str
    reason: str

    @property
    def accepted(self):
        return self.outcome == ANSWERED


def decide(ident, answers, policy):
    """All three independent judgments affect Python's final routing decision."""
    if not (0 <= policy.confidence_gate <= 1 and 0 <= policy.noul_cut <= 1):
        raise ValueError("invalid probability gate")
    if not 0 <= policy.score_floor <= 2:
        raise ValueError("invalid score floor")
    route = answers["route"]
    if route.choice not in OPTIONS or route.choice == "needs_review":
        return Outcome(ident, route.choice, REVIEW, "explicit review choice")
    if answers["single"].noul < policy.noul_cut:
        return Outcome(ident, route.choice, REVIEW, "single-request proposition below cut")
    if answers["evidence"].score < policy.score_floor:
        return Outcome(ident, route.choice, REVIEW, "evidence score below floor")
    if route.confidence < policy.confidence_gate:
        return Outcome(ident, route.choice, REVIEW, "confidence below the threshold")
    return Outcome(ident, route.choice, ANSWERED, "accepted recommendation")


def summarize(outcomes, labels):
    correct = [o.label == labels[o.ident]["route"] for o in outcomes]
    accepted = [o.accepted for o in outcomes]
    result = evaluate_outcomes(accepted, correct)
    right = sum(a and c for a, c in zip(accepted, correct, strict=True))
    wrong = sum(a and not c for a, c in zip(accepted, correct, strict=True))
    review = len(outcomes) - right - wrong
    return {
        "N": len(outcomes),
        "answered": right + wrong,
        "correct": right,
        "wrong": wrong,
        "review": review,
        "coverage": result.coverage,
        "selective_accuracy": result.accuracy,
        "utility": (right - 2 * wrong - 0.25 * review) / len(outcomes),
    }


class Ledger:
    """Charge before work; failed calls count, and answers cannot increase a limit."""

    def __init__(self, *, requests=16, trials=8, gate_evaluations=64):
        self.limits = {"requests": requests, "trials": trials, "gate_evaluations": gate_evaluations}
        if any(type(n) is not int or n < 0 for n in self.limits.values()):
            raise ValueError("nonnegative integer budgets required")
        self.used = dict.fromkeys(self.limits, 0)
        self.entries = []

    def spend(self, resource, count=1):
        if type(count) is not int or count < 0:
            raise ValueError("nonnegative integer charge required")
        if self.used[resource] + count > self.limits[resource]:
            raise RuntimeError(f"{resource} budget exhausted")
        self.used[resource] += count


def collect_validation(rows, variants, backend, ledger):
    """Only validation records enter this request stage; one call per variant/input."""
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("search accepts validation only")
    collected = {}
    for variant in variants:
        questions = build_questions(variant)
        lane = {}
        for row in rows:
            ledger.spend("requests")
            entry = {
                "kind": "request",
                "variant": variant["id"],
                "id": row["id"],
                "returned": False,
            }
            ledger.entries.append(entry)
            lane[row["id"]] = backend.decide(build_state(row["fields"]), questions).answers
            entry["returned"] = True
        collected[variant["id"]] = lane
    return collected


def search(rows, labels, variants, collected, ledger):
    """Pure validation composition: no loader, path, backend or held-out capability."""
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("search accepts validation only")
    ids = [r["id"] for r in rows]
    if set(labels) != set(ids):
        raise ValueError("search labels must be validation only")
    variants = validate_variants(variants)
    trials = []
    for variant in stable_shuffle(f"recipe54:{SEED}", variants):
        vid = variant["id"]
        if set(collected[vid]) != set(ids):
            raise ValueError("search answers must be validation only")
        for cut in NOUL_CUTS:
            for floor in SCORE_FLOORS:
                ledger.spend("trials")
                ungated = Policy(vid, cut, floor, 0.0)
                eligible = [i for i in ids if decide(i, collected[vid][i], ungated).accepted]
                entry = {
                    "kind": "trial",
                    "variant": vid,
                    "noul_cut": cut,
                    "score_floor": floor,
                    "eligible_N": len(eligible),
                    "status": "infeasible",
                }
                ledger.entries.append(entry)
                if not eligible:
                    continue
                correct = [
                    collected[vid][i]["route"].choice == labels[i]["route"] for i in eligible
                ]
                confidence = [collected[vid][i]["route"].confidence for i in eligible]
                # Count observed confidence groups without scoring them; the shared selector
                # coalesces nominal twins at twelve decimals and evaluates each group once.
                count = len({round(c, 12) for c in confidence})
                ledger.spend("gate_evaluations", count)
                entry["gate_evaluations"] = count
                try:
                    gate = select_confidence_threshold(correct, confidence, target_accuracy=0.8)
                except ValueError:
                    continue
                policy = Policy(vid, cut, floor, gate)
                outcomes = [decide(i, collected[vid][i], policy) for i in ids]
                metrics = summarize(outcomes, labels)
                entry.update(status="evaluated", policy=asdict(policy), metrics=metrics)
                trials.append((policy, metrics))
    if not trials:
        raise ValueError("no feasible policy; collect new validation data")
    # Stable ties retain the first external variant, cut and floor. Test never breaks a tie.
    frozen = []
    for v in variants:
        choices = [(p, m) for p, m in trials if p.variant == v["id"]]
        if not choices:
            raise ValueError("a variant has no feasible policy")
        frozen.append(max(choices, key=lambda pm: pm[1]["utility"])[0])
    baseline = next(
        p
        for p, _ in trials
        if p.variant == variants[0]["id"] and p.noul_cut == 0.6 and p.score_floor == 1.0
    )
    winner = max(trials, key=lambda pm: pm[1]["utility"])[0]
    return {
        "seed": SEED,
        "variants": variants,
        "policies": [asdict(p) for p in frozen],
        "baseline": asdict(baseline),
        "winner": asdict(winner),
        "limits": dict(ledger.limits),
        "used": dict(ledger.used),
        "ledger": copy.deepcopy(ledger.entries),
    }


class Holdout:
    """Trusted coordinator owns test capability; search receives no reference to this object.

    This is an application data-flow boundary, not a sandbox for hostile Python code.
    Hashes detect mutation; the access state and validation-only arguments prevent leakage.
    """

    def __init__(self, rows, labels, variants):
        if not rows or len(rows) > 8 or any(r["split"] != "test" for r in rows):
            raise ValueError("holdout requires one to eight test rows")
        if set(labels) != {r["id"] for r in rows}:
            raise ValueError("holdout labels must match test rows")
        self.__rows = copy.deepcopy(rows)
        self.__labels = copy.deepcopy(labels)
        self.__variants = validate_variants(variants)
        self.before = self.fingerprint()
        self.__frozen = None
        self.__used = False

    def fingerprint(self):
        return {
            "inputs": digest(self.__rows),
            "labels": digest(self.__labels),
            "variants": digest(self.__variants),
        }

    def freeze(self, result):
        if self.__frozen is not None:
            raise RuntimeError("study already frozen")
        if (
            self.fingerprint() != self.before
            or digest(result["variants"]) != self.before["variants"]
        ):
            raise ValueError("split or variant mutation")
        self.__frozen = canonical(result)
        return self.__frozen

    def evaluate(self, frozen, backend):
        if self.__frozen is None:
            raise RuntimeError("test access before freeze")
        if frozen != self.__frozen or self.fingerprint() != self.before:
            raise ValueError("frozen policy or split mutation")
        if self.__used:
            raise RuntimeError("held-out comparison already consumed")
        self.__used = True  # a failed attempt also consumes the one-shot capability
        config = json.loads(frozen)
        answers = {}
        ledger = Ledger(requests=16, trials=0, gate_evaluations=0)
        for variant in config["variants"]:
            questions = build_questions(variant)
            lane = {}
            for row in self.__rows:
                ledger.spend("requests")
                entry = {"variant": variant["id"], "id": row["id"], "returned": False}
                ledger.entries.append(entry)
                lane[row["id"]] = backend.decide(build_state(row["fields"]), questions).answers
                entry["returned"] = True
            answers[variant["id"]] = lane
        lanes = [("baseline", config["baseline"])] + [
            ("frozen-" + p["variant"], p) for p in config["policies"]
        ]
        reports = []
        for name, spec in lanes:
            policy = Policy(**spec)
            outcomes = [
                decide(r["id"], answers[policy.variant][r["id"]], policy) for r in self.__rows
            ]
            reports.append(
                {
                    "lane": name,
                    "policy": spec,
                    "outcomes": outcomes,
                    "metrics": summarize(outcomes, self.__labels),
                }
            )
        return {
            "lanes": reports,
            "answers": answers,
            "hashes_before": self.before,
            "hashes_after": self.fingerprint(),
            "winner": config["winner"],
            "test_request_ledger": ledger.entries,
        }


def submit_reviews(lanes, queue):
    """Only simulated notes enter a queue; no ticket or external service is changed."""
    outcomes = [(lane["lane"], o) for lane in lanes for o in lane["outcomes"]]
    return fill_review_queue(
        queue,
        outcomes,
        needs_review=lambda x: not x[1].accepted,
        item=lambda x: {"lane": x[0], "id": x[1].ident, "label": x[1].label},
        reason=lambda x: x[1].reason,
    )
