"""Assumption-driven routing: semantic judgments from Jev, exact decisions from Python."""

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from jev_cookbook import Choice, Score
from jev_cookbook.evaluation import score_level, select_confidence_threshold
from jev_cookbook.fixtures import Example
from jev_cookbook.simulation import ActionLog, ReviewQueue

TIERS = ("sprout", "branch", "canopy")
REVIEW = "review"
OPTIONS = (*TIERS, REVIEW)
LEVELS = (
    "Direct retrieval or a small rewrite with an explicit answer in the supplied text.",
    "Several related constraints must be combined, with the required evidence supplied.",
    "Competing constraints or a long dependency chain require careful reconciliation.",
)
# tier -> illustrative service credits, ticks, quality by GOLD complexity; no real prices.
CATALOG = {
    "sprout": (1, 2, (90, 55, 20)),
    "branch": (3, 4, (94, 82, 55)),
    "canopy": (6, 7, (96, 92, 85)),
}
SWITCH = (2, 3)
JUDGMENT = (1, 1)
SEED = 55  # Fixed synthetic scenario version; routing draws no random numbers.
POLICIES = ("adaptive", "sticky", "always-cheapest", "always-strongest")


def load_split(split, recipe_dir=Path(".")):
    """Read only the requested split's objects from the generator's canonical JSONL.

    Lines from other splits remain opaque text, including their labels. The held-out loader
    is deferred until configuration freeze; selection receives validation objects only.
    """
    if split not in ("demo", "validation", "test"):
        raise ValueError("unknown split")
    folder = recipe_dir / "fixtures"
    rows = [
        json.loads(line)
        for line in (folder / "inputs.jsonl").read_text().splitlines()
        if f'"split": "{split}"' in line
    ]
    examples = [
        Example(r["id"], r["split"], tuple(r["replay_keys"]), fields=r["fields"]) for r in rows
    ]
    prefixes = tuple('{"id": "' + e.id + '",' for e in examples)
    labels = [
        json.loads(line)
        for line in (folder / "labels.jsonl").read_text().splitlines()
        if line.startswith(prefixes)
    ]
    return examples, {r["id"]: r["label"] for r in labels}


def build_state(fields):
    """Hide labels, budgets, session ids, tier history and synthetic answers."""
    return {"request": fields["text"]}


def build_questions():
    """Two independent semantic questions in ONE request; neither sees the other's answer."""
    return {
        "tier": Choice(
            instructions="Which task family best fits `request`? Choose the supplied tier label.",
            criteria={
                "sprout": "Direct extraction or rewriting from explicitly supplied information.",
                "branch": "Synthesis of multiple supplied facts or related constraints.",
                "canopy": "Reconciling competing constraints or a long chain of dependencies.",
                "review": "Underspecified, contradictory, or requires unavailable evidence.",
            },
        ),
        "complexity": Score(
            instructions="How complex is the reasoning required by `request`?",
            criteria=list(LEVELS),
        ),
    }


def collect(examples, backend):
    """One batched request per task; backend errors, including global caps, propagate."""
    questions = build_questions()
    return {e.id: backend.decide(build_state(e.fields), questions) for e in examples}


@dataclass(frozen=True)
class Frozen:
    threshold: float
    request_cost: int = 9
    request_latency: int = 11
    session_cost: int = 15
    session_latency: int = 23
    session_calls: int = 3
    seed: int = SEED


def freeze(validation, answers, labels):
    """Validation only; objective is coverage-constrained semantic tier accuracy."""
    if not validation or any(e.split != "validation" for e in validation):
        raise ValueError("freeze accepts validation only")
    threshold = select_confidence_threshold(
        [answers[e.id]["tier"].choice == labels[e.id]["tier"] for e in validation],
        [answers[e.id]["tier"].confidence for e in validation],
        min_coverage=0.75,
    )
    return Frozen(threshold)


class HeldOut:
    """Deferred loader: no held-out reads before freeze; exactly one access afterward."""

    def __init__(self, loader):
        self.loader = loader
        self.used = False

    def take(self, configuration):
        if not isinstance(configuration, Frozen):
            raise ValueError("freeze before accessing test")
        if self.used:
            raise RuntimeError("held-out split already used")
        self.used = True
        examples, labels = self.loader()
        if any(e.split != "test" for e in examples):
            raise ValueError("held-out loader must return test only")
        return examples, labels


def proposal(answer, threshold, policy, previous):
    """Compose independent tier and rubric. No arithmetic is requested from Jev."""
    if policy == "always-cheapest":
        return TIERS[0], "fixed baseline"
    if policy == "always-strongest":
        return TIERS[-1], "fixed baseline"
    choice, complexity = answer["tier"], answer["complexity"]
    if choice.choice not in TIERS:
        return None, "explicit review or invalid tier"
    if choice.confidence < threshold:
        return None, "confidence below the threshold"
    if not isfinite(complexity.score):
        return None, "invalid complexity"
    level = score_level(complexity)
    if level not in range(len(LEVELS)):
        return None, "invalid complexity"
    floor = max(TIERS.index(choice.choice), level)
    if policy == "sticky" and previous in TIERS and TIERS.index(previous) >= floor:
        return previous, "retain sufficient session tier"
    return TIERS[floor], "composed semantic proposal"


def run_traffic(examples, answers, labels, config, policy):
    """The sole side-effect helper: charge first, then log in-memory service or review.

    Classifier credits/ticks apply only to adaptive/sticky. All policies share service,
    switch, cap and fallback rules. There are no retries or external model services.
    A refused judgment consumes its classifier overhead when that overhead fits.
    """
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    if (
        any(
            type(v) is not int or v < 0
            for v in (
                config.request_cost,
                config.request_latency,
                config.session_cost,
                config.session_latency,
                config.session_calls,
            )
        )
        or not 0 <= config.threshold <= 1
    ):
        raise ValueError("nonnegative integer budgets and unit interval threshold required")
    queue, actions, sessions, ledger = ReviewQueue(), ActionLog(), {}, []
    for e in examples:
        # None session: its own independent request. Named sessions persist across interleaving.
        # History means the last delivered service, never an unexecuted proposal.
        key = ("session", e.fields["session"]) if e.fields["session"] else ("request", e.id)
        spent_cost, spent_latency, calls, previous = sessions.get(key, (0, 0, 0, None))
        rc = min(config.request_cost, config.session_cost - spent_cost)
        rl = min(config.request_latency, config.session_latency - spent_latency)
        overhead = JUDGMENT if policy in ("adaptive", "sticky") else (0, 0)
        judgment_charged = False
        cost = latency = switch_cost = switch_latency = 0
        selected, reason = None, "session call budget exhausted"
        proposed = None
        if calls < config.session_calls:
            if overhead[0] > rc or overhead[1] > rl:
                reason = "judgment budget exhausted"
            else:
                cost, latency = overhead
                judgment_charged = True
                proposed, reason = proposal(answers.get(e.id), config.threshold, policy, previous)
                if proposed is not None:
                    # Same bounded fallback: proposal, then successively cheaper tiers.
                    for tier in reversed(TIERS[: TIERS.index(proposed) + 1]):
                        switched = previous is not None and previous != tier
                        sc, sl = SWITCH if switched else (0, 0)
                        tc, tl, _ = CATALOG[tier]
                        if tc + sc + cost <= rc and tl + sl + latency <= rl:
                            selected, switch_cost, switch_latency = tier, sc, sl
                            cost, latency = cost + tc + sc, latency + tl + sl
                            reason = (
                                "served simulation"
                                if tier == proposed
                                else "affordable lower-tier fallback"
                            )
                            break
                    if selected is None:
                        reason = "service budget exhausted"
        # Unanswerable gold tasks receive zero, even if a fixed baseline spent service work.
        quality = (
            CATALOG[selected][2][labels[e.id]["complexity"]]
            if selected and labels[e.id]["tier"] != "review"
            else 0
        )
        entry = {
            "id": e.id,
            "outcome": selected or REVIEW,
            "session": e.fields["session"],
            "previous": previous,
            "proposed": proposed,
            "selected": selected,
            "reason": reason,
            "cost": cost,
            "latency": latency,
            "switch_cost": switch_cost,
            "switch_latency": switch_latency,
            "quality": quality,
            "judgment_cost": overhead[0] if judgment_charged else 0,
            "judgment_latency": overhead[1] if judgment_charged else 0,
            "service_cost": CATALOG[selected][0] if selected else 0,
            "service_latency": CATALOG[selected][1] if selected else 0,
            "session_cost": spent_cost + cost,
            "session_latency": spent_latency + latency,
            "service_calls": calls + int(selected is not None),
        }
        if selected:
            actions.record("simulated_service", entry, rule="all complete charges fit")
            calls += 1
            previous = selected
        else:
            queue.submit({"request_id": e.id}, reason)
        sessions[key] = (spent_cost + cost, spent_latency + latency, calls, previous)
        ledger.append(entry)
    return {"ledger": ledger, "reviews": queue.to_dicts(), "actions": actions.to_dicts()}


def metrics(run):
    """Whole-traffic assumed quality; reviews earn zero, never successful-work credit."""
    rows = run["ledger"]
    if not rows:
        raise ValueError("nonempty traffic required")
    return {
        "N": len(rows),
        "quality": sum(r["quality"] for r in rows) / len(rows),
        "cost": sum(r["cost"] for r in rows),
        "latency": sum(r["latency"] for r in rows),
        "served": sum(r["selected"] is not None for r in rows),
        "switch_cost": sum(r["switch_cost"] for r in rows),
    }


def gate_funnel(examples, answers, threshold):
    """Three different counts for one split, each over the same N examples.

    ``retained`` is the confidence-only filter. It looks at confidence alone, so an explicit
    review answer that is confident enough stays in it. ``usable`` keeps only the answers that
    compose into a tier proposal before any budget applies. What a policy actually serves after
    caps and fallbacks is a third, smaller count, which ``outcomes`` reads from a run.
    """
    ids = [e.id for e in examples]
    retained = [i for i in ids if answers[i]["tier"].confidence >= threshold]
    return {
        "N": len(ids),
        "retained": retained,
        "below_threshold": [i for i in ids if i not in retained],
        "explicit_review": [i for i in retained if answers[i]["tier"].choice not in TIERS],
        "usable": [
            i for i in ids if proposal(answers[i], threshold, "adaptive", None)[0] is not None
        ],
    }


def outcomes(run):
    """The IDs a run actually served, and the IDs it deferred with the rule's own reason."""
    return {
        "served": [r["id"] for r in run["ledger"] if r["selected"] is not None],
        "deferred": {r["id"]: r["reason"] for r in run["ledger"] if r["selected"] is None},
    }


RUN_MODES = ("synthetic", "scripted", "recorded", "live")


def evidence_lines(backend):
    """What this run did and did not measure, true for each run mode of the backend."""
    mode = backend.mode
    if mode not in RUN_MODES:
        raise ValueError(f"unknown run mode {mode!r}")
    source = {
        "synthetic": "Semantic answers replay authored synthetic fixtures.",
        "scripted": "Semantic answers come from the offline scripted backend.",
        "recorded": "Semantic answers replay recorded captures from earlier live calls.",
    }
    if mode == "live":
        made = "Live semantic requests were made in this run, and the request audit counts them."
    else:
        made = f"No live call was made in this run. {source[mode]}"
    return (
        f"The run mode is {mode}. {made}",
        "No tier service was called in any mode, so credits, ticks and quality stay assumed.",
        "The money cost of the routing judgments is not measured in any mode.",
        "Credits are always illustrative.",
    )
