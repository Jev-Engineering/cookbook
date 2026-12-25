"""Compare disagreement between repeated decisions with errors against gold labels."""

from __future__ import annotations

from math import comb

from jev_cookbook import Backend, Choice, Noul
from jev_cookbook.labs.trial import Trial


def summarize(values: list[float], *, gold: bool, cutoff: float) -> dict:
    """Compare each pair once within a single notice and question."""
    n = len(values)
    if n < 2:
        raise ValueError("Need at least two repeats")
    if not 0 <= cutoff <= 1 or any(not 0 <= value <= 1 for value in values):
        raise ValueError("All values and the cutoff must be in [0, 1]")
    decisions = [value > cutoff for value in values]
    yes = sum(decisions)
    return {
        "gold": gold,
        "decisions": decisions,
        "flips": yes * (n - yes),
        "pairs": comb(n, 2),
        "correct": yes if gold else n - yes,
    }


def _script(panel):
    """Each panel supplies one fixed pair of readings per notice."""

    def respond(state, questions, rng):
        moved, gear = panel[state["notice"]]
        return {"schedule": {"moved": moved, "unchanged": 1 - moved}, "bring_gear": gear}

    return respond


def draw(backend: Backend | None = None) -> tuple[dict[str, list], Trial]:
    """Ask both questions about both notices three times each. Returns the readings and the trace.

    Each call to ``draw`` is a new set of readings. A live backend answers afresh on every call,
    so the readings are not the same as a previous draw's. Rescore them with ``score`` instead.
    """
    friday = "Telescope night moved to Friday. Please bring your own binoculars."
    thursday = "Telescope night is still on for Thursday. We will supply the binoculars."
    questions = {
        "schedule": Choice(
            instructions="What does the notice say about the event date?",
            criteria={"moved": "The date changed.", "unchanged": "The date stayed the same."},
        ),
        "bring_gear": Noul(instructions="Are guests asked to bring their own binoculars?"),
    }
    # Separate scripts keep the request identical and independent of call order.
    panels = [
        {friday: (0.45, 0.65), thursday: (0.10, 0.82)},
        {friday: (0.52, 0.71), thursday: (0.15, 0.83)},
        {friday: (0.63, 0.69), thursday: (0.17, 0.87)},
    ]
    trials = [Trial(backend, _script(panel)) for panel in panels]
    readings = {"Fri": [], "Thu": []}
    for trial in trials:
        readings["Fri"].append(trial.decide({"notice": friday}, questions))
        readings["Thu"].append(trial.decide({"notice": thursday}, questions))
    # Combine complete request traces in panel order. Supplied backends handle all repeats.
    trial = trials[0]
    for other in trials[1:]:
        trial.trace.extend(other.trace)
    return readings, trial


def score(readings: dict[str, list], *, cutoff: float) -> tuple[str, dict]:
    """Score drawn readings at one cutoff. Scoring never sends a request, so it can repeat freely."""
    groups = {}
    for day, moved, gear in [("Fri", True, True), ("Thu", False, False)]:
        results = readings[day]
        groups[f"{day} schedule"] = summarize(
            [r["schedule"].probabilities["moved"] for r in results], gold=moved, cutoff=cutoff
        )
        groups[f"{day} gear"] = summarize(
            [r["bring_gear"].noul for r in results], gold=gear, cutoff=cutoff
        )

    flips = sum(g["flips"] for g in groups.values())
    pairs = sum(g["pairs"] for g in groups.values())
    correct = sum(g["correct"] for g in groups.values())
    total = sum(len(g["decisions"]) for g in groups.values())
    outcome = f"{flips}/{pairs} pairs disagree, {correct}/{total} decisions correct"
    details = {
        "cutoff": cutoff,
        "disagreement_rate": flips / pairs,
        "accuracy": correct / total,
        "groups": groups,
    }
    return outcome, details


def rescore(readings: dict[str, list], *, cutoff: float) -> dict:
    """Rescore the same readings at another cutoff, with no request. Returns the outcome and details."""
    outcome, details = score(readings, cutoff=cutoff)
    return {"outcome": outcome, "details": details}


def run(
    *, challenge: bool = False, backend: Backend | None = None, cutoff: float | None = None
) -> dict:
    """Re-evaluate two notices at a stricter cutoff in the challenge.

    ``cutoff`` overrides the default of 0.50, or 0.75 in the challenge, for a notebook's own rescoring.
    Each call draws new readings. To rescore one set of readings at two cutoffs, use ``draw`` once
    and then ``score`` or ``rescore`` for each cutoff.
    """
    cutoff = (0.75 if challenge else 0.50) if cutoff is None else cutoff
    readings, trial = draw(backend)
    outcome, details = score(readings, cutoff=cutoff)
    return trial.finish(outcome, **details)
