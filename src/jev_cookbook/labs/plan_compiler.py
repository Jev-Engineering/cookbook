"""Compile a conditional seed exchange form and run it in bounded slices."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from graphlib import TopologicalSorter

from jev_cookbook import Backend, Noul
from jev_cookbook.labs.trial import Trial

TERMINALS = frozenset({"list_offer", "list_request", "clarify", "review"})


@dataclass(frozen=True)
class Step:
    name: str
    prompt: str
    yes: str
    no: str


FORM = (
    Step("offers", "Is the writer offering spare seeds?", "named", "wanted"),
    Step("named", "Does the offer name the plant?", "window", "clarify"),
    Step("window", "Does it specify a pickup time?", "list_offer", "clarify"),
    Step("wanted", "Does the writer request a specific kind of seed?", "list_request", "clarify"),
)


def compile_plan(steps: Iterable[Step], entry: str) -> dict[str, tuple[Noul, str, str]]:
    """Check both branches at every node before asking a single question."""
    plan = {}
    for step in steps:
        if not step.name.strip() or step.name in TERMINALS or step.name in plan:
            raise ValueError(f"Invalid or duplicate step {step.name!r}")
        if not step.prompt.strip():
            raise ValueError(f"Empty prompt for {step.name}")
        plan[step.name] = (Noul(instructions=step.prompt), step.yes, step.no)

    if entry not in plan:
        raise ValueError(f"Missing entry {entry}")
    graph = TopologicalSorter()
    for name, (_, yes, no) in plan.items():
        for target in (yes, no):
            if target not in plan and target not in TERMINALS:
                raise ValueError(f"Unknown target {target}")
            graph.add(target, name)
    # In topological order each reachable node can expose its two successors.
    reached = {entry}
    for name in graph.static_order():
        if name in plan and name in reached:
            _, yes, no = plan[name]
            reached.update((yes, no))
    if missing := sorted(plan.keys() - reached):
        raise ValueError(f"Unreachable steps {missing}")
    return plan


class Runner:
    """One serial, in-memory continuation bound to a plan, a message and a total cap."""

    def __init__(self, trial: Trial, steps: Iterable[Step], entry: str, message: str, cap: int):
        if type(cap) is not int or cap < 0:
            raise ValueError("Expected a nonnegative integer cap")
        self._plan = compile_plan(steps, entry)
        self._trial = trial
        self._message = message
        self._cap = cap
        self._cursor = entry
        self._attempts = 0
        self._visited: list[str] = []

    def advance(self, allowance: int) -> dict:
        """Resume only the pending question. A failed request still spends one attempt."""
        if type(allowance) is not int or allowance < 0:
            raise ValueError("Expected a nonnegative integer allowance")
        for _ in range(min(allowance, self._cap - self._attempts)):
            if self._cursor in TERMINALS:
                break
            name = self._cursor
            question, yes, no = self._plan[name]
            self._attempts += 1
            result = self._trial.decide({"message": self._message}, {name: question})
            probability = result[name].noul
            self._cursor = yes if probability >= 0.8 else no if probability <= 0.2 else "review"
            self._visited.append(name)

        finished = self._cursor in TERMINALS
        return {
            "visited": self._visited.copy(),
            "attempts": self._attempts,
            "pending": None if finished else self._cursor,
            "terminal": self._cursor if finished else None,
        }


def run(
    *, challenge: bool = False, backend: Backend | None = None, offers_probability: float = 0.96
) -> dict:
    """Pause after the first question, then resume within the original budget.

    offers_probability is the scripted yes-probability for the first question (0.96 in the lab).
    """
    message = "I have spare basil seeds. Pick them up Saturday between 9 and 11."
    probabilities = {
        "offers": offers_probability,
        "named": 0.94,
        "window": 0.82,
        "wanted": 0.11,
    }

    def script(state, questions, rng):
        return {name: probabilities[name] for name in questions}

    trial = Trial(backend, script)
    cap = 2 if challenge else 3
    runner = Runner(trial, FORM, "offers", message, cap)
    checkpoint = runner.advance(1)
    final = runner.advance(len(FORM))
    actions = {
        "list_offer": "List the seed offer",
        "list_request": "List the seed request",
        "clarify": "Ask the writer for details",
        "review": "Review an uncertain answer",
        None: f"Budget exhausted before {final['pending']}. Hold for review.",
    }
    return trial.finish(actions[final["terminal"]], cap=cap, checkpoint=checkpoint, **final)
