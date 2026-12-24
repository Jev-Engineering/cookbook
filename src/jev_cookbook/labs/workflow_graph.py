"""Reconstruct a finite, branching flowchart from named steps."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter

from jev_cookbook import Backend, Choice, ChoiceAnswer
from jev_cookbook.labs.trial import Trial


class ReviewNeeded(ValueError):
    """A step or connection needs clarification before showing the flowchart."""


def _resolve(name: str, answer: ChoiceAnswer) -> str:
    weights = list(answer.probabilities.values())
    if weights.count(max(weights)) > 1 or answer.choice == "unknown":
        raise ReviewNeeded(f"Unresolved choice for {name}")
    return answer.choice


def validate(graph: dict[str, dict[str, str]], entry: str) -> None:
    """Require explicit, distinct destinations and a finite path from the entry to each step."""
    if entry not in graph:
        raise ReviewNeeded(f"Missing entry {entry}")
    for step, links in graph.items():
        if set(links) not in (set(), {"next"}, {"yes", "no"}):
            raise ReviewNeeded(f"Incomplete connections at {step}")
        if len(set(links.values())) != len(links):
            raise ReviewNeeded(f"Identical branch destinations at {step}")
        for target in links.values():
            if target not in graph:
                raise ReviewNeeded(f"Invalid destination {target} from {step}")

    seen = set()
    pending = [entry]
    while pending:
        step = pending.pop()
        if step not in seen:
            seen.add(step)
            pending.extend(graph[step].values())
    if unseen := sorted(graph.keys() - seen):
        raise ReviewNeeded(f"Unreachable steps include {', '.join(unseen)}")

    # Reversing every edge preserves cycles. TopologicalSorter expects predecessors.
    try:
        TopologicalSorter({step: links.values() for step, links in graph.items()}).prepare()
    except CycleError as exc:
        raise ReviewNeeded("Cycle in a workflow that must finish") from exc


def reconstruct(steps: dict[str, str], entry: str, trial: Trial) -> dict:
    """Ask for roles first so the second request only covers meaningful branches."""
    if entry not in steps:
        raise ReviewNeeded(f"Missing entry {entry}")
    if "unknown" in steps:
        raise ValueError("The step name 'unknown' is reserved")
    state = {"steps": steps, "entry": entry}
    roles = {
        step: Choice(
            instructions=f"What does the step '{step}' do?",
            criteria={
                "action": "Work with one continuation",
                "test": "Ask a yes or no question with two paths",
                "stop": "Complete this path",
                "unknown": "Role unclear",
            },
        )
        for step in steps
    }
    answers = trial.decide(state, roles)
    resolved = {step: _resolve(step, answers[step]) for step in steps}
    options = {step: {"role": resolved[step], "task": text} for step, text in steps.items()}
    ports = {"action": ["next"], "test": ["yes", "no"], "stop": []}
    destinations = {}
    for step, role in resolved.items():
        for port in ports[role]:
            destinations[f"{step}.{port}"] = Choice(
                instructions=f"Where does '{step}' lead on the '{port}' path?",
                criteria={**options, "unknown": "No clear destination"},
            )

    graph = {step: {} for step in steps}
    if destinations:
        links = trial.decide(state, destinations)
        for name in destinations:
            step, port = name.rsplit(".", 1)
            graph[step][port] = _resolve(name, links[name])
    validate(graph, entry)
    return graph


def steps(*, challenge: bool = False) -> dict[str, str]:
    """The five named steps from the donation notes. The challenge shortcuts the yes path."""
    result = {
        "shelve": "Put the game on the lending shelf. Finish.",
        "label": "Print a barcode, then put the game on the lending shelf.",
        "intake": "Log the donated game, then check its pieces.",
        "repair": "Set the game aside for repairs. Finish.",
        "check": "Are all pieces present? If yes, print a barcode. If no, set aside for repairs.",
    }
    if challenge:
        result["check"] = "Are all pieces present? If yes, shelve it. If no, set aside for repairs."
    return result


def run(
    *, challenge: bool = False, backend: Backend | None = None, check_no: str = "repair"
) -> dict:
    """Follow a game donation through intake, then try a shortcut to the shelf.

    ``check_no`` is the destination the scripted answer gives for the no path of ``check``.
    """
    named = steps(challenge=challenge)

    def script(state, questions, rng):
        if "intake" in questions:
            return {
                "shelve": "stop",
                "label": "action",
                "intake": "action",
                "repair": "stop",
                "check": "test",
            }
        return {
            "intake.next": "check",
            "check.yes": "shelve" if challenge else "label",
            "check.no": check_no,
            "label.next": "shelve",
        }

    trial = Trial(backend, script)
    try:
        graph = reconstruct(named, "intake", trial)
    except ReviewNeeded as exc:
        return trial.finish(f"Review required. {exc}", graph=None, reason=str(exc))
    return trial.finish("Flowchart ready for inspection", graph=graph, reason=None)
