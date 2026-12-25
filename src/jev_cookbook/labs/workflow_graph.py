"""Reconstruct a finite, branching flowchart from named steps."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter

from jev_cookbook import Backend, Choice, ChoiceAnswer
from jev_cookbook.labs.trial import Trial


class ReviewNeeded(ValueError):
    """A step or connection needs clarification before showing the flowchart."""


MIN_CONFIDENCE = 0.80  # inclusive, like the other labs' cutoffs


def _resolve(name: str, answer: ChoiceAnswer) -> str:
    weights = list(answer.probabilities.values())
    if weights.count(max(weights)) > 1 or answer.choice == "unknown":
        raise ReviewNeeded(f"Unresolved choice for {name}")
    if answer.probabilities[answer.choice] < MIN_CONFIDENCE:
        raise ReviewNeeded(f"Low confidence for {name}")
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


POSITIONS = {
    "intake": (0, 0),
    "check": (1, 0),
    "label": (2, 0.8),
    "shelve": (3, 0),
    "repair": (2, -0.8),
}


def named_links(result: dict) -> dict[str, dict[str, str]]:
    """The links the destination answers name in a run's trace, one entry per step.

    These come from the scripted answers, so a run that returned no graph still shows its links.
    """
    answers = next(
        step["result"]["answers"]
        for step in result["trace"]
        if any("." in name for name in step["result"]["answers"])
    )
    links: dict[str, dict[str, str]] = {step: {} for step in POSITIONS}
    for name, answer in answers.items():
        step, port = name.rsplit(".", 1)
        links[step][port] = answer["choice"]
    return links


def draw_links(result: dict, *, title: str):
    """Draw the named links with arrows that stop at the box edges.

    A red outline marks each step that Python's reason names, so a stop is shown by its label too.
    """
    import matplotlib.pyplot as plt

    reason = result["details"]["reason"] or ""
    named = {step for step in POSITIONS if step in reason.replace(",", " ").split()}
    figure, axis = plt.subplots(figsize=(5, 3.4), layout="constrained")
    for step, (x, y) in POSITIONS.items():
        ring = "#b00020" if step in named else "#1f4e79"
        axis.text(
            x,
            y,
            step,
            ha="center",
            va="center",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": ring, "lw": 2},
        )
    links = named_links(result)
    # Links into one step arrive at separate points on its left edge. The link from the higher
    # source arrives higher, so two links into one step never cross.
    sources: dict[str, list[tuple[str, str]]] = {}
    for step, targets in links.items():
        for port, dest in targets.items():
            sources.setdefault(dest, []).append((step, port))
    arrive_at: dict[tuple[str, str], float] = {}
    for pairs in sources.values():
        ordered = sorted(pairs, key=lambda pair: -POSITIONS[pair[0]][1])
        for rank, pair in enumerate(ordered):
            arrive_at[(pair[0], pair[1])] = (
                0.0 if len(ordered) == 1 else (0.1 if rank == 0 else -0.1)
            )
    for step, targets in links.items():
        fan = len(targets) > 1
        for i, (port, dest) in enumerate(targets.items()):
            # Two links from one step leave its right edge at two points, bowing the same way, so
            # they run side by side and do not cross.
            rad = 0.25 if fan else 0.0
            offset = (0.1 if i == 0 else -0.1) if fan else 0.0
            x0, y0 = POSITIONS[step]
            x1, y1 = POSITIONS[dest]
            start, stop = (x0 + 0.3, y0 + offset), (x1 - 0.3, y1 + arrive_at[(step, port)])
            axis.annotate(
                "",
                xy=stop,
                xytext=start,
                arrowprops={
                    "arrowstyle": "-|>",
                    "connectionstyle": f"arc3,rad={rad}",
                    "shrinkA": 0,
                    "shrinkB": 2,
                    "lw": 1.2,
                },
            )
            # The label sits on the arc's midpoint, pushed to the side the arc bows toward.
            mid_x, mid_y = (start[0] + stop[0]) / 2, (start[1] + stop[1]) / 2
            label_x = mid_x + 0.5 * rad * (stop[1] - start[1])
            label_y = mid_y - 0.5 * rad * (stop[0] - start[0]) + (0.1 if rad == 0 else 0)
            # Two labels from one step move apart, clear of the other arrow's line and head.
            if fan:
                label_x += -0.16 if i == 0 else 0.16
                label_y += 0.04 if i == 0 else -0.04
            axis.text(
                label_x,
                label_y,
                port,
                ha="center",
                va="center",
                fontsize=10,
                bbox={"fc": "white", "ec": "none", "pad": 0.5},
            )
    axis.set_xlim(-0.6, 3.6)
    axis.set_ylim(-1.3, 1.3)
    axis.axis("off")
    axis.set_title(title, loc="left", fontsize=10)
    return figure
