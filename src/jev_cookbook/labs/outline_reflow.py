"""Recover wraps and headings in a plain-text field note."""

from __future__ import annotations

from jev_cookbook import Backend, Choice, Noul
from jev_cookbook.labs.trial import Trial


def render(blocks: list[tuple[str, str]]) -> str:
    """Add Markdown markers to plain text and keep consecutive list items together."""
    prefix = {"title": "# ", "section": "## ", "item": "- ", "text": ""}
    output = []
    previous = None
    for role, text in blocks:
        if output and not (role == previous == "item"):
            output.append("")
        output.append(prefix[role] + text)
        previous = role
    return "\n".join(output)


def recover(trial: Trial, text: str) -> dict:
    """Preserve doubtful boundaries and report their one-based source line numbers."""
    lines = [line.strip() for line in text.splitlines()]
    blocks: list[tuple[int, str]] = []
    review = set()
    join = Noul(instructions="Does the second line continue a sentence split by wrapping?")
    for i, line in enumerate(lines):
        if not line:
            continue
        if i > 0 and lines[i - 1]:
            pair = {"first": lines[i - 1], "second": line}
            probability = trial.decide(pair, {"join": join})["join"].noul
            if probability >= 0.8:
                start, current = blocks[-1]
                blocks[-1] = (start, current + " " + line)
                continue
            if probability > 0.2:
                review.add(i + 1)
        blocks.append((i + 1, line))

    role = Choice(
        instructions="How does this block function in the field note?",
        criteria={
            "title": "Name of the whole document",
            "section": "Heading for the following material",
            "item": "One entry in a list",
            "text": "Ordinary prose",
        },
    )
    labeled = []
    for i, (number, block) in enumerate(blocks):
        state = {
            "block": block,
            "previous": blocks[i - 1][1] if i else None,
            "following": blocks[i + 1][1] if i + 1 < len(blocks) else None,
        }
        answer = trial.decide(state, {"role": role})["role"]
        label = answer.choice
        if answer.probabilities[label] < 0.8:
            label = "text"
            review.add(number)
        labeled.append((label, block))

    return trial.finish(
        "Review the marked lines" if review else "Render the field note",
        markdown=render(labeled),
        outline=[block for label, block in labeled if label in ("title", "section")],
        review_lines=sorted(review),
    )


def run(*, challenge: bool = False, backend: Backend | None = None, pair_join: float = 0.5) -> dict:
    """Compare a clear wrap with two fragments that may stand alone.

    ``pair_join`` is the scripted join probability for “Morning watch” and “Cove at dawn”.
    """
    sighting = "Morning watch\nCove at dawn" if challenge else "Look for herons\nnear the jetty."
    text = f"Harbor survey\nBird count\n{sighting}\n\nWhat to pack\nPocket guide\nWarm socks"

    def script(state, questions, rng):
        if "join" in questions:
            joins = {
                ("Look for herons", "near the jetty."): 0.98,
                ("Morning watch", "Cove at dawn"): pair_join,
            }
            return {"join": joins.get((state["first"], state["second"]), 0.03)}
        roles = {
            "Harbor survey": "title",
            "Bird count": "section",
            "What to pack": "section",
            "Pocket guide": "item",
            "Warm socks": "item",
        }
        return {"role": roles.get(state["block"], "text")}

    return recover(Trial(backend, script), text)
