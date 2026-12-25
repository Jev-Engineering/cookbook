"""Choose a commentary line or let the audience hear the crowd."""

from __future__ import annotations

from jev_cookbook import Backend, Choice
from jev_cookbook.labs.trial import Trial


def choose_cue(trial: Trial, event: str, word_limit: int, lines: dict[str, str]) -> dict[str, str]:
    """Offer only approved lines that fit. Reserve 'silence' for the ambient sound."""
    if "silence" in lines:
        raise ValueError("The cue name 'silence' is reserved")
    available = {name: text for name, text in lines.items() if 0 < len(text.split()) <= word_limit}
    if not available:
        return {"cue": "silence", "reason": "no line fits", "text": ""}

    question = Choice(
        instructions="Pick the line that adds the most context, or preserve the crowd sound.",
        criteria={**available, "silence": "Let the audience hear the crowd alone."},
    )
    state = {"event": event, "word_limit": word_limit}
    answer = trial.decide(state, {"cue": question})["cue"]
    if answer.probabilities[answer.choice] <= 0.5:
        return {"cue": "silence", "reason": "no majority", "text": ""}
    if answer.choice == "silence":
        return {"cue": "silence", "reason": "crowd selected", "text": ""}
    return {"cue": answer.choice, "reason": "line selected", "text": available[answer.choice]}


def run(*, challenge: bool = False, backend: Backend | None = None, short_limit: int = 3) -> dict:
    """Plan two breaks after a tying basket. The challenge shortens the first break to short_limit words."""
    lines = {
        "score": "All square at forty.",
        "comeback": "Riverside scored ten unanswered points to draw level.",
    }
    timeout = "A timeout follows the tying basket. The arena is quiet."
    chant = "The crowd starts chanting Riverside's name."

    def script(state, questions, rng):
        weights = (
            {"comeback": 80, "score": 15, "silence": 5}
            if state["event"] == timeout
            else {"comeback": 2, "score": 10, "silence": 90}
        )
        return {"cue": {name: weights.get(name, 0) for name in questions["cue"].criteria}}

    trial = Trial(backend, script)
    first = choose_cue(trial, timeout, short_limit if challenge else 8, lines)
    second = choose_cue(trial, chant, 4, lines)
    return trial.finish(
        f"Timeout -> {first['cue']} / Chant -> {second['cue']}",
        timeout=first,
        chant=second,
    )
