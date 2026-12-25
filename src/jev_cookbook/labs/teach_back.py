"""Check a learner's explanation of the median as it unfolds."""

from __future__ import annotations

from jev_cookbook import Backend, Score
from jev_cookbook.labs.trial import Trial

PASS_SCORE = 1.75


def check_explanation(trial: Trial, chunks: list[str], *, required_passes: int = 2) -> dict:
    """Track the first pass and the first run of required_passes consecutive passes for each point."""
    points = {
        "order": "Sort the numbers by value before finding the middle.",
        "even": "For an even count, take the mean of the two middle values.",
    }
    levels = ["Missing or wrong", "Partial or tentative", "Clearly explained"]
    questions = {
        name: Score(
            instructions=f"How well did the learner explain this step? {step}", criteria=levels
        )
        for name, step in points.items()
    }
    first_pass = {}
    confirmed = {}
    streak = dict.fromkeys(points, 0)
    explanation = ""
    update = 0
    for chunk in chunks:
        if not questions:
            break
        if not chunk.strip():
            continue
        explanation = f"{explanation} {chunk.strip()}".strip()
        update += 1
        answers = trial.decide({"explanation": explanation}, questions)
        for name, answer in answers.scores.items():
            if answer.score < PASS_SCORE:
                streak[name] = 0
                continue

            # A checklist that accepts a single pass would keep this tick forever.
            first_pass.setdefault(name, update)
            streak[name] += 1
            if streak[name] == required_passes:
                confirmed[name] = update
                del questions[name]

    pending = list(questions)
    if "order" in pending:
        outcome = "Ask how to arrange the numbers"
    elif "even" in pending:
        outcome = "Ask how to handle an even count"
    else:
        outcome = "Both steps covered"
    return trial.finish(outcome, first_pass_on=first_pass, confirmed_on=confirmed, pending=pending)


def run(
    *, challenge: bool = False, backend: Backend | None = None, required_passes: int = 2
) -> dict:
    """Contrast a worked example with a tentative guess followed by a mistake."""
    chunks = [
        "I sort the numbers from smallest to largest.",
        "An even count leaves two in the middle.",
        "Do I average those two?" if challenge else "I average those two.",
        "For 2, 4, 8, 10 I'd pick 4." if challenge else "For 2, 4, 8, 10 I get 6.",
    ]

    def script(state, questions, rng):
        text = state["explanation"]
        if text.endswith(chunks[0]):
            even = [9, 1, 0]
        elif text.endswith(chunks[1]):
            even = [1, 8, 1]
        elif text.endswith("pick 4."):
            even = [8, 2, 0]
        else:
            # Deliberately overrate the tentative question just like a firm answer.
            even = [0, 1, 9]
        weights = {"order": [0, 2, 8], "even": even}
        return {name: weights[name] for name in questions}

    return check_explanation(Trial(backend, script), chunks, required_passes=required_passes)
