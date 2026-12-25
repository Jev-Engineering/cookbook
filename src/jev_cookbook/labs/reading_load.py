"""Replay clause judgments against an editor's required idea lifetimes."""

from __future__ import annotations

from jev_cookbook import Backend, Choice
from jev_cookbook.labs.trial import Trial


def read_clauses(trial: Trial, clauses: list[tuple[str, dict[str, str]]]) -> list[dict[str, str]]:
    """Ask about every idea introduced so far, showing only the passage read so far."""
    prefix = []
    questions = {}
    judgments = []
    for text, introduced in clauses:
        prefix.append(text)
        for name, idea in introduced.items():
            questions[name] = Choice(
                instructions=f"While following the latest clause, how would you treat {idea}?",
                criteria={
                    "active": "Needed now or still pending.",
                    "background": "Can be set aside now.",
                    "unknown": "The wording leaves its role unclear.",
                },
            )
        result = trial.decide({"clauses": prefix.copy()}, questions.copy())
        judgments.append(
            {
                name: answer.choice if answer.probabilities[answer.choice] > 0.5 else "unknown"
                for name, answer in result.choices.items()
            }
        )
    return judgments


def replay(
    judgments: list[dict[str, str]], *, required: dict[str, tuple[int, int]], budget: int
) -> dict:
    """Keep each required idea through its last use. Clause numbers start at one."""
    if type(budget) is not int or budget < 0:
        raise ValueError("Use a nonnegative integer budget")
    for name, (start, end) in required.items():
        if (
            type(start) is not int
            or type(end) is not int
            or not 1 <= start <= end <= len(judgments)
        ):
            raise ValueError(f"Invalid clause range for {name}")

    history = []
    over_budget = []
    for number, row in enumerate(judgments, 1):
        if not set(row.values()) <= {"active", "background", "unknown"}:
            raise ValueError(f"Invalid judgment at clause {number}")
        needed = {name for name, (start, end) in required.items() if start <= number <= end}
        if not needed <= row.keys():
            raise ValueError(f"Missing required judgment at clause {number}")
        proposed = {name for name, label in row.items() if label == "active"}
        unknown = {name for name, label in row.items() if label == "unknown"}
        checked = proposed | needed
        if len(checked) > budget:
            over_budget.append(number)
        history.append(
            {
                "clause": number,
                "proposed": sorted(proposed),
                "restored": sorted(needed - proposed),
                "checked": sorted(checked),
                "unknown": sorted(unknown),
            }
        )
    return {"budget": budget, "history": history, "over_budget": over_budget}


def run(*, challenge: bool = False, backend: Backend | None = None, budget: int = 2) -> dict:
    """Simulate dropping the condition just before the move it governs. Budget is the idea limit."""
    clauses = [
        ("If the ferry is running,", {"ferry": "the ferry condition"}),
        ("find the island marked with a star", {"island": "the starred destination"}),
        ("and move the blue pawn there.", {"pawn": "the blue pawn"}),
        ("In all cases, reset the timer.", {"timer": "the timer reset"}),
    ]
    active = [
        {"ferry"},
        {"ferry", "island"},
        {"island", "pawn"} if challenge else {"ferry", "island", "pawn"},
        {"timer"},
    ]

    def script(state, questions, rng):
        selected = active[len(state["clauses"]) - 1]
        return {name: "active" if name in selected else "background" for name in questions}

    trial = Trial(backend, script)
    judgments = read_clauses(trial, clauses)
    details = replay(judgments, required={"ferry": (1, 3)}, budget=budget)
    return trial.finish(outcome_for(judgments, details), **details)


def outcome_for(judgments: list[dict[str, str]], details: dict) -> str:
    """The outcome for one replay. Decided findings come first; uncertain ideas are named beside them.

    A restore counts as a dropped condition only when Jev labelled the idea "background" at that
    clause. "Over budget" counts every idea the rule keeps at a clause, including the required
    ideas Python restores, so the sentence does not credit Jev's judgments alone.
    """
    dropped = any(
        judgments[step["clause"] - 1].get(name) == "background"
        for step in details["history"]
        for name in step["restored"]
    )
    uncertain = any(step["unknown"] for step in details["history"])
    over_budget = bool(details["over_budget"])
    if dropped:
        outcome = "Review the dropped condition"
        if uncertain:
            outcome += ". Uncertain ideas wait for review too"
    elif uncertain:
        outcome = "Review uncertain ideas"
        if over_budget:
            outcome += ". Over budget once required ideas are kept"
    elif over_budget:
        outcome = "Split the game rule"
    else:
        outcome = "Rule fits the budget"
    return outcome
