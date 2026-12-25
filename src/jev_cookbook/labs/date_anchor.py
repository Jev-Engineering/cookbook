"""Pick the relevant weekday in a note, then resolve it against a fixed calendar."""

from __future__ import annotations

import re
from datetime import date, timedelta

from jev_cookbook import Backend, Choice
from jev_cookbook.labs.trial import Trial
from jev_cookbook.questions import MAX_CHOICE_OPTIONS

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
# Limit case matching to ASCII inside the phrase, keeping both word boundaries Unicode-aware.
NEXT_DAY = re.compile(r"\b(?ai:next (" + "|".join(WEEKDAYS) + r"))\b")


def next_weekday(received: date, weekday: str) -> date:
    """Our desk uses the first occurrence strictly after receipt, even on the same weekday."""
    offset = (WEEKDAYS.index(weekday) - received.weekday()) % 7
    return received + timedelta(days=offset or 7)


def pickup(trial: Trial, message: str, received: date) -> dict:
    """Resolve one pickup commitment in a note using the desk's weekday convention."""
    mentions = list(NEXT_DAY.finditer(message))
    context = {"message": message, "received": received.isoformat()}
    # Leave one slot for "ask". Truncating the note could hide the actual pickup.
    if not mentions or len(mentions) + 1 > MAX_CHOICE_OPTIONS:
        return trial.finish("Ask for a pickup day", pickup_date=None, **context)

    # Offer only phrases the sender wrote. Keep repeated mentions distinct by position.
    candidates = {f"day_{i}": match for i, match in enumerate(mentions, 1)}
    options = {name: match[0] for name, match in candidates.items()}
    options["ask"] = "No single pickup day is confirmed."
    answers = trial.decide(
        {"message": message},
        {
            "pickup": Choice(
                instructions="Which mention, in reading order, commits to picking up the camera?",
                criteria=options,
            )
        },
    )
    selected = answers["pickup"]
    if selected.choice == "ask" or selected.probabilities[selected.choice] < 0.75:
        return trial.finish("Confirm which day is pickup", pickup_date=None, **context)

    phrase = candidates[selected.choice]
    day = next_weekday(received, phrase[1].title()).isoformat()
    return trial.finish(f"Pickup on {day}", pickup_date=day, phrase=phrase[0], **context)


def run(
    *, challenge: bool = False, backend: Backend | None = None, received: date = date(2026, 12, 31)
) -> dict:
    """Compare a confirmed pickup and a choice the customer hasn't made. The receipt date is an input."""
    confirmed = "I'll pick up the camera next Thursday. Send a reminder next Tuesday."
    undecided = "I could pick up the camera next Thursday or next Tuesday. Let me check."

    def script(state, questions, rng):
        if state["message"] == confirmed:
            return {"pickup": {"day_1": 94, "day_2": 4, "ask": 2}}
        return {"pickup": {"day_1": 45, "day_2": 45, "ask": 10}}

    trial = Trial(backend, script)
    return pickup(trial, undecided if challenge else confirmed, received)
