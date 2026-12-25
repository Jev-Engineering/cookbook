"""Plan follow-up work for one busy session, including corrections to queued requests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from jev_cookbook import Backend, Choice, Noul
from jev_cookbook.labs.trial import Trial


@dataclass(frozen=True)
class Message:
    """The UI provides stable IDs. Replies name 'current' or a specific task."""

    id: str
    text: str
    reply_to: str | None = None


@dataclass(frozen=True)
class Start:
    """A worker tries to claim the queue head by its original message ID."""

    id: str


def route(trial: Trial, state: dict) -> str:
    """Require agreement about stopping before changing the addressed task."""
    result = trial.decide(
        state,
        {
            "route": Choice(
                instructions="How should this message affect the session?",
                criteria={
                    "steer": "Refine the work already in progress.",
                    "queue": "Schedule separate work for later.",
                    "interrupt": "Stop the addressed task.",
                },
            ),
            "stop": Noul(instructions="Does the message explicitly cancel the addressed task?"),
        },
    )
    answer = result["route"]
    stop = result["stop"].noul
    if answer.probabilities[answer.choice] < 0.90:
        return "review"
    if answer.choice == "interrupt":
        return "interrupt" if stop >= 0.90 and state["reply_to"] is not None else "review"
    if stop > 0.10 or state["reply_to"] not in (None, "current"):
        return "review"
    return answer.choice


def plan(trial: Trial, current: str, events: Sequence[Message | Start]) -> dict:
    """Simulate one turn. Hold replay on the first conflict or explicit current stop."""
    seen = {}
    pending = {}
    naive_replay = []
    cancelled = []
    started = []
    steered = []
    blocked_by = None
    unread = []
    for index, message in enumerate(events):
        if isinstance(message, Start):
            if message.id in cancelled or message.id in started:
                continue  # A stale dispatch cannot claim the next item instead.
            if not pending or message.id != next(iter(pending)):
                raise ValueError("Only the first pending task can start")
            del pending[message.id]
            started.append(message.id)
            continue

        key, target = message.id, message.reply_to
        if not key or key == "current":
            raise ValueError("Use a nonempty message ID distinct from 'current'")
        if key in seen:
            if seen[key] != message:
                raise ValueError("A message ID cannot identify two different events")
            continue
        seen[key] = message
        if target in started:
            action = "started"  # The queue no longer owns that work.
        elif target not in (None, "current") and target not in pending:
            action = "review"  # A stale reply must never fall back to the active task.
        else:
            action = route(
                trial,
                {
                    "current": current,
                    "guidance": [seen[item].text for item in steered],
                    "message": message.text,
                    "reply_to": target,
                    "addressed": current if target in (None, "current") else pending[target],
                },
            )

        if action == "queue":
            pending[key] = message.text
            naive_replay.append(key)
        elif action == "steer":
            steered.append(key)
        elif action == "interrupt" and target in pending:
            del pending[target]
            cancelled.append(target)
        else:
            if action == "started":
                outcome = f"{target} already started"
            else:
                outcome = "Pause current work" if action == "interrupt" else "Review the message"
            blocked_by = key
            unread = [m.id for m in events[index + 1 :]]
            break
    else:
        if pending:
            outcome = "Replay " + " then ".join(pending)
        elif steered:
            count = len(steered)
            noun = "message" if count == 1 else "messages"
            cancel = f", cancelled {', '.join(cancelled)}" if cancelled else ""
            outcome = f"Steered {count} {noun}{cancel}. No follow-ups."
        else:
            outcome = "No follow-ups"

    return trial.finish(
        outcome,
        naive_replay=naive_replay,
        replay=list(pending) if blocked_by is None else [],
        held=list(pending) if blocked_by is not None else [],
        steered=steered,
        cancelled=cancelled,
        started=started,
        blocked_by=blocked_by,
        unread=unread,
    )


def run(
    *, challenge: bool = False, backend: Backend | None = None, correction_stop: float = 0.98
) -> dict:
    """Compare a normal handoff with one last correction to the older request.

    correction_stop is the scripted stop score for that correction (0.98 in the lab).
    """
    opening = "Open the introduction with a failure case."
    correction = "Skip the changelog."
    messages = [
        Message("lead", opening, "current"),
        Message("changelog", "After that, update the changelog."),
        Message("index", "Then refresh the index."),
    ]
    if challenge:
        messages.append(Message("correction", correction, "changelog"))

    def script(state, questions, rng):
        if state["message"] == correction:
            return {"route": {"interrupt": 96, "steer": 4}, "stop": correction_stop}
        if state["message"] == opening:
            return {"route": {"steer": 95, "queue": 5}, "stop": 0.01}
        return {"route": {"queue": 94, "steer": 6}, "stop": 0.02}

    return plan(Trial(backend, script), "Draft a guide introduction.", messages)
