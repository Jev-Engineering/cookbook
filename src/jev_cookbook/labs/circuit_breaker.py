"""Simulate a circuit breaker whose recommendations can arrive late."""

from __future__ import annotations

from dataclasses import dataclass

from jev_cookbook import Backend, Choice
from jev_cookbook.labs.trial import Trial

COOLDOWN = 3
MAX_AGE = 1
MIN_WEIGHT = 0.70


@dataclass(frozen=True)
class Advice:
    """Attach the original sample's metadata to a Choice answer."""

    revision: int
    sampled_at: int
    action: str
    weight: float


@dataclass
class Breaker:
    """Process events serially, in tick order. Only one probe can own a ticket."""

    revision: int = 0
    retry_at: int | None = None
    ticket: int | None = None

    @property
    def phase(self) -> str:
        if self.ticket is not None:
            return "probing"
        return "closed" if self.retry_at is None else "open"

    def apply(self, advice: Advice, now: int) -> str:
        if advice.revision != self.revision:
            return "outdated revision"
        if not 0 <= now - advice.sampled_at <= MAX_AGE:
            return "invalid sample age"
        if not MIN_WEIGHT <= advice.weight <= 1:
            return "uncertain"
        if advice.action == "open" and self.phase == "closed":
            self.retry_at = now + COOLDOWN
            self.revision += 1
            return "traffic paused"
        if advice.action != "probe" or self.retry_at is None:
            return "no change"
        if self.ticket is not None:
            return "probe in flight"
        if now < self.retry_at:
            return "cooling down"
        self.revision += 1
        self.ticket = self.revision
        return "probe started"

    def resolve(self, ticket: int, now: int, *, success: bool) -> str:
        """A delayed or duplicate completion cannot release a newer probe."""
        if self.ticket is None or ticket != self.ticket:
            return "ignored result"
        self.ticket = None
        self.retry_at = None if success else now + COOLDOWN
        self.revision += 1
        return "traffic restored" if success else "cooldown restarted"


def run(*, challenge: bool = False, backend: Backend | None = None) -> dict:
    """Replay a delayed recommendation and a duplicate completion in a toy service."""
    breaker = Breaker()
    question = Choice(
        instructions="What does the latest telemetry suggest for thumbnail service traffic?",
        criteria={
            "open": "Repeated failures suggest pausing traffic.",
            "probe": "Recovery signals suggest testing one request.",
            "hold": "Evidence is mixed. Keep the current policy.",
        },
    )

    def script(state, questions, rng):
        if state["timeouts"] >= 8:
            return {"advice": {"open": 91, "hold": 9}}
        return {"advice": {"probe": 82, "hold": 18}}

    trial = Trial(backend, script)

    def ask(tick: int, timeouts: int) -> Advice:
        revision = breaker.revision
        state = {"phase": breaker.phase, "health_checks": 10, "timeouts": timeouts}
        answer = trial.decide(state, {"advice": question})["advice"]
        return Advice(revision, tick, answer.choice, answer.probabilities[answer.choice])

    events = [breaker.apply(ask(0, 9), now=0)]
    early = ask(1, 1)
    events.append(breaker.apply(early, now=1))
    events.append(breaker.apply(early, now=3))  # Old evidence after the cooldown.
    events.append(breaker.apply(ask(3, 0), now=3))
    competing = ask(4, 0)
    events.append(breaker.apply(competing, now=4))
    ticket = breaker.ticket
    if ticket is not None:
        events.append(breaker.resolve(ticket, now=5, success=not challenge))
        events.append(breaker.resolve(ticket, now=5, success=True))
        events.append(breaker.apply(competing, now=5))  # Recent sample, older revision.

    return trial.finish(
        f"Breaker {breaker.phase}",
        events=events,
        revision=breaker.revision,
        retry_at=breaker.retry_at,
        probe_ticket=ticket,
    )
