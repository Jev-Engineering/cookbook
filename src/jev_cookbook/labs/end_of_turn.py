"""Simulate word arrivals and delayed judgments on a single voice request."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush

from jev_cookbook import Backend, Noul
from jev_cookbook.labs.trial import Trial

MIN_PAUSE_MS = 240
SILENCE_MS = 800
INCOMPLETE_MS = 1800


@dataclass(frozen=True)
class Partial:
    """One transcript revision with a simulated round trip for its answer."""

    at_ms: int
    text: str
    delay_ms: int


def listen(trial: Trial, updates: list[Partial]) -> dict:
    """End one turn. A new transcript wins a tie with an answer or a timeout."""
    if not updates:
        raise ValueError("At least one transcript is required")
    finished = Noul(
        instructions="Has the speaker finished a request?",
        criteria={
            "true": "The request stands on its own.",
            "false": "The speaker trails off or still needs to supply a detail.",
        },
    )

    # Sort by simulated time, then process speech before replies at the same time.
    speech, reply = 0, 1
    events = []
    baseline = updates[0].at_ms + SILENCE_MS
    for revision, update in enumerate(updates):
        if update.at_ms < 0 or update.delay_ms < 0 or not update.text.strip():
            raise ValueError("Use nonnegative times and a nonempty transcript")
        if revision and update.at_ms <= updates[revision - 1].at_ms:
            raise ValueError("Transcript times must increase")
        if update.at_ms <= baseline:
            baseline = update.at_ms + SILENCE_MS
        heappush(events, (update.at_ms, speech, revision, None))

    deadline = None
    ignored = []
    while events:
        now, kind, revision, probability = heappop(events)
        if deadline is not None and now > deadline:
            break
        update = updates[revision]
        if kind == speech:
            current = revision
            deadline = now + SILENCE_MS
            reason = "silence"
            result = trial.decide({"transcript": update.text}, {"finished": finished})
            # The backend is synchronous. Hold its answer until the simulated delivery.
            heappush(events, (now + update.delay_ms, reply, revision, result["finished"].noul))
        elif revision != current:
            ignored.append(now)
        elif probability >= 0.85:
            deadline = max(now, update.at_ms + MIN_PAUSE_MS)
            reason = "complete request"
        elif probability < 0.3:
            deadline = update.at_ms + INCOMPLETE_MS
            reason = "extended silence"

    cut_off = current < len(updates) - 1
    baseline_cut_off = baseline < updates[-1].at_ms
    if cut_off:
        outcome = f"Cut off the speaker at {deadline} ms"
    elif baseline_cut_off:
        outcome = (
            f"Kept the full request at {deadline} ms (silence alone cuts off at {baseline} ms)"
        )
    else:
        outcome = f"Kept the full request at {deadline} ms ({baseline} ms with silence alone)"
    return trial.finish(
        outcome,
        transcript=updates[current].text,
        end_ms=deadline,
        cut_off=cut_off,
        reason=reason,
        ignored_at_ms=ignored,
        silence_only_end_ms=baseline,
        silence_only_cut_off=baseline_cut_off,
    )


def schedule(*, challenge: bool = False) -> list[Partial]:
    """The three transcript revisions, with the simulated time and round trip of each."""
    return [
        Partial(0, "Send a message", 520),
        Partial(100, "Send a message to", 80),
        Partial(1400 if challenge else 400, "Send a message to Sarah saying I have the map", 90),
    ]


def run(
    *,
    challenge: bool = False,
    backend: Backend | None = None,
    partial_score: float = 0.06,
) -> dict:
    """Stretch a pause before the recipient's name while the first reply is in flight.

    ``partial_score`` is the answer for the partial request, "Send a message to".
    """
    updates = schedule(challenge=challenge)

    def script(state, questions, rng):
        probabilities = {
            "Send a message": 0.90,
            "Send a message to": partial_score,
            "Send a message to Sarah saying I have the map": 0.96,
        }
        return {"finished": probabilities[state["transcript"]]}

    return listen(Trial(backend, script), updates)
