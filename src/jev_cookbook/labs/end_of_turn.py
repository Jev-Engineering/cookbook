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


def judgment_deadline(probability: float, update: Partial, now: int) -> tuple[int, str] | None:
    """The deadline a judgment sets when it arrives at ``now``, or None to keep the silence timer.

    A score of 0.85 or more ends the turn at the reply, but no sooner than 240 ms after the
    words. A score under 0.3 extends the wait to 1800 ms after the words. Anything between
    leaves the 800 ms silence timer alone.
    """
    if probability >= 0.85:
        return max(now, update.at_ms + MIN_PAUSE_MS), "complete request"
    if probability < 0.3:
        return update.at_ms + INCOMPLETE_MS, "extended silence"
    return None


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
        elif (judged := judgment_deadline(probability, update, now)) is not None:
            deadline, reason = judged

    cut_off = current < len(updates) - 1
    baseline_cut_off = baseline < updates[-1].at_ms
    if cut_off:
        outcome = f"Cut off the speaker at {deadline} ms"
    elif reason == "extended silence":
        # Jev scored the request under 0.30, so the wait was extended. It is not "complete".
        outcome = (
            f"Waited to {deadline} ms for an unfinished request, since the score was under 0.30"
        )
    elif reason != "complete request":
        # No judgment reached 0.85, so the silence timer alone ended the turn.
        outcome = (
            f"Ended the turn at {deadline} ms on silence alone; "
            "no judgment confirmed the request was complete"
        )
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


def reply_status(result: dict, update: Partial) -> str:
    """How one judgment's reply was used: "used", "ignored" or "not reached".

    "ignored" means newer words had already arrived. "not reached" means the turn had already
    ended before the reply arrived, so Python never read it. The reply times come from listen()'s
    own record: ``ignored_at_ms`` and ``end_ms``. That record holds times only. Two replies that
    arrive in the same millisecond cannot be told apart, so this function can call a used reply
    "ignored" in that case. The lab's schedules have no such pair.
    """
    details = result["details"]
    arrival = update.at_ms + update.delay_ms
    if arrival > details["end_ms"]:
        return "not reached"
    if arrival in details["ignored_at_ms"]:
        return "ignored"
    return "used"


def timeline(result: dict, updates: list[Partial], *, title: str):
    """Draw one result's speech, replies, silence timers and judgment deadlines, in milliseconds.

    Uses the trace's scores and the schedule. Only a used reply draws a deadline, from its speech
    to the deadline it set. An ignored reply is grey, and a reply after the end is hollow.
    """
    import matplotlib.pyplot as plt

    details = result["details"]
    scores = [step["result"]["answers"]["finished"]["noul"] for step in result["trace"]]
    figure, axis = plt.subplots(figsize=(5, 3.6), layout="constrained")
    box = {"fc": "white", "ec": "none", "pad": 0.5}
    for i, update in enumerate(updates):
        lift = 0.3 * (i % 2)
        if i >= len(scores):
            axis.plot(update.at_ms, 2, "o", mfc="white", mec="grey")
            axis.text(
                update.at_ms,
                2.2 + lift,
                f"speech {i}: not reached",
                ha="center",
                fontsize=9,
                color="dimgrey",
                bbox=box,
            )
            continue
        axis.plot(update.at_ms, 2, "o", color="#1f4e79")
        axis.text(update.at_ms, 2.2 + lift, f"speech {i}", ha="center", fontsize=9, bbox=box)
        row = 0.6 - 0.25 * i
        axis.plot(
            [update.at_ms, update.at_ms + SILENCE_MS], [row, row], lw=3, color="#bbbbbb", marker=""
        )
        arrival = update.at_ms + update.delay_ms
        status = reply_status(result, update)
        if status != "used":
            face = "white" if status == "not reached" else "grey"
            axis.plot(arrival, 1.0, "s", mfc=face, mec="grey")
            axis.text(
                arrival,
                1.15 + lift,
                f"reply {i}: {status}",
                ha="center",
                fontsize=9,
                color="dimgrey",
                bbox=box,
            )
            continue
        axis.plot(arrival, 1.0, "s", color="#2e7d32")
        axis.text(
            arrival, 1.15 + lift, f"reply {i}: {scores[i]:.2f}", ha="center", fontsize=9, bbox=box
        )
        judged = judgment_deadline(scores[i], update, arrival)
        if judged is not None:
            end, why = judged
            axis.plot([update.at_ms, end], [row, row], lw=3, color="#e07b00", marker="")
            # Put the label on the open side of the bar, so it stays inside the axes.
            if end < 1000:
                axis.text(
                    end + 30,
                    row + 0.07,
                    f"{why}: {end} ms",
                    ha="left",
                    fontsize=9,
                    color="#7a4300",
                    bbox=box,
                )
            else:
                axis.text(
                    end - 30,
                    row + 0.07,
                    f"{why}: {end} ms",
                    ha="right",
                    fontsize=9,
                    color="#7a4300",
                    bbox=box,
                )
    axis.axvline(details["end_ms"], color="#b00020", ls="--")
    end = details["end_ms"]
    # The label goes on the open side of the deadline line, so it stays inside the axes.
    if end <= 1000:
        axis.text(
            end + 40,
            2.6,
            f"final deadline {end} ms",
            color="#b00020",
            fontsize=9,
            ha="left",
            bbox=box,
        )
    else:
        axis.text(
            end - 40,
            2.6,
            f"final deadline {end} ms",
            color="#b00020",
            fontsize=9,
            ha="right",
            bbox=box,
        )
    axis.set_yticks([2, 1, 0.6, 0.35, 0.1], ["speech", "replies", "timer 0", "timer 1", "timer 2"])
    axis.set_ylim(-0.05, 2.9)
    axis.set_xlim(-200, max(2000, details["end_ms"] + 300))
    axis.set_xlabel("milliseconds from the first word", fontsize=10)
    axis.set_title(title, loc="left", fontsize=10)
    return figure
