"""Retire a local event classifier when sampled teacher judgments diverge."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from jev_cookbook import Backend, Choice
from jev_cookbook.labs.trial import Trial

TITLES = (
    "Stream an etching demo from home",
    "Linocuts at the north gate",
    "Online lecture open to students",
    "Online Gallery workshop in the East Wing",
    "Join a virtual tour with a headset",
    "Ceramics class in Hall B",
    "Join a video-only sketch club",
    "See porcelain in the courtyard",
    "Virtual Q&A from home",
    "Bookbinding in Studio A",
    "Dial in for an artist talk",
    "Walk the sculpture trail",
)


# The old feed used just two words for remote events.
REMOTE_WORDS = frozenset({"online", "stream"})


def proxy(title: str) -> str:
    """Label an event remote when its title contains one of REMOTE_WORDS."""
    return "remote" if REMOTE_WORDS.intersection(title.lower().split()) else "onsite"


def teacher(trial: Trial, title: str) -> str | None:
    question = Choice(
        instructions="How can visitors attend this museum event?",
        criteria={"remote": "Attend from elsewhere", "onsite": "Visit the museum in person"},
    )
    answer = trial.decide({"title": title}, {"venue": question})["venue"]
    return answer.choice if answer.probabilities[answer.choice] >= 0.8 else None


def serve(trial: Trial, titles: Iterable[str], audit_even: bool) -> dict:
    """Audit after publication. Only future events benefit from a switch."""
    recent = deque(maxlen=3)
    demoted_after = None
    scorable = matches = 0
    history = []
    for event, title in enumerate(titles, 1):
        local = demoted_after is None
        audit = local and (event <= 4 or (event % 2 == 0) == audit_even)
        if local:
            released = proxy(title)
            judgment = teacher(trial, title) if audit else None
            if judgment is not None:
                match = released == judgment
                scorable += 1
                matches += int(match)
                recent.append(match)
                if recent.count(False) >= 2:
                    demoted_after = event
        else:
            released = judgment = teacher(trial, title)
        history.append(
            {
                "event": event,
                "source": "proxy" if local else "teacher",
                "released": released,
                "audit": audit,
                "teacher": judgment,
            }
        )
    return {
        "history": history,
        "demoted_after": demoted_after,
        "audit_matches": matches,
        "scorable_audits": scorable,
    }


def run(*, challenge: bool = False, backend: Backend | None = None) -> dict:
    """Move the audit by one event while keeping the stream and teacher fixed."""
    remote_weights = (96, 3, 89, 92, 95, 5, 91, 8, 98, 9, 86, 2)
    by_title = dict(zip(TITLES, remote_weights, strict=True))

    def script(state, questions, rng):
        weight = by_title[state["title"]]
        return {"venue": {"remote": weight, "onsite": 100 - weight}}

    trial = Trial(backend, script)
    report = serve(trial, TITLES, audit_even=challenge)

    # In the independent attendance register, the Online Gallery is a physical room.
    remote_events = {1, 3, 5, 7, 9, 11}
    errors = []
    withheld = []
    for row in report["history"]:
        event = row["event"]
        gold = "remote" if event in remote_events else "onsite"
        if row["released"] is None:
            withheld.append(event)
        elif row["released"] != gold:
            errors.append(event)
    switch = report["demoted_after"]
    status = "Proxy still active" if switch is None else f"Proxy retired after event {switch}"
    held_back = ""
    if withheld:
        noun = "event" if len(withheld) == 1 else "events"
        held_back = f" {len(withheld)} {noun} withheld, because the teacher was unsure."
    return trial.finish(
        f"{status}. Readers saw {len(errors)} errors.{held_back}",
        error_events=errors,
        withheld=withheld,
        **report,
    )
