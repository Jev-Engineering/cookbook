"""Catch commitments once per transcript turn, even when meeting windows overlap."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from jev_cookbook import Backend, Noul
from jev_cookbook.labs.trial import Trial


@dataclass(frozen=True)
class Turn:
    seq: int
    speaker: str
    text: str


def collect(trial: Trial, windows: list[list[Turn]]) -> dict:
    """Accept immutable turns in increasing order, allowing any number of replays."""
    seen: dict[int, Turn] = {}
    history = []
    commitments = []
    review = []
    duplicates = 0
    for window in windows:
        for turn in window:
            if turn.seq in seen:
                if turn != seen[turn.seq]:
                    raise ValueError("A previously processed turn changed. Rebuild the transcript.")
                duplicates += 1
                continue
            if history and turn.seq < history[-1]["seq"]:
                raise ValueError("A new turn arrived out of order. Rebuild the transcript.")

            result = trial.decide(
                {"context": history, "current": asdict(turn)},
                {
                    "commitment": Noul(
                        instructions=(
                            "Does the current speaker definitely agree to do a task in this "
                            "turn? Use context to resolve short replies. Ignore earlier promises."
                        )
                    )
                },
            )
            probability = result["commitment"].noul
            if probability >= 0.85:
                commitments.append(turn.seq)
            elif probability > 0.15:
                review.append(turn.seq)

            seen[turn.seq] = turn
            history = [*history[-1:], asdict(turn)]

    return trial.finish(
        f"Captured {len(commitments)} commitment{'s' if len(commitments) != 1 else ''}",
        commitments=commitments,
        review=review,
        duplicates=duplicates,
    )


def run(*, challenge: bool = False, backend: Backend | None = None, replay_last: int = 0) -> dict:
    """Compare an acceptance with a tentative reply in the second window.

    ``replay_last`` appends one more window that repeats the last that many turns. Zero is the default.
    """
    turns = [
        Turn(1, "Ari", "Who will draft the exhibit caption?"),
        Turn(2, "Bo", "I will."),
        Turn(3, "Bo", "Can someone check my numbers?"),
        Turn(4, "Cy", "I might have time." if challenge else "I will."),
    ]
    windows = [turns[:2], turns[1:], turns[2:]]
    if replay_last:
        windows.append(turns[-replay_last:])

    def script(state, questions, rng):
        current = state["current"]
        if current["text"] == "I will.":
            return {"commitment": 0.96 if state["context"][-1]["text"] == turns[0].text else 0.92}
        if current["text"] == "I might have time.":
            return {"commitment": 0.42}
        return {"commitment": 0.03}

    return collect(Trial(backend, script), windows)
