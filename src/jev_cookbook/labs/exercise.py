"""Small helpers for the notebook exercises: score a prediction, and try one edit safely."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

UNSCORED = "unscored"
WRONG = "wrong"
RIGHT = "right"


@dataclass(frozen=True)
class Verdict:
    status: str
    message: str


def check_prediction(guess: Any, expected: Any, hint: str) -> Verdict:
    """Score a learner's prediction against a value the caller computed from lab code.

    A blank answer (None or an empty string) is unscored, a wrong one gets the hint, and a right
    one is confirmed. Nothing here reads input, so a notebook never blocks on a prompt.
    """
    if guess is None or (isinstance(guess, str) and not guess.strip()):
        return Verdict(UNSCORED, "No prediction yet. Fill in the blank and run this cell again.")
    if guess == expected:
        return Verdict(RIGHT, "Right. The code gives this answer.")
    return Verdict(WRONG, f"Not yet. {hint}")


@contextmanager
def temporary(target: MutableMapping[str, Any] | Any, **changes: Any) -> Iterator[None]:
    """Change entries of a settings mapping, or attributes of a module, then restore them.

    The original values come back even if the block raises. A key or attribute that did not
    exist before is removed again.
    """
    missing = object()
    is_mapping = isinstance(target, Mapping)
    saved: dict[str, Any] = {}
    for name in changes:
        saved[name] = target.get(name, missing) if is_mapping else getattr(target, name, missing)
    try:
        for name, value in changes.items():
            if is_mapping:
                target[name] = value
            else:
                setattr(target, name, value)
        yield
    finally:
        for name, value in saved.items():
            if is_mapping:
                if value is missing:
                    target.pop(name, None)
                else:
                    target[name] = value
            elif value is missing:
                delattr(target, name)
            else:
                setattr(target, name, value)
