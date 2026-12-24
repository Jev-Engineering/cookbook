"""Small helpers for the notebook exercises: score a prediction, and try one edit safely."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

UNSCORED = "unscored"
WRONG = "wrong"
RIGHT = "right"


def _comparable(value: Any) -> Any:
    """Strings ignore case and surrounding spaces; a list and a tuple with equal items are equal."""
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, (list, tuple)):
        return tuple(_comparable(item) for item in value)
    return value


@dataclass(frozen=True)
class Verdict:
    status: str
    message: str


def check_prediction(guess: Any, expected: Any, hint: str) -> Verdict:
    """Score a learner's prediction against a value the caller computed from lab code.

    A blank answer (None or an empty string) is unscored, a wrong one gets the hint, and a right
    one is confirmed. Strings match ignoring case and surrounding spaces, and a list matches a
    tuple with equal items. Nothing here reads input, so a notebook never blocks on a prompt.
    """
    if guess is None or (isinstance(guess, str) and not guess.strip()):
        return Verdict(
            UNSCORED,
            "No prediction yet. Fill in the prediction cell, run it, then run this cell again.",
        )
    if _comparable(guess) == _comparable(expected):
        return Verdict(RIGHT, "Right. The code gives this answer.")
    return Verdict(WRONG, f"Not yet. {hint}")


@contextmanager
def temporary(target: MutableMapping[str, Any] | Any, /, **changes: Any) -> Iterator[None]:
    """Change existing entries of a settings mapping, or attributes of a module, then restore them.

    Every name must already exist, so a misspelled key raises KeyError or AttributeError before
    anything changes. The original values come back even if the block raises. A key whose name is
    not a valid Python keyword (such as a tuple key) cannot be passed here: replace the module
    attribute instead, or use one of the other routes in docs/lab-notebooks.md.
    """
    is_mapping = isinstance(target, Mapping)
    for name in changes:
        if is_mapping and name not in target:
            raise KeyError(f"no setting named {name!r} to change")
        if not is_mapping and not hasattr(target, name):
            raise AttributeError(f"{target!r} has no attribute {name!r} to change")
    saved = {name: target[name] if is_mapping else getattr(target, name) for name in changes}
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
                target[name] = value
            else:
                setattr(target, name, value)
