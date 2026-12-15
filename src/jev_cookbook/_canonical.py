"""Lightweight shared validation and canonical serialization (private; see docs/backends.md)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import date
from numbers import Real
from typing import Any

MAX_DEPTH = 64  # the fixture nesting limit (docs/fixtures.md): containers nested at most this deep


_IMAGE_FORMATS = {"png": "png", "jpeg": "jpeg", "jpg": "jpeg"}


def finite_number(
    value: Any, name: str, *, unit: bool = False, positive: bool = False, what: str = "number"
) -> float:
    """Return a finite non-negative real as a float, optionally in [0, 1] or positive.

    Booleans are not numbers here. Signed zero is preserved unless ``positive`` is set;
    with both options, the accepted interval is (0, 1]. ``what`` only words the error for a
    value that is not a finite real ("must be a finite number", or "... number of seconds").
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite {what}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite {what}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite {what}")
    if number < 0 or (unit and number > 1) or (positive and number == 0):
        if unit:
            bound = "in (0, 1]" if positive else "in [0, 1]"
        else:
            bound = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be {bound}")
    return number


def seconds(value: Any, name: str, *, positive: bool = False) -> float:
    """A finite, non-negative (or, with ``positive``, strictly positive) number of seconds.

    The one seconds rule of the package (#532): ``frames`` checks frame timestamps and window
    parameters with it and ``evaluation`` checks transition times and tolerances with it, so the
    two cannot drift apart. It is :func:`finite_number` with the error worded in seconds: booleans
    and non-reals are refused, an overflowing ``float`` conversion is a ``ValueError`` chained to
    the ``OverflowError``, and ``-0.0`` stays ``-0.0`` unless ``positive`` refuses it.
    """
    return finite_number(value, name, positive=positive, what="number of seconds")


def is_iso_date(value: Any) -> bool:
    """Whether a string is a real calendar date written exactly YYYY-MM-DD."""
    try:
        return isinstance(value, str) and date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def recorded_answer_dates(result: Any) -> set[str]:
    """Recorded answer dates; refuse a result with no recorded answer to check against."""
    answers = getattr(result, "answers", {})
    if not isinstance(answers, Mapping):
        raise TypeError("result.answers must be a mapping of answers with provenance")
    dates = set()
    for answer in answers.values():
        provenance = getattr(answer, "provenance", None)
        if provenance is None or not hasattr(provenance, "source"):
            raise TypeError("each answer must provide provenance with a source and date")
        if provenance.source == "recorded":
            recorded_date = getattr(provenance, "date", None)
            if not is_iso_date(recorded_date):
                raise ValueError("recorded answer provenance requires a YYYY-MM-DD date")
            dates.add(recorded_date)
    if not dates:
        raise ValueError("result must contain at least one recorded answer with provenance")
    return dates


def canonical_image_format(declared: Any) -> str:
    """Return the one canonical spelling (``"png"`` or ``"jpeg"``) of a declared image format.

    Case-insensitive; ``jpg`` is an alias of ``jpeg``. This is the only place the aliases are
    defined: asset validation and the replay-key envelope both use it, so identical image bytes
    key identically however the format was spelled. Raises ``ValueError`` for anything else.
    """
    canonical = _IMAGE_FORMATS.get(declared.lower()) if isinstance(declared, str) else None
    if canonical is None:
        raise ValueError("image asset format must be png or jpeg (jpg is an alias of jpeg)")
    return canonical


def string_values(value: Any, *, include_keys: bool = False):
    """Yield strings in traversal order, optionally including object keys before their values.

    Only values can carry image references, so keys stay excluded by default. Shared by
    ``backends`` (asset references) and ``vision`` (reference counts and request text).
    """
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, part in value.items():
            if include_keys:
                yield from string_values(key, include_keys=True)
            yield from string_values(part, include_keys=include_keys)
    elif isinstance(value, (list, tuple)):
        for part in value:
            yield from string_values(part, include_keys=include_keys)


def check_depth(value: Any, where: str = "value", limit: int = MAX_DEPTH) -> None:
    """Raise ``ValueError`` if lists/tuples/dicts in ``value`` nest deeper than ``limit``.

    The outermost container is level 1 (the same count as the fixture validator, which counts
    the line as level 1); a scalar adds no level. Iterative on purpose: it never recurses, so
    a very deep value is a readable ``ValueError`` and not a ``RecursionError``, the answer is
    the same on every interpreter, and a self-referencing container is caught too.
    """
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        kind = type(item)
        if kind in (list, tuple):
            children: Any = item
        elif kind is dict:
            children = item.values()
        else:
            continue
        if depth + 1 > limit:
            raise ValueError(f"{where}: nested deeper than {limit} levels (see docs/fixtures.md)")
        stack.extend((child, depth + 1) for child in children)


def check_question_depth(content: Mapping[str, Any], name: str) -> None:
    """Limit instructions and each criterion independently, without counting wrappers."""
    check_depth(content.get("instructions"), f"question {name!r} instructions", MAX_DEPTH)
    criteria = content.get("criteria")
    parts = criteria.items() if isinstance(criteria, dict) else enumerate(criteria or ())
    for label, part in parts:
        check_depth(part, f"question {name!r} criteria[{label!r}]", MAX_DEPTH)


def plain_json(value: Any, where: str = "value", max_depth: int | None = None) -> Any:
    """Return a deep copy of ``value`` restricted to plain JSON types.

    Accepted: ``str``, ``bool``, ``int``, finite ``float``, ``None``, ``list``/``tuple``
    (copied to ``list``) and ``dict`` with ``str`` keys. Anything else (numpy scalars,
    sets, dataclasses, NaN, infinity) raises ``TypeError`` or ``ValueError`` naming
    the offending path, so a bad state fails loudly instead of hashing differently. Nesting
    deeper than ``max_depth`` raises ``ValueError``; the default ``None`` applies no limit, so
    shared callers (simulation, questions) behave as they always did. ``replay_key`` passes 64.
    """
    if max_depth is not None:
        check_depth(value, where, max_depth)
    return _plain(value, where)


def _plain(value: Any, where: str) -> Any:
    kind = type(value)
    if value is None or kind in (str, bool, int):
        return value
    if kind is float:
        if not math.isfinite(value):
            raise ValueError(f"{where}: NaN and infinity are not valid JSON")
        return value
    if kind in (list, tuple):
        return [_plain(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if kind is dict:
        out: dict[str, Any] = {}
        for k, v in value.items():
            if type(k) is not str:
                raise TypeError(f"{where}: dict keys must be str, got {type(k).__name__}")
            out[k] = _plain(v, f"{where}[{k!r}]")
        return out
    raise TypeError(
        f"{where}: {kind.__name__} is not plain JSON "
        "(use str, int, float, bool, None, list, dict; convert numpy values with .item())"
    )


def canonical_json(value: Any, max_depth: int | None = None) -> str:
    """Serialize plain JSON deterministically (the string that replay keys hash).

    Object keys keep the order they were written in (that is the order the SDK sends);
    callers sort where order is provably irrelevant. No whitespace, ``ensure_ascii=True``
    (pure ASCII text), ``allow_nan=False``, floats via Python's shortest round-trip
    ``repr`` (identical on every platform and Python 3.10 to 3.14). Strings are hashed
    exactly as written: no newline or Unicode normalization. Nesting past ``max_depth``
    raises ``ValueError`` (see :func:`plain_json`).
    """
    return json.dumps(
        plain_json(value, max_depth=max_depth),
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
