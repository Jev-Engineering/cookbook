"""Opt-in pytest plugin that runs one deterministic shard of the selected tests (#816).

This file is the only module in its directory, which has no ``__init__.py``. CI runs the plain
``pytest`` launcher from the repository root and adds just this directory to the import path::

    pytest -o pythonpath=tools/pytest_plugins -p cookbook_ci_shard --ci-shard-index=2 --ci-shard-count=2

The launcher does not put the repository root or ``tools`` on ``sys.path``, so no other module of
the repository becomes importable by its bare name in the controller, in pytest-xdist workers or in
test subprocesses. No ``PYTHONPATH`` is set, and nothing is installed or registered globally.

Nothing is registered unless ``-p cookbook_ci_shard`` is given, so a plain ``pytest`` is unchanged.

Each test belongs to exactly one shard, chosen from a SHA-256 of its node id. The first eight bytes
of the digest are read as an unsigned integer ``value`` below 2**64, and the shard is
``1 + value * count // 2**64``. That cuts the range into ``count`` ranges of equal width using
integers only, and the result is always 1 to ``count``. A remainder of the same integer split
recorded test time 57/43 across two shards, while equal ranges split it about 50/50. The choice
does not depend on the other tests, on collection order, on the process or on ``PYTHONHASHSEED``,
so every pytest-xdist worker (each one collects the whole suite) computes the same partition.
Sharding runs last in ``pytest_collection_modifyitems``, after ``-k``, ``-m`` and ``--deselect``
have narrowed the selection, and reports what it removes through ``pytest_deselected``. Fixtures
and the optional SDK are untouched, so a test that runs in a shard runs exactly as it would in a
full run.

The plugin fails closed. It is a usage error (exit status 4) to load it without both options, with
a value that is not a plain positive integer, with an index above the count, with no tests
selected at all, or with a shard that ends up empty.

Standard library and pytest only.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from typing import Any

import pytest

INDEX_OPTION = "--ci-shard-index"
COUNT_OPTION = "--ci-shard-count"
MAX_SHARDS = 64

# ASCII digits only, no sign, no spaces, no leading zero: "1" is a shard, "01" and " 1" are not.
_POSITIVE_INTEGER = re.compile(r"[1-9][0-9]*")


def _positive_integer(option: str, value: object) -> int:
    if not isinstance(value, str) or _POSITIVE_INTEGER.fullmatch(value) is None:
        raise ValueError(f"{option} must be a positive integer such as 2, got {value!r}")
    return int(value)


def parse_shard(index: object, count: object) -> tuple[int, int]:
    """The 1-based ``(index, count)`` from the option strings; ``ValueError`` if either is bad."""
    if index is None or count is None:
        raise ValueError(
            f"{INDEX_OPTION} and {COUNT_OPTION} are both required with -p cookbook_ci_shard"
        )
    shard = _positive_integer(INDEX_OPTION, index)
    total = _positive_integer(COUNT_OPTION, count)
    if total > MAX_SHARDS:
        raise ValueError(f"{COUNT_OPTION} must be at most {MAX_SHARDS}, got {count!r}")
    if shard > total:
        raise ValueError(f"{INDEX_OPTION} {shard} is above {COUNT_OPTION} {total}")
    return shard, total


def shard_of_value(value: int, count: int) -> int:
    """The 1-based shard (1..count) for an unsigned 64-bit ``value``, by equal-width ranges."""
    return 1 + (value * count // (1 << 64))


def shard_of(nodeid: str, count: int) -> int:
    """The 1-based shard (1..count) that owns ``nodeid``, a pure function of the two arguments."""
    digest = hashlib.sha256(nodeid.encode("utf-8", "surrogatepass")).digest()
    return shard_of_value(int.from_bytes(digest[:8], "big"), count)


def partition(items: Iterable[Any], index: int, count: int) -> tuple[list[Any], list[Any]]:
    """Split ``items`` (anything with a ``nodeid``) into ``(kept, dropped)`` for shard ``index``."""
    kept: list[Any] = []
    dropped: list[Any] = []
    for item in items:
        (kept if shard_of(item.nodeid, count) == index else dropped).append(item)
    return kept, dropped


def _shard(config: Any) -> tuple[int, int]:
    try:
        return parse_shard(config.getoption("ci_shard_index"), config.getoption("ci_shard_count"))
    except ValueError as error:
        raise pytest.UsageError(f"ci_shard: {error}") from None


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("ci_shard", "CI sharding (loaded only with -p cookbook_ci_shard)")
    group.addoption(INDEX_OPTION, dest="ci_shard_index", default=None, metavar="N")
    group.addoption(COUNT_OPTION, dest="ci_shard_count", default=None, metavar="M")


def pytest_configure(config: Any) -> None:
    _shard(config)  # refuse a missing or invalid configuration before anything is collected


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: Any, items: list[Any]) -> None:
    index, count = _shard(config)
    if not items:
        raise pytest.UsageError("ci_shard: no tests were selected, so there is nothing to shard")
    kept, dropped = partition(items, index, count)
    if not kept:
        raise pytest.UsageError(
            f"ci_shard: shard {index} of {count} selected no tests out of {len(items)}"
        )
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = kept
