"""Live-route helpers for the second batch of text labs (#915): caps and stops.

Built on tests/lab_answers.py. Each helper runs the lab's own code with a LiveRun whose client
counts every request, so a test can assert the request count and the stop, not only the outcome.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

from jev_cookbook.labs.run import LiveRun, Scenario, run_selection
from tests.lab_answers import LAB, Respond, TypedService, settings

_NAMES = itertools.count()


def _unique(name: str) -> str:
    """Run names are unique per process, so every helper call gets its own."""
    return f"{name}-{next(_NAMES)}"


def run_once(slug: str, respond: Respond, *, challenge: bool = False, max_requests: int = 25):
    """One scenario on the live route that must finish. Returns (evidence, ledger, service)."""
    live, service = capped(_unique(slug), respond, max_requests)
    with live:
        report = run_selection([Scenario(LAB[slug], challenge)], live=live)
    assert report.stop is None, report.stop
    result = report.results[0]
    return result.evidence, result.live, service


def capped(name: str, respond: Respond, max_requests: int = 25) -> tuple[LiveRun, TypedService]:
    """A live run with its own cap, not yet entered. Use it as a context manager."""
    service = TypedService(respond)
    live = LiveRun(name, settings(max_requests=max_requests), client=service, sleep=lambda s: None)
    return live, service


def scenario_stop(slug: str, respond: Respond, *, challenge: bool, max_requests: int):
    """Run one scenario through ``run_selection`` under a cap. Returns (report, service)."""
    live, service = capped(_unique(f"{slug}-cap"), respond, max_requests)
    with live:
        report = run_selection([Scenario(LAB[slug], challenge)], live=live)
    return report, service


def direct(name: str, respond: Respond, lab_call: Callable[[Any], dict], max_requests: int = 25):
    """Call ``lab_call(backend)`` with the live backend. Returns (evidence, service, live)."""
    live, service = capped(_unique(name), respond, max_requests)
    with live:
        evidence = lab_call(live.backend)
    return evidence, service, live
