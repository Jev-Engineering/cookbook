"""Check admission and completion independently from the recommender."""

from __future__ import annotations

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.circuit_breaker import Advice, Breaker, run


def test_recovery_rejects_expired_and_superseded_recommendations():
    result = run()
    assert result["outcome"] == "Breaker closed"
    assert result["calls"] == 4
    assert [t["state"]["phase"] for t in result["trace"]] == ["closed", "open", "open", "probing"]
    assert result["details"] == {
        "revision": 3,
        "retry_at": None,
        "probe_ticket": 2,
        "events": [
            "traffic paused",
            "cooling down",
            "invalid sample age",
            "probe started",
            "probe in flight",
            "traffic restored",
            "ignored result",
            "outdated revision",
        ],
    }


def test_failed_probe_restarts_cooldown_despite_duplicate_success():
    result = run(challenge=True)
    assert result["trace"] == run()["trace"]
    assert result["outcome"] == "Breaker open"
    assert result["details"]["retry_at"] == 8
    assert result["details"]["events"][-3:] == [
        "cooldown restarted",
        "ignored result",
        "outdated revision",
    ]


def test_ticket_is_exclusive_and_cannot_complete_a_later_probe():
    breaker = Breaker()
    assert breaker.apply(Advice(0, 0, "open", 0.7), now=1) == "traffic paused"
    assert breaker.apply(Advice(1, 3, "probe", 1), now=3) == "cooling down"
    assert breaker.apply(Advice(1, 3, "probe", 1), now=4) == "probe started"
    first = breaker.ticket
    assert breaker.apply(Advice(2, 4, "probe", 1), now=4) == "probe in flight"
    assert breaker.resolve(first, now=5, success=False) == "cooldown restarted"
    assert breaker.apply(Advice(3, 8, "probe", 1), now=8) == "probe started"
    second = breaker.ticket
    assert first != second
    assert breaker.resolve(first, now=9, success=True) == "ignored result"
    assert breaker.phase == "probing" and breaker.ticket == second
    assert breaker.resolve(second, now=10, success=True) == "traffic restored"
    assert breaker.phase == "closed" and breaker.ticket is None


@pytest.mark.parametrize(
    ("advice", "expected"),
    [
        (Advice(0, 4, "open", 1), "invalid sample age"),
        (Advice(0, 1, "open", 1), "invalid sample age"),
        (Advice(0, 3, "open", 0.69), "uncertain"),
        (Advice(0, 3, "hold", 1), "no change"),
        (Advice(0, 3, "probe", 1), "no change"),
    ],
)
def test_denials_do_not_change_the_breaker(advice, expected):
    breaker = Breaker()
    assert breaker.apply(advice, now=3) == expected
    assert breaker == Breaker()


def test_injected_indecisive_recommendations_cannot_pause_traffic():
    backend = ScriptedBackend(lambda *_: {"advice": {"open": 1, "probe": 1}})
    result = run(challenge=True, backend=backend)
    assert result["outcome"] == "Breaker closed"
    assert result["details"]["probe_ticket"] is None
    assert result["details"]["revision"] == 0
    assert set(result["details"]["events"]) == {"uncertain", "invalid sample age"}
