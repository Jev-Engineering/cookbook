"""The typed-answer helper that the text labs (#915) and image labs (#916) share.

Each test pins one rule the helper enforces. Every one of them fails if that rule is removed.
"""

from __future__ import annotations

import pytest

from jev_cookbook.labs.question_lint import run as lint_run
from tests.lab_answers import (
    BOX_MODEL,
    TypedService,
    answer_body,
    fixed,
    live_lab,
    route_capped,
    route_run,
)

BOX = ((dict(top=0.1, bottom=0.9, left=0.2, right=0.8)), 0.9)
CHOICE = {"type": "choice", "criteria": {"a": "first", "b": "second"}}


def test_a_box_answer_is_built_from_its_edges_and_confidence():
    body = answer_body({"type": "box"}, BOX)
    assert body["type"] == "box"
    assert body["box"] == dict(top=0.1, bottom=0.9, left=0.2, right=0.8)
    assert body["confidence"] == 0.9
    assert "provenance" not in body


def test_a_box_with_a_missing_edge_is_refused_before_any_request():
    with pytest.raises(ValueError, match="exactly top, bottom, left and right"):
        answer_body({"type": "box"}, (dict(top=0.1, bottom=0.9, left=0.2), 0.9))


def test_an_option_the_question_does_not_list_is_refused():
    with pytest.raises(ValueError, match="not in the choice's criteria"):
        answer_body(CHOICE, {"a": 0.5, "c": 0.5})


def test_a_typed_answer_for_a_question_the_lab_never_asks_is_an_error():
    service = TypedService(lambda state, questions: {"cue": "a", "extra": 0.5})
    with pytest.raises(AssertionError, match="never asked"):
        service.system_one(state={}, questions={"cue": CHOICE}, model=BOX_MODEL)


def test_a_question_the_lab_asks_with_no_typed_answer_is_an_error():
    service = TypedService(lambda state, questions: {})
    with pytest.raises(AssertionError, match="no typed answer"):
        service.system_one(state={}, questions={"cue": CHOICE}, model=BOX_MODEL)


def test_live_settings_reach_the_request_the_lab_sends(typed_live):
    fields = fixed(bundled=0.04, unsupported=0.08, overlap=0.06)
    evidence, service = live_lab(
        "question_lint", fields, lint_run, live_settings={"model": BOX_MODEL}
    )
    assert evidence["details"]["status"] == "pass"
    assert [call["model"] for call in service.calls] == [BOX_MODEL]


def test_a_request_cap_stops_the_run_and_sends_no_request_past_it(typed_live):
    chai = {"chai": 0.96, "cocoa": 0.02, "ask": 0.02}
    regular = {"regular": 0.96, "large": 0.04}

    def respond(state, questions):
        if "order" in state:
            return {"drink": chai, "size": regular}
        return {"cup": {"Blue": 0.95, "Gold": 0.05}, "size": {"large": 0.98, "regular": 0.02}}

    # The café needs three requests: Blue, Gold, then the correction. A cap of two stops it there.
    report, service = route_capped("cafe_cart", respond, max_requests=2)
    assert report.stop is not None
    assert report.stop.reason == "budget exhausted"
    assert len(service.calls) == 2
    assert report.results == ()


def test_one_test_can_run_the_same_lab_more_than_once_on_the_live_route(typed_live):
    pick = fixed(pickup={"day_1": 0.94, "day_2": 0.04, "ask": 0.02})
    tie = fixed(pickup={"day_1": 0.45, "day_2": 0.45, "ask": 0.10})
    booked, _, _ = route_run("date_anchor", pick)
    unsure, _, _ = route_run("date_anchor", tie, challenge=True)
    assert booked["outcome"] == "Pickup on 2027-01-07"
    assert unsure["outcome"] == "Confirm which day is pickup"

    chai = {"chai": 0.96, "cocoa": 0.02, "ask": 0.02}
    regular = {"regular": 0.96, "large": 0.04}

    def cafe(state, questions):
        if "order" in state:
            return {"drink": chai, "size": regular}
        return {"cup": {"Blue": 0.95, "Gold": 0.05}, "size": {"large": 0.98, "regular": 0.02}}

    for _ in range(2):
        report, _ = route_capped("cafe_cart", cafe, max_requests=2)
        assert report.stop.reason == "budget exhausted"

    clean = fixed(bundled=0.04, unsupported=0.08, overlap=0.06)
    first, _ = live_lab("question_lint", clean, lint_run)
    second, _ = live_lab("question_lint", clean, lint_run)
    assert first["details"]["status"] == second["details"]["status"] == "pass"


def test_a_mistyped_answer_is_not_mistaken_for_a_stop_at_the_cap(typed_live):
    def mistyped(state, questions):
        return {"pickup": {"day_1": 0.94, "day_2": 0.04, "ask": 0.02}, "extra": 0.5}

    with pytest.raises(AssertionError, match="budget exhausted"):
        route_capped("date_anchor", mistyped, max_requests=1)


def test_route_capped_refuses_a_run_that_finishes_under_its_cap(monkeypatch):
    from tests.lab_answers import enable_live, route_capped

    enable_live(monkeypatch)

    def every_message_steers(state, questions):
        return {"route": {"steer": 0.95, "queue": 0.05}, "stop": 0.01}

    # Three steered messages finish well under 25 requests, so the cap was never reached.
    with pytest.raises(AssertionError, match="expected a stop at the request cap"):
        route_capped("message_router", every_message_steers, max_requests=25)
