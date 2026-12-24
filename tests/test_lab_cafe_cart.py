"""Check the original quote, the correction and two ways an edit can fail."""

from __future__ import annotations

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.cafe_cart import SIZE_CENTS, run
from jev_cookbook.labs.exercise import temporary


def test_only_the_named_cup_changes_and_the_quote_is_in_cents():
    result = run()
    assert result["calls"] == 3
    assert result["outcome"] == "Quote $6.90"
    assert result["details"] == {
        "original_cents": 615,
        "total_cents": 690,
        "cart": {
            "Blue": {"drink": "chai", "size": "large"},
            "Gold": {"drink": "cocoa", "size": "regular"},
        },
    }
    assert result["trace"][-1]["state"]["cart"]["Blue"]["size"] == "regular"
    assert set(result["trace"][0]["questions"]["drink"]["criteria"]) == {"chai", "cocoa", "ask"}


def test_ambiguous_cup_keeps_the_original_cart_even_with_a_clear_size():
    result = run(challenge=True)
    assert result["calls"] == 3
    edit = result["trace"][-1]
    assert edit["result"]["answers"]["size"]["choice"] == "large"
    assert edit["result"]["answers"]["cup"]["choice"] == "ask"
    assert result["outcome"] == "Clarify the correction"
    assert result["details"] == {"cart": edit["state"]["cart"], "total_cents": 615}


def test_injected_resize_can_reduce_the_quote_on_gold():
    def script(state, questions, rng):
        if "order" in state:
            return {"drink": "cocoa", "size": "large"}
        return {"cup": "Gold", "size": "regular"}

    result = run(backend=ScriptedBackend(script))
    assert result["details"]["original_cents"] == 730
    assert result["details"]["total_cents"] == 655
    assert result["details"]["cart"]["Blue"]["size"] == "large"
    assert result["details"]["cart"]["Gold"]["size"] == "regular"


def test_low_probability_size_blocks_the_entire_correction():
    def script(state, questions, rng):
        if "order" in state:
            return {"drink": "chai", "size": "regular"}
        return {"cup": "Blue", "size": {"large": 60, "regular": 40}}

    result = run(backend=ScriptedBackend(script))
    assert result["outcome"] == "Clarify the correction"
    assert result["details"]["total_cents"] == 650
    assert result["details"]["cart"] == result["trace"][-1]["state"]["cart"]


def test_unavailable_second_drink_stops_before_edit_without_a_partial_quote():
    def script(state, questions, rng):
        return {"drink": "chai" if state["cup"] == "Blue" else "ask", "size": "regular"}

    result = run(backend=ScriptedBackend(script))
    assert result["calls"] == 2
    assert result["outcome"] == "Clarify the original order"
    assert result["details"] == {"cup": "Gold", "cart": {}, "total_cents": None}


def test_surcharge_changes_the_price_without_changing_the_answers(monkeypatch):
    before = run()
    monkeypatch.setitem(SIZE_CENTS, "large", 100)
    result = run()
    assert result["trace"] == before["trace"]
    assert result["outcome"] == "Quote $7.15"
    assert run(challenge=True)["details"]["total_cents"] == 615


def test_notebook_edit_to_100_cents_changes_only_the_default_quote():
    original = run()
    original_challenge = run(challenge=True)
    with temporary(SIZE_CENTS, large=100):
        edited = run()
        edited_challenge = run(challenge=True)
    assert edited["outcome"] == "Quote $7.15"
    assert edited["details"]["total_cents"] == 715
    assert edited_challenge["outcome"] == "Clarify the correction"
    assert edited_challenge["details"]["total_cents"] == 615
    assert edited["trace"] == original["trace"]
    assert edited_challenge["trace"] == original_challenge["trace"]


def test_the_reset_after_an_edit_returns_the_original_outcomes_and_surcharge():
    original = run()
    original_challenge = run(challenge=True)
    with pytest.raises(ValueError):
        with temporary(SIZE_CENTS, large=125):
            raise ValueError("the edited cell failed")
    assert SIZE_CENTS["large"] == 75
    assert run() == original
    assert run(challenge=True) == original_challenge
