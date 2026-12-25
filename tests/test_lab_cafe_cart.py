"""Check the original quote, the correction and two ways an edit can fail."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.cafe_cart import SIZE_CENTS, run
from jev_cookbook.labs.exercise import temporary
from tests.lab_answers import route_run
from tests.lab_checks import run_learner_path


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


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file, and checks the café notebook before its prediction cell against them.
ANSWER_TERMS = ("neither", "ask", "Clarify", "Quote $", "6.15")
PREDICTION_OPTIONS = ("Blue", "Gold", "neither")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "cafe_cart" / "notebook.ipynb"


def notebook_json() -> dict:
    return json.loads(NOTEBOOK.read_text("utf-8"))


def cell_text(cell: dict) -> str:
    return "".join("".join(output.get("text", [])) for output in cell.get("outputs", []))


def run_session(cells: list[dict], namespace: dict, cell_id: str) -> str:
    """Run one code cell in a shared namespace, as a reader does, and return what it printed."""
    source = next(c for c in cells if c["id"] == cell_id)
    text = "".join(source["source"])
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(compile(text, cell_id, "exec"), namespace)  # noqa: S102
    return buffer.getvalue()


def test_the_blank_prediction_message_appears_and_then_changes_in_one_session():
    cells = notebook_json()["cells"]
    namespace: dict = {}
    run_session(cells, namespace, "cafe-input")
    run_session(cells, namespace, "cafe-prediction")
    blank = run_session(cells, namespace, "cafe-reveal")
    assert (
        "No prediction yet. Fill in the prediction cell, run it, then run this cell again." in blank
    )
    # The reader fills in the prediction cell and runs it, as the message says, then the reveal again.
    prediction = next(c for c in cells if c["id"] == "cafe-prediction")
    filled = "".join(prediction["source"]).replace(
        'guesses["cup"] = None', 'guesses["cup"] = "neither"'
    )
    exec(compile(filled, "cafe-prediction", "exec"), namespace)  # noqa: S102
    assert "Right. The code gives this answer." in run_session(cells, namespace, "cafe-reveal")


LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"Gold"', "Not yet. Check the rule below. An answer of ask is always refused"),
    ("right", '"neither"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["cafe-reveal"]
    assert "Derived from the code: 325 + 100 + 290 = 715 cents" in outputs["cafe-feedback"]
    assert "Default quote: Quote $7.15" in outputs["cafe-feedback"]
    assert "Challenge: Clarify the correction $6.15" in outputs["cafe-feedback"]
    assert "large surcharge: 75 cents" in outputs["cafe-reset"]
    assert "default: Quote $6.90\n" in outputs["cafe-reset"]
    assert "$6.90 $6.90" not in outputs["cafe-reset"]
    assert "The reset matches the first reveal." in outputs["cafe-reset"]


def test_the_learner_path_takes_an_edited_surcharge_as_its_control(tmp_path):
    result = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess="None",
        edits={"LARGE_CENTS = 100": "LARGE_CENTS = 125"},
    )
    outputs = result["outputs"]
    assert "Derived from the code: 325 + 125 + 290 = 740 cents" in outputs["cafe-feedback"]
    assert "Default quote: Quote $7.40" in outputs["cafe-feedback"]
    assert "Challenge: Clarify the correction $6.15" in outputs["cafe-feedback"]
    assert result["figures"]["cafe-feedback"] == 0


# -- live route with alternate typed answers (#915) -------------------------------------------
# Each cup is one request (drink and size together); the correction is one more. Python keeps the
# 0.75 rule for every field, the cents total and the order of the outcomes.


CHAI = {"chai": 0.96, "cocoa": 0.02, "ask": 0.02}
COCOA = {"chai": 0.02, "cocoa": 0.96, "ask": 0.02}
REGULAR = {"regular": 0.96, "large": 0.04}
LARGE = {"large": 0.98, "regular": 0.02}


def cafe_typed(*, blue, gold, cup, size):
    """Typed answers: a (drink, size) pair per cup, then the correction's (cup, size)."""
    cups = {"Blue": blue, "Gold": gold}

    def respond(state, questions):
        if "order" in state:
            drink, cup_size = cups[state["cup"]]
            return {"drink": drink, "size": cup_size}
        return {"cup": cup, "size": size}

    return respond


def test_live_default_correction_quotes_the_named_cup_in_three_requests(typed_live):
    respond = cafe_typed(
        blue=(CHAI, REGULAR),
        gold=(COCOA, REGULAR),
        cup={"Blue": 0.95, "Gold": 0.05},
        size=LARGE,
    )
    evidence, live, service = route_run("cafe_cart", respond)
    assert evidence["mode"] == "live"
    assert evidence["outcome"] == "Quote $6.90"
    assert evidence["details"]["original_cents"] == 615
    assert evidence["details"]["total_cents"] == 690
    assert evidence["details"]["cart"]["Blue"] == {"drink": "chai", "size": "large"}
    assert evidence["calls"] == len(service.calls) == live["attempts"] == 3


def test_live_unexpected_cup_is_applied_when_it_is_clear(typed_live):
    respond = cafe_typed(
        blue=(CHAI, REGULAR),
        gold=(COCOA, REGULAR),
        cup={"Blue": 0.10, "Gold": 0.90},
        size=LARGE,
    )
    evidence, _, service = route_run("cafe_cart", respond, challenge=True)
    assert evidence["outcome"] == "Quote $6.90"
    assert evidence["details"]["cart"]["Gold"] == {"drink": "cocoa", "size": "large"}
    assert evidence["details"]["cart"]["Blue"] == {"drink": "chai", "size": "regular"}
    assert evidence["calls"] == len(service.calls) == 3


def test_live_low_confidence_cup_clarifies_and_keeps_the_cart(typed_live):
    respond = cafe_typed(
        blue=(CHAI, REGULAR),
        gold=(COCOA, REGULAR),
        cup={"Blue": 0.60, "Gold": 0.40},
        size=LARGE,
    )
    evidence, _, service = route_run("cafe_cart", respond, challenge=True)
    assert evidence["outcome"] == "Clarify the correction"
    assert evidence["details"]["cart"]["Blue"] == {"drink": "chai", "size": "regular"}
    assert evidence["details"]["total_cents"] == 615  # the cart before the correction
    assert evidence["calls"] == len(service.calls) == 3


@pytest.mark.parametrize(
    ("large", "outcome"),
    [(0.74, "Clarify the correction"), (0.75, "Quote $6.90")],
    ids=["just_below_threshold", "at_threshold"],
)
def test_live_size_threshold_is_inclusive_at_075(typed_live, large, outcome):
    respond = cafe_typed(
        blue=(CHAI, REGULAR),
        gold=(COCOA, REGULAR),
        cup={"Blue": 0.95, "Gold": 0.05},
        size={"large": large, "regular": 1.0 - large},
    )
    evidence, _, _ = route_run("cafe_cart", respond)
    assert evidence["outcome"] == outcome


def test_live_unclear_first_cup_stops_the_order_before_any_total(typed_live):
    respond = cafe_typed(
        blue=({"chai": 0.10, "cocoa": 0.0, "ask": 0.90}, REGULAR),
        gold=(COCOA, REGULAR),
        cup=LARGE,
        size=LARGE,
    )
    evidence, _, service = route_run("cafe_cart", respond)
    assert evidence["outcome"] == "Clarify the original order"
    assert evidence["details"] == {"cup": "Blue", "cart": {}, "total_cents": None}
    assert evidence["calls"] == len(service.calls) == 1


def test_live_unclear_size_on_second_cup_stops_before_the_correction(typed_live):
    respond = cafe_typed(
        blue=(CHAI, REGULAR),
        gold=(COCOA, {"regular": 0.5, "large": 0.5}),
        cup=LARGE,
        size=LARGE,
    )
    evidence, _, service = route_run("cafe_cart", respond)
    assert evidence["outcome"] == "Clarify the original order"
    assert evidence["details"]["cup"] == "Gold"
    assert evidence["details"]["total_cents"] is None
    assert evidence["calls"] == len(service.calls) == 2


def test_live_correction_naming_no_cup_keeps_the_cart_and_costs_three_requests(typed_live):
    respond = cafe_typed(
        blue=(CHAI, REGULAR),
        gold=(COCOA, REGULAR),
        cup="ask",
        size=LARGE,
    )
    evidence, _, service = route_run("cafe_cart", respond, challenge=True)
    assert evidence["outcome"] == "Clarify the correction"
    assert evidence["details"]["cart"]["Gold"] == {"drink": "cocoa", "size": "regular"}
    assert evidence["calls"] == len(service.calls) == 3
