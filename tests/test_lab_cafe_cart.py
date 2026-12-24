"""Check the original quote, the correction and two ways an edit can fail."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path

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


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file, and checks the café notebook before its prediction cell against them.
ANSWER_TERMS = ("neither", "ask", "Clarify", "Quote $")
PREDICTION_OPTIONS = ("Blue", "Gold", "neither")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "cafe_cart" / "notebook.ipynb"
EXECUTE = Path(__file__).resolve().parents[1] / "tools" / "execute_notebook.py"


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
    source = notebook_json()
    for cell in source["cells"]:
        if cell["id"] == "cafe-prediction":
            text = "".join(cell["source"])
            assert 'guesses["cup"] = None' in text
            cell["source"] = text.replace('guesses["cup"] = None', f'guesses["cup"] = {guess}')
    folder = tmp_path / name
    folder.mkdir()
    (folder / "notebook.ipynb").write_text(json.dumps(source), "utf-8")
    result = subprocess.run(
        [sys.executable, str(EXECUTE), str(folder)], capture_output=True, text=True, timeout=240
    )
    assert result.returncode == 0, result.stderr
    cells = json.loads((folder / "notebook.ipynb").read_text("utf-8"))["cells"]
    outputs = {c["id"]: cell_text(c) for c in cells}
    assert message in outputs["cafe-reveal"]
    assert "Derived from the code: 325 + 100 + 290 = 715 cents" in outputs["cafe-feedback"]
    assert "Default quote: Quote $7.15" in outputs["cafe-feedback"]
    assert "Challenge: Clarify the correction $6.15" in outputs["cafe-feedback"]
    assert "large surcharge: 75 cents" in outputs["cafe-reset"]
    assert "default: Quote $6.90\n" in outputs["cafe-reset"]
    assert "$6.90 $6.90" not in outputs["cafe-reset"]
    assert "The reset matches the first reveal." in outputs["cafe-reset"]
