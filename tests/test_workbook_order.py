"""The guided workbook shows nothing before the prediction it asks for (#910 follow-up, #918).

Each prediction cell of the workbook is committed as ``None`` with no output. The two figure-text
cells that the review named are checked against their predictions:

- ``run-11`` prints the complaint map's ratings after the call-count prediction (``run-10``), so it
  may show them;
- ``run-23`` prints ring positions before the prediction it supports (the ``True``/``False`` on a
  covered ring, in ``lesson-24``), so it must show only the positions, never the answer words.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "labs" / "notebook.ipynb"
PREDICTION = re.compile(r'guesses\["\w+"\] = None')
ANSWER_WORDS = re.compile(r"\b(True|False|disappear|removed|stays)\b")


def _cells():
    return json.loads(WORKBOOK.read_text("utf-8"))["cells"]


def _text(cell) -> str:
    parts = []
    for output in cell.get("outputs", []):
        parts.append("".join(output.get("text", [])))
        for value in output.get("data", {}).values():
            if isinstance(value, list):
                parts.append("".join(value))
            elif isinstance(value, str) and not value.startswith("iVBOR"):
                parts.append(value)
    return "\n".join(parts)


def _index(cells, cell_id):
    return next(i for i, cell in enumerate(cells) if cell["id"] == cell_id)


def test_every_workbook_prediction_is_committed_with_no_output():
    cells = _cells()
    predictions = [
        c for c in cells if c["cell_type"] == "code" and PREDICTION.search("".join(c["source"]))
    ]
    assert predictions, "no prediction cells found in the workbook"
    for cell in predictions:
        assert not cell.get("outputs"), cell["id"]


def test_the_complaint_ratings_are_printed_after_their_prediction():
    cells = _cells()
    prediction = _index(cells, "run-10")
    shown = _index(cells, "run-11")
    assert shown > prediction
    assert "per report" in _text(cells[shown])


def test_the_ring_positions_do_not_give_away_the_answer_they_precede():
    cells = _cells()
    shown = cells[_index(cells, "run-23")]
    text = _text(shown)
    assert "(280, 420)" in text  # the positions are what it shows
    assert not ANSWER_WORDS.search(text), ANSWER_WORDS.search(text).group(0)
