"""The guided workbook's outputs before a later prediction must not give that prediction away (#918).

Run-11 and run-23 are the cells the review named. Each check reads the executed workbook's own
outputs, and the answer terms are the ones the lab test files declare for the labs whose
predictions come later in the workbook.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from tests.test_lab_contact_tournament import ANSWER_TERMS as CONTACT_TERMS
from tests.test_lab_feeder_visits import ANSWER_TERMS as FEEDER_TERMS
from tests.test_lab_switchback import ANSWER_TERMS as SWITCHBACK_TERMS

WORKBOOK = Path(__file__).resolve().parents[1] / "labs" / "notebook.ipynb"
# The workbook's prediction cells come after these cells, so these terms must not show before them.
LATER_TERMS = {
    "run-11": (*FEEDER_TERMS, *CONTACT_TERMS, *SWITCHBACK_TERMS),
    "run-23": tuple(SWITCHBACK_TERMS),
}
# The ring centre that lesson-24's prediction asks the reader to find.
RING_CENTRE = "centred at (280, 420)"


def _printed(cell_id: str) -> str:
    cells = json.loads(WORKBOOK.read_text("utf-8"))["cells"]
    cell = next(c for c in cells if c.get("id") == cell_id)
    return "".join(
        "".join(output.get("text", ""))
        for output in cell.get("outputs", [])
        if output.get("output_type") == "stream"
    )


def test_run_11_prints_no_answer_term_of_a_later_prediction():
    printed = _printed("run-11").lower()
    hits = [term for term in LATER_TERMS["run-11"] if term.lower() in printed]
    assert hits == [], hits


def test_run_23_does_not_give_the_ring_centre_away_before_lesson_24():
    printed = _printed("run-23")
    assert RING_CENTRE not in printed, printed
    hits = [term for term in LATER_TERMS["run-23"] if term.lower() in printed.lower()]
    assert hits == [], hits
    assert "Gold rings, by centre and number of dots" in printed


def test_the_printed_gold_ring_list_matches_the_picture():
    """Each listed centre is a gold ring with that many navy dots, and no other ring is listed."""
    from jev_cookbook.labs import switchback

    printed = _printed("run-23")
    line = next(text for text in printed.splitlines() if text.startswith("Gold rings, by centre"))
    listed = {
        (int(x), int(y)): int(dots) for x, y, dots in re.findall(r"\((\d+), (\d+)\) (\d+)", line)
    }
    image = switchback.scene()
    gold, teal = (0xE8, 0x9C, 0x19), (0x1A, 0x96, 0x8C)
    rings = {}
    for y in (140, 420):
        for x in range(80, 801, 100):
            if image.getpixel((x - 35, y)) == gold:  # the ring's left edge, inside its outline
                dots = sum(
                    image.getpixel((x + dx, y + dy)) == (0x18, 0x30, 0x42)
                    for dx, dy in [(0, -13), (-12, 10), (12, 10)]
                )
                rings[(x, y)] = dots
            else:
                assert image.getpixel((x - 35, y)) == teal, (x, y)
    assert listed == rings, (listed, rings)


def test_the_ring_centre_appears_once_and_only_inside_the_list():
    # Stricter than the substring check: the centre may appear once, as one entry of the printed list,
    # and no sentence may say where the three dots are or whether they stay visible.
    printed = _printed("run-23")
    assert printed.count("(280, 420)") == 1, printed
    list_line = next(
        text for text in printed.splitlines() if text.startswith("Gold rings, by centre")
    )
    assert "(280, 420) 3" in list_line
    outside_the_list = printed.replace(list_line, "")
    assert "(280, 420)" not in outside_the_list
    assert "outside" not in printed.lower() and "visible" not in printed.lower(), printed
