"""Check the key puzzle from original pixels through the verifier's decision."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageOps

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import contact_tournament as lab
from jev_cookbook.labs.trial import picture
from jev_cookbook.vision import image_reference
from tests.lab_checks import run_learner_path


def test_components_follow_edges_but_ignore_diagonal_contact():
    board = Image.new("RGB", (9, 6), lab.INK)
    for point in [(0, 2), (0, 3), (1, 3), (2, 4), (8, 0)]:
        board.putpixel(point, lab.MARK)
    assert lab.components(board) == [(8, 0, 9, 1), (0, 2, 2, 4), (2, 4, 3, 5)]
    board.putpixel((1, 4), lab.MARK)
    assert lab.components(board) == [(8, 0, 9, 1), (0, 2, 3, 5)]


def test_d_becomes_b_but_keeps_its_original_crop():
    report = lab.run()
    assert report["outcome"] == "Located key 8"
    assert report["details"] == {
        "finalists": [3, 8],
        "candidate": 8,
        "bounds": [338, 135, 387, 164],
    }
    assert report["calls"] == 5
    first, second, third, final, verify = report["trace"]
    assert [
        entry["result"]["answers"]["pick"]["choice"] for entry in (first, second, third, final)
    ] == ["C", "D", "NONE", "B"]
    assert second["state"]["slots"]["D"] == final["state"]["slots"]["B"] == 8
    assert second["assets"]["<sheet>"] == image_reference(picture(lab.gallery()))
    assert set(final["questions"]["pick"]["criteria"]) == {"A", "B", "NONE"}
    original = lab.scene().crop(report["details"]["bounds"])
    crop = ImageOps.pad(original, (480, 320), Image.Resampling.NEAREST, color=lab.INK)
    assert verify["assets"]["<crop>"] == image_reference(picture(crop))


def test_wrong_qualifier_changes_final_and_verifier_withholds_bounds():
    baseline, challenge = lab.run(), lab.run(challenge=True)
    assert challenge["outcome"] == "Review key 7"
    assert challenge["details"] == {"finalists": [3, 7], "candidate": 7, "bounds": None}
    assert challenge["calls"] == 5
    before = [entry["assets"] for entry in baseline["trace"]]
    after = [entry["assets"] for entry in challenge["trace"]]
    assert after[:3] == before[:3]
    assert after[3] != before[3] and after[4] != before[4]
    assert challenge["trace"][-1]["result"]["answers"]["matches"]["noul"] == 0.09


def test_no_qualifiers_skip_both_final_and_verifier():
    report = lab.run(backend=ScriptedBackend(lambda *_: {"pick": "NONE"}))
    assert report["calls"] == 3
    assert report["outcome"] == "No qualifier"
    assert report["details"] == {"finalists": []}


@pytest.mark.parametrize("votes", [{"A": 1, "D": 1}, {"B": 54, "NONE": 46}])
def test_close_call_stops_before_advancing_any_candidate(votes):
    report = lab.run(backend=ScriptedBackend(lambda *_: {"pick": votes}))
    assert report["calls"] == 1
    assert report["outcome"] == "Review a close call in heat 1"
    assert report["details"]["finalists"] == []


@pytest.mark.parametrize("score,accepted", [(0.849, False), (0.85, True)])
def test_single_finalist_requires_a_fresh_check_even_with_an_injected_backend(score, accepted):
    def script(state, questions, rng):
        if "matches" in questions:
            assert state["id"] == 4
            return {"matches": score}
        return {"pick": {"heat 1": "D", "final": "A"}.get(state["round"], "NONE")}

    report = lab.run(backend=ScriptedBackend(script))
    assert report["calls"] == 5
    assert report["trace"][3]["state"]["slots"] == {"A": 4}
    assert report["details"]["bounds"] == ([338, 35, 387, 59] if accepted else None)


@pytest.mark.parametrize("final", ["NONE", {"A": 50, "NONE": 50}])
def test_exact_lead_advances_but_an_inconclusive_final_skips_verification(final):
    def script(state, questions, rng):
        votes = {"heat 2": {"D": 575, "C": 425}, "final": final}
        return {"pick": votes.get(state["round"], "NONE")}

    report = lab.run(backend=ScriptedBackend(script))
    assert report["calls"] == 4
    assert report["outcome"] == "Review the final"
    assert report["details"]["finalists"] == [8]


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file and checks the notebook before its prediction cell against them.
ANSWER_TERMS = (
    "Located key 8",
    "located",
    "Review key 7",
    "Review a close call",
    "No qualifier",
    "0.22",
    "0.96",
    "0.09",
)
PREDICTION_OPTIONS = ("advance", "review")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "contact_tournament" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"review"', "Not yet. Compare the lead of the top two votes in heat 1"),
    ("right", '"advance"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["contact-reveal"]
    assert "Heat 1 top two votes: 0.61 and 0.39, a lead of 0.22." in outputs["contact-reveal"]
    assert "key 8 scores 0.96" in outputs["contact-reveal"]
    assert "key 7 scores 0.09" in outputs["contact-reveal"]
    assert result["figures"]["contact-input"] == 1
    assert result["figures"]["contact-second-sheet"] == 1
    assert result["figures"]["contact-crops"] == 1
    assert "No qualifier | calls: 3 | finalists: []" in outputs["contact-empty"]
    assert "Verifier checks recorded: 0" in outputs["contact-empty"]
    assert "The reset matches the first reveal." in outputs["contact-reset"]


def test_the_shipped_margin_of_0_25_stops_both_runs_in_heat_one(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "shipped", guess="None")["outputs"]
    feedback = outputs["contact-feedback"]
    assert "Required lead: 0.25. Heat 1 lead: 0.22. Close call in heat 1: yes." in feedback
    assert "Default: Review a close call in heat 1 | calls: 1" in feedback
    assert "Challenge: Review a close call in heat 1 | calls: 1" in feedback


def test_the_learner_path_takes_a_0_15_margin_as_its_control(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess="None",
        edits={"MIN_LEAD_EDIT = 0.25": "MIN_LEAD_EDIT = 0.15"},
    )["outputs"]
    feedback = outputs["contact-feedback"]
    assert "Required lead: 0.15. Heat 1 lead: 0.22. Close call in heat 1: no." in feedback
    assert "Default: Located key 8 | calls: 5" in feedback
    assert "Challenge: Review key 7 | calls: 5" in feedback
    assert "required lead: 0.15" in outputs["contact-reset"]


def test_key_pair_labels_each_crop_and_stays_inside_its_page():
    board = lab.scene()
    keys = lab.components(board)
    page = lab.key_pair(board, [("key 8", keys[7]), ("key 7", keys[6])])
    assert page.mode == "RGB" and page.width == 530 and page.height == 300


def _label_runs(image, top: int, bottom: int) -> list[tuple[int, int]]:
    """The x extents of white text in rows top..bottom, merging gaps of up to 25 pixels."""
    pixels = image.convert("RGB").load()
    columns = [
        x for x in range(image.width) if any(min(pixels[x, y]) > 200 for y in range(top, bottom))
    ]
    runs: list[list[int]] = []
    for x in columns:
        if runs and x - runs[-1][1] <= 25:
            runs[-1][1] = x
        else:
            runs.append([x, x])
    return [(start, end) for start, end in runs]


def test_key_pair_has_one_label_per_crop_and_no_label_crosses_into_the_gap():
    board = lab.scene()
    keys = lab.components(board)
    page = lab.key_pair(board, [("key 8 (default)", keys[7]), ("key 7 (challenge)", keys[6])])
    runs = _label_runs(page, 0, 50)
    assert len(runs) == 2, runs
    assert runs[0][0] >= 5 and runs[0][1] < 260, runs
    assert runs[1][0] >= 260 and runs[1][1] <= page.width - 5, runs


# -- the live section (#918, images): key numbers in the descriptions -----------------------------


def test_each_cell_names_its_key_number_and_that_keys_board_box():
    import re

    from jev_cookbook.labs.catalog import LABS
    from jev_cookbook.labs.run import Scenario, preview

    boxes = lab.components(lab.scene())
    lab_ = next(item for item in LABS if item.slug == "contact_tournament")
    text = preview([Scenario(lab_, challenge=True)]).text()
    cells = re.findall(r"cell ([A-D]) is key (\d+), board box \((\d+), (\d+), (\d+), (\d+)\)", text)
    assert len(cells) == 3 * 4 + 2  # three heats of four keys, then the two finalists
    for letter, key, *box in cells:
        assert tuple(int(v) for v in box) == boxes[int(key) - 1], (letter, key)


def _live_show_row(slug, cell_id, guesses=None):
    """The live cell's show_row, read from the notebook and run on evidence the shared answers
    never reach: None, 0, 0.0, False and a stop with no details."""
    import ast
    import json

    notebook = Path(__file__).resolve().parents[1] / "labs" / slug / "notebook.ipynb"
    cells = json.loads(notebook.read_text("utf-8"))["cells"]
    code = next("".join(c["source"]) for c in cells if c.get("id") == cell_id)
    func = next(
        n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "show_row"
    )
    namespace = {"guesses": guesses or {}}
    exec(compile(ast.Module([func], []), "show_row", "exec"), namespace)
    return namespace["show_row"]


def test_show_row_prints_zero_false_and_undecided_candidates_as_true_text():
    show = _live_show_row("contact_tournament", "contact-live")
    assert show("c", {"outcome": "O", "details": {"candidate": 0}}) == "candidate 0; O"
    assert show("c", {"outcome": "O", "details": {"candidate": False}}) == "candidate False; O"
    assert show(
        "c", {"outcome": "Review a close call in heat 1", "details": {"candidate": None}}
    ) == ("candidate not decided; Review a close call in heat 1")
    assert show("c", {}) == "candidate not decided; no outcome recorded"
