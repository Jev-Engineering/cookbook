"""Controls for the image intervention, ranking and abstention in the mask lab."""

from __future__ import annotations

from itertools import count
from pathlib import Path

import pytest
from PIL import ImageChops, ImageDraw

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import mask_test
from jev_cookbook.labs.trial import picture
from jev_cookbook.vision import image_reference
from tests.lab_checks import run_learner_path


def _backend(readings):
    samples = count()

    def script(state, questions, rng):
        match, outline = readings.get(next(samples), (0.0, 0.0))
        return {"match": match, "outline": outline}

    return ScriptedBackend(script)


def test_counterexample_changes_one_reading_and_fools_the_largest_drop_rule():
    default = mask_test.run()
    challenge = mask_test.run(challenge=True)
    assert default["outcome"] == "Largest drop selects A. Accept A after checks."
    assert challenge["outcome"] == "Largest drop selects E. Accept A after checks."
    assert default["details"]["match_drop"]["E"] == 0.29
    details = challenge["details"]
    assert details["match_drop"] == dict(A=0.83, B=0.0, C=0.28, D=0.20, E=0.96, F=0.57)
    assert details["guarded_score"]["E"] == details["outline_floor"]["E"] == 0.14
    assert details["lead"] == 0.26
    original = default["trace"]
    original[8]["result"]["answers"]["match"]["noul"] = 0.98
    assert original == challenge["trace"]


def test_every_request_uses_the_expected_crop_and_only_the_center_changes():
    sheet = mask_test.scene()
    report = mask_test.run()
    assert report["calls"] == len(report["trace"]) == 12
    for i in range(6):
        bounds = mask_test.bounds(i)
        tile = sheet.crop(bounds)
        solid = mask_test.filled(tile)
        assert tile.tobytes() == sheet.crop(bounds).tobytes()
        assert tile.size == solid.size == (320, 320)
        assert tile.mode == solid.mode == "RGB"
        difference = ImageChops.difference(tile, solid)
        exceptions = {1: None, 5: (145, 145, 176, 176)}
        assert difference.getbbox() == exceptions.get(i, (130, 130, 191, 191))
        rim = tile.getpixel((160, 110))
        assert solid.crop((130, 130, 191, 191)).getcolors(1) == [(61**2, rim)]
        for sample, image in enumerate((tile, solid), start=2 * i):
            request = report["trace"][sample]
            assert request["state"] == {"image": "<tile>"}
            assert request["questions"] == report["trace"][0]["questions"]
            assert request["assets"] == {"<tile>": image_reference(picture(image))}
            types = {k: q["type"] for k, q in request["questions"].items()}
            assert types == {"match": "noul", "outline": "noul"}


def test_an_open_edge_cannot_flood_the_background():
    tile = mask_test.scene().crop(mask_test.bounds(0))
    ImageDraw.Draw(tile).line([(160, 160), (304, 160)], fill=mask_test.PAPER, width=4)
    assert mask_test.filled(tile).tobytes() == tile.tobytes()


def test_a_solid_diamond_cannot_pass_even_if_the_backend_claims_a_large_drop():
    report = mask_test.run(backend=_backend({2: (0.98, 0.99), 3: (0.02, 0.98)}))
    details = report["details"]
    assert details["guarded_score"]["B"] == 0.96
    assert details["largest_drop"] == "B"
    assert not details["leader_checks"]["center_changed"]
    assert details["accepted"] is None
    assert report["calls"] == 12


def test_same_outline_wrong_size_is_rejected_despite_both_answers():
    sheet = mask_test.scene()
    a, f = (mask_test.filled(sheet.crop(mask_test.bounds(i))) for i in (0, 5))
    # Ignore the registration ticks. Filling either opening leaves the same diamond.
    region = (48, 48, 272, 272)
    assert a.crop(region).tobytes() == f.crop(region).tobytes()
    report = mask_test.run(backend=_backend({10: (0.99, 0.97), 11: (0.01, 0.96)}))
    details = report["details"]
    assert details["opening_pixels"]["A"] == [61, 61]
    assert details["opening_pixels"]["F"] == [31, 31]
    assert details["leader"] == "F"
    assert [key for key, ok in details["leader_checks"].items() if not ok] == ["size"]
    assert details["accepted"] is None
    assert report["calls"] == 12


def test_without_any_target_the_hollow_square_wins_the_drop_but_fails_the_outline(monkeypatch):
    sheet = mask_test.scene()
    position = mask_test.bounds(0)
    sheet.paste(mask_test.filled(sheet.crop(position)), position)
    monkeypatch.setattr(mask_test, "scene", lambda: sheet)
    report = mask_test.run(backend=_backend({8: (0.98, 0.18), 9: (0.02, 0.14)}))
    details = report["details"]
    assert details["largest_drop"] == details["leader"] == "E"
    assert not details["leader_checks"]["diamond"]
    assert details["lead"] == 0.14
    assert details["accepted"] is None
    assert report["calls"] == 12


@pytest.mark.parametrize(
    ("before", "after", "rival", "expected"),
    [
        ((0.79, 0.99), (0.0, 0.99), 0.0, None),
        ((1.0, 1.0), (0.21, 1.0), 0.0, None),
        ((0.99, 1.0), (0.0, 0.89), 0.0, None),
        ((0.90, 0.95), (0.0, 0.95), 0.9, None),
        ((0.90, 0.95), (0.0, 0.95), 0.81, None),
        ((0.90, 0.95), (0.0, 0.95), 0.80, "A"),
    ],
)
def test_absolute_evidence_stability_and_clear_lead(before, after, rival, expected):
    report = mask_test.run(backend=_backend({0: before, 1: after, 4: (rival, 1.0), 5: (0.0, 1.0)}))
    assert report["details"]["accepted"] == expected
    if before[0] == rival:
        assert report["details"]["largest_drop"] is None


def test_moving_the_target_and_its_evidence_moves_the_acceptance(monkeypatch):
    sheet = mask_test.scene()
    a, c = mask_test.bounds(0), mask_test.bounds(2)
    first, third = sheet.crop(a), sheet.crop(c)
    sheet.paste(first, c)
    sheet.paste(third, a)
    monkeypatch.setattr(mask_test, "scene", lambda: sheet)
    report = mask_test.run(backend=_backend({4: (0.90, 0.95), 5: (0.03, 0.96)}))
    assert report["details"]["accepted"] == "C"


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file and checks the notebook before its prediction cell against them.
ANSWER_TERMS = (
    "Accept A after checks",
    "Send to review",
    "Largest drop selects A",
    "Largest drop selects E",
    "0.26",
    "0.25",
    "0.82",
)
PREDICTION_OPTIONS = ("A", "E", "review")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "mask_test" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"E"', "Not yet. The largest drop is only the first test"),
    ("right", '"A"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["mask-reveal"]
    assert "default    A             Accept A after checks.   0.26" in outputs["mask-reveal"]
    assert "challenge  E             Accept A after checks.   0.26" in outputs["mask-reveal"]
    assert "E            0.96           0.14           0.14" in outputs["mask-reveal"]
    assert result["figures"]["mask-input"] == 1
    assert result["figures"]["mask-figure"] == 1
    assert "The reset matches the first reveal." in outputs["mask-reset"]


def test_the_learner_path_with_the_shipped_0_82_reading_sends_both_runs_to_review(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "shipped", guess="None")["outputs"]
    feedback = outputs["mask-feedback"]
    assert "Leader: A. Its outline before filling: 0.96. After: 0.82. Shift: 0.14." in feedback
    assert "Stable (the code's shift limit is 0.10): False." in feedback
    assert (
        "Lead of the leader over the next cell: 0.25 (in the first default run it was 0.26)."
        in feedback
    )
    assert "Default: Largest drop selects A. Send to review." in feedback
    assert "Challenge: Largest drop selects E. Send to review." in feedback


def test_the_learner_path_takes_a_0_90_reading_as_its_control(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess="None",
        edits={"OUTLINE_A_AFTER = 0.82": "OUTLINE_A_AFTER = 0.90"},
    )["outputs"]
    feedback = outputs["mask-feedback"]
    assert "Leader: A. Its outline before filling: 0.96. After: 0.90. Shift: 0.06." in feedback
    assert "Stable (the code's shift limit is 0.10): True." in feedback
    assert "Default: Largest drop selects A. Accept A after checks." in feedback


def test_evidence_figure_has_two_columns_per_requested_cell():
    from jev_cookbook.labs.mask_test import evidence_figure

    page = evidence_figure("AE")
    assert page.mode == "RGB"
    assert page.width == 670 and page.height == 750


def test_evidence_figure_has_one_label_per_column_and_none_touch(tmp_path):
    from jev_cookbook.labs.mask_test import evidence_figure

    page = evidence_figure("AE")
    pixels = page.convert("RGB").load()
    for band_top in (10, 10 + 370):
        columns = [
            x
            for x in range(page.width)
            if any(min(pixels[x, y]) > 200 for y in range(band_top, band_top + 35))
        ]
        runs: list[list[int]] = []
        for x in columns:
            if runs and x - runs[-1][1] <= 25:
                runs[-1][1] = x
            else:
                runs.append([x, x])
        assert len(runs) == 2, runs
        assert runs[0][0] >= 5 and runs[1][1] <= page.width - 5, runs
        assert runs[1][0] - runs[0][1] > 25


def test_the_learner_path_with_a_0_5_reading_names_the_leader_f(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "half",
        guess="None",
        edits={"OUTLINE_A_AFTER = 0.82": "OUTLINE_A_AFTER = 0.50"},
    )["outputs"]
    feedback = outputs["mask-feedback"]
    assert "Leader: F. Its outline before filling: 0.95. After: 0.94. Shift: 0.01." in feedback
    assert "Stable (the code's shift limit is 0.10): True." in feedback
    assert "Lead of the leader over the next cell: 0.07" in feedback
    assert "Default: Largest drop selects A. Send to review." in feedback


def test_the_learner_path_names_the_failed_check_at_0_82_0_95_and_0_50(tmp_path):
    notebook = Path(__file__).resolve().parents[1] / "labs" / "mask_test" / "notebook.ipynb"
    expected = {
        "0.82": "Leader: A. Its outline before filling: 0.96. After: 0.82. Shift: 0.14.\nStable (the code's shift limit is 0.10): False.\nChecks the leader fails: stable.\n",
        "0.95": "Leader: A. Its outline before filling: 0.96. After: 0.95. Shift: 0.01.\nStable (the code's shift limit is 0.10): True.\nChecks the leader fails: none.\n",
        "0.50": "Leader: F. Its outline before filling: 0.95. After: 0.94. Shift: 0.01.\nStable (the code's shift limit is 0.10): True.\nChecks the leader fails: size, present.\nThe lead is below 0.10, so the leader is not accepted.\n",
    }
    for value, text in expected.items():
        outputs = run_learner_path(
            notebook,
            tmp_path / value,
            guess="None",
            edits={"OUTLINE_A_AFTER = 0.82": f"OUTLINE_A_AFTER = {value}"},
        )["outputs"]
        assert text in outputs["mask-feedback"], value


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


def test_show_row_prints_each_prediction_value_as_true_text():
    for value, text in ((None, "no prediction yet"), (0, "0"), (0.0, "0.0"), (False, "False")):
        show = _live_show_row("mask_test", "mask-live", {"decision": value})
        assert show("c", {"outcome": "O"}) == f"predicted {text}; O"
    assert _live_show_row("mask_test", "mask-live", {"decision": None})("c", {}) == (
        "predicted no prediction yet; no outcome recorded"
    )
