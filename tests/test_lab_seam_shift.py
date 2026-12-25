from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import seam_shift
from jev_cookbook.labs.trial import picture
from jev_cookbook.vision import image_reference
from tests.lab_checks import run_learner_path


def test_only_the_shifted_winner_contains_the_boat():
    report = seam_shift.run()
    assert report["calls"] == 2
    assert report["details"] == {
        "fixed": {"left": 0, "score": 1.1, "coverage": 0.5, "contains": False},
        "augmented": {"left": 160, "score": 1.9, "coverage": 1.0, "contains": True},
    }
    assert report["outcome"] == "Winning crop covers 100% of the target width"


def test_reversed_sails_can_win_despite_zero_overlap():
    regular = seam_shift.run()
    report = seam_shift.run(challenge=True)
    assert report["trace"][0] == regular["trace"][0]
    assert report["trace"][1]["assets"] == regular["trace"][1]["assets"]
    assert report["details"]["augmented"] == {
        "left": 480,
        "score": 1.97,
        "coverage": 0.0,
        "contains": False,
    }
    assert report["outcome"] == "Winning crop covers 0% of the target width"


def test_each_question_uses_the_correct_image_and_no_location_label():
    scene = seam_shift.scene()
    assert scene.size == (960, 320)
    for request, starts in zip(seam_shift.run()["trace"], [[0, 320, 640], [160, 480]], strict=True):
        assert request["state"] == {
            "target": "A boat with a yellow sail on the left and a coral sail on the right"
        }
        assert len(request["assets"]) == len(request["questions"]) == len(starts)
        for x in starts:
            ref = f"<tile_{x}>"
            crop = scene.crop((x, 0, x + 320, 320))
            assert request["assets"][ref] == image_reference(picture(crop))
            question = request["questions"][f"tile_{x}"]
            assert question["type"] == "score"
            assert ref in question["instructions"]


def test_backend_can_favor_a_fixed_tile_and_keep_it_on_a_tie():
    def rank(state, questions, rng):
        return {
            name: [0, 0, 1] if name in {"tile_320", "tile_160"} else [1, 0, 0] for name in questions
        }

    details = seam_shift.run(backend=ScriptedBackend(rank))["details"]
    assert details["fixed"] == details["augmented"]
    assert details["augmented"]["left"] == 320
    assert details["augmented"]["coverage"] == 0.5


def test_grid_covers_both_edges_without_padding_or_duplicates():
    assert seam_shift.grid(320, 160) == [0]
    assert seam_shift.grid(713, 320) == [0, 320, 393]
    assert seam_shift.grid(713, 160) == [0, 160, 320, 393]
    with pytest.raises(ValueError):
        seam_shift.grid(319, 160)
    with pytest.raises(ValueError):
        seam_shift.grid(960, 321)


def test_one_missing_column_counts_as_a_miss():
    scene = seam_shift.scene()
    # Read the widest row of the yellow-and-coral boat, away from its neighbors.
    hull = scene.getpixel((320, 202))
    columns = [x for x in range(200, 440) if scene.getpixel((x, 202)) == hull]
    assert columns == list(range(*seam_shift.TARGET_SPAN))
    assert seam_shift.evaluate({64: 1.0})["contains"]
    almost = seam_shift.evaluate({63: 1.0})
    assert almost["coverage"] == 127 / 128
    assert not almost["contains"]


ANSWER_TERMS = ("256", "384", "128", "64 of 128", "part")
PREDICTION_OPTIONS = ("none", "part", "all")
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "seam_shift" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"all"', "Not yet."),
    ("right", '"part"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_seam_shift_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["seam-reveal"]


def test_seam_shift_default_feedback_and_reset(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "default", guess="None")["outputs"]
    assert (
        "default: requests 2 -> 1, winning start 160 -> 0, keeps 64 of 128"
        in outputs["seam-feedback"]
    )
    assert "Bad crop: no scored square covers the whole boat" in outputs["seam-feedback"]
    assert "The reset matches the first reveal." in outputs["seam-reset"]


@pytest.mark.parametrize(
    "old,new,expected",
    [
        (
            "OFFSET_GRID = False",
            "OFFSET_GRID = True",
            [
                "default: requests 2 -> 2, winning start 160 -> 160, keeps 128 of 128",
                "The ranking chose a square that covers the whole boat, at 160.",
                "Bad ranking: the full view at 160 was scored",
                "but the square at 480 scored",
            ],
        )
    ],
    ids=["offset-grid-off-to-on"],
)
def test_seam_shift_edited_case_0(tmp_path, old, new, expected):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess="None", edits={old: new})[
        "outputs"
    ]
    for line in expected:
        assert line in outputs["seam-feedback"]


def test_offset_grid_keyword_skips_the_second_pass_only():
    assert seam_shift.run(offset_grid=True) == seam_shift.run()
    off = seam_shift.run(offset_grid=False)
    assert off["calls"] == 1
    assert off["details"]["augmented"]["coverage"] == 0.5
    assert off["details"]["augmented"]["left"] == 0


def test_overlay_and_crop_drawings_have_the_expected_size_and_seam():
    canvas = seam_shift.overlay([("A", 0), ("B", 160), ("C", 480)])
    assert canvas.width == 960 and canvas.mode == "RGB"
    assert canvas.getpixel((321, 100)) == (0, 0, 0)  # the seam at column 320 is drawn in black
    panel = seam_shift.crop_panel(0, "A")
    assert panel.width == 640
    assert panel.getpixel((641 - 2, 200)) == (0, 0, 0)  # the seam sits on the crop's right edge


# -- the live section (#918): the picture titles of the notebook -----------------------------------


def test_each_crop_panel_title_names_its_columns_and_fits_the_panel():
    import json

    from PIL import Image as _Image

    nb = json.loads(
        (Path(__file__).resolve().parents[1] / "labs" / "seam_shift" / "notebook.ipynb").read_text(
            "utf-8"
        )
    )
    reveal = next("".join(c["source"]) for c in nb["cells"] if c.get("id") == "seam-reveal")
    # The notebook builds each title with this f-string; the test uses the same text.
    assert 'f"{label} {case}: columns {start} to {start + seam_shift.TILE}"' in reveal
    font = seam_shift._font(28)
    for label, case, start in (
        ("A", "fixed grid", 0),
        ("B", "default", 160),
        ("C", "challenge", 480),
    ):
        title = f"{label} {case}: columns {start} to {start + seam_shift.TILE}"
        panel = seam_shift.crop_panel(start, title)
        assert isinstance(panel, _Image.Image)
        assert font.getlength(title) <= panel.width - 16, title
        assert f"columns {start} to {start + 320}" in title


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


def test_show_row_prints_zero_and_none_as_true_values():
    show = _live_show_row("seam_shift", "seam-live")
    assert (
        show("c", {"outcome": "O", "details": {"augmented": {"left": 0, "coverage": 0.0}}})
        == "best-scored crop at 0 covers 0%; O"
    )
    assert (
        show("c", {"outcome": "O", "details": {"augmented": {"left": None, "coverage": None}}})
        == "crop not decided; O"
    )
    assert show("c", {}) == "crop not decided; no outcome recorded"
    assert (
        show("c", {"outcome": "stopped early", "details": {"augmented": None}})
        == "crop not decided; stopped early"
    )


def test_show_row_names_no_crop_position_when_no_crop_wins():
    show = _live_show_row("seam_shift", "seam-live")
    no_winner = {
        "outcome": "No winning crop: no crop reaches a matching fragment",
        "details": {"augmented": {"left": 0, "coverage": 0.5}},
    }
    assert show("c", no_winner) == (
        "no winning crop; No winning crop: no crop reaches a matching fragment"
    )
