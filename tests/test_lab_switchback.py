"""Inspect the real crops and intervention as well as the scripted outcomes."""

from pathlib import Path

import numpy as np
import pytest
from PIL import ImageChops

from jev_cookbook import BoxAnswer, Provenance, ScriptedBackend
from jev_cookbook.labs import switchback
from jev_cookbook.labs import switchback as lab
from jev_cookbook.labs.trial import picture
from jev_cookbook.vision import image_reference
from tests.lab_checks import run_learner_path


def test_both_axes_cover_marks_even_when_they_cross_both_grid_lines():
    windows = [*lab.windows(0).values(), *lab.windows(140).values()]
    for axis, end in enumerate(lab.scene().size):
        spans = {(win[axis], win[axis + 2]) for win in windows}
        for start in range(end - 80 + 1):
            assert any(lo <= start and start + 80 <= hi for lo, hi in spans)
    # The cross product matters. Staggering both axes together can miss a corner.
    assert (140, 140, 420, 420) in windows
    assert (280, 140, 560, 420) in windows
    assert len(set(windows)) == 5 * 3


@pytest.mark.parametrize("challenge, left", [(False, 240), (True, 140)])
def test_reverse_vote_then_reproject_and_cover_only_the_proposed_center(challenge, left):
    run = lab.run(challenge=challenge)
    proposal = [left, 380, left + 80, 460]
    details = run["details"]
    assert details["tile"] == [140, 280, 420, 560]
    assert details["proposal"] == proposal
    assert details["box"] == (None if challenge else proposal)
    assert run["calls"] == 8
    grid, offset, forward, reverse, design, box, before, after = run["trace"]
    assert [len(entry["questions"]) for entry in (grid, offset)] == [9, 6]
    assert forward["assets"]["<A>"] == reverse["assets"]["<C>"] == offset["assets"]["<t140_280>"]
    assert forward["assets"]["<C>"] == reverse["assets"]["<A>"] == grid["assets"]["<t0_280>"]
    assert design["assets"] == box["assets"] == before["assets"]
    assert before["state"] == after["state"]
    assert before["questions"] == after["questions"]
    original = lab.scene()
    altered = lab.cover_center(original, proposal)
    changed = ImageChops.difference(original, altered).getbbox()
    assert changed is not None
    assert left + 20 <= changed[0] < changed[2] <= left + 60
    assert 400 <= changed[1] < changed[3] <= 440
    assert (altered.getpixel((280, 407)) == original.getpixel((280, 407))) is challenge
    assert after["assets"]["<view>"] == image_reference(picture(altered.crop(details["tile"])))


def test_score_tie_at_cutoff_withholds_the_shortlist():
    result = lab.run(backend=ScriptedBackend(lambda s, q, r: dict.fromkeys(q, [0, 0, 1])))
    assert result["calls"] == 2
    assert result["details"]["box"] is None


@pytest.mark.parametrize(
    "picks,design,confidence,rim,expected_calls",
    [
        (["NONE"], None, None, None, 3),
        ([{"A": 1, "B": 1}], None, None, None, 3),
        (["A", "A"], None, None, None, 4),
        (["A", "B"], "pair", None, None, 5),
        (["A", "B"], "three", None, None, 6),
        (["A", "B"], "three", 0.79, None, 6),
        (["A", "B"], "three", 0.99, 0.2, 8),
    ],
)
def test_risky_actions_stop_at_first_failed_check(picks, design, confidence, rim, expected_calls):
    votes = iter(picks)
    pattern = iter([0.9, 0.05])

    def script(state, questions, rng):
        if "pick" in questions:
            return {"pick": next(votes)}
        if "design" in questions:
            return {"design": design}
        if "seal" in questions:
            box = dict(left=0.2, top=0.2, right=0.6, bottom=0.6)
            return {"seal": BoxAnswer(box, confidence, Provenance.synthetic())}
        if "rim" in questions:
            return {"rim": rim, "pattern": next(pattern)}
        return {key: [0, 0, 1] if key in ("t0_0", "t280_0") else [1, 0, 0] for key in questions}

    report = lab.run(backend=ScriptedBackend(script))
    assert report["calls"] == expected_calls
    assert report["details"]["box"] is None


def test_unaltered_paper_cannot_supply_evidence_even_with_high_box_confidence():
    def script(state, questions, rng):
        if "pick" in questions:
            return {"pick": "A"}
        if "design" in questions:
            return {"design": "three"}
        if "seal" in questions:
            edges = dict(left=50 / 280, top=45 / 280, right=130 / 280, bottom=125 / 280)
            return {"seal": BoxAnswer(edges, 0.99, Provenance.synthetic())}
        assert "pattern" not in questions
        return {key: [0, 0, 1] if key == "t140_280" else [1, 0, 0] for key in questions}

    report = lab.run(backend=ScriptedBackend(script))
    assert report["outcome"] == "No pixels changed"
    assert report["calls"] == 6
    assert report["details"]["proposal"] == [190, 325, 270, 405]
    assert report["details"]["box"] is None


# Notebook checks (#909): the prediction, the ballot control, the figures and the reset.
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "switchback" / "notebook.ipynb"
ANSWER_TERMS = (
    "Mark the three-dot seal",
    "Review the tile votes",
    "Review the proposed seal",
    "t140_280",
    "t0_280",
)
PREDICTION_OPTIONS = ("same", "different")


def test_votes_name_the_tiles_by_their_digests_and_reverse_the_second_ballot():
    first, second = switchback.votes(switchback.run())
    assert first["A"][0] == "t140_280" and second["C"][0] == "t140_280"
    assert second["A"][0] == "t0_280"
    assert first["A"][1] == second["C"][1]


def test_a_digest_that_does_not_match_its_tile_is_refused():
    result = switchback.run()
    result["trace"][0]["assets"]["<t0_0>"] = "image:sha256:" + "0" * 64
    with pytest.raises(ValueError, match="does not match"):
        switchback.votes(result)


def _vote_titles(result):
    """Each vote panel's title, as (row, letter, picked, tile, digest prefix), in axes order."""
    ballots = switchback.votes(result)
    picks = [
        c["result"]["answers"]["pick"]["choice"]
        for c in result["trace"]
        if "pick" in c["questions"]
    ]
    rows = []
    for row, ballot in enumerate(ballots):
        for letter, (tile, digest) in ballot.items():
            rows.append((row, letter, letter == picks[row], tile, digest.split(":")[2][:8]))
    return rows


@pytest.mark.parametrize("ballots", [("A", "A"), ("A", "C")])
def test_each_vote_panel_names_the_letter_tile_digest_and_pick_the_ballots_show(ballots):
    result = switchback.run(ballots=ballots)
    figure = switchback.votes_figure(result)
    for axis, (row, letter, picked, tile, short) in zip(
        figure.axes, _vote_titles(result), strict=True
    ):
        lines = axis.get_title(loc="center").split("\n")
        assert lines[0] == f"Vote {row + 1}, {letter}" + (" (picked)" if picked else "")
        assert lines[1] == tile
        assert lines[2] == f"digest {short}"


def test_each_vote_panel_shows_the_lab_crop_it_names():
    result = switchback.run(ballots=("A", "A"))
    crops = switchback.tile_crops()
    figure = switchback.votes_figure(result)
    for axis, (_, _, _, tile, _) in zip(figure.axes, _vote_titles(result), strict=True):
        shown = np.asarray(axis.images[0].get_array())
        assert np.array_equal(shown, np.asarray(crops[tile]))


def test_the_sheet_figure_draws_grid_one_solid_white_and_grid_two_dashed_yellow():
    axis = switchback.sheet_figure().axes[0]
    grid_one, grid_two, rows = axis.collections
    assert grid_one.get_linestyles()[0][1] is None
    assert np.allclose(grid_one.get_colors()[0], [1, 1, 1, 1])
    assert grid_two.get_linestyles()[0][1] is not None
    assert np.allclose(grid_two.get_colors()[0][:3], [1.0, 0.8196, 0.4], atol=1e-3)
    assert rows.get_linestyles()[0][1] is None
    # Grid 1 edges sit at x = 0, 280, 560, 840; grid 2 at 140, 420, 700 (the 140 shift).
    assert [segment[0][0] for segment in grid_one.get_segments()] == [0, 280, 560, 840]
    assert [segment[0][0] for segment in grid_two.get_segments()] == [140, 420, 700]


def test_every_figure_title_lies_inside_its_figure():
    for figure in (switchback.sheet_figure(), switchback.votes_figure(switchback.run())):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for axis in figure.axes:
            box = axis.title.get_window_extent(renderer)
            assert box.x0 >= 0 and box.y0 >= 0
            assert box.x1 <= figure.bbox.x1 and box.y1 <= figure.bbox.y1


def test_no_two_vote_titles_overlap():
    figure = switchback.votes_figure(switchback.run(ballots=("A", "A")))
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boxes = [axis.title.get_window_extent(renderer) for axis in figure.axes]
    for number, box in enumerate(boxes):
        for other in boxes[number + 1 :]:
            assert not box.overlaps(other)


@pytest.mark.parametrize(
    "guess,message",
    [
        ("None", "No prediction yet"),
        ('"different"', "Not yet. Look at the reversed views"),
        ('"same"', "Right. The code gives this answer."),
    ],
    ids=["blank", "wrong", "right"],
)
def test_notebook_learner_path_for_each_prediction(tmp_path, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / "run", guess=guess)
    assert message in result["outputs"]["sb-reveal"]
    assert "Mark the three-dot seal" in result["outputs"]["sb-votes"]
    assert result["figures"]["sb-sheet"] == 1
    assert result["figures"]["sb-figure"] == 1


@pytest.mark.parametrize(
    "ballots,lines",
    [
        (
            '("A", "A")',
            [
                "The ballots disagree, so the search stops.",
                "Requests made: 4 of 8. Outcome: Review the tile votes",
            ],
        ),
        (
            '("A", "C")',
            [
                "The ballots agree, so the search goes on.",
                "Requests made: 8 of 8. Outcome: Mark the three-dot seal",
            ],
        ),
    ],
    ids=["shipped-A-A", "original-A-C"],
)
def test_notebook_each_ballot_feedback_follows_the_computed_result(tmp_path, ballots, lines):
    result = run_learner_path(
        NOTEBOOK,
        tmp_path / ballots.translate(str.maketrans("", "", '(), "')),
        guess='"same"',
        edits={'BALLOTS = ("A", "A")': f"BALLOTS = {ballots}"},
    )
    for line in lines:
        assert line in result["outputs"]["sb-feedback"]
    assert result["figures"]["sb-experiment-figure"] == 1
    assert "The reset matches the first reveal." in result["outputs"]["sb-reset"]


def test_the_vote_figure_marks_exactly_the_picked_letters():
    titles = [ax.get_title(loc="center") for ax in switchback.votes_figure(switchback.run()).axes]
    assert sum("(picked)" in title for title in titles) == 2
    assert any("Vote 1, A (picked)" in title for title in titles)
    assert any("Vote 2, C (picked)" in title for title in titles)


def test_the_sheet_figure_has_one_panel_and_names_both_grids():
    figure = switchback.sheet_figure()
    assert len(figure.axes) == 1
    assert "solid = grid 1, dashed = grid 2" in figure.axes[0].get_title(loc="center")


# -- the live section (#918, images) -------------------------------------------------------------


def _preview_lines(slug, marker):
    from jev_cookbook.labs.catalog import LABS
    from jev_cookbook.labs.run import Scenario, preview

    lab_ = next(item for item in LABS if item.slug == slug)
    text = preview([Scenario(lab_, challenge=True)]).text()
    return [line for line in text.splitlines() if marker in line]


def test_the_row_half_of_the_mapping_sentence_names_the_tile_top():
    import re

    lines = _preview_lines("switchback", "row v is row")
    assert len(lines) == 25  # one shows line per image copy in the distinct pictures
    for line in lines:
        box = re.search(r"bounds \((\d+), (\d+), (\d+), (\d+)\)", line)
        row = re.search(r"row v is row (\d+) \+ v", line)
        column = re.search(r"column (\d+) \+ u", line)
        assert int(row.group(1)) == int(box.group(2)), line
        assert int(column.group(1)) == int(box.group(1)), line


def _run_cell_26(stub_run):
    """The workbook's switchback cell (run-26), with switchback.run replaced by ``stub_run``."""
    import types

    from PIL import Image

    from jev_cookbook.labs import switchback as module
    from jev_cookbook.labs.trial import picture as _picture  # noqa: F401

    nb = __import__("json").loads(
        (Path(__file__).resolve().parents[1] / "labs" / "notebook.ipynb").read_text("utf-8")
    )
    code = next("".join(c["source"]) for c in nb["cells"] if c.get("id") == "run-26")
    proxy = types.SimpleNamespace(
        scene=module.scene, cover_center=module.cover_center, run=stub_run
    )
    printed = []
    namespace = {
        "switchback": proxy,
        "Image": Image,
        "observed": {},
        "display": lambda image: printed.append("displayed"),
        "print": lambda *args: printed.append(" ".join(str(a) for a in args)),
    }
    exec(compile(code, "run-26", "exec"), namespace)
    return printed, namespace


def test_workbook_cell_26_says_all_of_a_tile_a_box_and_readings_when_it_stops_early():
    from jev_cookbook.labs import switchback as module

    real = module.run
    stops = {
        "Review the shortlist": {"tile": None, "proposal": None, "readings": None},
        "Review the design": {"tile": [140, 280, 420, 560], "proposal": None, "readings": None},
        "No pixels changed": {
            "tile": [140, 280, 420, 560],
            "proposal": [1, 2, 3, 4],
            "readings": None,
        },
    }
    for outcome, details in stops.items():

        def stub(challenge=False, _outcome=outcome, _details=details, **kwargs):
            if challenge:
                return {"outcome": _outcome, "details": dict(_details), "calls": 1, "trace": []}
            return real(**kwargs)

        printed, _ = _run_cell_26(stub)
        text = " ".join(printed)
        assert (
            f"{outcome} - the lab stopped before all of a tile, a proposed box and readings existed"
            in text
        ), text
        assert "before a tile, a proposed box" not in text, text


def test_workbook_cell_26_draws_when_every_detail_exists():
    from jev_cookbook.labs import switchback as module

    printed, namespace = _run_cell_26(module.run)
    assert namespace["observed"]["removed"] in (True, False)
    assert "displayed" in printed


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


def test_show_row_prints_a_zero_proposal_and_says_when_none_was_decided():
    show = _live_show_row("switchback", "sb-live")
    assert (
        show("c", {"outcome": "O", "details": {"proposal": [0, 0, 0, 0]}})
        == "proposal 0, 0, 0, 0; O"
    )
    assert show("c", {"outcome": "Review the design", "details": {"proposal": None}}) == (
        "proposal not decided; Review the design"
    )
    assert show("c", {}) == "proposal not decided; no outcome recorded"
