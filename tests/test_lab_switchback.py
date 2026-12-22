"""Inspect the real crops and intervention as well as the scripted outcomes."""

import pytest
from PIL import ImageChops

from jev_cookbook import BoxAnswer, Provenance, ScriptedBackend
from jev_cookbook.labs import switchback as lab
from jev_cookbook.labs.trial import picture
from jev_cookbook.vision import image_reference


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
