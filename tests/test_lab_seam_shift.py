from __future__ import annotations

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import seam_shift
from jev_cookbook.labs.trial import picture
from jev_cookbook.vision import image_reference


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
