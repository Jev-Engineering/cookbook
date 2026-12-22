"""Check the key puzzle from original pixels through the verifier's decision."""

from __future__ import annotations

import pytest
from PIL import Image, ImageOps

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import contact_tournament as lab
from jev_cookbook.labs.trial import picture
from jev_cookbook.vision import image_reference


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
