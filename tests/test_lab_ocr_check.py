"""Cases where a tempting OCR decision should wait for a second look."""

from __future__ import annotations

import pytest

from jev_cookbook import BoxAnswer, Provenance, ScriptedBackend
from jev_cookbook.labs.ocr_check import dspy_round_trip, run


def _backend(*, visible=1.0, detail_visible=1.0, detail_box=None, full_match=1.0):
    def script(state, questions, rng):
        if state["photo"] == "<drawer>":
            edges = dict(left=0.28125, top=0.375, right=0.71875, bottom=0.625)
            presence, match = visible, full_match
        else:
            edges = detail_box or dict(left=1 / 6, top=92 / 280, right=5 / 6, bottom=188 / 280)
            presence, match = detail_visible, 1.0
        return {
            "visible": presence,
            "matches": match,
            "plate": BoxAnswer(edges, confidence=1.0, provenance=Provenance.synthetic()),
        }

    return ScriptedBackend(script)


def test_two_views_agree_after_mapping_the_padded_crop_back():
    result = run()
    assert result["calls"] == 2
    assert result["outcome"] == "Accept OCR candidate"
    assert result["details"]["matches"] == [0.97, 0.99]
    assert result["details"]["crop_size"] == [420, 280]
    assert result["details"]["mapped_pixels"] == [181, 143, 459, 241]
    assert result["details"]["overlap"] == 0.97
    drawer, crop = result["trace"]
    assert drawer["assets"]["<drawer>"] != crop["assets"]["<crop>"]


def test_challenge_crop_reverses_a_plausible_whole_image_match():
    result = run(challenge=True)
    assert result["calls"] == 2
    assert result["outcome"] == "Review OCR candidate"
    assert result["details"]["candidate"] == "316"
    assert result["details"]["matches"] == [0.84, 0.12]
    assert run(challenge=True, backend=_backend())["outcome"] == "Accept OCR candidate"
    assert run(backend=_backend(full_match=0.5))["outcome"] == "Review OCR candidate"


def test_presence_controls_whether_either_box_can_be_used():
    result = run(backend=_backend(visible=0.5))
    assert result["calls"] == 1
    assert result["outcome"] == "Review plate visibility"
    unseen = run(backend=_backend(detail_visible=0.2))
    assert unseen["outcome"] == "Review plate location"
    assert unseen["details"]["mapped_pixels"] is None


@pytest.mark.parametrize("bottom", [0.1, 0.6])
def test_predictions_in_or_crossing_the_padding_are_rejected(bottom):
    detail = dict(left=0.17, right=0.83, top=0.05, bottom=bottom)
    result = run(backend=_backend(detail_box=detail))
    assert result["outcome"] == "Review plate location"
    assert result["details"]["overlap"] is None


def test_location_disagreement_survives_perfect_text_scores():
    detail = dict(left=0.4, right=0.65, top=0.4, bottom=0.6)
    result = run(backend=_backend(detail_box=detail))
    assert result["outcome"] == "Review plate location"
    assert 0 < result["details"]["overlap"] < 0.75


def test_optional_dspy_keeps_only_valid_normalized_edges():
    pytest.importorskip("dspy", minversion="3.5")
    edges = run()["details"]["drawer_box"]
    assert dspy_round_trip(edges) == edges
    with pytest.raises(ValueError):
        dspy_round_trip({**edges, "left": edges["right"]})
