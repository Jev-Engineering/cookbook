"""Cases where a tempting OCR decision should wait for a second look."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import BoxAnswer, Provenance, ScriptedBackend
from jev_cookbook.labs.ocr_check import dspy_round_trip, run
from tests.lab_checks import run_learner_path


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


NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "ocr_check" / "notebook.ipynb"
ANSWER_TERMS = ("Accept OCR", "Review OCR", "Review plate location", "0.12", "0.84")
PREDICTION_OPTIONS = ("accept", "review")
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"accept"', "Not yet. Check the rule below. Each view must pass"),
    ("right", '"review"', "Right. The code gives this answer."),
]
# The shipped control value and its feedback: a learner-path run must show these exact lines.
SHIPPED_LINES = [
    "The close-up's top padding ends at 0.243. The edge 0.05 lies above it, in the top padding.",
    "close-up edited to 0.05: Review plate location · has no place in the drawer · overlap none",
    "drawer edited to 0.05: Review plate location · maps back to the drawer · overlap 0.46",
    "Figure labels: Padded close-up: grey bands are padding | edited top 0.05 | plate's own top edge",
    "Outcome: Review OCR candidate",
]
FIGURE_COUNTS = {"ocr-input": 1, "ocr-feedback": 1}
EDIT_CASES = [
    ("0.325", "EDGE_TOP = 0.05", "EDGE_TOP = 0.325"),
    ("0.3", "EDGE_TOP = 0.05", "EDGE_TOP = 0.3"),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["ocr-reveal"]
    shown = "\n".join(outputs.values())
    for line in SHIPPED_LINES:
        assert line in shown, line
    for cell_id, count in FIGURE_COUNTS.items():
        assert result["figures"][cell_id] == count, cell_id
    assert "The reset matches the first reveal." in outputs["ocr-reset"]


@pytest.mark.parametrize("value,old,new", EDIT_CASES, ids=[c[0] for c in EDIT_CASES])
def test_the_invited_value_runs_end_to_end(tmp_path, value, old, new):
    result = run_learner_path(
        NOTEBOOK, tmp_path / value.replace(".", "_"), guess="None", edits={old: new}
    )
    outputs = result["outputs"]
    assert "The reset matches the first reveal." in outputs["ocr-reset"]
    assert result["figures"]["ocr-feedback"] == 1

    from jev_cookbook.labs.ocr_check import close_up, draw_drawer, run

    edge = float(value)
    close = run(challenge=True, top_edges={"close-up": edge})
    _, transform = close_up(run(challenge=True)["details"]["drawer_box"], draw_drawer())
    where = (
        "above it, in the top padding"
        if edge < float(transform.derived_window[1])
        else "below it, on the photo"
    )
    assert f"close-up edited to {edge}: {close['outcome']} ·" in outputs["ocr-feedback"]
    assert f"The edge {edge} lies {where}." in outputs["ocr-feedback"]
    assert (
        f"Figure labels: Padded close-up: grey bands are padding | edited top {edge:g}"
        in outputs["ocr-feedback"]
    )


def test_a_top_edge_in_padding_has_no_location_and_the_restored_box_fails_the_digit_check():
    from jev_cookbook.labs.ocr_check import run

    close = run(challenge=True, top_edges={"close-up": 0.05})
    assert close["outcome"] == "Review plate location"
    assert close["details"]["mapped_pixels"] is None
    drawer = run(challenge=True, top_edges={"drawer": 0.05})
    assert drawer["outcome"] == "Review plate location"
    assert drawer["details"]["mapped_pixels"] is not None
    restored = run(challenge=True)
    assert restored["outcome"] == "Review OCR candidate"
    assert restored["details"]["matches"][0] >= 0.8 > restored["details"]["matches"][1]


def test_the_drawing_helpers_return_the_plate_and_its_padded_close_up():
    import matplotlib.pyplot as plt

    from jev_cookbook.labs.ocr_check import draw_drawer, edge_figure, plate_figure, run

    drawer = draw_drawer()
    plate = run(challenge=True)["details"]["drawer_box"]
    figure = plate_figure(drawer, plate)
    assert len(figure.axes) == 2
    plt.close(figure)
    edge = edge_figure(drawer, plate, 0.05)
    legend = [t.get_text() for t in edge.axes[0].get_legend().get_texts()]
    assert "edited top 0.05" in legend
    plt.close(edge)
