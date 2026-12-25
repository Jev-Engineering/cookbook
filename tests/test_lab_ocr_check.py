"""Cases where a tempting OCR decision should wait for a second look."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import BoxAnswer, Provenance, ScriptedBackend
from jev_cookbook.labs.ocr_check import draw_drawer, dspy_round_trip, run
from tests import _style_assertions as _style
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


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def _edge(top):
    from jev_cookbook.labs.ocr_check import draw_drawer, edge_figure, run

    return edge_figure(draw_drawer(), run(challenge=True)["details"]["drawer_box"], top)


@pytest.mark.parametrize("top", [0.05, 0.325, 0.3])
def test_the_edge_figure_has_no_overlapping_or_cut_off_text_at_every_value(top):
    _style.assert_no_overlapping_text(_edge(top), skip_switched_off_axes=True)


@pytest.mark.parametrize("top", [0.05, 0.325, 0.3])
def test_the_edge_figure_names_both_lines_exactly_in_its_legend(top):
    figure = _edge(top)
    legend = [t.get_text() for t in figure.axes[0].get_legend().get_texts()]
    assert legend == [f"edited top {top:g}", "plate's own top edge"]
    assert figure.axes[0].get_title("left") == "Padded close-up: grey bands are padding"


def test_the_plate_figure_labels_its_padding_and_is_legible_at_every_value():
    from jev_cookbook.labs.ocr_check import draw_drawer, plate_figure, run

    drawer = draw_drawer()
    plate = run(challenge=True)["details"]["drawer_box"]
    figure = plate_figure(drawer, plate)
    _style.assert_no_overlapping_text(figure, skip_switched_off_axes=True)
    titles = [axis.get_title("left") for axis in figure.axes]
    assert titles[0] == "Full drawer, plate outlined"
    assert titles[1] == (
        "Padded close-up, 420 by 280 pixels.\nThe grey bands are padding, not part of the photo."
    )


# The plate's three digits, as 3 x 5 pictures (1 = dark stroke). The test reads the rendered plate
# pixel by pixel and matches each digit to these glyphs, so "318" is pinned to the picture itself.
GLYPHS = {
    "3": (0b111, 0b001, 0b111, 0b001, 0b111),
    "1": (0b010, 0b110, 0b010, 0b010, 0b111),
    "8": (0b111, 0b101, 0b111, 0b101, 0b111),
}
PLATE_DIGIT_X = (236, 296, 356)
DARK = (24, 51, 73)  # #183349, the stroke colour


def read_plate(image) -> str:
    text = ""
    for x in PLATE_DIGIT_X:
        mask = []
        for y in range(5):
            bits = 0
            for col in range(3):
                pixel = image.getpixel((x + 12 * col + 6, 162 + 12 * y + 6))[:3]
                if pixel == DARK:
                    bits |= 4 >> col
            mask.append(bits)
        matches = [digit for digit, glyph in GLYPHS.items() if tuple(mask) == glyph]
        assert len(matches) == 1, f"unreadable digit at x={x}: {mask}"
        text += matches[0]
    return text


def test_the_rendered_plate_reads_318_from_its_pixels():
    # The notebook says "Both views show the plate reading 318." This pins that to the picture.
    assert read_plate(draw_drawer()) == "318"
