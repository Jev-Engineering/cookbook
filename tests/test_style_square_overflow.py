"""Square confusion matrices retain whole labels and titles inside their owned figure.

Labels: #495. Titles are wrapped above the square matrix and checked on the saved canvas: #683.

These are Agg-rendered synthetic cases, not notebook freshness or model-quality evidence.
The no-growth control proves that the same boundary assertion detects the original defect.
"""

from __future__ import annotations

import io
import warnings

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
from PIL import Image

from jev_cookbook import style

from .test_style_rendering import (
    assert_no_overlapping_text,
    assert_ticks_faithful,
    full_canvas_png,
    tick_texts,
)

LONG_LABELS = [f"pre_{'x' * 60}_{i}" for i in range(2)]
SHORT_LABELS = ["a", "b"]
COUNTS = np.array([[7, 2], [1, 8]])
INITIAL_SIDE = 4.3


def _square(rows, cols, *, normalize=False):
    return style.plot_confusion_matrix(
        COUNTS,
        row_labels=rows,
        col_labels=cols,
        row_axis_title="Gold content",
        col_axis_title="Final action",
        normalize=normalize,
        title="Synthetic square matrix",
    )


def _assert_readable(fig, rows, cols):
    FigureCanvasAgg(fig)
    assert_no_overlapping_text(fig)
    ax = fig.axes[0]
    assert_ticks_faithful(tick_texts(ax.yaxis), rows, exact=True)
    assert_ticks_faithful(tick_texts(ax.xaxis), cols, exact=True)
    assert (ax.get_ylabel(), ax.get_xlabel()) == ("Gold content", "Final action")
    dimensions = np.asarray(fig.get_size_inches())
    assert np.all(np.isfinite(dimensions))
    # A finite fixture needs enough space for its labels, not an unbounded page.
    assert np.all((dimensions >= INITIAL_SIDE) & (dimensions < 32))


@pytest.mark.parametrize("normalize", [False, True], ids=["counts", "fractions"])
@pytest.mark.parametrize(
    ("rows", "cols", "growing_axis"),
    [(LONG_LABELS, SHORT_LABELS, 0), (SHORT_LABELS, LONG_LABELS, 1)],
    ids=["whole-row-labels", "whole-column-labels"],
)
def test_square_whole_labels_fit_without_layout_warnings(rows, cols, growing_axis, normalize):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = _square(rows, cols, normalize=normalize)
        _assert_readable(fig, rows, cols)
    assert fig.get_size_inches()[growing_axis] > INITIAL_SIDE


def test_square_shared_vocabulary_fits_with_whole_labels_on_both_axes():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = style.plot_confusion_matrix(COUNTS, LONG_LABELS)
        FigureCanvasAgg(fig)
        assert_no_overlapping_text(fig)
    ax = fig.axes[0]
    assert_ticks_faithful(tick_texts(ax.xaxis), LONG_LABELS, exact=True)
    assert_ticks_faithful(tick_texts(ax.yaxis), LONG_LABELS, exact=True)
    assert np.all(np.isfinite(fig.get_size_inches()))
    assert np.all(fig.get_size_inches() > INITIAL_SIDE)
    assert np.all(fig.get_size_inches() < 32)


@pytest.mark.parametrize(
    ("rows", "cols"),
    [(LONG_LABELS, SHORT_LABELS), (SHORT_LABELS, LONG_LABELS)],
    ids=["whole-row-labels", "whole-column-labels"],
)
def test_disabling_growth_reddens_the_square_boundary_assertion(monkeypatch, rows, cols):
    monkeypatch.setattr(style, "_grow_to_fit_text", lambda *args: None)
    fig = _square(rows, cols)
    assert fig.get_size_inches() == pytest.approx([INITIAL_SIDE, INITIAL_SIDE])
    # Only this deliberately defective control may draw a collapsed intermediate layout.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="constrained_layout not applied", category=UserWarning
        )
        with pytest.raises(AssertionError, match="cut off by the figure edge"):
            assert_no_overlapping_text(fig)


def test_supplied_axes_retain_their_figure_size_and_owner(monkeypatch):
    fig = Figure(figsize=(18, 18), layout="constrained")
    ax = fig.subplots()
    original_size = fig.get_size_inches().copy()

    def unexpected_growth(*_args):
        pytest.fail("a caller-owned figure must not enter automatic growth")

    monkeypatch.setattr(style, "_grow_to_fit_text", unexpected_growth)
    returned = style.plot_confusion_matrix(
        COUNTS, row_labels=LONG_LABELS, col_labels=SHORT_LABELS, ax=ax
    )
    assert returned is fig
    assert returned.axes == [ax]
    assert fig.get_size_inches() == pytest.approx(original_size)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_no_overlapping_text(fig)
    assert_ticks_faithful(tick_texts(ax.yaxis), LONG_LABELS, exact=True)
    assert_ticks_faithful(tick_texts(ax.xaxis), SHORT_LABELS, exact=True)


@pytest.mark.parametrize("normalize", [False, True], ids=["counts", "fractions"])
def test_short_square_keeps_its_size_and_png_when_growth_is_unneeded(monkeypatch, normalize):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = _square(SHORT_LABELS, SHORT_LABELS, normalize=normalize)
        actual_png = full_canvas_png(actual)
        with monkeypatch.context() as control:
            control.setattr(style, "_grow_to_fit_text", lambda *args: None)
            control.setattr(style, "_wrap_square_title", lambda *args: False)
            unchanged = _square(SHORT_LABELS, SHORT_LABELS, normalize=normalize)
            unchanged_png = full_canvas_png(unchanged)
    assert actual.get_size_inches() == pytest.approx([INITIAL_SIDE, INITIAL_SIDE])
    assert actual.get_size_inches() == pytest.approx(unchanged.get_size_inches())
    assert actual_png == unchanged_png
    _assert_readable(actual, SHORT_LABELS, SHORT_LABELS)


LONG_TITLE = (
    "Confusion matrix on the validation split for the synthetic refund intent detector "
    "(pipeline check, not a Jev result)"
)


def _left_title(fig):
    ax = fig.axes[0]
    for child in ax.get_children():
        if child is ax.title:
            continue
        if isinstance(child, Text) and child.get_text() == ax.get_title(loc="left"):
            return child
    raise AssertionError("no left title")


def _saved_rgb(fig):
    """The whole canvas as saved to PNG (no tight crop), as an RGB array."""
    return np.asarray(Image.open(io.BytesIO(full_canvas_png(fig))).convert("RGB"))


def _assert_title_not_clipped(fig, title):
    """The saved figure shows the whole title, wrapped only between words, above the matrix."""
    rgb = _saved_rgb(fig)
    # The saved canvas is the whole figure (PNG sizes are whole pixels, so allow rounding).
    width_px, height_px = fig.get_size_inches() * fig.dpi
    assert abs(rgb.shape[0] - height_px) <= 1 and abs(rgb.shape[1] - width_px) <= 1
    width_px, height_px = rgb.shape[1], rgb.shape[0]
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    heading = _left_title(fig)
    lines = heading.get_text().split("\n")
    # Nothing truncated or split: the lines hold exactly the title's words, in order.
    assert [word for line in lines for word in line.split()] == title.split()
    box = heading.get_window_extent(renderer)
    assert 0 <= box.x0 and box.x1 <= width_px and 0 <= box.y0 and box.y1 <= height_px, (
        f"title {box.extents} is cut off by the saved {width_px}x{height_px} canvas"
    )
    matrix = fig.axes[0].get_window_extent(renderer)
    assert box.y0 >= matrix.y1, "the title must sit above the matrix, not over it"
    # A clipped title leaves its ink on the canvas edge; a fitted one leaves only paper.
    paper = np.array([int(style.PAPER[i : i + 2], 16) for i in (1, 3, 5)])
    for edge in (rgb[:, -1], rgb[0, :]):
        assert np.all(np.abs(edge.astype(int) - paper) <= 2), "ink on the saved canvas edge"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_no_overlapping_text(fig)
    return lines, matrix


def _matrix_px(fig):
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    return fig.axes[0].get_window_extent(fig.canvas.get_renderer())


@pytest.mark.parametrize("normalize", [False, True], ids=["counts", "fractions"])
def test_a_long_square_title_wraps_above_a_square_matrix_and_is_not_clipped(normalize):
    """#683: wrap at word boundaries, reserve the top margin, never shrink the matrix."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = style.plot_confusion_matrix(
            COUNTS, SHORT_LABELS, normalize=normalize, title=LONG_TITLE
        )
        short = style.plot_confusion_matrix(
            COUNTS, SHORT_LABELS, normalize=normalize, title="Synthetic square matrix"
        )
    lines, matrix = _assert_title_not_clipped(fig, LONG_TITLE)
    assert len(lines) > 1
    # The axes stay square, and the matrix is at least as large as under a one-line title.
    assert matrix.width == pytest.approx(matrix.height, abs=1.0)
    reference = _matrix_px(short)
    assert matrix.width >= reference.width - 0.5
    # Room for the extra lines comes from a taller figure, not a wider one.
    assert fig.get_size_inches()[0] == pytest.approx(INITIAL_SIDE)
    assert fig.get_size_inches()[1] > INITIAL_SIDE


def test_a_square_title_word_too_long_to_wrap_widens_the_figure_instead_of_splitting():
    title = "Short " + "W" * 90 + " tail"
    fig = style.plot_confusion_matrix(COUNTS, SHORT_LABELS, title=title)
    lines, matrix = _assert_title_not_clipped(fig, title)
    assert "W" * 90 in lines
    assert matrix.width == pytest.approx(matrix.height, abs=1.0)
    assert fig.get_size_inches()[0] > INITIAL_SIDE


@pytest.mark.parametrize(
    "title",
    [
        "\n".join(["example"] * 18),
        "\n".join(["line"] * 35),
        " ".join(["prediction"] * 110),
    ],
    ids=["fits-by-squeezing-matrix", "explicit-line-breaks", "many-wrapped-words"],
)
def test_a_square_title_too_tall_for_the_canvas_grows_the_figure_taller(title):
    """Keep the title inside the saved figure and leave room for all four counts (#683)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = style.plot_confusion_matrix(COUNTS, SHORT_LABELS, title=title)
        short = style.plot_confusion_matrix(COUNTS, SHORT_LABELS, title="Synthetic square matrix")
        lines, matrix = _assert_title_not_clipped(fig, title)
        reference = _matrix_px(short)
    if "\n" in title:
        assert lines == title.split("\n")
    assert matrix.width == pytest.approx(matrix.height, abs=1.0)
    assert matrix.width >= reference.width - 0.5
    assert fig.get_size_inches()[0] == pytest.approx(INITIAL_SIDE)
    assert fig.get_size_inches()[1] > INITIAL_SIDE


@pytest.mark.parametrize("length", [43, 45, 46])
@pytest.mark.parametrize("line_count", [2, 18])
def test_extra_title_lines_preserve_space_for_whole_column_labels(length, line_count):
    def draw(title):
        return style.plot_confusion_matrix(
            [[11, 22], [33, 44]],
            row_labels=SHORT_LABELS,
            col_labels=["x" * length + suffix for suffix in ("1", "2")],
            title=title,
        )

    _, reference = _assert_title_not_clipped(draw("line"), "line")
    title = "\n".join(["line"] * line_count)
    lines, matrix = _assert_title_not_clipped(draw(title), title)
    assert lines == title.split("\n")
    assert matrix.width >= reference.width - 0.5


@pytest.mark.parametrize("axis", ["rows", "columns", "both"])
def test_whole_ticks_leave_space_for_counts_even_when_the_ticks_alone_fit(axis):
    labels = ["x" * 52 + suffix for suffix in ("1", "2", "3")]
    short = ["a", "b", "c"]
    fig = style.plot_confusion_matrix(
        np.full((3, 3), 1234),
        row_labels=short if axis == "columns" else labels,
        col_labels=short if axis == "rows" else labels,
        title="line\nline",
    )
    _assert_title_not_clipped(fig, "line\nline")


def test_an_overwide_first_word_cannot_shrink_the_multiline_reference():
    title = "\n".join(["x" * 90] + ["line"] * 15)
    fig = style.plot_confusion_matrix(COUNTS, SHORT_LABELS, title=title)
    short = style.plot_confusion_matrix(COUNTS, SHORT_LABELS, title="Synthetic square matrix")
    lines, matrix = _assert_title_not_clipped(fig, title)
    assert lines == title.split("\n")
    assert matrix.width >= _matrix_px(short).width - 0.5
    assert fig.get_size_inches()[0] > INITIAL_SIDE


def test_a_square_title_that_fits_stays_on_one_line_and_keeps_the_figure():
    title = "A title that fits inside the figure"
    fig = style.plot_confusion_matrix(COUNTS, SHORT_LABELS, title=title)
    lines, _ = _assert_title_not_clipped(fig, title)
    assert lines == [title]
    assert fig.get_size_inches() == pytest.approx([INITIAL_SIDE, INITIAL_SIDE])


@pytest.mark.filterwarnings("ignore:constrained_layout not applied:UserWarning")
def test_disabling_the_wrap_reddens_the_saved_title_clip_check(monkeypatch):
    """Control: the same check catches the pre-#683 square figure, whose title ran off."""
    monkeypatch.setattr(style, "_wrap_square_title", lambda *args: False)
    fig = style.plot_confusion_matrix(COUNTS, SHORT_LABELS, title=LONG_TITLE)
    assert fig.get_size_inches() == pytest.approx([INITIAL_SIDE, INITIAL_SIDE])
    with pytest.raises(AssertionError, match="cut off"):
        _assert_title_not_clipped(fig, LONG_TITLE)


@pytest.mark.parametrize("columns, lines", [(3, 18), (2, 35)])
def test_explicit_lines_keep_the_matrix_readable_without_excess_height(columns, lines):
    def draw(title):
        return style.plot_confusion_matrix(
            np.ones((2, columns)),
            row_labels=SHORT_LABELS,
            col_labels=list("abc")[:columns],
            title=title,
        )

    short = draw("line")
    reference = _matrix_px(short)
    title = "\n".join(["line"] * lines)
    fig = draw(title)
    actual, matrix = _assert_title_not_clipped(fig, title)
    assert actual == title.split("\n")
    assert matrix.height >= reference.height - 0.5
    # Allow for layout margins, but never reserve the extra lines twice.
    height = _left_title(fig).get_window_extent(fig.canvas.get_renderer()).height
    assert fig.bbox.height - short.bbox.height <= 1.5 * height


def test_a_rectangular_table_still_grows_for_its_title():
    title = "T" * 150
    rect = style.plot_confusion_matrix(
        np.ones((2, 3)), row_labels=SHORT_LABELS, col_labels=list("abc"), title=title
    )
    assert rect.get_size_inches()[0] > INITIAL_SIDE
