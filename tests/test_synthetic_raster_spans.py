"""#537: row-span rasterising, canvas-clipped rows and shared bound checks in synthetic_images.

The pixel expectations here come from the definition of each shape (a pixel is inside when its
centre is), written out per pixel in this file, not read back from the rasterisers. The GOLDEN
pins in test_synthetic_images.py are the regression check that no example scene changed.
"""

from __future__ import annotations

import pytest
from PIL import ImageChops

from jev_cookbook import synthetic_images as si

DIRECTIONS = ("up", "down", "left", "right")


def _up_pixels(w: int, h: int) -> set[tuple[int, int]]:
    """Pixels of an up triangle in a w x h box: row r is centred and (w * (2r + 1)) // (2h) wide
    about the middle, by the centre test written per pixel."""
    inside = set()
    for r in range(h):
        m = (w * (2 * r + 1)) // (2 * h)
        for x in range(w):
            if abs(2 * x + 1 - w) <= m:
                inside.add((x, r))
    return inside


def reference(w: int, h: int, direction: str) -> set[tuple[int, int]]:
    """Each direction from the up triangle, by turning it: the definition the module documents."""
    if direction == "up":
        return _up_pixels(w, h)
    if direction == "down":
        return {(x, h - 1 - r) for x, r in _up_pixels(w, h)}
    turned = _up_pixels(h, w)  # width h, height w: its row r is column r of the left triangle
    if direction == "left":
        return {(r, y) for y, r in turned}
    return {(w - 1 - r, y) for y, r in turned}


def pixels(spans) -> set[tuple[int, int]]:
    return {(x, y) for y, first, last in spans for x in range(first, last + 1)}


SIZES = [(w, h) for w in (1, 2, 3, 4, 5, 7, 8, 13, 31, 64) for h in (1, 2, 3, 5, 6, 9, 16, 33)]


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize(("w", "h"), SIZES)
def test_every_direction_paints_its_defined_pixels_with_one_span_per_row(direction, w, h):
    spans = list(si._triangle_spans(w, h, direction))
    assert pixels(spans) == reference(w, h, direction)
    rows = [row for row, _, _ in spans]
    assert len(rows) == len(set(rows))  # at most one span per row, so at most h spans
    assert all(0 <= first <= last < w and 0 <= row < h for row, first, last in spans)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_clipped_rows_keep_the_shape_geometry(direction):
    w, h = 23, 17
    whole = reference(w, h, direction)
    for start in range(h + 1):
        for stop in range(start, h + 1):
            got = pixels(si._triangle_spans(w, h, direction, range(start, stop)))
            assert got == {(x, y) for x, y in whole if start <= y < stop}


def test_clipped_ellipse_rows_keep_the_shape_geometry():
    w, h = 19, 14
    whole = pixels(si._ellipse_spans(w, h))
    for start in range(h + 1):
        for stop in range(start, h + 1):
            got = pixels(si._ellipse_spans(w, h, range(start, stop)))
            assert got == {(x, y) for x, y in whole if start <= y < stop}


def test_a_direct_call_with_an_unknown_direction_is_refused():
    with pytest.raises(ValueError, match="direction must be"):
        list(si._triangle_spans(10, 10, "sideways"))


def _count_fills(monkeypatch, canvas):
    calls = []
    original = canvas._fill

    def counting(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(canvas, "_fill", counting)
    return calls


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_raster_work_is_bounded_by_the_rows_on_the_canvas(monkeypatch, direction):
    # A 1568 x 1568 triangle with 400 rows on the canvas paints at most 400 spans; main painted a
    # left/right one pixel by pixel (about 1.2 million fills) and walked every off-canvas row.
    canvas = si.Canvas(640, 400)
    calls = _count_fills(monkeypatch, canvas)
    drawn = canvas.triangle(-400, -600, 1568, 1568, "ink", direction=direction)
    assert drawn.pixels is not None
    assert 0 < len(calls) <= 400
    assert all(-600 + 0 <= args[1] and args[3] <= 400 for args in calls)


def test_an_outlined_ellipse_paints_at_most_two_spans_per_canvas_row(monkeypatch):
    canvas = si.Canvas(640, 400)
    calls = _count_fills(monkeypatch, canvas)
    canvas.ellipse(-300, -1000, 1568, 1568, "teal", outline="ink", outline_width=4)
    assert 0 < len(calls) <= 2 * 400


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_a_shape_wholly_below_or_above_the_canvas_walks_no_row(monkeypatch, direction):
    for y in (8192, 400, -1568):
        canvas = si.Canvas(640, 400)
        calls = _count_fills(monkeypatch, canvas)
        with pytest.raises(ValueError, match="lies entirely outside"):
            canvas.triangle(0, y, 1568, 1568, "ink", direction=direction)
        assert calls == []


@pytest.mark.parametrize(
    ("draw", "extra"),
    [("triangle", {"direction": d}) for d in DIRECTIONS]
    + [("ellipse", {}), ("ellipse", {"outline": "ink", "outline_width": 3})],
)
@pytest.mark.parametrize(("x", "y"), [(-250, -130), (500, 300), (-40, 250), (380, -170)])
def test_a_clipped_shape_is_the_crop_of_the_same_shape_drawn_whole(draw, extra, x, y):
    # On a canvas large enough to hold all of it, the shape is drawn unclipped; the clipped one
    # must be exactly the corresponding window of that image.
    w, h, pad_x, pad_y = 397, 263, 300, 200
    big = si.Canvas(1240, 800)
    getattr(big, draw)(x + pad_x, y + pad_y, w, h, "teal", **extra)
    small = si.Canvas(640, 400)
    getattr(small, draw)(x, y, w, h, "teal", **extra)
    window = big.image.crop((pad_x, pad_y, pad_x + 640, pad_y + 400))
    assert ImageChops.difference(window, small.image).getbbox() is None


@pytest.mark.parametrize(
    ("call", "message", "field", "value", "limit"),
    [
        (
            lambda c: c.ellipse(8193, 0, 10, 10, "ink"),
            "x is 8193; a shape corner must be from -8192 to 8192 pixels",
            "x",
            8193,
            8192,
        ),
        (
            lambda c: c.triangle(0, 0, 1569, 10, "ink"),
            "w is 1569; a shape side must be from 1 to 1568 pixels",
            "w",
            1569,
            1568,
        ),
        (
            lambda c: c.line(0, 0, 8193, 0, "ink"),
            "x1 is 8193; a line coordinate must be from -8192 to 8192 pixels",
            "x1",
            8193,
            8192,
        ),
        (
            lambda c: c.line(0, 0, 10, 0, "ink", 1569),
            "width must be at most 1568 pixels",
            "width",
            1569,
            1568,
        ),
    ],
)
def test_the_shared_checks_keep_each_primitive_message(call, message, field, value, limit):
    with pytest.raises(ValueError) as caught:
        call(si.Canvas(280, 280))
    assert str(caught.value) == message
    assert (caught.value.field, caught.value.value, caught.value.limit) == (field, value, limit)


@pytest.mark.parametrize(
    ("draw", "drawer", "field", "value", "derived"),
    [
        (lambda c: c.schematic_symbol(10, -1000, 100, 2200, "valve"), "valve", "h", 2200, 1650),
        (lambda c: c.error_banner(10, 10, 3000, 2000, "HI"), "error_banner", "h", 2000, 1988),
        (lambda c: c.error_banner(8190, 10, 300, 40, "HI"), "error_banner", "x", 8190, 8200),
        (lambda c: c.stamp(10, 10, 1600, 40, "HI"), "stamp", "w", 1600, 1600),
        (
            lambda c: c.labelled_object(10, 10, 50, 1600, "ink", name="p", shape="triangle-left"),
            "labelled_object",
            "h",
            1600,
            1600,
        ),
        (
            lambda c: c.wordmark(10, 10, 3000, 1600, text="HI", emblem="disc"),
            "wordmark",
            "h",
            1600,
            1600,
        ),
        (
            lambda c: c.wordmark(10, 10, 3000, 1600, text="HI", emblem="ring"),
            "wordmark",
            "h",
            1600,
            1600,
        ),
        (
            lambda c: c.wordmark(10, 10, 3000, 1600, text="HI", emblem="triangle"),
            "wordmark",
            "h",
            1600,
            1600,
        ),
    ],
)
def test_a_composite_bound_error_names_the_callers_argument_and_draws_nothing(
    draw, drawer, field, value, derived
):
    canvas = si.Canvas(640, 400)
    before, state = canvas.image.tobytes(), canvas.rng._state
    with pytest.raises(ValueError) as caught:
        draw(canvas)
    error = caught.value
    assert (error.drawer, error.field, error.value) == (drawer, field, value)
    assert error.arguments[field] == value and set(error.arguments) == {"x", "y", "w", "h"}
    assert error.derived_value == derived
    assert error.limit == (8192 if field in ("x", "y") else 1568)
    assert str(error).startswith(f"{drawer}: {field} is {value} (box x=")
    assert canvas.image.tobytes() == before
    assert canvas.objects == {} and canvas.rng._state == state


def test_a_derived_corner_reports_the_whole_caller_box():
    # The valve's right triangle starts at x + w // 2 - w // 4, so its corner depends on w too.
    with pytest.raises(ValueError) as caught:
        si.Canvas(280, 280).schematic_symbol(0, 0, 40000, 80, "valve")
    assert str(caught.value) == (
        "valve: x is 0 (box x=0, y=0, w=40000, h=80), which makes its shape's corner x 10000; "
        "a shape corner must be from -8192 to 8192 pixels"
    )


@pytest.mark.parametrize(
    ("x", "y", "w"),
    [(600, 10, 100), (-150, 10, 100), (620, 10, 200), (-1000, 10, 900)],
)
def test_a_valve_with_any_invisible_part_draws_nothing(x, y, w):
    # main drew the lead and the right triangle, then refused the left triangle (or a lead).
    canvas = si.Canvas(640, 400)
    before = canvas.image.tobytes()
    with pytest.raises(ValueError, match="lies entirely outside"):
        canvas.schematic_symbol(x, y, w, 80, "valve", name="v")
    assert canvas.image.tobytes() == before and canvas.objects == {}


def test_a_clipped_valve_is_still_its_four_parts_drawn_in_order():
    # x=560, w=100: cx=610, half=25, cy=50, tall=60, top=20; the far lead runs off the canvas.
    canvas = si.Canvas(640, 400)
    drawn = canvas.schematic_symbol(560, 10, 100, 80, "valve", name="v")
    by_hand = si.Canvas(640, 400)
    parts = [
        by_hand.line(560, 50, 585, 50, "ink", 2),
        by_hand.triangle(585, 20, 25, 60, "ink", direction="right"),
        by_hand.triangle(610, 20, 25, 60, "ink", direction="left"),
        by_hand.line(635, 50, 659, 50, "ink", 2),
    ]
    assert canvas.image.tobytes() == by_hand.image.tobytes()
    assert [part.pixels for part in drawn.parts] == [part.pixels for part in parts]
    assert drawn.pixels == (560, 21, 640, 79)  # the triangles' first and last rows are empty


@pytest.mark.parametrize("scale", ["2", 2.0, None, True, 0, 33])
def test_an_error_banner_checks_its_scale_before_using_it(scale):
    canvas = si.Canvas(640, 400)
    before = canvas.image.tobytes()
    with pytest.raises(ValueError, match="scale must be an integer from 1 to 32"):
        canvas.error_banner(10, 10, 400, 40, "HI", scale=scale, name="b")
    assert canvas.image.tobytes() == before and canvas.objects == {}
