# Verify a drawer number with two views

Intermediate · [All labs](README.md) · [Notebook](ocr_check/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/ocr_check.py)

A parts picker has a drawer photo and a number proposed by optical character
recognition (OCR). The yellow plate reads `318`. Would a bad reading of the
last digit survive a second look?

```sh
python -m jev_cookbook.labs ocr_check --compare
```

## Follow the plate

In a notebook, `from jev_cookbook.labs.ocr_check import draw_drawer` followed
by `draw_drawer()` displays the original image.

Each view gets a `Box` for the plate and two `Noul` questions. Is the whole
plate visible? Does the proposed number match every digit? A box can exist
even when the plate is absent. Python requires a visibility probability of
at least 0.80 before using either view's coordinates.

In the first view, the plate occupies 280 × 96 pixels. Python adds a quarter
of its width and height on each side, cuts a 420 × 144 crop and pads it to
420 × 280. A coordinate halfway down this image includes the top padding.
`ImageTransform.crop(...).then(padding)` lets Python undo both steps and
compare the two boxes on the original drawer.

Both runs make two calls. The second box maps to pixel bounds
`[181, 143, 459, 241]` in left, top, right, bottom order. The intersection
area divided by the union area is about 0.97, above this exercise's 0.75
cutoff. A box extending into padding or insufficient overlap sends the
location to review. Both digit checks must then reach 0.80.

Three more rules gate the location. Each plate box needs a reported confidence of
at least 0.80. A missing confidence is not read as certainty, so a box with no
confidence, or a confidence of 0 or 0.79, goes to review as a location. A
plate box may also cover at most half the photo, because a box covering the whole
photo is a box around everything, not the plate. The mapped box must be at least
156 pixels wide and 60 pixels tall, the span of the three digits and their five
rows in this photo, so a box that cannot hold the whole number goes to review.
All three go to `Review plate location`. The confidences and both boxes are in the
trace (`--trace`), not in `details`, so the scripted details stay as they are:
`details.drawer_box` is the full-photo box. `details.mapped_pixels` is null when no
box was mapped: a confidence or share rule, a second view that is not clearly visible, or a box
that runs into padding. A box that is too
small, or that overlaps too little, is still listed there: a 155 by 96 pixel plate
lists `[180, 144, 335, 240]` with overlap 1.0, and an overlap of 0.47 lists
`[180, 120, 460, 200]`. Check `overlap` and the size of the listed box together.

| Run | Proposed number | Whole image match | Crop match | Outcome |
| --- | --- | ---: | ---: | --- |
| Default | `318` | 0.97 | 0.99 | Accept OCR candidate |
| Challenge | `316` | 0.84 | 0.12 | Review OCR candidate |

## Live runs

Live runs need `images=True` and the Box model `jev-1.14.0`. The photo and the
close-up are images, and `preview()` lists each with its size before anything is
sent. The challenge changes the proposed number, so its live request differs from
the default's. The close-up is cut from the model's plate box, so a live run may send a
close-up other than the preview's scripted one.

## Try it

With DSPy 3.5 installed, pass the first rectangle through its real
`BoundingBox` type offline.

```python
from jev_cookbook.labs.ocr_check import dspy_round_trip, run

edges = run()["details"]["drawer_box"]
assert dspy_round_trip(edges) == edges
```

Set `edges["right"] = edges["left"]` before the assertion and run it again.
DSPy rejects the zero-width rectangle. Provider confidence stays separate
from these four normalized edges.

The main lab needs no DSPy installation. It draws the drawer in memory and
uses scripted answers offline. The two views share pixels and can share
mistakes. The probabilities and cutoffs illustrate a policy for this drawing.

## Sources

[TypeSafe's OCR walkthrough](https://docs.typesafe.ai/cookbooks/ocr_confidence_bounding_boxes)
inspired the two checks on one proposed value. The
[DSPy BoundingBox guide](https://dspy.ai/current/api/primitives/BoundingBox/#jev-requirements-and-limits)
explains presence checks and the coordinate convention used here.
