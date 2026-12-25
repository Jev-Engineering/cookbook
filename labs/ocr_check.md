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

| Run | Proposed number | Whole image match | Crop match | Outcome |
| --- | --- | ---: | ---: | --- |
| Default | `318` | 0.97 | 0.99 | Accept OCR candidate |
| Challenge | `316` | 0.84 | 0.12 | Review OCR candidate |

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
