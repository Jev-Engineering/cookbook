# When the wrong symbol wins the mask test

Advanced · [All labs](README.md) · [Notebook](mask_test/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/mask_test.py)

Find a cyan diamond with a round hole measuring 18–20% of the cell width.
A square has the same hole. If filling it causes the biggest drop in the
match score, should you pick the square?

```sh
python -m jev_cookbook.labs mask_test --compare
```

## Change one feature

In a notebook, display the sheet and the two views of the square. Read the
cells from A through F in row order.

```python
from jev_cookbook.labs.mask_test import bounds, filled, scene

sheet = scene()
square = sheet.crop(bounds(4))
display(sheet, square, filled(square))
```

Python samples the rim color and fills the connected patch of background at
the center of each 320 × 320 cell. The outline should survive. If the fill
escapes the central region, Python discards it. An unchanged center also
disqualifies the solid diamond B, even if the readings disagree.

Both views use the same state and pair of `Noul` questions. Does the
entire symbol match, including the requested hole size? Ignoring the interior,
does the outer edge form a cyan diamond? Six cells and two views per cell
take 12 requests for 24 judgments in either run.

Python measures the width and height of the changed pixels. Both must be
18–20% of 320 pixels. A and F share the same outline, but their holes measure
61 × 61 and 31 × 31 pixels respectively. Even if both judgments favor F, its
small opening sends it to review. Inspect `details.opening_pixels` with
`--trace` to see the measurements.

## Compare the evidence

The challenge is a **scripted control**. It changes one scripted reading, the
first match reading for E. A live run sends the same twelve requests for both
cases, with the same images and questions, so the control changes no input.
Every live reading comes from the model for that run. The table shows what the
rule does with a changed reading. It does not show how a model would read E.

| Cell and run | Match before → after | Drop | Lower outline reading | Guarded score |
| --- | --- | ---: | ---: | ---: |
| Diamond A, both | 0.89 → 0.06 | 0.83 | 0.95 | 0.83 |
| Square E, default | 0.31 → 0.02 | 0.29 | 0.14 | 0.14 |
| Square E, challenge | 0.98 → 0.02 | 0.96 | 0.14 | 0.14 |

The largest drop picks A by default and E in the challenge. Python instead
ranks each cell by the smaller of its match drop and its lower outline
reading. A leads F by 0.26 in both runs. A lead below 0.10 triggers review.

The center must change by the required size. The match must start at 0.80
or higher and end at 0.20 or lower, and both outline readings must reach
0.80 and differ by at most 0.10. Otherwise the result goes to review. In
[the missing-target test](../tests/test_lab_mask_test.py), E wins against
five weak alternatives and still fails the outline check.

## Live runs

Live runs need `images=True`: each tile is an image, sent as drawn and then with its hole filled. `preview()` lists each tile's sheet bounds before anything is sent.

## Try it

Change A's second outline reading from `0.95` to `0.82` in `readings`.
A still leads, but the outline now shifts by 0.14, and the lead falls from 0.26 to 0.25.
`leader_checks.stable` turns false, so both runs send the puzzle to review. The
[notebook](mask_test/notebook.ipynb) makes this edit from a copy of the trace's readings.

That edit rescores readings you already have. It sends nothing. A new run that changes a cutoff sends the requests again, and the model's readings for
that run are new ones. A reader cannot change a live reading.

These offline readings and cutoffs illustrate a policy for aligned, flat-color
drawings. Both questions can share a mistake. A real photo would need its own
masking method and evaluation on held-out targets and lookalikes.

## Sources

[Jev Switchback](https://jev-switchback.johnlindquist.here.now/) shows why
hiding a symbol can lower the reading even after a search goes wrong.
[Pillow's flood-fill documentation](https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html#PIL.ImageDraw.floodfill)
informed the selective edit that keeps the outer edge visible.
