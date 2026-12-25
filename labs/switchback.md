# Find a seal across a seam in eight requests

Expert · [All labs](README.md) · [Notebook](switchback/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/switchback.py)

Find the gold ring containing three navy dots on a printer’s proof. Similar
rings have one or two dots. Some teal rings have the right dots. The target
straddles a tile boundary. You can inspect many small pictures but make at
most eight requests. When should you withhold the mark?

```sh
python -m jev_cookbook.labs switchback --compare
```

## Spend the eight requests

1. **Score two grids.** Take 280-pixel squares from the 840 × 560 sheet.
   The first grid starts at the left edge. The second starts 140 pixels
   farther right. Both use rows starting at 0, 140 and 280. The 9 and 6
   crops each get a `Score` question in their grid’s request. A seal 80
   pixels across fits in at least one crop even at a corner. Retain up to
   three expected scores of at least 1 on the 0–2 scale. Stop on a tie
   that would split the shortlist.
2. **Spend two votes on the same views.** Use `Choice` with a `NONE` exit.
   Reverse the order and assign new letters. A followed by C identifies
   the same crop here. Stop if the votes disagree on the source or either
   winner gets less than 0.70.
3. **Check the design, then locate it.** A third `Choice` asks which dot
   pattern appears in the winning view. Require 0.80 for three dots before
   asking `Box` for a rectangle. Require box confidence of at least 0.80.
   The crop starts at (140, 280). A local upper left corner of (100, 100)
   therefore maps to (240, 380).
4. **Test the proposed location twice.** Ask the same two `Noul` questions
   before and after covering the central half of the proposed rectangle.
   If no pixels change, stop before either check. Otherwise the design
   should disappear (at least 0.80 to at most 0.20), while
   the gold rim should survive (at least 0.80 both times).

| Run | Proposed pixels, right and bottom exclusive | Confidence | Design before → after | Rim before → after | Action |
| --- | --- | ---: | ---: | ---: | --- |
| Default | 240, 380, 320, 460 | 0.95 | 0.96 → 0.04 | 0.97 → 0.97 | Mark |
| Challenge | 140, 380, 220, 460 | 0.95 | 0.96 → 0.91 | 0.97 → 0.97 | Review |

The challenge is a **scripted control**. It moves the scripted seal's left
edge from 100 to 0, so the proposal lands on the neighbor's dot, and it raises one scripted "after" reading from 0.04 to 0.91. The first two requests, the two grids of scores, are the same in both cases. Later requests
depend on the model's answers, which a live run draws afresh, so the control changes no input
before the votes. Live answers come from the model for that run. The table shows what the
checks do with a changed proposal. It does not show how a model would box the
seal.

Use the [walkthrough](notebook.ipynb) to see both interventions, and the
[notebook](switchback/notebook.ipynb) for the final box check. The returned
`proposal` lets you inspect a failed box without publishing it as `box`.

Every stop returns the same keys. `box` is null for every stop. `tile`,
`proposal` and `readings` are null when the run stopped before that step: at
the shortlist, the votes, the design check or the box check. A stop after a
proposal, such as `No pixels changed`, has `proposal` but no `readings`. Read
the outcome first, then check the keys before you use a value.

## Live runs

Live runs need `images=True` and the Box model `jev-1.14.0`. Every tile, vote and check is an image, and `preview()` gives each one's sheet bounds before anything is sent. A different model stops the whole selection with zero requests. The crops after the score grids follow the model's answers, so a live run may send crops other than the preview's scripted path.

## Try it

Pass `ballots=("A", "A")` to `run`, or change `BALLOTS` in the
[notebook](switchback/notebook.ipynb). A voter that always picks the first view
will now cause a stop after four calls.
Look at the asset digests for A in the two votes with `--trace`.

A new ballot or cutoff is a new run. Live, it sends its requests again, and the
model's answers are new ones. Changing a cutoff does not rescore an earlier run.

The images, coordinates and edits are real. The judgments are scripted
offline, including the answers after each edit. The cutoffs illustrate one
policy. Consistent votes can still share a mistake, and a printed border
with a different shape would need a different control.

## Sources

John Lindquist’s [Switchback demonstration](https://jev-switchback.johnlindquist.here.now/)
and [solver](https://jev-switchback.johnlindquist.here.now/find-logo.mjs)
inspired the request budget, offset search, reordered choice and intervention.
This exercise uses an original printing proof, overlaps both axes and checks
a surviving rim. Compare the single-grid failure in [the sailboat lab](seam_shift.md)
and the shape control in [the diamond lab](mask_test.md).
