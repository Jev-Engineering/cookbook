# Keep a sailboat in one crop

Easy · Score · [All labs](README.md) · [Notebook](seam_shift/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/seam_shift.py)

A photo editor needs one square thumbnail of the boat with a yellow sail on the
left and a coral sail on the right. Its mast sits at column 320, exactly where
the first crop ends. What can a better ranking do if every crop cuts the boat
in half or misses it entirely?

```sh
python -m jev_cookbook.labs seam_shift --compare
```

## Read the trace

The first request scores three 320-pixel squares cut from a 960 × 320 scene.
They start at columns 0, 320 and 640. The second request adds two squares
starting at 160 and 480, centered on the seams. Each question includes its own
PNG and rates the match from 0 for no match through 1 for a fragment to 2 for
the whole boat.

Python picks the highest expected score, keeping the first crop on a tie.
Only then does it check the known hull span. In
[Pillow coordinates](https://pillow.readthedocs.io/en/stable/handbook/concepts.html#coordinate-system)
the hull runs from 256 up to but excluding 384. All crops cover the full height,
so keeping all 128 columns means keeping the entire boat.

| Run | Winning start | Expected score | Target width retained |
| --- | ---: | ---: | ---: |
| Fixed grid in both runs | 0 | 1.10 | 64 of 128 |
| Both grids by default | 160 | 1.90 | 128 of 128 |
| Both grids in the challenge | 480 | 1.97 | 0 of 128 |

The challenge changes just one scripted answer. A boat with the sail colors
reversed outranks the target. The correct crop is still available, which
isolates the ranking error. These are offline examples of the selection logic.
They tell us nothing about how often a model would confuse the boats.

## Try it

Call `run(offset_grid=False)` and `run(challenge=True, offset_grid=False)`.
With no new positions to score, both runs make one request and keep half the
boat. The [notebook](seam_shift/notebook.ipynb) toggles this in a control
cell.

[The Jev Switchback demo](https://jev-switchback.johnlindquist.here.now/)
inspired the two offset grids. This exercise isolates its initial tile scoring
step in a single row.
