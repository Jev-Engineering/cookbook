# Find a connector by pooling neighboring cells

Advanced · [All labs](README.md) · [Notebook](probability_islands/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/probability_islands.py)

You can inspect one close-up of a parts tray. Find the amber connector
with a ring on the left and a solid diamond on the right. The most likely
single cell, A7, contains an amber connector with **two rings**. Where
should you spend the close-up?

```sh
python -m jev_cookbook.labs probability_islands --compare
```

Add `--trace` to see the crop boundaries and the probabilities. In a
notebook, call `scene()` to inspect the two candidate parts.

```python
from jev_cookbook.labs.probability_islands import scene

scene()
```

## Follow the bridge

The first call asks one `Choice` question over 28 labeled cells and
`NONE`. Both runs use the same generated image and scripted distribution.

| A7 | B2 | B3 | B4 | NONE | All remaining cells |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.40 | 0.24 | 0.11 | 0.22 | 0.03 | 0.00 |

Python keeps cells at or above a cutoff. Starting at any remaining cell,
it follows every edge or corner shared with another retained cell until it
has a complete connected region. It sums the original probabilities in
that region, then repeats with the unvisited cells. Even if both endpoints
come first in the answer, B3 connects them once the search reaches it.

| Run | Cutoff | Strongest region | Presence | Box confidence | Outcome |
| --- | ---: | --- | ---: | ---: | --- |
| Default | 0.10 | B2 + B3 + B4 = 0.57 | 0.96 | 0.95 | Mark the connector |
| Challenge | 0.12 | A7 = 0.40 | 0.05 | 0.95 | Withhold the location |

In the challenge B3 disappears, leaving B2 and B4 to compete separately
against A7. Skip the close-up if no region survives or the leading region’s
pooled mass fails to beat both the next region and `NONE`. The best individual
cell can lose to `NONE` while its whole region wins.

## Recover the tray coordinates

Python gives the strongest region 120 pixels of context on each side,
clipped to the tray. The second call sees the clean crop without labels.
`Noul` asks whether the whole connector is present. `Box` locates it.
Python requires both presence and a reported box confidence of at least
0.80. The challenge shows why the presence check matters.

The default crop starts at (40, 40) and measures 720 × 400 pixels.
The left edge of the box is 160/720 of the crop width, so its tray
coordinate is 40 + 160 = 200. Applying the same transform to every edge
gives `[200, 210, 600, 270]` in left, top, right, bottom order. The right
and bottom edges are exclusive.

## Try it

Change the challenge cutoff from `0.12` to `0.11`. The inclusive comparison
restores B3, so both runs should mark the same connector. These offline
answers illustrate the policy. A low cutoff could also join unrelated
objects, so evaluate it on labeled trays before relying on it.

## Sources

[Jev Engineering’s grid finder](https://github.com/Jev-Engineering/jev-grid-choice/blob/14fe3ace2c213f743fc8c8ce85ff0c9bad247148/src/jev_grid_choice/finder.py#L119-L212)
inspired the labeled search and clean close-up. This lab explores how a
single connecting cell affects a one-crop budget. [TypeSafe’s Box guide](https://docs.typesafe.ai/primitives/box)
explains the normalized edges and why to check presence separately.
