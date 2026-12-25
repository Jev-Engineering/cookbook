# Find the right key in a contact-sheet tournament

Advanced · [All labs](README.md) · [Notebook](contact_tournament/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/contact_tournament.py)

Find a key with a round handle and two downward teeth. The longer tooth must
be at the tip. On a board full of similar icons, swapping two tooth lengths
is enough to send the wrong key to the final.

```sh
python -m jev_cookbook.labs contact_tournament --compare
```

## Follow one key across two sheets

Python draws twelve keys, then finds them again from the pixels. It groups
foreground pixels that share an edge and assigns each group a stable ID in
reading order. This works on a solid background with separated silhouettes.
A bridge of pixels between keys would merge them into one candidate.

Each qualifying sheet magnifies four candidates. A `Choice` picks a letter
or `NONE`. Python stops for review if the top two probabilities differ by
less than 0.15. Otherwise, up to one key per sheet advances. In a notebook,
inspect the second sheet and compare C with D.

```python
from jev_cookbook.labs.contact_tournament import gallery

gallery()
```

| Stage | Default | Scripted control |
| --- | --- | --- |
| First sheet | C advances key 3 with a square handle | Same |
| Second sheet | D advances key 8 | C advances key 7 with reversed tooth lengths |
| Third sheet | `NONE` | `NONE` |
| Final sheet | B selects key 8 | B selects key 7 |
| Isolated crop | `Noul` gives 0.96 | `Noul` gives 0.09 |
| Outcome | `Located key 8` | `Review key 7` |

The control changes one scripted vote, the second heat's weights (C 0.7, not
0.3). When they are sent, the first three sheets are the same in both cases. Only the final
sheet's content depends on the model's answers, which are drawn afresh each run, so the
control changes no input before the final sheet. The table
shows what the selection rule does with a changed vote. It does not show how a
model would vote.

Both runs take five calls. Check `state.slots` in the trace to see why B
means a different key in each final. Python crops that key from the original
board and requires a match probability of at least 0.85 to release its bounds.
The default returns `[338, 135, 387, 164]` in pixels, with right and bottom
edges excluded. The challenge returns `null`. Verification can reject key 7,
but key 8 was already eliminated.

## Live runs

Live runs need `images=True`: each sheet and the isolated key are images. `preview()` lists each cell with its board box before anything is sent. Both cases send the same first three sheets. The final sheet follows the model's answers, so a
live run may send a different final sheet than the preview's, which shows the scripted path.

## Try it

Raise `MIN_LEAD` to 0.25. In the scripted default, the first sheet splits
0.61 versus 0.39, so the run stops after a single call. This avoids advancing
the square handle at the cost of sending the whole puzzle to review.

A new cutoff is a new run. Live, it sends the requests again, and the model's
answers may differ from the last run's. This exercise does not rescore answers
you already have under another cutoff.

The answers are scripted offline, including the verifier's response for
each ID. The cutoffs illustrate a policy and have no measured accuracy.

## Sources

[Jev Engineering's contact tournament](https://github.com/Jev-Engineering/jev-contact-tournament)
inspired the labeled sheets and final check.
[TypeSafe's Choice guide](https://docs.typesafe.ai/primitives/choice)
explains the option probabilities and the role of a no-match option.
For a search that starts with overlapping tiles, see
[Recipe 83](../recipes/83-hierarchical-visual-search/README.md).
