# Map 311 reports without losing repeats

Intermediate · [All labs](README.md) · [Notebook](complaint_map/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/complaint_map.py)

Five reports arrive from a fictional park. Two benches have chipped paint,
one climbing frame is fenced off, one tennis court is closed, and someone
asks staff to check the park. Which part of the park has the highest mean
impact per rated report?

```sh
python -m jev_cookbook.labs complaint_map --compare
```

## Follow one text across the map

Python divides a 200 metre square into four cells. Coordinates start at the
southwest corner. The two bench reports at `(25, 160)` and `(80, 70)` have
identical wording, so they share one judgment across two cells. Only the text
goes into the request. Including location in the question would require a
different grouping key.

`Noul` asks whether the text explains the effect on use. Python counts a
report as rated only when yes outweighs no. That leaves the vague request in
the southwest report count but out of its mean. `Score` assigns weights to
levels 0 (fully usable), 1 (partially usable) and 2 (unusable). The bench
weights `[9, 1, 0]` give an expected impact of 0.10.

## Compare the averages

The challenge adds three more bench reports in the northwest. Both runs
make four calls. Averaging each distinct text once gives the bench and the
climbing frame equal influence. Restoring the counts gives the northwest
`(4 × 0.10 + 1.90) / 5 = 0.46`.

| Run | NW per text | NW per report | NE per report | Highest per report |
| --- | ---: | ---: | ---: | --- |
| Default | 1.00 | 1.00 | 0.80 | NW |
| Challenge | 1.00 | 0.46 | 0.80 | NE |

In a notebook, display the two maps side by side on the same scale. Grey
means no rated reports. Check `reports` and `rated` in each cell for coverage.

```python
from jev_cookbook.labs.complaint_map import plot, run
from jev_cookbook.style import apply_style

apply_style()
cells = run(challenge=True)["details"]["cells"]
for name, cell in cells.items():
    print(name, {k: round(v, 2) if v is not None else None for k, v in cell.items()})
plot(cells)
```

## Compare live ratings

The challenge changes an input: three more bench reports are added in the
northwest. A live run of either case rates each distinct text afresh, so both
cases ask the same four distinct texts. Jev's ratings are drawn again in each
run and may differ from the scripted ones.

Python rates a text only when its yes probability for `specific` is above 0.5.
A value of exactly 0.5 counts as no. Each rated report then adds its text's
impact to its cell. The outcome names the highest per-report mean. Ties keep
every tied cell. When only one cell has a rated report, the outcome says that
no cell can be compared, so one cell is not called the highest.

When Jev answers differently, read `details.cells`. `rated` against `reports`
shows how many reports in each cell were rated. Comparing `per_report` with
`per_text` shows whether repeated texts move the average. A grey cell has no
rated report and is not part of the comparison.

## Try it

Replace `paint` with `closure` in all three added reports. The northwest
mean should rise above the default and take the lead again. The count of calls and
the average per distinct text should stay fixed.

The offline script uses synthetic reports and weights. This measure counts
contacts. Multiple contacts can describe a single fault, so estimating the
number of incidents would require a separate matching step.

## Source

[Jev Engineering’s 311 heatmap](https://github.com/Jev-Engineering/jev-311-heatmap/blob/6cd25e2b92602bdd20919474065550314f1923d9/generate_heatmap.py#L325-L411)
inspired the separation between judging distinct descriptions and counting
individual reports when aggregating cells.
