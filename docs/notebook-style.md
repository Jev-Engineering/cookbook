# Notebook style

`jev_cookbook.style` makes every notebook look the same and makes every notebook say which
mode it ran in. It is one module, `src/jev_cookbook/style.py`, with no data files: the
theme is a dict of matplotlib settings in code, so there is nothing extra to package.

```python
from jev_cookbook.style import apply_style, run_header, show_answer

apply_style()  # once, near the top
run_header(7, "Triage support tickets", "synthetic")
show_answer(answer)  # the typed answer, before any aggregate
```

Both calls print and return `None`, so a cell that ends with one shows no second, echoed
output. `run_header_text(...)` and `format_answer(...)` return the same text as a string.
No `%matplotlib inline` line is needed: see [Charts](#charts).

Importing the module changes nothing global (no rcParams, no colormap registration, no
pyplot import). `apply_style()` does that on purpose. The chart helpers apply the theme
themselves, so they look right even if `apply_style()` was not called.

**Dashes.** A notebook's markdown cells and this cookbook's own docs use the Unicode em dash,
`—`, for a parenthetical or appositive aside in prose. Code — comments, docstrings, shell
snippets inside a fenced block — uses the ASCII double-hyphen, ` -- `, instead, because source
files stay ASCII-only; a notebook's code cells follow that rule, and its markdown cells, being
prose, use `—`.
The distinction follows Markdown context: fenced and indented code blocks and inline
code spans remain code inside a markdown cell. Visible link labels are prose; link
destinations and HTML attributes are markup. The prose check uses CommonMark parsing
with typography transformations disabled, so it cannot silently convert a violation.

## Run header

`run_header(recipe, title, mode, *, model=None, recorded_on=None, n_examples=None)` prints
three lines and returns `None` (`run_header_text` with the same arguments returns the text). `mode` is `"synthetic"`, `"scripted"`, `"recorded"`, `"live"`, or a
`RunInfo(mode, model, recorded_on, n_examples)`. Recorded needs `model` and `recorded_on`, live needs
`model`; a synthetic or scripted run refuses a model, because nothing a model produced is
in it. Wrong combinations raise `ValueError` rather than printing a vague header.

### From a backend

`run_header(recipe, title, backend=backend, n_examples=None)` reads `backend.mode`,
`backend.model` and, for a recorded run, `backend.recorded_dates` (a `ReplayBackend`, a
`ScriptedBackend`, or anything with those attributes, such as a live backend) and prints
exactly the text of that mode below. A synthetic or scripted backend's model name is not
shown. A recorded backend with one date says `on DATE`; with several it says `between FIRST
and LAST` (one date when they are equal), for example `...to model MODEL between 2026-01-02 and 2026-01-09. Any numbers...`.
`backend=` cannot be combined with `mode`, `model` or `recorded_on`. The explicit form above
keeps working unchanged. A sample size of one reads `1 example`, not `1 examples`.

`n_examples` is an optional sample size, accepted in every mode. Recorded then ends
`...describe only that recorded sample of 12 examples.` and live ends `...describe only the
12 examples in this run.` In a synthetic or scripted run it is the size of the fixture
sample the pipeline check ran on, added to the second line (`Mode: offline replay of
synthetic fixtures, pipeline check on a fixture sample of 12 examples`, and `Mode: offline,
scripted backend, pipeline check on a fixture sample of 12 examples`); the third line, the
sentence that the numbers are pipeline checks and not Jev results, is unchanged. Without
`n_examples` every header is exactly as shown below.

Synthetic (offline replay of `synthetic` fixtures):

```text
Recipe 07: Triage tickets
Mode: offline replay of synthetic fixtures
Metrics in this run are checks that the pipeline works. They are not Jev results.
```

Synthetic with `n_examples=12`:

```text
Recipe 07: Triage tickets
Mode: offline replay of synthetic fixtures, pipeline check on a fixture sample of 12 examples
Metrics in this run are checks that the pipeline works. They are not Jev results.
```

Scripted backend (offline): same third line, second line `Mode: offline, scripted backend`
(with `n_examples=12`: `Mode: offline, scripted backend, pipeline check on a fixture sample of 12 examples`).

Recorded (offline replay of `recorded` fixtures; the model string and date are the ones you pass):

```text
Recipe 07: Triage tickets
Mode: offline replay of recorded fixtures
The answers were captured from real Jev calls to model MODEL on DATE. Any numbers below describe only that recorded sample.
```

Live:

```text
Recipe 07: Triage tickets
Mode: live
Calls are being made now to model MODEL. Any numbers below describe only the examples in this run.
```

The header never states or implies quality, latency, or cost, in any mode. Tests pin the
exact text of every mode and check that the synthetic sentence appears in synthetic and
scripted runs and in no other.

## One typed answer

`show_answer(answer)` prints (and returns `None`), and `format_answer(answer)` returns, a readable view. Answers
are read by duck typing: a Choice has `choice`, `probabilities`, `confidence`; a Score has
`score`, `probabilities`, `confidence`, `legend` (levels are sorted by integer value, so
`2` comes before `10`, and the score line is placed by level value); a Noul has `noul` only
(the probability of yes, with no separate confidence); every answer has a `provenance`.

The real classes of `jev_cookbook.answers` work directly. Probabilities, `score`, `confidence`
and `noul` are shown to two decimals (the stored values are not changed). The read-only
mappings print as plain values, never as `mappingproxy(...)`. A legend value that is text is
shown as is; an object or array is shown as compact JSON on the level's line, for example
`0 {"label": "low", "n": 1}  0.10`. A recorded provenance shows its model and date
(`Provenance: recorded (MODEL, 2026-01-02)`); a synthetic one shows `synthetic`.

```text
Choice: calm (confidence 0.90)
  calm     0.70  ##############
  angry    0.20  ####
  excited  0.10  ##
Provenance: synthetic
```

### Wrapping a long Score level legend

A Score's rubric is written as full sentences (as `score.md` encourages), and the criteria
text must match what a live run returns, so it cannot be shortened just to print better. A
level's legend can run to hundreds of characters; printed on one line, as the example above
prints a short legend, it would make console and notebook output unreadable. `format_answer`
and `show_answer` instead wrap a level's legend text at `width` columns (`width=` is a
keyword-only parameter on both): the default, `style.LEGEND_WIDTH` (100, matching this
repository's ruff `line-length`), wraps at word boundaries, never mid-word, with continuation
lines indented to line up under where the legend text starts, not under the two-space margin
or the level number. The probability and bar are never split from the text and always end the
last line, so a level's number, probability and bar are each easy to find at a glance however
many lines its legend takes. Pass `width=None` for the full legend on one line however long
(useful for copying the whole rubric text out of a cell's output), or any other column count.

Wrapping only changes how `format_answer` and `show_answer` print `answer.legend`; the legend
itself, what is sent to Jev, and what a notebook's replay key compares are never touched. A
legend that already fits in `width` columns prints as exactly one line, byte-identical to the
line it printed before `width` existed, so a short legend (and every Choice or Noul answer,
neither of which has a legend) is unaffected.

Before (one line, 300 columns and more for a rubric written as full sentences):

```text
  0 The reader cannot tell what happened to their request or what to do next, because the response omits the key fact, hides it behind an internal term or acronym the reader has no way to resolve, or states two things that contradict each other.  0.60  ############
```

After (the same level, default `width`):

```text
  0 The reader cannot tell what happened to their request or what to do next, because the response
    omits the key fact, hides it behind an internal term or acronym the reader has no way to
    resolve, or states two things that contradict each other.  0.60  ############
```

## Charts

All helpers take plain arrays or mappings, return a matplotlib `Figure` (the one that owns
`ax` when you pass `ax=`), never call `plt.show()`, and work on the `Agg` backend. The
figures are not registered with pyplot, so a notebook does not show them twice: end the
cell with the returned figure, or let `apply_style()` show it at the end of the cell (see
"Where a figure appears"). A figure you assign and save with `fig.savefig(...)` is still shown
once in that cell.

**Print what you plot.** CI's figure comparison is loose by design (it compares what a figure
shows, not its exact pixels, so a moved line or marker still passes); the number that is actually
pinned byte for byte is whatever the cell prints. Pair every `plot_*` call with a `print` of the
same data, rounded, in the same cell — the confusion matrix's counts, a sweep's rows — so a
reader (and a diff) can see the numbers a figure draws without reading pixels. See
[recipe-template.md](recipe-template.md), "Choices the template makes for you", for the worked
example.

**Where a figure appears.** A chart helper's figure reaches the notebook as the cell's result when
the cell ends with the `plot_*` call. When it does not (a `print` after the call), `apply_style()`
shows the figure once at the end of the cell, below the cell's printed output, so statement order
can no longer drop a committed figure. Put the `print` before the `plot_*` call anyway: the
numbers then read above the figure that draws them, and the cell's output order matches its source.
A figure is shown in the cell that drew it; to draw several panels into one figure, pass `ax=`
and end the cell with that figure. Behaviour to know: a trailing semicolon (`plot_*(...);`) no
longer hides the figure, because the figure is shown at the end of the cell whatever the cell
returns; assigning a figure (`fig = plot_*(...)`) and ending a later cell with `fig` shows it in
both cells; and a cell that raises after the call shows the figure below the traceback. A figure
that pyplot manages (`fig, ax = plt.subplots()` with `ax=ax`) is left to matplotlib's inline
backend and is shown once, as is a chart that is the cell's result after `%matplotlib inline`.
After `apply_style()`, a pyplot figure that is a cell's result (`fig` ending the cell, not only a
cookbook chart) is closed once it has been displayed, so the inline backend does not show it
again. That is a global effect on any pyplot figure, and it applies only when the inline backend
closes figures after display (its default).

### Figure title disclosure

**Title convention.** A figure's `title=` carries the pipeline-check disclosure, `{check}`, when
it is plotted in a synthetic or scripted run, and no other disclosure label: a figure is read
once, as a pipeline check or as a result, never additionally re-labelled as a selection step the
way a printed number is. The rest of the title is free text (the template's own
`f"Test split, {len(test_examples)} examples{check}"` names the split and its size); `{check}` is
the only *label* it carries. A figure plotted from `validation` still carries only `{check}` in
its title, even though a *printed* `validation` line carries both `{selection}{check}`
([recipe-template.md](recipe-template.md)). This rule covers the evaluation chart helpers —
`plot_confusion_matrix`, `plot_risk_coverage`, `plot_threshold_sweep` — each of which summarises
a whole split; it does not reach `plot_answer_probabilities` shown for one answer up close (the
template's own `title="One Choice answer"`), which is neither a pipeline check nor a selection
step on an aggregate and so need not carry one.

### Showing a figure in a notebook

A cell that ends with a returned `Figure` renders as an image in a plain `ipykernel`
session, without `%matplotlib inline`. The mechanism is that `apply_style()`, when it runs
under IPython (`get_ipython()` is not `None`), registers a PNG formatter for
`matplotlib.figure.Figure` on the shell's display formatter. The formatter draws with the
Agg canvas, so it needs no pyplot and no GUI backend. It was chosen over importing
`matplotlib.pyplot` or switching the backend because importing the module (and the helpers)
must keep changing no global state and leaking no pyplot figures; the registration happens
only when a notebook calls `apply_style()`, which is already documented as global. Outside
IPython `apply_style()` registers nothing. `%matplotlib inline` still works and is not
needed. If a cell does not call `apply_style()` first, a returned figure prints as
`<Figure ...>` text, so call it once near the top. A test executes a two-cell notebook in
a real kernel and asserts an `image/png` output, and its negative control (no
`apply_style()`) shows none.

| Helper | Draws |
| --- | --- |
| `plot_confusion_matrix(counts, labels=None, *, row_labels=None, col_labels=None, row_axis_title="Gold", col_axis_title="Predicted", normalize=False, title=None, ax=None)` | gold by predicted, every cell annotated; `counts` may be an object with `.labels` and `.matrix`; rows and columns may have different labels and titles |
| `plot_answer_probabilities(answer, *, highlight=None, title=None, ax=None)` | probability bars for a Choice, Score, Noul, or a plain mapping |
| `plot_threshold_sweep(thresholds, metrics=None, *, chosen=None, title=None, ax=None)` | one line per metric, chosen threshold marked; `thresholds` may be a list of objects with `.threshold` and `.precision`, `.recall`, `.f1` |
| `plot_risk_coverage(coverage, risk=None, *, label=None, reference_risk=None, connect=True, title=None, ax=None)` | error rate on answered cases against fraction answered; `coverage` may be an object with `.coverage` and `.risk`; `connect=False` draws markers only |

The evaluation toolkit's results are accepted by duck typing, without importing it:
`confusion_matrix(...)` results (`.labels`, `.matrix`), the list from `threshold_sweep(...)`
(each point has `.threshold`, `.precision`, `.recall`, `.f1`; an undefined NaN value leaves a
gap in the line), and `selective_curve(...)` results (`.coverage`, `.risk`).

Two options exist for data that is not one vocabulary or one curve, and three decisions
came with them:

- `plot_confusion_matrix` takes one `labels` list for both axes, as it always has. A table whose
  rows and columns are different quantities (gold content against the final action) is a plain
  array with `row_labels` and `col_labels` (either defaults to `labels`) and, to name the axes,
  `row_axis_title` and `col_axis_title`. Passing explicit `labels` together with both axis
  overrides raises `ValueError`; implicit labels from a matrix object can be overridden on
  either or both axes. `ConfusionMatrix` does not change: it stays one
  vocabulary, so its "gold option / predicted option" wording stays true, and a two-vocabulary
  table is not a `ConfusionMatrix`. Abbreviation is judged on each axis on its own. A
  table's own figure starts from its cell counts and grows as needed to fit the text and
  keep the matrix readable. A rectangular figure grows for its
  tick labels, axis labels and title. A square figure grows for its whole row and column
  labels (and axis labels), and its matrix axes stay square. Whole tick labels that
  would take more than half the width or height get extra space so the cell counts
  remain readable. A square figure's title that
  would run past the figure edge is wrapped at word boundaries above the matrix: the figure
  grows taller by the extra lines, so the matrix is never shrunk and the title is never
  truncated, and a single word too long for the figure widens it instead
  ([#683](https://github.com/Jev-Engineering/cookbook/issues/683)). Explicit line breaks
  are kept. They get the same extra height as wrapped lines so the title fits above the
  matrix without crowding the numbers together. A one-line title that fits leaves the
  figure size unchanged. When an `ax` is supplied, its caller controls the figure size.
- Abbreviating a label past 14 characters stays the default presentation. Wrapping or
  rotating every long label would move each committed matrix that has one (recipe 47 among
  them); only an axis on which abbreviation would merge two different labels gives it up.
- `plot_risk_coverage` joins its points in the order given and never sorts them, so a
  `SelectiveCurve` draws as it always has. Points that are separate policies, not a curve,
  take `connect=False`: the same coordinates as markers only, unclipped so a policy at
  coverage 1.0 shows whole, with a marker even on an axes made outside the style (whose
  default cycle has none). Sorting was not chosen because
  a sorted line still says the policies lie on one frontier.

### What the rendering tests check

A committed figure is content a reader trusts, so `tests/test_style_rendering.py` draws a set
of cases for every helper on the Agg canvas and asserts properties of the rendered artists
(no image comparison and no golden files, so it does not move when matplotlib is upgraded).
On those cases, at the label lengths the recipes use, it asserts that no two text artists,
and no text artist and legend box, overlap and that none is cut off by the figure edge;
that every tick renders its source label, or an ellipsis abbreviation of it that is still
unique; and that each axis title names the quantity plotted on that axis. These are checks on
the cases in the module, not a guarantee for every input. The helpers do not shrink, wrap or
resize text: a very long option name, metric name or legend label can still be clipped by the
figure edge. A legend is only checked against text, so it can still cover a bar. Add a case to
that module with a new helper, or a new option on an existing one.

Two behaviours follow from it:

- `plot_confusion_matrix` abbreviates a label longer than 14 characters to its first 11 plus
  `...`, as it always has. If that would make two different labels on an axis look the same
  (they share their first 11 characters), it abbreviates none of that axis's labels and, for
  the columns, stands them on end.
- `plot_answer_probabilities` puts a Score's `score` legend in the lower-right corner, as it
  always has, unless a bar's value label would sit under it (a confident answer whose highest
  level is the bottom bar); it then moves to the upper-right corner, and outside the axes if
  neither corner is free. The corner is chosen on the finished layout, after the title is set,
  using `Figure.draw_without_rendering()` (matplotlib 3.6 or later). The axes' canvas points to
  the top-level figure, including for an `ax` inside a subfigure on matplotlib 3.8. A legend
  outside the axes can be clipped when constrained layout is off. The dashed score line can
  cross a bar's value label, as it crosses `0.98` in recipe 49.

Both rules move figures that were already committed: a notebook whose Score answer is
confident, or whose confusion matrix has colliding labels, draws differently now. Re-execute
such a notebook and commit its figure. `tools/check_notebook_fresh.py` compares figures on a
coarse grid and cannot see a legend change corners, so a green freshness check does not mean
the figure is unchanged; compare the image bytes.

### Legibility on GitHub's light and dark views

Every figure has an explicit, opaque paper (`#FEFEFE`) figure and axes background, and
`savefig.transparent` is off, so a figure keeps its own light panel inside GitHub's dark
notebook view instead of drawing ink-coloured text on a dark page. A test saves every
chart to PNG and checks that no pixel is transparent and the corner pixel is paper.

### Colour-blind readability

- Categorical order: ink `#1E1E1E`, pink `#F386A1`, blue `#1F78A8`, amber `#E8A33D`.
  Blue and amber are additions to the brand palette: pink and magenta alone become nearly
  one hue for protanopia. Magenta `#E551BA` is kept for highlights (the score line, the
  chosen threshold) and is not in the cycle. Lines also differ by marker shape.
- Sequential ramp (confusion matrix): `#FBE3EA`, pink, `#B0287A`, ink, with lightness
  falling at every stop. Cell numbers use ink or paper, whichever has the higher contrast against that cell;
  a test sweeps the whole ramp and requires at least 4:1.
- Check actually run (`tests/test_style.py`): the four categorical colours were converted to
  deuteranopia and protanopia with the Machado, Oliveira and Fernandes (2009) matrices
  (severity 1.0, in linear RGB), and every pair was compared by CIELAB distance (dE76). The
  test requires at least 20 for every pair in normal vision and under both simulations; the
  measured minimums are 49.7 (normal), 49.8 (deuteranopia) and 28.9 (protanopia, pink
  against blue). For the ramp, the CIELAB lightness L* of the stops is 92.3, 68.5, 41.5 and
  11.3 (steps of at least 10, required by the test), and the sampled colormap is strictly
  monotonic, so it also reads in greyscale. This is a simulation and a distance check, not a
  study with colour-blind readers.

## Example figures

The images below are regenerated by the snippet that follows. The data is made up for
illustration; it is not model output and says nothing about how Jev performs.

![Confusion matrix](assets/notebook-style/confusion-matrix.png)
![Probability bars for one Choice answer](assets/notebook-style/answer-probabilities.png)
![Threshold sweep](assets/notebook-style/threshold-sweep.png)
![Risk and coverage](assets/notebook-style/risk-coverage.png)

```python
# Regenerates docs/assets/notebook-style/*.png. Run from the repository root.
# The numbers are illustrative placeholders, not results.
from dataclasses import dataclass
from pathlib import Path

from jev_cookbook.style import (
    plot_answer_probabilities,
    plot_confusion_matrix,
    plot_risk_coverage,
    plot_threshold_sweep,
)

OUT = Path("docs/assets/notebook-style")
OUT.mkdir(parents=True, exist_ok=True)


@dataclass
class IllustrativeChoice:  # stand-in with the attribute names of a Choice answer
    choice: str
    probabilities: dict
    confidence: float
    provenance: str = "synthetic"


def save(fig, name):
    # No "Software" metadata, so the PNG bytes do not change with the matplotlib version tag.
    fig.savefig(OUT / name, metadata={"Software": None})


save(
    plot_confusion_matrix(
        [[18, 3, 1], [4, 15, 2], [0, 5, 12]],
        ["billing", "bug", "feature"],
        title="Confusion matrix (illustrative counts)",
    ),
    "confusion-matrix.png",
)
save(
    plot_answer_probabilities(
        IllustrativeChoice("bug", {"billing": 0.12, "bug": 0.71, "feature": 0.17}, 0.71),
        title="One Choice answer (illustrative values)",
    ),
    "answer-probabilities.png",
)
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
save(
    plot_threshold_sweep(
        thresholds,
        {
            "precision": [0.55, 0.6, 0.66, 0.72, 0.78, 0.84, 0.89, 0.93, 0.97],
            "recall": [0.98, 0.95, 0.9, 0.84, 0.77, 0.66, 0.52, 0.38, 0.2],
        },
        chosen=0.5,
        title="Threshold sweep (illustrative values)",
    ),
    "threshold-sweep.png",
)
save(
    plot_risk_coverage(
        [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0],
        [0.0, 0.02, 0.04, 0.07, 0.11, 0.16, 0.22],
        label="by confidence",
        reference_risk=0.22,
        title="Risk and coverage (illustrative values)",
    ),
    "risk-coverage.png",
)
```
