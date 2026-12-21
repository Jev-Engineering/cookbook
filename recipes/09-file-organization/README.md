# File organization

**Recipe 09** · Level 1 (Beginner) · Decision type: `Choice`

Recommend a destination folder from a fixed catalog using a file's name and text excerpt so Python can preview the proposed organization.

## What it teaches

Jev supplies one narrow judgment, a typed `Choice` over five fixed options Python builds: the four
real destination folders `invoices`, `contracts`, `reports`, `correspondence`, and `unsorted`, the
fallback for a file that matches none of them. Python owns everything else: the state Jev sees, the
identifier that never reaches the model, and the rule that places the chosen folder only when Jev
did not itself answer `unsorted` and the answer's `confidence` clears a threshold chosen on
`validation` and then frozen. No file is moved, created, or read from disk outside the fixtures;
Python only renders a dry-run preview table of proposed destinations, with a low-confidence or
no-match proposal left in an `unsorted` row. The notebook shows three typed answers up close (a
file with conflicting signal, a nearly textless one, and one whose file name is misleading), then
the rule, then an evaluation that reports [accuracy](../../docs/glossary.md#accuracy) against the gold folder, a confusion matrix
across all five options, and per-option [precision](../../docs/glossary.md#precision) and [recall](../../docs/glossary.md#recall).
For the dry run on `test`, [coverage](../../docs/glossary.md#coverage) is the fraction of all files the rule places
in a real folder. Among placed files, accuracy is the fraction in the correct folder and
[risk](../../docs/glossary.md#risk) is the fraction in the wrong folder. Files left `unsorted` count towards
the total file count but never enter the placement error rate.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/09-file-organization
python tools/execute_notebook.py recipes/09-file-organization
pytest recipes/09-file-organization
```

The notebook needs no network and no API key. It runs with this folder as its working directory,
replays the stored answers in `fixtures/responses.json`, and imports only the standard library and
`jev_cookbook`. Its first output says which mode ran.

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend; the question definition is the same in both
modes. Install the SDK (`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY`, `JEV_COOKBOOK_LIVE=1`
and `JEV_COOKBOOK_LIVE_MODEL`; then open `notebook.ipynb` from this folder in Jupyter (not a dependency
of this repository), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). `tools/execute_notebook.py` always removes `JEV_COOKBOOK_*` and
`TYPESAFE_*` from the kernel's environment, so it never runs live and never writes a live outcome into
a committed notebook. Never put a key in a notebook, a fixture, or any other committed file.

The notebook decides each example in `fixtures/` once and reuses the stored answer wherever it is
shown again.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **40** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=40` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers). Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded recipe names the
  model the API returned and the date or dates the answers were captured.
- **N:** 19 `validation` and 19 `test` examples are scored (40 in the fixtures; the 2 `demo` examples
  are shown in the notebook but never scored).

The committed run replays 40 invented files with hand-written (synthetic) answers, one wrong on
purpose and at low confidence on `validation` and one wrong *and* confident on `test` (a lease
renewal whose restated balance pulls the stored answer toward `invoices` even though the document's
main content is the signed renewal itself). Its accuracy, confusion matrix, per-option metrics and
the coverage of the frozen confidence threshold check that the pipeline works; they say nothing about
how Jev performs, how fast it is, or what it costs. This recipe has no recorded fixtures.

## Pull request rules

This recipe's pull request changes only `recipes/09-file-organization/`. The root `README.md`
is generated; per the generated-README exception in
[CONTRIBUTING.md](../../CONTRIBUTING.md#the-generated-readme-exception), a designated integration
worker regenerates it **inside this same pull request**, after this branch is handed over, by
updating against current `main` and running `tools/render_catalog.py`; it is never regenerated by
a separate pull request, and this recipe's own builder never runs the renderer. While this recipe
remains unpublished and that integration step has not yet run, `Catalog (README is current)` is
expected to be red on its pull request, which is not a defect to fix here; once the catalog is
regenerated for it, the check turns green and stays that way. No sentence anywhere in this
folder states or implies Jev's real quality, latency, or cost: every number above is a synthetic
pipeline check. The full contract is [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Sources

- S02: [TypeSafe AI: Primitives (Questions)](https://docs.typesafe.ai/primitives)
- S03: [TypeSafe AI: Confidence](https://docs.typesafe.ai/confidence)
- S04: [TypeSafe AI: How to build with TypeSafe](https://docs.typesafe.ai/concepts/how-to-build-with-system-one)
