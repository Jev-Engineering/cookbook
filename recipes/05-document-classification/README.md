# Document classification

**Recipe 05** · Level 1 (Beginner) · Decision type: `Choice`

Classify a short document as an invoice, meeting note, policy, technical guide, or other document type from its text.

## What it teaches

Jev supplies one narrow judgment, a typed `Choice` over five fixed options Python builds: `invoice`,
`meeting_note`, `policy`, `technical_guide`, and `other`, the fallback the use case names for
anything that is not one of the first four. Python owns everything else: the state Jev sees, the
identifier that never reaches the model, and the rule that accepts a type only when its
`confidence` clears a threshold chosen on `validation` and then frozen. Anything below the
threshold goes to an explicit [`review`](../../docs/glossary.md#review) outcome instead of being reported as a result. The notebook
shows three typed answers up close, including two genuinely borderline documents and one hard case
this recipe gets wrong on purpose, then the rule, then an evaluation that reports [accuracy](../../docs/glossary.md#accuracy), a
confusion matrix, per-class [precision](../../docs/glossary.md#precision) and [recall](../../docs/glossary.md#recall) with the one confusable pair discussed on its own,
and the effect of the frozen threshold on `test`. [Coverage](../../docs/glossary.md#coverage) is the fraction of all documents
that receive a type. Among those documents, accuracy is the fraction correctly classified and
[risk](../../docs/glossary.md#risk) is the fraction assigned the wrong type.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/05-document-classification
python tools/execute_notebook.py recipes/05-document-classification
pytest recipes/05-document-classification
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

The notebook decides each document in `fixtures/` once and reuses the stored answer wherever it is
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

The committed run replays 40 invented documents with hand-written (synthetic) answers, two of them
wrong on purpose and confident about it anyway (one in each split: a technical guide for resetting a
locked account, called `policy`, and a deployment-pipeline memo, called `technical_guide`). Its
accuracy, confusion matrix, per-class metrics and the coverage of the frozen confidence threshold
check that the pipeline works; they say nothing about how Jev performs, how fast it is, or what it
costs. This recipe has no recorded fixtures.

## Pull request rules

This recipe's pull request changes only `recipes/05-document-classification/`. The root `README.md`
is generated; per the generated-README exception in
[CONTRIBUTING.md](../../CONTRIBUTING.md#the-generated-readme-exception), a designated integration
worker regenerates it **inside this same pull request**, after this branch is handed over, by
updating against current `main` and running `tools/render_catalog.py`; it is never regenerated by a
separate pull request, and this recipe's own builder never runs the renderer. While this recipe
remains unpublished and that integration step has not yet run, `Catalog (README is current)` is
expected to be red on its pull request, which is not a defect to fix here; once the catalog is
regenerated for it, the check turns green and stays that way. No sentence anywhere in this folder
states or implies Jev's real quality, latency, or cost: every number above is a synthetic pipeline
check. The full contract is [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Sources

- S02: [TypeSafe AI: Primitives (Questions)](https://docs.typesafe.ai/primitives)
- S03: [TypeSafe AI: Confidence](https://docs.typesafe.ai/confidence)
- S07: [TypeSafe AI: Jev 1.13 jaggedness](https://docs.typesafe.ai/model-jaggedness/jev-1.13)
