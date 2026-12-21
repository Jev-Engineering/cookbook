# Refund intent detection

**Recipe 02** · Level 1 (Beginner) · Decision type: `Noul`

Judge whether a customer message explicitly requests a refund so Python can flag it for the appropriate workflow.

## What it teaches

Jev answers one narrow `Noul` proposition over a customer message: does it explicitly ask for a
refund? A `Noul` answer is a bare probability with no separate confidence field in the API
response, but a Noul's confidence is still defined (distance from an even split, `|2p - 1|`) and
the shared toolkit computes it. Python uses two things chosen on `validation` and then frozen:
a [business threshold](../../docs/glossary.md#business-threshold) on the probability (`select_threshold`) and a confidence threshold on that
distance (`select_confidence_threshold`). A message too close to an even split goes to an
explicit [review](../../docs/glossary.md#review) outcome, whichever way it leans; a message clear enough is flagged (and queued,
with `jev_cookbook.simulation.ReviewQueue`, for the refund workflow) or left alone, by the
business threshold alone. The notebook shows four typed answers up close (a clear request, a
policy question that only mentions refunds, a message the thresholds get wrong on purpose, and
one genuinely ambiguous enough to land in review), then the rule and the queue it builds, then
an evaluation that reports [precision](../../docs/glossary.md#precision) and [recall](../../docs/glossary.md#recall) across the full threshold sweep.
On `test`, [coverage](../../docs/glossary.md#coverage) is the share of all messages that pass the frozen
[confidence gate](../../docs/glossary.md#confidence-gate), whether flagged or left unflagged. Among those decisions,
[accuracy](../../docs/glossary.md#accuracy) is the fraction that are right and [risk](../../docs/glossary.md#risk) is the fraction that are wrong.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/02-refund-intent-detection
python tools/execute_notebook.py recipes/02-refund-intent-detection
pytest recipes/02-refund-intent-detection
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/`.

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY`, `JEV_COOKBOOK_LIVE=1` and
`JEV_COOKBOOK_LIVE_MODEL`; then open `notebook.ipynb` from this folder in Jupyter (not a dependency
of this repository), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). `tools/execute_notebook.py` removes those variables on purpose
and always runs offline. Never put a key in a notebook, a fixture, or any other committed file.

The notebook decides each example in `fixtures/` once and reuses the stored answer wherever it is
shown again.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **48** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=48` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers). Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded recipe names
  the model the API returned and the date or dates the answers were captured.
- **N:** 23 `validation` and 23 `test` examples are scored (48 in the fixtures; the 2 `demo`
  examples are shown in the notebook but never scored).

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The committed run replays 48 invented customer messages with hand-written (synthetic)
probabilities, five of them wrong on purpose: one on each split (`v19`, `t19`) raises a refund
only to decline it, stored far enough from an even split that the confidence gate does not catch
it; three more (`v22` on validation, `t18` and `t22` on test) sit inside the ambiguous cluster the
gate does catch. The wrong examples are not symmetric between splits, so `test`'s reported
precision, coverage and risk genuinely differ from `validation`'s rather than echoing them (both
splits have perfect recall: every gold-true message sits above the business threshold). Every
number checks that the pipeline works; none says anything about how Jev performs, how
fast it is, or what it costs. This recipe has no recorded fixtures.

## Pull request rules

This recipe's pull request changes only `recipes/02-refund-intent-detection/`. The root `README.md`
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
