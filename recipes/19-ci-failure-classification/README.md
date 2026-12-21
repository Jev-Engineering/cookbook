# CI failure classification

**Recipe 19** · Level 2 (Easy) · Decision type: `Choice`

Classify a continuous-integration failure, from its log excerpt, as a test regression, a dependency problem, an infrastructure failure, or unknown, to select the next diagnostic workflow.

## What it teaches

Python trims each build's CI log down to the excerpt that matters *before* it ever builds a request, so the trimming is checked against the untrimmed log kept in the fixtures, not merely illustrated. Jev then reads the excerpt and picks exactly one of four outcomes — `test_regression`, `dependency_problem`, `infrastructure_failure`, or `unknown` — and every one of the four goes through the same [confidence gate](../../docs/glossary.md#confidence-gate). An answer below the gate is sent to a simulated [review](../../docs/glossary.md#review) queue for a person to decide; an answer at or above it is accepted, and Python looks up the next diagnostic workflow from a fixed table keyed by outcome. Three of the four workflows name an automated remedy, logged to a simulated action log that never executes anything; the fourth, `unknown`'s own workflow (manual triage), names no automated remedy at all, so an accepted `unknown` answer is logged to the *same* review queue instead — accepted, not rejected for low confidence, but still a person's decision either way.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/19-ci-failure-classification
python tools/execute_notebook.py recipes/19-ci-failure-classification
pytest recipes/19-ci-failure-classification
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
and always runs offline. Never put a key in a notebook or a fixture.

Live mode asks one question for each example in `fixtures/` (the `demo` examples plus the
`validation` and `test` builds) and no other: each is decided once and the stored answer is reused
wherever it is shown again.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **40** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=40` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic. A recorded recipe
  would replace this line with the model the API returned and the capture date or dates.
- **N:** 19 `validation` and 19 `test` examples are scored (38 total; the 2 `demo` examples are
  shown but never scored).

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays 40 hand-written (synthetic) CI log excerpts with synthetic answers, some
wrong on purpose: two on `test` are both wrong and confident enough to clear the gate, but only
one of them, a dependency problem misread as a test regression, reaches the reported [risk](../../docs/glossary.md#risk) (1 of
the 12 answered builds, `0.0833`) — the other confidently names `unknown`, a deferral that
counts toward review however confident it is. [Coverage](../../docs/glossary.md#coverage) is the share of all
`test` builds the frozen rule assigns a substantive cause. Its [accuracy](../../docs/glossary.md#accuracy), the
confusion matrix, the action log and review queue contents, and the coverage, accuracy and risk the frozen
gate produces are checks that the pipeline works; they say nothing about how Jev performs, how
fast it is, or what it costs.

## Pull request rules

This recipe's pull request changes only `recipes/19-ci-failure-classification/`. The root
`README.md` is generated; per the generated-README exception in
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
- S04: [TypeSafe AI: How to build with TypeSafe](https://docs.typesafe.ai/concepts/how-to-build-with-system-one)
- S05: [TypeSafe AI: Example use cases](https://docs.typesafe.ai/concepts/use-case-map)
