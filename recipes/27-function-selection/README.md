# Function selection

**Recipe 27** · Level 3 (Intermediate) · Decision type: `Choice`

Select a function from a preapproved catalog for a request while Python validates supplied arguments before simulated execution.

## What it teaches

Jev picks one function from a preapproved catalog of six, or `no_function`, for a user's request; Python builds the option list from the catalog and shuffles it per request so the model cannot win by always naming whatever is listed first. Every answer passes the same [confidence gate](../../docs/glossary.md#confidence-gate), `no_function` included, and a real function that clears it still has to pass a second, deterministic stage: Python validates the arguments a tested extractor recovered from the request against that function's own schema before anything is simulated as executed. The evaluation reports both per-question selection [accuracy](../../docs/glossary.md#accuracy), which counts a wrong function name, and a task-level view, which also shows what the composed rule did with it: a confidently wrong function whose own schema happens to accept the arguments supplied is executed rather than held back for a person to check.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/27-function-selection
python tools/execute_notebook.py recipes/27-function-selection
pytest recipes/27-function-selection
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

Each example in `fixtures/` (the `demo` examples plus the `validation` and `test` splits) is
decided once, and the stored answer is reused wherever it is shown again.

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

The offline run replays 40 synthetic requests. On `test`, a confident answer names the wrong
function, but its schema accepts the supplied arguments, so Python simulates that call.
Task-level [risk](../../docs/glossary.md#risk) is the fraction of answered requests with a wrong
outcome or a wrong function. That mistake accounts for the reported `0.0714`.
[Coverage](../../docs/glossary.md#coverage) is the fraction of all requests in the split that
end in a simulated execution or a final `no_function` answer. Requests sent to
[review](../../docs/glossary.md#review) count only in the denominator of coverage.
These rates, selection accuracy, the confusion matrix, the invalid-argument rejection rate
and the action and review logs check the pipeline. They say nothing about how Jev performs,
how fast it is, or what it costs.

## Pull request rules

This recipe's pull request changes only `recipes/27-function-selection/`. The root `README.md` is generated; per
the generated-README exception in
[CONTRIBUTING.md](../../CONTRIBUTING.md#the-generated-readme-exception), a designated integration
worker regenerates it **inside this same pull request**, after this branch is handed over, by
updating against current `main` and running `tools/render_catalog.py`; it is never regenerated by
a separate pull request, and this recipe's own builder never runs the renderer. While this recipe
remains unpublished and that integration step has not yet run, `Catalog (README is current)` is
expected to be red on its pull request, which is not a defect to fix here; once the catalog is
regenerated for it, the check turns green and stays that way. No sentence anywhere in this
folder states or implies Jev's real quality, latency, or cost: every number above is a synthetic
pipeline check. The full contract is
[CONTRIBUTING.md](../../CONTRIBUTING.md).

## Sources

- S02: [TypeSafe AI: Primitives (Questions)](https://docs.typesafe.ai/primitives)
- S03: [TypeSafe AI: Confidence](https://docs.typesafe.ai/confidence)
- S04: [TypeSafe AI: How to build with TypeSafe](https://docs.typesafe.ai/concepts/how-to-build-with-system-one)
- S06: [TypeSafe AI: Cookbooks](https://docs.typesafe.ai/cookbooks)
