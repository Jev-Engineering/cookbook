# Model comparison and calibration

**Recipe 50** · Level 4 (Advanced) · Decision type: `Choice` + `Noul` + `Score`

Compare Jev and alternative decision backends on identical labeled tasks, calibrating each model separately and measuring held-out quality, latency, and cost.

## What it teaches

A harness that sends the same vendor compliance statement to three decision backends through one
typed interface (`jev_cookbook.backends.Backend`): Jev, and two fabricated decision adapters,
`atlas-compact` and `northstar-7b`. Each request carries a `Choice` category, two `Noul`
propositions and a `Score` rating for specificity. The rubric is known in advance. Python
ignores the rating on `other` and uses it only when the category passes its gate and both
propositions are confidently true.

**The calibration step is inert on these fixtures.** Each backend selects its own thresholds.
During validation, [coverage](../../docs/glossary.md#coverage) is the fraction of answers passing
a candidate cutoff. The category gate counts statements and the proposition gate counts
individual propositions. [Risk](../../docs/glossary.md#risk) is the fraction of passing answers
that are wrong, undefined if none pass. All answers used for calibration are correct on these
synthetic fixtures (the `category` and both `Noul` propositions, for all three backends).
That leaves no [accuracy](../../docs/glossary.md#accuracy) to trade against coverage.
The tie-break picks the lowest observed confidence and the `min_coverage` floors do no work.
Even `target_accuracy=1.0` would pick the same cutoffs. But the three backends sit on different
confidence scales, so the cutoffs differ. With real validation errors the objective can matter.

**What the run shows.** The synthetic answers check that the harness sends the questions
identically to all three backends and routes their answers. They cannot tell us which
backend is more accurate, faster or cheaper. See “Switch to live” for the recording process
and “What was and was not measured” for the limits of the comparison.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/50-model-comparison-and-calibration
python tools/execute_notebook.py recipes/50-model-comparison-and-calibration
pytest recipes/50-model-comparison-and-calibration
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/`.

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live mode is opt-in and changes nothing but the `jev` backend: `atlas-compact` and
`northstar-7b` are fabricated decision adapters this recipe only ever replays, whatever the
environment says (see "Setup and run mode" in the notebook). Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY`, `JEV_COOKBOOK_LIVE=1` and
`JEV_COOKBOOK_LIVE_MODEL`; then open `notebook.ipynb` from this folder in Jupyter (not a dependency
of this repository), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). `tools/execute_notebook.py` removes those variables on purpose
and always runs offline.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **23** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=23` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more. Declared replay-only lanes (`atlas-compact` 23; `northstar-7b` 23) count logical replay calls separately; they make no live requests and add nothing to the live total or cap. Their source labels describe saved answers, not new inference.
<!-- request-budget:end -->

Each lane is audited beneath its memo wrapper, so repeated table reads reuse the same answer.
The declaration separates live-capable calls from replay-only calls; the final audit records
both, preserving each saved lane's own provenance. The request cap applies to `jev` alone,
including retries and timed-out attempts. A live run is exploratory and unrecorded.
Never put a key in a notebook or a fixture.

**Recording answers.** To produce evidence for `jev`, use the recorder with a pinned model
version and the same questions. Keep the returned model and capture date with the answers.
Replaying those answers would change the label on `jev`'s rows to `(recorded)`.
The fabricated adapters have no real service to call, so their synthetic answers cannot
support a comparison between models.

## What was and was not measured

- **Mode:** synthetic, for all three backends (offline replay of hand-written answers). Not
  measured live. Each backend's metric rows carry its own mode label.
- **Model, capture date:** not applicable; no answer in this run came from a model. A recorded
  recipe names the model the API returned and the capture date or dates.
- **N:** 10 `validation` and 10 `test` examples are scored, per backend (3 `demo` examples are
  shown but never scored). Four quantities this recipe's evaluation mixes, named separately so
  none is read as another:
  - **Input rows:** 10 per scored split (20 total; 23 with the 3 `demo` rows).
  - **Requests** per backend are 23 distinct `(state, questions)` pairs. The notebook's
    “Request and question counts” section checks each lane's forwarded calls against its
    inventory. A plot or table that rereads a statement reuses the same answer.
  - **Questions** per backend total 92. Each statement gets 4 answers (`category`,
    `verifiable`, `names_control` and `specificity`). See “The composition boundary” for
    the demo statements and “The disagreement on `t03`” for the test statement where
    `atlas-compact` returns `other` instead of `business_continuity`. All lanes answer the
    specificity question even on the fallback path.
  - **Task-level units:** 10 per scored split (one composed `triage` outcome per row; this
    recipe groups nothing, so this equals the input-row count).

The test table separates raw category accuracy from the category gate and the composed
rule. For each policy, coverage counts accepted statements over the entire split and risk
counts category errors among the accepted statements. There is no [gold label](../../docs/glossary.md#gold-label)
for the final routing decision, so we cannot score that decision against a known outcome.

**These are synthetic pipeline checks.** The notebook reports no latency or cost figures.
A local replay reads a dictionary and makes no billable calls.

## Pull request rules

This recipe's pull request changes only `recipes/50-model-comparison-and-calibration/`. The root `README.md` is generated; per
the generated-README exception in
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
- S08: [TypeSafe AI: System One Adapter](https://github.com/typesafe-ai/system-one-adapter-python)
