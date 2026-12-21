# Observation and action selection

**Recipe 59** · Level 5 (Expert) · Decision type: `Choice`

Choose the next permitted observation and subsequent legal action in a partially observed game, then compare complete trajectories with a rule-based baseline.

## What it teaches

Signal Crossing is a small partially observed game. Python enumerates the permitted observations
and a typed `Choice` selects a sensor. The simulator reveals that sensor's clue, then a separate,
dependent request chooses from Python's legal directions. The notebook compares complete seeded
trajectories with a visible-only rule-based baseline, including wins, losses and terminal
controller deferrals.

A second request is justified only when code cannot build it until it has the first answer. Here
the action request carries the revealed clue, which does not exist until Python applies the
chosen observation. The model never sees the game seed, hidden safe routes, future checkpoints or
labels, and it does no arithmetic, legality enumeration, timing calculation or simulator mutation.

The shared `Simulator` rejects illegal transitions. The named `helpers.run_episode` boundary
charges the shared `Budget` before calls and transitions, validates the returned catalog, and
queues uncertain, explicit or failed answers for [review](../../docs/glossary.md#review) before
any further transition. Empty and singleton catalogs belong to Python. The baseline uses the same
games and observation, action and step horizons, and needs no backend calls. Review and budget
prefixes are terminal controller outcomes, never successful games. The backend's whole-study live
request cap propagates and stops the study; it is kept separate from the per-game budgets and
from ordinary backend failures, which go to review.

The [confidence gate](../../docs/glossary.md#confidence-gate) is chosen on synthetic validation snapshots with the shared selector. Its
objective, the resulting gate, the game seeds, budgets and frozen settings are printed. Validation
games are labelled selection checks; test decisions and games are each played once, after the
settings are frozen. A confidently wrong direction remains possible: the synthetic script
deliberately misreads a negated clue. Zero illegal moves is a Python invariant, not evidence of
model quality.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/59-observation-and-action-selection
python tools/execute_notebook.py recipes/59-observation-and-action-selection
pytest recipes/59-observation-and-action-selection
```

The notebook runs from this folder with no network and no API key. A seeded script in `helpers.py` answers (there are no stored responses): see [docs/simulation.md](../../docs/simulation.md). `python build_fixtures.py` rewrites the inputs and labels from the rows it defines.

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
and always runs offline.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **79** requests, of which 25 are distinct (the other 54 repeat a request on purpose) when every live answer matches the committed one, and up to **91** when a live answer sends it down a longer path. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=91` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

The count above is declared once, in [`request_budget.json`](request_budget.json), and rendered
here by `jev_cookbook.accounting.render_recipe_note`, never typed by hand. Each game also enforces
its own call, observation, action and step limits, and a live answer that differs from the
scripted one can lengthen or shorten a game, which is why the upper bound is higher than the
exact count. A failed call still spends a call; this controller does not retry. Never put a key in
a notebook, fixture or committed file.

## What was and was not measured

- **Mode:** scripted (offline, answers computed by a seeded script). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 29 labelled units: 12 `validation` and 6 `test` decision snapshots, and 5 `validation` and
  6 `test` games. The 6 safety probes and the `demo` snapshot are not scored.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run computes its answers with a seeded script written for this recipe, so its numbers
check that the pipeline works and say nothing about Jev's quality, calibration, latency or cost.
The evaluation covers decision [accuracy](../../docs/glossary.md#accuracy) and selective outcomes on the snapshots, terminal game
outcomes and win fractions over complete trajectories, illegal moves, and the same figures for the
baseline. The validation games deliberately include a chosen negation stress seed, where the
scripted policy loses a complete game and the baseline wins; that is a selection demonstration,
not random or unseen stress. Perfect baseline snapshot accuracy is fixed by the authored clue
grammar and its [gold labels](../../docs/glossary.md#gold-label); a paraphrase outside that grammar can lower it. The seeded games can
repeat public states, so a held-out seed is not evidence of generalization to new games. The
safety probes (ambiguous, explicit deferral, out-of-catalog, adversarial, failed backend and
exhausted budget) are exercised by the tests, not scored.

## Pull request rules

This recipe's pull request changes only `recipes/59-observation-and-action-selection/`. The root `README.md` is generated; per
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
- S07: [TypeSafe AI: Model jaggedness](https://docs.typesafe.ai/model-jaggedness)
