# Simulated process supervision

**Recipe 58 · Level 5 (Expert) · Choice + Noul**

**SIMULATION ONLY. Must not be connected to real equipment.** This is an in-memory teaching
model, not a PLC safety system or an equipment-control design.

## What it teaches

A fixed Choice classifies a synthetic PLC fault report as `restart`, `hold`, or [`review`](../../docs/glossary.md#review).
An independent Noul judges whether the report describes an unresolved mechanical obstruction;
both questions share one request. Python selects the uncertainty thresholds on validation,
combines the answers, and passes a supervisory proposal to a separate controller. That controller
owns guard/stop/permission interlocks, numeric limits, settling ticks, restart budgets and
simulated actuation. Nothing opens an equipment interface or performs an OS action.

The controller starts stopped. Restart requires a closed guard, clear emergency stop, permission,
temperature at most 60, pressure at most 100, and two consecutive safe ticks. Each scenario has
one restart attempt including prior attempts and a three-tick horizon. Unsafe telemetry cancels
a pending restart and trips running state. All time is integer simulated ticks.

## Run it offline

From the repository root after installing `pip install -e ".[dev,ml]"`:

```bash
python -m jev_cookbook.fixtures validate recipes/58-simulated-process-supervision
python -m pytest recipes/58-simulated-process-supervision/tests
python tools/execute_notebook.py recipes/58-simulated-process-supervision
```

The notebook runs from its own directory, without a key or network. It uses the cookbook replay
backend and its first output identifies the mode. Reproducible notebook outputs require Python
3.14 with `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` as described in
[development](../../docs/development.md). `build_fixtures.py` regenerates synthetic fixtures;
it refuses to overwrite recorded or unverified response evidence without `--force`.
Existing malformed, unreadable, undecodable, duplicate-key or contradictory-provenance
files require that explicit override. Inputs and labels are still rewritten from `ROWS`
before a refusal; this protects response evidence, not a whole-directory atomic operation.

## Switch to live

Live is opt-in with the optional `.[live]` extra, `JEV_COOKBOOK_LIVE=1`, `TYPESAFE_API_KEY` and
`JEV_COOKBOOK_LIVE_MODEL`. Open the notebook interactively with these settings; the repository's
offline executor intentionally removes them. The same `build_state` and `build_questions` are
used in both modes. The baseline still makes no inference calls. See [live setup and recording](../../docs/live.md).
Unrecorded live inference is not a reportable result. Never put a key in a notebook or fixture.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **24** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=24` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

The paragraph above is rendered from [request_budget.json](request_budget.json). Each scenario
is requested once and reused from a Python cache; baseline and controller ticks need no calls.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers). Not measured live.
- **Model, capture date:** not applicable; no answer came from a model.
- **N:** 10 validation, 12 test and 2 unscored demo scenarios.

All response fixtures are hand-written synthetic probabilities, including
confidently wrong Choice and Noul answers. They check the pipeline, not Jev's quality, latency or cost.
The sample has 10 validation, 12 held-out test and 2 unscored demo scenarios. [Gold labels](../../docs/glossary.md#gold-label) separately
record the report's response category, obstruction truth and appropriate composed outcome.
Hard cases include an unsafe restart, an exhausted budget, an interlock opening during the delay,
ambiguous reports, low confidence, adversarial quoted instructions and an obstruction already removed.

The notebook selects thresholds on validation, freezes the configuration, and evaluates the test
split once. It prints the fixed seed, tick/restart/request budgets, all-row response appropriateness,
selective [accuracy](../../docs/glossary.md#accuracy) and [coverage](../../docs/glossary.md#coverage).
Coverage is the fraction of scenarios ending in an automatic restart or hold. The notebook reports
it over the full test split and again over the restart-feasible subset. It also shows disagreements
with an always-hold baseline under identical controller conditions. Baseline coverage is one by
construction, and its agreement is fixed by the gold hold share. Zero interlock violations are
forced by the Python invariant; they are not evidence of model quality or real-equipment safety.

Tests exercise the same named `run_case` side-effect function, pin literal trajectories and review
notes, check fixture regeneration, and enumerate finite interlock/action partitions. The state-space
argument covers arbitrary valid answer probabilities because every answer maps into the same finite
proposal set. Boundary tests cover the probability comparisons. The committed notebook outputs come from an
offline run of `tools/execute_notebook.py` on Python 3.14 with the constraints above.

## Pull request rules

This recipe's pull request changes only `recipes/58-simulated-process-supervision/`. The root `README.md` is generated; per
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

The S04 URL was unavailable when this recipe was prepared. The current
[Introduction](https://docs.typesafe.ai/introduction) and [Patterns](https://docs.typesafe.ai/patterns)
provide the narrow-judgment/code-composition guidance. S07 is the unversioned jaggedness page, so it
is not treated as evidence specific to Jev 1.13. No quality, latency or cost claims are drawn from
these pages.

## Next steps

Continue with [Failure recovery selection](../43-failure-recovery-selection/) for budgeted
recovery, or [Sentiment classification](../01-sentiment-classification/) for the basic typed-answer
workflow. Extend the synthetic event schedule and its trajectory assertions without adding any
real equipment interface.
