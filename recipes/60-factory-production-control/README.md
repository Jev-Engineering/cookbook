# Factory production control

**Recipe 60** · Level 5 (Expert) · Decision type: `Choice` + `Noul` + `Score`

Select bounded production goals and recovery actions from structured factory state while a Factorio-style simulator executes predefined action templates and measures throughput, stalls, and resource use.

## What it teaches

A seeded production line runs in Python. A smelter turns ore into plates and an assembler
turns plates into gears. Each window starts with a shift note. One request asks four independent
questions about it. A `Choice` selects a production goal, two `Noul` statements flag a jammed
belt and lost power, and a `Score` rates the severity of the reported problem.

Python inspects a subsystem only when its `Noul` reaches its threshold and the severity is
urgent. When both flags fire, Python checks the belt before the power feed, subject to the
inspection budget. Each confirmed fault can then prompt a separate, dependent request for a
repair template. That request needs the report from the inspection.

Python owns every count, buffer level, legality check, budget and transition. The plan request
excludes the seed, hidden schedule and labels. Only an inspection can reveal the cause of a
fault in a later repair request.

The shared `Simulator` refuses any action outside the predefined templates, the shared `Budget`
bounds calls, inspections and repairs in each run, and uncertain, explicit, out-of-catalog and
failed answers go to the [review](../../docs/glossary.md#review) queue. A deferred goal still lets
Python inspect what the plan answers flag and changes only that window's production goal to
`balanced`. A deferred repair leaves the repair to the operator and keeps the goal that was
accepted. A failed plan request, or one the calls budget cannot pay for, has no answers to read,
so that window runs `balanced` with no inspection. The same resolver queues each deferred scored
snapshot from answers already requested, so reviewing a snapshot costs no further request. The
backend's whole-study live request cap propagates and stops the study.

The [confidence gate](../../docs/glossary.md#confidence-gate) on both `Choice` questions and a
[business threshold](../../docs/glossary.md#business-threshold) for each `Noul` are chosen on
synthetic validation data with the shared selectors, and the objectives and frozen settings are
printed. Test snapshots are decided once and each test seed is run once per policy, after the
settings are frozen. The baseline is a fixed schedule that ignores the note, inspects after any
stalled window and applies the first listed repair, with the same seeds and limits. Runs are
compared by gears shipped, stalls, ore and machine power used, ticks lost to inspections and
faults left open. A confidently wrong reading remains possible. The script deliberately misreads a
note about a jam that was already cleared and an inspection report that negates a jam.

For each snapshot group, [coverage](../../docs/glossary.md#coverage) is the fraction of
all snapshots the resolver answers. A `review` counts as a deferral even if it clears the gate.
[Risk](../../docs/glossary.md#risk) is the fraction of answered snapshots with a wrong choice.
It is undefined when the resolver answers none.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/60-factory-production-control
python tools/execute_notebook.py recipes/60-factory-production-control
pytest recipes/60-factory-production-control
```

The notebook runs from this folder with no network or API key. A seeded script in
`helpers.py` answers each request. See [docs/simulation.md](../../docs/simulation.md).
`python build_fixtures.py` writes only the inputs and labels. It leaves any existing
response file untouched.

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
In live mode this notebook makes exactly **122** requests, of which 51 are distinct (the other 71 repeat a request on purpose) when every live answer matches the committed one, and up to **176** when a live answer sends it down a longer path. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=176` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

The upper bound reserves the full call allowance for every simulated run, including the demo.
The inspection limit can stop a run from using that entire allowance.
The count above is declared once, in [`request_budget.json`](request_budget.json), and rendered
here by `jev_cookbook.accounting.render_recipe_note`, never typed by hand. Each run also enforces
its own call, inspection and repair limits, and a live answer that differs from the scripted one
can add or remove an inspection and its repair request, which is why the upper bound is higher
than the exact count. A failed call still spends a call; this controller does not retry. Never put
a key in a notebook, fixture or committed file.

## What was and was not measured

- **Mode:** scripted (offline, answers computed by a seeded script). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 42 labelled units: 13 `validation` and 8 `test` plan snapshots, 6 `validation` and 4
  `test` repair snapshots, and 5 `validation` and 6 `test` runs. The 6 safety probes and the
  `demo` snapshot are not scored.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run computes its answers with a seeded script written for this recipe, so its numbers
check that the pipeline works and say nothing about Jev's quality, calibration, latency or cost.
The evaluation covers goal and repair [accuracy](../../docs/glossary.md#accuracy) of the raw
choices, then the [coverage](../../docs/glossary.md#coverage), answered-subset accuracy, [risk](../../docs/glossary.md#risk) and
queued deferrals of what the resolver actually answered on the snapshots. The confidence gate is
chosen on the raw validation choices, where an explicit `review` counts as a choice, so the
resolved figures can differ from the ones the gate was chosen on. The raw risk and coverage curve
is labelled raw in the same way. The evaluation also covers [precision](../../docs/glossary.md#precision),
[recall](../../docs/glossary.md#recall) and [F1](../../docs/glossary.md#f1) for each `Noul` at its frozen threshold,
severity level agreement, and per-run gears shipped, stalls, ore and power used, inspection
downtime, failed repairs, faults left open and illegal templates, with the same figures for the
baseline. Following the note's instruction to save ore trades gears for ore, so fewer gears is not
by itself a worse plan. The validation seeds were chosen to cover the hard cases, including the
cleared-jam note the script misreads; they are not a random sample, and seeded runs repeat note
wordings, so a held-out seed is not evidence of generalization. Zero illegal templates is a Python
invariant, not evidence of model quality. The safety probes (ambiguous, explicit deferral,
out-of-catalog, adversarial, failed backend and exhausted budget) are exercised by the tests, not
scored.

## Pull request rules

This recipe's pull request changes only `recipes/60-factory-production-control/`. The root `README.md` is generated; per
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
