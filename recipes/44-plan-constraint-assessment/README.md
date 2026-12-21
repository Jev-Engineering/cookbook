# Plan constraint assessment

**Recipe 44** · Level 4 (Advanced) · Decision type: `Noul`

Evaluate each candidate plan against individual user constraints so deterministic policy can reject ineligible plans and route unresolved judgments to [review](../../docs/glossary.md#review).

## What it teaches

A candidate plan carries four of the user's own constraints — budget, timeline, vendor, data handling — and Jev answers one independent `Noul` per (plan, constraint) pair, all four together in one request: does the plan violate this one constraint? Python never asks the model to weigh the four against each other. Two of the four, budget and timeline, are comparisons of quantities, not judgments: whether the cost is over the limit and whether the completion falls after the deadline are computed in Python (`budget_check`, `timeline_check`) from the plan's structured cost, limit and ISO dates, and Jev is sent only the named bucket ("over the limit", "after the deadline" and their opposites), never a date or an amount. TypeSafe says Jev reads dates as text and cannot reliably judge whether two numbers are near each other. Those two propositions are therefore pure readbacks of a fact Python already holds; they stay in the request so every plan keeps four independent propositions through one shared multi-label evaluation, and Jev's own judgment is the other two, vendor and data handling, which are about prose. A deterministic rule in `helpers.py` composes the four answers into exactly one of three outcomes: `ineligible` the moment any one constraint is confidently flagged as violated, whatever any other constraint's own confidence is doing; `review` when nothing is a confirmed violation but at least one judgment is not confident enough to trust; `eligible` only when every constraint is both confidently resolved and confidently clear. The recipe's named hard case — a plan that satisfies every constraint but one — makes that precedence concrete: one confident violation is always enough, however clean the other three read. A [confidence gate](../../docs/glossary.md#confidence-gate) on a Noul is measured here, not derived: the band around 0.5 is exact algebra, but whether it actually changes an outcome depends on how the composition wires it in, so the notebook sweeps a 401-point grid through the real rule, with and without the gate, and reports what changed.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/44-plan-constraint-assessment
python tools/execute_notebook.py recipes/44-plan-constraint-assessment
pytest recipes/44-plan-constraint-assessment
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

Each example in `fixtures/` (the `demo` plans and the `validation` and `test` sets) is decided once,
and the stored answer is reused wherever it is shown again.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **35** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=35` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic. A recorded recipe
  would replace this line with the model the API returned and the capture date or dates.
- **N:** 15 `validation` and 15 `test` plans are scored (30 total; the 5 `demo` plans are
  shown but never scored).

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays 35 hand-written (synthetic) requests with synthetic answers, some wrong
on purpose: a confidently wrong `test` answer slips through the frozen gate as a wrongly-approved
plan (`t09-adversarial-data`), two confidently wrong answers wrongly reject clean plans
(`t12-falsepositive-vendor`, `t13-falsepositive-budget`; the budget one is a synthetic misread of a check Python computed correctly), and two low-confidence plans go to
review regardless of which way their [gold label](../../docs/glossary.md#gold-label) actually falls. Both are gated on the `budget`
readback of a bucket Python computed exactly, and so is the third gated plan, the validation plan
`v13-gated-clear`. The probability for `v14-gated-violation` sits on the band's lower edge at
0.47, so it passes the gate and resolves `ineligible`. No answer about prose (vendor or data handling) is gated in these fixtures, so the review path is
exercised without showing a judgment Jev would be unsure of when the computed buckets are used
directly. The plan prose Jev reads still carries qualitative budget and timeline remarks ("on
track", "some risk of a small overage"), with no raw date or amount, some of which contradict the
computed bucket. The [business thresholds](../../docs/glossary.md#business-threshold), the
confidence gate and its measured (not derived) effect on outcomes, the per-constraint [precision](../../docs/glossary.md#precision)
and [recall](../../docs/glossary.md#recall), the plan-level [coverage](../../docs/glossary.md#coverage), [accuracy](../../docs/glossary.md#accuracy) and [risk](../../docs/glossary.md#risk), the named hard case, and the three
zero-request baseline comparisons are all checks that the pipeline works; they say nothing about
how Jev performs, how fast it is, or what it costs. Plan-level coverage counts eligible and
ineligible decisions as a fraction of all plans. Risk is the fraction of those decisions that
disagree with gold. Plans sent to review count only in the coverage denominator.

The coverage/risk plot compares `reject_all`, the mechanism and `approve_all` as separate,
unconnected policy points. They use different decision rules rather than successive thresholds
of one rule. `always_review` is printed but excluded from the plot because it answers nothing,
so its risk is undefined. The points compare each policy at its own coverage; the notebook also
scores `reject_all` on the same plans the mechanism answers for an equal-coverage comparison.

## Pull request rules

This recipe's pull request changes only `recipes/44-plan-constraint-assessment/`. The root `README.md` is generated; per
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
