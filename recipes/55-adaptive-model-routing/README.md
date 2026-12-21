# Adaptive model routing

**Recipe 55** · Level 5 (Expert) · `Choice` + `Score`

Jev supplies a task-family judgment and an independent complexity distribution in one request.
Python composes them, enforces request and session budgets, charges model switches and routes
refusals or exhausted work to an in-memory [review](../../docs/glossary.md#review) queue. A counterfactual evaluation compares
adaptive and session-sticky policies against both always-cheapest and always-strongest on the
same frozen traffic and accounting rules.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/55-adaptive-model-routing
python tools/execute_notebook.py recipes/55-adaptive-model-routing
pytest recipes/55-adaptive-model-routing
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/`.

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

If your matplotlib configuration sets
its own font, point `MATPLOTLIBRC` at matplotlib's default `matplotlibrc` first, so the committed
figure matches what CI draws.
`build_fixtures.py` regenerates synthetic data and refuses to replace recorded or unverified
response evidence without `--force`. Existing malformed, unreadable, undecodable, duplicate-key
or contradictory-provenance files are preserved unless that explicit override is supplied.
Inputs and labels are still regenerated before a response-file refusal; this is not an atomic
whole-directory operation. Never pass `--force` to evidence you intend to preserve.

## Declared assumptions and exact accounting

All names and numbers are invented. Credits, ticks and quality points are illustrative integer
units, not real prices, measured seconds or provider estimates. Quality is the assumed expectation
for a fabricated tier conditional on a fixture's **gold** complexity; no downstream response is
created or scored. The same table and fallback order apply to every policy.

| Tier or overhead | Credits | Ticks | Assumed quality: direct / combined / competing |
| --- | ---: | ---: | --- |
| sprout | 1 | 2 | 90 / 55 / 20 |
| branch | 3 | 4 | 94 / 82 / 55 |
| canopy | 6 | 7 | 96 / 92 / 85 |
| Each actual model switch within a session | +2 | +3 | No bonus |
| Adaptive/sticky judgment attempt | +1 | +1 | No bonus |
| Fixed-baseline routing | 0 | 0 | No semantic classifier needed |

The switch cache-miss charge is a **declared simulation assumption**, never measured provider
behavior. First turns, independent requests and same-tier turns have no switch charge. Separate
sessions retain separate history across interleaving. Failed proposals leave delivered-tier history
unchanged. Every turn has a 9-credit/11-tick cap; each session has 15 credits, 23 ticks and at most
3 delivered-service calls. An independent request receives its own session allowance. There are
no retries. The seed is 55, a fixed scenario version; routing is deterministic and uses no RNG.

Classifier overhead must fit before a modeled judgment is considered. Full service and switch
charges must fit both remaining caps before service is recorded. An unaffordable proposal tries
successively cheaper tiers, each with its own complete switch charge. When none fits, Python
records review and zero assumed quality. Explicit review and low-confidence judgments also record
review and consume only the affordable judgment overhead. Refused work is never a service action.
All actions carry `executed=False`. The only side-effect helper is `run_traffic`, shared by notebook
and tests; its queues, action logs and session ledger exist only in memory.

## Frozen evaluation and limits of the comparisons

There are 2 demo tasks, 8 validation tasks and 13 held-out test tasks. The test traffic consists
of 6 independent requests and 7 turns across 2 sessions. Every comparison prints N and says
**assumption-driven synthetic harness check**. Whole-traffic quality is the mean assumed points
with zero for review; cost and serial latency are totals including classifier and switch overhead.
Served counts mean simulated routing, not real completed work. The two baselines never use a
semantic judgment, so their routing and totals do not depend on any answer, while the adaptive
policies pay the explicit classifier charge. An independent request has no delivered-tier history,
so it incurs zero switch cost by design in all four policies. All receive identical traffic,
service table, caps and fallback rules.

Every gold-answerable task supplies its actual facts, notes or constraints in the request text.
Competing-constraint tasks also supply the exceptions and reconciliation hierarchy needed for a
concrete answer. No hidden document or prior session response supplies missing evidence. The
unavailable document and unavailable attachment remain explicit gold-review cases. These content
checks establish fixture consistency; they do not measure whether a model solves the tasks.

`select_confidence_threshold(..., min_coverage=0.75)` uses validation only. It forces at least 75%
[coverage](../../docs/glossary.md#coverage) on that confidence-only selection pool, and the
frozen threshold is 0.60. The notebook prints three different counts, each with its denominator
and its mode. The confidence-only filter retains 7 of 8 validation answers and 12 of 13 test
answers, and it counts the confident explicit review answers (v08 and t06) as retained. The usable
semantic proposals leave those out and need no budget yet, which gives 6 of 8 and 11 of 13. What
is actually served after request caps, session caps and the call limit is lower again and differs
by policy, with 10 of 13 for adaptive and 9 of 13 for sticky on the test traffic. Both defer t05,
whose tier choice is right but whose confidence is below the threshold, t06, an explicit review,
and t13, whose session has used its three service calls. Sticky also defers t09, because
keeping the earlier canopy tier leaves no budget for any service. The raw tier-choice
[accuracy](../../docs/glossary.md#accuracy) is printed over all answers, unfiltered. The frozen
dataclass and four prespecified policy definitions precede one-shot held-out access. There is no
policy search or tuning on test.
Adaptive follows the composed current proposal; sticky retains a sufficient previous tier.
Their differences are counterfactual accounting exercises, never manufactured Jev quality gains.

The always-cheapest baseline's zero switch charge is mechanically forced by a constant tier.
Zero overspend is mechanically forced by Python checks, for all finite tier/rubric answers.
Any full served count depends on these fixtures and budgets. No assumed tier quality equals 100.
Fixed-cheapest can route an underspecified task because it lacks a semantic refusal rule; its
assumed quality is zero on a gold-unanswerable task, even if it spends service resources.
This still does not establish safety or measure the utility of a human review. No perfect semantic result is designed into the data:
confidently wrong choices survive the frozen gate, and low confidence can defer a correct choice.

For fair counterfactuals, each semantic answer is collected once and reused across policy/mix
comparisons. Actual evaluation API requests are audited separately from hypothetical deployment
judgment attempts and service calls. Global live request-budget errors propagate and abort the
study; they are never swallowed as normal simulated service-budget exhaustion.

## Switch to live

The same question/state definitions support opt-in semantic inference. Install `.[live]`, set
`TYPESAFE_API_KEY`, `JEV_COOKBOOK_LIVE=1` and an explicitly pinned `JEV_COOKBOOK_LIVE_MODEL`, then
use Jupyter or the [response recorder](../../docs/live.md). Do not place credentials in files.
`tools/execute_notebook.py` deliberately always runs offline.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **23** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=23` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

A separately authorized real routing/evaluation study would record responses from actual tier
services, independent quality judgments or task outcomes, per-request elapsed timing, billed usage
and prices, cache events, failures and retries. Freeze catalog, selection settings, traffic,
request/session boundaries, budgets and fallback rules on validation; then record a fresh held-out
comparison under identical conditions, with model versions, capture dates and N. Include classifier
work and real switching/cache charges in that accounting. Publish only what those observations
support. Merely enabling live semantic inference here leaves the fabricated tier table unchanged
and produces **no real tier quality, latency or cost evidence**. No such run was recorded here.

Routing reasoning effort on a single model is a variant that avoids this example's model-switch
charge. [reasoning-router](https://github.com/robertn702/reasoning-router) is related external work
on per-step reasoning effort. Its published figures are not recipe results or fixture data. The
project is related reading only, not a dependency or a service this example installs or calls.

## What was and was not measured

**Mode:** synthetic replay of authored distributions. **Not measured live.** No model version or capture
date applies. N is 8 validation tasks for selection, 13 test tasks for comparison (6 independent,
7 session turns), plus 2 unscored demo tasks. All quality, latency and cost comparisons are
assumption-driven synthetic harness checks, even if a future semantic recording changes the
backend's mode. No real service, cache, quality, latency, cost or production outcome was measured.
What Jev's routing judgments would cost in money is **not measured in any mode**, whether the
semantic answers are synthetic, scripted, recorded or live. This recipe states no price for Jev,
and the credits in the table above are always illustrative assumptions of its own. The committed
outputs were produced without any live call, and a live run would make live semantic requests
while leaving the tier table and every credit assumed.

## Next steps

Read [model comparison and calibration](../50-model-comparison-and-calibration/), whose separation
of validation, frozen decisions and held-out reporting this recipe reuses with its own fixtures.

## Pull request rules

This recipe's pull request changes only `recipes/55-adaptive-model-routing/`. The root `README.md` is generated; per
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
