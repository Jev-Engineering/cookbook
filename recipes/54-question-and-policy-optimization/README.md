# Question and policy optimization

**Level 5 (Expert)** · `Choice` + `Noul` + `Score`

**Mode:** synthetic, offline replay of fabricated variant-specific answers. **Not measured live.**

## What it teaches

Optimize supplied question wording, option criteria and verbal Score rubrics with a finite Python search. A [Choice](../../docs/glossary.md#choice) supplies a support route from fixed options, a [Noul](../../docs/glossary.md#noul) states whether the message contains a single actionable request, and a [Score](../../docs/glossary.md#score) describes the available evidence. Python combines them, fits a [confidence gate](../../docs/glossary.md#confidence-gate) on validation, freezes every variant's policy and the selected winner, and compares them once on test. `needs_review`, insufficient evidence and uncertain answers become simulated [review](../../docs/glossary.md#review) notes; no ticket changes.

The candidates in `variants.json` are external fixture inputs, reproduced by `build_fixtures.py`; neither the model nor the optimizer invents variants. Every input/variant uses one request containing the independent judgments. No question requires another answer, so no dependent follow-up call is needed. The replay key includes the question definitions: changing wording without corresponding recorded responses produces a fixture miss.

The fixture sample contains 8 validation and 8 test messages plus 1 unscored demonstration, with 2 question variants. The bounded search scores 8 business-policy configurations and at most 64 observed-confidence candidates, using at most 16 validation requests. It walks the grid in the catalog's order with no random step, so it uses no seed; its actual charges and trial ledger are printed. Confidence thresholds come from the shared `select_confidence_threshold` helper with `target_accuracy=0.8`; Noul cuts and Score floors come from the declared finite grid. Utility rewards correct accepted routes, penalizes accepted mistakes twice as much, and charges a quarter unit for review. This illustrative objective can overfit validation.

The baseline uses the broad wording and preregistered first business-policy settings, with its confidence gate fitted by the same procedure. The comparison reuses identical held-out answers for policies sharing a variant. Each frozen variant sees identical messages, labels and request allowance. The selected synthetic variant has a validation advantage but makes confident held-out mistakes; no perfect or guaranteed improvement is claimed.

Test inputs and labels belong to a separate `Holdout` controller. Search receives validation-only rows, labels and answers, with no controller, file path or backend capability. Early test access fails; after freezing, one comparison consumes the controller even if a request fails. SHA256 fingerprints before and after search detect mutation of test inputs, labels and candidate definitions; the canonical frozen configuration detects policy changes. Tests exercise those failures and a successful final comparison. This is application data-flow isolation for trusted recipe code, not an operating-system sandbox for malicious Python. A digest alone cannot prove that data was never read.

## Run it offline

From the repository root, after `pip install -e '.[dev,ml]'`:

```bash
python recipes/54-question-and-policy-optimization/build_fixtures.py
python -m jev_cookbook.fixtures validate recipes/54-question-and-policy-optimization
python -m pytest -q recipes/54-question-and-policy-optimization/tests
python tools/execute_notebook.py recipes/54-question-and-policy-optimization
```

Committable outputs require Python 3.14 and `.github/constraints-notebooks.txt`, as described in [development](../../docs/development.md). The committed outputs come from that offline execution; the helper tests check the functions separately and do not stand in for running the notebook.

## Switch to live

<!-- request-budget:begin -->
In live mode this notebook makes exactly **34** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=34` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

The paragraph above is generated from `request_budget.json`. The notebook uses `get_backend` with the same state and question builders offline and live. Live mode requires `JEV_COOKBOOK_LIVE=1`, `TYPESAFE_API_KEY`, a pinned `JEV_COOKBOOK_LIVE_MODEL`, and the optional live extra; see [live mode](../../docs/live.md). The ordinary executor always strips live settings. No live call is part of this recipe's source checks.

## Produce real recorded results later

Start a new study with independently labeled, representative validation and held-out data and freeze the external candidate catalog, search objective, budgets and split hashes before making calls. With explicit authorization to send those inputs and spend the finite allowance, use the [response recorder](../../docs/live.md) to capture each required request with the identical `build_state` and `build_questions` functions. Keep its request ledger outside `fixtures/`; store only recorded responses with the returned model version and capture date. Record validation first, select and freeze, then unlock and record test once. Do not inspect test to revise wording or thresholds; iteration requires a fresh holdout.

Replay and validate that recorded study, execute the notebook genuinely, and report only its held-out sample with N, returned model version and dates. The generator refuses to replace recorded or unverified response evidence without `--force`. Existing malformed, unreadable, undecodable, duplicate-key or contradictory-provenance files require that explicit override. Inputs and labels are still rewritten from `ROWS` before a refusal (as is `variants.json`); this protects response evidence, not a whole-directory atomic operation. A live run without recorded responses yields no reportable result. No real recorded results, Jev quality, latency or cost measurements are reported here.

## What was and was not measured

All stored distributions were written to exercise the harness. Numerical comparisons are pipeline checks of those fabricated answers, not evidence about either wording's model behavior. The composed rule’s [coverage](../../docs/glossary.md#coverage) is the share of all messages in the split that receive a route. Messages sent to review stay in the denominator even if the Noul or Score rule has already ruled out a route. A validation selective [accuracy](../../docs/glossary.md#accuracy) at its upper bound can arise because the target and the sparse fixture confidence ordering isolate correct rows; changing a retained answer to a confident error can reduce it. Held-out results use the composed rule, including Noul and Score review branches, and show explicit denominators.

## Pull request rules

This recipe's pull request changes only `recipes/54-question-and-policy-optimization/`. The root `README.md` is generated; per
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
- S06: [TypeSafe AI: Cookbooks](https://docs.typesafe.ai/cookbooks)

## Related reading and next steps

[S02: primitives](https://docs.typesafe.ai/primitives), [S03: confidence](https://docs.typesafe.ai/confidence), and [S06: cookbooks](https://docs.typesafe.ai/cookbooks) motivate typed judgments, composition and empirical gates. [TypeWright](https://github.com/Jev-Engineering/TypeWright) describes a compiler approach that freezes typed decision programs after bounded search and policy fitting. It is related reading only, with no dependency, installation, service call or performance figure used here.

Read [abstention and review queues](../38-abstention-and-review-queues/) for the validation-freeze pattern. For another experiment, supply independently authored wording and new labeled data, keep the same fixed labels and scale length, and begin a new study with a fresh holdout.
