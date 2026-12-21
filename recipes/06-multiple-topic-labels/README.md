# Multiple topic labels

**Recipe 06** · Level 1 (Beginner) · Decision type: `Noul`

Tag customer feedback with every applicable topic by asking an independent yes-or-no question for each predefined label.

## What it teaches

Jev answers five independent `Noul` propositions over one piece of feedback, one per topic label in a fixed list Python builds (`"pricing"`, `"reliability"`, `"usability"`, `"support"`, `"feature_request"`), all sent together in a single request because they share the same state. Python turns the five yes-or-no answers into a tag set with a threshold chosen separately for each label, gates every label behind a shared [confidence gate](../../docs/glossary.md#confidence-gate) built from `|2p - 1|`, and sends anything it is not confident enough about to an explicit [review](../../docs/glossary.md#review) outcome instead of guessing. The notebook shows feedback that raises no topic, feedback that only looks like it raises one, and feedback that raises three at once, then evaluates the frozen rule with per-label [precision](../../docs/glossary.md#precision) and [recall](../../docs/glossary.md#recall), a micro and a macro [F1](../../docs/glossary.md#f1), and the share of examples tagged exactly right.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/06-multiple-topic-labels
python tools/execute_notebook.py recipes/06-multiple-topic-labels
pytest recipes/06-multiple-topic-labels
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

Each request carries all five labels' propositions together, so one request answers all five
yes-or-no decisions for an example rather than one request per label. The notebook decides each
example in `fixtures/` once and reuses the stored answer wherever it is shown again.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **40** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=40` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers). Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded recipe names the
  model the API returned and the date or dates the answers were captured.
- **N:** 19 `validation` and 19 `test` examples are scored (40 in the fixtures; the 2 `demo`
  examples are shown in the notebook but never scored). Each scored example carries five label
  decisions, so the per-label and pooled numbers in the notebook cover 95 (example, label) pairs
  per split.

The committed run replays 40 invented feedback messages with hand-written (synthetic) answers,
several wrong on purpose: five benign look-alikes (a feedback message that uses a word
associated with a label — `price` or `feature` — without actually raising that topic:
`v09-lookalike`, `v16-lookalike-wrong`, `t09-lookalike`, `t14-lookalike`,
`t16-lookalike-wrong`). The `"feature_request"` threshold, 0.82, is set high enough to correctly
leave `v16-lookalike-wrong`'s 0.80 untagged, but `t16-lookalike-wrong`'s 0.82 clears it anyway —
wrong *and* confident on `test` — and the same threshold costs a real feature request, `t18`, a
confident false negative two hundredths below it; plus six low-confidence crossover pairs on
`validation` that the shared confidence gate is chosen to catch. Its per-label precision and
recall, the micro and
macro F1, the exact-set match, and the [coverage](../../docs/glossary.md#coverage), [accuracy](../../docs/glossary.md#accuracy) and [risk](../../docs/glossary.md#risk) of the confidence gate check
that the pipeline works. Coverage is the fraction of all feedback–topic pairs for which the gate
accepts a yes or no decision. Risk is the fraction of those decisions that disagree with the
gold tags. These checks say nothing about how Jev performs, how fast it is, or what it costs.
This recipe has no recorded fixtures.

## Pull request rules

This recipe's pull request changes only `recipes/06-multiple-topic-labels/`. The root `README.md`
is generated: its catalog tables are regenerated inside this same pull request by a separate
integration worker, once this branch is handed over to them — never by the recipe builder's own
commits. While this recipe remains unpublished and that handover has not yet happened,
`Catalog (README is current)` is expected to be red on its pull request, which is not a defect to
fix here; once the catalog is regenerated for it, the check turns green and stays that way. No
sentence anywhere in this folder states or implies Jev's real quality, latency, or cost: every
number above is a synthetic pipeline check. The full contract is
[CONTRIBUTING.md](../../CONTRIBUTING.md).

## Sources

- S02: [TypeSafe AI: Primitives (Questions)](https://docs.typesafe.ai/primitives)
- S03: [TypeSafe AI: Confidence](https://docs.typesafe.ai/confidence)
- S07: [TypeSafe AI: Jev 1.13 jaggedness](https://docs.typesafe.ai/model-jaggedness/jev-1.13)
