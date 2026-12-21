# Citation verification

**Recipe 30** · Level 3 (Intermediate) · Decision type: `Choice`

Check each answer claim against its cited passage and flag unsupported or contradicted claims while Python verifies citation identifiers.

## What it teaches

Python resolves a claim's citation (a document id and a section number) against a small, fixed
corpus before any request is made; a citation that does not resolve is flagged for correction
without ever reaching Jev. For a citation that does resolve, one `Choice` named `relation` asks
how the passage it names relates to the claim: `supported`, `unsupported`, or `contradicted`,
adapted from TypeSafe's citation-checking cookbook (S06). Python composes the result: a confident
`supported` claim is kept as cited, a confident `unsupported` or `contradicted` claim is flagged
for correction, and an unconfident answer goes to a person instead. The evaluation scores both
the raw judgment, over the claims that reached Jev, and the composed, claim-level outcome over
every claim, resolved or not, including per-class [precision](../../docs/glossary.md#precision), [recall](../../docs/glossary.md#recall) and [F1](../../docs/glossary.md#f1) for the `unsupported`
and `contradicted` classes.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/30-citation-verification
python tools/execute_notebook.py recipes/30-citation-verification
pytest recipes/30-citation-verification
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

Only the claims in `fixtures/` whose citation resolves to a real passage are asked about; Python
decides the claims whose citations never resolve without asking a question. Each asked claim is
decided once, and the stored answer is reused wherever it is shown again.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **33** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=33` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers). Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded recipe names
  the model the API returned and the date or dates the answers were captured.
- **N:** 19 `validation` and 19 `test` claims are scored (40 in the fixtures; the 2 `demo`
  claims are shown in the notebook but never scored).

The offline run replays 40 invented claim/citation pairs with hand-written (synthetic) answers for
the 33 whose citation resolves, several wrong on purpose, including two wrong *and* confident on
`test` (`t-c5-wrong`, `t-u3-wrongpassage`). Both errors pass the frozen
[confidence gate](../../docs/glossary.md#confidence-gate).
[Risk](../../docs/glossary.md#risk) is the fraction of decided claims with a wrong verdict.
[Coverage](../../docs/glossary.md#coverage) is the fraction of all claims in a split that
receive a verdict. Both measures include the claims Python marks `unsupported` because
their citations do not resolve. The notebook also reports rates for resolved citations alone.
These measures, [accuracy](../../docs/glossary.md#accuracy), flag/keep agreement and per-class
precision/recall/F1 check that the pipeline works. They say nothing about how Jev performs,
how fast it is, or what it costs. This recipe has no recorded fixtures.

## Pull request rules

This recipe's pull request changes only `recipes/30-citation-verification/`. The root `README.md`
is generated; per the generated-README exception in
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
- S06: [TypeSafe AI: Cookbooks](https://docs.typesafe.ai/cookbooks) — the citation-checking
  pattern (`https://docs.typesafe.ai/cookbooks/citation_check`) is the closest worked example: a
  single `Choice` question that decides whether a section supports, contradicts, or says nothing
  about a claim. This recipe's question is designed from it directly (same question shape,
  closely related option wording), widening the third option from "says nothing" to this use
  case's own `unsupported`, and adding the citation-identifier resolution stage in front of it
  that the cookbook's own pattern (string-matching a quote, or treating an unmatched one as
  fabricated) does not need, since every claim here cites a section rather than quoting one.
