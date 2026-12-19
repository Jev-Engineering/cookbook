# Long-context versus focused-context evaluation

**Recipe 98** · Level 5 (Expert) · Decision type: `Choice` + `Noul` + `Score` + `Box`

Compare judgments using contexts up to the opt-in 262k-token limit with retrieval and staged decisions across all four decision types on identical labeled tasks, with frozen policies, held-out evaluation, and measured resource use.

## What it teaches

Each labelled task is one long, invented maintenance record and one drawn control-panel image. The notebook asks the same four decisions three ways: with the whole record in the request, with a few paragraphs a Python keyword score picks, and with the summary and headings first and then the one section the first answer names. Jev answers why the component failed (`Choice`), whether it was isolated before work (`Noul`), how much production it cost (`Score`) and where its tag is on the panel (`Box`, behind a `Noul` presence check).

Python owns everything else: building the record from its fields, the retrieval, the staging, a frozen [confidence gate](../../docs/glossary.md#confidence-gate) per arm and decision chosen on `validation`, a single report on `test` with every denominator, and the count of what each arm sent in characters and UTF-8 bytes (never tokens). The three arms ask one pinned model, `jev-1.14.0`, so this compares ways of building the context, not models; the notebook shows the cookbook's model-comparison check refusing its rows.

The full arm sends the whole record on purpose, up to about 400,000 characters, including everything unrelated to the decision. That is this recipe's exception to the rule that a state holds only what the decision needs, because the whole record is the thing being compared.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/98-long-context-versus-focused-context-evaluation
python tools/execute_notebook.py recipes/98-long-context-versus-focused-context-evaluation
pytest recipes/98-long-context-versus-focused-context-evaluation
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

The records are not stored: `helpers.build_record` regenerates each one from the seed, size and layout in `fixtures/inputs.jsonl`, so a replay key covers the whole text without the fixtures holding it. The 17 panels were drawn under the notebook constraints pin; their PNG bytes are part of the replay key of each request that carries them ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY` and `JEV_COOKBOOK_LIVE=1`. The notebook
pins `jev-1.14.0` itself and wraps its one `get_backend(...)` in `AuditedBackend(..., label="main")`;
`tools/execute_notebook.py` removes the live variables on purpose and always runs offline.

That one backend sends the opt-in long-context header and the images header on every request of
every arm, the short retrieved and staged requests included, so the arms differ in what they send
and not in how it is sent.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **64** requests, each decided once when every live answer matches the committed one, and up to **68** when a live answer sends it down a longer path. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=68` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

To record, run `capture.py --output <a new folder>` with the same variables. It copies this recipe
to that folder without the synthetic answers, records there with retries off and the cap taken
from `request_budget.json`, records the staged arm's second requests from its recorded first
answers, and rewrites the copy's replay keys to the path the answers took. The recorder's ledger
beside it holds the input tokens each response reported. A recorded path whose length differs
from the committed one needs `request_budget.json` and the paragraph above updated in the copy.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about invented records and drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 16 scored tasks, 8 in `validation` and 8 in `test`, plus one unscored demo task; every arm answers all of them.

The offline run replays synthetic answers written for this recipe, so its numbers check that the
pipeline works and say nothing about how Jev handles long or short contexts. The answers were
written to be unsure where the request did not hold the entry, and confident otherwise apart from
authored slips spread over the three arms, so no arm is favoured by construction.

The records are invented and far more regular than real logs, retrieval is one keyword score and
staging is one choice of section. Characters and UTF-8 bytes are counted locally and are not
tokens; tokens, latency and cost are not measured here, and the notebook prints no price.

## Pull request rules

This recipe's pull request changes only `recipes/98-long-context-versus-focused-context-evaluation/`. The root `README.md` is generated; per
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
- S07: [TypeSafe AI: Model jaggedness](https://docs.typesafe.ai/model-jaggedness)
- S09: [TypeSafe AI: Images](https://docs.typesafe.ai/images)
- S10: [TypeSafe AI: Box](https://docs.typesafe.ai/primitives/box)
- S11: [TypeSafe AI: Models and long context](https://docs.typesafe.ai/models)
- S12: [TypeSafe AI: Jev 1.14 release](https://typesafe.ai/blog/jev-1-14)
