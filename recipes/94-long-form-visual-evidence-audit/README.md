# Long-form visual evidence audit

**Recipe 94** · Level 4 (Advanced) · Decision type: `Noul`

Compare inspection photographs with individual statements in an extended report or maintenance history using opt-in long context while Python preserves evidence provenance and [review](../../docs/glossary.md#review) outcomes.

## What it teaches

How to check one statement in a long inspection report against a photograph and against the rest of the report. Jev answers three independent `Noul` propositions in one request: the photograph shows the stated condition, the photograph contradicts it, and another entry records it as observed. Python owns everything else: it generates the report from a seed, checks that the photograph is of the right asset and was taken during the campaign the report covers, gates each answer on a certainty threshold chosen on `validation`, combines the answers into `photo_supported`, `contradicted`, `report_only` or `review`, and keeps what each proposition was checked against beside a simulated finding or review item.

The reports are generated to targets of 40,000 to 160,000 characters and come out between 40,002 and 160,115. The size of every request is counted in characters and UTF-8 bytes, never in tokens. The backend sets `long_context=True`, which sends the experimental long-context header in a live run only ([S11](https://docs.typesafe.ai/models)). The fixtures cover contradicting photographs and statements supported only by another report entry. That entry sits at the midpoint of a report generated to 160,000 characters in t05 and at E-0764 of 1,697, about 45% of the way through by entry count, in t09.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/94-long-form-visual-evidence-audit
python tools/execute_notebook.py recipes/94-long-form-visual-evidence-audit
pytest recipes/94-long-form-visual-evidence-audit
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

The images were drawn under the notebook constraints pin (the install in the paragraph below). The PNG bytes are part of the replay key of each request that carries a picture, so after a change to the drawing run `python build_fixtures.py --overwrite-assets` under that pin ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY` and `JEV_COOKBOOK_LIVE=1`; then open `notebook.ipynb` from this folder in Jupyter (not a dependency
of this repository), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). `tools/execute_notebook.py` removes those variables on purpose
and always runs offline.

The notebook pins `jev-1.14.0` itself, so `JEV_COOKBOOK_LIVE_MODEL` is not used here; an explicit model takes precedence over it.

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

The notebook also passes `long_context=True`, so every request carries the experimental long-context header.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **25** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=25` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 12 `validation` statements and 12 `test` statements, three propositions each; one demo statement is not scored.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, so its numbers check that the pipeline works. Request sizes are characters and UTF-8 bytes, which are not tokens; tokens, latency and cost are not measured, and a character count or an offline run does not show a long-context inference. No run here compares long context with the default limit. The set is one kind of pump, two kinds of statement and generated five-day reports; it does not cover real photographs, real maintenance records or adversarial text.

## Pull request rules

This recipe's pull request changes only `recipes/94-long-form-visual-evidence-audit/`. The root `README.md` is generated; per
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
- S09: [TypeSafe AI: Images](https://docs.typesafe.ai/images)
- S11: [TypeSafe AI: Models and long context](https://docs.typesafe.ai/models)
- S12: [TypeSafe AI: Jev 1.14 release](https://typesafe.ai/blog/jev-1-14)
