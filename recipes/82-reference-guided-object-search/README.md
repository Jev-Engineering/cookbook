# Reference-guided object search

**Recipe 82** · Level 3 (Intermediate) · Decision type: `Box` + `Noul`

Locate a particular product on a cluttered shelf or workbench using its reference photo in the instructions, with an independent presence check before accepting the rectangle.

## What it teaches

How to find one particular product on a cluttered shelf from its reference photo. One request carries the shelf picture in the state and the product's reference photo in the instructions of three questions: a `Noul` question asks whether the product is on the shelf, a second `Noul` question asks whether exactly one item matches it, and a `Box` question asks where it is. Python owns the decision: a `Box` answer always returns a rectangle, even when nothing matches, so the rectangle is used only when both `Noul` answers say yes with confidence above a gate chosen on `validation`; otherwise the capture is an absence or goes to [review](../../docs/glossary.md#review).

Each instruction that names an image adds a copy of it to the request, so every request here carries four image copies of two distinct images: the scene once and the reference photo three times. The audit line at the end of the notebook counts them beside the request count.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/82-reference-guided-object-search
python tools/execute_notebook.py recipes/82-reference-guided-object-search
pytest recipes/82-reference-guided-object-search
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

The committed images were recreated under the notebook constraints pin (the install in the paragraph below) with `python build_fixtures.py --overwrite-assets`: the PNG bytes are part of the replay key of each request that carries a picture ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY`, `JEV_COOKBOOK_LIVE=1` and
`JEV_COOKBOOK_LIVE_MODEL=jev-1.14.0`; then open `notebook.ipynb` from this folder in Jupyter (not a dependency
of this repository), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). `tools/execute_notebook.py` removes those variables on purpose
and always runs offline.

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

The Box question needs the pinned `jev-1.14.0` model: the live backend refuses any other model for a Box, including the moving aliases and every other versioned ID, before anything is sent.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **25** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=25` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->


## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 11 `validation` and 12 held-out `test` scenes; the 2 `demo` scenes are not scored.

The offline run replays synthetic answers written for this recipe, about images drawn for it, so its numbers check that the pipeline works. The scenes are invented shelves. The catalog contains eight invented products. Each request asks for one of six target products. The other two, BRIBUX and TIRIZEX, appear only as shelf clutter. How well a model tells a product from a one-feature look-alike in real photographs, and Jev's latency, token use and cost, are unmeasured.

## Next steps

Continue with [`69-visual-sku-recognition`](../69-visual-sku-recognition/), which puts reference photos in a `Choice` question's criteria, or [`77-visual-browser-element-locator`](../77-visual-browser-element-locator/), which gates a `Box` answer on a screenshot with several Companion Noul questions.

## Pull request rules

This recipe's pull request changes only `recipes/82-reference-guided-object-search/`. The root `README.md` is generated; per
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
- S10: [TypeSafe AI: Box](https://docs.typesafe.ai/primitives/box)
- S11: [TypeSafe AI: Models and long context](https://docs.typesafe.ai/models)
- S12: [TypeSafe AI: Jev 1.14 release](https://typesafe.ai/blog/jev-1-14)
