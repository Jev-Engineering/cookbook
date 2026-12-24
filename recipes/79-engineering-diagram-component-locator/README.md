# Engineering diagram component locator

**Recipe 79** · Level 3 (Intermediate) · Decision type: `Box` + `Noul`

Check for and locate a specified valve, connector, or symbol on an engineering diagram while Python converts normalized box edges into a visible annotation.

## What it teaches

One request per drawing asks Jev two [Noul](../../docs/glossary.md#noul) statements, that the named component (a kind and a tag) is on the drawing and that exactly one symbol fits both, together with a `Box` for the rectangle around the symbol. A `Box` returns a rectangle even when the component is absent, so Python uses it only after both statements pass a [confidence gate](../../docs/glossary.md#confidence-gate) and the rectangle's own [confidence](../../docs/glossary.md#confidence) passes a second one; anything unsettled goes to [review](../../docs/glossary.md#review). Python then converts the normalized edges into pixels with the image's real size, draws the annotation and records it in a simulated markup log that never touches a real drawing.

The 26 diagrams are drawn for this recipe by `build_fixtures.py`: invented piping drawings, each laid out on two process lines with eight symbol slots (some left empty) that hold valves, gauges and flanges, with tags and a title block. That layout is in the picture; the request does not describe it. The [gold labels](../../docs/glossary.md#gold-label) are derived from the symbols that were drawn. The hard cases are an absent component with a near-tag symbol of the same kind, a look-alike next to the target, a target crossed by a signal line and a note, and a drafting error that repeats a tag. Both gates are chosen on `validation`, frozen, and reported once on `test` through the shared localization report, with [coverage](../../docs/glossary.md#coverage) (the share of all scored drawings answered with a rectangle or as absent, so drawings sent to review stay in the denominator), [accuracy](../../docs/glossary.md#accuracy) and [risk](../../docs/glossary.md#risk) (the share of answered drawings whose answer is wrong) beside a baseline that uses the Box alone. For both methods coverage uses all scored drawings, while accuracy and risk use each method's own answered set, and the baseline can answer only with a rectangle. Task success is reported separately. That baseline reads the same stored answer to the same three-question request and ignores its two Noul answers; it sends no second request. Each Noul is also scored on its own for accuracy among settled statements and abstention, on `validation` and on `test` separately. If validation offers no feasible cut for a gate (no drawings, or no gate at which every settled answer is right), that gate stays unfrozen and the drawings it would have settled go to review, never to a rectangle.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/79-engineering-diagram-component-locator
python tools/execute_notebook.py recipes/79-engineering-diagram-component-locator
pytest recipes/79-engineering-diagram-component-locator
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

The committed images were written under the notebook constraints pin (the install in the paragraph below) with `python build_fixtures.py --overwrite-assets`. Without the flag the script never rewrites a committed picture: a regenerated picture with different pixels is refused, and so is one with the same pixels but different bytes under that pin. On a noncanonical encoder, same pixels with different bytes keep the committed bytes, write nothing and record those bytes in the manifest. The PNG bytes are part of the replay key of each request that carries a picture ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook. The `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY`, `JEV_COOKBOOK_LIVE=1`; then open `notebook.ipynb` from this folder in Jupyter (not a dependency
of this repository), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). The notebook pins `jev-1.14.0` and sets the experimental images
header; each request carries its image once, in the state. `tools/execute_notebook.py` removes
those variables on purpose and always runs offline.

The notebook pins `jev-1.14.0` itself, so `JEV_COOKBOOK_LIVE_MODEL` is not used here; an explicit model takes precedence over it.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **26** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=26` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 12 validation drawings and 12 test drawings are scored; the two demonstrations are not.

The offline run replays synthetic answers written for this recipe, about images drawn for it, so its numbers check that the pipeline works and say nothing about Jev's quality, latency, token use or cost. The evaluation covers the presence and uniqueness rule, the Box gate, the pixel conversion and the simulated markup log on these drawings only; real engineering drawings carry far more symbols and annotation. Its simulated markup and review totals are synthetic pipeline checks too, and a live run withholds the test metrics and those totals until recorded evidence exists.

## Next steps

Continue with [`77-visual-browser-element-locator`](../77-visual-browser-element-locator/) or
[`38-abstention-and-review-queues`](../38-abstention-and-review-queues/).

## Pull request rules

This recipe's pull request changes only `recipes/79-engineering-diagram-component-locator/`. The root `README.md` is generated; per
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
