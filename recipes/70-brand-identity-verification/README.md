# Brand identity verification

**Recipe 70** · Level 2 (Easy) · Decision type: `Noul`

Compare a displayed logo or marketing asset with an approved reference image using bounded visual conformity checks and route uncertain results to [review](../../docs/glossary.md#review).

## What it teaches

How to compare a displayed marketing asset with a brand's approved reference image using three bounded `Noul` propositions, `colour_deviation`, `emblem_deviation` and `name_deviation`, and combine the answers into a conformity finding in Python. All three questions go in one request per asset, because none needs another's answer to be built, and each question carries the approved reference inside its own instructions as an image reference, so the reference image is part of the question that is judged against it. Python owns the invented mark, the [gold label](../../docs/glossary.md#gold-label) of every drawn asset, and the two settings frozen on `validation`: a [business threshold](../../docs/glossary.md#business-threshold) per proposition with `select_threshold`, and one [confidence gate](../../docs/glossary.md#confidence-gate) with `select_confidence_threshold`. An asset is found to conform, found not to conform (naming every deviation), or goes to a simulated review queue. The notebook measures what the gate, a band around one half, changes on each side of each threshold. The fixtures include conforming assets, cosmetic differences only (the mark drawn smaller, a busy layout, a darker asset, an asset out of focus), a sale sticker over part of the name, another brand's mark, and every combination of the three propositions. Every image is a drawing made by code, with an invented brand name, and a stand-in for a real marketing asset.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/70-brand-identity-verification
python tools/execute_notebook.py recipes/70-brand-identity-verification
pytest recipes/70-brand-identity-verification
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the approved reference and the displayed assets in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images.

The notebook constraints below pin the stack that generated the images. The bytes of each image contribute to the request's replay key. Run `python recipes/70-brand-identity-verification/build_fixtures.py` from the root to regenerate the hand-written synthetic answers under the replay keys for the current questions. The script stops if a regenerated image differs from the committed file unless you pass `--overwrite-assets` ([image byte stability and regeneration](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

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

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **35** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=35` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## Image copies per request

Each request carries four image copies of two distinct images: the displayed asset once, in the state, and the approved reference once in each of the three questions' instructions. Every place a reference appears adds a copy, so the reference is sent once per question that names it. Moving it to the state would send it once, for two copies a request, and [docs/vision.md](../../docs/vision.md) recommends that for an image several questions share; this recipe keeps it in the questions so that each check is stated against the reference it compares with, and the notebook prints both counts. Over all 35 requests (one per asset) that is 140 copies and 70 as the per-request distinct images summed over the requests, the `images` and `distinct_images` totals declared in `request_budget.json` and printed by the audit line at the end of the notebook. The profile also reports the maximum and summed per-request distinct and expanded file bytes.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 17 `validation` and 17 `test` assets are scored; the 1 `demo` asset shown up close
  carries no gold label and is in no metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The synthetic replay tests the selections, decision rule, gate measurement, review queue and request accounting. The `validation` figures are a selection step. With `target_accuracy=1.0`, every answer that clears the gate on that split falls on the correct side of its threshold, so every delivered finding there is right by construction.

After all settings are frozen, [coverage](../../docs/glossary.md#coverage) is the fraction of all scored `test` assets that receive a finding. The rest go to review. Among delivered findings, [accuracy](../../docs/glossary.md#accuracy) is the fraction that name exactly the gold deviations and [risk](../../docs/glossary.md#risk) is the fraction that miss or add any deviation. Both are undefined if every asset goes to review. The synthetic pipeline check delivers 13 of 17 findings. The extra emblem deviation on `t04` gives a risk of 1 in 13. The notebook also reports each proposition's counts at its threshold and measures what the gate changes on a grid and on the `test` assets.

**Limits.** A `conforms` finding means that none of the three bounded deviations was read with confidence; it does not mean the asset follows every rule in a brand guide. The fixtures do not test several failure modes you will meet with real assets: a mark stretched or squeezed out of proportion; a mark drawn too close to other elements (clear space); a colour only slightly off from the approved one (every recoloured part here changes to a clearly different colour); a photograph of a printed asset taken at an angle; a real logo with fine detail; and a mark with several approved variants.

## Pull request rules

This recipe's pull request changes only `recipes/70-brand-identity-verification/`. The root `README.md` is generated; per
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

## Next steps

In the notebook's "Python's part" cell, change `TARGET_ACCURACY = 1.0` to `0.95`. Restart the kernel and run the whole notebook offline so the request audit starts empty. The confidence gate falls, because a lower target accuracy lets the gate admit lower confidences, so most of the `test` reviews become findings: the held-out coverage rises, and so does the risk among the delivered findings, because the filled emblem the gate was holding back (`t09`) is then delivered as `conforms`.

To adapt the recipe to your own brand, redefine `APPROVED` and `CHANGES` in `helpers.py` for your own mark, keep one approved reference image per mark (or per approved variant), rewrite the shared context to name the differences that do not count in your assets, add a bounded proposition for any other rule your brand team checks (such as clear space around the mark), and label your own `validation` assets, including the look-alikes your channels produce, such as a mark printed small or a sale sticker.

Compare two screenshots with several `Noul` categories and a severity rubric in [Visual regression detection](../62-visual-regression-detection/), match products against reference images in [Visual SKU recognition](../69-visual-sku-recognition/), and see several `Noul` labels with a threshold per label in [Multiple topic labels](../06-multiple-topic-labels/).
