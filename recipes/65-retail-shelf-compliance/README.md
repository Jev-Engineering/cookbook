# Retail shelf compliance

**Recipe 65** · Level 3 (Intermediate) · Decision type: `Noul`

Compare shelf photographs with an approved planogram image using independent checks for misplaced or missing product groups while Python combines the findings.

## What it teaches

How to compare a shelf photograph with the bay's approved planogram using two independent `Noul` propositions, `misplaced_group` and `missing_group`, and combine the answers into a compliance finding in Python. Both questions go in one request per photograph, because neither needs the other's answer to be built, and each question carries the planogram inside its own instructions as an image reference, so the reference image is part of the question that is judged against it. Python owns the invented product range, the planogram of every bay, the [gold label](../../docs/glossary.md#gold-label) of every drawn photograph, and the two settings frozen on `validation`: a [business threshold](../../docs/glossary.md#business-threshold) per proposition with `select_threshold`, and one [confidence gate](../../docs/glossary.md#confidence-gate) with `select_confidence_threshold`. A photograph is found compliant, non-compliant (naming every issue), or goes to a simulated [review](../../docs/glossary.md#review) queue. The notebook measures what the gate, a band around one half, changes on each side of each threshold. The fixtures include fully compliant shelves, cosmetic differences only (a shadow, packages nudged within their slot, a package turned side-on, a new price on a tag), shelves with a misplaced and a missing group at once, and every combination of the two propositions. Every image is a drawing made by code and a stand-in for a store photograph.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/65-retail-shelf-compliance
python tools/execute_notebook.py recipes/65-retail-shelf-compliance
pytest recipes/65-retail-shelf-compliance
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the planograms and photographs in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images.

The notebook constraints below pin the stack that generated the images. The bytes of each image contribute to the request's replay key. Run `python recipes/65-retail-shelf-compliance/build_fixtures.py` from the root to regenerate the hand-written synthetic answers under the replay keys for the current questions. The script stops if a regenerated image differs from the committed file unless you pass `--overwrite-assets` ([image byte stability and regeneration](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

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
In live mode this notebook makes exactly **33** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=33` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## Image copies per request

Each request carries three image copies of two distinct images: the photograph once, in the state, and the bay's planogram once in each of the two questions' instructions. Every place a reference appears adds a copy, so the planogram is sent once per question that names it. Moving it to the state would send it once, for two copies a request, and [docs/vision.md](../../docs/vision.md) recommends that for an image several questions share; this recipe keeps it in the questions so that each proposition is stated against the planogram it compares with, and the notebook prints both counts. Over all 33 requests (one per photograph) that is 99 copies and 66 as the per-request distinct images summed over the requests, the `images` and `distinct_images` totals declared in `request_budget.json` and printed by the audit line at the end of the notebook. The profile also reports the maximum and summed per-request distinct and expanded file bytes.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 16 `validation` and 16 `test` photographs are scored; the 1 `demo` photograph shown up
  close carries no gold label and is in no metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, some of them deliberately wrong or unsure, so its numbers check that the pipeline works (the two selections, the composition rule, the gate measurement, the review queue and the request accounting) and say nothing about how Jev performs, or about how it reads real store photographs. The `validation` figures are a selection step: the gate's objective, `target_accuracy=1.0`, forces every `validation` answer at or above the gate onto the right side of its threshold, so every delivered `validation` finding is right by construction. The notebook evaluates the frozen rule once on `test`. It reports [coverage](../../docs/glossary.md#coverage) (the fraction of all shelf photographs that receive a finding), the review rate, [accuracy](../../docs/glossary.md#accuracy) among delivered findings and [risk](../../docs/glossary.md#risk). Risk is the fraction of delivered findings whose issue list differs from gold, including an incorrect finding of compliance. The notebook also reports counts for each proposition and shows what the gate changes on a probability grid and on the test photographs. Not measured live.

**Limits.** A `compliant` finding means that neither problem was read with confidence; it does not mean the shelf is right in every way. The fixtures do not test several failure modes you will meet on real shelves: a group that is only partly out of stock (every empty slot here is empty from end to end); a photograph taken at an angle or cropped so that a slot is out of frame (every photograph here shows the whole bay straight on); real packaging, where neighbouring groups can look alike; and a planogram that is itself out of date.

## Pull request rules

This recipe's pull request changes only `recipes/65-retail-shelf-compliance/`. The root `README.md` is generated; per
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

In the notebook's "Python's part" cell, change `TARGET_ACCURACY = 1.0` to `0.95`. Restart the kernel and run the whole notebook offline so the request audit starts empty. The confidence gate falls, because a lower target accuracy lets the gate admit lower confidences, so most of the `test` reviews become findings: the held-out coverage rises, and so does the risk among the delivered findings, because the shadow the gate was holding back (`t06`) is then delivered as a missing group.

To adapt the recipe to your own shelves, redefine `GROUPS`, `PLANOGRAMS` and `CHANGES` in `helpers.py` for your own range and bays, rewrite the shared context to name the differences that do not count in your stores, label your own `validation` photographs (including the look-alikes your stores produce, such as a shadow from a shelf above or a promotion tag), and keep one planogram image per bay.

Compare two screenshots with several `Noul` categories and a severity rubric in [Visual regression detection](../62-visual-regression-detection/), match products against reference images in [Visual SKU recognition](../69-visual-sku-recognition/), and see several `Noul` labels with a threshold per label in [Multiple topic labels](../06-multiple-topic-labels/).
