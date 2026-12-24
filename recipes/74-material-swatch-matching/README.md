# Material swatch matching

**Recipe 74** · Level 2 (Easy) · Decision type: `Choice`

Match a textile, paint, flooring, or material photograph to a controlled collection of visual swatches, with no-match and uncertain outcomes for appearance ambiguity.

## What it teaches

Matching a material photograph to a controlled collection of swatches. Python owns a fixed
collection of six invented swatches (two textiles, two paints and two floorings) and builds one
`Choice` question over it. Each swatch option's criteria hold that swatch's reference image,
inserted with `image_reference`, beside two outcome options in words only: `no_match` (a material
the collection does not hold, or no sample at all) and `uncertain` (two swatches agree with every
feature the photograph shows, because soft focus blurs away the one texture that separates them).
No option or criterion states a colour as a number: a colour reaches Jev only as the pixels of a
reference image. Jev compares the query image in the state against every reference and answers
with the option, a probability for each and a confidence. Python decides what the answer is worth:
a swatch or `no_match` is delivered only when its confidence clears a threshold frozen on
`validation` with `select_confidence_threshold`, and every other answer goes to a simulated
[review](../../docs/glossary.md#review) queue. That includes all answers when validation yields no
feasible cutoff. The fixtures show the same material under warm, cool and dim light, on a table and
in soft focus. Each reference in criteria travels with every request, so the notebook reports the
encoded bytes and image copies (one query image plus the six references) for each request. Every
image is a drawing made by code and a stand-in for a photograph of a material sample.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/74-material-swatch-matching
python tools/execute_notebook.py recipes/74-material-swatch-matching
pytest recipes/74-material-swatch-matching
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`: six reference images, one per swatch, and 31 query images. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers what applies here, loading images with `image_asset` and `image_reference` and counting the image copies a request carries; its Box and coordinate sections do not, because this recipe asks only a `Choice` question.

The notebook constraints below pin the stack that generated the images. The bytes of each image,
including the references in the criteria, contribute to the request's replay key. Run
`python recipes/74-material-swatch-matching/build_fixtures.py` from the root to regenerate the
hand-written synthetic answers under the replay keys for the current question. The script stops if
a regenerated image differs from the committed file unless you pass `--overwrite-assets`.
[Image byte stability and regeneration](../../docs/synthetic-images.md#byte-stability-and-regeneration)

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
In live mode this notebook makes exactly **31** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=31` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## Image copies per request

Each request carries seven image copies of seven distinct images: the query image once, in the
state, and the six reference images once each, in the question's criteria (a reference in criteria
goes with every call). Over all 31 requests that is 217 copies, and 217 as the per-request distinct images summed over the
requests (7 times 31), the `images` and `distinct_images` totals declared in `request_budget.json` and
printed by the audit line at the end of the notebook. The run itself uses 37 different image files, six
references and 31 queries, which the notebook counts from the content-hash asset keys beside the `image_request_profile` totals.
The profile also reports the maximum and summed per-request distinct and expanded file bytes.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 14 `validation` and 16 `test` examples are scored; the 1 `demo` example shown up close
  carries no [gold label](../../docs/glossary.md#gold-label) and is in no metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, some
of them deliberately wrong or unsure, so its numbers check that the pipeline works (the reference
images in the criteria, the threshold selection, the rule, the review queue and the request
accounting) and say nothing about how Jev performs, or about how it reads real photographs of
materials. The `validation` figures are a selection step. When the policy delivers at least one
validation answer, its objective forces [accuracy](../../docs/glossary.md#accuracy) among
delivered answers to 1.0000 and [risk](../../docs/glossary.md#risk) to 0.0000. Risk is the fraction
of delivered matches and `no_match` answers that disagree with the gold label. If every answer
goes to review, both rates are undefined. Not measured live.

## Pull request rules

This recipe's pull request changes only `recipes/74-material-swatch-matching/`. The root `README.md`
is generated; per the generated-README exception in
[CONTRIBUTING.md](../../CONTRIBUTING.md#the-generated-readme-exception), a designated integration
worker regenerates it **inside this same pull request**, after this branch is handed over, by
updating against current `main` and running `tools/render_catalog.py`; it is never regenerated by a
separate pull request, and this recipe's own builder never runs the renderer. While this recipe
remains unpublished and that integration step has not yet run, `Catalog (README is current)` is
expected to be red on its pull request, which is not a defect to fix here; once the catalog is
regenerated for it, the check turns green and stays that way. No sentence anywhere in this folder
states or implies Jev's real quality, latency, or cost: every number above is a synthetic pipeline
check. The full contract is [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Sources

- S02: [TypeSafe AI: Primitives (Questions)](https://docs.typesafe.ai/primitives)
- S03: [TypeSafe AI: Confidence](https://docs.typesafe.ai/confidence)
- S09: [TypeSafe AI: Images](https://docs.typesafe.ai/images)
- S11: [TypeSafe AI: Models and long context](https://docs.typesafe.ai/models)
- S12: [TypeSafe AI: Jev 1.14 release](https://typesafe.ai/blog/jev-1-14)

## Next steps

In the notebook's validation step, change `target_accuracy=1.0` to `0.8`. Restart the kernel
and run the whole notebook offline so the request audit starts empty. Watch held-out [coverage](../../docs/glossary.md#coverage)
and risk rise. Coverage is the share of all test photographs that receive a swatch or `no_match`.
Compare this collection with the product catalogue in
[Visual SKU recognition](../69-visual-sku-recognition/), which uses the same reference-image
criteria, and follow the simulated review pattern in
[Abstention and review queues](../38-abstention-and-review-queues/).
