# Visual UI state identification

**Recipe 73** · Level 2 (Easy) · Decision type: `Choice`

Classify a cropped UI component as selected, disabled, active, hovered, error, or unknown using visual examples in each choice criterion.

## What it teaches

Visual examples inside every `Choice` criterion, applied to interface states. Python draws an
invented settings panel, crops one button out of it and owns the button's gold state. It builds one
`Choice` question over the five states this use case names, `selected`, `disabled`, `active`,
`hovered` and `error`, each option's criteria holding an example image of a button in that state
inserted with `image_reference`, plus `unknown` in words only for a component in none of them. Python
also owns the crop size: a cropped button is far below the API's 280-pixel minimum side, so
`helpers.prepare_crop` scales every crop up to the image limits, the examples included. Jev answers
with the option, a probability for each and a confidence. Python decides what the answer is worth:
`unknown` always goes to a simulated [review](../../docs/glossary.md#review) queue, and a listed state
is delivered only when its confidence clears a threshold frozen on `validation` with
`select_confidence_threshold`. When validation yields no feasible cutoff, no state is delivered
and every answer goes to review.
The fixtures hold three hard cases: states the legend does not list (`default`,
`loading`, `focused`, all gold `unknown`), `hovered` against `active`, which differ only in fill and
border, and `tight` crops that keep no context around the button. Every image is a drawing made by
code and a stand-in for a screenshot.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/73-visual-ui-state-identification
python tools/execute_notebook.py recipes/73-visual-ui-state-identification
pytest recipes/73-visual-ui-state-identification
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`: five example images, one per listed state, and 31 cropped components. `build_fixtures.py` draws those images with `helpers.render_crop` and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers what applies here, preparing an image for the API's size limits, loading images with `image_asset` and `image_reference` and counting the image copies a request carries; its Box and coordinate sections do not, because this recipe asks only a `Choice` question.

The notebook constraints below pin the stack that generated the images. The bytes of each image,
including the examples in the criteria, contribute to the request's replay key. Run
`python recipes/73-visual-ui-state-identification/build_fixtures.py` from the root to regenerate the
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

Each request carries six image copies of six distinct images: the cropped component once, in the
state, and the five example images once each, in the question's criteria (an example in criteria
goes with every call). Over all 31 requests that is 186 copies, and 186 as the per-request distinct images summed over the
requests (6 times 31), the `images` and `distinct_images` totals declared in `request_budget.json` and
printed by the audit line at the end of the notebook. The run itself uses 36 different image files, five
examples and 31 components, which the notebook counts from the content-hash asset keys beside the `image_request_profile` totals.
The profile also reports the maximum and summed per-request distinct and expanded file bytes.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 14 `validation` and 16 `test` examples are scored; the 1 `demo` example shown up close
  carries no [gold label](../../docs/glossary.md#gold-label) and is in no metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, some
of them deliberately wrong or unsure, so its numbers check that the pipeline works (the crop and its
scaling, the example images in the criteria, the threshold selection, the rule, the review queue and
the request accounting) and say nothing about how Jev performs, or about how it reads real
interfaces. The `validation` figures are a selection step. When the policy delivers at least one
validation answer, its objective forces [accuracy](../../docs/glossary.md#accuracy) among
delivered answers to 1.0000 and [risk](../../docs/glossary.md#risk) to 0.0000. Risk is the fraction
of delivered states that mislabel the cropped button. If every answer
goes to review, both rates are undefined. Not measured live.

## Pull request rules

This recipe's pull request changes only `recipes/73-visual-ui-state-identification/`. The root `README.md`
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
and risk rise. Coverage is the share of all test crops that receive a listed state.
Compare the example images in criteria here with the product references in
[Visual SKU recognition](../69-visual-sku-recognition/), read a whole screen for an error in
[Screenshot error-state recognition](../61-screenshot-error-state-recognition/), and follow the
simulated review pattern in [Abstention and review queues](../38-abstention-and-review-queues/).
