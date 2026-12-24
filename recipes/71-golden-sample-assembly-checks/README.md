# Golden-sample assembly checks

**Recipe 71** · Level 2 (Easy) · Decision type: `Score`

Score an assembly photograph against rubric levels illustrated by good and defective reference examples so Python can identify candidates for inspection.

## What it teaches

The reference-first pattern for an ordered rubric. Python owns a four-level rubric for an invented
bracket assembly, from a build that is wrong at its core to one that matches the golden sample, and
defines every level in words. It builds one `Score` question whose criteria each hold a reference
image of an assembly at that level, inserted with `image_reference`: the golden sample and one
defective example for each lower level. Jev compares the query image in the state against those
references and answers with a probability for each level and a confidence. Python decides what the
answer is worth: a confident rating at the top level passes, a confident rating below it puts the
assembly on an inspection list, and an answer below a confidence threshold frozen on `validation`
with `select_confidence_threshold` goes to a simulated [review](../../docs/glossary.md#review)
queue. That includes every answer when validation yields no feasible cutoff. Each reference in the
criteria travels with every request, so the notebook reports the image copies (one query image plus
the four references) and encoded bytes of each request. Every image is a drawing made by code and a
stand-in for an inspection photograph.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/71-golden-sample-assembly-checks
python tools/execute_notebook.py recipes/71-golden-sample-assembly-checks
pytest recipes/71-golden-sample-assembly-checks
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

The committed images were written under the notebook constraints pin (the install in the paragraph below). To redraw them, run `python build_fixtures.py --overwrite-assets` under that pin (without the flag it refuses a file whose bytes differ, even with the same pixels): the PNG bytes are part of the replay key of each request that carries a picture ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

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

Each request carries five image copies of five distinct images: the query image once, in the
state, and the four reference images once each, in the question's criteria (a reference in criteria
goes with every call). Over all 31 requests that is 155 copies, and 155 as the per-request distinct
images summed over the requests (5 times 31), the `images` and `distinct_images` totals declared in
`request_budget.json` and printed by the audit line at the end of the notebook. The run itself uses
35 different image files, four references and 31 queries, which the notebook counts from the
content-hash asset keys beside the `image_request_profile` totals. The profile also reports the
maximum and summed per-request distinct and expanded file bytes.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 14 `validation` and 16 `test` examples are scored; the 1 `demo` example shown up close
  carries no [gold label](../../docs/glossary.md#gold-label) and is in no metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, some
of them deliberately wrong or unsure, so its numbers check that the pipeline works (the reference
images in the criteria, the threshold selection, the rule, the inspection list, the review queue
and the request accounting) and say nothing about how Jev performs, or about how it reads real
inspection photographs. The `validation` figures are a selection step. When the policy decides at
least one validation answer, its objective forces [accuracy](../../docs/glossary.md#accuracy) among
decided answers to 1.0000 and [risk](../../docs/glossary.md#risk) to 0.0000 by construction.
Risk is the fraction of accepted ratings that miss the gold level, even when the inspection
decision stays the same. If every answer goes to review, both rates are undefined. On `test` the notebook
reports exact agreement with the gold levels, agreement within one level and the mean absolute
error of the expected score, each with its denominator, beside the rule's [coverage](../../docs/glossary.md#coverage),
accuracy and risk. Coverage is the share of all test assemblies that pass or go on the
inspection list. Assemblies sent to review remain in the denominator. Not measured live.

## Pull request rules

This recipe's pull request changes only `recipes/71-golden-sample-assembly-checks/`. The root `README.md` is generated; per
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

In the notebook's validation step, change `target_accuracy=1.0` to `0.9`. Restart the kernel and
run the whole notebook offline so the request audit starts empty. Compare held-out coverage and the
defective assemblies that pass. Compare the reference images in `Choice` criteria in
[Visual SKU recognition](../69-visual-sku-recognition/) with the ordered levels here, and follow the
simulated review pattern in [Abstention and review queues](../38-abstention-and-review-queues/).
