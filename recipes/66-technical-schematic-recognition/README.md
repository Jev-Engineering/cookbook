# Technical schematic recognition

**Recipe 66** · Level 2 (Easy) · Decision type: `Choice`

Identify a predefined circuit, wiring, or infrastructure symbol from a cropped schematic image, retaining an unknown outcome for ambiguous or unlisted symbols.

## What it teaches

How to name a symbol from a crop with a fixed legend and an explicit `unknown` outcome. Python owns
a legend of six common symbols, drawn by its own code (resistor, capacitor, open
switch, ground, junction and crossing), the crop itself (`helpers.cut_crop` widens the window an
upstream step proposed, cuts it from the sheet and brings it up to the API's minimum side) and the
[gold label](../../docs/glossary.md#gold-label), derived from what was drawn and what the crop shows of it. Jev answers one `Choice`
question whose options are the six symbols, each described in words, plus `unknown` for a symbol
the legend does not hold or a crop whose edge cuts off the part that tells two symbols apart.
Python then decides what the answer is worth: a symbol is delivered only when its confidence clears
a threshold frozen on `validation` with `select_confidence_threshold`, and every other answer,
every `unknown` included, goes to a simulated [review](../../docs/glossary.md#review) queue. That
includes all answers when validation yields no feasible cutoff. Every image is a drawing made by
code and a stand-in for a scanned drawing.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/66-technical-schematic-recognition
python tools/execute_notebook.py recipes/66-technical-schematic-recognition
pytest recipes/66-technical-schematic-recognition
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the 31 crops in `assets/`. `build_fixtures.py` draws each symbol on a larger sheet, cuts the crop with `helpers.cut_crop` and saves only the crop, and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers what applies here, loading images with `image_asset` and `image_reference`, preparing a crop for the image limits and counting the image copies a request carries; its Box and coordinate sections do not, because this recipe asks only a `Choice` question.

The notebook constraints below pin the stack that generated the images. The bytes of each crop
contribute to the replay key of the request that carries it. Run
`python recipes/66-technical-schematic-recognition/build_fixtures.py` from the root to regenerate the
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

Each request carries one image copy of one distinct image: the crop, once, in the state. The
criteria describe the symbols in words, so they add no image. Over all 31 requests that is 31
copies, and 31 as the per-request distinct images summed over the requests, the `images` and
`distinct_images` totals declared in `request_budget.json` and printed by the audit line at the
end of the notebook. The notebook also reports the per-request file bytes and checks every crop's
sides against the image limits.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 14 `validation` and 16 `test` examples are scored; the 1 `demo` example shown up close
  carries no [gold label](../../docs/glossary.md#gold-label) and is in no metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about crops drawn for it, some
of them deliberately wrong or unsure, so its numbers check that the pipeline works (the crop, the
threshold selection, the rule, the review queue and the request accounting) and say nothing about
how Jev performs, or about how it reads real schematics. The `validation` figures are a selection
step. When the policy delivers at least one validation answer, its objective forces
[accuracy](../../docs/glossary.md#accuracy) among delivered answers to 1.0000 and
[risk](../../docs/glossary.md#risk), the fraction of delivered answers that are wrong, to 0.0000. If every answer goes to review, both rates are
undefined. On `test`, one stored answer names an unlisted battery as a `capacitor` with enough
confidence to clear the gate, so the replay shows a wrong answer delivered as well as wrong answers
caught. Not measured live.

## Pull request rules

This recipe's pull request changes only `recipes/66-technical-schematic-recognition/`. The root `README.md`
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

Pipeline exercise: in the notebook's validation step, change `target_accuracy=1.0` to `0.8`.
Restart the kernel and run the whole notebook offline so the request audit starts empty. Watch the
frozen threshold, which a lower target can only lower or leave unchanged, and the held-out
[coverage](../../docs/glossary.md#coverage), the fraction of all scored examples that receive an answer, and [risk](../../docs/glossary.md#risk) on `test`. In
this committed synthetic replay coverage rises, from 10 to 12 of 16 answers delivered, and risk
rises, from 1 of 10 delivered answers wrong (`t08`) to 3 of 12 (`t07`, `t08` and `t16`). That
describes this replay only, not a rule for other data. It is a pipeline check on synthetic answers,
not a statement about how Jev performs. Compare the word criteria here with
the reference-image criteria in [Visual SKU recognition](../69-visual-sku-recognition/), and follow
the simulated review pattern in [Abstention and review queues](../38-abstention-and-review-queues/).
