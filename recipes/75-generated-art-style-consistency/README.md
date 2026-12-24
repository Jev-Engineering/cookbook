# Generated-art style consistency

**Recipe 75** · Level 2 (Easy) · Decision type: `Score`

Score a generated illustration against separate art-direction criteria illustrated by a supplied moodboard, using explicit rubric levels and retaining each criterion score.

## What it teaches

One `Score` per art-direction criterion, each illustrated by its own moodboard tile. Python owns an
invented art direction with three criteria (the palette, a clean flat surface, and rounded shapes)
and builds one four-level `Score` question per criterion, every level described in words that stand
on their own. Each criterion's moodboard tile goes into that question's instructions with
`image_reference`, so a question sees the one tile that illustrates it, and the three independent
questions share one request about the illustration in the state. Python keeps every criterion's
score, gates each one with a confidence threshold frozen on `validation` with
`select_confidence_threshold`, and composes a verdict: `on_brief`, `revise` (naming the criteria
below the art direction) or a simulated [review](../../docs/glossary.md#review) when a criterion it needs
is withheld. Every image is a drawing made by code and a stand-in for a generated illustration.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/75-generated-art-style-consistency
python tools/execute_notebook.py recipes/75-generated-art-style-consistency
pytest recipes/75-generated-art-style-consistency
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`: three moodboard tiles, one per criterion, and 27 illustrations. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers what applies here, loading images with `image_asset` and `image_reference` and counting the image copies a request carries; its Box and coordinate sections do not, because this recipe asks only `Score` questions.

The notebook constraints below pin the stack that generated the images. The bytes of each image,
the tiles in the instructions included, contribute to the request's replay key. Run
`python recipes/75-generated-art-style-consistency/build_fixtures.py` from the root to regenerate
the hand-written synthetic answers under the replay keys for the current questions. The script
stops if a regenerated image differs from the committed file unless you pass `--overwrite-assets`.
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
and always runs offline. A live run asks the same three questions with the same tiles.

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **27** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=27` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## Image copies per request

Each request carries four image copies of four distinct images: the illustration once, in the
state, and each of the three moodboard tiles once, in the instructions of the one question it
illustrates. Over all 27 requests that is 108 copies, and 108 as the per-request distinct images
summed over the requests (4 times 27), the `images` and `distinct_images` totals declared in
`request_budget.json` and printed by the audit line at the end of the notebook. The run itself uses
30 different image files, three tiles and 27 illustrations. The notebook also counts, without
sending it, the alternative of the whole moodboard in every question: 10 copies of the same four
distinct images per request.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 13 `validation` and 13 `test` examples are scored, each on three criteria; the 1 `demo`
  example shown up close carries no [gold label](../../docs/glossary.md#gold-label) and is in no
  metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, some
of them deliberately wrong or unsure, so its numbers check that the pipeline works (the tiles in the
instructions, the per-criterion gates, the composed verdict, the review queue and the request
accounting) and say nothing about how Jev performs, or about how it judges real artwork. The
`validation` figures are a selection step. Each gate’s objective forces every delivered validation
level to match gold. Because each verdict rests only on delivered levels, this forces
[accuracy](../../docs/glossary.md#accuracy) among delivered validation verdicts to 1.0000 and
[risk](../../docs/glossary.md#risk) to 0.0000 whenever the rule delivers a verdict. Risk is the
share of those verdicts that disagree with the gold decision for the whole illustration.
If every illustration goes to review, both rates are undefined. Not measured live.

## Pull request rules

This recipe's pull request changes only `recipes/75-generated-art-style-consistency/`. The root `README.md` is generated; per
the generated-README exception in
[CONTRIBUTING.md](../../CONTRIBUTING.md#the-generated-readme-exception), a designated integration
worker regenerates it **inside this same pull request**, after this branch is handed over, by
updating against current `main` and running `tools/render_catalog.py`; it is never regenerated by
a separate pull request, and this recipe's own builder never runs the renderer. While this recipe
remains unpublished and that integration step has not yet run, `Catalog (README is current)` is
expected to be red on its pull request, which is not a defect to fix here; once the catalog is
regenerated for it, the check turns green and stays that way. No sentence anywhere in this
folder states or implies Jev's real quality, latency, or cost: every number above is a synthetic
pipeline check. The full contract is [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Sources

- S02: [TypeSafe AI: Primitives (Questions)](https://docs.typesafe.ai/primitives)
- S03: [TypeSafe AI: Confidence](https://docs.typesafe.ai/confidence)
- S09: [TypeSafe AI: Images](https://docs.typesafe.ai/images)
- S11: [TypeSafe AI: Models and long context](https://docs.typesafe.ai/models)
- S12: [TypeSafe AI: Jev 1.14 release](https://typesafe.ai/blog/jev-1-14)

## Next steps

In the notebook's `helpers.choose_gates` call, change `target_accuracy=1.0` to `0.8`. Restart the
kernel and run the whole notebook offline so the request audit starts empty, and watch held-out
[coverage](../../docs/glossary.md#coverage) and risk change. Coverage is the share of all
test illustrations that receive `on_brief` or `revise`. Compare the single text rubric in
[Response clarity scoring](../03-response-clarity-scoring/) with the three image-illustrated
rubrics here, and the reference images in a question's criteria in
[Visual SKU recognition](../69-visual-sku-recognition/) with the tiles in each question's
instructions here.
