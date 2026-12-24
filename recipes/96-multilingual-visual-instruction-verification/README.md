# Multilingual visual instruction verification

**Recipe 96** · Level 4 (Advanced) · Decision type: `Choice`

Classify whether synthetic drawings of signage support instructions across languages, comparing pinned Jev 1.13 and 1.14 versions on identical labeled tasks with an uncertain outcome.

## What it teaches

How to ask one `Choice` question over one drawn picture of a door sign and one instruction, and how to put the identical labelled tasks to two pinned model versions without ever pooling their answers. Python owns the option list (`supports`, `contradicts` and `uncertain`, the fallback this use case names), every word drawn on a sign and every instruction (English, Russian and Greek, often mixed), the [gold label](../../docs/glossary.md#gold-label) of every drawing, and the rule that acts on the answer: `supports` or `contradicts` is delivered only when its confidence clears a [confidence gate](../../docs/glossary.md#confidence-gate) frozen on `validation` with `select_confidence_threshold`, and every `uncertain` answer goes to a simulated [review](../../docs/glossary.md#review) queue, as does every answer the gate withholds.

Python also owns the comparison lanes (`helpers.ARMS`, checked by `helpers.check_arms`): the `jev-1-14` lane asks for `jev-1.14.0` and is the one lane built with `get_backend`, so it alone switches to live calls; the `jev-1-13-saved` lane asks for `jev-1.13.0`, replays saved answers from `fixtures/responses-jev-1.13.0.json` and is declared `replay_only`, so it makes no request in any mode. A moving alias such as `jev-latest`, a model outside the pinned IDs and two lanes asking for the same model are refused before anything is decided, and `jev_cookbook.vision.model_comparison` refuses to call the result a model comparison until both lanes hold answers recorded from the model each requested. The comparison rows come from `helpers.lane_row`, which reads all 25 results of a lane rather than the demo alone. It takes the returned model and capture date from the answers, sums the reported tokens, leaves latency and cost unmeasured, and refuses a lane whose answers name more than one model or date, or whose mode contradicts them. An exploratory live lane is refused too, and a withheld comparison is printed without stopping the notebook. Each lane has its own threshold, its own figures with N, its own source label and its own line in the request audit. The fixtures include signs that contradict the instruction, signs in a language the instruction does not match, partly hidden signs and signs about something else.

Every picture is a drawing made by code in the project's own 5 by 7 bitmap capitals. A synthetic image of blocky capitals tests the pipeline; it does not show how either model version reads real signage or photographs in Russian, Greek or any other language. The sign wording and the instructions were written for this recipe and have not been reviewed by a native reader.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/96-multilingual-visual-instruction-verification
python tools/execute_notebook.py recipes/96-multilingual-visual-instruction-verification
pytest recipes/96-multilingual-visual-instruction-verification
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

To redraw the images, run `python build_fixtures.py --overwrite-assets` from this folder under the notebook constraints pin (the install in the paragraph below): the PNG bytes are part of the replay key of each request that carries a picture, so a redrawn picture means new replay keys ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)). The script refuses to replace either responses file once it holds a recorded answer.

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

The live arm's model is pinned in `helpers.py` as `jev-1.14.0`, so `JEV_COOKBOOK_LIVE_MODEL` is not used here; an explicit model takes precedence over it.

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **25** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=25` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like. Declared replay-only lanes (`jev-1-13-saved` 25) count logical replay calls separately; they make no live requests and add nothing to the live total or cap. Their source labels describe saved answers, not new inference.
<!-- request-budget:end -->


Switching to live changes the backend of the live-capable lane and nothing else; the saved lane keeps replaying its own file. Never put a key in a notebook or a fixture.

## What was and was not measured

- **Mode:** synthetic in both lanes (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic. Neither `jev-1.14.0` nor `jev-1.13.0` has been called for this recipe.
- **N:** 12 `validation` and 12 `test` examples are scored in each lane, the same examples in both; the 1 `demo` example shown up close carries no [gold label](../../docs/glossary.md#gold-label) and is in no metric.
- **Latency and cost:** not measured for either lane.
- **Input tokens:** none measured in the committed replay, because every answer is written. A recorded lane would report only the usage its own responses carry, summed over its 25 requests, and shows no number where a response left usage out.

A recorded recipe states the model version the API returned, the capture date and N for every number it reports, per lane, here and in the notebook. A saved lane's answers keep the date they were captured and are never presented as new inference.

The offline run replays synthetic answers written for this recipe, about images drawn for it, some of them deliberately wrong or unsure in each lane, and on different examples, so its numbers check that the pipeline works (each lane's threshold selection, the rule, the review queue, the comparison checks and the request accounting) and say nothing about how either model version performs or how it reads signage in any language. A difference between the two lanes' figures is a difference between two sets of written answers. The `validation` figures are a selection step: with the target of 1.0 that the notebook uses, when a lane's policy delivers at least one validation answer, its objective forces [accuracy](../../docs/glossary.md#accuracy) among delivered answers to 1.0000 and [risk](../../docs/glossary.md#risk) (the fraction wrong among delivered answers on that split) to 0.0000. A lower target does not force that. Not measured live.

## Pull request rules

This recipe's pull request changes only `recipes/96-multilingual-visual-instruction-verification/`. The root `README.md` is generated; per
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
