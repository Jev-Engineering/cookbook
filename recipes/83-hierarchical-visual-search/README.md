# Hierarchical visual search

**Recipe 83** · Level 4 (Advanced) · Decision type: `Choice` + `Box`

Select among Python-generated image tiles, retaining no-match and uncertain outcomes, then progressively localize a small target while Python maps the final rectangle back to the full image.

## What it teaches

A small red triangle hides somewhere on a busy 1200 x 880 picture, among look-alikes, or is not
there at all. Python cuts the picture into four overlapping tiles and asks one `Choice`: which
tile shows the whole target, `no_match` or `uncertain`. That answer is the presence check, so
Python never asks for a rectangle after `no_match` or `uncertain`. Only then does a second
request send the chosen tile alone for a coarse `Box`, and a third send an enlarged close-up
around it for the final `Box`. Each request is built from the answer before it.

Python owns everything between the requests: cutting the tiles, refusing a coarse rectangle that
touches an edge the tile shares with a neighbour (the target may be cut there), cutting and
scaling the close-up, and mapping the final rectangle through the close-up, the crop and the tile
back to the full picture with one exact `ImageTransform` chain. It also derives which tiles are
right from the [gold label](../../docs/glossary.md#gold-label)'s rectangle, never from a stored
answer. Every tile that shows the whole rectangle is right, which is one tile for most targets,
two for a target inside the seam between a pair, and all four for a target inside the central
square where the seams cross. `no_match` is right for an absent one. The hard cases are a target in no tile, a target across a seam between two tiles and
a very small target near a tile edge.

Two [confidence gates](../../docs/glossary.md#confidence-gate), one for the tile answer and one
for the final rectangle, are chosen on validation with `select_confidence_threshold` and frozen
before the test split is read once. Below a gate, or on `uncertain`, the picture goes to
[review](../../docs/glossary.md#review) with its reason. The notebook reports the tile stage's
[coverage](../../docs/glossary.md#coverage), [accuracy](../../docs/glossary.md#accuracy) and
[risk](../../docs/glossary.md#risk) from what the rule actually did, and one localization report
over every test picture, with every denominator printed.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/83-hierarchical-visual-search
python tools/execute_notebook.py recipes/83-hierarchical-visual-search
pytest recipes/83-hierarchical-visual-search
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws the 19 boards and the saved tiles and close-ups described next, and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)). [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

Python still cuts the tiles and close-ups from the boards on every run. Two PNG encoders can write different bytes for the same pixels, which changes the replay key. So the tiles and close-ups that the current scripted searches cut are also saved, once each, as synthetic image assets under `assets/derived/`. Each file is named from its size and its RGB pixels alone (`img-<width>x<height>.<digest>.png`) and has its own entry in `assets-manifest.json`. The entry names `draw_tile` or `draw_closeup` in `build_fixtures.py`, with the board's seed and target and the cut's geometry that rebuild it. The generator finds these cuts by running the real search rules on the boards in memory, and it checks every planned file before it saves any.

When a cut has the same pixels as a saved file, the request carries the saved file's bytes, so replay does not depend on the PNG encoder of the machine. On the canonical encoder, the Pillow the constraints install below pins with a classic zlib (see `bytes_are_canonical` in `jev_cookbook.synthetic_images`), the saved bytes must be exactly what that encoder writes. Another encoder, such as a Pillow linked to zlib-ng, may use a saved file only after it is checked to be an 8-bit RGB PNG with the same pixels.

A saved file whose pixels do not match its name is refused, and so are a 16-bit, transparent, corrupt or oversized file, a link that leaves the recipe folder, and a link whose target is missing, whether it is the file or a folder above it. None of them is replaced by a fresh encoding. A runtime cut with different pixels does not touch that file. It names another file, and if no file has been saved for that cut it is encoded fresh and nothing is written. On a noncanonical encoder a file with the right pixels but other compression is used as saved, while on the canonical encoder it is refused. The manifest is not read at run time.

The saved bytes cover only the current scripted searches. `build_fixtures.py` plans them from its scripted rows, not from `fixtures/responses.json` or any live request. A recorded answer can lead to a close-up that no scripted search cuts. It has no saved file, so the local encoder writes its bytes, and on another encoder its replay key can miss. The generator does not cut those close-ups and cannot rebuild their bytes from `responses.json`, which holds answers and keys but no images. The recorder saves answers without PNGs, and the generator refuses to replace recorded answers unless you force it with `--force`. Reproducing those exact requests elsewhere needs the actual request PNGs kept when recording. Nothing here does that, and running a search does not save these PNGs. This portability covers the committed scripted dataset only.

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY`, `JEV_COOKBOOK_LIVE=1` and
`JEV_COOKBOOK_LIVE_MODEL=jev-1.14.0`: the close-up step asks a Box question, and Box needs that
pinned model, so the live backend refuses `jev-latest` and `jev-preview` here. Then open
`notebook.ipynb` from this folder in Jupyter (not a dependency of this repository), or record
answers with the recorder described in [docs/live.md](../../docs/live.md).
`tools/execute_notebook.py` removes those variables on purpose and always runs offline.

Every picture's search stops as soon as a rule decides, after its first, second or third step,
so a live answer that differs from the committed one can lengthen or shorten the run. The first
step sends the four tiles, four image copies of four distinct images; each later step sends one
image, the chosen tile or the close-up. With the committed answers the whole notebook uploads 99
image copies, every image distinct within its own step; across steps the chosen tile is sent
twice, once among the four tiles and once on its own. The notebook prints the image copies and bytes of every
step: beside each step of the walk-through, and on each picture's line for validation and test.
Every step is checked with `preflight_image_request` before it is sent.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **42** requests, each decided once when every live answer matches the committed one, and up to **57** when a live answer sends it down a longer path. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=57` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 8 validation pictures and 10 test pictures are scored; the one `demo` picture is not.

The offline run replays synthetic answers written for this recipe, about images drawn for it, so
its numbers check that the pipeline works. They cover the gates, the tile rule, the edge rule,
the mapping back to the full picture and the localization report on 10 test pictures. Jev's
quality, latency, token use and cost were not measured.

## Next steps

Continue with [`77-visual-browser-element-locator`](../77-visual-browser-element-locator/) for a
single `Box` gated by presence checks, or [`40-hierarchical-classification`](../40-hierarchical-classification/)
for the same coarse-to-fine shape with labels instead of pictures.

## Pull request rules

This recipe's pull request changes only `recipes/83-hierarchical-visual-search/`. The root `README.md` is generated; per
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
