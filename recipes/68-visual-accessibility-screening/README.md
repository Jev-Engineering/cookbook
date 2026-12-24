# Visual accessibility screening

**Recipe 68** · Level 3 (Intermediate) · Decision type: `Noul`

Flag apparent text clipping, low contrast, crowding, and overlapping UI components with independent screenshot judgments to identify candidates for further accessibility testing.

## What it teaches

How to screen one app screenshot for four independent accessibility concerns with one `Noul` proposition each (`clipping`, `low_contrast`, `crowding` and `overlap`), ask all four in one request because none needs another's answer to be built, and compose the answers into a list of candidates for further accessibility testing in Python. Python owns the concerns, the wording that keeps a high probability meaning the concern is there, the [gold label](../../docs/glossary.md#gold-label) of every drawn screenshot, and the two settings frozen on `validation`: a [business threshold](../../docs/glossary.md#business-threshold) per concern with `select_threshold`, and one [confidence gate](../../docs/glossary.md#confidence-gate) over all four answers with `select_confidence_threshold`. A screenshot is `flagged` with every concern read as true, `not_flagged`, or sent to a simulated [review](../../docs/glossary.md#review) queue when any answer is unsure. Contrast is computed in Python, not asked: the generator knows the colours it drew the help text in, Python computes their WCAG 2 contrast ratio, and that ratio sets only the gold label; no question carries a colour value or a ratio. The fixtures include a screen with no concern, benign look-alikes (a title shortened on purpose with three dots, compact chips with a clear gap, a badge placed beside a field, dark text on a pale panel and white text on a blue panel), screens with two, three and four concerns, and every one of the 16 truth combinations in each scored split. Every image is a drawing made by code and a stand-in for a screenshot.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/68-visual-accessibility-screening
python tools/execute_notebook.py recipes/68-visual-accessibility-screening
pytest recipes/68-visual-accessibility-screening
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the screenshots in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images.

The notebook constraints below pin the stack that generated the images. The bytes of each image contribute to the request's replay key. Run `python recipes/68-visual-accessibility-screening/build_fixtures.py` from the root to regenerate the hand-written synthetic answers under the replay keys for the current questions. The script stops if a regenerated image differs from the committed file unless you pass `--overwrite-assets` ([image byte stability and regeneration](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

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
In live mode this notebook makes exactly **41** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=41` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## Image copies per request

Each request carries one image copy: the screenshot, once, in the state. Every question's text is words only, so no image repeats. Over all 41 requests (one per screenshot) that is 41 copies and 41 as the per-request distinct images summed over the requests, the `images` and `distinct_images` totals declared in `request_budget.json` and printed by the audit line at the end of the notebook. The profile also reports the maximum and summed per-request distinct and expanded file bytes.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 20 `validation` and 20 `test` screenshots are scored; the 1 `demo` screenshot shown up
  close carries no gold label and is in no metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The synthetic replay tests the selections, decision rule, review queue and request accounting. The `validation` figures are a selection step. With `target_accuracy=1.0`, the gate admits only correct decisions on that split, so every list delivered there is right by construction.

After the settings are frozen, [coverage](../../docs/glossary.md#coverage) counts the screenshots that receive a list out of all scored `test` screenshots. An empty list counts as a delivered answer. [Accuracy](../../docs/glossary.md#accuracy) and [risk](../../docs/glossary.md#risk) are the fractions of delivered lists that are entirely correct and incorrect, respectively. Both are undefined if every screenshot goes to review. The synthetic pipeline check delivers 18 of 20 lists. The list for `t03` wrongly flags low contrast, giving a risk of 1 in 18. The notebook also reports the review rate and each concern's counts at its threshold.

**Limits.** A `flagged` screenshot is a candidate for further accessibility testing and a `not_flagged` one means only that no concern was read with confidence; neither is an accessibility determination or a conformance result. The contrast ratio sets the gold label of the drawn screenshots and nothing else. The fixtures do not test several things you will meet on real screens: low contrast anywhere but the help paragraph (every other piece of text is drawn in colours whose ratio is at least the WCAG 2 level AA minimum for normal text), text over a picture or a gradient, large text (whose minimum is lower), clipping at the bottom edge of a box, crowding between lines of text rather than controls, a screen in dark mode, and anything that is not visible in one still screenshot, such as focus order, screen-reader labels or motion.

## Pull request rules

This recipe's pull request changes only `recipes/68-visual-accessibility-screening/`. The root `README.md` is generated; per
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

In the notebook's "Python's part" cell, change `TARGET_ACCURACY = 1.0` to `0.95`. Restart the kernel and run the whole notebook offline so the request audit starts empty. The confidence gate falls, because a lower target accuracy lets the gate admit lower confidences, so both `test` reviews become lists: the held-out coverage rises, and so does the risk among the delivered lists, because `t09`, whose low-contrast help text the gate was holding back as an unsure no, is then delivered with `clipping` alone.

To adapt the recipe to your own screens, redefine `CHANGES` and `HELP_STYLES` in `helpers.py` for the problems your team screens for, rewrite the shared context to name the styles your design system uses on purpose, label your own `validation` screenshots (including the look-alikes your screens produce), and compute any contrast gold label from the colours your design tokens declare rather than asking for it.

Compare two screenshots with several `Noul` categories and a severity rubric in [Visual regression detection](../62-visual-regression-detection/), recognise an error state in one screenshot in [Screenshot error-state recognition](../61-screenshot-error-state-recognition/), and see several `Noul` labels with a threshold per label in [Multiple topic labels](../06-multiple-topic-labels/).
