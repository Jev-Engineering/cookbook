# Bounding-box self-verification

**Recipe 84** · Level 4 (Advanced) · Decision type: `Box` + `Noul`

Check target presence, localize it, and ask independent questions about whether it continues past each crop edge so Python can adjust the rectangle within fixed retry and size limits.

## What it teaches

A green plank with a dark outline sits on a 1200 x 880 board of blue planks and green discs, or is
not there at all. The first request sends the whole board and asks two independent questions
together: a `Noul`, is the target there, and a `Box`, where is it. A `Box` always returns a
rectangle, so the rectangle counts only after a confident yes. Python then cuts a padded, enlarged
crop around the rectangle and asks four independent `Noul` questions together, one per crop edge:
does the target continue past this edge? Each later request is built from the answer before it.

Python owns everything between the requests: the crop's padding (through `expand_box`) and
scaling, which edges move, how far (half the rectangle's current width or height), the retry limit
(three edge checks) and the size limit (three times the first rectangle's width or height). An
edge said to continue that is already on the picture's border, a check that hits either limit, or
an edge answer below its gate sends the picture to [review](../../docs/glossary.md#review). Which
edges really cut the target is derived from the [gold label](../../docs/glossary.md#gold-label)'s
rectangle and the crop Python cut, never stored.

Two [confidence gates](../../docs/glossary.md#confidence-gate), one for the presence answer and one
shared by the four edge answers, are chosen on validation with `select_confidence_threshold` and
frozen before the test split is read once. The notebook shows each of the five propositions true
and false in both splits, every combination of continuing edges, and the decisive rows. It reports
the presence rule's [coverage](../../docs/glossary.md#coverage),
[accuracy](../../docs/glossary.md#accuracy) and [risk](../../docs/glossary.md#risk), the edge
answers' the same way, and two localization reports over every test picture, the first rectangles
and the checked ones, with every denominator printed.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/84-bounding-box-self-verification
python tools/execute_notebook.py recipes/84-bounding-box-self-verification
pytest recipes/84-bounding-box-self-verification
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers. The crops are not saved: Python cuts them from those pictures on every run, and their PNG bytes are part of each request's replay key.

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

Every picture's check stops as soon as a rule decides, after its first request or after any of
its edge checks, so a live answer that differs from the committed one can lengthen or shorten the
run. Every request sends one image, the board or a crop. With the committed answers the whole
notebook uploads 73 image copies, every one a distinct image. The notebook prints each request's
copies and bytes beside it and checks them with `preflight_image_request` before sending.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **73** requests, each decided once when every live answer matches the committed one, and up to **116** when a live answer sends it down a longer path. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=116` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 12 validation pictures and 16 test pictures are scored; the one `demo` picture is not.

The offline run replays synthetic answers written for this recipe, about images drawn for it, so
its numbers check that the pipeline works. They cover the gates, the edge moves, the border,
retry and size limits, and the localization reports on 16 test pictures. Jev's quality, latency,
token use and cost were not measured.

## Next steps

Continue with [`83-hierarchical-visual-search`](../83-hierarchical-visual-search/) to find a small
target through tiles and a close-up before checking its rectangle, or
[`77-visual-browser-element-locator`](../77-visual-browser-element-locator/) for a single `Box`
gated by presence checks with no follow-up.

## Pull request rules

This recipe's pull request changes only `recipes/84-bounding-box-self-verification/`. The root `README.md` is generated; per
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
