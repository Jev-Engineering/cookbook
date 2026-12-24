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
the presence rule's [coverage](../../docs/glossary.md#coverage) (the share of all pictures it acted
on), [accuracy](../../docs/glossary.md#accuracy) among the decisions made (the share of those
pictures it got right) and [risk](../../docs/glossary.md#risk) (the wrong fraction among those same
decisions), the edge answers' the same way with one edge answer as the unit, and two localization reports over every test picture, the first rectangles
and the checked ones, with every denominator printed.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/84-bounding-box-self-verification
python tools/execute_notebook.py recipes/84-bounding-box-self-verification
pytest recipes/84-bounding-box-self-verification
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers. The 29 full pictures are saved in `assets/`. Python still cuts every crop from them at run time, and a crop's PNG bytes are part of each request's replay key. Each crop the committed checks cut is also saved once, under `assets/crops/`, named from its pixels alone (`crop-<width>x<height>.<digest>.png`, the full digest of the RGB pixels set off by a `.`), with a manifest entry that `build_fixtures.py:draw_crop` rebuilds from the board's parameters and the rectangle. When a crop is cut, `helpers.derived_asset` looks for a saved file with the same pixels and keeps its bytes under the [byte policy](../../docs/synthetic-images.md#byte-stability-and-regeneration), so a PNG encoder that compresses the same pixels differently still gives the same replay key. A saved file with other pixels, one that is not an 8-bit RGB PNG or one that is corrupt is refused, and so are any other bytes where the encoder is the canonical one. Evidence that is not a regular file, is over the size cap, cannot be read or sits behind a link to something that is missing is refused too, so a broken link is never taken for a crop with no saved file. Before `build_fixtures.py` writes any file it applies these same checks to every crop that already has a saved file, and it checks every planned destination, boards included. A folder or a broken link where an image belongs is refused even with `--overwrite-assets`, which still replaces a regular file with the wrong format or corrupt bytes.

The saved crops cover the committed scripted checks only. A recorded answer can lead to a different crop that the generator never saves. A crop with no saved file, such as one a recorded or live answer leads to, is encoded fresh with no file written, so on another PNG encoder its bytes and replay key can differ. Reproducing such a request elsewhere needs its exact PNG bytes, which must be kept separately when it is recorded because the replay keys and answers alone cannot give them back. This recipe has no recording feature that keeps them.

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY`, `JEV_COOKBOOK_LIVE=1` and
`JEV_COOKBOOK_LIVE_MODEL=jev-1.14.0`. The Box question requires that pinned model. The live backend
refuses `jev-latest` and `jev-preview` here, and `jev-1.14.0` is the only model this recipe
supports. Then open `notebook.ipynb` from this folder in Jupyter (not a
dependency of this repository), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). `tools/execute_notebook.py` removes those variables on purpose
and always runs offline.

Every picture's check stops as soon as a rule decides, after its first request or after any of
its edge checks, so a live answer that differs from the committed one can lengthen or shorten the
run. Every request sends one image, the board or a crop. The paragraph below is the single source
for the request budget of a live run. The offline replay itself sends and uploads nothing, and
this README makes no claim about a live run. Each request's image copies and bytes are counted
from the request alone, by the shared image request profile that `image_decide` keeps for every
request it decides (no request is added to count them), and the notebook reports them by picture
and stage as it runs. Every request is checked with `preflight_image_request` before it is decided.

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **73** requests, each decided once when every live answer matches the committed one, and up to **116** when a live answer sends it down a longer path. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=116` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic. The supported pinned
  Box model for a live run is `jev-1.14.0`.
- **N:** 12 validation pictures and 16 test pictures are scored; the one `demo` picture is not.
  25 of the 29 pictures hold the target, 24 of the 28 scored ones (`v04`, `v05`, `t04` and `t05`
  hold none).

The offline run replays synthetic answers written for this recipe, about images drawn for it, so
its numbers check that the pipeline works. They cover the gates, the edge moves, the retry and
size limits and the localization reports on 16 test pictures. The edge gate is reported one edge
at a time, jointly (every answer of a check must clear it, which is what the rule needs),
and apart from the adjustments, accepted rectangles, retry-limit, size-limit and border reviews
and the pictures' final outcomes, each counted separately. Each gate is also measured on and off
for each side of each `Noul`'s boundary with the real `locate_step` and `edge_step`, every other
reply held fixed, for that one step only. The border rule, where an edge said to continue sits on
the picture's own border, is exercised in `tests/test_helpers.py` and is not observed in the
replay. Jev's quality, latency, token use and cost were not measured.

The gold and the synthetic edge answers are not independent. `edge_gold` derives which crop edges
cut the target from the gold rectangle and the crop's bounds: the gold rectangle has to overlap
the crop (a crop that only touches the target or lies beside it is cut by no edge), and it has to
reach more than 2 pixels beyond an edge for that edge to count as cut, since 2 pixels is
rounding of the enclosing pixel bounds and not a strip of target running out of the crop.
`build_fixtures.py` writes each synthetic edge answer from that derived gold and then overrides a
few, so the answers agree with it everywhere except at the overrides, by construction, and edge
accuracy here says nothing about how a model reads a crop.

## Next steps

Replay the first edge check of `t02` through the real rule with a limit of 1 check, without a
request and without changing the budget: `helpers.edge_step(check.box, found.first,
check.answers, 1, edge_gate, max_checks=1)` on that check's held answers gives a retry-limit
review, where the recipe's own limit of 3 adjusts it. `tests/test_helpers.py` runs this call
and checks it sends nothing; the notebook's last markdown cell shows it. Then continue with [`83-hierarchical-visual-search`](../83-hierarchical-visual-search/) to find a small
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
