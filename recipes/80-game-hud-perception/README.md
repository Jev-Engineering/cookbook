# Game HUD perception

**Recipe 80** · Level 4 (Advanced) · Decision type: `Box` + `Choice`

Identify and locate a requested energy meter, card, action button, or enemy indicator in a synthetic screenshot of an invented, unbranded deck-building game HUD, with absent and ambiguous outcomes before any simulated action.

## What it teaches

Before a game agent acts on a screenshot, it has to know that the element it wants is there, once, and where. One request per screenshot asks Jev a `Choice` (is the requested element there once, not at all, or more than once?) and a `Box` (where is it?). Python owns everything after that: it uses the rectangle only when the `Choice` confidently says `present` and the rectangle's own [confidence](../../docs/glossary.md#confidence) reaches its threshold, discards the rectangle for `absent`, sends `ambiguous` and every unconfident answer to [review](../../docs/glossary.md#review), and applies the game's rules, such as a card's cost against the player's energy, from its own game state.

The notebook freezes both thresholds on `validation` and compares the rule once on `test` with a baseline that trusts every rectangle. Alongside localization and task success, it reports [coverage](../../docs/glossary.md#coverage), the fraction of all test screenshots that get a location or an absence decision, and [risk](../../docs/glossary.md#risk), the fraction of those decisions that are wrong. Reviewed screenshots count toward the total for coverage. They are excluded from risk, which is undefined if every screenshot goes to review. The notebook scores the presence `Choice` separately, before Python decides whether to use a rectangle.

`build_fixtures.py` draws screenshots of an invented, unbranded game. The recipe simulates every action without sending input to a game.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/80-game-hud-perception
python tools/execute_notebook.py recipes/80-game-hud-perception
pytest recipes/80-game-hud-perception
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

The committed images were written under the notebook constraints pin below; `python build_fixtures.py --overwrite-assets` recreates them ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY`, `JEV_COOKBOOK_LIVE=1` and
`JEV_COOKBOOK_LIVE_MODEL=jev-1.14.0`; then open `notebook.ipynb` from this folder in Jupyter (not a dependency
of this repository), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). `tools/execute_notebook.py` removes those variables on purpose
and always runs offline.

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

The Box question needs the pinned `jev-1.14.0` model: the live backend refuses any other model for a Box, including the moving aliases and every other versioned ID, before anything is sent.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **26** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=26` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->


## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 24 scored screenshots, 12 in `validation` and 12 in `test`; the 2 `demo` screenshots are not scored. On `test`, the localization report covers 10 screenshots (6 with the target drawn once, 4 without it), the 2 ambiguous screenshots are counted on their own, and task success and coverage cover all 12.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, so its numbers check that the pipeline works. The evaluation covers one invented interface at one screen size, one requested element per screenshot, and four hard cases: a missing element, two copies of it, a look-alike of another kind and a partly covered card. It does not cover real game art, animation or a real game reacting to an action, and it says nothing about Jev's quality, speed or cost.

## Next steps

Compare with [`77-visual-browser-element-locator`](../77-visual-browser-element-locator/), which gates a `Box` with separate yes-or-no questions, or continue with [`36-card-game-action-selection`](../36-card-game-action-selection/) and [`38-abstention-and-review-queues`](../38-abstention-and-review-queues/).

## Pull request rules

This recipe's pull request changes only `recipes/80-game-hud-perception/`. The root `README.md` is generated; per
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
