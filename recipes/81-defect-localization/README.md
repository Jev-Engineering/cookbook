# Defect localization

**Recipe 81** · Level 3 (Intermediate) · Decision type: `Box` + `Noul`

Check for one specified visible scratch, dent, or broken component, then draw and evaluate its bounding rectangle while suppressing boxes for absent targets.

## What it teaches

An inspector names one defect to look for on a drawn part (a scratch across its connector, a dent in its plate, or a broken connector pin), and one request asks Jev three independent questions about the photograph: is that defect there, is it the only mark of that kind, and where is it (two `Noul` questions and a `Box`). Python owns the rest: it uses the rectangle only when both propositions are a confident yes and the rectangle's own confidence passes a gate, it drops the rectangle when the defect is absent, because a `Box` returns one anyway, and it sends everything it cannot decide to a simulated [review](../../docs/glossary.md#review) queue with the reason. Both gates are chosen on `validation`, frozen, and reported once on `test` through `localization_report`, which counts a rectangle on a photograph without the defect as a false positive and never counts a review as an absence.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/81-defect-localization
python tools/execute_notebook.py recipes/81-defect-localization
pytest recipes/81-defect-localization
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

The images are 30 drawn photographs of one invented part: a metal plate held by four screws, with an amber connector that has four dark pins and a printed unit number. Some carry the asked-for defect, some a different defect or a harmless mark that looks like one (a moulding seam, a flat paint dot, a shadow over a pin), some two marks of the asked-for kind, and some none. `python build_fixtures.py` redraws them and rewrites the fixtures; the PNG bytes are part of the replay key of each request, and the committed bytes are the ones the notebook constraints pin below writes ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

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

<!-- request-budget:begin -->
In live mode this notebook makes exactly **30** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=30` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 14 `validation` and 14 `test` photographs are scored; the 2 `demo` photographs are not.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, so its numbers check that the pipeline works. The evaluation covers three kinds of defect and three harmless look-alikes on one part design. It does not cover real photographs, other parts, lighting or camera angles, or more than two marks of a kind.

## Pull request rules

This recipe's pull request changes only `recipes/81-defect-localization/`. The root `README.md` is generated; per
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
