# Defect localization

**Recipe 81** · Level 3 (Intermediate) · Decision type: `Box` + `Noul`

Check for one specified visible scratch, dent, or broken component, then draw and evaluate its bounding rectangle while suppressing boxes for absent targets.

## What it teaches

An inspector names one defect to look for on a drawn part (a scratch across its connector, a dent in its plate, or a broken connector pin), and one request asks Jev three independent questions about the photograph: is that defect there, is it the only mark of that kind, and where is it (two `Noul` questions and a `Box`). Python owns the rest: it uses the rectangle only when both propositions are a confident yes and the rectangle's own confidence passes a gate, it drops the rectangle when the presence answer is a confident no, because a `Box` returns one anyway, and it sends everything it cannot decide to a simulated [review](../../docs/glossary.md#review) queue with the reason and the original answers to the presence, uniqueness and location questions. Dropping the rectangle of a confident no is the behaviour the rule is designed to have and what the [gold label](../../docs/glossary.md#gold-label) of an absent target expects, not an observed property of every answer, so an absent defect can still get a box: a confident but wrong yes still lets a rectangle through, and the stored `test` answers include one such false positive (`t05`, a harmless seam judged a scratch). Both gates are chosen on `validation`, frozen, and reported once on `test` through `localization_report`, which counts a rectangle on a photograph without the defect as a false positive and never counts a review as an absence.

### Choosing the gates, and when none can be chosen

`helpers.freeze_policy` chooses both gates from `validation` examples only (it refuses any other split and an empty list), each as the lowest confidence at which every answer at or above it is right (`target_accuracy=1.0` in `select_confidence_threshold`). A perfect target is not always reachable. If no cut-off reaches it, if no rectangle with a confidence reaches the box gate, or if the Noul gate is missing so that nothing can reach the box gate, that gate is `None`. `locate` then defers everything the missing gate would have decided, with the reason `no validation cut-off was available for this gate`: nothing is located or called absent silently, and the test decisions and the request audit still complete. Tests pin each case.

### What the numbers cover

The test report names three different things, and they are not interchangeable. The review count in `localization_report` is the composed Python rule's deferrals, every reason counted together (the presence gate, the uniqueness answer, the rectangle's confidence and the box gate). The lines headed "the Noul gate alone" score one proposition and abstain only where that proposition's gate does. The line headed "the composed Python rule" reports that rule's [coverage](../../docs/glossary.md#coverage), the share of all scored photographs answered with a rectangle or with an absence, with every deferral kept in the denominator and never counted as an answer. It also reports the [accuracy](../../docs/glossary.md#accuracy) of the answered photographs and their [risk](../../docs/glossary.md#risk), the share of wrong answers among them, under the task's own predicate, which includes ambiguity: a rectangle on a photograph with two marks of the asked-for kind is wrong whatever its IoU, because that example needed a review. Per-example IoU values in the error report are labelled as one example's own.

Each request contains one copy of one image. The state refers to it once and no question repeats it. A repeated reference would add another copy. The notebook reports the exact image bytes by example from the same requests. These counts match the committed file sizes.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/81-defect-localization
python tools/execute_notebook.py recipes/81-defect-localization
pytest recipes/81-defect-localization
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

The images are 30 drawn photographs of one invented part. The intact part is a metal plate held by four screws, with an amber connector that has four dark pins and a printed unit number, and that is the design each photograph starts from, not what every photograph shows: five photographs (`v03`, `v13`, `t03`, `t09`, `t13`) draw a broken pin and so have three pins, and two photographs (`v09`, `t11`) draw a missing screw and so have three screws. Some carry the asked-for defect, some a different defect or a harmless mark that looks like one (a moulding seam, a flat paint dot, a shadow over a pin), some two marks of the asked-for kind, and some none. `python build_fixtures.py` redraws them and rewrites the fixtures; the PNG bytes are part of the replay key of each request, and the committed bytes are the ones the notebook constraints pin below writes ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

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
In live mode this notebook makes exactly **30** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=30` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

For an unrecorded live run, the aggregate test figures are withheld. The notebook still runs the decisions, displays individual answers and prints the request audit.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 14 `validation` and 14 `test` photographs are scored; the 2 `demo` photographs are not.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, so its numbers check that the pipeline works. A number from `validation` (the two gates) is a selection step, not a result. The independent gate-effect grid is synthetic in every mode: its probabilities are written by the notebook, so it measures the rule and not the model. The evaluation covers three kinds of defect and three harmless look-alikes on one part design. It does not cover real photographs, other parts, lighting or camera angles, or more than two marks of a kind.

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
