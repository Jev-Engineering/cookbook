# Manufacturing defect inspection

**Recipe 63** · Level 3 (Intermediate) · Decision type: `Noul` + `Score`

Check synthetic product photographs for scratches, dents, missing components, and incorrect assembly with independent judgments and a defined defect-severity rubric.

## What it teaches

How to inspect one photograph of a manufactured unit with independent `Noul` propositions, one per predefined defect kind (`scratch`, `dent`, `missing_component` and `incorrect_assembly`), rate the most severe defect on the unit with one `Score` on a four-level rubric (`cosmetic`, `minor`, `major`, `critical`) that measures surface marks against the width of a screw head in the same photograph, and combine the answers into a disposition in Python. All five questions go in one request per unit, because none of them needs another's answer to be built; Python reads the severity only when at least one kind is detected. Python owns the defect kinds, the assembly specification every question shares, the rubric, the [gold label](../../docs/glossary.md#gold-label) of every drawn unit, and the three settings frozen on `validation`: a [business threshold](../../docs/glossary.md#business-threshold) per kind with `select_threshold`, a severity cutoff with `select_threshold`, and a [confidence gate](../../docs/glossary.md#confidence-gate) on the severity answer with `select_confidence_threshold`. A unit is accepted, rejected, or sent to a simulated [review](../../docs/glossary.md#review) queue. A trusted severity below the cutoff accepts the unit unless a missing or wrongly fitted part was detected. The rubric rates those at `major` or above, so that conflict goes to review with its own reason, apart from the reviews for a missing gate or a low confidence. A gate of 0 removes only the confidence reviews and still reviews conflicts. The fixtures include a unit with no defect, benign look-alikes (a light band and a corner shadow from the lamp), units with several defects of different severity, a scratch at the boundary between two rubric levels, and every combination of the four propositions in each scored split. Every image is a drawing made by code and a stand-in for a product photograph.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/63-manufacturing-defect-inspection
python tools/execute_notebook.py recipes/63-manufacturing-defect-inspection
pytest recipes/63-manufacturing-defect-inspection
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the photographs in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images.

The notebook constraints below pin the stack that generated the images. The bytes of each image contribute to the request's replay key. Run `python recipes/63-manufacturing-defect-inspection/build_fixtures.py` from the root to regenerate the hand-written synthetic answers under the replay keys for the current questions. The script stops if a regenerated image differs from the committed file unless you pass `--overwrite-assets` ([image byte stability and regeneration](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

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
In live mode this notebook makes exactly **43** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=43` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## Image copies per request

Each request carries one image copy: the unit's photograph, once, in the state. Every question's text is words only, so no image repeats. Over all 43 requests (one per unit) that is 43 copies and 43 as the per-request distinct images summed over the requests, the `images` and `distinct_images` totals declared in `request_budget.json` and printed by the audit line at the end of the notebook. The profile also reports the maximum and summed per-request distinct and expanded file bytes.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 21 `validation` and 21 `test` units are scored; the 1 `demo` unit shown up close
  carries no gold label and is in no metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, some of them deliberately wrong or unsure, so its numbers check that the pipeline works (the three selections, the composition rule, the review queue and the request accounting) and say nothing about how Jev performs, or about how it reads real product photographs. The `validation` figures are a selection step. The gate's objective, `target_accuracy=1.0`, forces every `validation` unit with a detected defect and a severity confidence at or above the gate onto the right side of the severity cutoff; it does not force the `validation` dispositions, because a defect below its business threshold never reaches the gate. The `test` figures are reported once, after every setting is frozen: the disposition's [coverage](../../docs/glossary.md#coverage), review rate, [accuracy](../../docs/glossary.md#accuracy) among delivered dispositions and [risk](../../docs/glossary.md#risk); each proposition's counts at its threshold; and the exact agreement of the severity's most probable level with the most severe labelled level. Coverage counts the delivered dispositions (an `accept` or a `reject`, not a review) over all scored units, and risk counts the wrong dispositions among the delivered ones. Not measured live.

**Limits.** An `accept` means that no predefined defect was read at `major` or above; it does not mean the unit is good. The fixtures do not test several failure modes you will meet on real photographs: noise, blur, reflections and a changing viewpoint (every drawn unit is square to the camera, sharp and pixel-exact outside its defects); a defect outside the four kinds, such as a crack, a stain or a wrong part fitted in the right place, which no question asks about; a defect hidden from a single top-down view, such as one on the underside or a screw present but loose; and two defects of one kind on one unit, which the gold label refuses by design, so the rubric's "most severe defect" is never tested against two scratches.

## Pull request rules

This recipe's pull request changes only `recipes/63-manufacturing-defect-inspection/`. The root `README.md` is generated; per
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

In the notebook's "Python's part" cell that calls `helpers.choose_gate`, change `target_accuracy=1.0` to `0.95`. Restart the kernel and run the whole notebook offline so the request audit starts empty. The confidence gate falls, because a lower target accuracy lets the gate admit lower confidences. On `validation`, `v06` is then rejected against a gold disposition of `accept` and `v18` is rejected rightly, so the coverage and the risk among the delivered dispositions both rise there. On `test`, `t13` stays a review for low confidence. `t18` passes the lower gate with a severity just below the cutoff while a reversed cover is detected, so it is still a review, now for the conflict between the two answers. No `test` outcome changes, so the held-out coverage and risk stay where they were.

To adapt the recipe to your own parts, redefine `KINDS`, `STATEMENTS`, `DEFECTS` and the assembly specification in `CONTEXT` in `helpers.py` for the defects your product can show, rewrite the rubric around what makes your unit unshippable or unusable and around a reference size visible in your own photographs, and label your own `validation` units, including look-alikes from your own line, such as reflections, dust on the lens and the shadow of a fixture.

Follow one image through a single fixed category set with a fallback option in [Screenshot error-state recognition](../61-screenshot-error-state-recognition/), see the same `Noul` + `Score` composition with one severity per category in [Visual regression detection](../62-visual-regression-detection/), and see several `Noul` labels with a threshold per label in [Multiple topic labels](../06-multiple-topic-labels/).
