# Product finish verification

**Recipe 67** · Level 3 (Intermediate) · Decision type: `Noul` + `Score`

Compare a product photograph with a visual reference using separate color, material, and finish checks and explicit similarity rubrics under controlled imaging conditions.

## What it teaches

How to compare a product photograph with a reference photograph of the approved finish through independent `Noul` propositions, one per criterion (`colour`, `material` and `finish`), rate how similar the photograph is in each criterion on a four-level rubric with a `Score`, and combine the answers into a verdict in Python. The reference photograph is inside every question's instructions, built with `image_reference`, and all six questions go in one request per capture, because none of them needs another's answer to be built; Python reads a criterion's similarity only when that criterion is detected. Python owns the three invented products and their approved finishes, the [gold label](../../docs/glossary.md#gold-label) of every drawn photograph, and the imaging conditions that are held controlled: the light box records the colour temperature and exposure of every capture, and Python sends a capture outside the controlled range to a simulated [review](../../docs/glossary.md#review) queue for a retake without asking anything. It also owns the three settings frozen on `validation`: a [business threshold](../../docs/glossary.md#business-threshold) per criterion with `select_threshold`, a tolerance cutoff with `select_threshold`, and a [confidence gate](../../docs/glossary.md#confidence-gate) on the similarity answers with `select_confidence_threshold`. A capture passes, fails, or goes to review. The colour check stays visual: no question, option or criterion carries a colour value, a colour code or a colour distance computed in Python. The fixtures include photographs that match the reference on all three criteria, photographs that match colour but not material or finish, captures taken slightly dim or bright inside the controlled range, captures taken under warm light outside it, and every combination of the three propositions. Every image is a drawing made by code and a stand-in for a photograph.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/67-product-finish-verification
python tools/execute_notebook.py recipes/67-product-finish-verification
pytest recipes/67-product-finish-verification
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the photographs in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images.

The notebook constraints below pin the stack that generated the images. The bytes of each image contribute to the request's replay key. Run `python recipes/67-product-finish-verification/build_fixtures.py` from the root to regenerate the hand-written synthetic answers under the replay keys for the current questions. The script stops if a regenerated image differs from the committed file unless you pass `--overwrite-assets` ([image byte stability and regeneration](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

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
In live mode this notebook makes exactly **35** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=35` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## Image copies per request

Each request carries seven image copies of two distinct images: the photograph once, in the state, and the product's reference photograph once in the instructions of each of the six questions. Over all 35 requests (one per capture that is asked; the two captures sent for a retake ask nothing) that is 245 copies and 70 as the per-request distinct images summed over the requests, the `images` and `distinct_images` totals declared in `request_budget.json` and printed by the audit line at the end of the notebook. Putting the reference in the state beside the photograph instead would carry two copies per request, 70 in all; the notebook prints both counts and explains the choice. The profile also reports the maximum and summed per-request distinct and expanded file bytes.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 18 `validation` and 18 `test` captures are scored, of which 17 in each split are asked
  and one in each is sent for a retake; the 1 `demo` capture shown up close carries no gold label
  and is in no metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, some of them deliberately wrong or unsure, so its numbers check that the pipeline works (the retake check, the three selections, the composition rule, the review queue and the request accounting) and say nothing about how Jev performs, or about how it reads real photographs. The `validation` figures are a selection step. The gate's objective, `target_accuracy=1.0`, forces every detected `validation` difference at or above the gate onto the right side of the tolerance cutoff; it does not force the `validation` verdicts, because a difference below its business threshold never reaches the gate. The notebook evaluates the frozen rule once on `test`. It reports [coverage](../../docs/glossary.md#coverage) (the fraction of all captures that pass or fail), the review rate, [accuracy](../../docs/glossary.md#accuracy) among delivered verdicts and [risk](../../docs/glossary.md#risk). Retakes count toward the total number of captures even though Python skips the request. Risk is the fraction of delivered verdicts that disagree with gold. The notebook also reports counts for each proposition and checks each similarity’s most probable level against its labelled level. Not measured live.

**Limits.** A `pass` means that no criterion was read as more than slightly different from the reference; it does not mean the product is right. The fixtures do not test several failure modes you will meet on real photographs: camera noise, glare and focus (every drawing is exact); a difference outside the three criteria, such as a missing handle or a wrong shape, which no question asks about; a light box whose record is wrong (the retake check trusts the record, so a warm capture recorded as 5000 K would be asked); and exposure changes larger than the two small steps drawn inside the range, so the sentence about the grey card was only exercised at those two.

## Pull request rules

This recipe's pull request changes only `recipes/67-product-finish-verification/`. The root `README.md` is generated; per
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

In the notebook's "Python's part" cell that calls `helpers.choose_gate`, change `target_accuracy=1.0` to `0.95`. Restart the kernel and run the whole notebook offline so the request audit starts empty. The confidence gate falls, because a lower target accuracy lets the gate admit lower confidences, so the two `test` captures the gate sent to review become verdicts, while the retake stays a review: the held-out coverage rises, and so does the risk among the delivered verdicts, because one of the two captures the gate was holding back (`t08`) is then failed when its gold verdict is `pass`.

To adapt the recipe to your own products, redefine `SPECS` and `DESCRIPTIONS` in `helpers.py` for your products and what their finishes look like, take a reference photograph of each approved finish in your own light box, set `CONTROLLED` to the range your light box holds and record it with every capture, and label your own `validation` captures, including some taken at the edges of that range.

Follow references inside `Choice` criteria in [Visual SKU recognition](../69-visual-sku-recognition/), compare two screenshots with a `Noul` and a `Score` per change category in [Visual regression detection](../62-visual-regression-detection/), and see one image read against a fixed category set with a fallback option in [Screenshot error-state recognition](../61-screenshot-error-state-recognition/).
