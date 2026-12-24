# Field maintenance photo triage

**Recipe 64** · Level 3 (Intermediate) · Decision type: `Choice` + `Noul`

Classify predefined equipment conditions in maintenance photographs and independently flag visible corrosion, leaks, or disconnected cabling for a simulated [review](../../docs/glossary.md#review) queue.

## What it teaches

How to ask one exclusive `Choice` and several independent `Noul` propositions about the same photograph, and compose them into an action in Python. Jev reads the operating condition from the cabinet's status panel as one of `running`, `alarm`, `powered_off` or the fallback `unknown`, and answers three independent flags, `corrosion`, `leak` and `disconnected_cable`, each worded with the look-alike that does not make it true. All four questions go in one request per photograph, because none of them needs another's answer to be built. Python owns the options, the flags, the [gold label](../../docs/glossary.md#gold-label) of every drawn photograph, and the settings frozen on `validation`: a [business threshold](../../docs/glossary.md#business-threshold) per flag with `select_threshold`, and a [confidence gate](../../docs/glossary.md#confidence-gate) on the condition with `select_confidence_threshold`. Any raised flag dispatches a technician; otherwise a settled `alarm` or `powered_off` dispatches, a settled `running` is clear, and a condition that cannot be settled goes to a simulated [review](../../docs/glossary.md#review) queue, which also holds every dispatch with its evidence. The fixtures include a clean cabinet, benign look-alikes (a warning label, a dry stain, door glare, a looped cable that is still plugged in), a covered panel, a photograph too dark to read, photographs with two or three flags at once, and every combination of the three propositions. Every image is a drawing made by code and a stand-in for a photograph.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/64-field-maintenance-photo-triage
python tools/execute_notebook.py recipes/64-field-maintenance-photo-triage
pytest recipes/64-field-maintenance-photo-triage
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the photographs in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images.

The notebook constraints below pin the stack that generated the images. The bytes of each image contribute to the request's replay key. Run `python recipes/64-field-maintenance-photo-triage/build_fixtures.py` from the root to regenerate the hand-written synthetic answers under the replay keys for the current questions. The script stops if a regenerated image differs from the committed file unless you pass `--overwrite-assets` ([image byte stability and regeneration](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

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
In live mode this notebook makes exactly **45** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=45` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## Image copies per request

Each request carries one image copy: the photograph, once, in the state. Every question's text is words only, so no image repeats. Over all 45 requests (one per photograph) that is 45 copies and 45 as the per-request distinct images summed over the requests, the `images` and `distinct_images` totals declared in `request_budget.json` and printed by the audit line at the end of the notebook. The profile also reports the maximum and summed per-request distinct and expanded file bytes.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 22 `validation` and 22 `test` photographs are scored; the 1 `demo` photograph shown up
  close carries no gold label and is in no metric.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The written answers include deliberate mistakes and uncertain readings. They exercise the simulated work queue, the decision rule and request accounting. The `validation` figures are a selection step. With `target_accuracy=1.0`, every condition that clears the gate on that split is correct by construction. The target applies only to the condition question.

**Denominators on `test`.** These figures are pipeline checks on the 22 synthetic photographs after all settings are frozen. [Coverage](../../docs/glossary.md#coverage) is the share of photographs that receive an answer at the level being scored. [Accuracy](../../docs/glossary.md#accuracy) and [risk](../../docs/glossary.md#risk) are the shares of those answers that are correct and wrong, respectively. Risk is undefined if no answers are delivered.

- **Condition.** The gate delivers 17/22 answers with risk 1/17 (`t08`). It withholds 5/22. The answer is `unknown` for `t07`, `t17` and `t19`, and confidence falls below the cutoff for `t12` and `t21`. The confusion matrix also shows the raw choices before gating.
- **Task.** A dispatch or a clearance counts as a decision. A raised flag sends a technician to `t17` and `t19` despite their withheld conditions, so the rule delivers 19/22 decisions and sends 3/22 to review. The wrong decisions include the condition error on `t08`, a missed cable on `t04` and a dry stain mistaken for a leak on `t10`.
- **Each `Noul` concern.** Each threshold gives a yes or no for every photograph, forcing 22/22 classified and 0/22 withheld. The errors depend on the answers. The replay gets 0/22 wrong for `corrosion`, 1/22 for `leak` (`t10`) and 1/22 for `disconnected_cable` (`t04`).

If no cutoff reaches the target, Python withholds every condition. An `unknown` answer keeps its own reason and the others get `no validated threshold`. A raised flag still dispatches a technician.

The generator dims a running panel evenly for the low-light photograph. Its lamps remain faintly visible, but the gold label is `unknown` because the panel is too dark to rely on. In `v12` and `t12`, the glare falls on the door outside the panel. The uncertain answers were written by hand, so the replay cannot establish that glare caused the uncertainty.

**Limits.** A `clear` means that none of the three flags was raised and the panel was read as running; it does not mean the cabinet is fine. The fixtures do not test several failure modes you will meet on real photographs: blur, odd angles, partial framing and clutter (every drawing is a straight-on view of the same cabinet); a concern outside the three, such as a broken door, which no question asks about and which a `clear` outcome can hide; a lamp colour that differs from the criteria's description; and a photograph that is dark in only one part, since the dark photographs are dimmed evenly.

## Pull request rules

This recipe's pull request changes only `recipes/64-field-maintenance-photo-triage/`. The root `README.md` is generated; per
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

In the notebook's "Python's part" cell that calls `helpers.choose_condition_gate`, change `target_accuracy=1.0` to `0.9`. Restart the kernel and run the whole notebook offline so the request audit starts empty. The confidence gate falls, because a lower target accuracy lets the gate admit lower confidences, so `t21`, an alarm the frozen gate was holding back, is dispatched: the held-out coverage rises and, in this replay, the risk among the delivered outcomes falls a little, because that alarm is read right. `t12` stays in review, because its confidence is below even the lower gate.

To adapt the recipe to your own photographs, redefine `OPTIONS`, `PANELS`, `FLAGS`, `STATEMENTS` and `MARKS` in `helpers.py` for your equipment's status display and the concerns your technicians look for, write each statement with the look-alike your sites really show, label your own `validation` photographs (including dark and partly covered ones), and keep the rule's order: a flag dispatches on its own, and a condition that cannot be settled goes to a person.

Follow one image through a fixed category set with a fallback option in [Screenshot error-state recognition](../61-screenshot-error-state-recognition/), see several `Noul` propositions about one pair of images composed into a verdict in [Visual regression detection](../62-visual-regression-detection/), and see several `Noul` labels with a threshold per label in [Multiple topic labels](../06-multiple-topic-labels/).
