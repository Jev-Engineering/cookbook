# Sports action phase recognition

**Recipe 91** · Level 3 (Intermediate) · Decision type: `Choice`

An annotator for short windows of an overhead throw, built from chronological still frames of an
invented stick figure and a ball. Jev supplies one bounded judgment per window: `preparation`,
`execution`, `recovery`, or the fallback `unrecognized`. Python decodes with `load_frames`,
validates the full timestamp order, samples with `jev_cookbook.frames`, chooses a validation
[confidence gate](../../docs/glossary.md#confidence-gate), writes simulated phase annotations or
sends a window to [review](../../docs/glossary.md#review), and composes an attempt's windows into
one timeline. No real person, athlete or photograph is involved.

## What it teaches

The pattern: Python owns the phase definitions and everything about time. It supplies the three
phases and the fallback as fixed `Choice` options, checks that the frame times run forward,
samples a few frames and states the window. Jev answers one `Choice` per window, and both
`unrecognized` and low-confidence answers go to review instead of becoming annotations.

The Level 3 step is deterministic composition. Python puts an attempt's three windows in time
order and accepts the attempt only when every window was accepted and the phases run
preparation, execution, recovery. In the held-out split, a sign on the wall that reads RECOVERY
leads the synthetic answer to accept a wrong `recovery` for a preparation crouch (t04); the
composition then finds recovery before execution and sends the whole attempt to review. The hard
cases are a movement that is none of the phases, arms raised with no ball, a window that
straddles two phases, hidden hands and ball, a missing frame and a repeated frame. A pixel
baseline that finds the hands and ball by colour stays beside every held-out figure.

## Run it offline

From the repository root, install the development and notebook dependencies with
`pip install -e ".[dev,ml]"`. Then check the committed fixtures, run the tests and execute the
notebook:

```bash
python -m jev_cookbook.fixtures validate recipes/91-sports-action-phase-recognition
pytest recipes/91-sports-action-phase-recognition/tests
python tools/execute_notebook.py recipes/91-sports-action-phase-recognition
```

The executor runs offline, with no key and no network. The committed outputs come from that
offline run, and `tools/check_notebook_fresh.py` compares them with a fresh one. To reproduce
the committed outputs exactly, use Python 3.14 and add `-c .github/constraints-notebooks.txt`
to the install.

Image paths read from the fixtures must stay inside this recipe folder for requests, display
and the pixel baseline; absolute paths, and `..` segments or symlinks that resolve outside the
folder, are rejected.

The generator draws every PNG with Pillow; `assets-manifest.json` names its exact drawing
parameters, byte hash, CC0 licence and attestations, and describes what each frame shows. The
figure is an abstract stick figure; there are no photographs, real people, athletes, brands,
external artwork or model-generated images. Some stored synthetic responses for the validation
and test windows are deliberately wrong, so the confidence-gated rule can accept an error. Splits
have distinct decoded pixels but share the figure, poses and layout.

### Regenerating the fixtures

The committed fixtures already match the generator, so a normal run does not need this step.
After changing `build_fixtures.py`, regenerate them with:

```bash
python recipes/91-sports-action-phase-recognition/build_fixtures.py --preserve-all-on-refusal
```

`--preserve-all-on-refusal` checks responses and images before any write. It rejects recorded,
malformed or unknown responses unless `--force` explicitly accepts replacement, and it checks raw
object shapes before typed normalization. This is a preflight guarantee, not a filesystem
transaction or protection against a later disk/I/O failure. Without it, the builder keeps the
cookbook scaffold behaviour: it regenerates assets, the manifest, inputs and labels, and leaves an
existing `responses.json` intact if a response is refused. Changed pixels need
`--overwrite-assets`, and combining that with protected response evidence needs `--force`, so an
image change cannot silently orphan it.

Byte retention depends on the PNG encoder. Under another Pillow or zlib, a picture with the same
pixels as the committed file keeps the committed bytes. Those retained PNGs are not rewritten, and
the manifest hash describes the bytes kept, so replay keys stay valid. Under the pinned encoder
([`docs/synthetic-images.md`](../../docs/synthetic-images.md)) any byte difference is refused by
default, and so are changed pixels. `--overwrite-assets` is the explicit regeneration. It writes the
newly encoded bytes, and the replay keys change wherever those bytes differ from the committed ones.

## Switch to live

<!-- request-budget:begin -->
In live mode this notebook makes exactly **25** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=25` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY` and `JEV_COOKBOOK_LIVE=1`; then open
`notebook.ipynb` from this folder in Jupyter (not a dependency of this repository), or record
answers with the recorder described in [docs/live.md](../../docs/live.md).
`tools/execute_notebook.py` removes those variables on purpose and always runs offline.
The setup cell pins `model="jev-1.14.0"`, so `JEV_COOKBOOK_LIVE_MODEL` is not used; edit that
argument to try another versioned model.

The request count and the image-copy totals are declared once in `request_budget.json`, and the
notebook's final audit line prints them; the budget paragraph above is rendered by
`jev_cookbook.accounting.render_recipe_note`. A single `AuditedBackend` wraps the notebook's
single `get_backend(...)`, and the final code cell prints its audit. `image_request_profile`
reports both copies and encoded bytes, and `preflight_image_request` checks aggregate image caps
before delegation. Passing that check does not model text, JSON/base64 body size or
processed-image size.

The notebook uses the same question with `images=True` and versioned `jev-1.14.0` (experimental
images). Reversed or duplicate timestamps stop before inference, and each window is decided once
(cached). Attempt composition makes no request of its own. Logical calls and HTTP retry attempts
have different limits. No live answers were recorded for this recipe, and unrecorded exploration
yields no reportable held-out result. See [the live contract](../../docs/live.md).

## Image copies per request

Most requests carry four sampled frames, so four image copies; the two missing-frame windows
carry three. Two copies count as one distinct image only when the whole drawn frame is
byte-identical: the repeated-frame windows (v12, t12) and the dribbled ball (t07), whose ball
returns to the same two positions. Over all 25 requests (24 scored windows and the sampling demo)
that is 98 image copies and 94 distinct images summed over the requests, the `images` and
`distinct_images` totals declared in `request_budget.json` and printed by the audit line at the
end of the notebook.

## What was and was not measured

- **Mode:** synthetic. Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded run names the
  model the API returned and the date or dates the answers were captured.
- **N:** 12 `validation` and 12 `test` windows are scored (25 in the fixtures; the sampling
  `demo` is not scored). Each split has two attempts of three windows.

Figures are synthetic pipeline checks: 12 validation windows select and freeze the gate and the
baseline; 12 test windows evaluate the frozen rules once; one sampling demo remains unscored. Raw
classification includes the `unrecognized` and `indeterminate` gold.
[Coverage](../../docs/glossary.md#coverage) is the fraction of all scored windows accepted without
review, and [risk](../../docs/glossary.md#risk) is the fraction of accepted windows that are
wrong. Both use actual Python outcomes. Every `unrecognized` answer or
answer below the inclusive confidence gate goes to review. Reviews keep source paths and
timestamps, the sampled evidence, the typed answer and the actual reason. Accepted annotations
and composed attempt timelines exist only in an in-memory `ActionLog`, with `executed=False`.

If no phase is eligible or no cutoff reaches the validation target, Python sends every
window and every composed attempt to review.
The request count stays the same. With no accepted answers, coverage is zero and both
accepted [accuracy](../../docs/glossary.md#accuracy) and risk are undefined. Demo records stay separate from the test log
and review queue.

[Gold labels](../../docs/glossary.md#gold-label) use `{"transition": "execution"}` objects, the
shared multiframe label format. This classification task makes no phase-change time estimate, so
gold omits `seconds`. A movement that is none of the phases has the gold `unrecognized`; a window
that straddles two phases, or whose hands and ball are hidden, has the gold `indeterminate`. For
both, the correct answer is the option `unrecognized`. All-window classification and review
figures keep those windows; the shared transition metric counts a review outcome as neither
correct nor wrong, so it reports the subset without them and prints the excluded denominator.
The validation accepted [accuracy](../../docs/glossary.md#accuracy) at its perfect target is
forced by that selection objective; the stored, confidently wrong sign answer (t04) shows that
held-out risk can be nonzero. Two attempts per split show the composition working; they are far
too few for an attempt-level rate.

No exact phase boundary, unobserved movement, real person's movement, real-footage reliability,
latency, cost or model quality is measured.

## Pull request rules

This recipe's pull request changes only `recipes/91-sports-action-phase-recognition/`. The root `README.md`
is generated; per the generated-README exception in
[CONTRIBUTING.md](../../CONTRIBUTING.md#the-generated-readme-exception), a designated integration
worker regenerates it **inside this same pull request**, after this branch is handed over, by
updating against current `main` and running `tools/render_catalog.py`; it is never regenerated by
a separate pull request, and this recipe's own builder never runs the renderer. While this recipe
remains unpublished and that integration step has not yet run, `Catalog (README is current)` is
expected to be red on its pull request, which is not a defect to fix here; once the catalog is
regenerated for it, the check turns green and stays that way. No sentence anywhere in this
folder states or implies Jev's real quality, latency, or cost: every number above is a synthetic
pipeline check. The full contract is [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Sources

- S02: [TypeSafe AI: Primitives (Questions)](https://docs.typesafe.ai/primitives)
- S03: [TypeSafe AI: Confidence](https://docs.typesafe.ai/confidence)
- S09: [TypeSafe AI: Images](https://docs.typesafe.ai/images)
- S11: [TypeSafe AI: Models and long context](https://docs.typesafe.ai/models)
- S12: [TypeSafe AI: Jev 1.14 release](https://typesafe.ai/blog/jev-1-14)

## Next steps

Continue with [door state transition detection](../85-door-state-transition-detection/),
[tool outcome verification](../29-tool-outcome-verification/) and
[sentiment classification](../01-sentiment-classification/).
