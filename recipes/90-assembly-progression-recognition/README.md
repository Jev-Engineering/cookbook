# Assembly progression recognition

**Recipe 90** · Level 3 (Intermediate) · Decision type: `Choice`

An assembly monitor built from chronological still frames of an invented desktop arch fixture.
Jev names the predefined stage visible in each sampled frame (`base`, `posts`, `bridge`, `cap`,
`unknown` or `uncertain`). Python decodes the frames with `load_frames`, checks the timestamp
order, samples with `jev_cookbook.frames`, reads the stage sequence, chooses a validation
[confidence gate](../../docs/glossary.md#confidence-gate), and writes simulated stage notes or
sends a sequence to [review](../../docs/glossary.md#review). No hardware is involved.

## What it teaches

The pattern: Python owns time and order. It decodes the frames, checks that their timestamps run
forward, samples three of them and states the window. Jev answers one `Choice` per sampled frame,
all in one request, with `unknown` for a part outside the predefined stages and `uncertain` as an
explicit way to defer. Python then reads the sequence: the stage reached is the last sampled
frame's stage, unless a frame shows no stage clearly (`indeterminate`), matches no stage
(`unknown`), or the stages go backwards (`inconsistent`). Those three readings, and any reading
whose lowest frame confidence is below the gate, go to review instead of becoming a stage note.

The hard cases are a sequence that stops early, a stage that goes backwards between frames, and a
last frame that matches no stage. Distractors include a bridge or cap lying loose on the bench, a
sign leaning on the posts and a hand covering the top of the fixture. A pixel baseline counts
part colours in a fixed region and reads the same sequence rules; loose parts, covers and camera
shifts challenge it.

## Run it offline

From the repository root, install the development and notebook dependencies with
`pip install -e ".[dev,ml]"`. Then check the committed fixtures, run the tests and execute the
notebook:

```bash
python -m jev_cookbook.fixtures validate recipes/90-assembly-progression-recognition
pytest recipes/90-assembly-progression-recognition/tests
python tools/execute_notebook.py recipes/90-assembly-progression-recognition
```

The executor runs offline, with no key and no network. The committed outputs come from that
offline run, and `tools/check_notebook_fresh.py` compares them with a fresh one. To reproduce
the committed outputs exactly, use Python 3.14 and add `-c .github/constraints-notebooks.txt`
to the install.

Image paths read from the fixtures must stay inside this recipe folder for requests, display
and the pixel baseline; absolute paths, and `..` segments or symlinks that resolve outside the
folder, are rejected.

The generator draws every PNG with Pillow; `assets-manifest.json` names its exact drawing
parameters, byte hash, CC0 licence and attestations, and describes what each frame shows. There
are no photographs, real people, brands, external artwork or model-generated images. Some stored
synthetic responses for the validation and test frames are deliberately wrong, so the
confidence-gated rule can accept an error. Splits have distinct decoded pixels but share drawing
families and layouts.

### Regenerating the fixtures

The committed fixtures already match the generator, so a normal run does not need this step.
After changing `build_fixtures.py`, regenerate them with:

```bash
python recipes/90-assembly-progression-recognition/build_fixtures.py --preserve-all-on-refusal
```

`--preserve-all-on-refusal` checks responses and images before any write. It rejects recorded,
malformed or unknown responses unless `--force` explicitly accepts replacement. Without it, the
builder keeps the cookbook scaffold behaviour: it regenerates assets, the manifest, inputs and
labels, and leaves an existing `responses.json` intact if a response is refused. Changed pixels
need `--overwrite-assets`, and combining that with protected response evidence needs `--force`,
so an image change cannot silently orphan it.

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

The notebook uses the same questions with `images=True` and versioned `jev-1.14.0` (experimental
images). Reversed or duplicate timestamps stop before inference, and each example is decided
once (cached). No live answers were recorded for this recipe, and unrecorded exploration yields
no reportable held-out result. See [the live contract](../../docs/live.md).

## Image copies per request

Each request carries three sampled frames, so three image copies. Every sampled frame in these
fixtures is drawn with its own camera wobble, so no two copies in one request are byte-identical.
Over all 25 requests (24 scored examples and the sampling demo) that is 75 image copies and 75
distinct images summed over the requests, the `images` and `distinct_images` totals declared in
`request_budget.json` and printed by the audit line at the end of the notebook.

## What was and was not measured

- **Mode:** synthetic. Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded run names the
  model the API returned and the date or dates the answers were captured.
- **N:** 12 `validation` and 12 `test` sequences are scored (25 in the fixtures; the sampling
  `demo` is not scored).

These synthetic pipeline checks use 12 validation sequences to select and freeze the gate and
baseline, then 12 test sequences to evaluate the frozen rules once. The sampling demo remains
unscored. Raw classification includes the review readings. [Coverage](../../docs/glossary.md#coverage)
is the fraction of all test sequences that get an accepted stage note. [Risk](../../docs/glossary.md#risk)
is the fraction of accepted notes that name the wrong stage. It is undefined if no note is accepted.

The `Choice` rule sends every `unknown`, `indeterminate` or `inconsistent` reading to review.
It also sends a stage reading to review if any sampled frame falls below the confidence
threshold. Reviews retain source paths and timestamps, the sampled evidence, the typed
answers and the actual reason. Accepted stage notes exist only in an in-memory `ActionLog`,
with `executed=False`.

If no stage reading is eligible or no cutoff reaches the validation target, Python sends
every sequence to review.
The request count stays the same. With no accepted answers, coverage is zero and both
accepted [accuracy](../../docs/glossary.md#accuracy) and risk are undefined. Demo records stay separate from the test log
and review queue.

[Gold labels](../../docs/glossary.md#gold-label) use `{"transition": "bridge"}` objects. This
classification task makes no stage-time estimate, so gold omits `seconds`. A sequence that cannot
be told from its sampled frames has gold `indeterminate`, and the correct answer for such a frame
is the option `uncertain`; `unknown` and `inconsistent` gold mark the other two review cases.
All-sequence classification and review figures retain those examples; the shared transition
metric counts a review prediction as neither right nor wrong, so it reports the subset without
them and prints the excluded denominator. Both the Choice rule and the pixel baseline appear
beside the held-out metrics, with sampling, order, review policy and denominators. The validation
accepted [accuracy](../../docs/glossary.md#accuracy) at its perfect target is forced by that
selection objective; the stored, confidently wrong answer about a loose cap (t10) shows that
held-out risk can be nonzero.

No exact stage-change time, stages skipped between captures, real-camera reliability, latency,
cost or model quality is measured.

## Pull request rules

This recipe's pull request changes only `recipes/90-assembly-progression-recognition/`. The root
`README.md` is generated; per the generated-README exception in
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

Continue with [abstention and review queues](../38-abstention-and-review-queues/) and
[tool outcome verification](../29-tool-outcome-verification/).
