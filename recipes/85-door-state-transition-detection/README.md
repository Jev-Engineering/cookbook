# Door state transition detection

**Recipe 85** · Level 2 (Easy) · Decision type: `Choice`

A door monitor built from chronological still frames. Jev supplies one bounded judgment:
`opened`, `closed`, `unchanged`, or `uncertain`. Python decodes with `load_frames`, validates
the full timestamp order, samples with `jev_cookbook.frames`, chooses a validation [confidence gate](../../docs/glossary.md#confidence-gate), and writes simulated observations
or sends an observation to [review](../../docs/glossary.md#review). No hardware is involved.

## What it teaches

The sampling demo shows why identical sampled endpoints cannot prove that no opening occurred
between captures, and held-out test example t09 scores the opposite case, a door that opens
only at the last sampled frame.
Fixture-derived image paths are contained to the recipe root for requests, display and
the pixel baseline; absolute paths and escaping traversal/symlinks are rejected. A pixel baseline
measures dark-gap area and motion in a fixed region; lighting, shadows,
camera shifts, absent doors, partial visibility and occlusion challenge it.

## Run it offline

From the repository root, use Python 3.14 and install the pinned notebook dependencies with
`pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (or `pip install -e ".[dev]"` to
run only the checks and tests). Then check the committed fixtures, run the tests and execute the
notebook:

```bash
python -m jev_cookbook.fixtures validate recipes/85-door-state-transition-detection
pytest recipes/85-door-state-transition-detection/tests
python tools/execute_notebook.py recipes/85-door-state-transition-detection
```

The executor runs offline, with no key and no network. The committed outputs come from that
offline run, and `tools/check_notebook_fresh.py` compares them with a fresh one.

The generator draws every PNG with Pillow; `assets-manifest.json` names its exact drawing
parameters, byte hash, CC0 licence and attestations, and describes what each frame shows. There
are no photographs, real people, brands, external artwork or model-generated images. Some stored
synthetic responses for the validation and test frames are deliberately wrong, so the
confidence-gated rule can accept an error. Splits have distinct decoded pixels but share drawing
families/layouts.

### Regenerating the fixtures

The committed fixtures already match the generator, so a normal run does not need this step.
After changing `build_fixtures.py`, regenerate them with:

```bash
python recipes/85-door-state-transition-detection/build_fixtures.py --preserve-all-on-refusal
```

`--preserve-all-on-refusal` checks responses and images before any write. It rejects recorded,
malformed or unknown responses unless `--force` explicitly accepts replacement, and it checks raw
object shapes before typed normalization. This is a preflight guarantee, not a filesystem
transaction or protection against a later disk/I/O failure. Without it, the builder keeps the
cookbook scaffold behaviour: it regenerates assets, the manifest, inputs and labels, and leaves an
existing `responses.json` intact if a response is refused. Changed pixels need
`--overwrite-assets`, and combining that with protected response evidence needs `--force`, so an
image change cannot silently orphan it.

## Switch to live

<!-- request-budget:begin -->
In live mode this notebook makes exactly **25** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=25` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

The request count and, beside it, the image-copy totals (all copies and distinct images) are
declared once in `request_budget.json`, and the notebook's final audit line prints both; the budget
paragraph above is rendered by `jev_cookbook.accounting.render_recipe_note`. A single
`AuditedBackend` wraps the notebook's single `get_backend(...)`, and the final code cell prints
its audit. Each selected frame appears once in state, so identical image bytes repeated at
several timestamps still count as several image copies; distinct assets count once per request.
`image_request_profile` reports both copies and encoded bytes, and `preflight_image_request`
checks aggregate image caps before delegation. Passing that check does not model text,
JSON/base64 body size or processed-image size.

Live mode requires explicit `JEV_COOKBOOK_LIVE=1` and `TYPESAFE_API_KEY`; install `.[live]`.
The notebook uses the same question with `images=True` and versioned `jev-1.14.0` (experimental
images). Reversed or duplicate timestamps stop before inference; cached inspection never decides an
example twice. Logical calls and HTTP retry attempts have different limits. This work
authorizes no live call, credential use or recording. Unrecorded exploration yields no
reportable held-out result. See [the live contract](../../docs/live.md).

## Image copies per request

Each request carries three sampled frames, so three image copies. Two copies count as one
distinct image only when the whole drawn frame is byte-identical, such as a door and scene that
do not change between two sampled frames. Over all 25 requests (24 scored
examples and the sampling demo) that is 75 image copies and 57 distinct images summed over the
requests, the `images` and `distinct_images` totals declared in `request_budget.json` and
printed by the audit line at the end of the notebook.

## What was and was not measured

- **Mode:** synthetic. Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded run names the
  model the API returned and the date or dates the answers were captured.
- **N:** 12 `validation` and 12 `test` sequences are scored (25 in the fixtures; the sampling
  `demo` is not scored).

Figures are synthetic pipeline checks: 12 validation sequences
select and freeze the gate and baseline; 12 test sequences evaluate the frozen rules once;
one sampling demo remains unscored. Raw classification includes `indeterminate` gold. [Coverage](../../docs/glossary.md#coverage) and [risk](../../docs/glossary.md#risk) use
actual Python outcomes: every uncertain answer or answer below the inclusive confidence gate
goes to review. Reviews retain source paths/timestamps, selected evidence, the typed answer
and actual reason. Accepted observations exist only in an in-memory `ActionLog`, with
`executed=False`.

[Gold labels](../../docs/glossary.md#gold-label) use `{"transition": "opened"}` objects. This classification task makes no event-time
estimate, so gold omits `seconds`. Gold names are resolved transitions, as the shared label
format requires: a door that cannot be told from the frames has gold `indeterminate`, and the
correct answer for it is the option `uncertain`. All-sequence classification/review figures
retain those examples; the shared transition metric counts `uncertain` as a review outcome, so
it reports the subset without them and prints the excluded `indeterminate` denominator. Both the Choice rule and pixel baseline remain beside
held-out metrics. Sampling, chronological order, uncertain policy and denominators accompany
the figures. The validation accepted [accuracy](../../docs/glossary.md#accuracy) at its perfect target is forced by that selection
objective; the preserved confidently wrong shadow answer tests that held-out risk can be nonzero.

No exact transition instant, unobserved cycle, real-camera reliability, latency, cost or model
quality is measured.

Continue with [tool outcome verification](../29-tool-outcome-verification/) and
[sentiment classification](../01-sentiment-classification/).

## Pull request rules

This recipe's pull request changes only `recipes/85-door-state-transition-detection/`. The root `README.md`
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
