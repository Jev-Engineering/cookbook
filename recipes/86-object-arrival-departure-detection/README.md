# Object arrival/departure detection

**Recipe 86** · Level 2 (Easy) · Decision type: `Choice`

A delivery-mat monitor built from chronological still frames. Python names the object to look
for, and Jev supplies one bounded judgment: `appeared`, `disappeared`, `remained`, or
`uncertain`. Python decodes with `load_frames`, validates the full timestamp order, samples with
`jev_cookbook.frames`, chooses a validation [confidence gate](../../docs/glossary.md#confidence-gate),
and writes simulated observations or sends an observation to [review](../../docs/glossary.md#review).
No camera, delivery or pickup is involved.

## What it teaches

The pattern: Python owns everything about time and about what to look for. It decodes the
frames, checks that their timestamps run forward, samples a few of them, states the window and
passes the object description and the fixed options through unchanged. Jev answers one `Choice`
over those sampled frames, with `uncertain` as an explicit way to defer, and both `uncertain`
and low-confidence answers go to review instead of becoming observations.

Python also decides the rule for a brief gap and writes it into the option criteria: an object
hidden behind something in one middle frame, but visible before and after, counts as
`remained`, so no per-frame question is asked. A view blocked at the first or last frame means
`uncertain`. The sampling demo shows why identical sampled frames cannot prove the parcel never
left between captures, and the held-out look-alike case shows a crate arriving where the
specified parcel never does. A pixel baseline counts parcel-coloured pixels in a fixed region of
the mat; look-alikes, a screen over the mat, lighting and camera pans challenge it.

## Run it offline

From the repository root, install the development and notebook dependencies with
`pip install -e ".[dev,ml]"`. Then check the committed fixtures, run the tests and execute the
notebook:

```bash
python -m jev_cookbook.fixtures validate recipes/86-object-arrival-departure-detection
pytest recipes/86-object-arrival-departure-detection/tests
python tools/execute_notebook.py recipes/86-object-arrival-departure-detection
```

The executor runs offline, with no key and no network. The committed outputs come from that
offline run, and `tools/check_notebook_fresh.py` compares them with a fresh one. To reproduce
the committed outputs exactly, use Python 3.14 and add `-c .github/constraints-notebooks.txt`
to the install.

Image paths read from the fixtures must stay inside this recipe folder for requests, display
and the pixel baseline; absolute paths, and `..` segments or symlinks that resolve outside the folder, are rejected.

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
python recipes/86-object-arrival-departure-detection/build_fixtures.py --preserve-all-on-refusal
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
newly encoded bytes, and the replay keys change with them.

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
single `get_backend(...)`, and the final code cell prints its audit. `image_request_profile` reports both copies and encoded bytes, and `preflight_image_request`
checks aggregate image caps before delegation. Passing that check does not model text,
JSON/base64 body size or processed-image size.

The notebook uses the same question with `images=True` and versioned `jev-1.14.0` (experimental
images). Reversed or duplicate timestamps stop before inference, and each example is decided
once (cached). Logical calls and HTTP retry attempts have different limits. No live answers were
recorded for this recipe, and unrecorded exploration yields no reportable held-out result. See [the live contract](../../docs/live.md).

## Image copies per request

Each request carries three sampled frames, so three image copies. Two copies count as one
distinct image only when the whole drawn frame is byte-identical, such as a mat and scene that
do not change between two sampled frames. Over all 25 requests (24 scored
examples and the sampling demo) that is 75 image copies and 51 distinct images summed over the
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
one sampling demo remains unscored. Raw classification includes `indeterminate` gold.
[Coverage](../../docs/glossary.md#coverage) is the share of all scored sequences that the Python
policy accepts without review, and [risk](../../docs/glossary.md#risk) is the share of wrong
answers among only the accepted observations. Both use actual Python outcomes, and every
uncertain answer or answer below the inclusive confidence gate
goes to review. Reviews retain source paths/timestamps, selected evidence, the typed answer
and actual reason. Accepted observations exist only in an in-memory `ActionLog`, with
`executed=False`.

If validation has no eligible answers or no cutoff reaches 100% accepted validation
[accuracy](../../docs/glossary.md#accuracy), Python sends all parcel observations to review.
Coverage is then zero, and accepted accuracy and risk are undefined. The demo stays out of the
test log and review queue. Raw predictions and the pixel baseline are still scored.

[Gold labels](../../docs/glossary.md#gold-label) use `{"transition": "appeared"}` objects. This classification task makes no event-time
estimate, so gold omits `seconds`. Gold names are resolved transitions, as the shared label
format requires: a sequence where a screen blocks the view of the mat at the first or last frame
has gold `indeterminate`, and the correct answer for it is the option `uncertain`. A parcel
hidden in one middle frame only has gold `remained`, the same rule the option criteria state,
and so does a mat that never holds the specified parcel. All-sequence classification/review
figures retain the `indeterminate` examples; the shared transition metric counts `uncertain` as
a review outcome, so it reports the subset without them and prints the excluded `indeterminate`
denominator. Both the Choice rule and pixel baseline remain beside held-out metrics. Sampling,
chronological order, uncertain policy and denominators accompany the figures.
In this replay the cutoff meets the target by construction, so accepted validation
accuracy is perfect. The stored, confidently wrong look-
alike answer (t05) shows why held-out risk can still be nonzero.

No exact arrival or departure instant, unobserved visit, physical delivery or pickup,
real-camera reliability, latency, cost or model quality is measured.

## Pull request rules

This recipe's pull request changes only `recipes/86-object-arrival-departure-detection/`. The root `README.md`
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

Continue with [door state transition detection](../85-door-state-transition-detection/) for the
same ordered-frame pattern on a door, and [tool outcome verification](../29-tool-outcome-verification/).
