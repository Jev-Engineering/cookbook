# Visual action verification

**Recipe 88** · Level 3 (Intermediate) · Decision type: `Noul`

Compare screenshots before and after a simulated browser action to judge whether the intended UI change is visible while Python preserves the action and frame records.

A checker built from screenshots of one invented app screen, taken before and after a
simulated click. Jev answers four independent `Noul` statements about the screenshots in one
request. Python validates the action record and capture times, samples with
`jev_cookbook.frames`, composes the answers into `intended_change`, `other_change`,
`no_change` or `uncertain`, chooses a validation
[confidence gate](../../docs/glossary.md#confidence-gate), and writes simulated verifications
or sends a sequence to [review](../../docs/glossary.md#review). No browser, page or input is
touched.

## What it teaches

The pattern: Python owns the action and time. It keeps the action record (id, intent, time),
checks that exactly one screenshot comes before the action and that the rest follow it within
a settling window, samples at most three frames and writes each one's phase. Jev judges only
what the pictures show: whether the intended state is visible after the action, whether it was
already visible before, whether anything else changed, and whether a cover hides the area.
Python turns those answers into one outcome. A state that was on screen both before and after
counts as `no_change`, a state that was on screen before the action and gone afterwards counts
as `other_change` even when the separate statement about changes elsewhere is false, and a
hidden area defers as `uncertain`. Each statement counts as true only above one half.

The sampling demo keeps the first and last of four screenshots, so the saved state is visible
even though a loading frame in between is dropped. When a middle screenshot is sent, the
question about the intended state treats it as context only, to tell a passing state such as a
loading message from the settled state, and the last screenshot alone is what that statement is
about. Held-out example t07 stops at a loading
message, and its confidently wrong stored answer is accepted by the gate, which shows that a
confidence cutoff cannot catch every error. A pixel baseline compares the first and last
sampled screenshots inside and outside the area where the intended change appears; it cannot
tell a loading message from a saved one, nor a cover from a real change.

## Run it offline

From the repository root, install the development and notebook dependencies with
`pip install -e ".[dev,ml]"`. Then check the committed fixtures, run the tests and execute the
notebook:

```bash
python -m jev_cookbook.fixtures validate recipes/88-visual-action-verification
pytest recipes/88-visual-action-verification/tests
python tools/execute_notebook.py recipes/88-visual-action-verification
```

The executor runs offline, with no key and no network. The committed outputs come from that
offline run, and `tools/check_notebook_fresh.py` compares them with a fresh one. To reproduce
the committed outputs exactly, use Python 3.14 and add `-c .github/constraints-notebooks.txt`
to the install.

Image paths read from the fixtures must stay inside this recipe folder for requests, display
and the pixel baseline; absolute paths, and `..` segments or symlinks that resolve outside the
folder, are rejected.

The generator draws every PNG with Pillow; `assets-manifest.json` names its exact drawing
parameters, byte hash, CC0 licence and attestations, and describes what each screenshot shows.
There are no captures of real pages, real people, brands, external artwork or model-generated
images. Some stored synthetic responses for the validation and test sequences are deliberately
wrong, so the confidence-gated rule can accept an error. Each sequence has its own workspace
number, so splits have distinct decoded pixels, but they share the same three invented screens
and layouts.

### Regenerating the fixtures

The committed fixtures already match the generator, so a normal run does not need this step.
After changing `build_fixtures.py`, regenerate them with:

```bash
python recipes/88-visual-action-verification/build_fixtures.py --preserve-all-on-refusal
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
newly encoded bytes of each picture that differs, and the replay keys change with them.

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

The notebook uses the same questions with `images=True` and versioned `jev-1.14.0`
(experimental images). A missing or malformed action record, reversed or duplicate timestamps,
or a sequence without exactly one screenshot before the action stops before inference, and each
sequence is decided once (cached). Logical calls and HTTP retry attempts have different limits.
No live answers were recorded for this recipe, and unrecorded exploration yields no reportable
held-out result. See [the live contract](../../docs/live.md).

## Image copies per request

Each request carries the sampled screenshots of one sequence, two or three of them, so two or
three image copies. Two copies count as one distinct image only when the whole drawn screenshot
is byte-identical, which happens here when nothing on the screen changed between the first and
last sampled screenshot. Over all 25 requests (24 scored examples and the sampling demo) that is
53 image copies and 47 distinct images summed over the requests, the `images` and
`distinct_images` totals declared in `request_budget.json` and printed by the audit line at the
end of the notebook.

## What was and was not measured

- **Mode:** synthetic. Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded run names the
  model the API returned and the date or dates the answers were captured.
- **N:** 12 `validation` and 12 `test` sequences are scored (25 in the fixtures; the sampling
  `demo` is not scored).

Figures are synthetic pipeline checks: 12 validation sequences select and freeze the gate and
baseline; 12 test sequences evaluate the frozen rules once; one sampling demo remains unscored.
Raw outcome [accuracy](../../docs/glossary.md#accuracy) includes `indeterminate` gold.
[Coverage](../../docs/glossary.md#coverage) is the fraction of all scored sequences that the
Python policy accepts without review. The
[risk](../../docs/glossary.md#risk) is the fraction of accepted verdicts that are wrong. Both use
actual Python outcomes: every `uncertain` outcome or sequence whose weakest certainty is below the
inclusive confidence gate goes to review. Reviews retain the action record, source
paths/timestamps, sampled evidence, the typed answers and the actual reason. Accepted
verifications exist only in an in-memory `ActionLog`, with `executed=False`. The notebook also
measures, for each statement, how many outcomes the gate changes on each side of one half, as
[the evaluation guide](../../docs/evaluation.md#noul-three-path-pattern) asks for a gated
`Noul`. That one-statement count credits a statement only when it is the sole reason a
sequence is in review. The notebook therefore also compares `verify` with the frozen gate
against `verify` at threshold zero, which removes the whole gate and keeps every hard refusal.
It prints the identifiers and denominators for the validation and test sequences, the outcome
with and without the gate, the expected outcome and the statements under the cutoff for each
sequence that changes, and it marks as joint the sequences that change only when several
statements are removed together. Held-out t12 is such a case. With the gate it goes to review,
and without the gate it is accepted as a wrong `other_change`. These are synthetic pipeline
checks and the validation figures are a selection step.

If no cutoff reaches the validation target, Python sends every sequence to review.
There is no confidence gate to compare, so the notebook skips that comparison.
The request count stays the same. With no accepted answers, coverage is zero and both
accepted accuracy and risk are undefined. Demo records stay separate from the test log
and review queue.

[Gold labels](../../docs/glossary.md#gold-label) use `{"transition": "intended_change"}`
objects. This classification task makes no event-time estimate, so gold omits `seconds`. Gold
names are resolved transitions, as the shared label format requires: a sequence whose changed
area is covered in the last screenshot has gold `indeterminate`, and the right outcome for it is
`uncertain`. All-sequence classification/review figures retain those examples; the shared
transition metric counts `uncertain` as a review outcome, so it reports the subset without them
and prints the excluded `indeterminate` denominator. Both the `Noul` composition and the pixel
baseline remain beside held-out metrics. Sampling, chronological order, uncertain policy and
denominators accompany the figures. The validation accepted
accuracy at its perfect target is forced by that selection
objective; the stored, confidently wrong loading-message answer (t07) shows that held-out risk
can be nonzero.

No exact moment of change, unsampled intermediate state, real browser, real page, real click,
latency, cost or model quality is measured.

## Pull request rules

This recipe's pull request changes only `recipes/88-visual-action-verification/`. The root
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

Continue with [tool outcome verification](../29-tool-outcome-verification/) and
[sentiment classification](../01-sentiment-classification/).
