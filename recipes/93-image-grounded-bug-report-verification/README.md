# Image-grounded bug report verification

**Recipe 93** · Level 3 (Intermediate) · Decision type: `Noul`

Check each claimed save symptom against an authored synthetic screenshot, description, log and
expected behavior. Four independent propositions share one request: a current error is visible,
the expected Saved marker is missing, the log explicitly reports a failed save, and the expected
page is visible. Python owns the [gold labels](../../docs/glossary.md#gold-label), exact build/run/time checks, composition, threshold
selection and every simulated queue write. Supporting supplied evidence does not establish a
bug's cause, persistence or reproducibility.

The committed notebook was executed offline against synthetic fixtures. No live inference was
performed and Jev quality, latency and cost were **not measured live**.

## Run offline

Use the pinned environment in [development](../../docs/development.md). From the repository root:

```bash
python recipes/93-image-grounded-bug-report-verification/build_fixtures.py
python -m jev_cookbook.fixtures validate recipes/93-image-grounded-bug-report-verification
python -m pytest recipes/93-image-grounded-bug-report-verification/tests -q
```

To re-execute the notebook the way CI does, run
`python tools/execute_notebook.py recipes/93-image-grounded-bug-report-verification` on a scratch
copy and compare it with `tools/check_notebook_fresh.py`. Offline replay needs no key or network;
a missing request fails clearly.

The generator draws every PNG and records its hash, parameters, licence and synthetic-content
attestations in `assets-manifest.json`. Fixture paths use the shared root-constrained loader.
Where `bytes_are_canonical()` is true, an existing screenshot must regenerate to exactly the same
bytes ([byte stability](../../docs/synthetic-images.md#byte-stability-and-regeneration)).
Where it is false, the encoder may write different but valid bytes for the same picture, and the
committed file is kept.
The generator sorts each screenshot as follows.

- **Kept.** The committed PNG passes the shared PNG checks, is an 8-bit RGB PNG
  (bit depth 8 and colour type 2 in its IHDR) and decodes to the same size and RGB pixels. The
  file stays untouched, and the manifest and replay keys hash its bytes.
- **Created.** The screenshot is missing.
- **Refused before anything is written.** Any other difference. That includes a file that fails
  the shared checks and a valid file of another format, such as RGBA with alpha zero or 16-bit
  RGB, even when it converts to the same RGB bytes.

The shared PNG checks allow only IHDR, IDAT and IEND chunks, one complete image stream and no
trailing bytes. They also require each side to be 280 to 1568 pixels, an area of 78,400 to
2,458,624 pixels and a file of at most 1 MiB. The drawn picture must pass them and be 8-bit RGB
too. Accepting a refused file requires `--overwrite-assets`. Recorded, malformed, unknown or mixed
response evidence is preserved unless `--force` is explicit, and combining asset replacement with
such evidence requires both flags. Raw response objects are checked before typed coercion. Tests
use disposable copies only.

## Composition and evaluation

One screenshot can support an error claim while contradicting a missing-confirmation claim, and
logs can disagree with either. `compose` accepts a coherent positive or coherent negative only;
contradictions, a wrong page, missing artifacts, invalid answers, ties and low certainty require
human [review](../../docs/glossary.md#review). `dispatch` writes only to an in-memory `ReviewQueue` or an `ActionLog` whose records
have `executed=False`. Each write retains every typed answer, the description, expected behavior,
interaction/capture metadata, screenshot digest/path and the original log lines with stable
pointers for every proposition. `side_effects.json` declares its two notebook call sites; the
request cache is declared as bookkeeping only. Nothing updates an external ticket.

The original 12 validation reports, 12 held-out test reports, two demonstrations, labels and
scripted probabilities are preserved. Ten additional authored truth-combination controls in each scored
split complete all 16 admitted truth combinations. Each component may vary independently: a
failure indicator may coexist with Saved, logs may contradict pixels, and the wrong page may
show either status. These controls are synthetic fixtures, not a new blinded study. Every
proposition is gold-true and gold-false in both splits, and tests flip each proposition on a
committed row to prove it changes the composition.

Threshold selection uses only the original validation cohort, fixed by `SELECTION_IDS`, so the
additional controls cannot dilute its mistakes. `select_confidence_threshold` selects the
lowest observed positive derived certainty meeting `target_accuracy=0.95` among eligible claims
in its 48 pooled claim judgments. Zero derived certainty always requires review, including exact
ties and numerical near-ties; these claims supply neither threshold candidates nor answered
[accuracy](../../docs/glossary.md#accuracy) credit. All 48 claims remain in the displayed total and review denominators. If no claim
has positive certainty, selection raises `ValueError`: no policy can be chosen and no validation
accuracy floor is claimed. Otherwise that floor is forced by selection on the actually answered
claims; held-out accuracy and report accuracy are not. The scalar is frozen before obtaining test
answers. There are 22 validation reports and 22
test reports in the combined panels (88 propositions in each), plus two unscored demonstrations.
The original held-out panel and the added-control panel remain separate beside the combined
panel, with explicit denominators. The original confidently wrong `t11` page judgment remains an
accepted mistake.

In each synthetic test panel, report [coverage](../../docs/glossary.md#coverage) is the fraction
of all reports the rule answers with a positive or negative finding. [Risk](../../docs/glossary.md#risk)
is the fraction of those findings that disagree with the gold disposition. The added controls
all require review and their scripted answers reproduce their gold bits, so the Noul rule sends
every control to review by construction. With no answered reports in that panel, accuracy among
answers and risk are undefined (`NaN`).

For each proposition, coverage counts the judgments that pass its gate out of all judgments of
that proposition in the split. Risk counts errors among the judgments that pass. The deterministic
baseline's per-proposition coverage is one by construction because it emits every tag without a
[confidence gate](../../docs/glossary.md#confidence-gate). Its report can still go to review.

The fixed text-and-pixel baseline reads the same screenshot and logs, with the same metadata
interlocks. It detects a red banner and green confirmation but cannot read the page title or
distinguish a red help example. Every report panel shows both methods. Per-proposition reports
show gold-true/gold-false counts, raw accuracy, answered/review counts, coverage, review rate and
risk among answers; report metrics use `evaluate_outcomes` with the rule's actual acceptance
flags. Review counts as abstention. All synthetic figures are labelled pipeline checks beside
the number; validation and queue-count diagnostics also carry the selection-step label. A grid
diagnostic runs the shipped composition with and without each gate, holding other answers fixed,
and splits changed outcomes below and at/above 0.5.

## Switch to live

Experimental image mode is opt-in, with `JEV_COOKBOOK_LIVE=1` and `TYPESAFE_API_KEY` supplied only
through the environment. The notebook uses the same questions in either mode, pins `jev-1.14.0`
and wraps its sole `get_backend(...)` in `AuditedBackend(..., label="main")`. The session caches
repeated requests; the final cell prints the audit. No live call, credential or recording is
authorized by this issue.

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **46** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=46` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

Every request has four independent Noul propositions and one image copy, shared once in state;
no question repeats the image reference. The declared aggregate image counts match the request
count. `image_request_profile` reports copies, distinct uploads, distinct bytes and expanded
bytes; `preflight_image_request` applies the shared aggregate-size limits before backend use.
This byte preflight excludes text, framing and API post-processing and is not an image-token,
latency or billing estimate.

For separately authorized future recording, `capture.py` writes to a new recipe copy, refuses
existing output paths, disables retries and takes its cap from `request_budget.json`. Its mock
client tests exercise recording/replay without a network. Unrecorded live exploration suppresses
held-out metrics; only recorded inference with model/date/N could support a model-quality claim.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers). Not measured live.

All response provenance is `synthetic`. Model, capture date, input/output token counts, inference
latency and cost remain unknown; no replay timing is presented as model latency. The 46 PNGs
are 480 × 360 drawings of an invented UI. The sample exercises missing visual support, mixed
symptoms, conflicting logs, amber errors, benign help, wrong pages, metadata mismatches and
instructions embedded in descriptions. The assumed-trusted capture manifest is an association
check, not authentication. This does not measure other layouts, OCR robustness, causal diagnosis
or adversarial security.

## Pull request rules

This recipe's pull request changes only `recipes/93-image-grounded-bug-report-verification/`. The root `README.md` is generated; per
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

Read before reconciling the questions on 2026-11-19:

- S02: [TypeSafe AI: Primitives (Questions)](https://docs.typesafe.ai/primitives)
- S03: [TypeSafe AI: Confidence](https://docs.typesafe.ai/confidence)
- S09: [TypeSafe AI: Images](https://docs.typesafe.ai/images)
- S11: [TypeSafe AI: Models and long context](https://docs.typesafe.ai/models)
- S12: [TypeSafe AI: Jev 1.14 release](https://typesafe.ai/blog/jev-1-14)

See [image helpers](../../docs/vision.md), [fixture rules](../../docs/fixtures.md),
[offline/live disclosure](../../docs/offline-and-live.md) and [simulation](../../docs/simulation.md).
