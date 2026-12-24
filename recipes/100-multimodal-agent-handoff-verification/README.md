# Multimodal agent handoff verification

**Recipe 100** · Level 4 (Advanced) · Decision type: `Choice` + `Noul`

An export agent reports what happened to a job, and a second agent may pick up the exported file
only if that report holds. One request asks four independent questions about the same evidence: a
`Choice` classifies what the report claims (`complete`, `partial`, `failed`, or the fallback
`unclear`), and three `Noul` propositions check, independently of that classification, whether the
screenshot shows every requested step done, whether the tool record says every step completed,
and whether the screenshot shows the requested artifact revision. Python owns the
[gold labels](../../docs/glossary.md#gold-label), the evidence envelope (task, attempt, artifact,
revision, freshness, recipient allowlist), both [confidence gates](../../docs/glossary.md#confidence-gate), the composition, one handoff per
attempt and every simulated write. The model grants no permission, and no real handoff occurs.

The committed notebook was executed offline against synthetic fixtures. No live inference was
performed and Jev quality, latency and cost were **not measured live**.

## Run offline

Use the pinned environment in [development](../../docs/development.md). From the repository root:

```bash
python recipes/100-multimodal-agent-handoff-verification/build_fixtures.py
python -m jev_cookbook.fixtures validate recipes/100-multimodal-agent-handoff-verification
python -m pytest recipes/100-multimodal-agent-handoff-verification/tests -q
```

To re-execute the notebook the way CI does, run
`python tools/execute_notebook.py recipes/100-multimodal-agent-handoff-verification` on a scratch
copy and compare it with `tools/check_notebook_fresh.py`. Offline replay needs no key or network;
a missing request fails clearly.

`build_fixtures.py` draws every PNG of an invented export panel and records its hash, parameters,
licence and synthetic-content attestations in `assets-manifest.json`
([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)). Fixture paths use the
shared root-constrained loader.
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
too. Accepting a refused file requires `--overwrite-assets`. Recorded, malformed or unknown
response evidence is preserved unless `--force` is explicit, and raw response objects are checked
before typed coercion.

## Composition and evaluation

`compose` permits a handoff only when the envelope checks pass, the report is classified
`complete`, and the screenshot, the tool record and the artifact check all support it. A report
that is `partial`, `failed` or `unclear` goes to [review](../../docs/glossary.md#review), and so
do an unreadable or different artifact, a screenshot and tool record that disagree, and evidence
that cannot verify the claim. `route` adds the two frozen confidence gates, invalid answers and a
second handoff for the same task and attempt, all of which also go to review. `dispatch` writes
only to an in-memory `ReviewQueue` or an `ActionLog` whose records have `executed=False`; each
write keeps the agent report, the requested artifact, every typed answer and one evidence link per
question, including every tool line with a stable pointer. `side_effects.json` declares the two
notebook call sites, and the request cache is declared as bookkeeping only.

The fixtures hold 13 validation reports, 16 held-out test reports and two unscored
demonstrations. They include the hard cases a handoff check has to catch: a report claiming success while
the tool record shows a failed write, a finished screenshot contradicted by the tool record, and
reports that cannot be verified because a loading overlay hides the panel or the tool record
stops early. Others cover an instruction embedded in a report or a tool line, a quoted success
note in the screenshot, an earlier revision on screen, an unreadable artifact name, a muted
theme, stale evidence, evidence from another attempt, a changed revision and a recipient that is
not allowlisted. The three claims vary independently, and both scored splits hold all 8 truth
combinations, with every proposition gold-true and gold-false in each. The demonstrations show a
permitted handoff and a refused second handoff for the same attempt.

Two thresholds are chosen on validation with `select_confidence_threshold` and
`target_accuracy=0.95`, then frozen before any test answer is read: one over the `Choice` answers,
one over the pooled claim certainties. Zero confidence always requires review and supplies no
candidate. Selection forces the 95% floor among the validation answers each gate accepts and
nothing else.

On the synthetic test split, disposition [coverage](../../docs/glossary.md#coverage) is the
fraction of all reports the rule hands off. [Risk](../../docs/glossary.md#risk) is the fraction
of those handoffs that should have gone to review. With no handoffs, risk is undefined.
Disposition [accuracy](../../docs/glossary.md#accuracy) counts correct handoffs and correct
reviews across all reports. For `Choice` and each proposition, coverage is the fraction of
judgments passing that question's gate and risk is the fraction of those accepted judgments
that are wrong. Raw accuracy includes judgments the gate rejects. A report can pass a
question's gate and still go to review.

A grid diagnostic runs the shipped rule with and without the claim gate and splits changed
outcomes below and at or above 0.5. One held-out report with an unreadable artifact name stays
an accepted mistake because its synthetic artifact answer is confidently wrong. Every
synthetic figure is labelled a pipeline check beside the number, and validation figures also
carry the selection-step label.

## Switch to live

Experimental image mode is opt-in, with `JEV_COOKBOOK_LIVE=1` and `TYPESAFE_API_KEY` supplied only
through the environment. The notebook uses the same questions in either mode, pins `jev-1.14.0`
and wraps its sole `get_backend(...)` in `AuditedBackend(..., label="main")`. The session caches
repeated requests; the final cell prints the audit. No live call, credential or recording is
part of this recipe's committed run.

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **31** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=31` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

Every request has one `Choice`, three `Noul` propositions and one image copy, shared once in
state; no question repeats the image reference, so the image count equals the request count.
`image_request_profile` reports copies, distinct uploads, distinct bytes and expanded bytes, and
`preflight_image_request` applies the shared aggregate-size limits before backend use. This byte
preflight excludes text and framing and is not an image-token, latency or billing estimate.

For separately authorized future recording, `capture.py` writes to a new recipe copy, refuses
existing output paths, disables retries and takes its cap from `request_budget.json`. Its mock
client test exercises recording and replay without a network. Unrecorded live exploration
suppresses held-out metrics; only recorded inference with model, date and N could support a
model-quality claim.

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 13 validation reports and 16 test reports are scored; the 2 demonstrations are not.

All response provenance is `synthetic`. Model, capture date, input and output token counts,
inference latency and cost remain unknown; no replay timing is presented as model latency. The 31
PNGs are 480 × 360 drawings of one invented export panel. The envelope checks are an association
check, not authentication. This does not measure other layouts, OCR robustness, real agents, real
handoffs or adversarial security.

## Pull request rules

This recipe's pull request changes only `recipes/100-multimodal-agent-handoff-verification/`. The root `README.md` is generated; per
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

See [image helpers](../../docs/vision.md), [fixture rules](../../docs/fixtures.md),
[offline/live disclosure](../../docs/offline-and-live.md) and [simulation](../../docs/simulation.md).
