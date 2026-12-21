# Conveyor jam detection

**Recipe 89** · Level 3 (Intermediate) · Decision type: `Noul` + `Score`

A conveyor monitor built from chronological still frames. Jev answers two independent `Noul`
statements (an object blocks the lane; the parcels have stopped) and one `Score` rubric for how
clearly the lane can be seen, all in one request. Python decodes with `load_frames`, validates
the timestamp order, samples with `jev_cookbook.frames`, freezes a
[business threshold](../../docs/glossary.md#business-threshold) per statement and one shared
[confidence gate](../../docs/glossary.md#confidence-gate) on `validation`, composes the finding
and writes simulated line flags or sends a sequence to [review](../../docs/glossary.md#review).
No hardware is involved.

## What it teaches

The pattern: ask the facts separately and compose them in Python. A fallen crate can block the
exit while parcels upstream still move, and a belt can stop with nothing in the way, so
`blocked` and `halted` are two statements, each with its own threshold. Each is a positive
predicate, so a high value means the condition Python acts on holds: `blocked` is an obstruction
distinct from the parcels that spans the lane at or near the exit and prevents passage, and
`halted` is at least one visible parcel with every visible parcel in the same position over the
last two sampled frames. Python turns the pair into `clear`, `blockage`, `halt` or `jam`. The
rubric's levels are words, in order, and Python, not the model, decides that levels 0 and 1
(part of the lane unseen) mean review.

Two lessons come from the gate. A confidence gate on a `Noul` withholds hesitant answers
whichever way their tag reads, so it can review a right tag, and the notebook measures with the
recipe's own routing which side of each threshold it acts on. And tags that meet their target do
not make a sequence visible: only the rubric reading does, so a rubric misread can deliver a
confident, wrong finding even when both tags are right.

The hard cases are drawn in: normal movement, a blockage with parcels still moving upstream, a
halt that starts partway through, a lone still parcel, a red bar above the belt that is not in
the lane, dim light, glare, lights out and steam over the exit. The sampling demo shows a pause
shorter than the sampling interval that leaves no trace in the three frames that were sent.

## Run it offline

From the repository root, install the development and notebook dependencies with
`pip install -e ".[dev,ml]"`. Then check the committed fixtures, run the tests and execute the
notebook:

```bash
python -m jev_cookbook.fixtures validate recipes/89-conveyor-jam-detection
pytest recipes/89-conveyor-jam-detection/tests
python tools/execute_notebook.py recipes/89-conveyor-jam-detection
```

The executor runs offline, with no key and no network. The committed outputs come from that
offline run, and `tools/check_notebook_fresh.py` compares them with a fresh one. To reproduce
the committed outputs exactly, use Python 3.14 and add `-c .github/constraints-notebooks.txt`
to the install.

Image paths read from the fixtures must stay inside this recipe folder for requests and display;
absolute paths, and `..` segments or symlinks that resolve outside the folder, are rejected.

The generator draws every PNG with Pillow; `assets-manifest.json` names its exact drawing
parameters, byte hash, CC0 licence and attestations, and describes what each frame shows
([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)). There are no
photographs, real places, brands, external artwork or model-generated images. Some stored
synthetic responses are deliberately wrong, so the frozen rule can accept an error. Splits have
distinct decoded pixels but share drawing families and layouts.

### Regenerating the fixtures

The committed fixtures already match the generator, so a normal run does not need this step.
After changing `build_fixtures.py`, regenerate them with:

```bash
python recipes/89-conveyor-jam-detection/build_fixtures.py --preserve-all-on-refusal
```

`--preserve-all-on-refusal` checks responses and images before any write. It rejects recorded,
malformed or unknown responses unless `--force` explicitly accepts replacement, and it checks raw
object shapes before typed normalization. This is a preflight guarantee, not a filesystem
transaction. Changed pixels need `--overwrite-assets`, and combining that with protected response
evidence needs `--force`, so an image change cannot silently orphan it.

Byte retention depends on the PNG encoder. Under another Pillow or zlib, a picture with the same
pixels as the committed file keeps the committed bytes. Those retained PNGs are not rewritten, and
the manifest hash describes the bytes kept, so replay keys stay valid. Under the pinned encoder
([`docs/synthetic-images.md`](../../docs/synthetic-images.md)) any byte difference is refused by
default, and so are changed pixels. `--overwrite-assets` is the explicit regeneration. It writes the
newly encoded bytes, and the replay keys change with them.

## Switch to live

<!-- request-budget:begin -->
In live mode this notebook makes exactly **26** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=26` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

If validation finds no readable examples or cannot choose both thresholds and the gate,
Python sends every observation to review. Fractions over accepted findings are undefined
on any split where the rule accepts none.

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

Each request carries three sampled frames, so three image copies, and the three questions share
them. A status lamp drawn above the belt steps along every frame, so even a stopped belt never
gives two byte-identical frames, and every copy is a distinct image. Over all 26 requests (25
scored examples and the sampling demo) that is 78 image copies and 78 distinct images summed over
the requests, the `images` and `distinct_images` totals declared in `request_budget.json` and
printed by the audit line at the end of the notebook.

## What was and was not measured

- **Mode:** synthetic. Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded run names the
  model the API returned and the date or dates the answers were captured.
- **N:** 13 `validation` and 12 `test` sequences are scored (26 in the fixtures; the sampling
  `demo` is not scored).

Figures are synthetic pipeline checks. The 13 validation sequences select and freeze both
thresholds and the gate; the 12 test sequences evaluate the frozen rule once. Each statement's
[accuracy](../../docs/glossary.md#accuracy) is printed with its gold-true and gold-false counts,
and the rubric's exact agreement with labeled levels beside both level distributions. The
composed finding's [coverage](../../docs/glossary.md#coverage) is the fraction of all scored
sequences accepted without review. Its [risk](../../docs/glossary.md#risk) is the fraction of
accepted findings that are wrong. Both come from Python's actual outcomes, and a lane read below
level 2, a lower confidence below the gate, a malformed answer and an invalid time sequence all
go to review. Reviews keep source paths and timestamps, the sampled evidence, the typed answer and the
actual reason. Accepted findings exist only in an in-memory `ActionLog`, with `executed=False`.

[Gold labels](../../docs/glossary.md#gold-label) hold both statements' values, the rubric level
and an event object in the shared transition-label format, `{"transition": "jam"}`. This task
makes no event-time estimate, so gold omits `seconds`. A belt that cannot be judged from the
frames has gold `indeterminate`, and its correct outcome is a review. All-sequence figures keep
those rows; the shared transition metric counts a review as `uncertain`, so it reports the
subset without them and prints the excluded denominator. The gate requires every pooled
validation tag it accepts to be correct. A wrong rubric reading can still let an unreadable
lane through. Two confidently wrong stored test answers (a shadow over the exit and steam
that hides it) show that held-out risk can be nonzero.

The gate is measured, not assumed. For each statement the notebook sweeps its probability over a
401-point grid at the frozen thresholds and gate, with a readable partner (a confident no and the
rubric at its clearest level), routes every point with the recipe's own `route` once with the
gate and once with a gate of 0, and counts the changes on each side of that statement's business
threshold. It prints two readable test sequences that the gate reviews although their tags are
right (t05, `halted` 0.52 below 0.72; t12, `blocked` 0.60 below 0.64). On a copy of `validation`
it gives the steam sequence v11 the answers of t10 (`blocked` 0.12, `halted` 0.30, rubric read at
level 2). Both tags are right, and the pooled tag error count stays the same. Python delivers
`clear` for a belt whose gold is `indeterminate`, and validation accepted accuracy falls from 8
of 8 to 8 of 9. The copy changes no stored answer, and every one of these figures is a synthetic
pipeline check and, for the copy, a selection step.

No stop instant, duration of a halt, unsampled pause, real-camera reliability, latency, cost or
model quality is measured.

## Pull request rules

This recipe's pull request changes only `recipes/89-conveyor-jam-detection/`. The root `README.md`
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

Continue with [change evidence review](../25-change-evidence-review/),
[response clarity scoring](../03-response-clarity-scoring/) and
[tool outcome verification](../29-tool-outcome-verification/).
