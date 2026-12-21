# AI livestream overlay verification

**Recipe 95** · Level 4 (Advanced) · Decision type: `Noul`

Compare gameplay frames and recorded agent state with displayed strategy, phase, and action overlays to flag unsupported status claims in a simulated livestream [review](../../docs/glossary.md#review).

A checker for the claims an AI game agent's stream overlay displays: its strategy, the game
phase and its current action. Each example is one displayed claim, the agent state the agent
recorded, and two to four timestamped frames of an invented game. Python checks the claim
against the recorded state exactly; when they agree, Jev answers three independent `Noul`
statements about the frames in one request. Python validates the records and capture times,
samples with `jev_cookbook.frames`, composes the answers into `supported`, `stale`,
`unsupported` or `uncertain` (or gives `contradicted` itself), chooses a validation
[confidence gate](../../docs/glossary.md#confidence-gate) that sends weak answers to a person
for review, and logs each decision in memory. Nothing is broadcast or posted.

## What it teaches

The pattern: Python owns the records and the time. It keeps the displayed claim and the recorded
agent state, checks that the frame times run forward and that the state was recorded no later
than the last frame and at most three seconds before it, samples at most three frames and writes
each one's position. Its exact state check comes first: a claim the agent's own record
contradicts is `contradicted`, and no request is sent. Jev judges only what the pictures show:
whether the last frame's gameplay shows the claimed value, whether an earlier frame's does, and
whether a cover hides the area. The overlay band repeats the claim inside every frame, so each
statement tells Jev to judge only the gameplay above it.

Python turns the answers into one outcome. A claim only an earlier frame shows is `stale`, the
overlay still describing a moment that has passed. A claim no frame shows is `unsupported`,
even though the recorded state agrees with it. A hidden area defers as `uncertain`.

The sampling demo keeps the first, second and last of four frames. Held-out example t10 says
the hero is striking while the hero raises a shield in every frame, and its confidently wrong
stored answer is accepted by the gate, which shows that a confidence cutoff cannot catch every
error, and that a state record which agrees with the overlay proves nothing about the screen.
The baseline is the state-only check: its verdict comes from the claim and the recorded state
alone, with no judgment of any frame's content, so it can never find a stale or unsupported
claim. It still runs the same preflight as the main rule, which validates the records and times
and opens each frame file to compare image sizes, so it defers (`uncertain`) on invalid input
such as a malformed record, bad times, an unreadable or missing frame file or frames of different
sizes, even when the state agrees with the claim. On the valid fixtures it gives a verdict for
every claim; that is a result of these inputs, not a guarantee. The agent state record is not a
video frame: a record made at the last frame's time, or any time up to three seconds before it,
is valid, and a later one is rejected.

## Run it offline

From the repository root, install the development and notebook dependencies with
`pip install -e ".[dev,ml]"`. Then check the committed fixtures, run the tests and execute the
notebook:

```bash
python -m jev_cookbook.fixtures validate recipes/95-ai-livestream-overlay-verification
pytest recipes/95-ai-livestream-overlay-verification/tests
python tools/execute_notebook.py recipes/95-ai-livestream-overlay-verification
```

The executor runs offline, with no key and no network. The committed outputs come from that
offline run, and `tools/check_notebook_fresh.py` compares them with a fresh one. To reproduce
the committed outputs exactly, use Python 3.14 and add `-c .github/constraints-notebooks.txt`
to the install.

Image paths read from the fixtures must stay inside this recipe folder for requests and
display; absolute paths, and `..` segments or symlinks that resolve outside the folder, are
rejected.

The generator draws every PNG with Pillow; `assets-manifest.json` names its exact drawing
parameters, byte hash, CC0 licence and attestations, and describes what each frame shows. The
game is invented and unbranded, drawn by this recipe's code: there are no captures of a real
game, stream, overlay, person, brand, external artwork or model-generated image. The
[gold labels](../../docs/glossary.md#gold-label) are derived from the drawing parameters and
the two records by `gold_for` in `build_fixtures.py`. Some stored synthetic responses for the validation and test claims are
deliberately wrong, so the confidence-gated rule can accept an error. Each example has its own
match number, so splits have distinct decoded pixels, but they share the same invented screen
and layout.

### Regenerating the fixtures

The committed fixtures already match the generator, so a normal run does not need this step.
After changing `build_fixtures.py`, regenerate them with:

```bash
python recipes/95-ai-livestream-overlay-verification/build_fixtures.py --preserve-all-on-refusal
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
newly encoded bytes wherever they differ from the committed file, and the replay keys change with
them.

## Switch to live

<!-- request-budget:begin -->
In live mode this notebook makes exactly **21** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=21` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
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
(experimental images). A missing or malformed claim or agent state, reversed or duplicate
timestamps, or an agent state recorded after the last frame or too long before it stops before
inference; a claim the recorded state contradicts is decided by Python and never sent; each
remaining claim is decided once (cached). Logical calls and HTTP retry attempts have different
limits. No live answers were recorded for this recipe, and unrecorded exploration yields no
reportable held-out result. See [the live contract](../../docs/live.md).

## Image copies per request

Each request carries the sampled frames of one claim, two or three of them, so two or three
image copies. Two copies count as one distinct image only when the whole drawn frame is
byte-identical, which happens here when nothing in the gameplay changed between two sampled
frames. Over all 21 requests (20 scored claims the recorded state agrees with, and the sampling
demo) that is 47 image copies and 37 distinct images summed over the requests, the `images` and
`distinct_images` totals declared in `request_budget.json` and printed by the audit line at the
end of the notebook. The four claims the state contradicts send no image.

## What was and was not measured

- **Mode:** synthetic. Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded run names the
  model the API returned and the date or dates the answers were captured.
- **N:** 12 `validation` and 12 `test` claims are scored (25 in the fixtures; the sampling
  `demo` is not scored).

Figures are synthetic pipeline checks: 12 validation claims select and freeze the gate; 12 test
claims evaluate the frozen rule once; one sampling demo remains unscored. Raw outcome
[accuracy](../../docs/glossary.md#accuracy) is the fraction of all claims classified correctly
before the gate, including `indeterminate` gold and claims the state check decides.
[Coverage](../../docs/glossary.md#coverage) is the fraction of all claims that get a verdict
without a person deciding. This includes claims flagged for contradicting the recorded state.
[Risk](../../docs/glossary.md#risk) is the fraction of those verdicts that are wrong.
A hidden area, an exactly undecided statement or a certainty below the cutoff sends the claim
to review. If validation yields no usable cutoff, only the state check can issue a verdict. Reviews and
flags retain the claim, the agent state, source paths/timestamps, sampled evidence, the typed
answers and the actual reason. Kept and flagged claims exist only in an in-memory `ActionLog`,
with `executed=False`. The notebook also measures, for each statement, how many outcomes the
gate changes on each side of one half, as
[the evaluation guide](../../docs/evaluation.md#noul-three-path-pattern) asks for a gated
`Noul`.

Gold labels use `{"transition": "stale"}` objects, the
shared multiframe label format. This classification task makes no event-time estimate, so gold
omits `seconds`. Gold names are resolved outcomes, as the shared label format requires: a claim
whose area is covered in the last frame has gold `indeterminate`, and the right outcome for it
is `uncertain`. All-claim classification/review figures retain those examples; the shared
transition metric counts `uncertain` as a review outcome, so it reports the subset without them
and prints the excluded `indeterminate` denominator. Both the state check with the `Noul`
composition and the state-only baseline remain beside held-out metrics. Sampling, chronological
order, uncertain policy and denominators accompany the figures. The validation accepted
accuracy at its perfect target is forced by that selection objective; the stored, confidently
wrong pose answer (t10) shows that held-out risk can be nonzero.

No exact moment of change, unsampled intermediate frame, real game, real stream, real overlay,
real agent, latency, cost or model quality is measured.

## Pull request rules

This recipe's pull request changes only `recipes/95-ai-livestream-overlay-verification/`. The
root `README.md` is generated; per the generated-README exception in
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
[image-grounded bug report verification](../93-image-grounded-bug-report-verification/).
