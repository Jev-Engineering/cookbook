# Video highlight candidate detection

**Recipe 92** · Level 3 (Intermediate) · Decision type: `Score`

A highlight finder built from short clips of still frames. Python cuts each clip into
two-second windows, samples three frames in each, and asks Jev two independent `Score`
questions per window: how strong a visible reaction is and how strong a scene change is. Python
combines the scores, chooses a validation [confidence gate](../../docs/glossary.md#confidence-gate),
maps accepted candidate windows to spans of seconds, and sends unsure windows to
[review](../../docs/glossary.md#review). Nothing is cut or published.

## What it teaches

The pattern: Python owns everything about time. It decodes the frames, checks that their
timestamps run forward, builds the windows, samples inside each one and states each window's
seconds. Jev scores each highlight signal on its own four-level rubric over the sampled frames.
Python takes the stronger expected score as the window's strength and the weaker confidence as
its certainty. It merges touching or overlapping candidate windows into a single span. The
sampled frames determine the start and end times.

The sampling demo shows a figure that raises its arms only between sampled frames, so the
samples honestly show no highlight. Held-out test example t09 cuts to a new setting in a single
sampled frame and back, a cut no validation clip has, and t08 raises one arm only, the same posture as
validation clip v05; the stored answers miss t09 and accept t08 (v05's stored answer is right,
t08's is authored to be confidently wrong), so the gate can be seen letting errors through. A
pixel baseline flags a window when two adjacent sampled frames differ by more than a cutoff. At
the cutoff frozen on validation, 0.04, the brightness flash in t04 fools it in both windows, but
the camera pan in t10 stays under the cutoff and is correct; a figure raising its arms barely
changes the pixels, so the baseline flags neither of the raise clips t02 and t06.

## Run it offline

From the repository root, install the development and notebook dependencies with
`pip install -e ".[dev,ml]"`. Then check the committed fixtures, run the tests and execute the
notebook:

```bash
python -m jev_cookbook.fixtures validate recipes/92-video-highlight-candidate-detection
pytest recipes/92-video-highlight-candidate-detection/tests
python tools/execute_notebook.py recipes/92-video-highlight-candidate-detection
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
families and layouts.

### Regenerating the fixtures

The committed fixtures already match the generator, so a normal run does not need this step.
After changing `build_fixtures.py`, regenerate them with:

```bash
python recipes/92-video-highlight-candidate-detection/build_fixtures.py --preserve-all-on-refusal
```

`--preserve-all-on-refusal` checks responses and images before any write. It rejects recorded,
malformed or unknown responses unless `--force` explicitly accepts replacement. Changed pixels
need `--overwrite-assets`, and combining that with protected response evidence needs
`--force`, so an image change cannot silently orphan it.

Byte retention depends on the PNG encoder. Under another Pillow or zlib, a picture with the same
pixels as the committed file keeps the committed bytes. Those retained PNGs are not rewritten, and
the manifest hash describes the bytes kept, so replay keys stay valid. Under the pinned encoder
([`docs/synthetic-images.md`](../../docs/synthetic-images.md)) any byte difference is refused by
default, and so are changed pixels. `--overwrite-assets` is the explicit regeneration. It writes the
newly encoded bytes, and the replay keys change with them.

## Switch to live


The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **42** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=42` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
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

Each window is decided once (cached), with both questions in one request. Reversed or duplicate
timestamps stop before inference. Logical calls and HTTP retry attempts have different limits.
No live answers were recorded for this recipe, and unrecorded exploration yields no reportable
held-out result. See [the live contract](../../docs/live.md).

## Image copies per request

Each request carries the three sampled frames of one window, so three image copies. Two copies
count as one distinct image only when the whole drawn frame is byte-identical, such as a quiet
window where nothing moves. Over all 42 requests (two windows for each of 20 scored clips and
the sampling demo) that is 126 image copies and 74 distinct images summed over the requests, the
`images` and `distinct_images` totals declared in `request_budget.json` and printed by the
audit line at the end of the notebook.

## What was and was not measured

- **Mode:** synthetic. Not measured live.
- **Model, capture date:** not applicable; no answer came from a model. A recorded run names the
  model the API returned and the date or dates the answers were captured.
- **N:** 10 `validation` and 10 `test` clips are scored, 20 windows in each split (21 clips in
  the fixtures; the sampling `demo` is not scored).

Figures are synthetic pipeline checks: the validation windows select and freeze the gate and
baseline; the test clips evaluate the frozen rules once. Per-signal exact agreement and mean
absolute error use windows with a determinate gold level. [Coverage](../../docs/glossary.md#coverage)
is the fraction of all scored windows that Python accepts without review. Windows with
indeterminate gold stay in that denominator, whether or not they are accepted.
The [risk](../../docs/glossary.md#risk) is the fraction of accepted windows that are wrong. Both use
actual Python outcomes: a window with a missing or invalid answer, or with its weaker confidence
below the inclusive gate, goes to review. If no cutoff meets the validation target, the
Score policy sends every window to review and proposes no spans. The request count stays
the same. With no accepted windows, coverage is zero and accepted [accuracy](../../docs/glossary.md#accuracy) and risk are
undefined. Demo records stay separate from the test log and review queue.
Reviews keep the sampled frames, the typed answers and the actual reason. Proposed spans exist
only in an in-memory `ActionLog`, with `executed=False`.

[Gold labels](../../docs/glossary.md#gold-label) hold, for each clip, a level per signal for each
window and an `event` in the shared transition format: `{"transition": "highlight", "seconds":
1.5}` with the onset in elapsed seconds, `{"transition": "no_highlight"}`, or
`{"transition": "indeterminate"}` when the only possible signal is hidden. A window whose figure
is hidden has gold `indeterminate` and counts as wrong whenever it is accepted. The clip metric
scores labels only, because a `Score` answer carries no time; it counts `uncertain` as a review
outcome and reports the subset without `indeterminate` gold, printing the excluded N. Python
separately checks whether a proposed span contains the gold onset, for the Score policy and for
the pixel baseline alike (the baseline's candidate windows are mapped to spans the same way).
The test denominators are printed: 20 windows, of which 8 are gold candidates, 11 none and 1
`indeterminate`; 10 clips, of which 6 are gold highlights, 4 `no_highlight` and 0
`indeterminate`. Of the 6 gold-highlight clips, the Score policy proposes a span in 5 and all 5
contain the onset (t09 gets none); the baseline proposes a span in 4 and 3 contain the onset
(t03, t05, t09), while its span for t07 is 2 to 4 seconds against an onset at 0.5. One of the 4
`no_highlight` clips gets a span from each system (t08 from the Score policy, t04 from the
baseline). Each is a synthetic pipeline check. A `Score` answer whose levels are not exactly the
four rubric levels, missing or extra, goes to review instead of being read against a different
rubric. The validation accepted
[accuracy](../../docs/glossary.md#accuracy) at its perfect target is forced by that selection
objective; the stored, confidently wrong answers on t08 and t09 show that held-out risk can be
nonzero.

No exact onset time, highlight duration, event between sampled frames, editorial value,
real-footage reliability, latency, cost or model quality is measured.

## Pull request rules

This recipe's pull request changes only `recipes/92-video-highlight-candidate-detection/`. The root `README.md`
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

Continue with [response clarity scoring](../03-response-clarity-scoring/) and
[incident priority composition](../24-incident-priority-composition/).
