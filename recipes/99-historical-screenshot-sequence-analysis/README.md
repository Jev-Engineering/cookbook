# Historical screenshot sequence analysis

**Recipe 99** · Level 4 (Advanced) · Decision type: `Noul`

Check candidate state transitions against a long sequence of screenshots and textual test logs so Python can identify the earliest supported visible transition associated with a defect.

## What it teaches

How to find where a reported defect first became visible in a recorded interface test run. The run left twelve explicitly timestamped screenshots and a long test log. Python reads every screen change the app logged, takes the two screenshots that bracket each one, and asks Jev two independent `Noul` propositions per candidate in one request: the two screenshots show that change, and a note in the log ties the change to the ticket's problem. Python owns everything else: the timestamps and their order, the bracketing, a certainty gate chosen on `validation`, the earliest supported transition (with `jev_cookbook.frames.earliest_transition`, so an undetermined earlier candidate is a [review](../../docs/glossary.md#review), never skipped), and what each candidate was checked against beside a simulated finding or review item.

The rule, `helpers.locate`, stops early in a fixed order. It first checks the threshold. A threshold outside 0 to 1 raises `ValueError` for ordinary inputs, and so does a string, `None`, `nan` or infinity. The rule needs a finite `int` or `float` from 0 to 1 and refuses a boolean explicitly, since `bool` is a subclass of `int`. The values 0 and 1 themselves are accepted. It then returns a review with no flags for a run Python cannot bracket or for an answer that is missing or invalid, and only after that are the flags built. A confident no rules a candidate out even against a probability of exactly one half. The first candidate not ruled out decides, so an undetermined one is a review, and only a run in which every candidate is ruled out is `no_supported_transition`.

`helpers.locate` itself writes nothing. In the notebook's normal replay, the backend raises a `FixtureError` for a stored result that leaves an expected question unanswered or answers one with the wrong type, before it returns anything.

If code calls the helpers directly with a result it supplies, and that typed result lacks an expected answer or holds one of the wrong type, `helpers.locate` returns the early review. Here the code builds the result itself, as a test can, and the backend is not involved. For an otherwise prepared run, `helpers.dispatch` still submits the early review to the simulated `ReviewQueue`, with an empty flags map.

A normal `NoulAnswer` rejects a probability outside 0 to 1 at construction, so a typed result cannot hold one. A direct test can exercise that check alone with a separate malformed answer mapping passed straight to `helpers.locate`, which returns the early review. In that test `helpers.dispatch` receives the valid result, so the record holds that result and its probabilities, and the malformed mapping appears in no record.

Each record in the simulated `ActionLog` or `ReviewQueue` keeps the full serialized result as supplied, with a payload beside it. The payload holds the ticket, the outcome, the flags that were computed, what each candidate was checked against and `answers`, the probabilities of the expected answers that the result supplies. A question the result does not answer is absent from `answers` and from the serialized result. If an expected answer has the wrong type, `answers` is `None` and the serialized result still shows that answer. A review that reaches the flag step carries one flag per candidate, and an early review has an empty flags map.

If Python cannot plan the run, the normal request cannot be prepared, and `helpers.dispatch` can raise before it writes anything. It prepares the evidence for the payload before it touches either sink, so neither the queue nor the log gains an entry.

The logs are generated to target sizes from 24,000 to 118,000 characters, and the size of every request is counted in characters and UTF-8 bytes, never in tokens. The backend sets `long_context=True`, which sends the experimental long-context header in a live run only ([S11](https://docs.typesafe.ai/models)). The fixtures cover a screen that appeared late or never, a note written long after its change with other changes logged in between, a note about the same tap that describes another problem, and runs where two changes are both supported and only the earlier is the origin.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/99-historical-screenshot-sequence-analysis
python tools/execute_notebook.py recipes/99-historical-screenshot-sequence-analysis
pytest recipes/99-historical-screenshot-sequence-analysis
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading timestamped frames.

The images were drawn under the notebook constraints pin (the install in the paragraph below). The PNG bytes are part of the replay key of each request that carries a picture, so after a change to the drawing run `python build_fixtures.py --overwrite-assets` under that pin ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY` and `JEV_COOKBOOK_LIVE=1`; then open `notebook.ipynb` from this folder in Jupyter (not a dependency
of this repository), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). `tools/execute_notebook.py` removes those variables on purpose
and always runs offline.

The notebook pins `jev-1.14.0` itself, so `JEV_COOKBOOK_LIVE_MODEL` is not used here; an explicit model takes precedence over it.

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

The notebook also passes `long_context=True`, so every request carries the experimental long-context header.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **21** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=21` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 10 `validation` runs and 10 `test` runs, three candidates and six propositions each; one demo run is not scored.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

The offline run replays synthetic answers written for this recipe, about images drawn for it, so its numbers check that the pipeline works. Request sizes are characters and UTF-8 bytes, which are not tokens; tokens, latency and cost are not measured, and a character count or an offline run does not show a long-context inference. Six of each run's twelve screenshots are sent; the other six are never seen, so a change that happened between two unsent screenshots is not found. The set is one invented shop app, three kinds of defect and three logged changes per run; it does not cover real screenshots, real test logs or adversarial text.

## Pull request rules

This recipe's pull request changes only `recipes/99-historical-screenshot-sequence-analysis/`. The root `README.md` is generated; per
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
