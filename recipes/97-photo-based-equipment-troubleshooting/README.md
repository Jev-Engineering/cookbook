# Photo-based equipment troubleshooting

**Recipe 97** · Level 4 (Advanced) · Decision type: `Choice`

Combine a photographed symptom, equipment model information, and a long troubleshooting manual to select candidate diagnostic checks from a supplied catalog for simulated [review](../../docs/glossary.md#review).

## What it teaches

How to pick one diagnostic check from a catalogue that Python supplies, using a photograph of the symptom, the equipment's model and a long service library together. Jev answers one `Choice` per work order: which catalogue check the library prescribes for what the control-panel photograph shows on that model, or `no_listed_check` when the library gives none. Python owns everything else: it generates the library from a seed, reads the unit's model from its equipment register, checks that the photograph is of the right unit and was taken on or after the day the fault was reported (a same-day photograph passes; only an earlier date goes to review), gates each answer on a confidence threshold chosen on `validation`, copies the catalogue unchanged into every outcome, and records a confident catalogue check as a simulated scheduled check, a confident `no_listed_check` as a simulated referral to a service engineer (a different action, not a scheduled check) and anything else as a simulated review item, with what the selection was checked against. An unknown unit, missing photograph path or missing library parameters prevent Python from building a request. A missing capture date can still allow a request, but the metadata check sends the order to review regardless of the answer.

The gate is chosen on `validation` to reach 95% [accuracy](../../docs/glossary.md#accuracy) among the selections that clear it. Accuracy is the fraction of those selections that match the prescribed check or fallback. On a set this small that target is strict: with fewer than 20 selections clearing, 95% rounds up to all of them, so a threshold that reaches it leaves no wrong selection on `validation`, and if no threshold does, every order goes to review and the rates among cleared selections are undefined (denominator 0). `no_listed_check` goes through the same gate as every check; the recipe claims no exemption for it.

Each library is generated to a target of 40,000, 80,000, 120,000 or 160,000 characters. Whole sections are appended until the text reaches its target, so a target is a generation size and not an exact length, and each library is slightly longer. The size of every request is counted in characters and UTF-8 bytes, never in tokens. The backend sets `long_context=True`, which sends the experimental long-context header in a live run only ([S11](https://docs.typesafe.ai/models)). The fixtures cover a symptom no catalogue check applies to, a symptom whose check depends on a service bulletin about halfway through a library generated to a 160,000-character target, and the amber lamp, whose check differs between the two models' sections of the library.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/97-photo-based-equipment-troubleshooting
python tools/execute_notebook.py recipes/97-photo-based-equipment-troubleshooting
pytest recipes/97-photo-based-equipment-troubleshooting
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images.

The images were drawn under the notebook constraints pin (the install in the paragraph below). The PNG bytes are part of the replay key of each request that carries a picture, so after a change to the drawing run `python build_fixtures.py --overwrite-assets` under that pin ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY` and `JEV_COOKBOOK_LIVE=1`.
The setup cell passes `model="jev-1.14.0"` directly, which takes precedence over
`JEV_COOKBOOK_LIVE_MODEL`. Open `notebook.ipynb` from this folder in Jupyter (installed
separately), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). `tools/execute_notebook.py` removes those variables on purpose
and always runs offline.

The notebook passes `images=True`, so image assets are sent with the experimental images header; that needs no setting of its own.

The notebook also passes `long_context=True`, so every request carries the experimental long-context header.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **25** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=25` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 12 `validation` work orders and 12 `test` work orders, one question each; one demo work order is not scored.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook. Token, latency and cost totals are reported as not measured:
a recorded run could supply token totals from the recorded usage, with the returned model, the
capture date and N, but this recipe keeps no capture ledger or price list, so latency and cost stay
unmeasured, and an unrecorded live run reports no totals.

In the synthetic test split, [coverage](../../docs/glossary.md#coverage) is the share of
all work orders the rule answers. Both scheduled checks and completed referrals count.
[Risk](../../docs/glossary.md#risk) is the share of those answers that disagree with the
prescribed option. A pending review counts only in the denominator for coverage. If every
order goes to review, risk is undefined.

Every one of the 25 requests carries one image once. The notebook lists the image copies and bytes
of each request by ID, the demo included, from the shared image request profile, beside the
request count.

The offline run replays synthetic answers written for this recipe, about images drawn for it, so its numbers check that the pipeline works. Request sizes are characters and UTF-8 bytes, which are not tokens; tokens, latency and cost are not measured, and a character count or an offline run does not show a long-context inference. No run here compares long context with the default limit. The set is one control-panel layout, two models, six symptoms and generated libraries of one invented family; it does not cover real photographs, real manuals or adversarial text.

## Pull request rules

This recipe's pull request changes only `recipes/97-photo-based-equipment-troubleshooting/`. The root `README.md` is generated; per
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
