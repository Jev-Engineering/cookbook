# Photo-based equipment troubleshooting

**Recipe 97** · Level 4 (Advanced) · Decision type: `Choice`

Combine a photographed symptom, equipment model information, and a long troubleshooting manual to select candidate diagnostic checks from a supplied catalog for simulated [review](../../docs/glossary.md#review).

## What it teaches

How to pick one diagnostic check from a catalogue that Python supplies, using a photograph of the symptom, the equipment's model and a long service library together. Jev answers one `Choice` per work order: which catalogue check the library prescribes for what the control-panel photograph shows on that model, or `no_listed_check` when the library gives none. Python owns everything else: it generates the library from a seed, reads the unit's model from its equipment register, checks that the photograph is of the right unit and was taken after the fault was reported, gates each answer on a confidence threshold chosen on `validation`, copies the catalogue unchanged into every outcome, and records a confident selection as a simulated scheduled check and anything else as a simulated review item, with what the selection was checked against.

The libraries are generated at 40,000 to 160,000 characters, and the size of every request is counted in characters and UTF-8 bytes, never in tokens. The backend sets `long_context=True`, which sends the experimental long-context header in a live run only ([S11](https://docs.typesafe.ai/models)). The fixtures cover a symptom no catalogue check applies to, a symptom whose check depends on a service bulletin halfway through a 160,000-character library, and the amber lamp, whose check differs between the two models' sections of the library.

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
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY`, `JEV_COOKBOOK_LIVE=1` and
`JEV_COOKBOOK_LIVE_MODEL`; then open `notebook.ipynb` from this folder in Jupyter (not a dependency
of this repository), or record answers with the recorder described in
[docs/live.md](../../docs/live.md). `tools/execute_notebook.py` removes those variables on purpose
and always runs offline.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **25** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=25` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers about drawn images). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 12 `validation` work orders and 12 `test` work orders, one question each; one demo work order is not scored.

A recorded recipe states the model version the API returned, the capture date and N for every number
it reports, here and in the notebook.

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
