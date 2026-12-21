# Long-context versus focused-context evaluation

**Recipe 98** · Level 5 (Expert) · Decision type: `Choice` + `Noul` + `Score` + `Box`

Compare judgments using contexts up to the opt-in 262k-token limit with retrieval and staged decisions across all four decision types on identical labeled tasks, with frozen policies, held-out evaluation, and measured resource use.

## What it teaches

Each labelled task is one long, invented maintenance record and one drawn control-panel image. The notebook asks the same four decisions three ways: with the whole record in the request, with a few paragraphs a Python keyword score picks, and with the summary and headings first and then the one section the first answer names. Jev answers why the component failed (`Choice`), whether it was isolated before work (`Noul`), how much production it cost (`Score`) and where its tag is on the panel (`Box`, behind a `Noul` presence check).

Python owns everything else: building the record from its fields, the retrieval, the staging, a frozen [confidence gate](../../docs/glossary.md#confidence-gate) per arm and decision chosen on `validation`, a single report on `test` with every denominator, and the count of what each arm sent in characters, UTF-8 bytes and image bytes (never tokens). The notebook sends the `validation` requests and freezes the gates before it reads the `test` labels or sends a `test` request. The three arms ask one pinned model, `jev-1.14.0`, so this compares ways of building the context, not models. The notebook shows the cookbook's model-comparison check refusing its rows, which in this synthetic run it does because the rows are synthetic and have no returned model. Recorded rows from three arms on one model would be refused for sharing that model.

The notebook runs that whole comparison in two lanes over the same labelled tasks. The `main` lane is live-capable and replays the committed answers offline. The `saved` lane is replay-only and reads its own snapshot, `fixtures/responses-saved.json`, which `build_fixtures.py` writes from the same synthetic answer definitions. In the committed run both lanes therefore hold identical answers and their figures agree by construction. That equality is forced, it is not a finding, and it says nothing about the real quality of any method. Each lane keeps its own source label and request count, the notebook shows the denominators of both, and it draws no comparison between the lanes.

The full arm sends the whole record on purpose, up to about 400,000 characters, including everything unrelated to the decision. That is this recipe's exception to the rule that a state holds only what the decision needs, because the whole record is the thing being compared.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/98-long-context-versus-focused-context-evaluation
python tools/execute_notebook.py recipes/98-long-context-versus-focused-context-evaluation
pytest recipes/98-long-context-versus-focused-context-evaluation
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/` and reading the images in `assets/`. `build_fixtures.py` draws those images and writes `assets-manifest.json`, which records where each came from, its licence and what it is attested not to be ([docs/fixtures.md](../../docs/fixtures.md#image-provenance-manifest)); [docs/vision.md](../../docs/vision.md) covers loading images and Box answers.

`build_fixtures.py` writes both responses files from the same definitions. It refuses to overwrite either one that holds a recorded response or whose provenance cannot be checked, and `--overwrite-assets` is refused the same way before anything is written. Only `--force` replaces a held file, and it replaces both.

The records are not stored: `helpers.build_record` regenerates each one from the seed, size and layout in `fixtures/inputs.jsonl`, so a replay key covers the whole text without the fixtures holding it. The 17 panels were drawn under the notebook constraints pin; their PNG bytes are part of the replay key of each request that carries them ([docs/synthetic-images.md](../../docs/synthetic-images.md#byte-stability-and-regeneration)).

Reproducing the committed notebook outputs byte for byte needs the exact stack CI installs for the
`Notebook (<recipe>)` job: `pip install -e ".[ml]" -c .github/constraints-notebooks.txt` (Python
3.14; `nbclient` and `ipykernel` are core dependencies, so this alone is enough to execute the
notebook — the `dev` extra above adds `ruff` and `pytest`, which that job does not run; see
[docs/recipe-template.md](../../docs/recipe-template.md) step 6).

## Switch to live

Live calls are opt-in and change nothing but the backend. Install the SDK
(`pip install -e ".[live]"`) and set `TYPESAFE_API_KEY` and `JEV_COOKBOOK_LIVE=1`. The notebook
pins `jev-1.14.0` itself and wraps its one `get_backend(...)` in `AuditedBackend(..., label="main")`.
Only that `main` lane goes live. The `saved` lane always replays `fixtures/responses-saved.json`
through a replay-only wrapper. `tools/execute_notebook.py` removes the live variables on purpose
and always runs offline.

That one live backend sends the opt-in long-context header and the images header on every request of
every arm, the short retrieved and staged requests included, so the arms differ in what they send
and not in how it is sent.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **64** requests, each decided once when every live answer matches the committed one, and up to **68** when a live answer sends it down a longer path. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=68` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more. Declared replay-only lanes (`saved` 64) count logical replay calls separately; they make no live requests and add nothing to the live total or cap. Their source labels describe saved answers, not new inference.
<!-- request-budget:end -->

To record, run `capture.py --output <a new folder>` with the same variables. It copies this recipe
to that folder without the synthetic `responses.json` and keeps `responses-saved.json` byte for
byte. It records the `main` lane there with retries off and the cap taken from
`request_budget.json`, and it records the staged arm's second requests from its recorded first
answers. It then rewrites the copy's input rows. When every task took the saved path, the rows list
the recorded keys and nothing else changes. When any task took another path, every row of the copy
declares `replay_lanes`, with the recorded keys for `responses.json` and the original keys for
`responses-saved.json`, so the saved lane keeps its own inventory, labels and answers. A recorded
total that differs from the declared one is written into the copy's `request_budget.json` for the
`main` lane and its paragraph is rendered again, and a total above the declared bound is refused.
The recorder's ledger beside it holds the input tokens each response reported. Capture adds no
request beyond the cap, and the `saved` lane never makes one.

## What was and was not measured

- **Mode:** synthetic in both lanes (offline replay of hand-written answers about invented records and drawn images). The `saved` lane reads a synthetic snapshot in every run. Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 16 scored tasks, 8 in `validation` and 8 in `test`, plus one unscored demo task. Every arm answers all of them in each lane.

Both lanes exercise all 17 examples, including the demo task, while the metrics cover the 16 scored
tasks. Every example sends three requests, the full request, the retrieved request and the staged
first request. The committed answers name a section for 13 of the 17, so those 13 send a fourth
request, and the staged follow-up is skipped only for `v02`, `v07`, `t02` and `t07`, whose entry
sits in the summary. Each lane's request inventory is therefore the same 64 keys in the committed
run, and a recorded answer that sends a task down a longer or shorter path changes the `main`
lane's count and not the `saved` lane's.

The offline run replays synthetic answers written for this recipe, so its numbers check that the
pipeline works and say nothing about how Jev handles long or short contexts. The answers were
written to be unsure where the arm's deciding request did not hold the entry, and confident where
it did, apart from 13 authored overrides in `build_fixtures.py`. An override applies only when the
arm's deciding request held the entry, and in the committed set every one of them does. They are
not shared out evenly. The full arm has 5 (2 in `validation`, 3 in `test`), the retrieved arm 4
(2 and 2) and the staged arm 4 (2 and 2), and their kinds differ by arm. The full arm has one
severity slip, one isolation slip, two unsure answers and one misplaced rectangle. The retrieved
arm has one cause slip, one unsure answer, one misplaced rectangle and one unsure rectangle. The
staged arm has one slip each in cause, isolation and severity and one unsure rectangle. So the
arms are not matched by construction, and no figure here ranks them.

For `cause` and `isolated` the notebook prints [coverage](../../docs/glossary.md#coverage) beside the [risk](../../docs/glossary.md#risk) on the answered tasks,
both from what the Python rule actually answered. Risk is one minus [accuracy](../../docs/glossary.md#accuracy) on the answered
tasks, so a single task moves it by one over the answered count printed beside it, and coverage is
the share of all 8 tasks that were answered. When an arm answers nothing, accuracy and risk are
printed as undefined. Each lane prints its own figures with its own denominators, and a figure
that draws on a synthetic lane carries the pipeline-check label even when another lane is recorded.

The records are invented and far more regular than real logs, retrieval is one keyword score and
staging is one choice of section. Characters and UTF-8 bytes are counted locally and are not
tokens; tokens, latency and cost are not measured here, and the notebook prints no price.

## Pull request rules

This recipe's pull request changes only `recipes/98-long-context-versus-focused-context-evaluation/`. The root `README.md` is generated; per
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
- S07: [TypeSafe AI: Model jaggedness](https://docs.typesafe.ai/model-jaggedness)
- S09: [TypeSafe AI: Images](https://docs.typesafe.ai/images)
- S10: [TypeSafe AI: Box](https://docs.typesafe.ai/primitives/box)
- S11: [TypeSafe AI: Models and long context](https://docs.typesafe.ai/models)
- S12: [TypeSafe AI: Jev 1.14 release](https://typesafe.ai/blog/jev-1-14)
