# Multi-agent task assignment

**Recipe 49** · Level 4 (Advanced) · Decision type: `Score`

Score each agent's suitability for a subtask so a deterministic scheduler can assign work under capability, dependency, and budget constraints.

## What it teaches

Jev answers one narrow question, asked once per (agent, subtask) pair: how suitable is this agent for this subtask, given only the agent's plain-text track record and what the subtask needs? Python owns everything that decides who actually gets the work: which agents hold the required skill (capability), which subtasks must finish before another can start (dependency), and how much budget each agent has left. A deterministic scheduler combines a pair's score with those three constraints and a frozen [confidence gate](../../docs/glossary.md#confidence-gate); a property test proves the three constraints hold for any scores Jev could have returned, by removing each one's enforcement in turn and showing the invariant it protects breaks.

## Run it offline

From the repository root, in an environment with `pip install -e ".[dev,ml]"` (the `ml` extra adds
scikit-learn, which the `Tests` jobs install and a recipe's `helpers.py` may use):

```bash
python -m jev_cookbook.fixtures validate recipes/49-multi-agent-task-assignment
python tools/execute_notebook.py recipes/49-multi-agent-task-assignment
pytest recipes/49-multi-agent-task-assignment
```

The notebook runs from this folder with no network and no API key, replaying `fixtures/`.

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
and always runs offline. Never put a key in a notebook or a fixture.

The notebook asks Jev about each `validation` or `test` (agent, subtask) pair and each
`d2-cache-migration` demo pair, and caches every answer by example id. The `demo` rows are
illustration only and never scored.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **76** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=76` or higher before running it live (the default cap is 25): the cap is inclusive and every attempt counts against it, retries included, so a lower cap stops the run partway through with `BudgetExceeded` and a run that retries needs more.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic (offline replay of hand-written answers). Not measured live.
- **Model, capture date:** not applicable while every answer is synthetic.
- **N:** 36 validation and 36 test (agent, subtask) pairs are scored (72 total). The 2
  `d1-security-review` demo pairs illustrate a subtask for which no agent holds the required
  skill, and the 4 `d2-cache-migration` demo pairs show the confidence gate sending a subtask to
  [review](../../docs/glossary.md#review); no demo pair is scored. The task-level
  "assignment quality against gold" figures in the notebook are over a different, smaller
  count: 6 validation subtasks and 6 test subtasks (one unit per subtask, not per pair).

The offline run replays synthetic answers written for this recipe, including one pair whose
stored answer is deliberately adversarial (a confident, high score for an agent who holds none
of the required skill), so its numbers check that the scheduler, the evaluation and the
constraint test behave as designed. They say nothing about how Jev performs, how fast it is, or
what it costs.

## Does the confidence gate change a scored decision?

In the notebook's two scored scenarios, wherever a subtask has an eligible agent, the best
eligible agent already clears the selected threshold. The primary gate therefore defers no
scored subtask for low confidence. One validation subtask has no eligible agent and is deferred
with the reason `no eligible agent`, which comes from agent eligibility. The test scenario has
no deferral. A separate offline script asks whether a gate chosen without seeing a subtask
would defer it. On this synthetic replay the overall effect is eight fewer gold-correct
assignments (85 with the gate against 93 with the check off), despite a separate +7 from
indirect changes.

```bash
python recipes/49-multi-agent-task-assignment/gate_study.py
```

The script replays stored answers offline and never reads the environment's live setting. For
every nonempty proper subset of the six validation subtasks (62 folds in all, with 1 to 5
subtasks held out) it does the following.

1. Withholds the held-out subtasks' pairs and picks a threshold from the remaining training
   pairs with `select_confidence_threshold` and `min_coverage=0.9`. That selection compares
   each training pair's most probable rubric level (from `score_level`) with its
   [gold label](../../docs/glossary.md#gold-label), the stored correct suitability level for
   that pair. This differs from the numerical `.score` the scheduler uses to rank candidates.
2. Runs the real scheduler in `helpers.py` over the whole six-subtask dependency graph with a
   fresh budget, once with that threshold and once with the confidence check switched off.
3. Scores the held-out subtasks after scheduling. A subtask is gold-correct when it is assigned
   the capable agent with the highest gold label, and the lowest agent id breaks a tie.

Each fold therefore uses its training pairs' labels for selection. The held-out pairs' labels in
that fold only score the decisions afterwards. The primary gate uses all 36 validation labels.
The shared `load_labels` helper parses the whole labels file, test labels included. Neither
selection nor scoring in this script looks up a test label. The scheduler ranks candidates by
score and compares the winner's confidence with the threshold, and it is given no gold labels.
The separate primary check schedules the stored test answers without consulting gold labels.

The run with the check off is a control that assigns whenever an agent is eligible. The script
prints every fold and then totals, separating direct reviews (reason `confidence below the
threshold`) from other changes. It also lists the reasons for every held-out review, shows
examples, and runs the primary threshold on both scored scenarios.

Observed result over 186 held-out decisions in 62 folds, as a synthetic replay pipeline check
with overlapping folds selected as stated above.

- The gate made 16 low-confidence reviews. 15 of them replaced a gold-correct assignment, 0
  replaced an incorrect one and 1 was already in review under the control, which had no
  eligible agent for it. The held-out reviews were 16 `confidence below the threshold` and 24
  `no eligible agent`, with none for a dependency.
- Other changes were 13, made up of 7 different agents and 6 newly assigned instead of review,
  with a net gold-correct change of +7.
- Gate 146 assigned and 85 gold-correct. Control 155 assigned and 93 gold-correct.

Read these counts with care.

- Every answer is synthetic, so the counts check the pipeline and say nothing about a model.
- Each subtask is held out in many folds, so the counts overlap and are not independent trials.
  They cannot show that the primary gate, chosen on all validation pairs, rejected anything on
  the original scored run. The primary lines report that directly from the scheduler.
- The test split, the stored answers, the primary threshold and the request budget are unchanged.

`tests/test_gate_study.py` re-derives every fold independently, pins the counts above to that
derivation and checks that held-out labels cannot change a threshold or a decision. It also
guards the labels mapping so that any lookup outside validation fails.

## Pull request rules

This recipe's pull request changes only `recipes/49-multi-agent-task-assignment/`. The root `README.md` is generated; per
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
- S04: [TypeSafe AI: How to build with TypeSafe](https://docs.typesafe.ai/concepts/how-to-build-with-system-one)
- S06: [TypeSafe AI: Cookbooks](https://docs.typesafe.ai/cookbooks)
