# Semantic feature discovery

**Recipe 53** · Level 5 (Expert) · Decision type: `Noul` + `Score`

Select an externally supplied feature subset with a bounded validation search, freeze the
classifier, and compare it with recipe 35's feature set and a train-majority baseline.

## What it teaches

Each text supplies six independent Noul statements (the published recipe 35 feature set) and
one proposed procedural-detail Score with a verbal rubric. Definitions are fixture inputs;
the notebook proposes none. One request answers all questions. Python selects per-feature
[business thresholds](../../docs/glossary.md#business-threshold) and an uncertainty diagnostic on validation, then trains each Bernoulli
Naive Bayes candidate on train alone and scores a finite subset schedule on validation.
The diagnostic marks uncertain readings for [review](../../docs/glossary.md#review) as notes only: it queues
nothing and never changes a classifier bit.

The computation budget reserves a unit before each of six threshold selections, one pooled
diagnostic selection and nine classifier configurations, with each classifier reservation
covering both fitting and validation scoring. The recipe35 comparator reuses its scheduled
fit; no extra classifier is fitted outside this ledger. Failures spend their reservation;
exhaustion prevents the next evaluation. The notebook prints the seed, schedule, full frozen
configuration and ledger. Test input and label byte spans are inaccessible through the pipeline
loader before freeze and can be opened only once after release. This is an accidental-leakage
check, not a security boundary against arbitrary Python reading files. The shared replay
backend loads its response inventory upfront, but no test request is decided before freeze.
The immutable study records the Score cutoff and smoothing alongside Noul thresholds and
fitted probabilities; every later feature mapping uses that captured cutoff explicitly.
This budget counts selectors and candidate fit/score operations. Fixture loading, deterministic
vector extraction and train-majority counting are fixed preparation; backend decisions have
their separate audited request cap.

The fixture design explicitly admits every combination of the six propositions, including
praise with frustration. Both scored splits contain all combinations and both gold values for
every proposition. After freezing, the notebook identifies a real row for each Noul where
flipping only that tag changes the final selected-classifier prediction. Tests also show that
a dropped feature cannot supply such a witness.

## Run it offline

From the repository root after installing `.[dev,ml]`:

```bash
python -m jev_cookbook.fixtures validate recipes/53-semantic-feature-discovery
python tools/execute_notebook.py recipes/53-semantic-feature-discovery
python -m pytest recipes/53-semantic-feature-discovery/tests
```

The notebook runs from its folder without a key or network. Reproduce committable outputs
with Python 3.14 and the exact `.github/constraints-notebooks.txt` stack; see
[development](../../docs/development.md). `build_fixtures.py` regenerates synthetic data and
its span index; it replaces an existing response inventory only after proving it is valid
and entirely synthetic. Recorded, unreadable, malformed, duplicate-key or contradictory
evidence requires an explicit `--force`; input and label rows are regenerated separately.

## Switch to live

Install `.[live]` and use the opt-in settings in [live.md](../../docs/live.md). The backend
changes; questions, subset schedule and Python rules stay identical. Never store credentials
in fixtures or notebook cells. The offline executor always removes live settings.

This notebook does not pin a model, so `JEV_COOKBOOK_LIVE_MODEL` is required: set it to a versioned ID such as `jev-1.13.0`.

<!-- request-budget:begin -->
In live mode this notebook makes exactly **256** requests, each decided once. Set `JEV_COOKBOOK_LIVE_MAX_REQUESTS=256` or higher before running it live (the default cap is 25); retries count against it. [Choosing a cap](../../docs/live.md#choosing-a-cap) explains how to set it and what a deliberate early stop looks like.
<!-- request-budget:end -->

## What was and was not measured

- **Mode:** synthetic. Not measured live.
- **Model and capture date:** not applicable; no inference was recorded.
- **N:** the notebook prints train, validation and test sizes separately. Only test supplies
  the frozen comparison; validation metrics are selection steps.

These are factorial controls, not a realistic or independently sampled feedback dataset.
The authored target is a majority of seven semantic bits, with exceptional annotations in
scored splits. This makes the full feature universe useful by design. Deliberately wrong
Noul and Score readings give the pipeline real errors to detect. The comparison measures
this synthetic construction, not feature discovery on real labels or Jev's quality, latency
or cost. The majority baseline's figure is fixed by target balance and its train tie rule.
The notebook reports decision disagreements as well as aggregate [accuracy](../../docs/glossary.md#accuracy).

Train uses separately authored desktop-session comments and its own fixed response pools;
validation has different wording and readings. Test uses separately authored tablet-workspace comments and its own fixed detail,
probability, error and target-exception schedules. The mandatory Noul truth patterns recur
across scored splits; complete answer-and-gold observations and normalized text bodies do
not. Tests require zero complete-record multiset and normalized-body intersection for every
split pair, including partial-copy mutation controls. Repeated truth vectors are a finite
factorial design, not independent samples from a population. These preauthored synthetic controls are a harness check, not a
newly blinded model study.

To produce real sample results, a maintainer would deliberately record the same request
definitions with a pinned model on independently authored train/validation/test data, preserve
returned provenance and capture dates, freeze selection before opening test, and report only
that held-out sample with its N. No such result is claimed here.

## Related reading

TypeSafe's [autoresearch feature discovery](https://docs.typesafe.ai/cookbooks/autoresearch_feature_discovery)
cookbook (under S06) is the feature-discovery work this recipe follows. In that cookbook an LLM
proposes the questions. Here the candidate features are supplied in the fixtures: the notebook
proposes none, and nothing feeds misses back to a proposer. The recipe borrows only the
acceptance idea (a candidate stays only if it improves the classifier on validation) and a
journal of every tried configuration. It reports none of that cookbook's figures. The frozen
classifier is the learned-composition step in S04, section 7: question outputs become features
for a classical model.

- [35: Semantic feature extraction](../35-semantic-feature-extraction/)
- [38: Abstention and review queues](../38-abstention-and-review-queues/)

## Pull request rules

This recipe's pull request changes only `recipes/53-semantic-feature-discovery/`. The root
`README.md` is generated; per the generated-README exception in
[CONTRIBUTING.md](../../CONTRIBUTING.md#the-generated-readme-exception), a designated integration
worker regenerates it **inside this same pull request**, after this branch is handed over, by
updating against current `main` and running `tools/render_catalog.py`; it is never regenerated by a
separate pull request, and this recipe's own builder never runs the renderer. While this recipe
remains unpublished and that integration step has not yet run, `Catalog (README is current)` is
expected to be red on its pull request, which is not a defect to fix here; once the catalog is
regenerated for it, the check turns green and stays that way. No sentence anywhere in this folder
states or implies Jev's real quality, latency, or cost: every number above is a synthetic pipeline
check. The full contract is [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Sources

- S02: [TypeSafe AI: Primitives (Questions)](https://docs.typesafe.ai/primitives)
- S03: [TypeSafe AI: Confidence](https://docs.typesafe.ai/confidence)
- S04: [TypeSafe AI: How to build with TypeSafe](https://docs.typesafe.ai/concepts/how-to-build-with-system-one)
- S06: [TypeSafe AI: Cookbooks](https://docs.typesafe.ai/cookbooks)
