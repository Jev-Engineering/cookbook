<!-- showcase:banner:start -->
<p align="center">
  <img src="docs/images/banner.png" alt="cookbook by Jev Engineering" width="100%">
</p>
<!-- showcase:banner:end -->

<!-- showcase:nav:start -->
**Jev Engineering** · [All repositories](https://github.com/Jev-Engineering) · [Docs](docs/) · [Contributing](CONTRIBUTING.md) · [Security](https://github.com/Jev-Engineering/.github/blob/main/SECURITY.md)
<!-- showcase:nav:end -->

<div align="center">

# Jev Cookbook

**[100 recipes](#the-recipes) · [25 labs](labs/README.md) · [50 lab scenarios](labs/README.md#run-a-comparison)**

Ask Jev about text and images. Use its answers to guide your Python code.

[Quick start](#quick-start) · [Workbook](labs/notebook.ipynb) · [Levels](#difficulty-levels) · [Categories](#browse-by-category)

</div>

## Quick start

Try the [café lab](labs/cafe_cart.md) in your terminal, or open a Jupyter notebook on [sentiment classification](recipes/01-sentiment-classification/notebook.ipynb) or [screenshot errors](recipes/61-screenshot-error-state-recognition/notebook.ipynb). All three work offline without an API key.

<details>
<summary><strong>Install with Python 3.10+ and Git</strong></summary>

```bash
git clone https://github.com/Jev-Engineering/cookbook.git
cd cookbook
python -m venv .venv
```

Activate the environment with `. .venv/bin/activate` on Linux or macOS, `source .venv/Scripts/activate` in Git Bash, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then install the cookbook from the repository root.

```bash
python -m pip install -e ".[dev]"
```

See [Getting started](docs/getting-started.md) for notebook setup and [the test instructions](docs/getting-started.md#4-run-a-recipes-tests).

</details>

After installation, run the comparison from the repository root.

```bash
python -m jev_cookbook.labs cafe_cart --compare
```

| Customer correction | What Python does |
| --- | --- |
| “Make Blue a large.” | Updates the named cup and quotes **$6.90**. |
| “Make one of those large.” | Keeps the **$6.15** cart and asks which cup. |

Add `--trace` to see why the second order stops. Python knows the size, but the answer for the cup is `ask`.

## Decision labs

**Which boat has a yellow sail on the left and a coral sail on the right?**

[![Four sailboats. The second has yellow and coral sails. The third has the same colors reversed.](docs/images/sailboats.png)](labs/seam_shift.md)

The mast of the second boat sits exactly where a square crop would cut it in half. In the [sailboat lab](labs/seam_shift.md), shifting the grid reveals the whole boat. Change one scripted score and the lookalike wins instead.

Run any lab with no key: `python -m jev_cookbook.labs cafe_cart --compare`. A deliberate live run sends its questions to Jev and may be billed; [two ways to run a lab](docs/live.md#two-ways-to-run-a-lab) explains the cap and how to switch back.

Each [decision lab](labs/README.md) pairs a default case with a challenge and has its own notebook. Try five labs per level, or open the [illustrated workbook](labs/notebook.ipynb) to compare two cases and predict a third.

| Level | Try a different problem |
| --- | --- |
| [Beginner](labs/README.md#beginner) | [Resolve a pickup date across New Year](labs/date_anchor.md) |
| [Easy](labs/README.md#easy) | [Refresh a product index when one listing changes](labs/facet_index.md) |
| [Intermediate](labs/README.md#intermediate) | [Check a drawer number against a close-up](labs/ocr_check.md) |
| [Advanced](labs/README.md#advanced) | [Follow one key through a contact-sheet tournament](labs/contact_tournament.md) |
| [Expert](labs/README.md#expert) | [Find a seal in eight requests and test the proposed box](labs/switchback.md) |

## How a recipe works

Jev is TypeSafe’s System One model. Send it a **state** and one or more **typed questions**. Your program gets structured answers. Python handles arithmetic, thresholds and actions. For example, [recipe 01](recipes/01-sentiment-classification/README.md) uses `Choice` to label customer feedback and flags uncertain answers for a person to check.

Try a small version offline. The script supplies a mixed sentiment for a review that praises delivery and reports damage.

```python
from jev_cookbook import Choice, ScriptedBackend

question = Choice(
    instructions="What is the overall sentiment?",
    criteria={
        "positive": None,
        "neutral": None,
        "negative": None,
        "mixed": None,
    },
)


def script(state, questions, rng):
    return {"tone": "mixed"}


backend = ScriptedBackend(script)
result = backend.decide(
    {"review": "Arrived fast, but the lid cracked."},
    {"tone": question},
)
print(result["tone"].choice)
```

> [!NOTE]
> **What the numbers mean.** Offline examples replay synthetic fixtures or use scripts. Their results show how the code handles those inputs. Measuring Jev’s quality, latency or cost requires live inference on held-out examples, with the sample size, model version and capture date. Read [Offline and live](docs/offline-and-live.md) before [opting in](docs/live.md#opt-in).

## Decision types

| Question | What you get back |
| --- | --- |
| [`Choice`](https://docs.typesafe.ai/primitives/choice) | One option, the probability of each option and a confidence value. Include an explicit fallback when no option may fit. |
| [`Noul`](https://docs.typesafe.ai/primitives/noul) | The probability that a statement is true. Ask one question per label when several may apply. |
| [`Score`](https://docs.typesafe.ai/primitives/score) | A probability for each ordered level, the expected level number starting at zero, and confidence. |
| [`Box`](https://docs.typesafe.ai/primitives/box) | Four edges as fractions of the image dimensions, plus confidence when supplied. Check presence separately because an absent target still gets a rectangle. |

Group independent questions in one request. If the next question depends on an answer, make a follow-up request. See the [glossary](docs/glossary.md) for terms and the [image guide](docs/vision.md) for coordinates, tiles and ordered frames.

[TypeSafe supports `Box` on Jev 1.14 and later](https://docs.typesafe.ai/models). The cookbook’s [live backend](docs/live.md) requires `images=True` and the pinned model `jev-1.14.0` for `Box`. The offline examples need neither setting.

## Difficulty levels

The [text track](#original-track-0160) progresses from a single judgment to a complete workflow. The [multimodal track](#multimodal-track-61100) groups recipes by task, so difficulty varies within the track. The [multimodal guide](docs/multimodal-track.md) covers the forty image recipes.

<!-- catalog:levels:start -->
| Level | What you’ll practice |
| --- | --- |
| **1 · Beginner**<br>11 recipes<br><sub>01 to 10, 61</sub> | One bounded judgment over a short prepared input with direct inspection of typed results.<br>[Text](#level-1--beginner) · [Vision](#multimodal-level-1--beginner) · [Labs](labs/README.md#beginner) |
| **2 · Easy**<br>24 recipes<br><sub>11 to 23, 66, 69 to 76, 85 to 86</sub> | Context-sensitive matching, scoring, or verification with candidate sets and explicit uncertain or no-match outcomes.<br>[Text](#level-2--easy) · [Vision](#multimodal-level-2--easy) · [Labs](labs/README.md#easy) |
| **3 · Intermediate**<br>34 recipes<br><sub>24 to 39, 62 to 65, 67 to 68, 77 to 79, 81 to 82, 87 to 93</sub> | Multiple judgments or stages, structured evidence, deterministic composition, and task-level evaluation.<br>[Text](#level-3--intermediate) · [Vision](#multimodal-level-3--intermediate) · [Labs](labs/README.md#intermediate) |
| **4 · Advanced**<br>22 recipes<br><sub>40 to 52, 80, 83 to 84, 94 to 97, 99 to 100</sub> | Stateful workflows, provenance, adversarial cases, model calibration, or several integrated decision stages.<br>[Text](#level-4--advanced) · [Vision](#multimodal-level-4--advanced) · [Labs](labs/README.md#advanced) |
| **5 · Expert**<br>9 recipes<br><sub>53 to 60, 98</sub> | Controlled optimization studies or closed-loop simulations requiring budgets, baselines, and held-out or trajectory evaluation.<br>[Text](#level-5--expert) · [Vision](#multimodal-level-5--expert) · [Labs](labs/README.md#expert) |
<!-- catalog:levels:end -->

## Browse by category

Choose a number to open its notebook. Use [the full list](#the-recipes) to read the problem first.

<!-- catalog:categories:start -->
| Category | Open a notebook |
| --- | --- |
| **Data quality & knowledge graphs**<br>9 recipes · Levels 2 to 5 | [14](recipes/14-source-span-selection/notebook.ipynb) · [22](recipes/22-cmdb-asset-matching/notebook.ipynb) · [33](recipes/33-schema-field-mapping/notebook.ipynb) · [34](recipes/34-evidence-relationship-labels/notebook.ipynb) · [37](recipes/37-research-domain-tagging/notebook.ipynb) · [39](recipes/39-document-extraction-cascade/notebook.ipynb) · [40](recipes/40-hierarchical-classification/notebook.ipynb) · [47](recipes/47-evidence-conflict-diagnosis/notebook.ipynb) · [57](recipes/57-evidence-graph-updates/notebook.ipynb) |
| **Agent orchestration**<br>8 recipes · Levels 2 to 4 | [11](recipes/11-clarification-selection/notebook.ipynb) · [27](recipes/27-function-selection/notebook.ipynb) · [28](recipes/28-skill-selection/notebook.ipynb) · [29](recipes/29-tool-outcome-verification/notebook.ipynb) · [43](recipes/43-failure-recovery-selection/notebook.ipynb) · [44](recipes/44-plan-constraint-assessment/notebook.ipynb) · [49](recipes/49-multi-agent-task-assignment/notebook.ipynb) · [51](recipes/51-stalled-loop-detection/notebook.ipynb) |
| **Bounding boxes & spatial reasoning**<br>8 recipes · Levels 3 to 4 | [77](recipes/77-visual-browser-element-locator/notebook.ipynb) · [78](recipes/78-signature-and-stamp-localization/notebook.ipynb) · [79](recipes/79-engineering-diagram-component-locator/notebook.ipynb) · [80](recipes/80-game-hud-perception/notebook.ipynb) · [81](recipes/81-defect-localization/notebook.ipynb) · [82](recipes/82-reference-guided-object-search/notebook.ipynb) · [83](recipes/83-hierarchical-visual-search/notebook.ipynb) · [84](recipes/84-bounding-box-self-verification/notebook.ipynb) |
| **Image understanding & visual judgments**<br>8 recipes · Levels 1 to 3 | [61](recipes/61-screenshot-error-state-recognition/notebook.ipynb) · [62](recipes/62-visual-regression-detection/notebook.ipynb) · [63](recipes/63-manufacturing-defect-inspection/notebook.ipynb) · [64](recipes/64-field-maintenance-photo-triage/notebook.ipynb) · [65](recipes/65-retail-shelf-compliance/notebook.ipynb) · [66](recipes/66-technical-schematic-recognition/notebook.ipynb) · [67](recipes/67-product-finish-verification/notebook.ipynb) · [68](recipes/68-visual-accessibility-screening/notebook.ipynb) |
| **Language & content**<br>8 recipes · Levels 1 to 2, 4 | [01](recipes/01-sentiment-classification/notebook.ipynb) · [03](recipes/03-response-clarity-scoring/notebook.ipynb) · [05](recipes/05-document-classification/notebook.ipynb) · [06](recipes/06-multiple-topic-labels/notebook.ipynb) · [07](recipes/07-word-sense-selection/notebook.ipynb) · [12](recipes/12-thesaurus-word-selection/notebook.ipynb) · [13](recipes/13-candidate-rewrite-selection/notebook.ipynb) · [48](recipes/48-document-revision-consistency/notebook.ipynb) |
| **Multiframe & temporal understanding**<br>8 recipes · Levels 2 to 3 | [85](recipes/85-door-state-transition-detection/notebook.ipynb) · [86](recipes/86-object-arrival-departure-detection/notebook.ipynb) · [87](recipes/87-game-phase-transition-detection/notebook.ipynb) · [88](recipes/88-visual-action-verification/notebook.ipynb) · [89](recipes/89-conveyor-jam-detection/notebook.ipynb) · [90](recipes/90-assembly-progression-recognition/notebook.ipynb) · [91](recipes/91-sports-action-phase-recognition/notebook.ipynb) · [92](recipes/92-video-highlight-candidate-detection/notebook.ipynb) |
| **Multimodal & long context**<br>8 recipes · Levels 3 to 5 | [93](recipes/93-image-grounded-bug-report-verification/notebook.ipynb) · [94](recipes/94-long-form-visual-evidence-audit/notebook.ipynb) · [95](recipes/95-ai-livestream-overlay-verification/notebook.ipynb) · [96](recipes/96-multilingual-visual-instruction-verification/notebook.ipynb) · [97](recipes/97-photo-based-equipment-troubleshooting/notebook.ipynb) · [98](recipes/98-long-context-versus-focused-context-evaluation/notebook.ipynb) · [99](recipes/99-historical-screenshot-sequence-analysis/notebook.ipynb) · [100](recipes/100-multimodal-agent-handoff-verification/notebook.ipynb) |
| **Visual criteria & reference matching**<br>8 recipes · Level 2 | [69](recipes/69-visual-sku-recognition/notebook.ipynb) · [70](recipes/70-brand-identity-verification/notebook.ipynb) · [71](recipes/71-golden-sample-assembly-checks/notebook.ipynb) · [72](recipes/72-board-game-piece-recognition/notebook.ipynb) · [73](recipes/73-visual-ui-state-identification/notebook.ipynb) · [74](recipes/74-material-swatch-matching/notebook.ipynb) · [75](recipes/75-generated-art-style-consistency/notebook.ipynb) · [76](recipes/76-plant-appearance-matching/notebook.ipynb) |
| **Evaluation & optimization**<br>7 recipes · Levels 2 to 5 | [23](recipes/23-pairwise-answer-evaluation/notebook.ipynb) · [35](recipes/35-semantic-feature-extraction/notebook.ipynb) · [38](recipes/38-abstention-and-review-queues/notebook.ipynb) · [50](recipes/50-model-comparison-and-calibration/notebook.ipynb) · [53](recipes/53-semantic-feature-discovery/notebook.ipynb) · [54](recipes/54-question-and-policy-optimization/notebook.ipynb) · [55](recipes/55-adaptive-model-routing/notebook.ipynb) |
| **Search & retrieval**<br>6 recipes · Levels 1 to 4 | [08](recipes/08-faq-selection/notebook.ipynb) · [10](recipes/10-answer-relevance-check/notebook.ipynb) · [17](recipes/17-passage-reranking/notebook.ipynb) · [20](recipes/20-claim-support-classification/notebook.ipynb) · [30](recipes/30-citation-verification/notebook.ipynb) · [52](recipes/52-retrieval-pipeline-evaluation/notebook.ipynb) |
| **Trust & security**<br>6 recipes · Levels 2 to 5 | [15](recipes/15-sensitive-text-triage/notebook.ipynb) · [16](recipes/16-discord-moderation-triage/notebook.ipynb) · [26](recipes/26-prompt-injection-screening/notebook.ipynb) · [41](recipes/41-approval-scope-review/notebook.ipynb) · [42](recipes/42-outbound-disclosure-screening/notebook.ipynb) · [56](recipes/56-adversarial-harness-evaluation/notebook.ipynb) |
| **Workflow & service operations**<br>6 recipes · Levels 1 to 3 | [02](recipes/02-refund-intent-detection/notebook.ipynb) · [04](recipes/04-support-ticket-routing/notebook.ipynb) · [09](recipes/09-file-organization/notebook.ipynb) · [18](recipes/18-duplicate-incident-matching/notebook.ipynb) · [24](recipes/24-incident-priority-composition/notebook.ipynb) · [25](recipes/25-change-evidence-review/notebook.ipynb) |
| **Games & simulation**<br>5 recipes · Levels 2 to 3, 5 | [21](recipes/21-quiz-answer-adjudication/notebook.ipynb) · [36](recipes/36-card-game-action-selection/notebook.ipynb) · [58](recipes/58-simulated-process-supervision/notebook.ipynb) · [59](recipes/59-observation-and-action-selection/notebook.ipynb) · [60](recipes/60-factory-production-control/notebook.ipynb) |
| **Software engineering**<br>3 recipes · Levels 2 to 3 | [19](recipes/19-ci-failure-classification/notebook.ipynb) · [31](recipes/31-patch-risk-triage/notebook.ipynb) · [32](recipes/32-regression-test-selection/notebook.ipynb) |
| **Memory & context**<br>2 recipes · Level 4 | [45](recipes/45-memory-reconciliation/notebook.ipynb) · [46](recipes/46-semantic-context-paging/notebook.ipynb) |
<!-- catalog:categories:end -->

## The recipes

<!-- catalog:progress:start -->
![Recipes: 100 of 100 published](https://img.shields.io/badge/Recipes-100%20of%20100%20published-F386A1?style=flat-square&labelColor=1E1E1E) ![Status: complete](https://img.shields.io/badge/Status-complete-E551BA?style=flat-square&labelColor=1E1E1E) ![Categories: 15](https://img.shields.io/badge/Categories-15-F386A1?style=flat-square&labelColor=1E1E1E) ![Levels: 5](https://img.shields.io/badge/Levels-5-F386A1?style=flat-square&labelColor=1E1E1E)
<!-- catalog:progress:end -->

Each **title** opens a notebook with saved outputs. Its **Guide** explains the inputs, decision rule, tests and limitations.

[Text and structured data](#original-track-0160) · [Images and ordered frames](#multimodal-track-61100) · [Sources](#sources)

<!-- catalog:recipes:start -->
### Original track (01–60)

Text and structured-state decisions using Choice, Noul, and Score, from single judgments to evaluated workflows and simulations.

#### Level 1 · Beginner

One bounded judgment over a short prepared input with direct inspection of typed results.

| # | Recipe |
| :---: | --- |
| 01 | [**Sentiment classification**](recipes/01-sentiment-classification/notebook.ipynb) · [Guide](recipes/01-sentiment-classification/README.md)<br>Classify a short customer review as positive, neutral, negative, or mixed using a fixed set of labels.<br>`Choice` · Language & content |
| 02 | [**Refund intent detection**](recipes/02-refund-intent-detection/notebook.ipynb) · [Guide](recipes/02-refund-intent-detection/README.md)<br>Judge whether a customer message explicitly requests a refund so Python can flag it for the appropriate workflow.<br>`Noul` · Workflow & service operations |
| 03 | [**Response clarity scoring**](recipes/03-response-clarity-scoring/notebook.ipynb) · [Guide](recipes/03-response-clarity-scoring/README.md)<br>Score a support response against a clearly defined clarity rubric to identify examples that need editing.<br>`Score` · Language & content |
| 04 | [**Support ticket routing**](recipes/04-support-ticket-routing/notebook.ipynb) · [Guide](recipes/04-support-ticket-routing/README.md)<br>Assign a support ticket to a fixed service category or an unclear-request outcome using its subject and description.<br>`Choice` · Workflow & service operations |
| 05 | [**Document classification**](recipes/05-document-classification/notebook.ipynb) · [Guide](recipes/05-document-classification/README.md)<br>Classify a short document as an invoice, meeting note, policy, technical guide, or other document type from its text.<br>`Choice` · Language & content |
| 06 | [**Multiple topic labels**](recipes/06-multiple-topic-labels/notebook.ipynb) · [Guide](recipes/06-multiple-topic-labels/README.md)<br>Tag customer feedback with every applicable topic by asking an independent yes-or-no question for each predefined label.<br>`Noul` · Language & content |
| 07 | [**Word sense selection**](recipes/07-word-sense-selection/notebook.ipynb) · [Guide](recipes/07-word-sense-selection/README.md)<br>Select the intended meaning of an ambiguous word from a fixed sense inventory using its surrounding sentence.<br>`Choice` · Language & content |
| 08 | [**FAQ selection**](recipes/08-faq-selection/notebook.ipynb) · [Guide](recipes/08-faq-selection/README.md)<br>Select the best matching FAQ from a short candidate list, including a no-match outcome when none addresses the question.<br>`Choice` · Search & retrieval |
| 09 | [**File organization**](recipes/09-file-organization/notebook.ipynb) · [Guide](recipes/09-file-organization/README.md)<br>Recommend a destination folder from a fixed catalog using a file's name and text excerpt so Python can preview the proposed organization.<br>`Choice` · Workflow & service operations |
| 10 | [**Answer relevance check**](recipes/10-answer-relevance-check/notebook.ipynb) · [Guide](recipes/10-answer-relevance-check/README.md)<br>Judge whether a candidate response addresses the user's question so a notebook can separate relevant answers from off-topic replies.<br>`Noul` · Search & retrieval |

#### Level 2 · Easy

Context-sensitive matching, scoring, or verification with candidate sets and explicit uncertain or no-match outcomes.

| # | Recipe |
| :---: | --- |
| 11 | [**Clarification selection**](recipes/11-clarification-selection/notebook.ipynb) · [Guide](recipes/11-clarification-selection/README.md)<br>Select a useful follow-up question from a predefined catalog when a task description omits information needed for the next step.<br>`Choice` · Agent orchestration |
| 12 | [**Thesaurus word selection**](recipes/12-thesaurus-word-selection/notebook.ipynb) · [Guide](recipes/12-thesaurus-word-selection/README.md)<br>Choose a context-appropriate synonym from a supplied thesaurus list while retaining the original word when no alternative preserves its meaning.<br>`Choice` · Language & content |
| 13 | [**Candidate rewrite selection**](recipes/13-candidate-rewrite-selection/notebook.ipynb) · [Guide](recipes/13-candidate-rewrite-selection/README.md)<br>Choose a supplied sentence rewrite that preserves the original meaning and requested tone, with a no-suitable-rewrite outcome when necessary.<br>`Choice` · Language & content |
| 14 | [**Source span selection**](recipes/14-source-span-selection/notebook.ipynb) · [Guide](recipes/14-source-span-selection/README.md)<br>Select the supplier name from text spans already extracted by Python, with a not-stated outcome when the document lacks that field.<br>`Choice` · Data quality & knowledge graphs |
| 15 | [**Sensitive text triage**](recipes/15-sensitive-text-triage/notebook.ipynb) · [Guide](recipes/15-sensitive-text-triage/README.md)<br>Flag synthetic documents that may contain personal information so a simulated review queue can prioritize redaction checks.<br>`Noul` · Trust & security |
| 16 | [**Discord moderation triage**](recipes/16-discord-moderation-triage/notebook.ipynb) · [Guide](recipes/16-discord-moderation-triage/README.md)<br>Classify sample Discord messages as allowed, review-needed, or potentially violating a supplied community rule to populate a simulated moderator queue.<br>`Choice` · Trust & security |
| 17 | [**Passage reranking**](recipes/17-passage-reranking/notebook.ipynb) · [Guide](recipes/17-passage-reranking/README.md)<br>Score retrieved passages against a question so Python can rank candidate evidence and retain each passage's source reference.<br>`Score` · Search & retrieval |
| 18 | [**Duplicate incident matching**](recipes/18-duplicate-incident-matching/notebook.ipynb) · [Guide](recipes/18-duplicate-incident-matching/README.md)<br>Select a matching incident from a retrieved ticket shortlist, or no match, using descriptions of the symptoms and affected service.<br>`Choice` · Workflow & service operations |
| 19 | [**CI failure classification**](recipes/19-ci-failure-classification/notebook.ipynb) · [Guide](recipes/19-ci-failure-classification/README.md)<br>Classify recorded continuous-integration failures as test regressions, dependency problems, infrastructure failures, or unknown to select the next diagnostic workflow.<br>`Choice` · Software engineering |
| 20 | [**Claim support classification**](recipes/20-claim-support-classification/notebook.ipynb) · [Guide](recipes/20-claim-support-classification/README.md)<br>Classify whether a provided passage supports, contradicts, or leaves unresolved a specific claim while preserving the passage identifier.<br>`Choice` · Search & retrieval |
| 21 | [**Quiz answer adjudication**](recipes/21-quiz-answer-adjudication/notebook.ipynb) · [Guide](recipes/21-quiz-answer-adjudication/README.md)<br>Judge whether a typed quiz response matches an accepted answer by meaning, with partial-match and review outcomes for ambiguous responses.<br>`Choice` · Games & simulation |
| 22 | [**CMDB asset matching**](recipes/22-cmdb-asset-matching/notebook.ipynb) · [Guide](recipes/22-cmdb-asset-matching/README.md)<br>Link differently worded software asset descriptions to a canonical configuration-management record from a bounded candidate list or a no-match outcome.<br>`Choice` · Data quality & knowledge graphs |
| 23 | [**Pairwise answer evaluation**](recipes/23-pairwise-answer-evaluation/notebook.ipynb) · [Guide](recipes/23-pairwise-answer-evaluation/README.md)<br>Compare two candidate answers against one explicit rubric criterion while retaining tie and insufficient-evidence outcomes for evaluation against human labels.<br>`Choice` · Evaluation & optimization |

#### Level 3 · Intermediate

Multiple judgments or stages, structured evidence, deterministic composition, and task-level evaluation.

| # | Recipe |
| :---: | --- |
| 24 | [**Incident priority composition**](recipes/24-incident-priority-composition/notebook.ipynb) · [Guide](recipes/24-incident-priority-composition/README.md)<br>Score reported business impact and urgency against separate rubrics so Python can map the scores to defined categories and apply a fixed service-priority matrix.<br>`Score` · Workflow & service operations |
| 25 | [**Change evidence review**](recipes/25-change-evidence-review/notebook.ipynb) · [Guide](recipes/25-change-evidence-review/README.md)<br>Check whether a proposed change includes sufficient implementation, validation, and rollback evidence so a deterministic checklist can identify evidence gaps.<br>`Noul` · Workflow & service operations |
| 26 | [**Prompt-injection screening**](recipes/26-prompt-injection-screening/notebook.ipynb) · [Guide](recipes/26-prompt-injection-screening/README.md)<br>Flag instruction-redirection attempts in retrieved text using adversarial and benign quotation fixtures to measure false positives and missed attacks.<br>`Noul` · Trust & security |
| 27 | [**Function selection**](recipes/27-function-selection/notebook.ipynb) · [Guide](recipes/27-function-selection/README.md)<br>Select a function from a preapproved catalog for a request while Python validates supplied arguments before simulated execution.<br>`Choice` · Agent orchestration |
| 28 | [**Skill selection**](recipes/28-skill-selection/notebook.ipynb) · [Guide](recipes/28-skill-selection/README.md)<br>Score retrieved skill descriptions for relevance to a task so Python can select a suitable skill or request clarification.<br>`Score` · Agent orchestration |
| 29 | [**Tool outcome verification**](recipes/29-tool-outcome-verification/notebook.ipynb) · [Guide](recipes/29-tool-outcome-verification/README.md)<br>Classify recorded tool outcomes as complete, partial, failed, or unverifiable using the original request and observed evidence.<br>`Choice` · Agent orchestration |
| 30 | [**Citation verification**](recipes/30-citation-verification/notebook.ipynb) · [Guide](recipes/30-citation-verification/README.md)<br>Check each answer claim against its cited passage and flag unsupported or contradicted claims while Python verifies citation identifiers.<br>`Choice` · Search & retrieval |
| 31 | [**Patch risk triage**](recipes/31-patch-risk-triage/notebook.ipynb) · [Guide](recipes/31-patch-risk-triage/README.md)<br>Assess a small patch for separate authentication, input-validation, and data-loss concerns to prioritize human code review using explicit rules.<br>`Noul` · Software engineering |
| 32 | [**Regression test selection**](recipes/32-regression-test-selection/notebook.ipynb) · [Guide](recipes/32-regression-test-selection/README.md)<br>Score candidate tests against the behavior changed by a patch so Python can propose a focused regression suite.<br>`Score` · Software engineering |
| 33 | [**Schema field mapping**](recipes/33-schema-field-mapping/notebook.ipynb) · [Guide](recipes/33-schema-field-mapping/README.md)<br>Map source field descriptions to a bounded target schema with ambiguous and unmapped outcomes before Python validates the proposed mappings.<br>`Choice` · Data quality & knowledge graphs |
| 34 | [**Evidence relationship labels**](recipes/34-evidence-relationship-labels/notebook.ipynb) · [Guide](recipes/34-evidence-relationship-labels/README.md)<br>Label candidate entity pairs with an allowed relationship type or no-supported-relation using provided evidence passages.<br>`Choice` · Data quality & knowledge graphs |
| 35 | [**Semantic feature extraction**](recipes/35-semantic-feature-extraction/notebook.ipynb) · [Guide](recipes/35-semantic-feature-extraction/README.md)<br>Convert text into predefined semantic features with independent judgments and compare a classifier trained on those features with a fixed baseline.<br>`Noul` · Evaluation & optimization |
| 36 | [**Card-game action selection**](recipes/36-card-game-action-selection/notebook.ipynb) · [Guide](recipes/36-card-game-action-selection/README.md)<br>Select a legal action in a turn-based card-game simulator using structured state and fixed action descriptions while Python enforces game rules.<br>`Choice` · Games & simulation |
| 37 | [**Research domain tagging**](recipes/37-research-domain-tagging/notebook.ipynb) · [Guide](recipes/37-research-domain-tagging/README.md)<br>Assign independently judged research-domain labels to evidence passages while Python preserves provenance and enforces access controls.<br>`Noul` · Data quality & knowledge graphs |
| 38 | [**Abstention and review queues**](recipes/38-abstention-and-review-queues/notebook.ipynb) · [Guide](recipes/38-abstention-and-review-queues/README.md)<br>Route uncertain ticket classifications to review using thresholds selected from validation examples and measure accuracy versus coverage on a held-out set.<br>`Choice` · Evaluation & optimization |
| 39 | [**Document extraction cascade**](recipes/39-document-extraction-cascade/notebook.ipynb) · [Guide](recipes/39-document-extraction-cascade/README.md)<br>Select candidate values for document fields, verify each selection against its source span, and route uncertain or inconsistent records to review.<br>`Choice` + `Noul` · Data quality & knowledge graphs |

#### Level 4 · Advanced

Stateful workflows, provenance, adversarial cases, model calibration, or several integrated decision stages.

| # | Recipe |
| :---: | --- |
| 40 | [**Hierarchical classification**](recipes/40-hierarchical-classification/notebook.ipynb) · [Guide](recipes/40-hierarchical-classification/README.md)<br>Route documents through a taxonomy in stages while Python carries competing branches forward when early judgments are uncertain.<br>`Choice` · Data quality & knowledge graphs |
| 41 | [**Approval scope review**](recipes/41-approval-scope-review/notebook.ipynb) · [Guide](recipes/41-approval-scope-review/README.md)<br>Flag semantic mismatches between an approved task and a proposed tool action while Python enforces exact permissions and approval bindings.<br>`Noul` · Trust & security |
| 42 | [**Outbound disclosure screening**](recipes/42-outbound-disclosure-screening/notebook.ipynb) · [Guide](recipes/42-outbound-disclosure-screening/README.md)<br>Screen proposed outbound messages for disclosure concerns against supplied sharing rules while deterministic controls hold flagged or uncertain samples for review.<br>`Noul` · Trust & security |
| 43 | [**Failure recovery selection**](recipes/43-failure-recovery-selection/notebook.ipynb) · [Guide](recipes/43-failure-recovery-selection/README.md)<br>Select retry, alternative method, or escalation from a bounded recovery catalog using execution history while Python enforces retry budgets and stop conditions.<br>`Choice` · Agent orchestration |
| 44 | [**Plan constraint assessment**](recipes/44-plan-constraint-assessment/notebook.ipynb) · [Guide](recipes/44-plan-constraint-assessment/README.md)<br>Evaluate each candidate plan against individual user constraints so deterministic policy can reject ineligible plans and route unresolved judgments to review.<br>`Noul` · Agent orchestration |
| 45 | [**Memory reconciliation**](recipes/45-memory-reconciliation/notebook.ipynb) · [Guide](recipes/45-memory-reconciliation/README.md)<br>Classify a new memory statement as corroborating, superseding, contradicting, or unrelated to existing evidence so a versioned store can preserve provenance and unresolved conflicts.<br>`Choice` · Memory & context |
| 46 | [**Semantic context paging**](recipes/46-semantic-context-paging/notebook.ipynb) · [Guide](recipes/46-semantic-context-paging/README.md)<br>Judge stored context chunks for relevance to the current task so Python can retain, page out, or rehydrate them while preserving original content and source links.<br>`Score` · Memory & context |
| 47 | [**Evidence conflict diagnosis**](recipes/47-evidence-conflict-diagnosis/notebook.ipynb) · [Guide](recipes/47-evidence-conflict-diagnosis/README.md)<br>Classify apparent claim conflicts by factual disagreement, time, entity, or scope using source excerpts and temporal relationships already computed by Python.<br>`Choice` · Data quality & knowledge graphs |
| 48 | [**Document revision consistency**](recipes/48-document-revision-consistency/notebook.ipynb) · [Guide](recipes/48-document-revision-consistency/README.md)<br>Select among externally supplied sentence revisions and check their consistency with paragraph context as Python assembles a versioned document.<br>`Choice` + `Noul` · Language & content |
| 49 | [**Multi-agent task assignment**](recipes/49-multi-agent-task-assignment/notebook.ipynb) · [Guide](recipes/49-multi-agent-task-assignment/README.md)<br>Score each agent's suitability for a subtask so a deterministic scheduler can assign work under capability, dependency, and budget constraints.<br>`Score` · Agent orchestration |
| 50 | [**Model comparison and calibration**](recipes/50-model-comparison-and-calibration/notebook.ipynb) · [Guide](recipes/50-model-comparison-and-calibration/README.md)<br>Compare Jev and alternative decision backends on identical labeled tasks, calibrating each model separately and measuring held-out quality, latency, and cost.<br>`Choice` + `Noul` + `Score` · Evaluation & optimization |
| 51 | [**Stalled-loop detection**](recipes/51-stalled-loop-detection/notebook.ipynb) · [Guide](recipes/51-stalled-loop-detection/README.md)<br>Classify progress across recorded agent turns as advancing, repeating, regressing, or complete so Python can apply a continue, change-strategy, or stop policy.<br>`Choice` · Agent orchestration |
| 52 | [**Retrieval pipeline evaluation**](recipes/52-retrieval-pipeline-evaluation/notebook.ipynb) · [Guide](recipes/52-retrieval-pipeline-evaluation/README.md)<br>Combine passage filtering, reranking, and claim verification in a retrieval pipeline and measure each stage's effect on answer support using a fixed labeled corpus.<br>`Choice` + `Score` · Search & retrieval |

#### Level 5 · Expert

Controlled optimization studies or closed-loop simulations requiring budgets, baselines, and held-out or trajectory evaluation.

| # | Recipe |
| :---: | --- |
| 53 | [**Semantic feature discovery**](recipes/53-semantic-feature-discovery/notebook.ipynb) · [Guide](recipes/53-semantic-feature-discovery/README.md)<br>Judge text against externally proposed semantic features, select a feature set through a budgeted validation search, and evaluate the frozen downstream classifier on an untouched test set.<br>`Noul` + `Score` · Evaluation & optimization |
| 54 | [**Question and policy optimization**](recipes/54-question-and-policy-optimization/notebook.ipynb) · [Guide](recipes/54-question-and-policy-optimization/README.md)<br>Optimize Jev question wording, criteria, and decision thresholds with an external search loop, then compare frozen variants on an untouched test set.<br>`Choice` + `Noul` + `Score` · Evaluation & optimization |
| 55 | [**Adaptive model routing**](recipes/55-adaptive-model-routing/notebook.ipynb) · [Guide](recipes/55-adaptive-model-routing/README.md)<br>Use Jev judgments to drive a model-routing policy and compare quality, latency, and cost across traffic mixes while Python enforces budgets and fallback rules.<br>`Choice` + `Score` · Evaluation & optimization |
| 56 | [**Adversarial harness evaluation**](recipes/56-adversarial-harness-evaluation/notebook.ipynb) · [Guide](recipes/56-adversarial-harness-evaluation/README.md)<br>Evaluate Jev screening at input, retrieved-context, proposed-action, and output boundaries using adversarial replay while measuring attack success, false positives, and task completion.<br>`Noul` · Trust & security |
| 57 | [**Evidence graph updates**](recipes/57-evidence-graph-updates/notebook.ipynb) · [Guide](recipes/57-evidence-graph-updates/README.md)<br>Combine entity, relationship, and evidence judgments into a proposed graph update that Python validates and applies transactionally in a simulated store with replayable provenance.<br>`Choice` + `Noul` · Data quality & knowledge graphs |
| 58 | [**Simulated process supervision**](recipes/58-simulated-process-supervision/notebook.ipynb) · [Guide](recipes/58-simulated-process-supervision/README.md)<br>Select supervisory responses to simulated PLC fault descriptions and telemetry while Python enforces interlocks and a separate controller handles timing and actuation.<br>`Choice` + `Noul` · Games & simulation |
| 59 | [**Observation and action selection**](recipes/59-observation-and-action-selection/notebook.ipynb) · [Guide](recipes/59-observation-and-action-selection/README.md)<br>Choose the next permitted observation and subsequent legal action in a partially observed game, then compare complete trajectories with a rule-based baseline.<br>`Choice` · Games & simulation |
| 60 | [**Factory production control**](recipes/60-factory-production-control/notebook.ipynb) · [Guide](recipes/60-factory-production-control/README.md)<br>Select bounded production goals and recovery actions from structured factory state while a Factorio-style simulator executes predefined action templates and measures throughput, stalls, and resource use.<br>`Choice` + `Noul` + `Score` · Games & simulation |

### Multimodal track (61–100)

Experimental image judgments, visual reference matching, Box localization, ordered still-frame analysis, and multimodal long-context evaluation.

#### Multimodal level 1 · Beginner

One bounded judgment over a short prepared input with direct inspection of typed results.

| # | Recipe |
| :---: | --- |
| 61 | [**Screenshot error-state recognition**](recipes/61-screenshot-error-state-recognition/notebook.ipynb) · [Guide](recipes/61-screenshot-error-state-recognition/README.md)<br>Classify an application screenshot as a crash, loading state, authentication failure, normal operation, or unknown using fixed visual categories.<br>`Choice` · Image understanding & visual judgments |

#### Multimodal level 2 · Easy

Context-sensitive matching, scoring, or verification with candidate sets and explicit uncertain or no-match outcomes.

| # | Recipe |
| :---: | --- |
| 66 | [**Technical schematic recognition**](recipes/66-technical-schematic-recognition/notebook.ipynb) · [Guide](recipes/66-technical-schematic-recognition/README.md)<br>Identify a predefined circuit, wiring, or infrastructure symbol from a cropped schematic image, retaining an unknown outcome for ambiguous or unlisted symbols.<br>`Choice` · Image understanding & visual judgments |
| 69 | [**Visual SKU recognition**](recipes/69-visual-sku-recognition/notebook.ipynb) · [Guide](recipes/69-visual-sku-recognition/README.md)<br>Select a product variant from a fixed SKU catalog whose choice criteria contain reference photographs, with no-match and uncertain outcomes.<br>`Choice` · Visual criteria & reference matching |
| 70 | [**Brand identity verification**](recipes/70-brand-identity-verification/notebook.ipynb) · [Guide](recipes/70-brand-identity-verification/README.md)<br>Compare a displayed logo or marketing asset with an approved reference image using bounded visual conformity checks and route uncertain results to review.<br>`Noul` · Visual criteria & reference matching |
| 71 | [**Golden-sample assembly checks**](recipes/71-golden-sample-assembly-checks/notebook.ipynb) · [Guide](recipes/71-golden-sample-assembly-checks/README.md)<br>Score an assembly photograph against rubric levels illustrated by good and defective reference examples so Python can identify candidates for inspection.<br>`Score` · Visual criteria & reference matching |
| 72 | [**Board-game piece recognition**](recipes/72-board-game-piece-recognition/notebook.ipynb) · [Guide](recipes/72-board-game-piece-recognition/README.md)<br>Identify a token, tile, figurine, or card from fixed categories defined by reference images, including an unknown outcome for unseen or ambiguous pieces.<br>`Choice` · Visual criteria & reference matching |
| 73 | [**Visual UI state identification**](recipes/73-visual-ui-state-identification/notebook.ipynb) · [Guide](recipes/73-visual-ui-state-identification/README.md)<br>Classify a cropped UI component as selected, disabled, active, hovered, error, or unknown using visual examples in each choice criterion.<br>`Choice` · Visual criteria & reference matching |
| 74 | [**Material swatch matching**](recipes/74-material-swatch-matching/notebook.ipynb) · [Guide](recipes/74-material-swatch-matching/README.md)<br>Match a textile, paint, flooring, or material photograph to a controlled collection of visual swatches, with no-match and uncertain outcomes for appearance ambiguity.<br>`Choice` · Visual criteria & reference matching |
| 75 | [**Generated-art style consistency**](recipes/75-generated-art-style-consistency/notebook.ipynb) · [Guide](recipes/75-generated-art-style-consistency/README.md)<br>Score a generated illustration against separate art-direction criteria illustrated by a supplied moodboard, using explicit rubric levels and retaining each criterion score.<br>`Score` · Visual criteria & reference matching |
| 76 | [**Plant appearance matching**](recipes/76-plant-appearance-matching/notebook.ipynb) · [Guide](recipes/76-plant-appearance-matching/README.md)<br>Compare a plant photograph with labeled visual examples to suggest a candidate appearance group, including unknown for unsupported or ambiguous matches.<br>`Choice` · Visual criteria & reference matching |
| 85 | [**Door state transition detection**](recipes/85-door-state-transition-detection/notebook.ipynb) · [Guide](recipes/85-door-state-transition-detection/README.md)<br>Classify a door as opened, closed, unchanged, or uncertain across chronologically ordered PNG or JPEG frames sampled by Python.<br>`Choice` · Multiframe & temporal understanding |
| 86 | [**Object arrival/departure detection**](recipes/86-object-arrival-departure-detection/notebook.ipynb) · [Guide](recipes/86-object-arrival-departure-detection/README.md)<br>Determine whether a specified package, vehicle, or other object appeared, disappeared, remained, or is uncertain across ordered still frames of a scene.<br>`Choice` · Multiframe & temporal understanding |

#### Multimodal level 3 · Intermediate

Multiple judgments or stages, structured evidence, deterministic composition, and task-level evaluation.

| # | Recipe |
| :---: | --- |
| 62 | [**Visual regression detection**](recipes/62-visual-regression-detection/notebook.ipynb) · [Guide](recipes/62-visual-regression-detection/README.md)<br>Compare before-and-after screenshots for missing elements, misalignment, clipping, and other predefined visual changes, then score each change against an explicit severity rubric.<br>`Noul` + `Score` · Image understanding & visual judgments |
| 63 | [**Manufacturing defect inspection**](recipes/63-manufacturing-defect-inspection/notebook.ipynb) · [Guide](recipes/63-manufacturing-defect-inspection/README.md)<br>Check synthetic product photographs for scratches, dents, missing components, and incorrect assembly with independent judgments and a defined defect-severity rubric.<br>`Noul` + `Score` · Image understanding & visual judgments |
| 64 | [**Field maintenance photo triage**](recipes/64-field-maintenance-photo-triage/notebook.ipynb) · [Guide](recipes/64-field-maintenance-photo-triage/README.md)<br>Classify predefined equipment conditions in maintenance photographs and independently flag visible corrosion, leaks, or disconnected cabling for a simulated review queue.<br>`Choice` + `Noul` · Image understanding & visual judgments |
| 65 | [**Retail shelf compliance**](recipes/65-retail-shelf-compliance/notebook.ipynb) · [Guide](recipes/65-retail-shelf-compliance/README.md)<br>Compare shelf photographs with an approved planogram image using independent checks for misplaced or missing product groups while Python combines the findings.<br>`Noul` · Image understanding & visual judgments |
| 67 | [**Product finish verification**](recipes/67-product-finish-verification/notebook.ipynb) · [Guide](recipes/67-product-finish-verification/README.md)<br>Compare a product photograph with a visual reference using separate color, material, and finish checks and explicit similarity rubrics under controlled imaging conditions.<br>`Noul` + `Score` · Image understanding & visual judgments |
| 68 | [**Visual accessibility screening**](recipes/68-visual-accessibility-screening/notebook.ipynb) · [Guide](recipes/68-visual-accessibility-screening/README.md)<br>Flag apparent text clipping, low contrast, crowding, and overlapping UI components with independent screenshot judgments to identify candidates for further accessibility testing.<br>`Noul` · Image understanding & visual judgments |
| 77 | [**Visual browser element locator**](recipes/77-visual-browser-element-locator/notebook.ipynb) · [Guide](recipes/77-visual-browser-element-locator/README.md)<br>Locate a named button, form input, or menu item in a screenshot and check target presence before Python draws the rectangle and previews a simulated browser action.<br>`Box` + `Noul` · Bounding boxes & spatial reasoning |
| 78 | [**Signature and stamp localization**](recipes/78-signature-and-stamp-localization/notebook.ipynb) · [Guide](recipes/78-signature-and-stamp-localization/README.md)<br>Check whether a synthetic scanned document contains a requested signature or approval stamp and locate one matching region for Python to crop and evaluate.<br>`Box` + `Noul` · Bounding boxes & spatial reasoning |
| 79 | [**Engineering diagram component locator**](recipes/79-engineering-diagram-component-locator/notebook.ipynb) · [Guide](recipes/79-engineering-diagram-component-locator/README.md)<br>Check for and locate a specified valve, connector, or symbol on an engineering diagram while Python converts normalized box edges into a visible annotation.<br>`Box` + `Noul` · Bounding boxes & spatial reasoning |
| 81 | [**Defect localization**](recipes/81-defect-localization/notebook.ipynb) · [Guide](recipes/81-defect-localization/README.md)<br>Check for one specified visible scratch, dent, or broken component, then draw and evaluate its bounding rectangle while suppressing boxes for absent targets.<br>`Box` + `Noul` · Bounding boxes & spatial reasoning |
| 82 | [**Reference-guided object search**](recipes/82-reference-guided-object-search/notebook.ipynb) · [Guide](recipes/82-reference-guided-object-search/README.md)<br>Locate a particular product on a cluttered shelf or workbench using its reference photo in the instructions, with an independent presence check before accepting the rectangle.<br>`Box` + `Noul` · Bounding boxes & spatial reasoning |
| 87 | [**Game phase transition detection**](recipes/87-game-phase-transition-detection/notebook.ipynb) · [Guide](recipes/87-game-phase-transition-detection/README.md)<br>Recognize transitions between combat, menus, map selection, and rewards from ordered game screenshots while Python records the phase history and handles uncertain transitions.<br>`Choice` · Multiframe & temporal understanding |
| 88 | [**Visual action verification**](recipes/88-visual-action-verification/notebook.ipynb) · [Guide](recipes/88-visual-action-verification/README.md)<br>Compare screenshots before and after a simulated browser action to judge whether the intended UI change is visible while Python preserves the action and frame records.<br>`Noul` · Multiframe & temporal understanding |
| 89 | [**Conveyor jam detection**](recipes/89-conveyor-jam-detection/notebook.ipynb) · [Guide](recipes/89-conveyor-jam-detection/README.md)<br>Evaluate ordered synthetic factory frames for visible blockage or halted conveyor movement and score the evidence using a fixed rubric while Python controls sampling and timing.<br>`Noul` + `Score` · Multiframe & temporal understanding |
| 90 | [**Assembly progression recognition**](recipes/90-assembly-progression-recognition/notebook.ipynb) · [Guide](recipes/90-assembly-progression-recognition/README.md)<br>Identify the predefined assembly stage reached in a chronological photograph sequence, retaining unknown or inconsistent outcomes for review.<br>`Choice` · Multiframe & temporal understanding |
| 91 | [**Sports action phase recognition**](recipes/91-sports-action-phase-recognition/notebook.ipynb) · [Guide](recipes/91-sports-action-phase-recognition/README.md)<br>Classify a short ordered still-image sequence as preparation, execution, recovery, or an unrecognized movement using supplied phase definitions.<br>`Choice` · Multiframe & temporal understanding |
| 92 | [**Video highlight candidate detection**](recipes/92-video-highlight-candidate-detection/notebook.ipynb) · [Guide](recipes/92-video-highlight-candidate-detection/README.md)<br>Score frame sequences for separately defined highlight signals such as visible reactions or unusual scene changes while Python samples video and maps candidate windows to timestamps.<br>`Score` · Multiframe & temporal understanding |
| 93 | [**Image-grounded bug report verification**](recipes/93-image-grounded-bug-report-verification/notebook.ipynb) · [Guide](recipes/93-image-grounded-bug-report-verification/README.md)<br>Check whether a screenshot supports each claimed bug symptom using the description, error logs, and expected behavior, preserving evidence links for a simulated review queue.<br>`Noul` · Multimodal & long context |

#### Multimodal level 4 · Advanced

Stateful workflows, provenance, adversarial cases, model calibration, or several integrated decision stages.

| # | Recipe |
| :---: | --- |
| 80 | [**Game HUD perception**](recipes/80-game-hud-perception/notebook.ipynb) · [Guide](recipes/80-game-hud-perception/README.md)<br>Identify and locate a requested energy meter, card, action button, or enemy indicator in a synthetic screenshot of an invented, unbranded deck-building game HUD, with absent and ambiguous outcomes before any simulated action.<br>`Box` + `Choice` · Bounding boxes & spatial reasoning |
| 83 | [**Hierarchical visual search**](recipes/83-hierarchical-visual-search/notebook.ipynb) · [Guide](recipes/83-hierarchical-visual-search/README.md)<br>Select among Python-generated image tiles, retaining no-match and uncertain outcomes, then progressively localize a small target while Python maps the final rectangle back to the full image.<br>`Choice` + `Box` · Bounding boxes & spatial reasoning |
| 84 | [**Bounding-box self-verification**](recipes/84-bounding-box-self-verification/notebook.ipynb) · [Guide](recipes/84-bounding-box-self-verification/README.md)<br>Check target presence, localize it, and ask independent questions about whether it continues past each crop edge so Python can adjust the rectangle within fixed retry and size limits.<br>`Box` + `Noul` · Bounding boxes & spatial reasoning |
| 94 | [**Long-form visual evidence audit**](recipes/94-long-form-visual-evidence-audit/notebook.ipynb) · [Guide](recipes/94-long-form-visual-evidence-audit/README.md)<br>Compare inspection photographs with individual statements in an extended report or maintenance history using opt-in long context while Python preserves evidence provenance and review outcomes.<br>`Noul` · Multimodal & long context |
| 95 | [**AI livestream overlay verification**](recipes/95-ai-livestream-overlay-verification/notebook.ipynb) · [Guide](recipes/95-ai-livestream-overlay-verification/README.md)<br>Compare gameplay frames and recorded agent state with displayed strategy, phase, and action overlays to flag unsupported status claims in a simulated livestream review.<br>`Noul` · Multimodal & long context |
| 96 | [**Multilingual visual instruction verification**](recipes/96-multilingual-visual-instruction-verification/notebook.ipynb) · [Guide](recipes/96-multilingual-visual-instruction-verification/README.md)<br>Classify whether synthetic drawings of signage support instructions across languages, comparing pinned Jev 1.13 and 1.14 versions on identical labeled tasks with an uncertain outcome.<br>`Choice` · Multimodal & long context |
| 97 | [**Photo-based equipment troubleshooting**](recipes/97-photo-based-equipment-troubleshooting/notebook.ipynb) · [Guide](recipes/97-photo-based-equipment-troubleshooting/README.md)<br>Combine a photographed symptom, equipment model information, and a long troubleshooting manual to select candidate diagnostic checks from a supplied catalog for simulated review.<br>`Choice` · Multimodal & long context |
| 99 | [**Historical screenshot sequence analysis**](recipes/99-historical-screenshot-sequence-analysis/notebook.ipynb) · [Guide](recipes/99-historical-screenshot-sequence-analysis/README.md)<br>Check candidate state transitions against a long sequence of screenshots and textual test logs so Python can identify the earliest supported visible transition associated with a defect.<br>`Noul` · Multimodal & long context |
| 100 | [**Multimodal agent handoff verification**](recipes/100-multimodal-agent-handoff-verification/notebook.ipynb) · [Guide](recipes/100-multimodal-agent-handoff-verification/README.md)<br>Classify a reported agent result and independently check its claims against screenshots and tool records before deterministic policy permits a simulated handoff or requests review.<br>`Choice` + `Noul` · Multimodal & long context |

#### Multimodal level 5 · Expert

Controlled optimization studies or closed-loop simulations requiring budgets, baselines, and held-out or trajectory evaluation.

| # | Recipe |
| :---: | --- |
| 98 | [**Long-context versus focused-context evaluation**](recipes/98-long-context-versus-focused-context-evaluation/notebook.ipynb) · [Guide](recipes/98-long-context-versus-focused-context-evaluation/README.md)<br>Compare judgments using contexts up to the opt-in 262k-token limit with retrieval and staged decisions across all four decision types on identical labeled tasks, with frozen policies, held-out evaluation, and measured resource use.<br>`Choice` + `Noul` + `Score` + `Box` · Multimodal & long context |
<!-- catalog:recipes:end -->

## Repository layout

| Where | What you’ll find |
| --- | --- |
| [Recipes](recipes/) | One folder per notebook, with a guide, fixtures, helpers and tests. |
| [Decision labs](labs/README.md) | Paired scenarios, exercises and the [guided workbook](labs/notebook.ipynb). |
| [Python package](src/jev_cookbook/) | Shared helpers and the [lab implementations](src/jev_cookbook/labs/). |
| [Catalog](catalog/recipes.json) | The recipe and source records used by the [README generator](tools/render_catalog.py). |
| [Documentation](docs/README.md) | Setup, evaluation, examples and contributor guides. |

## Sources

The recipe topics and difficulty levels are editorial choices. The [catalog](catalog/recipes.json) records each recipe’s sources and when we checked them. The [labs](labs/README.md#follow-the-sources) credit their sources in each lesson.

<!-- catalog:sources:start -->
| ID | Reference | What it supports |
| :---: | --- | --- |
| S01 | [TypeSafe AI: Introduction](https://docs.typesafe.ai/introduction) | Typed questions over supplied state and atomic judgments composed in code. |
| S02 | [TypeSafe AI: Primitives (Questions)](https://docs.typesafe.ai/primitives) | Choice, Score, Noul, and Box questions, the typed answers they return, several questions per request, and dependent follow-up requests. |
| S03 | [TypeSafe AI: Confidence](https://docs.typesafe.ai/confidence) | Distribution-derived confidence and task-specific thresholds informed by observed outcomes. |
| S04 | [TypeSafe AI: How to build with TypeSafe](https://docs.typesafe.ai/concepts/how-to-build-with-system-one) | Narrow semantic judgments integrated with workflows, deterministic logic, and side effects controlled by code. |
| S05 | [TypeSafe AI: Use cases](https://docs.typesafe.ai/concepts/use-case-map) | Examples of Jev decisions in business workflows, interactive apps, search, labeling, agents and vision. |
| S06 | [TypeSafe AI: Cookbooks](https://docs.typesafe.ai/cookbooks) | Worked examples of classification, extraction, search, matching, image processing and agent workflows. |
| S07 | [TypeSafe AI: Model jaggedness](https://docs.typesafe.ai/model-jaggedness) | Patterns that can lead to errors in arithmetic, dates, long or conflicting inputs, option ordering and generation. |
| S08 | [TypeSafe AI: System One Adapter](https://github.com/typesafe-ai/system-one-adapter-python) | A typed interface for comparing Jev with decision adapters backed by generative models. |
| S09 | [TypeSafe AI: Images](https://docs.typesafe.ai/images) | Experimental image input using PNG or JPEG assets, image comparisons and sequences of still frames. |
| S10 | [TypeSafe AI: Box](https://docs.typesafe.ai/primitives/box) | Single-target rectangles, normalized coordinates, presence checks, tiled search and crop verification. |
| S11 | [TypeSafe AI: Models and long context](https://docs.typesafe.ai/models) | Versioned model IDs, aliases, rate limits and optional long context for Jev 1.13, 1.14 and 1.16. |
| S12 | [TypeSafe AI: Jev 1.14 release](https://typesafe.ai/blog/jev-1-14) | The October 14, 2026 release of Jev 1.14 and the experimental status of image, Box, and long-context capabilities. |
| S13 | [TypeSafe AI: Screen with a Noul first](https://docs.typesafe.ai/patterns/noul-screen) | Screen a small input with one yes/no question before committing to a more expensive step. |
| S14 | [TypeSafe AI: Model changelog](https://docs.typesafe.ai/changelog) | Release history, including image and Box support in Jev 1.14 and guidance on reevaluating thresholds when moving to Jev 1.16. |
| S15 | [TypeSafe AI: Noul](https://docs.typesafe.ai/primitives/noul) | A yes/no judgment expressed as a probability, with examples of handling several answers in code. |
| S16 | [TypeSafe AI: Companion Noul](https://docs.typesafe.ai/patterns/companion-noul) | Use a separate yes/no question to check whether any of the supplied choices fit. |
<!-- catalog:sources:end -->

## Contributing

[Report a problem or suggest a use case](https://github.com/Jev-Engineering/cookbook/issues). To contribute code, start with the [recipe contract](CONTRIBUTING.md), [template](recipes/_template/README.md) and [development guide](docs/development.md).

<p align="center">
<sub>A community project by <a href="https://github.com/Jev-Engineering">Jev Engineering</a>, stewarded by CompleteTech LLC · <a href="LICENSE">MIT license</a><br>
This cookbook is independent of <a href="https://typesafe.ai">TypeSafe AI</a>, the team behind Jev and System One.</sub>
</p>

## License

<!-- showcase:license -->
<!-- showcase:license:sha256=1e1da3e1b8f3b1434745e8bb2b65c4b9646d9e9805dee9275d59268bfda85bc4 -->
<!-- showcase:license:body:start -->
Code and documentation are licensed under the MIT License; see `LICENSE`.
<!-- showcase:license:body:end -->

<!-- showcase:credit:start -->
<!-- generated-by: github-showcase-skill v=1.0.0 std=ct-std-v1 -->
<p align="center"><sub>README styled with <a href="https://github.com/CompleteTech-Skills/github-showcase-skill">github-showcase-skill</a> by CompleteTech LLC · <a href="https://github.com/CompleteTech-Skills/github-showcase-skill#quick-start">Get the skill</a></sub></p>
<!-- showcase:credit:end -->

<!-- showcase:footer:start -->
<p align="center">
  <a href="https://www.complete.tech">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CompleteTech-Skills/github-showcase-skill/main/assets/brand/logo-dark.png">
      <img src="https://raw.githubusercontent.com/CompleteTech-Skills/github-showcase-skill/main/assets/brand/logo.png" alt="CompleteTech LLC" width="200">
    </picture>
  </a>
  <br>
  Built by <a href="https://www.complete.tech">CompleteTech LLC</a> · Innovation at Every Integration
</p>
<!-- showcase:footer:end -->
