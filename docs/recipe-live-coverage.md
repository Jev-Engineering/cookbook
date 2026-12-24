# Recipe live coverage

Generated from each notebook's `get_backend` call and its `request_budget.json` by
`tests/request_audit.py` (`python tests/request_audit.py --write`). A test checks that this
file equals the generated text, so it cannot go stale. The setup text lives in each recipe's
`## Switch to live` section; this file records what that text must agree with. Model IDs are
the cookbook's supported setting, not a claim about what upstream models support; see
[live mode](live.md#model) for that.

**Live requests** is the count on the committed path, summed over the live-capable backends;
it is the number a README states as `exactly N`. **Cap** is the largest single live-capable
backend's upper bound, the value to set in `JEV_COOKBOOK_LIVE_MAX_REQUESTS`. The two are equal
unless a recipe's README says `up to M`: then a live answer can take a longer path, and Cap is
M. Replay-only lanes are listed beside them and add to neither.

| Recipe | Default source | Model in notebook | Images | Long context | Box | Live requests | Cap | Replay-only lanes |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| `01-sentiment-classification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `02-refund-intent-detection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 48 | 48 | none |
| `03-response-clarity-scoring` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `04-support-ticket-routing` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `05-document-classification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `06-multiple-topic-labels` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `07-word-sense-selection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 42 | 42 | none |
| `08-faq-selection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `09-file-organization` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `10-answer-relevance-check` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 52 | 52 | none |
| `100-multimodal-agent-handoff-verification` | fixtures | `jev-1.14.0` | yes | no | no | 31 | 31 | none |
| `11-clarification-selection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `12-thesaurus-word-selection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 43 | 43 | none |
| `13-candidate-rewrite-selection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `14-source-span-selection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `15-sensitive-text-triage` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 52 | 52 | none |
| `16-discord-moderation-triage` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 41 | 41 | none |
| `17-passage-reranking` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 43 | 43 | none |
| `18-duplicate-incident-matching` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 31 | 31 | none |
| `19-ci-failure-classification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `20-claim-support-classification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `21-quiz-answer-adjudication` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 17 | 17 | none |
| `22-cmdb-asset-matching` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 38 | 38 | none |
| `23-pairwise-answer-evaluation` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 82 | 82 | none |
| `24-incident-priority-composition` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `25-change-evidence-review` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `26-prompt-injection-screening` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 48 | 48 | none |
| `27-function-selection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `28-skill-selection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 150 | 150 | none |
| `29-tool-outcome-verification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `30-citation-verification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 33 | 33 | none |
| `31-patch-risk-triage` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 40 | 40 | none |
| `32-regression-test-selection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 163 | 163 | none |
| `33-schema-field-mapping` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 35 | 35 | none |
| `34-evidence-relationship-labels` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 30 | 30 | none |
| `35-semantic-feature-extraction` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 50 | 50 | none |
| `36-card-game-action-selection` | script | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 290 | 290 | none |
| `37-research-domain-tagging` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 37 | 37 | none |
| `38-abstention-and-review-queues` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 42 | 42 | none |
| `39-document-extraction-cascade` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 52 | 52 | none |
| `40-hierarchical-classification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 124 | 124 | none |
| `41-approval-scope-review` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 35 | 35 | none |
| `42-outbound-disclosure-screening` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 35 | 35 | none |
| `43-failure-recovery-selection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 44 | 44 | none |
| `44-plan-constraint-assessment` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 35 | 35 | none |
| `45-memory-reconciliation` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 38 | 38 | none |
| `46-semantic-context-paging` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 69 | 69 | none |
| `47-evidence-conflict-diagnosis` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 36 | 36 | none |
| `48-document-revision-consistency` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 36 | 44 | none |
| `49-multi-agent-task-assignment` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 76 | 76 | none |
| `50-model-comparison-and-calibration` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 23 | 23 | `atlas-compact`, `northstar-7b` |
| `51-stalled-loop-detection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 59 | 59 | none |
| `52-retrieval-pipeline-evaluation` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 135 | 162 | none |
| `53-semantic-feature-discovery` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 256 | 256 | none |
| `54-question-and-policy-optimization` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 34 | 34 | none |
| `55-adaptive-model-routing` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 23 | 23 | none |
| `56-adversarial-harness-evaluation` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 229 | 257 | none |
| `57-evidence-graph-updates` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 45 | 52 | none |
| `58-simulated-process-supervision` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 24 | 24 | none |
| `59-observation-and-action-selection` | script | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 79 | 91 | none |
| `60-factory-production-control` | script | from `JEV_COOKBOOK_LIVE_MODEL` | no | no | no | 122 | 176 | none |
| `61-screenshot-error-state-recognition` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 29 | 29 | none |
| `62-visual-regression-detection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 45 | 45 | none |
| `63-manufacturing-defect-inspection` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 43 | 43 | none |
| `64-field-maintenance-photo-triage` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 45 | 45 | none |
| `65-retail-shelf-compliance` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 33 | 33 | none |
| `66-technical-schematic-recognition` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 31 | 31 | none |
| `67-product-finish-verification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 35 | 35 | none |
| `68-visual-accessibility-screening` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 41 | 41 | none |
| `69-visual-sku-recognition` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 31 | 31 | none |
| `70-brand-identity-verification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 35 | 35 | none |
| `71-golden-sample-assembly-checks` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 31 | 31 | none |
| `72-board-game-piece-recognition` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 28 | 28 | none |
| `73-visual-ui-state-identification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 31 | 31 | none |
| `74-material-swatch-matching` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 31 | 31 | none |
| `75-generated-art-style-consistency` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 27 | 27 | none |
| `76-plant-appearance-matching` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | no | 31 | 31 | none |
| `77-visual-browser-element-locator` | fixtures | `jev-1.14.0` | yes | no | yes | 24 | 24 | none |
| `78-signature-and-stamp-localization` | fixtures | `jev-1.14.0` | yes | no | yes | 24 | 24 | none |
| `79-engineering-diagram-component-locator` | fixtures | `jev-1.14.0` | yes | no | yes | 26 | 26 | none |
| `80-game-hud-perception` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | yes | 26 | 26 | none |
| `81-defect-localization` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | yes | 30 | 30 | none |
| `82-reference-guided-object-search` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | yes | 25 | 25 | none |
| `83-hierarchical-visual-search` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | yes | 42 | 57 | none |
| `84-bounding-box-self-verification` | fixtures | from `JEV_COOKBOOK_LIVE_MODEL` | yes | no | yes | 73 | 116 | none |
| `85-door-state-transition-detection` | fixtures | `jev-1.14.0` | yes | no | no | 25 | 25 | none |
| `86-object-arrival-departure-detection` | fixtures | `jev-1.14.0` | yes | no | no | 25 | 25 | none |
| `87-game-phase-transition-detection` | fixtures | `jev-1.14.0` | yes | no | no | 25 | 25 | none |
| `88-visual-action-verification` | fixtures | `jev-1.14.0` | yes | no | no | 25 | 25 | none |
| `89-conveyor-jam-detection` | fixtures | `jev-1.14.0` | yes | no | no | 26 | 26 | none |
| `90-assembly-progression-recognition` | fixtures | `jev-1.14.0` | yes | no | no | 25 | 25 | none |
| `91-sports-action-phase-recognition` | fixtures | `jev-1.14.0` | yes | no | no | 25 | 25 | none |
| `92-video-highlight-candidate-detection` | fixtures | `jev-1.14.0` | yes | no | no | 42 | 42 | none |
| `93-image-grounded-bug-report-verification` | fixtures | `jev-1.14.0` | yes | no | no | 46 | 46 | none |
| `94-long-form-visual-evidence-audit` | fixtures | `jev-1.14.0` | yes | yes | no | 25 | 25 | none |
| `95-ai-livestream-overlay-verification` | fixtures | `jev-1.14.0` | yes | no | no | 21 | 21 | none |
| `96-multilingual-visual-instruction-verification` | fixtures | `jev-1.14.0` | yes | no | no | 25 | 25 | `jev-1-13-saved` |
| `97-photo-based-equipment-troubleshooting` | fixtures | `jev-1.14.0` | yes | yes | no | 25 | 25 | none |
| `98-long-context-versus-focused-context-evaluation` | fixtures | `jev-1.14.0` | yes | yes | yes | 64 | 68 | `saved` |
| `99-historical-screenshot-sequence-analysis` | fixtures | `jev-1.14.0` | yes | yes | no | 21 | 21 | none |
