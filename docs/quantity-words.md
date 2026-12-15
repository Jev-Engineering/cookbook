# Quantities written as words in published recipes

CONTRIBUTING.md section 6 says a quantity a recipe states about its committed data or structure
is asserted by a test or printed by a committed cell as that very number, whatever spelling the
number uses. The numeral checks read digits, so a number written as a word ("seven options") is
seen by nothing but that rule. The recipes published before the rule were written without it.
This page records how they were measured, how every candidate phrase was classified, and where
each data claim is now printed or pinned (issue #367).

## The instrument

[`tools/scan_quantity_words.py`](../tools/scan_quantity_words.py) lists every number word in the
prose of each published recipe (a recipe folder with a committed `notebook.ipynb`): the
notebook's markdown cells and the recipe's `README.md`. It drops fenced code, inline code, HTML
comments and link destinations before matching, and it matches `zero`, `two` to `nineteen`, the
tens with or without a hyphenated unit (`twenty-three`), `hundred`, `thousand` and `dozen`, as
whole words. It does not match `one`, ordinals, or hyphenated compounds such as `two-stage`. Its
docstring states the reasons. It is a measuring instrument, not a lint: nothing in CI runs it.

[`tests/test_scan_quantity_words.py`](../tests/test_scan_quantity_words.py) is the planted case:
a recipe with "seven options", "Twenty-three rows", "nine leaves", "a dozen fixtures" and
"zero misses" in its prose, next to decoys in code cells, inline code, a fenced block, an HTML
comment, a link destination, an unpublished folder and the template. The scanner must find
exactly the planted phrases and none of the decoys.

```bash
python tools/scan_quantity_words.py --summary   # counts per recipe and per word
python tools/scan_quantity_words.py --json      # one object per hit
```

On `main` at `d8ced9d` it finds 1,993 hits in 58 published recipes. (An earlier rough count of
about 356 was a narrower pattern; the instrument here counts every matched word, so each hit
gets its own decision.)

## The classification

Every hit got exactly one class:

- **Data**: a count about the recipe's committed data, structure or results (fixture rows,
  splits, options, labels, levels, requests, wrong answers, reviews, items a rule changes). If an
  edit to the fixtures, helpers or option list could make it false, it is data.
- **World or definition**: a claim that does not depend on the recipe's committed data, such as
  the template sentence about the run header's two labels, a worked arithmetic illustration, or
  a statement about the API or another recipe.
- **Rhetorical**: a number of the prose itself ("two things to notice", "the cell below"), the
  name of a stage or round ("stage two"), or a count of examples the notebook picks by fixed id.

Doubtful cases were classed as data. Every data hit then has one status:

- **Printed**: a committed code-cell output shows that number in digits for the same quantity.
- **Already pinned**: an existing recipe test asserts it.
- **Pinned**: a new test in `recipes/NN-slug/tests/test_quantity_words.py` re-derives the
  quantity from the committed fixtures, helpers or constants, compares it with a literal written
  by hand, and checks that the sentence still states it. A recipe edit that changes the number
  or the sentence therefore fails a test.
- **Corrected and pinned**: the prose was wrong; it now states the true number, and the test pins
  that.
- **Listed**: no honest print or pin exists, for the reason given below.

The hit-by-hit record (recipe, file, cell, line, word, class, status and a note naming the
printing cell, the pinning test or the reason) is
[`quantity-words-classification.jsonl`](quantity-words-classification.jsonl). Cell numbers
count every notebook cell from zero, and lines count within the cell or README.

## Results per recipe

| Recipe | Hits | Data | World or definition | Rhetorical | Printed | Already pinned | Pinned | Corrected and pinned | Listed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01-sentiment-classification` | 24 | 19 | 2 | 3 | 2 | 0 | 16 | 1 | 0 |
| `02-refund-intent-detection` | 25 | 15 | 6 | 4 | 3 | 0 | 8 | 0 | 4 |
| `03-response-clarity-scoring` | 15 | 6 | 3 | 6 | 1 | 0 | 5 | 0 | 0 |
| `04-support-ticket-routing` | 30 | 25 | 2 | 3 | 7 | 0 | 16 | 2 | 0 |
| `05-document-classification` | 37 | 27 | 2 | 8 | 5 | 0 | 22 | 0 | 0 |
| `06-multiple-topic-labels` | 55 | 45 | 3 | 7 | 2 | 0 | 43 | 0 | 0 |
| `07-word-sense-selection` | 34 | 32 | 2 | 0 | 6 | 0 | 26 | 0 | 0 |
| `08-faq-selection` | 38 | 29 | 2 | 7 | 3 | 0 | 26 | 0 | 0 |
| `09-file-organization` | 27 | 26 | 1 | 0 | 3 | 0 | 23 | 0 | 0 |
| `10-answer-relevance-check` | 17 | 13 | 2 | 2 | 0 | 0 | 13 | 0 | 0 |
| `11-clarification-selection` | 37 | 33 | 2 | 2 | 4 | 0 | 29 | 0 | 0 |
| `12-thesaurus-word-selection` | 30 | 26 | 2 | 2 | 7 | 0 | 19 | 0 | 0 |
| `13-candidate-rewrite-selection` | 60 | 50 | 2 | 8 | 1 | 0 | 43 | 1 | 5 |
| `14-source-span-selection` | 42 | 32 | 3 | 7 | 13 | 0 | 17 | 0 | 2 |
| `15-sensitive-text-triage` | 15 | 6 | 5 | 4 | 0 | 0 | 6 | 0 | 0 |
| `16-discord-moderation-triage` | 31 | 19 | 5 | 7 | 4 | 0 | 15 | 0 | 0 |
| `17-passage-reranking` | 19 | 9 | 3 | 7 | 2 | 0 | 6 | 0 | 1 |
| `18-duplicate-incident-matching` | 52 | 35 | 7 | 10 | 4 | 0 | 31 | 0 | 0 |
| `19-ci-failure-classification` | 47 | 46 | 1 | 0 | 4 | 0 | 40 | 2 | 0 |
| `20-claim-support-classification` | 25 | 21 | 2 | 2 | 8 | 0 | 13 | 0 | 0 |
| `21-quiz-answer-adjudication` | 35 | 27 | 4 | 4 | 1 | 0 | 25 | 1 | 0 |
| `22-cmdb-asset-matching` | 41 | 34 | 4 | 3 | 9 | 1 | 22 | 2 | 0 |
| `23-pairwise-answer-evaluation` | 72 | 61 | 3 | 8 | 2 | 0 | 59 | 0 | 0 |
| `24-incident-priority-composition` | 28 | 24 | 1 | 3 | 1 | 0 | 23 | 0 | 0 |
| `25-change-evidence-review` | 60 | 54 | 3 | 3 | 1 | 0 | 52 | 1 | 0 |
| `26-prompt-injection-screening` | 39 | 30 | 1 | 8 | 1 | 0 | 29 | 0 | 0 |
| `27-function-selection` | 18 | 9 | 2 | 7 | 0 | 0 | 8 | 0 | 1 |
| `28-skill-selection` | 28 | 18 | 5 | 5 | 1 | 0 | 17 | 0 | 0 |
| `29-tool-outcome-verification` | 21 | 19 | 2 | 0 | 1 | 0 | 18 | 0 | 0 |
| `30-citation-verification` | 14 | 10 | 3 | 1 | 2 | 0 | 8 | 0 | 0 |
| `31-patch-risk-triage` | 69 | 62 | 2 | 5 | 3 | 0 | 57 | 2 | 0 |
| `32-regression-test-selection` | 41 | 26 | 4 | 11 | 13 | 0 | 13 | 0 | 0 |
| `33-schema-field-mapping` | 33 | 24 | 3 | 6 | 3 | 0 | 19 | 2 | 0 |
| `34-evidence-relationship-labels` | 50 | 33 | 6 | 11 | 4 | 2 | 26 | 1 | 0 |
| `35-semantic-feature-extraction` | 41 | 35 | 1 | 5 | 0 | 3 | 32 | 0 | 0 |
| `36-card-game-action-selection` | 18 | 12 | 3 | 3 | 0 | 0 | 12 | 0 | 0 |
| `37-research-domain-tagging` | 58 | 44 | 6 | 8 | 2 | 0 | 39 | 0 | 3 |
| `38-abstention-and-review-queues` | 15 | 9 | 1 | 5 | 0 | 0 | 9 | 0 | 0 |
| `39-document-extraction-cascade` | 27 | 21 | 1 | 5 | 0 | 0 | 21 | 0 | 0 |
| `40-hierarchical-classification` | 39 | 26 | 3 | 10 | 0 | 1 | 25 | 0 | 0 |
| `41-approval-scope-review` | 49 | 33 | 6 | 10 | 7 | 0 | 26 | 0 | 0 |
| `42-outbound-disclosure-screening` | 21 | 15 | 3 | 3 | 1 | 0 | 14 | 0 | 0 |
| `43-failure-recovery-selection` | 11 | 6 | 1 | 4 | 0 | 0 | 6 | 0 | 0 |
| `44-plan-constraint-assessment` | 80 | 69 | 4 | 7 | 10 | 0 | 59 | 0 | 0 |
| `45-memory-reconciliation` | 29 | 25 | 0 | 4 | 1 | 4 | 20 | 0 | 0 |
| `46-semantic-context-paging` | 32 | 24 | 4 | 4 | 6 | 0 | 16 | 0 | 2 |
| `47-evidence-conflict-diagnosis` | 34 | 26 | 6 | 2 | 1 | 3 | 22 | 0 | 0 |
| `48-document-revision-consistency` | 62 | 30 | 2 | 30 | 14 | 3 | 12 | 0 | 1 |
| `49-multi-agent-task-assignment` | 33 | 24 | 3 | 6 | 3 | 0 | 20 | 0 | 1 |
| `50-model-comparison-and-calibration` | 35 | 26 | 3 | 6 | 0 | 0 | 26 | 0 | 0 |
| `51-stalled-loop-detection` | 18 | 6 | 1 | 11 | 3 | 0 | 3 | 0 | 0 |
| `52-retrieval-pipeline-evaluation` | 20 | 13 | 6 | 1 | 7 | 0 | 6 | 0 | 0 |
| `56-adversarial-harness-evaluation` | 34 | 30 | 2 | 2 | 8 | 0 | 22 | 0 | 0 |
| `57-evidence-graph-updates` | 23 | 19 | 3 | 1 | 4 | 9 | 6 | 0 | 0 |
| `61-screenshot-error-state-recognition` | 12 | 10 | 1 | 1 | 0 | 1 | 9 | 0 | 0 |
| `62-visual-regression-detection` | 51 | 43 | 5 | 3 | 12 | 14 | 17 | 0 | 0 |
| `69-visual-sku-recognition` | 29 | 26 | 1 | 2 | 13 | 6 | 7 | 0 | 0 |
| `77-visual-browser-element-locator` | 13 | 12 | 1 | 0 | 2 | 10 | 0 | 0 | 0 |
| **Total** | **1993** | **1529** | **167** | **297** | **215** | **57** | **1222** | **15** | **20** |

## Claims that were wrong

The sweep found these sentences stating a number the committed data does not support. Each is
corrected in the sweep's pull requests and pinned at its true value:

- `01-sentiment-classification`: the short demo review was called two words; it has three.
- `04-support-ticket-routing` (notebook and README): two stored answers were said to be wrong on
  purpose; three are, two of them not confident.
- `13-candidate-rewrite-selection`: each candidate description was said to be three sentences;
  it is two.
- `19-ci-failure-classification`: the decisive log line was said to sit past two dozen passing
  lines; there are 22.
- `21-quiz-answer-adjudication`: a review demo was said to hedge between two names; it names one.
- `22-cmdb-asset-matching`: the version-sibling family has three members, not two; and the gate
  demonstration applies the gate to three of the four assets shown, not all four.
- `25-change-evidence-review`: the look-alike records number three per scored split, six in all.
- `31-patch-risk-triage` (notebook and README): six look-alike patches, two per concern, not three.
- `33-schema-field-mapping`: the "Next steps" exercise sends two fields to review, not three.
- `34-evidence-relationship-labels`: two tasks per split bundle two passages, not four.

Three prose pointers that counted cells or terms wrongly were corrected alongside (recipes 08,
13 and 33).

## Listed

Data claims with no print or pin, and why:

- **Wrong, in a notebook another open pull request is editing.** These are left for that pull
  request or a follow-up, and are not pinned, so the wrong numbers are not locked in:
  - `02-refund-intent-detection`, the paragraph about the ambiguous message: within 0.09 of an
    even split there are nine stored answers (four on `validation`, five on `test`), not eight.
  - `46-semantic-context-paging`: the cell below "the four chunks shown below" shows three, and
    "the three tasks above" matches no count above it.
  - `48-document-revision-consistency`, "Next steps": the history would hold four writes for the
    slot, not five.
  - `49-multi-agent-task-assignment`, the sweep paragraph: the validation pool has more than two
    confidence tiers, and its lowest tier holds two pairs, both correct.
- **A judgment no committed field records.** In `13-candidate-rewrite-selection`, how many
  candidates keep an item's meaning or fit a tone; in `27-function-selection`, that four
  requests are ambiguous between two functions; in `37-research-domain-tagging`, the gold label
  set of a demo passage that has no committed gold label. A test could only restate the prose.
- **A count of the rule's own branches, listed in the same sentence.** `14-source-span-selection`
  ("decides three things") and `17-passage-reranking` ("does two things in order"). The recipe's
  existing tests exercise each branch by name.
