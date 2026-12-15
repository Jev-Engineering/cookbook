# Offline and live

Every recipe can run in two ways, and the notebook always says which one it ran in. This page
explains the two, what each one can and cannot show, and where the limits are. Terms are defined in
the [glossary](glossary.md). To run something, start with [getting-started.md](getting-started.md).
Statements about Jev link to the README [sources table](../README.md#sources) (S01 to S08), whose
root is the TypeSafe documentation index, <https://docs.typesafe.ai/llms.txt>.

## The two modes

**Offline** is the default. The notebook needs no network and no API key. It sends each question
to a backend from `jev_cookbook` that answers from stored data instead of calling Jev:

- a **replay** backend looks the request up by its [replay key](glossary.md#replay-key) in the
  recipe's `fixtures/responses.json`. A request with no stored answer raises an error; nothing is
  invented to keep a notebook running ([backends.md](backends.md#replay-key));
- a **scripted** backend computes an answer from a small function the recipe supplies, with a
  seeded random generator, for recipes built on a simulator ([backends.md](backends.md#scripted-backend)).

**Live** is a choice you make. The same notebook sends the same questions to the TypeSafe System
One API ([S01](https://docs.typesafe.ai/introduction)) and gets the same typed answers back, so
switching modes changes the backend and nothing else. It needs the optional SDK, three
environment settings and your own key ([live.md](live.md#opt-in)). Continuous integration never
makes a live call and needs no key.

| | Offline | Live |
| --- | --- | --- |
| Where answers come from | Stored fixtures (replay) or a script (scripted) | The API, at the time you run it |
| Network and key | None | Needed |
| What the numbers can show | That the pipeline works, unless the fixtures are recorded | Only the examples and model of that run |

## Provenance: where a stored answer came from

Every answer carries its [provenance](glossary.md#provenance):

- **`synthetic`**: written for the recipe, by a person or a script. No model produced it. Some are
  wrong on purpose, so that the evaluation has something to find.
- **`recorded`**: captured from a real API call by the recorder (below), with the model string the
  API returned and the date of the call.

A responses file is all one or the other, and one model, so the two never mix inside a file
([fixtures.md](fixtures.md#responses-and-provenance)). Nothing is labelled `recorded` unless it came
from a real call. Recorded fixtures are a step in the build process: no recipe in the repository
carries one yet, so a recipe runs today as `synthetic` or `scripted`, and its README says so.

## The run-mode header

The first output of a notebook is a three-line header from `jev_cookbook.style.run_header`. It names
the [run mode](glossary.md#run-mode), the model for the two modes that involve one, and N, the number of examples
the run covers. In a recipe the header is written from the backend itself, so it cannot disagree
with what ran. The four forms, with a recipe number, title and N filled in as an example:

```text
Recipe 01: Sentiment classification
Mode: offline replay of synthetic fixtures, pipeline check on a fixture sample of 20 examples
Metrics in this run are checks that the pipeline works. They are not Jev results.
```

```text
Recipe 01: Sentiment classification
Mode: offline, scripted backend, pipeline check on a fixture sample of 20 examples
Metrics in this run are checks that the pipeline works. They are not Jev results.
```

```text
Recipe 01: Sentiment classification
Mode: offline replay of recorded fixtures
The answers were captured from real Jev calls to model <model string the API returned> on <YYYY-MM-DD>. Any numbers below describe only that recorded sample of 20 examples.
```

```text
Recipe 01: Sentiment classification
Mode: live
Calls are being made now to model <model string>. Any numbers below describe only the 20 examples in this run.
```

If you see the first or second form, the next section applies to every number below it.

## Why synthetic metrics are pipeline checks

In a `synthetic` or `scripted` run, the answers were not produced by a model. An accuracy, a
routing count or a confusion matrix then measures the recipe's own plumbing: that the state is built,
the questions are asked, the answers are read, the rule in Python holds, and the evaluation code adds
up. That is worth knowing, and it is why a recipe can run in CI. It says nothing about how Jev
behaves, because Jev took no part: the numbers come from answers someone wrote, some deliberately
wrong. The notebook prints a short `check` note next to such a number, and the header says so in its
last line ([CONTRIBUTING.md](../CONTRIBUTING.md), section 2).

Where the cookbook describes what Jev does, it describes it from the documentation, with a link:
for example that a question returns typed answers and probabilities
([S02](https://docs.typesafe.ai/primitives)), or how confidence follows from the probabilities
([S03](https://docs.typesafe.ai/confidence)). It makes no statement about Jev's quality, latency or
cost. A statement like that is allowed only when it comes from recorded inference on a held-out set,
with the model version stated.

## What "not measured live" means

A recipe's README says **not measured live** when no real Jev call was made for it. It is a plain
statement of fact, not a warning that something is missing. It means:

- every number in the notebook is a pipeline check;
- the recipe teaches the pattern (the typed question, the rule Python enforces, the way to evaluate
  it), and it does not tell you how Jev scores on this task;
- if you want that, run the recipe live yourself on your own data.

A recipe that does carry recorded fixtures states, for every number it reports, the model string the
API returned, the capture date and N. Those numbers describe that sample and nothing wider: not
Jev's quality in general, and not latency or cost unless those were measured and recorded.

## What the recipe guard checks about section 2

[CONTRIBUTING.md](../CONTRIBUTING.md), section 2, is a rule about meaning: no notebook, README or
pull request may state or imply anything about Jev's quality, latency or cost except as measured on
N examples with the returned model version and capture date. No test can judge meaning, so a green
guard is **not** a guarantee that a recipe is honest. `tests/test_recipe_guard.py` enforces a
floor, built only from what is decidable from the files. Each check below runs over every
published recipe and the template, and its failure message points here.

| Check | A recipe fails it when |
| --- | --- |
| `reported_provenance_matches_fixtures` | The mode the committed output reports (the `Mode:` header, a `Provenance:` line, the measured cell's offline disclosure, a `Captured:` line) is not the provenance the stored answers carry. All-synthetic fixtures must report `synthetic` and the disclosure. Recorded fixtures must report `recorded` and state exactly the model and the capture dates the fixtures carry, in both directions: the header says `on D` or `between FIRST and LAST`, every `Provenance: recorded` line names that model (and, per answer, one of those dates), the `Captured:` lines list exactly those dates, no other `jev-N.N.N` model string appears in the output, and no pipeline-check label does. A date or a model the output states beyond the fixtures', or a line of those forms the check cannot read, is a failure, as is a missing one. A header, a provenance line or a fixture the check cannot read is a failure, not a pass. |
| `readme_states_fixture_provenance` | The README's `**Mode:**` line names another mode than the fixtures carry, a recipe with no live run never says "not measured live", or a recorded recipe's README omits its model or capture dates, or states a date or a `jev-N.N.N` model string the fixtures do not carry. The mode must be the first word after `**Mode:**` (`synthetic`, `scripted` or `recorded`); only the first `**Mode:**` is read. |
| `metric_output_lines_carry_pipeline_check` | In a synthetic or scripted run, a committed output line names a metric (coverage, accuracy, risk, precision, recall, F1, nDCG, agreement, AUC, MRR, Brier, error rate, hit rate) and prints a decimal or a percentage without `(a pipeline check, not a Jev result)` on the same line. It reads the printed line, so `{x:.2f}` versus `{x:.4f}`, an aligned spec, or a format hoisted into a variable does not change the result, as long as a metric word is on the same line as the number: an aligned table whose header names the metrics and whose rows carry only numbers, a word on one line and its number on the next, and a metric named by none of the words above are not seen. |
| `prose_quantities_are_printed` | The README or a notebook markdown cell quotes a percentage or decimal next to a metric word, a price, a latency or a throughput, and no committed output prints that number (or, for a metric, the recipe's own tests type it). A quote of `0.92` is backed by a printed `0.9167`; `97.4%` by `0.974`; `1,250` by `1250`. Risk and accuracy back each other, but only through a printed rate: a quoted risk or accuracy is also backed by one minus a decimal (two or more places, between 0 and 1) or by 100 minus a percentage that was printed on a line naming accuracy, risk or error rate, so a printed `accuracy 0.9474` backs a quoted risk of `0.0526`, and a printed confidence or a count does not. A printed percentage also backs its fraction. A price or a latency is backed only by a printed price or latency, so a printed sample size does not back "180 ms". A price, latency, throughput or seconds figure, and a quoted fraction backed through a printed percentage, counts only when its number and unit are on the same committed output line, so `180` ending one line and `ms` opening the next back nothing. A quoted percentage is backed only by a printed percentage (its number and `%` on one committed output line) or a printed fraction (a decimal from `0.0` to `1.0`, from the output or the recipe's own tests), so `93%` is backed by `93%`, `92.6%` or `0.93`, never by a bare count such as `rows checked: 93` or by a number with another unit such as `92.6 seconds`, `0.926 ms`, `$0.926 a call` or `0.926/s`. Only the units named here are recognised: `0.926 widgets` still reads as a fraction. A number followed by a percent sign is a percentage and never a fraction, so `0.93%` does not back `93%`; so are the same number after two or more spaces (`0.93  %`), with a full-width `％` or a per-mille `‰`, or with the word `percent`, `per cent` or `pct` (`0.93 percent`). A slash excludes a fraction only when it starts a rate unit: `/s`, `/sec`, `/second`, `/min`, `/minute`, `/h`, `/hr`, `/hour`, `/day`, `/ms`, `/req`, `/request`, `/call`, `/tok`, `/token`, `/sample`, `/query`, `/item` and `/1k`, with their plurals, in either case, and `/sec²` ends its unit too. `0.93/s` and `0.93/day` back nothing; `0.93/step` is not a rate unit and still reads as a fraction; `precision/recall: 0.93/0.91` still supplies both fractions. A digit run glued on its left to an ASCII letter or an underscore, with its thousands-group and decimal tails (`v1.93`, `x1,250`), is part of an identifier and is read by none of these routes (see the limits list below): `run_93`, `e4b7a93`, `sku93ms`, `sku1.93%` and `v1.93` back nothing, while `180ms` is still a latency. The quote side reads only an ASCII `%`: prose written `93 percent`, `93pct` or `93％` is never read as a quote, so a figure written that way is not checked (not changed here). Signs are ignored (`-0.93` reads as `0.93`) and a fraction needs its leading digit (`.93` is not read). A duration is read as a claim about Jev only when its sentence says latency or response time, or says slow, fast, speed or takes together with Jev, the model, the API, inference or a live run; "the notebook takes about 2 minutes" is not. A quote is read when it sits next to the metric word through only a connective ("is", "of", "at", "reaches", "about" and a few more). A markdown link is read as its text, in prose and in a table cell: `[accuracy](glossary.md#accuracy) is 93%`, ``[`accuracy`](glossary.md)``, `[accuracy][g]`, `[accuracy][]` and a `[accuracy]` that has a `[accuracy]: url` definition all quote `93%` next to `accuracy`, and the link target is never read. An image's alt text (`![alt](p.png)`) is not unwrapped: its target is dropped and `![alt]` is left as it was. A markdown table is read too, in the README and in a notebook markdown cell, with or without outer pipes, inside a blockquote (`> | ... |`) and inside a list item: a table starts at a line with a pipe whose next line is a dash delimiter row, and every line after that, up to a blank line or the start of another block (a heading, a fence, a list item, a thematic break, a block-level HTML opener of GFM's HTML block types 1 to 6 such as `<div>`, `<p>`, `<table>`, `<pre>`, `<script>`, `<!--`, or a line at another blockquote depth, each of these only for a line with no pipe; an inline-tag line such as `<span>note</span>`, `<sup>` or `<b>` opens no block and does not end the table), is a data row. A data row is read cell by cell, and each cell takes as context the header of its column, the first cell of its row (the label) and any other cell that is itself a metric name (a metric noun with at most two short qualifier words, `accuracy`, `top-1 accuracy`, `error rate`), so `\| accuracy \| 93% \|` quotes `93%` next to `accuracy` and is checked by the same pools as prose. A metric name in any cell counts, so `\| jev \| accuracy \| 93% \|` and `\| 93% \| accuracy \|` are read, but a cell that only ends in a metric word does not, as in prose (`\| threshold \| 0.65 \| raises coverage \|` quotes nothing); a metric word in the column header counts for the cells below it, so a transposed table (`\| model \| accuracy \|` over `\| jev \| 93% \|`) is read; a bare number under a header that names its unit (`value (%)`, `latency (ms)`, `latency (s)`, `price ($)`, `rate (calls/s)`) is read with that unit, so `\| metric \| value (%) \|` over `\| accuracy \| 93 \|` quotes `93%`; and a unit in a cell of its own (`\| accuracy \| 93 \| % \|`) is joined to the number before it. A unit in the row label is applied the same way (`\| accuracy (%) \| 93 \|` quotes `93%`, and `\| accuracy (%) \| 0.80 \|` quotes `0.80%`, which a printed fraction `0.80` does not back); the header's unit comes first. A unit is applied to a bare number only: a cell that already carries a unit keeps it. A bare number under a header or label that names no unit has no unit and is not a quote. Inline HTML tags in a cell are read as spaces (`accuracy<br>(%)` is `accuracy (%)`), and a figure in a header row is read once, as prose, not again for each row below it. An HTML `<table>` in the README or a markdown cell is read the same way and taken out of the prose. A table that a `</table>` ends is read wherever its `<table>` sits on a line (`<div><table>`, text before it, a list item's table at any indentation, a blockquote) and up to that end tag, across a blank line inside it; the nearest `<table>` before the end tag opens it. A `<table>` with no end tag is read only at the start of a line (after any indentation and blockquote markers) and ends at the first blank line, so an unclosed table drops the rows after that blank line, and a `<table>` mentioned in a sentence, or in backticks, is just prose and hides no paragraph after it. A table in a code fence is not read. Text an HTML table holds outside its cells (a sentence between a bare `<table>` and a later `</table>`, text before its first row or between rows) is ordinary text and is read as prose, as GitHub shows it. Its column headers are the last row of its `<thead>` (its cells may be `<th>` or `<td>`) or, with no `<thead>`, the first row with a `<th>` cell and no other non-empty cell (an empty `<td>` corner is allowed); empty rows, a title row spanning the table and every row above the header are passed over, every row below it is a data row, `<th>` or `<td>` cells alike, and a `colspan` repeats its cell so the columns stay in place. A line with no pipe inside a table (a filler line, an inline-tag line, a wrapped sentence) is not made a row: it stays in the prose, joined with the lines around it, so a sentence that wraps under a table is read whole, and it does not end the table, so it hides no row below it. Only the delimiter directly under the header counts: a later row of dashes is an ordinary data row. The two lines' cell counts are not compared, so a delimiter of another width still starts a table, and a table indented four or more spaces is read as a table, including one that GFM shows as an indented code block: the guard reads more rather than hide a figure. What is not read: a cell with several figures reads only the one next to the metric word (`0.93 / 0.91` under `precision / recall` quotes `0.93`); a figure split across cells other than by a unit in its own cell (`\| 0 \| .93 \|`) is not one figure; a header unit other than the ones named above is not applied; a second header block inside one table, and an HTML table nested in another one (only the innermost is read, the rest stays prose), are not told apart; one figure under two metric words (a column header and a metric-name cell, or two metric-name cells) is quoted once for each, which can only add a flag; a metric word kept only in prose around the table is not context for it; and a lone `\| accuracy \| 93% \|` with no delimiter row is not a table (GFM shows it as paragraph text), so it takes the prose path, where a pipe is not a connective, and is not read. |
| `no_unhedged_quality_claim_about_jev` | In a synthetic or scripted recipe, a README or markdown sentence has Jev or the model as the subject of an evaluative adverb or adjective (correctly, reliably, well, accurate, fast, cheap, right) or says it outperforms something, and the sentence has no negation, hypothetical or attribution ("not measured live", "would", "according to", "TypeSafe's notes say"). Naming a source is not a hedge: "TypeSafe's Jev judges these correctly", a link to the docs and a cited `(S07)` do not excuse a sentence, only a verb of saying (`says`, `said`, `according`) does. The span from Jev to the adverb may cross a decimal point or a version number ("Jev handles 97.4% of these messages reliably" is flagged). A sentence here is a heading, a table row, a list item (with its wrapped lines) or one sentence of a paragraph: a hedge word in a neighbouring bullet, or in the heading above, does not excuse it. The failure message prints the sentence. |
| `synthetic_output_prints_no_token_count` | In a synthetic or scripted run, a committed output line, in any cell (the measured cell included), prints a number as a token count: "262k tokens", "1,200 input tokens", "a 64k-token request", or a token field with a value such as `input_tokens: 1200`. Nothing an offline run computes is a token count, and a character or byte count is not one. A field printed as `None` or `not measured`, and prose about authentication tokens with no number in front of the word, pass. An in-fiction count printed as "3 tokens revoked" fails, so say "3 credentials revoked". It reads committed output only, and a count spelled in words passes. A recorded run is not checked here. Known limits. Not seen: a field named `token_count`, `tokens used: 1200`, `tokens (input): 1200` or `Tokens - 1200` (a number after the word needs `:` or `=` directly after `token(s)`); a qualifier other than input, output, prompt, completion, context or total (`1200 cached tokens`, `1200 reasoning tokens`); `1.5 million tokens`, `32_000 tokens` and `1e3 tokens`; a table whose header alone says tokens and whose cells are bare numbers. Also failed, though no token count is meant: a digit directly before `token(s)` in any sense (`step 2 token check`, `split into 12 tokens`), a credential value that starts with a digit after `token:`, `max_tokens=256`, `n_tokens: 12`, and a summed `input_tokens=0` over unreported requests (print `not measured`). A digit glued to a word (`sha256 tokens`) passes. |

A fabricated "97.4% accuracy, 180 ms median latency, $0.0004 a call" fails
`prose_quantities_are_printed` in the README and in a notebook cell alike.

`prose_quantities_are_printed` excludes two things from the pool of numbers a quote may be
backed by: audit lines and hash-like tokens. The first is a line starting with the `JEV_REQUEST_AUDIT ` prefix (the audited route's
ledger line, #213, [backends.md](backends.md#actual-calls-and-distinct-requests)) — from **both** of the
pool's sources, not only the one. The direct source is committed output: any line a code cell
prints starting with the prefix. The second is the recipe's own `tests/*.py` text (CONTRIBUTING.md
section 6's "a test re-derives it" route is a second way a quoted figure enters the pool), where
an audited recipe pinning the ledger line as an expected value would otherwise put its hex back in
play; both sources are filtered by the one shared helper, `_without_audit_lines`. In either source,
the matched line's content is replaced by a literal `"\n"`, line by line, before the digit scan
sees it, not per cell: a cell that prints a prefixed line alongside another, genuine output line
still has that other line's own numbers counted. The line itself is kept, with only its content
replaced — that is what makes this safe: the text before the matched line and the text after it
stay separated rather than becoming adjacent, which deleting the line outright would not
guarantee. That is defensive scope for any cell of any recipe that prints the prefix, not a
description of a real audited recipe's final cell specifically — `tests/request_audit.py`'s
`audited_evidence` requires that final cell to hold exactly one statement, printing either
`backend.audit_json()` (only when exactly one backend is audited) or `audit_json(<every audited
backend, in creation order>)` (the only accepted form for a multi-backend recipe), and requires
that cell's entire **stdout** to equal the one shared audit line — stdout specifically, not
every stream the cell might commit: a stream committed as stderr in that same final cell is a
different channel this particular check does not look at, and is still just another printed line
as far as this exclusion's own digit scan is concerned. A `replay_key` is 64 hex
characters; left in the pool, one such line supplies many spurious digit runs. Measured on
`tests/test_recipe_guard.py`'s own synthetic `_real_audit_line(22)` (2,267 characters): 346 digit
runs at all lengths, 133 of them two or three digits (73 two-digit, 60 three-digit), backing 56 of
the integers 0-100 and 12 of their 21 multiples of five. A different, real line of the same
length — #375's migrated template, which is what #376 itself measured — supplied a different
count: 342 digit runs and 71 of 0-100 backed; the hex depends on the requests behind it, so the two
lines' figures do not match and neither should be read as the other's.

The second exclusion applies to both sources as well: every **hash-like token** is replaced by a
placeholder that holds no digit before the digit scan (`_without_hash_like_tokens`). A hash-like
token is a UUID (8-4-4-4-12 hexadecimal characters) or a run of at least 16 hexadecimal characters
(`0-9`, `a-f`, either case), and in both cases it must contain at least one letter, and a UUID at
least one digit as well: a replay key, a SHA-256 or SHA-1 content hash, a full git SHA, a cache
key. The token is bounded by hexadecimal characters, not by word characters, so it is found
wherever it sits on a line, including glued to `_`, a `.`, `0x` or a non-hex letter
(`cache_<sha>.json`, `0x<sha>`, `model-v2_<sha>`). Only the token is replaced; the rest of its
line stays in the pool. Two kinds of run are kept because they are quantities, not identifiers: a
run of digits alone (a 16-digit count or a long decimal, and a pure-digit dashed id such as
`20261114-0236-1000-0000-000000000042`), and the mantissa digits of a float printed in scientific
notation (`1.0416666666666667e-05`: the digits plus the `e`, with a signed exponent after them).
A run of letters only holds no digit, so it is replaced or kept with the same result for the
pool. This also takes the replay keys of a ledger the line-prefix rule cannot reach (indented, or
after a quote character) out of the pool. No published recipe's pool changes by it.

Both exclusions stay after the tokenizer rule of #542 (a digit run glued on its left to an ASCII
letter or an underscore is not read, so `180ms` is a latency but `sku93` and `e4b7a93` offer no `93`). The
tokenizer only sees what follows an ASCII letter, so it does not replace them: a digest that begins with
digits has its first run in front of any letter, and the audit-line rule removes the ledger's other
fields (call counts and the like). Measured over the 56 published recipes and the template with the
rule in place, switching off the hash-like rule re-admits 2 occurrences, and switching off both
re-admits 671 (the audit lines' small integers). The tokenizer rule itself removes 4,450 digit runs
from each of the metric and rate pools, in all 57 recipe directories (mostly metric names and
fixture ids such as `F1`, `t01`, `v1`, `bid_1`), adds none, and changes no recipe's findings.

Neither exclusion costs another check: the ledger's own content is verified far more strictly by
`readme_budget_note_matches_request_audit`
(see [backends.md](backends.md#actual-calls-and-distinct-requests)) — every count recomputed from
the ordered ledger and checked against `request_budget.json`, the key set against the declared
fixture inventory, and the line itself against the shared canonical form — though a `replay_key`'s
own value is pinned by this check only when the backend declares a fixture inventory; for a
backend with none declared it checks each key's form and the counts its key list implies, and
the key values are pinned by the fresh-kernel notebook check instead (see
[backends.md](backends.md#actual-calls-and-distinct-requests)). That check also reads stdout only, and not every
code cell's: it builds its scan from code cells whose source is non-blank, so a prefixed line
parked in the committed output of a blank-source code cell is invisible to it, while this
exclusion still finds and blanks that same line regardless of what the cell's source contains.
Among the cells it does scan, it requires the shared audit line to be the final one's entire
stdout and fails closed if a prefixed line turns up anywhere else among them. That is still
narrower than the channels this exclusion reads (stream output under either name, plus
`text/plain` and `text/html`), so a prefixed line delivered through one of those other channels has
its numbers excluded from the prose pool without the audited-route check ever seeing it at all.
Either way the direction is harmless: excluding a line can only shrink the prose pool, never grow
it.

### What none of this covers: the reviewer's alone

These parts of section 2 have no mechanical check. The reviewer is the only enforcement, and reads
the README and every markdown cell for them:

- A claim about what Jev does that has no number and no evaluative word ("Jev judges from the
  evidence as a whole"). The claim check above flags `Jev judges these correctly`, and passes a
  synonym ("flawless"), a plain assertion, and a claim whose subject is a model string such as
  `jev-1.13.0` rather than Jev or the model.
- An attributed quality claim ("TypeSafe says Jev is accurate"). The claim check reads an
  attribution as a hedge, but section 2 holds even when a figure is attributed to someone else.
- A true number given a false interpretation. The prose check confirms a quoted number was
  printed somewhere, not that it is the right number in the right place: a quoted `1.0000` is
  backed by any printed `1.0000`. Backing is by existence, so it is strong for a four-decimal
  quote and weak for a round one: in a recipe that prints many numbers, a fabricated two-decimal
  value is often already printed by coincidence (measured across the published set, roughly a
  third to four fifths of all two-decimal values per recipe, against a few percent at four
  decimals). The check also reads no latency written `0.18 s` or in words, no price with neither a
  cost word nor a unit of work ("Jev at $0.0004 is affordable"), and no number spelled in words.
  A quoted parameter or target ("coverage stays at 0.70 by construction") is read as a quote, so
  it must be printed.
- A high-entropy token that has no letter before its digits still enters the pool and can
  coincidentally back a fabricated figure. Since
  [#542](https://github.com/Jev-Engineering/cookbook/issues/542) the tokenizer does not read a
  digit run glued on its left to an ASCII letter or an underscore, with its thousands-group and
  decimal tails, which closes the 7-character git short SHA (`e4b7a93`), base64 and base32
  identifiers, mixed-case ids and `run_93` together, at their later digit runs. A number such as
  `v1.5` or `x1,250` is no longer read at all (main read `1.5` and `1250`); no published recipe
  prints one. What it cannot see: the first digit run of an identifier that starts with a
  digit (`3fa9c1e` still offers its `3`), a digest that is only digits, a pure-digit identifier,
  digits set apart from their letters by other punctuation (`id-42`), and digits glued to a
  non-ASCII letter (`é93`). A cell right after an id is read (`t01,0.93`, `F1,93%`), except one
  of exactly three digits, which reads as a thousands group and is masked (`t01,930`, so
  `F1,100%` no longer backs 100%). Scientific
  notation keeps its mantissa and a signed exponent (`1.5e-05` gives `1.5` and `5`); an unsigned
  exponent is glued to its `e` and dropped (`1.5e5` gives `1.5`). The line-prefix rule for the
  `JEV_REQUEST_AUDIT ` line still matches only a line that starts with the prefix, so an indented or
  mid-line ledger keeps its non-key fields (call counts and the like, small integers) in the pool;
  its replay keys are removed by the hash-like rule. Widening the prefix match itself was not done,
  because a "match anywhere and blank the line" rule removes genuine numbers that share the line
  (measured in #378).
- A stale or inflated N ("20 examples" printed where the fixtures hold 22), and a header line that
  claims real measurement while the mode word is unchanged: the mode and the disclosure are
  checked, N is only required to be printed.
- A fixture-derived statistic offered as evidence about the model, such as the share of
  comparisons whose first-listed option was chosen, which offline measures only the person who wrote
  the fixtures. A fixed-order `Choice` prints no position statistic at all
  ([fixtures.md](fixtures.md#per-item-option-order); [CONTRIBUTING.md](../CONTRIBUTING.md), section 2).
  The recipe guard check `fixed_order_choice_position_statistic` now catches the named, labelled
  and printed forms in code cells and stored text output; it does not see other names or wording,
  a statistic computed inside a helper, markdown, a recipe that also shuffles, or a statistic in a
  shuffled recipe offered as evidence about the model, and those stay the reviewer's job.
- A metric that is perfect by construction, printed with its pipeline-check label and without
  saying that the fixtures or the selection force it. [CONTRIBUTING.md](../CONTRIBUTING.md), section 2,
  defines "cannot come out otherwise" and lists the three signs to look for by hand. The recipe
  guard check `metric_at_a_bound_is_explained` takes the first sign only: a metric printed exactly
  at a bound (`1.0000` or `0.0000` at any precision, `100%` or `0%`) must be explained, on its own
  output line or in the nearest markdown either side of its cell, in the words section 2 lists.
  It does not see a table whose metric names sit only in a header row, an abbreviated metric
  (`P=`, `R=`), a figure, or a line labelled as a selection step (that one is
  [recipe-template.md](recipe-template.md)'s "A number the selection forces says so"), and it
  cannot tell whether the explanation it finds is true or is about that number. The other two
  signs, a label whose every flip changes no composed outcome and a per-label score that no stored
  answer makes wrong, would need each recipe's own rule run over flipped answers, which the guard
  cannot do generically; when such a score is perfect the check reads it at `1.0000`, and anywhere
  else it stays the reviewer's.
- A composed coverage, accuracy or risk that a Python check dominates (it fixes the outcome of most
  of the rows counted as answered), reported with no split over the rows whose outcome the model's
  answer decided, no decision-level comparison with its baselines, or a baseline figure that cannot
  move and is not said to be fixed ([evaluation.md](evaluation.md#rules-with-a-deterministic-branch)).
  The rule binds new recipes. Issue #366 tracks the audit and fixes for published recipes.
- A prose quantity about the committed structure written as a word ("nine leaves"). The prose check
  reads digits, so the reviewer reads the number words in the README and every markdown cell and
  checks each against the committed data: such a quantity is asserted by a test, whatever spelling
  the number uses, or printed by a committed cell as that very number
  ([CONTRIBUTING.md](../CONTRIBUTING.md), section 6). The rule binds recipes written or touched
  after it; the published recipes predate it, and #367 sweeps the phrases that are neither printed
  nor pinned.
- A sentence that misdescribes the notebook's own committed output ("each misses one record",
  "every answer is on the correct side of its threshold") without quoting a number the output did
  not print.
- A count with no decimal, such as `15 of 15`, which is not a metric line to the label check.
- Any statement in a pull request description or comment: the guard reads files, not pull requests.
- A quality, latency or cost figure attributed to TypeSafe or a third party that the check above does not
  see (it quotes no number beside a metric word, a price or a latency). Section 2 forbids
  it without the same recorded, held-out evidence.

### The older metric-line checks

`validation_lines_carry_selection_and_check` and `metric_lines_carry_check` look for a `print(`
that spells a rounded-float format (`{x:.4f}`, or aligned, `{x:>13.4f}`) beside the word
"validation" or a metric word. They cover that one formatting convention. The validation check
also follows a float formatted one line up, in a string the `print(` interpolates, and takes the
word "validation" from the call or from a string literal of that string; the other does not follow
a hoisted format. A metric printed through a helper, `round()` or `%` formatting, a nested
precision (`{x:.{p}f}`), a printer that is not literally `print(`, and any prose are outside them.
The validation check also does not see a validation line whose word reaches it only through a loop
variable or a name bound to `"validation"`. That region is not empty: when this was written, 26
committed `print(` lines of that shape (a rounded float inside a `for` over a literal that holds
`"validation"`, the word reaching the line only through the loop target) sat in 12 cells across 8
recipes. Twenty-five of them carry both labels, because the loop's own tuple supplies the label the
`print(` interpolates, so it is the author's care and not this check that holds them. One does not:
recipe 39's `evaluation-t86`, which has `{check}` and no selection label (#363).
Their existence is not evidence that section 2 is enforced;
`metric_output_lines_carry_pipeline_check` is the check that reads what was printed.

### Ideas considered and rejected

- A notebook that says `recorded` must have a non-synthetic response: every recipe, the template
  included, says `recorded` in its prose, to state what a recorded recipe would add. The structural
  form above compares what the output reports with what the fixtures carry.
- Any evaluative word in a sentence that mentions Jev: most of those sentences are disclosures that
  name accuracy, cost or latency in order to deny them, comparisons between a recipe's own baselines
  on its own fixtures, or quotations of TypeSafe's documentation. Only the narrow form above is
  checked.
- A warning the author answers in the pull request: a recipe pull request can change only its own
  folder, so it has no place to answer one.

## The live path

Three things are needed: the SDK (`pip install -e ".[live]"` from a checkout), `JEV_COOKBOOK_LIVE=1`
and `JEV_COOKBOOK_LIVE_MODEL`, and the key in the environment variable `TYPESAFE_API_KEY`. The key
is read from the environment when the backend is built, and nowhere else. Never put it in a
notebook, a fixture or any committed file. The setup, the model rule and every error message are in
[live.md](live.md#opt-in); what follows is the part that protects you from running up calls by
accident.

### The budget guard

A live backend counts every attempt it sends and refuses to send more than a limit you set
(`JEV_COOKBOOK_LIVE_MAX_REQUESTS`, default 25; or `max_requests=` when you build the backend
yourself). The next attempt past the limit raises `BudgetExceeded` before anything is sent.
Retries count against the limit, so a limit of N can give fewer than N responses. The guard belongs
to one backend object: starting a new one starts a new count, so keeping a running total across runs
is up to you, and a notebook with two backends has two budgets (a recipe's README cap is the
largest single backend; what it spends is the sum, declared once in `request_budget.json`). The backend's `ledger()` gives a plain record of what was sent, with no key and no
state in it ([live.md](live.md#budget-guard)).

### The recorder

`record` runs requests through a live backend and writes the answers into a recipe's
`fixtures/responses.json`, so that later runs can replay them offline:

- the file is the same one the replay backend reads, with provenance `recorded`, the model string
  the API returned, and the date;
- it merges: a request already in the file is skipped without a call, and a different answer for
  the same request is a conflict, not an overwrite;
- every answer is written as soon as it arrives, so an error later in a run keeps what was
  already received;
- pin a versioned model such as `jev-1.13.0` when you record, not an alias. The recorder accepts an alias
  and does not stop you, so the person recording must not use one: an alias moves when a release
  ships, and a recording made through it may not be reproducible ([live.md](live.md#model)).

A recorded fixture contains the answers and their provenance, never the state
([live.md](live.md#what-is-and-is-not-logged)). A recording is a deliberate act by a
maintainer with a key. The notebook executor (`tools/execute_notebook.py`) never runs live and removes
`JEV_COOKBOOK_*` and `TYPESAFE_*` from the kernel it starts, so a committed notebook cannot hold a
live result by accident ([recipe-template.md](recipe-template.md#executing-a-notebook)).

## Long-context workloads

A long-context study needs inputs of a chosen size, and a text of thousands of characters does not
belong in `inputs.jsonl`, where a reviewer has to read every line. Keep the recipe for the text in
the example and generate the text:

- `fields` holds the parameters, for example `{"seed": 7, "target_characters": 2000}`, and
  whatever else decides the text (the position of an evidence passage, which distractors are
  included).
- The recipe's `helpers.build_state(fields)` builds the state from them. The notebook and the
  recipe's tests call that same function ([fixtures.md](fixtures.md) describes `fields` and
  `build_state`).
- The replay key is a hash of the state `build_state` returns, so it follows from `fields` alone.
  It is stable for a given seed when `build_state` depends on nothing but `fields`: the example
  below hashes `"<seed>:<index>"` with SHA-256 for each sentence, so no clock, environment
  variable or interpreter setting enters the text.

The test below pins the replay key for one seed, shows that another seed and another length each
give a different key, and shows that the row a recipe would commit stays short. In a recipe,
`build_state` lives in `helpers.py`; replace the pinned key with the one your own `build_state`
gives for the committed seed, after checking that it is the text you meant.

```python
import hashlib
import json

from jev_cookbook import Noul, replay_key

WORDS = ("ledger", "invoice", "shipment", "warranty", "renewal", "audit", "tariff", "carrier")
QUESTIONS = {"renewal": Noul(instructions="Does the document mention a renewal?")}


def build_state(fields):  # in a recipe this lives in helpers.py
    seed, target = fields["seed"], fields["target_characters"]
    sentences, size, index = [], 0, 0
    while size <= target:
        digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
        sentence = " ".join(WORDS[b % len(WORDS)] for b in digest[:8]) + "."
        sentences.append(sentence)
        size += len(sentence) + 1
        index += 1
    return {"document": " ".join(sentences)[:target]}


def test_the_replay_key_is_stable_for_a_seed():
    fields = {"seed": 7, "target_characters": 2000}
    state = build_state(fields)
    key = replay_key(state, QUESTIONS)
    assert len(state["document"]) == 2000
    assert build_state(dict(fields)) == state
    assert key == "e02f7cf95ab3d7f540cfe056b94f9e437a739bc2494a64d86fc694eba4e642c9"
    assert replay_key(build_state({**fields, "seed": 8}), QUESTIONS) != key
    assert replay_key(build_state({**fields, "target_characters": 2001}), QUESTIONS) != key
    row = json.dumps({"id": "e1", "split": "test", "fields": fields, "replay_keys": [key]})
    assert len(row) < 300 and state["document"][:20] not in row
```

To report how large a generated text is, use
[`context_size`](vision.md#context-size-and-the-comparison-table): it returns characters and
UTF-8 bytes, which are not tokens. The token count of a request is the `usage.input_tokens` of a
recorded response, and the limits that apply are in [live.md](live.md#context-limits). A character
count or an offline run does not demonstrate a measured 262k-token inference
([multimodal-track.md](multimodal-track.md#what-an-evaluation-must-show)). Report latency, input
tokens and cost only when they were measured and recorded, with the model, the capture date and N,
as section 2 of [CONTRIBUTING.md](../CONTRIBUTING.md) requires.
