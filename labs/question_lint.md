# Check a draft question before you ask it

Beginner · [All labs](README.md) · [Notebook](question_lint/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/question_lint.py)

An editor wants to route a pitch to the notice or profile section. The sample
pitch reads “The footbridge reopens to pedestrians on Friday.” Can the editor
get a useful answer from the proposed question?

```sh
python -m jev_cookbook.labs question_lint --compare
```

## Read the question as data

Python checks for blank instructions, missing descriptions and duplicate
descriptions. If these checks pass, it puts the draft `Choice` in
`state.draft` beside the sample. The request contains three `Noul` questions
about potential defects. The editor gets a review without assigning a section.

| Does the draft have this problem? | Default | Challenge |
| --- | ---: | ---: |
| It asks for multiple decisions (`bundled`) | 0.04 | 0.96 |
| It needs facts missing from the pitch (`unsupported`) | 0.08 | 0.92 |
| More than one section fits the pitch (`overlap`) | 0.06 | 0.06 |

Each number is the scripted probability of **yes**. In this exercise, Python
flags a defect at 0.80 or above and clears it at 0.20 or below. Values in
between go to human review. A flagged defect takes priority and the report
keeps any remaining review items.

Both runs make one call. The default asks which section fits and passes.
The challenge adds a question about the photographer's fee. That calls for
a second answer, and the pitch gives no price. The result changes to
`revise` with both `bundled` and `unsupported` listed.

## When Jev flags a different defect

The challenge differs from the default in one input: the question also asks
for the photographer's charge. Only the draft changes. A live run draws each
answer again, so any of the three defects can come back differently in either
run.

Python checks the wording first. Blank instructions, a blank description, or
two descriptions that match after normalizing stop the draft with no request.
Then a `Noul` at 0.80 or higher is a decided defect, and one above 0.20 is
still in review. The outcome names the decided defects first and the open
items after them.

If a defect comes back that the draft does not seem to have, compare the
question text with the wording of that defect. The model sees only the draft
and the pitch. The three questions test three named defects, and a draft with
another problem can pass them.

## Try it

Set the `profile` description to the same text as `notice` in `run`. Both runs
now stop at `duplicate descriptions` and make zero calls. The check ignores
case and repeated whitespace.

This offline script supplies answers for the two examples. A pass only covers
these checks on this pitch. Test other pitches before adopting the draft.

## Source

The [wellposed semantic checks](https://github.com/suraj-phanindra/wellposed/blob/ef455035dac73acd5c5dd4806e4025196be9d1c6/skills/wellposed/scripts/semantic.mjs#L93-L132)
inspired the three review questions. Here each question uses the same
convention, so a higher probability always means more concern.
