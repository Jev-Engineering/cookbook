# Check a learner’s explanation twice

Beginner · [All labs](README.md) · [Notebook](teach_back/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/teach_back.py)

A learner explains how to find the median of 2, 4, 8 and 10. At one point they
ask, “Do I average those two?” A tutor who checks off the step now might miss
what the learner says next.

```sh
python -m jev_cookbook.labs teach_back --compare
```

## Follow one point at a time

Each new sentence joins the full explanation. The first call asks two
`Score` questions. Does the learner explain how to order the numbers? Do
they know how to handle an even count? The levels run from 0 for missing or
wrong through 1 for tentative to 2 for clear. A weighted average of those
levels can fall between them.

Python records the first score of at least 1.75 in `first_pass_on`. To earn
a check in `confirmed_on`, a point needs two such scores in a row. A lower
score resets just that point. Confirmed points leave future requests.

| Update | Sorting in both runs | Even count by default | Even count in the challenge |
| --- | --- | --- | --- |
| 1 | 1.8 | 0.1 | 0.1 |
| 2 | 1.8, confirmed | 1.0 | 1.0 |
| 3 | Already confirmed | 1.9 for stating the rule | 1.9 for asking the question |
| 4 | Already confirmed | 1.9 for getting 6 | 0.2 for picking 4 |

Both runs make four calls. Add `--trace` to inspect their scores.
The offline script deliberately overrates the
question on update 3. A single passing score would have checked off both
steps by then. Waiting one more update leaves `even` open in the challenge,
so the tutor knows what to ask about next.

## When Jev judges a line differently

The two explanations differ in the learner's words. In the challenge the
learner asks whether to average and then says “pick 4.” Everything before
that is the same. What varies is the learner's reasoning, which is the input.

Python passes a point at 1.75 or above on a 0 to 2 scale, and confirms it
only after passing twice in a row. Python does not check the arithmetic. The
score describes how clearly the reasoning is explained.

If Jev scores a wrong answer as clearly explained, the rule accepts that
score. Read what the learner actually claimed. A pass for a wrong answer is
a finding about the judgment, and it is worth noting in your own review.

## Try it

Change `streak[name] == 2` to `streak[name] == 1`. Both runs now stop after
three calls. The tutor never sees the worked example.

Two scores on overlapping text can repeat the same error. A check means
the explanation met this rule, and a learner may still need more practice.

## Sources

[TypeSafe’s Intelliprompter](https://docs.typesafe.ai/cookbooks/intelliprompter)
inspired the growing transcript and the questions for unfinished points.
The exercise uses the convention in Python’s
[`statistics.median`](https://docs.python.org/3/library/statistics.html#statistics.median),
where the middle values 4 and 8 average to 6.
