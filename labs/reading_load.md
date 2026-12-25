# Catch a dropped condition in a game rule

Expert · [All labs](README.md) · [Notebook](reading_load/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/reading_load.py)

Does the ferry condition still apply when the pawn moves? An editor wants
a game rule to ask the reader to track at most two ideas at once. A tempting
way to meet that budget is to forget what makes the move legal.

```sh
python -m jev_cookbook.labs reading_load --compare
```

## Follow the rule one clause at a time

Each call sees only the text so far. A separate `Choice` for each idea already
introduced marks it `active`, `background` or `unknown`. An answer without a
majority also becomes `unknown` and sends the rule for review.

| Clause | Default active ideas | Challenge active ideas |
| --- | --- | --- |
| If the ferry is running, | ferry | ferry |
| find the island marked with a star | ferry, island | ferry, island |
| and move the blue pawn there. | ferry, island, pawn | island, pawn |
| In all cases, reset the timer. | timer | timer |

Both runs use the same words. The challenge changes one scripted judgment.
Counting only the proposed ideas would let the entire rule pass.

## Check the last use

The editor supplies `{"ferry": (1, 3)}` separately. Python takes the union of
the proposed active ideas and all ideas required at each clause. That keeps
the ferry condition active through the move, counts it only once and lets it
go at the timer reset. The budget never forces an idea out.

The default returns **Split the game rule**. In the challenge, inspect
`details.history[2]`. Its `restored` list contains `ferry`, bringing the count
back to three. Both runs flag clause 3 in `over_budget`. The challenge returns
**Review the dropped condition** so the editor can check the judgment first.

## Compare a scripted control

The challenge changes one scripted judgment: at clause 3 the ferry is no longer
marked active. That is a scripted control, not an input change. A live run of
either case sends the same four requests whatever Jev answers, because each
request depends only on the clauses read so far. Jev's judgments are drawn
afresh, so a live run does not test this scripted drop unless Jev's own answers
make it.

Python counts a judgment only when its probability is above 0.5. An answer at
exactly 0.5 is unknown. The ferry stays required through clause 3. A required
idea that is not active is restored. The outcome calls it a dropped condition
only when Jev labelled it `background` at that clause. An uncertain idea is a
review item, and it is named separately.

When Jev answers differently, read `details.history`. `restored` lists required
ideas that Python kept active. `unknown` lists ideas Jev could not decide, and
`over_budget` lists clauses where the rule keeps more ideas than the budget,
counting the required ones. Check the judgment for that clause in the trace
before trusting a restore.

## Try it

Pass `budget=3` to `run`, or change `BUDGET` in the [notebook](reading_load/notebook.ipynb).
Both lists of over-budget clauses should clear. The default rule now fits, while
the challenge still flags the premature release. The restore at clause 3 does not
depend on the budget, so the challenge still asks for review.

This offline exercise uses original scripted judgments. It checks only the
dependencies the editor supplies. The budget is a writing constraint and
cannot measure a learner's memory or comprehension.

## Sources

[AustinAWay's Working-Memory-Jev](https://github.com/AustinAWay/Working-Memory-Jev)
inspired tracking ideas as a passage unfolds. That project has a custom
license. This example uses only the general concept.
[Cornell's notes on live variable analysis](https://www.cs.cornell.edu/courses/cs4120/2023sp/notes/livevar/)
suggested checking whether an idea still has a use ahead of it.
