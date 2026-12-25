# Catch new meeting commitments

Easy · [All labs](README.md) · [Notebook](meeting_delta/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/meeting_delta.py)

Ari asks who will draft the exhibit caption. Bo replies “I will.” Then Bo asks
someone to check the numbers. Cy replies “I will.” The two promises have
identical wording. How do you capture both when the transcript service also
sends some lines twice?

```sh
python -m jev_cookbook.labs meeting_delta --compare
```

## Follow the turn numbers

Python remembers each numbered turn. For every new one, it supplies up to two
earlier turns as context. A `Noul` asks whether the **current** speaker has
definitely agreed to do a task. That distinction matters when Bo asks for help
right after making a promise.

| Window | Turns received | Turns judged | Calls |
| --- | --- | --- | ---: |
| First | 1, 2 | 1, 2 | 2 |
| Second | 2, 3, 4 | 3, 4 | 2 |
| Third | 3, 4 | None | 0 |

Python records a commitment at 0.85 or above, ignores a score of 0.15 or
below and routes the middle to review. The default records turns 2 and 4
with scripted probabilities of 0.96 and 0.92. In the challenge Cy says
“I might have time.” Turn 4 scores 0.42 and goes to review. Both runs skip
three repeats and make four calls.

## When Jev hears a tentative reply

The two transcripts differ in one input: turn 4 is “I will.” in the default
and “I might have time.” in the challenge. The rest of the transcript is the
same. A live run asks about every turn again, so any turn can come back
differently.

Python records a commitment at 0.85 or above. A score above 0.15 and below
0.85 goes to review, and a score of 0.15 or less is ignored. A replayed turn
is recognized by its number and costs no request.

The plain CLI prints only the count, and the count does not show what is
waiting. Use `--json` to read `details.review`, then read those turns in
context before you decide.

## Try it

Call `run(replay_last=2)`, which replays the last two turns as one more
window. The repeat count rises from three to five. The
[notebook](meeting_delta/notebook.ipynb) runs it.

This offline script uses invented dialogue and answers. Each turn needs a
stable number. A correction or a previously unseen older turn raises an error
so you can rebuild from the ordered transcript. A promise repeated under a
new number gets a fresh decision.

## Source

[daiki-beppu’s live mind map updater](https://github.com/daiki-beppu/live-mindmap/blob/68ff1a53afcd68bc8e7d73b0dd208e2965410f6f/server/src/routedDiffUpdater.ts#L7-L60)
separates fresh utterances from earlier context. This exercise applies that
split to a list of commitments and keeps uncertain replies available for review.
