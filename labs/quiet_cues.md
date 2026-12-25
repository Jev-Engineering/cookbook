# Leave room for the crowd

Beginner · [All labs](README.md) · [Notebook](quiet_cues/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/quiet_cues.py)

Riverside has tied the game at forty. The producer has two approved lines and a
choice to make during each break. Would the audience rather hear a recap or the
fans?

```sh
python -m jev_cookbook.labs quiet_cues --compare
```

## Follow the microphone

Python counts words with `split()` and removes lines that exceed the producer's
limit. If at least one fits, `Choice` weighs the remaining lines against
`silence`. The winning option needs more than half the probability to take
effect. A tie or a split vote without a majority leaves the microphone off.

| Break | Words allowed | Options | Scripted result |
| --- | ---: | --- | --- |
| Default timeout | 8 | comeback, score, silence | The comeback wins with 0.80 |
| Challenge timeout | 3 | No line fits | Python skips the call |
| Chant in both runs | 4 | score, silence | Silence wins with 0.90 |

The default makes two calls and returns the prepared comeback line. The
challenge makes one call and the commentator stays quiet through both breaks.
`details.timeout.reason` says `no line fits` and `details.chant.reason` says
`crowd selected`. Only the chant appears in that run's request trace.

## When Jev picks a different line

The two timeouts differ in one input: the word limit, 8 in the default and 3
in the challenge. The event and the lines are the same. A live run draws each
answer again, so the default timeout and the chant can each come back
differently. The challenge's timeout allows only 3 words, no line fits, and
nothing is asked there.

Python first drops every line longer than the limit. If none fit, no question
is asked. If some fit, Python plays a line only when Jev gives it more than
half the probability. When no line has more than half, the crowd plays.

The outcome shows `silence` for a chosen crowd and for a split vote alike.
`details.timeout.reason` and `details.chant.reason` say which: `crowd selected`,
`no majority` or `no line fits`. The probabilities in `--trace` show how close
a split was.

## Try it

Raise the challenge timeout limit from `3` to `4` in `run`. The line “All
square at forty.” now fits exactly. Its scripted weight of 15 beats silence's
5, so the timeout selects `score` and the call count returns to two.

The lab runs offline with authored weights. A word limit is a production rule
for this exercise. It cannot predict how long a commentator will speak.

## Source

[The CourtVision commentary menu](https://github.com/aiden-guan/courtvision/blob/581f67e82c9e271751baffb62046cee4e1e94902/courtvision/decision/questions.py#L73-L99)
keeps silence available during a stoppage.
[Its advisor](https://github.com/aiden-guan/courtvision/blob/581f67e82c9e271751baffb62046cee4e1e94902/courtvision/decision/advisor.py#L139-L165)
filters out missing material before asking. This lesson applies both ideas to
a short list of written lines.
