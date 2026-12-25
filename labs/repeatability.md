# Compare repeatability with accuracy

Advanced · [All labs](README.md) · [Notebook](repeatability/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/repeatability.py)

A telescope club sends two notices. The Friday event has moved and guests
should bring binoculars. Thursday stays on schedule and the club supplies the
gear. Can a stricter cutoff make reminders more consistent while making more
of them wrong?

```sh
python -m jev_cookbook.labs repeatability --compare
```

## Score the reminders

Each request pairs a `Choice` about the date with a `Noul` about bringing
gear. Python checks whether the probability of `moved` or the value of the
`Noul` **exceeds** the cutoff. Equality counts as no. The answer key stays
outside the requests.

| Notice and question | Expected | Three scripted readings | Above 0.50 | Above 0.75 |
| --- | --- | --- | --- | --- |
| Friday date moved | Yes | 0.45, 0.52, 0.63 | No, yes, yes | No, no, no |
| Friday bring gear | Yes | 0.65, 0.71, 0.69 | Yes, yes, yes | No, no, no |
| Thursday date moved | No | 0.10, 0.15, 0.17 | No, no, no | No, no, no |
| Thursday bring gear | No | 0.82, 0.83, 0.87 | Yes, yes, yes | Yes, yes, yes |

Compare all three unordered pairs within each row. The first row has two
disagreements at the default cutoff because its single no pairs with both
yeses. For accuracy, compare each individual decision to the expected label.
All three Thursday gear decisions agree and all three are wrong.

The default has **2/12 pairs disagree** and **8/12 decisions correct**.
The challenge raises the cutoff to 0.75. Disagreements fall to **0/12**
while accuracy falls to **3/12**.

## Rescore the same readings

Two things can change a result, and they are separate here. Rescoring applies a
different cutoff to readings that were already drawn. Drawing sends the same
requests again, which gives new readings even at the same cutoff. The challenge
in this lab is a cutoff change on scripted readings. A live run of the challenge
draws new readings, so comparing two live runs does not isolate the cutoff.

Use `readings, trial = draw()` once, then `rescore(readings, cutoff=...)` for each cutoff. Rescoring
sends no request, so the request count stays the same. This guide calls each new set
of requests a fresh draw. A fresh draw can disagree with an earlier draw at the
same cutoff. Offline, the scripted readings are the same on every draw; only a live backend
gives new readings. A reading counts as yes only when it is above the
cutoff, so a reading exactly at the cutoff counts as no. A single reading cannot
be scored.

When Jev answers differently, read `details.groups`. Each group lists the yes
or no decision for every reading at that cutoff. If a change in the rate comes
from one reading near the cutoff, rescore that same draw at a cutoff just above
and below it before drawing again.

## Try it

Lower the challenge cutoff to 0.60. Friday's date crosses the cutoff once
and all three Friday gear answers clear it. Expect two disagreeing pairs and
seven correct decisions.

Each run makes six calls. Three separate offline scripts supply the readings
for identical requests. Injecting a backend sends every request to that
backend. The scripted results demonstrate the arithmetic and cannot estimate
a live model's variability. For a real comparison, save each repeat separately
and apply both cutoffs to the same readings. Reusing one response per request
key with `ReplayBackend` would guarantee agreement.

## Sources

TypeSafe's [Choice](https://docs.typesafe.ai/cookbooks/consistency_choice_cookbook)
and [Noul](https://docs.typesafe.ai/cookbooks/consistency_noul_cookbook)
examples average disagreement over possible cutoffs. This lab measures it
at two specific cutoffs and adds an answer key to check accuracy.
