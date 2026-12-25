# Retire a drifting local classifier

Expert · [All labs](README.md) · [Notebook](proxy_drift/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/proxy_drift.py)

A museum labels events as remote whenever a title contains the word
“stream” or “online”. This cheap local rule acts as a proxy for a second
classifier, the teacher. A new editor starts writing “virtual tour” and
“dial in”. Which events receive a wrong label before the proxy retires?

```sh
python -m jev_cookbook.labs proxy_drift --compare
```

## Trace a missed event

Python releases the local label first. It audits the first four events,
then every other event. Each audit asks the teacher a `Choice` question
using just the title. If the winning probability falls below 0.80, the
audit contributes no evidence. Two disagreements among the last three
conclusive audits retire the proxy for the rest of the feed. The teacher
then handles every event directly and withholds uncertain labels.

| Run | Events audited | Teacher agreements | Teacher calls | Mislabeled event numbers |
| --- | --- | --- | --- | --- |
| Default | 1–4, 5, 7 | 4 of 6 | 11 | 4, 5, 7 |
| Challenge | 1–4, 6, 8, 10, 12 | 8 of 8 | 8 | 4, 5, 7, 9, 11 |

In the default run, event 7 triggers retirement. Its video-only sketch
club has already gone out as onsite. The five remaining teacher calls
serve visitors directly. Moving the audit one place in the challenge
skips every new remote title. The proxy stays active.

The independent attendance register reveals a second problem. The Online
Gallery in event 4 is a physical room in the East Wing. Both classifiers
say remote. Even auditing that event misses the shared error. Python
consults the register only after serving the stream.

## Compare the teacher's answers

The challenge moves the audit schedule. It audits even events after event 4 instead of odd ones. The stream and the scripted teacher weights stay the same. A live run of the challenge can ask the teacher about different titles, since the audit schedule decides which titles are checked. Jev's answers are drawn afresh in either case.

Python releases a title through the proxy until two audited mismatches fall in the last three scored audits. Unsure audits do not count. After the switch the teacher answers every later title. A teacher answer below 0.80 is not scored. After the switch it is withheld rather than guessed.

When Jev answers differently, read the withheld count in the outcome first. Then read `details.history`. `released: None` marks a withheld event, `teacher` shows the answer for each checked or teacher-served event, and `audit` says which events were checked. Errors compare the released label with the attendance register, not with the teacher, so a teacher answer and an error can disagree.

## Try it

Add `"virtual"` to `REMOTE_WORDS`, the module setting that `proxy` reads. The
[notebook](proxy_drift/notebook.ipynb) does this with `temporary` and restores
the words afterward. Then rerun the comparison. The
default now catches events 5 and 9 locally. The disagreements at 7 and
11 still retire the proxy, but the switch comes four events later.

The teacher and register are synthetic and run offline. Periodic sampling
makes this failure repeatable. In a real feed, compare randomized audits
across event types and keep independently checked examples.

## Source

[Understudy’s demotion simulation](https://github.com/Endgame-Labs/understudy/blob/de2c5347f65f2a8f1f7fbd1811ce21ce94720850/examples/demotion_sim.rs)
inspired the rolling audit window and the count of errors reaching users
before a local model loses permission to serve.
