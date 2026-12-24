# Route a correction before queued work starts

Expert · [All labs](README.md) · [Notebook](message_router/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/message_router.py)

An editor is drafting an introduction. Two requests for later have arrived.
The writer now replies to the **older** request with “Skip the changelog.”
Which work should start when the introduction is ready?

```sh
python -m jev_cookbook.labs message_router --compare
```

## Follow one turn

Each row takes one request. A `Choice` proposes a route and a `Noul` checks
whether the message explicitly calls for stopping the addressed task.

| Message | Route and probability | Stop | Pending work after the message |
| --- | --- | --- | --- |
| Open the introduction with a failure case. | steer 0.95 | 0.01 | None |
| After that, update the changelog. | queue 0.94 | 0.02 | changelog |
| Then refresh the index. | queue 0.94 | 0.02 | changelog, index |
| Skip the changelog. (challenge only) | interrupt 0.96 | 0.98 | index |

After three requests the default plan is **Replay changelog then index**.
After four the challenge plan is **Replay index**. Inspect
`details.naive_replay` to see the failure of an append-only queue. It keeps
both accepted jobs even after the writer retracts the first.

## Resolve the target

The interface supplies a stable message ID and an optional `reply_to`.
Python looks up the exact pending text before asking the questions. Every
route needs probability at least 0.90. Steering and queueing also require
a stop score at most 0.10 and cannot edit a pending entry.

An interrupt requires a stop score of at least 0.90 and a valid target.
Addressing `current` pauses the turn and holds the queue. Addressing a
pending ID removes only that entry. A stale target or uncertain decision
holds replay for review. Redelivering an identical event within the turn
cannot revive a cancelled job because Python remembers processed IDs.

## Race the worker

The [dispatch test](../tests/test_lab_message_router.py) replays both orders.
If the correction arrives first, `Start("changelog")` has nothing to claim
and leaves the index alone. If dispatch wins, the reply returns
**changelog already started** without another decision. The planner holds
the index for review and records no cancellation. Once a worker has taken a
task, a queue cannot promise to stop it.

## Try it

Pass `correction_stop=0.89` to `run`, or change `CORRECTION_STOP` in the
[notebook](message_router/notebook.ipynb). Even with the same strong interrupt
vote, the challenge should return **Review the message** and put both jobs in
`details.held`.

This offline simulation assumes one trusted sender. It previews work in
memory and never starts or stops a process. The thresholds are illustrative.
The two answers share a scripted source and can be wrong together.

## Sources

[Larkspur-Wang’s Jev router](https://github.com/Larkspur-Wang/Jev_steer_or_queue#how-it-works)
inspired the three routes and the explicit stop check.
[OpenClaw’s queued-turn cancellation](https://docs.openclaw.ai/concepts/queue#queued-turn-cancellation)
inspired tracking a pending task by ID. This exercise stores entries in
[a Python dictionary](https://docs.python.org/3.10/library/stdtypes.html#dict)
so the surviving tasks keep their insertion order.
