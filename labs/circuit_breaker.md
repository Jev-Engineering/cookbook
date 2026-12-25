# Guard a circuit breaker against late advice

Advanced · [All labs](README.md) · [Notebook](circuit_breaker/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/circuit_breaker.py)

Nine of ten health checks on a thumbnail service timed out. A circuit breaker
can pause ordinary traffic by opening the circuit. When the service looks
healthier, should a recommendation to send one test request still count if
it sat in a queue?

```sh
python -m jev_cookbook.labs circuit_breaker --compare
```

## Follow one probe

Each of the four `Choice` calls recommends `open`, `probe` or `hold`.
Python records the sample tick and breaker revision before asking. It requires
a winning probability of at least 0.70 and owns the following checks.

| Tick | What arrives | What the breaker does |
| --- | --- | --- |
| 0 | Open with 0.91 probability | Pause traffic until at least tick 3. |
| 1 | Probe with 0.82 probability | Keep waiting for the cooldown. |
| 3 | A copy of the tick 1 advice | Reject it. Samples expire after one tick. |
| 3 | A fresh probe recommendation | Reserve ticket 2 for one request. |
| 4 | Another recommendation to probe | Keep the first request in flight. |
| 5 | A result for ticket 2 | Retire the ticket and advance the revision. |

The default probe succeeds and returns `Breaker closed`, so traffic may resume.
In the challenge the probe fails, leaving `Breaker open` with `retry_at` set
to 8. Both runs ignore a duplicate success for ticket 2. Both reject a copy
of the tick 4 recommendation even though it is recent. Its revision predates
the result. The `probe_ticket` field identifies the ticket used in this run,
even after the request finishes.

## Compare live advice

The challenge changes only the simulated probe result, which is a local service
outcome. It is not a judgment. A live run of either case sends four requests,
and the first is always the same. Each later request carries the breaker phase
that earlier advice produced, so later requests can differ. Each recommendation
is drawn afresh, so it can differ from the scripted one in either case.

Python accepts advice only for the current revision, sampled within one tick,
with a winning probability of at least 0.70. A probe starts only after the
cooldown and only when no ticket is in flight. A result counts only for the
ticket it names.

When Jev answers differently, read `details.events` in order. `invalid sample
age` and `outdated revision` mean the advice was too old, not necessarily wrong.
`uncertain` means the winning weight was under 0.70, so no change was made.
`probe in flight` means a second probe was held. In the trace, check each
`state.phase` and the probability the request returned. If a live run stops with
`budget exhausted`, the lab returns no outcome. The stop report's
`partial_trace` lists the requests that were sent before it.

## Try it

Change `COOLDOWN` from 3 to 5 and compare again. The last new advice arrives
at tick 4, so neither run starts a probe. Both end open with no probe ticket.

This offline simulation processes scripted events one at a time. It simplifies
recovery to one successful probe and sends no traffic. Concurrent workers
would need to reserve the ticket atomically.

## Source

The [Datadog Labs Reflex controller](https://github.com/datadog-labs/reflex/blob/7db760fa21f23d48bac086fcb81f20b0b309c36e/crates/reflex-sim/src/jev.rs#L244-L390)
inspired the separate checks for evidence age, controller revision and probe
ownership. Its recovery rule requires five consecutive probe successes.
