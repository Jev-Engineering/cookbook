# Count feeder visits through an occlusion

Intermediate · [All labs](README.md) · [Notebook](feeder_visits/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/feeder_visits.py)

A branch swings across the left perch of a bird feeder. When a red bird
comes back into view, should its appearance start a new visit? A blue bird
can use the right perch at the same time.

```sh
python -m jev_cookbook.labs feeder_visits --compare
```

## Follow each perch

In a notebook, import `draw_frame` from `jev_cookbook.labs.feeder_visits`.
Compare `draw_frame()` with `draw_frame("blocked", "jay")` to see the change.

Each drawing gets one request with two `Choice` questions, one per perch.
The options are `cardinal`, `jay`, `empty` and `blocked`. Below a winning
probability of 0.80, Python marks that perch uncertain and records its
timestamp for review. A tie always takes this path.

Python checks timestamp order and builds a separate log for each perch.
An empty perch, an uncertain reading or a change of species ends a visit.
A blocked view adds no sighting and leaves the last confirmed time alone.
The same species may continue a visit if the gap between sightings is at
most two seconds. The comparison allows one nanosecond of rounding error
so sightings at 2.001 and 4.001 seconds stay together.

| Run | Left perch in order | Right perch in order | Visits |
| --- | --- | --- | ---: |
| Default | cardinal, blocked, cardinal, cardinal, empty | empty, jay, jay, empty, empty | 2 |
| Challenge | cardinal, blocked, blocked, cardinal, empty | empty, jay, jay, empty, empty | 3 |

Both runs make five calls. The challenge changes only the middle drawing. That
is a changed input, not a scripted control: a live challenge sends a different
photo at 2 seconds, so the model answers that photo, and its answers may
differ from the default's in any frame.
The cardinal sightings are now three seconds apart, so Python opens a second
left visit. The jay still has one visit with two sightings.

## Try it

Pass `max_gap=3` to `run`, or to `visit_log` on the observations you already
have. The challenge now joins the cardinal sightings and returns two visits.
Check `sightings` in the left log. It stays at two because neither blocked
frame supplies a bird observation.

`visit_log` on saved observations is a rescore: it sends nothing. `run(max_gap=3)`
is a new run. Live, it sends the five photos again, and the model's answers for
that run are new ones.

## Live runs

Live runs need `images=True`. Each of the five frames is an image, and
`preview()` gives each one's time and perch positions before anything is sent.
If a perch is uncertain, the outcome reads `Review uncertain sightings` and does not give the visit count. `details.visits` holds the decided visits, and
`details.review` names the sightings still waiting. An uncertain reading also ends a
visit, so one stay can show up as two decided visits.

This offline lab uses original drawings and scripted probabilities. Visits
group observations by species and perch. A returning bird and a different
bird of the same species can produce the same record.

## Source

[TypeSafe's feeder camera example](https://docs.typesafe.ai/cookbooks/feeder_watch)
inspired the separation between per-frame questions and a visit log.
Here two fixed perches make it possible to study a missed view on one side
while keeping the other side unchanged.
