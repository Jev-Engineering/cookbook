# Recover a flowchart from named steps

Intermediate · [All labs](README.md) · [Notebook](workflow_graph/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/workflow_graph.py)

A lending library receives donated board games. Its notes list five steps
out of order. The intake desk logs each box and checks whether all the pieces
are present. Can a volunteer follow the notes and reach every step?

```sh
python -m jev_cookbook.labs workflow_graph --compare
```

## Let the first answers shape the next questions

The first call contains one `Choice` per step. Each role determines how many
questions Python asks in the second call. A stop needs no outgoing link.
An action needs one. A test needs separate yes and no destinations. Each
destination question offers each step with its newly assigned role and an
explicit `unknown` option. A tie for first place, an unknown answer, or a
winning probability under 0.80 sends the notes for review.

| Step | Scripted role | Default destinations | Challenge destinations |
| --- | --- | --- | --- |
| intake | action | check | check |
| check | test | yes → label, no → repair | yes → shelve, no → repair |
| label | action | shelve | shelve |
| repair | stop | — | — |
| shelve | stop | — | — |

## Check the entire path

Both runs ask five role questions and four destination questions in two
calls. The default sends a complete game through barcode printing before
it goes on the shelf.

```mermaid
flowchart LR
    intake --> check{All pieces present?}
    check -->|yes| label --> shelve
    check -->|no| repair
```

The challenge rewrites the yes path to send a complete
game straight to the shelf. Every proposed destination exists, yet there is
no way to reach `label` from `intake`.

Python checks that each destination exists, that branches lead to distinct
steps and that every step can be reached from the entry. The library also
requires this short process to end, so Python rejects cycles. On failure
`details.graph` is null and `details.reason` identifies the problem. The
trace keeps the proposed choices for inspection.

## Compare live destinations

The challenge changes an input: the check step now says that a complete game
goes straight to the shelf. The first request differs only in that step's text.
Its five role questions are the same in both cases. Jev's roles and destinations
are drawn again in each run.

Python accepts a role or destination only when its chosen answer has a
probability of at least 0.80, inclusive, and no other answer ties with it. An
unknown answer, a tie or a weaker answer sends the notes for review, and no
graph is shown. Once every answer passes, Python checks that each destination
exists, that branches lead to distinct steps, that every step is reachable and
that the process ends.

When Jev answers differently, read the outcome first. `Review required` names
the step or destination that failed, such as `Low confidence for check.yes`, or
says that the links form a cycle. `details.graph` is null in that case, and the
trace keeps the answers. For an unreachable step, look at the destination the
trace gives on the branch that leads toward it.

## Try it

Change the scripted `check.no` destination to `"label"` in the default run.
Both paths now lead to barcode printing. Python should request review for
identical branch destinations before it checks reachability.

All choices come from an offline script. A graph can pass these checks even
if the yes and no destinations are swapped. Compare the arrows with the
original notes before using a reconstructed process.

## Source

[UtilityPot’s diagram utility](https://github.com/tugrulguner/utilitypot/blob/b59196ffd7769b3dd5444314bb424dcafe43c4c0/src/lib/utilities/diagram.js#L58-L147)
inspired the separate judgments about roles and connections. This lab asks
about roles first so the second call only needs questions for paths that
the chosen roles allow.
