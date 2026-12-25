# Compile and resume a question graph

Expert · [All labs](README.md) · [Notebook](plan_compiler/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/plan_compiler.py)

A seed exchange gets the message “I have spare basil seeds. Pick them up
Saturday between 9 and 11.” The desk can list an offer once it knows the
plant and a pickup time. Requests follow a shorter path. How can the desk
pause after one question and still enforce a budget for the entire message?

```sh
python -m jev_cookbook.labs plan_compiler --compare
```

## Compile before asking

Each `Step` names a question and its two destinations. Python turns each
prompt into a `Noul` and checks every edge, including branches this message
may never visit. A topological sort rejects cycles. Walking that order
from the entry exposes unreachable steps. A duplicate name, missing
destination or invalid entry also stops the run before the first request.

The typed judgment supplies a probability of yes. Python follows the yes
edge at 0.80 or above, the no edge at 0.20 or below and ends in review
between those cutoffs. Only the next reachable question costs an attempt.

| Run | First slice | After resuming | Result |
| --- | --- | --- | --- |
| Default, cap 3 | `offers` 0.96 | `named` 0.94, `window` 0.82 | List the offer |
| Challenge, cap 2 | `offers` 0.96 | `named` 0.94 | Hold for review with `window` pending |

Both runs skip `wanted`, the question for seed requests. A second call to
`advance` continues from `named`. It cannot replenish the original budget.
The runner charges each attempt before making the call. A timeout leaves
the same question pending and a retry spends another attempt.

## Compare the cap

The challenge lowers the cap from three attempts to two. The form and the
scripted answers are the same. A live run of either case sends the same first
question. With a cap of two, only the path through `window` can run out, so
`window` is the only question the cap can block.

Python charges every question one attempt, including a request that fails. A yes
at 0.80 or more follows the yes branch. A no at 0.20 or less follows the no
branch. Anything between goes to review. Resuming continues only the pending
question, so a finished question is never asked again.

When Jev answers differently, read `checkpoint` after the first pause, then
`attempts`, `visited` and `pending`. `Budget exhausted before ...` names the
question that was not asked. `Review an uncertain answer` means the last entry
in `visited` is a question whose probability fell between the two cutoffs, and
`pending` is empty.

## Try it

Pass `offers_probability=0.10` to `run`, or change `OFFERS_PROBABILITY` in the
[notebook](plan_compiler/notebook.ipynb). Both runs should
visit only `offers` and `wanted`. The scripted 0.11 for `wanted` takes the
no edge, so both runs ask the writer for details within two calls.

This offline example uses a serial runner. The checkpoint in the report
is a snapshot for inspection. Resuming requires the same in-memory runner.
Restarting a process would require durable storage for the message, plan,
cursor and attempt count.

## Sources

TypeWright’s [hierarchy validation](https://github.com/Jev-Engineering/TypeWright/blob/b481b586462734150c911a4e707a7638864da1ec/src/typewright/hierarchy_validation.py#L370-L400)
inspired checking the entire graph up front. Its [hierarchy runtime](https://github.com/Jev-Engineering/TypeWright/blob/b481b586462734150c911a4e707a7638864da1ec/src/typewright/hierarchy_runtime.py#L48-L135)
inspired tracking attempts across execution steps.
