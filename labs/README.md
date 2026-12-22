# Decision labs

A customer says “Make Blue a large.” Change that to “Make one of those
large.” The first correction produces a $6.90 quote. The second leaves
the $6.15 cart alone. Which answer changed, and which line of Python
stopped the edit?

Each of these **25 labs** pairs a working implementation with a second
scenario, a trace and a small change to try. The [guided workbook](notebook.ipynb)
asks you to compare two cases and predict a third at each level. The labs
stand on their own alongside the [100 notebook recipes](../README.md#the-recipes).

[Beginner](#beginner) · [Easy](#easy) · [Intermediate](#intermediate) · [Advanced](#advanced) · [Expert](#expert)

## Run a comparison

From the repository root, follow the [quick start](../README.md#quick-start).
The core package alone is enough for the labs. The optional DSPy exercise
in [drawer verification](ocr_check.md) uses DSPy 3.5.
Open [the workbook](notebook.ipynb) in Jupyter or refresh its saved
outputs with `python tools/execute_notebook.py labs`.

```sh
python -m jev_cookbook.labs
python -m jev_cookbook.labs cafe_cart --compare
python -m jev_cookbook.labs cafe_cart --challenge --trace
python -m jev_cookbook.labs --level advanced --all --compare
python -m jev_cookbook.labs --all --compare --json
```

Use `--json` for the computed details, including the cart in cents, and
add `--trace` for each state, question, typed response and image digest.
One call can carry several questions. All CLI runs use synthetic inputs
and scripted answers. No account, device, hosted model or key is required.
Results describe the code’s behavior on these inputs. Choose thresholds
on independent data before using a similar policy in an application.

## Beginner

Start with a short request. Identify what the question decides and what
the program can calculate or rule out on its own.

| Lab | Questions | What changes in the challenge? |
| --- | --- | --- |
| [Which day is pickup?](date_anchor.md) | Choice | Two dates are plausible. Keep the calendar empty. |
| [A café order with a correction](cafe_cart.md) | Choice | The customer omits the cup name. Protect the original cart. |
| [Leave room for the crowd](quiet_cues.md) | Choice | A shorter break leaves no time for commentary. |
| [Check a draft question before you ask it](question_lint.md) | Noul | An extra fee bundles two decisions together. |
| [Check a learner’s explanation twice](teach_back.md) | Score | A confident first reading hides a mistake in the next line. |

## Easy

Decide what to reuse when a document, input stream or camera view changes.

| Lab | Questions | What changes in the challenge? |
| --- | --- | --- |
| [Refresh a product facet index](facet_index.md) | Choice, Noul | One description changes. Remove its stale tag. |
| [Catch new meeting commitments](meeting_delta.md) | Noul | A tentative reply needs review. Repeated turns stay free. |
| [Rebuild an outline from wrapped text](outline_reflow.md) | Noul, Choice | A tie over a line break leaves the original lines intact. |
| [Preview a smart light command](smart_lights.md) | Choice | Valid fields combine into a setting the fixture cannot support. |
| [Keep a sailboat in one crop](seam_shift.md) | Score | A lookalike wins even though a full view exists. |

## Intermediate

Combine local judgments, then check what the complete system counted,
located or connected.

| Lab | Questions | What changes in the challenge? |
| --- | --- | --- |
| [Map 311 reports without losing repeats](complaint_map.md) | Noul, Score | Three repeat reports move the highest mean to a different cell. |
| [Recover a flowchart from named steps](workflow_graph.md) | Choice | A plausible route strands a required step. |
| [Wait for the end of a voice request](end_of_turn.md) | Noul | A long pause would cut off the recipient’s name. |
| [Count feeder visits through an occlusion](feeder_visits.md) | Choice | A longer obstruction splits a bird’s visit. |
| [Verify a drawer number with two views](ocr_check.md) | Box, Noul | The boxes agree while the close-up rejects the last digit. |

## Advanced

Use a control or a baseline to challenge a convincing result.

| Lab | Questions | What changes in the challenge? |
| --- | --- | --- |
| [Guard a circuit breaker against late advice](circuit_breaker.md) | Choice | A failed recovery probe outweighs a stale success. |
| [Compare repeatability with accuracy](repeatability.md) | Choice, Noul | A higher cutoff improves consistency and hurts accuracy. |
| [Find the right key in a contact-sheet tournament](contact_tournament.md) | Choice, Noul | An early vote eliminates the target. Verify the finalist. |
| [Find a connector by pooling neighboring cells](probability_islands.md) | Choice, Box, Noul | A weak bridge disappears. The crop moves to a decoy. |
| [When the wrong symbol wins the mask test](mask_test.md) | Noul | A square loses the most evidence. Check its outline too. |

## Expert

Track the consequences of an earlier decision through time, competing
requests or a fixed budget.

| Lab | Questions | What changes in the challenge? |
| --- | --- | --- |
| [Catch a dropped condition in a game rule](reading_load.md) | Choice | Releasing one rule too soon hides a dependency. |
| [Route a correction before queued work starts](message_router.md) | Choice, Noul | Cancel an older task without losing the next one. |
| [Retire a drifting local classifier](proxy_drift.md) | Choice | Shifting an audit schedule hides every new error. |
| [Compile and resume a question graph](plan_compiler.md) | Noul | A smaller budget expires after a pause. |
| [Find a seal across a seam in eight requests](switchback.md) | Score, Choice, Box, Noul | A confident box misses the target. Cover its center to test it. |

## Inspect or change a decision

```python
from jev_cookbook.labs import cafe_cart

report = cafe_cart.run(challenge=True)
edit = report["trace"][-1]
print(edit["state"]["correction"])
print(edit["result"]["answers"]["cup"]["choice"])
print(report["details"]["total_cents"])
```

Expect the ambiguous correction, `ask` and `615`. To explore a different
answer, supply your own [ScriptedBackend](../docs/backends.md) through
`run(backend=...)`. A supplied backend handles every request in that run.
Keep one question ambiguous and check that the cart still stays intact.
After installing the dev extra, run `python -m pytest tests/test_lab_cafe_cart.py`
to exercise the documented edge cases.

## Follow the sources

The [TypeSafe use-case map](https://docs.typesafe.ai/concepts/use-case-map)
suggested everyday tasks like the cart and the light preview. Compare
[DSPy’s BoundingBox contract](https://dspy.ai/current/api/primitives/BoundingBox/#jev-requirements-and-limits)
with the drawer’s crop transform. Then follow the same target through
[a contact tournament](https://github.com/Jev-Engineering/jev-contact-tournament)
and compare that elimination strategy with [Switchback’s offset search](https://jev-switchback.johnlindquist.here.now/).
Each lesson links to its own sources and explains which idea it uses.
All drawings and fixtures here are original examples.
