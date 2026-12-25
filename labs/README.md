# Decision labs

[Cookbook](../README.md) · [Guided workbook](notebook.ipynb) · [Run a
comparison](#run-a-comparison) · [Setup](../docs/getting-started.md)

Each row links a lab's guide and its notebook. To run one lab, install first
(step 1 of the [setup guide](../docs/getting-started.md#1-install)), then run
step 3 of the same guide: `python tools/execute_notebook.py labs/cafe_cart`. To
step through cells in Jupyter, install JupyterLab there first.

**25 labs · 50 scripted scenarios · 5 levels**

A customer says “Make Blue a large.” Change that to “Make one of those
large.” The first correction produces a $6.90 quote. The second leaves
the $6.15 cart alone. Which answer changed, and which line of Python
stopped the edit?

Each lab pairs a default case with a challenge. Inspect the request trace,
then try the suggested change. The [guided workbook](notebook.ipynb)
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
One call can carry several questions. These default runs use synthetic inputs
and scripted answers. No account, device, hosted model or key is required.
Results describe the code’s behavior on these inputs. Choose thresholds
on independent data before using a similar policy in an application.

### Preview, live and back to offline

Three commands go beyond the scripted runs above. Only `--live` can send requests, and it
always needs an explicit model and attempt cap. For what a live run sends, its billing, the cap
and how to switch back, read [two ways to run a lab](../docs/live.md#two-ways-to-run-a-lab).

```sh
# Preview: prints the requests the selection would make. Sends nothing; needs no key or SDK.
python -m jev_cookbook.labs cafe_cart --compare --preview
python -m jev_cookbook.labs cafe_cart --compare --preview --live --model jev-1.13.0 --max-requests 6

# Live: one lab, one attempt cap for the whole run, retries included.
# Needs JEV_COOKBOOK_LIVE=1 and TYPESAFE_API_KEY in the environment, and the live extra installed.
python -m jev_cookbook.labs cafe_cart --live --model jev-1.13.0 --max-requests 8 --trace

# Bulk live: a whole level or every lab needs --confirm-bulk, and shares one cap.
python -m jev_cookbook.labs --level Beginner --live --model jev-1.13.0 --max-requests 40 --confirm-bulk

# Back to offline: the default. Leave out --live, --model and --max-requests.
python -m jev_cookbook.labs cafe_cart --compare
```

The key is read only from `TYPESAFE_API_KEY`; no flag accepts it. A key
or `JEV_COOKBOOK_LIVE=1` alone changes nothing: every run is scripted until
you add `--live`. `--model` and `--max-requests` have no defaults, and
`--allow-images` and `--long-context` must be given when a lab needs them.
A challenge in `seam_shift`, `mask_test`, `reading_load`, `contact_tournament`
or `switchback` changes only the scripted answers, so a live challenge
sends the same first request as its default, and the output says so.
A live run prints the model requested and returned, decisions, attempts,
retries and what is left of the cap. It never labels a live result as scripted.
Exit codes: `0` complete, `1` stopped early (partial results are printed and
labelled), `2` nothing was sent, `130` Ctrl-C. `--json` writes only JSON to
stdout; messages go to stderr. See [Lab runs in the live guide](../docs/live.md#lab-runs).

## Beginner

Start with a short request. Identify what the question decides and what
the program can calculate or rule out on its own.

| Lab and questions | What changes in the challenge? |
| --- | --- |
| [Which day is pickup?](date_anchor.md) · [notebook](date_anchor/notebook.ipynb)<br>Choice | Two dates are plausible. Keep the calendar empty. |
| [A café order with a correction](cafe_cart.md) · [notebook](cafe_cart/notebook.ipynb)<br>Choice | The customer omits the cup name. Protect the original cart. |
| [Leave room for the crowd](quiet_cues.md) · [notebook](quiet_cues/notebook.ipynb)<br>Choice | A shorter break leaves no time for commentary. |
| [Check a draft question before you ask it](question_lint.md) · [notebook](question_lint/notebook.ipynb)<br>Noul | An extra fee bundles two decisions together. |
| [Check a learner’s explanation twice](teach_back.md) · [notebook](teach_back/notebook.ipynb)<br>Score | A confident first reading hides a mistake in the next line. |

## Easy

Decide what to reuse when a document, input stream or camera view changes.

| Lab and questions | What changes in the challenge? |
| --- | --- |
| [Refresh a product facet index](facet_index.md) · [notebook](facet_index/notebook.ipynb)<br>Choice, Noul | One description changes. Remove its stale tag. |
| [Catch new meeting commitments](meeting_delta.md) · [notebook](meeting_delta/notebook.ipynb)<br>Noul | A tentative reply needs review. Repeated turns need no extra call. |
| [Rebuild an outline from wrapped text](outline_reflow.md) · [notebook](outline_reflow/notebook.ipynb)<br>Noul, Choice | A tie over a line break leaves the original lines intact. |
| [Preview a smart light command](smart_lights.md) · [notebook](smart_lights/notebook.ipynb)<br>Choice | Valid fields combine into a setting the fixture cannot support. |
| [Keep a sailboat in one crop](seam_shift.md) · [notebook](seam_shift/notebook.ipynb)<br>Score | A lookalike wins even though a full view exists. |

## Intermediate

Combine local judgments, then check what the complete system counted,
located or connected.

| Lab and questions | What changes in the challenge? |
| --- | --- |
| [Map 311 reports without losing repeats](complaint_map.md) · [notebook](complaint_map/notebook.ipynb)<br>Noul, Score | Three repeat reports move the highest mean to a different cell. |
| [Recover a flowchart from named steps](workflow_graph.md) · [notebook](workflow_graph/notebook.ipynb)<br>Choice | A plausible route strands a required step. |
| [Wait for the end of a voice request](end_of_turn.md) · [notebook](end_of_turn/notebook.ipynb)<br>Noul | A long pause would cut off the recipient’s name. |
| [Count feeder visits through an occlusion](feeder_visits.md) · [notebook](feeder_visits/notebook.ipynb)<br>Choice | A longer obstruction splits a bird’s visit. |
| [Verify a drawer number with two views](ocr_check.md) · [notebook](ocr_check/notebook.ipynb)<br>Box, Noul | The boxes agree while the close-up rejects the last digit. |

## Advanced

Use a control or a baseline to challenge a convincing result.

| Lab and questions | What changes in the challenge? |
| --- | --- |
| [Guard a circuit breaker against late advice](circuit_breaker.md) · [notebook](circuit_breaker/notebook.ipynb)<br>Choice | A duplicate success cannot override a failed recovery probe. |
| [Compare repeatability with accuracy](repeatability.md) · [notebook](repeatability/notebook.ipynb)<br>Choice, Noul | A higher cutoff improves consistency and hurts accuracy. |
| [Find the right key in a contact-sheet tournament](contact_tournament.md) · [notebook](contact_tournament/notebook.ipynb)<br>Choice, Noul | An early vote eliminates the target. Verify the finalist. |
| [Find a connector by pooling neighboring cells](probability_islands.md) · [notebook](probability_islands/notebook.ipynb)<br>Choice, Box, Noul | A weak bridge disappears. The crop moves to a decoy. |
| [When the wrong symbol wins the mask test](mask_test.md) · [notebook](mask_test/notebook.ipynb)<br>Noul | A square loses the most evidence. Check its outline too. |

## Expert

Track the consequences of an earlier decision through time, competing
requests or a fixed budget.

| Lab and questions | What changes in the challenge? |
| --- | --- |
| [Catch a dropped condition in a game rule](reading_load.md) · [notebook](reading_load/notebook.ipynb)<br>Choice | Releasing one rule too soon hides a dependency. |
| [Route a correction before queued work starts](message_router.md) · [notebook](message_router/notebook.ipynb)<br>Choice, Noul | Cancel an older task without losing the next one. |
| [Retire a drifting local classifier](proxy_drift.md) · [notebook](proxy_drift/notebook.ipynb)<br>Choice | Shifting the audit schedule misses new errors in remote event labels. |
| [Compile and resume a question graph](plan_compiler.md) · [notebook](plan_compiler/notebook.ipynb)<br>Noul | A smaller budget expires after a pause. |
| [Find a seal across a seam in eight requests](switchback.md) · [notebook](switchback/notebook.ipynb)<br>Score, Choice, Box, Noul | A confident box misses the target. Cover its center to test it. |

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
