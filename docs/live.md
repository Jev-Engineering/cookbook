# Live backend and recorder

`LiveBackend` sends the questions a notebook already uses offline to the TypeSafe System One API
and returns the same `DecisionResult` objects as replay. `record` runs requests through it and
writes the responses into a recipe's fixtures. Nothing here runs in CI: **CI never makes a live
call and needs no key.** Every test mocks the HTTP layer (a fake client, and
`httpx2.MockTransport` under the real SDK types when the SDK is installed).

## Two ways to run a lab

Every lab and the workbook run without a key. A live run is a separate choice you make on purpose.
This section covers the labs command; recipes are at the end of it. Each lab notebook and the guided workbook has one live section,
switched off in the saved file; see [Live sections in notebooks](#live-sections-in-notebooks).

**Without a key (the default).** Nothing is sent, and the SDK is not needed:

```sh
python -m jev_cookbook.labs cafe_cart --compare
```

**A deliberate live run.** Install the SDK from a checkout of the repository, enter your key without
it reaching the shell history (`read -rs` in bash or zsh), set the switch, and preview the same
selection first. The preview sends nothing:

```sh
python -m pip install -e ".[live]"
read -rs TYPESAFE_API_KEY && export TYPESAFE_API_KEY
export JEV_COOKBOOK_LIVE=1
python -m jev_cookbook.labs cafe_cart --compare --preview --live --model jev-1.13.0 --max-requests 18
python -m jev_cookbook.labs cafe_cart --compare --live --model jev-1.13.0 --max-requests 18 --trace
```

The preview of `cafe_cart --compare` plans 6 requests (3 per scenario) and at most 18 attempts,
retries included, so the cap of 18 is the most the run can spend.

- **What leaves the machine.** Each request sends the lab's typed questions and the state each
  question needs (for example the order text or a transcript). Image labs also send their images.
  Requests go only to the official host, `https://api.typesafe.ai`; a different `TYPESAFE_BASE_URL`
  is refused. See [What a call does](#what-a-call-does).
- **It may be billed.** Each attempt counts, retries included, and the service may charge for it.
  Token counts appear only when the service returns them.
- **Cap the attempts.** `--max-requests` is required, has no default, and is one cap for the whole
  run: every lab, both scenarios and every retry draw on it. A run that reaches the cap stops, keeps
  its partial results and exits with 1. A new command starts a new cap.
- **Switch back.** Run `unset JEV_COOKBOOK_LIVE TYPESAFE_API_KEY`, then the offline command, which has
  no `--live`, `--model` or `--max-requests`:

  ```sh
  unset JEV_COOKBOOK_LIVE TYPESAFE_API_KEY
  python -m jev_cookbook.labs cafe_cart --compare
  ```

  With the switch unset, a command that still has `--live` is refused and sends nothing. A key alone
  or the switch alone sends nothing either.

**Recipes do not take these flags.** A recipe goes live through the environment instead:
`JEV_COOKBOOK_LIVE=1`, `JEV_COOKBOOK_LIVE_MODEL` and `JEV_COOKBOOK_LIVE_MAX_REQUESTS`. Its cap is per
backend, not per run, and defaults to 25; see [Choosing a cap](#choosing-a-cap) and the recipe's
**Switch to live** section. **Warning:** a key and the switch exported for a lab stay in the shell.
A recipe notebook opened from that shell then sends billed requests without you choosing to. Run
`unset JEV_COOKBOOK_LIVE TYPESAFE_API_KEY` before you open a recipe.

**Verified and not verified.** Every live path on this page is exercised with a fake service in the
test suite, and those tests send no request: see [Verified coverage](#verified-coverage). No real call
succeeded while these lab runs and live sections were built: the only attempt used an invented key and
ended in a service error. The model name the service returns for a pinned ID is not known yet, so the
model check has not run against the real service. Billing, token counts, and the image and Box paths
have also not been checked against the real service. A bounded smoke test against the real service is
planned outside CI.

## Verified coverage

Each row names the tests that prove it, and each was checked by breaking its guard and seeing a named
test fail. `tests/test_both_modes.py::test_the_coverage_table_names_tests_that_exist` checks that each
named test exists.

| Item | Proved by |
| --- | --- |
| Explicit selection: a live run needs `--live`, a model and a cap; the switch alone sends nothing | `tests/test_labs.py::test_live_needs_an_explicit_model_and_cap`; `tests/test_labs.py::test_key_alone_and_flag_alone_stay_scripted` |
| Preview: sends nothing; needs neither the SDK nor a key | `tests/test_lab_run.py::test_preview_needs_neither_sdk_nor_key_and_builds_no_client`; `tests/test_both_modes.py::test_the_documented_preview_sends_nothing_even_with_a_key_and_the_switch_on` |
| Evidence: the run reports its mode, model, attempts and source | `tests/test_both_modes.py::test_a_live_selection_reports_live_mode_with_its_ledger`; `tests/test_lab_run.py::test_live_run_reports_decisions_attempts_model_and_source`; `tests/test_labs.py::test_explicit_live_run_one_lab_reports_live_not_scripted`; `tests/test_labs.py::test_alias_models_skip_the_mismatch_check` |
| Other answers: an unclear answer keeps the original cart | `tests/test_lab_cafe_cart.py::test_ambiguous_cup_keeps_the_original_cart_even_with_a_clear_size`; `tests/test_lab_cafe_cart.py::test_live_unclear_first_cup_stops_the_order_before_any_total` |
| Early review: an ask stops before any date is chosen | `tests/test_lab_date_anchor.py::test_live_early_stop_on_ask_keeps_the_note_and_no_date` |
| Invalid configuration: refused before any request | `tests/test_both_modes.py::test_invalid_live_options_are_refused_before_any_client_exists`; `tests/test_labs.py::test_every_validation_failure_sends_zero_requests`; `tests/test_lab_run.py::test_disallowed_endpoint_is_refused_with_zero_requests`; `tests/test_labs.py::test_bulk_live_needs_confirmation_and_shares_one_cap` |
| Incompatible model: a pinned model that answers differently stops the run | `tests/test_labs.py::test_model_mismatch_stops_without_using_the_answer`; `tests/test_labs.py::test_alias_models_skip_the_mismatch_check` |
| Interrupted comparison: keeps the completed, paid results and ends the run; exits 130 | `tests/test_lab_run.py::test_ctrl_c_keeps_the_completed_paid_results_and_still_ends_the_run`; `tests/test_labs.py::test_ctrl_c_reports_completed_results_and_exits_130` |
| Exhausted requests: keeps the scenarios that finished, partial results and the labelled stop; exits 1 | `tests/test_both_modes.py::test_a_budget_exhaustion_keeps_the_scenario_that_finished`; `tests/test_labs.py::test_depleted_budget_keeps_partial_results_and_exits_nonzero`; `tests/test_lab_run.py::test_partial_progress_is_kept_with_a_labelled_stop` |
| Replay-only controls: scripted commands ignore the key and the switch | `tests/test_labs.py::test_offline_commands_ignore_the_key_and_the_live_switch`; `tests/test_labs.py::test_live_only_flags_without_live_say_what_to_do` |
| No key in any artifact: output, errors, traces, the ledger, logs and tracebacks | `tests/test_lab_run.py::test_the_key_appears_in_no_output_repr_json_trace_log_or_traceback`; `tests/test_lab_run.py::test_stop_message_is_scrubbed_of_the_key`; `tests/test_lab_run.py::test_a_stopped_lab_keeps_its_partial_trace_and_retry_count`; `tests/test_both_modes.py::test_the_run_report_and_ledger_never_contain_the_key`; `tests/test_both_modes.py::test_redaction_replaces_the_key_in_error_text`; `tests/test_both_modes.py::test_the_documented_live_command_runs_with_a_fake_service`; `tests/test_labs.py::test_a_typed_key_is_never_printed_through_any_flag` |

## Opt in

Three things are needed, and each missing one gives an error that says what to do:

1. The optional SDK: `python -m pip install -e ".[live]"` from a checkout (this pins `typesafe-sdk>=0.7.5,<0.8`). The package is not on PyPI, so `jev_cookbook[live]` does not install.
   Importing `jev_cookbook` never imports it; only building a live client does.
2. `JEV_COOKBOOK_LIVE=1` in the environment. Any other value than unset, empty, `0` or `1` is an
   error; `1` never falls back to replay.
3. `TYPESAFE_API_KEY` in the environment, read when the backend is built (trimmed of
   surrounding whitespace once, as the SDK does). Never put a key in a notebook, fixture or
   committed file.

The SDK also reads `TYPESAFE_BASE_URL`, which would send the key to whatever host it names. When
the backend builds its own client it refuses to start (`LiveConfigError`) if that variable is set
to anything but `https://api.typesafe.ai`, and it passes the official host to the client
explicitly. To use another endpoint on purpose, build the client yourself and inject it with
`client=`. There is no environment opt-in for this.

```python
from jev_cookbook import LiveBackend

backend = LiveBackend("jev-1.13.0", max_requests=20)  # explicit model, explicit budget
result = backend.decide(state, questions)
```

Through `get_backend` (so a recipe switches mode without changing its code):

```bash
export JEV_COOKBOOK_LIVE=1
export JEV_COOKBOOK_LIVE_MODEL=jev-1.14.0        # required: no default; Box questions need jev-1.14.0
export JEV_COOKBOOK_LIVE_MAX_REQUESTS=20         # optional, default 25
```

`get_backend(fixtures=...)` then returns a `LiveBackend` and ignores `fixtures`/`script`, because
in live mode the backend is the only thing that changes.

**Only the lane meant to go live is built through `get_backend`.** A recipe that compares
backends and has a lane that must stay offline (a fabricated adapter, a baseline replayed from its
own file) builds that lane directly with `ReplayBackend(...)`, `ReplayBackend.from_json(...)` or
`ScriptedBackend(...)`. Through `get_backend` it would become a live backend, on the model from
`JEV_COOKBOOK_LIVE_MODEL`, in live mode. Offline runs and CI cannot show the difference. Read
[backends.md](backends.md#which-lane-goes-through-get_backend) before writing a multi-backend
harness.

### Model

**Recordings must pin a versioned model: use `jev-1.13.0`, not an alias.** The model is passed
explicitly for every run, never defaulted. The documentation lists the pinned IDs `jev-1.13.0`,
`jev-1.14.0` and the aliases `jev-latest` and `jev-preview`. The list above is what this cookbook
supports, not what upstream supports. The upstream models page (<https://docs.typesafe.ai/models>,
read on 2026-12-24) also lists `jev-1.16.0` and says Box needs Jev 1.14 or later. The cookbook has
not verified `jev-1.16.0`, so for Box it accepts only `jev-1.14.0`. An alias moves when a release
ships, so a recording made through an alias may not be reproducible later; the response's `model`
field reports the versioned ID that answered. `backend.model` is the requested string until the
first response and the returned string afterwards (`backend.requested_model` keeps what was sent).
The returned string is what goes on `DecisionResult.model` and into every answer's
`Provenance.recorded(model, date)`, with the UTC date of the call.

### Experimental images and long context

Pass `images=True` and/or `long_context=True` to `LiveBackend` or `get_backend`.
Both default to false. With `images=True`, the backend sends `TypeSafe-Danger-Zone-Images: true`
only on requests with an image asset or a Box question. See the
[TypeSafe images documentation](https://docs.typesafe.ai/images) for when the header is required.
Calls with neither omit the images header and can use the same backend and
[request budget](#budget-guard).
The backend requires `images=True` for image assets and Box questions, whatever
`long_context` is. With `long_context=True`, the backend sends
`TypeSafe-Danger-Zone-Long-Context: true` on every request.
The existing restriction on arbitrary `request_kwargs["extra_headers"]` still holds.

Header provenance is recorded beside the response: `CallRecord.experimental_headers` holds the
experimental names and values passed to the client on the answering attempt. The recorder's
sidecar writes `experimental_headers` on every new success, failure and retried-attempt entry.
It is `{}` when that attempt used neither header, or when nothing was sent (including a budget
stop before a retry). The images entry follows the individual request, not the constructor's
permission flag. Each retry snapshots its own headers.

This metadata stays out of answer provenance, stored responses and replay keys: headers do not
change the question. A replay or `merge_responses` therefore cannot enforce matching headers;
keep the sidecar with the recording and use separate response files for experimental comparisons.
A manually constructed `CallRecord` defaults to `experimental_headers=None` (unknown); new
backend records always hold a dictionary, including `{}` when neither header was used.
Older sidecars without `experimental_headers` still load, and overwriting keeps their entries
under `superseded` without inventing metadata. A missing field on an old entry means the headers
were not recorded, rather than proving none were sent.

Pass raw image dictionaries using `decide(state, questions, assets=assets)` as described in
[backends.md](backends.md#images-and-box). Before spending a request, the backend checks the assets,
requires the images flag, and for a Box requires the pinned `jev-1.14.0`. The moving aliases
`jev-latest` and `jev-preview` are refused for Box, as is `jev-1.13.0`, even though TypeSafe's SDK
examples use `jev-preview`: the cookbook pins the version it verified. An unknown future version is
refused for Box until support is verified; the text-only model behavior is unchanged. The API
replaces references in string values; cookbook passes those strings through and converts assets into
SDK `Image` objects for multipart upload. SDK 0.7.5 introduced this support
([changelog](https://docs.typesafe.ai/sdk/python/changelog)).

These features remain experimental. The model context and server-side request limits still
apply when a header is enabled; enabling a flag is not a measurement of accuracy, token usage,
latency or cost. See [images](https://docs.typesafe.ai/images),
[Box](https://docs.typesafe.ai/primitives/box), and [models](https://docs.typesafe.ai/models).

### Context limits

These are the limits the models page states, read on 2026-10-31 at
<https://docs.typesafe.ai/models>. Its table gives the context length of `jev-1.14.0` and
`jev-1.13.0` as "64k per-request / 32k per-question". The page defines the per-request context as
the state plus all questions combined and the per-question context as the state plus any one
question, and a request has to fit both. It sets no separate limit on the number of questions.
Sending the header `TypeSafe-Danger-Zone-Long-Context: true`, which `long_context=True` adds,
raises both limits to 262k tokens on either model. The page says more about long context; this
cookbook has measured none of its cost, latency or accuracy and makes no claim about them.

The page states the 262k figure in tokens and does not say what a "k" in its table counts, so this
cookbook converts none of the three limits to characters, and it does not check a request against
them. [`context_size`](vision.md#context-size-and-the-comparison-table) counts characters and
UTF-8 bytes, which are not tokens. The one token count the cookbook can show is the
`usage.input_tokens` of a recorded response, which may be `null`. The documentation index at
<https://docs.typesafe.ai/llms.txt> (read on 2026-10-31) lists no page or endpoint for counting or
estimating tokens, and the cookbook has no estimator.

## What a call does

- Requests are built from the question objects: `state` as given, each question as the raw
  dictionary the SDK accepts (`type`, plus `instructions` and `criteria` only when set), Choice
  options in the order written, and `model=`.
- The response is turned into JSON text first (`model_dump_json()` for an SDK model, `json.dumps`
  for a mapping) and parsed from that. The SDK's models are strict and use `int` level keys in
  Python; the JSON text is the one form both sides accept. Each answer is then built with the
  ordinary answer classes, so it gets the same consistency checks as any stored fixture.
- Usage: the API's `input_tokens`/`output_tokens` become `Usage`; each may be `null`. A count that
  is not a non-negative integer or null is a `LiveResponseError`, not a guess.
- Compression: the backend builds its own client without a `compression=` argument, so the SDK's
  default applies. SDK 0.7.5 made it zstd
  ([changelog](https://docs.typesafe.ai/sdk/python/changelog): "enable request body compression
  with zstd by default (non-official APIs may not support this immediately)"). The clients
  compress request bodies of 1 KiB or more with zstd when zstd is available: the standard library
  provides it from Python 3.14 (`compression.zstd`, present only when the interpreter was built
  with zstd), and `typesafe-sdk[zstd]` provides it on earlier versions
  ([SDK advanced usage](https://docs.typesafe.ai/sdk/python/usage/advanced)). Without zstd the SDK
  sends bodies uncompressed, and `jev_cookbook[live]` does not install that extra. A client you
  pass with `client=` keeps the compression you built it with. Compression does not raise the
  32 MiB request-body limit ([images](https://docs.typesafe.ai/images)).
- The `request_id` (the `x-typesafe-request-id` header, when present) is not part of the stored
  response format, and `DecisionResult` rejects unknown fields, so it is kept beside the result:
  `backend.last_request_id`, `backend.request_ids`, `backend.records` (one `CallRecord` per
  successful call: replay key, model, request id, usage, date, `images` and `distinct_images`
  (both 0 unless the call carried image assets), `experimental_headers` and `latency_seconds`,
  see [Latency](#latency))
  and the recorder's optional sidecar.

## Budget guard

`LiveBackend(model, *, client=None, max_requests=25, max_retries=2, request_kwargs=None,
images=False, long_context=False)`.

- At most `max_requests` attempts per backend instance, enforced before each send. The next one
  raises `BudgetExceeded` and nothing is sent. The budget belongs to the instance: a new
  `LiveBackend` (or a second `get_backend()` call under `JEV_COOKBOOK_LIVE=1`) starts a fresh one.
  Cumulative accounting across instances, runs and sessions is the orchestrator's job, not this
  module's; persist `backend.ledger()` and the recorder sidecar (below) for it.
- `request_kwargs` accepts only `provider` and `timeout`. Anything else (`retry`, `extra_body`,
  `extra_headers`, `state`, `questions`, `model`, `response_model`, ...) raises `ValueError`,
  because it could change what is sent or how many requests one call makes. The backend also
  passes its own no-retry policy on every call whenever the client's `system_one` takes `retry=`
  (the SDK's does), so a client built with its own retries cannot exceed the budget either: at
  most `max_requests` HTTP requests are ever sent.
- Retries count. A request whose outcome is unknown (timeout after send) counts as spent. So does
  a request the API answered with an error, and one whose response failed validation.
- Retries: HTTP 408, 429 and 5xx, connection errors and timeouts, up to `max_retries` times with
  exponential backoff from 0.5 s capped at 8 s. Only the SDK's 429 retry hint is honoured (capped
  at 30 s); a `Retry-After` header on any other status, such as a 503, is not read.
  Other errors (400, 401, 403, 404, 422, anything unknown) are not retried. When it builds its own
  client the backend turns the SDK's retries off (`RetryPolicy(max_retries=0)`), so this loop is
  the only one and every attempt is counted.
- For a ledger: `requests_made`, `requests_remaining`, `max_requests`, `usage_total` (a `Usage`
  summing the counts the API reported; `None` until a call reports one), `records`, and
  `ledger()`, a plain dictionary (requested and returned model, budget, requests made, successes,
  failed attempts, token sums, calls that did not report both counts, request ids). When any
  successful call carried image assets it also holds `images` (image copies) and `distinct_images`,
  each summed over the successful calls; a text-only ledger has neither key. It holds no key,
  state or answers.

- The cap is inclusive and per backend. With `JEV_COOKBOOK_LIVE_MAX_REQUESTS=N` a backend sends
  N attempts and refuses the (N+1)th, so a recipe that makes N requests on one backend runs to the
  end at a cap of N, and at N-1 it stops at its last request. `get_backend` reads the variable for
  each backend it builds, so a notebook with two backends sends up to N through each: the cap is
  never a limit on the run. A recipe's README therefore names the largest single backend's count
  as the cap and its total as what the run spends, and a cap that is met exactly leaves no room for
  a retry.

`AuditedBackend` can wrap the same instance to count logical `decide()` invocations and emit
offline execution evidence for a recipe's README budget note; see
[actual calls and distinct requests](backends.md#actual-calls-and-distinct-requests).
Its count includes repeated identical requests and failed delegated calls. It is separate from
`requests_made`: one logical call can retry several HTTP attempts, or spend zero attempts when
the budget is already exhausted. Distinct fixture keys count neither of those quantities.
The wrapper forwards the live recorder's attributes and settings to this same backend instance.

**A recipe's request count is declared once** in `request_budget.json`; the README's budget
paragraph is rendered from it and the recipe guard compares both with the audited offline
execution, so the count the README promises, the `JEV_COOKBOOK_LIVE_MAX_REQUESTS` it tells you to
set and the requests the notebook makes cannot drift apart for a recipe that has adopted the
declaration (the others keep the older check, which cannot see a repeated request)
([the declaration](backends.md#the-declared-count-request_budgetjson)). The audit replays the
committed answers; a recipe whose later requests depend on earlier answers declares the longest
path it can take, and the README's cap follows that bound. The live total is the sum over a
recipe's live-capable backends, the ones that bill requests. Replay-only lanes (saved answers a
recipe replays, see [backends.md](backends.md#which-lane-goes-through-get_backend)) are left out of
the total and out of the cap; the README says so beside them. The cap is the largest single
live-capable backend.

An injected `client` is yours: any object with `system_one(state=..., questions=..., model=...)`
returning an SDK-style response. The backend requires no opt-in or key for it (it reads
`TYPESAFE_API_KEY` only to scrub that text from error messages). If the client's `system_one` takes
`retry=` the backend passes a no-retry policy per call, so the SDK's own retries cannot add
requests; a client without that parameter that retries inside itself is invisible to the budget,
so build it with retries off.

`request_kwargs` are copied when the backend is built. Each logical `decide` call snapshots
its state, questions and options, and normalizes the state for transport once, before the first
attempt is timed. Retries use that same request snapshot. The client receives an independent
mutable copy per attempt, with fresh experimental headers, so mutating a payload cannot change
the next retry or the caller's inputs. Injected clients should treat request payloads as
read-only; values passed in `request_kwargs` must support deep copying.

### Choosing a cap

A recipe's README states how many live requests its notebook makes (`exactly N`) and the cap to set
(`JEV_COOKBOOK_LIVE_MAX_REQUESTS`). Choose the cap like this:

- **Start from the stated count.** A cap at or above it lets a run with no retries finish. A recipe
  whose README says `up to M` can take a longer path when a live answer differs from the committed
  one, so set `M` for that recipe.
- **Leave room for retries.** Every attempt counts against the cap, including a retry after an
  HTTP 408, 429 or 5xx, a connection error or a timeout, and an attempt the API answered with an error
  or whose response failed validation. A run that retries needs more than its count, and the cap
  does not grow to fit it.
- **Remember the cap is per backend.** A notebook with several live-capable backends gives each one
  its own budget. The cap is the largest single count, not the total the run spends.
- **Set it explicitly above 25.** When the variable is unset the cap is 25. Nothing in the cookbook
  raises it: not a retry, not a longer answer path, not a second `get_backend` call, and not a
  notebook that reaches the cap.

A **deliberate early stop** is a run whose cap you set below the stated count on purpose, for
example to see the first few answers for a small spend. The run stops at the first request over the
cap: `BudgetExceeded` is raised before that request is sent, and nothing past it is sent. Earlier
answers are kept only where something records them. The recorder keeps every answer it received
and skips them when the same run is repeated with a higher cap. A notebook run records nothing, so
an early stop there keeps no answers and the cell that raised shows the stop. Change the cap and
run again only when you mean to spend the rest of the count.

Which recipes name which model, source and cap is recorded in
[recipe-live-coverage.md](recipe-live-coverage.md), which a test keeps equal to the recipes.

## Latency

Each HTTP attempt is timed with the backend's `clock` (default `time.perf_counter`, a monotonic
clock; pass `clock=` to inject one in a test). An injected clock must return finite Python
`float` readings in **seconds**, just as `time.perf_counter` does. Integer readings, including
those from `time.perf_counter_ns`, are refused as measurements; convert nanoseconds to float
seconds in your clock callable if needed. The clock is read once immediately before
`client.system_one(...)` is called and once immediately after that call returns or raises. The
difference, rounded to a nanosecond, is the attempt's `latency_seconds`.

| What | In the timed window? |
| --- | --- |
| Whatever the client does inside the one `system_one` call | Yes |
| The budget check that counts the attempt | No: it comes first, so `requests_made` already includes the attempt at the first reading |
| The cookbook's validation of the response | No: it comes after the second reading |
| The backoff sleep before a retry | No: it falls between one attempt's second reading and the next attempt's first |
| The recorder's ledger write | No: it happens after `decide` has returned |

The cookbook does not look inside the client, so `latency_seconds` is the wall-clock time of that
call as seen from the machine that made it. It is not a server-side or model-only time.

Where it is kept:

- `CallRecord.latency_seconds` and `backend.last_latency_seconds` hold the answering attempt's.
- `LiveCallError.latency_seconds` and `LiveResponseError.latency_seconds` hold the failed
  attempt's time. The recorder reads a failed line's latency from that exception, so another
  call on the same backend cannot replace it before the ledger is written. Both default to
  `None` for manually constructed errors; a call refused before sending also has no latency.
- Each entry of `backend.last_retried` holds the `latency_seconds` of the failed attempt it
  describes.
- The recorder's sidecar holds it on a `recorded` line (the answering attempt), on every entry of
  `retried`, and on a failed line (the attempt that ended the call; null when that call sent
  nothing, such as a budget stop or a refusal).
- It is not in the responses file and not in the replay key: recording one request under two
  different clocks writes byte-identical response files.
- `backend.ledger()`, the in-memory summary, has no latency field.

A latency is null when either reading is not a finite `float`, the difference is negative or not
finite, or the clock raises. Invalid timing does not discard the response or invent a duration.
The caller supplies the unit: float readings in another unit cannot be identified by their type.
A call that took several
attempts has one latency for its answering attempt; the failed attempts' latencies are in
`retried`, and the backoff between attempts is in none of them, so their sum is not the call's
elapsed time.

`last_latency_seconds`, `last_retried` and `last_request_id` are shared convenience views,
meaningful only for serialized use of one backend: finish a call and read its views before
starting another. `last_request_id` is the latest successful request's ID; it can still name an
earlier success after a failed call. For a particular call's latency, the success record or
raised exception retains its own measurement. Recording also requires exclusive use of the
backend for the duration of `record`, as well as one writer per responses file: its attempt
counts and retry list use backend-wide state.

### Reading a captured latency back

`load_ledger_latency(ledger_path, replay_key, result=...)` returns a `LedgerLatency(latency_seconds,
date, model)` for the `recorded` line stored under the key. `latency_seconds` is `None`, meaning
"not measured", when that line has no latency (a ledger written before latency was captured has
none); the date and model are still returned. The call returns `None` when the ledger holds the key
only as `!failed-N` lines, since no response was recorded. It reads only the line under the key
itself: not a `!failed-N` line, not a `superseded` history entry, and nothing from a replay. It
raises `FileNotFoundError` for a ledger file that does not exist; `KeyError` when the ledger has no
line at all for the key, which means a wrong ledger file or a stale key rather than an unmeasured
call; and `ValueError` for a latency that is not a finite, non-negative number, or a line without a
YYYY-MM-DD date or a text model. The replay key does not include the model, so pass the replayed
`DecisionResult` as `result`: the call raises `ValueError` unless the line's model equals
`result.model` and its date is the date of the result's recorded answers, whether or not the line
holds a latency. A result with no recorded answer raises `ValueError`, and an answer missing
provenance raises `TypeError`, so a missing cross-check cannot count as a match.
That catches an old ledger kept after the response was recorded again with another
model or on another day, and one ledger shared by arms that differ in model or date. It cannot tell
apart two recordings of the same request with the same model on the same day, which share a replay
key, so keep one ledger per arm.
[vision.md](vision.md#honest-accounting) shows the result feeding `run_record`.

For several replay keys, use `load_ledger_latencies(ledger_path, replay_keys, *, results=None)`
from `jev_cookbook.live`. It parses one file snapshot and returns a dictionary in the requested
key order. Pass a mapping of selected keys to replayed results for the same model/date/provenance
cross-check; missing results or `None` skip that check. Duplicate requested keys, non-string
keys and results keys outside the selection are refused.

```python
from jev_cookbook.live import load_ledger_latencies

captured = load_ledger_latencies(ledger, [key_a, key_b], results={key_a: result_a, key_b: result_b})
# captured[key_a] is LedgerLatency, or None if that key has only failed/non-recorded entries.
```

Semantic checks apply only to selected current entries; an unrelated malformed recorded entry
does not block a valid selected key. A selected malformed recorded entry raises, and an unknown
key raises `KeyError`; no partial dictionary is returned after an error. JSON decoding errors,
duplicate keys anywhere in the file and a non-object top level are refused even with an empty
selection. Python's decoder accepts non-standard `NaN`/`Infinity` constants; numeric validation
rejects them only in selected current entries, not in unselected or historical values.
Missing/null latency preserves the selected entry's date/model;
superseded and retried timings cannot replace it. No data is cached between calls: invoke the
helper again to read an updated file. The single-key `load_ledger_latency` uses this same parser
and validator.

## Recorder

```python
from jev_cookbook import LiveBackend, record

report = record(
    LiveBackend("jev-1.13.0", max_requests=40),
    [(state, questions) for state in states],  # the same question definitions
    "recipes/NN-slug/fixtures/responses.json",  # explicit path; the template decides it
    overwrite=False,
    ledger_path=None,  # optional request-id sidecar
)
```

`record(backend, requests, responses_path, *, overwrite=False, ledger_path=None) -> RecordReport`.

- `requests` is an iterable of `(state, questions)` pairs or `(state, questions, assets)` triples.
  Image content participates in deduplication, replay keys and ledger keys. Assets themselves
  are sent to the API but are not written to the responses or ledger file.
  `responses_path` is passed explicitly
  so the fixture layout of issue #65 can be applied by the recipe template; this module imposes no
  folder or file name.
- The file is exactly the `ReplayBackend.from_json` format: one JSON object
  `{replay_key: stored_response}`, each value `DecisionResult.to_dict()`, provenance `recorded`
  with the returned model string and the date. It is written with sorted keys, two-space indent,
  UTF-8, LF and a final newline, atomically (temp file then replace). A recorded fixture replays
  byte for byte: `json.dumps(replay.decide(...).to_dict())` equals the stored value.
- `jev_cookbook.dump_responses(data)` returns exactly that text for a `{replay_key: response}`
  mapping and writes nothing. A scaffolded `build_fixtures.py` writes `responses.json` with it, and
  the scaffolded `tests/test_build_fixtures.py` asserts the committed file equals
  `dump_responses(build_responses(ROWS))`: what the synthetic generator would write, serialized
  exactly as the recorder serializes. (That test describes a synthetic fixture set; once a recipe
  merges a recorded answer it no longer holds.) `jev_cookbook.live._dump` is the same function
  under its old, private name, kept only as a transitional alias for code outside `recipes/`;
  no recipe may use it.
- Merging: an existing file is read and extended. A key already in the file is skipped without a
  call (no budget spent) unless `overwrite=True`. `merge_responses(path, additions, *,
  overwrite=False)` is the underlying merge: a key present with a different response raises
  `RecordConflict`; an identical one is a no-op; a merge that would leave the file unloadable by
  `ReplayBackend` (a second model, or synthetic and recorded mixed) raises `RecordConflict` and
  writes nothing.
- Each response is written as soon as it arrives, so an error later in the run (budget, network, an
  invalid answer) keeps what was already paid for. Duplicate requests in one run are sent once.
- A paid response that cannot be merged (for example the alias moved and the file holds another
  model, or the same key holds a different answer) is not lost: it is written to a drift file
  `<responses stem>.drift-<returned model><suffix>` (for example
  `responses.drift-jev-1.14.0.json`) in the same directory as the main file, which is left
  untouched, and `RecordConflict` is raised with `.result` (the `DecisionResult`) and `.saved_to`
  (the drift file). The name is deliberately not a fixture name: the fixture validator flags it as
  a stray file, which is the signal for the author to deal with it (keep it out of the commit, or
  record again with a pinned model). Pin the model to avoid this. The drift file lands next to the
  responses file, so the fixture validator will flag it as a stray file; that is intended, because
  it makes sure nobody commits it unnoticed.
- One recorder per responses file, with exclusive use of its backend throughout `record`: the
  merge is read-modify-write, and attempt counts and retry lists are shared backend state.
- `RecordReport` lists `written`, `skipped` and `unchanged` keys, the number of attempts the
  backend made, and the returned model.
- `ledger_path`: a JSON sidecar with one line for each call `record` makes to `decide` in this
  run: a call that produced a response, and a call that raised, including one refused before
  anything was sent, which spends nothing. A request that fails validation (for example an asset
  that no state, instruction or criteria value names) never becomes a `decide` call: `record`
  raises before any call and writes no line for it. The sidecar is separate
  from the responses file because the stored-response format has no field for the request id. It
  is optional, and **it must live outside `fixtures/`**: `record` refuses (`ValueError`, before any
  call) a path inside a `fixtures/` directory, because the fixture validator rejects stray files
  there, and a path that is the same file as `responses_path` (including through a different
  spelling or a link). Never commit it as a fixture. It is rewritten atomically after every call.
  - A call that produced a response is `{replay_key: {status: "recorded", request_id, model, date,
    input_tokens, output_tokens, latency_seconds, experimental_headers, attempts, retried}}`,
    written before that response is merged, so a merge conflict still leaves its request id. `request_id` is the id
    of the answering attempt, and `latency_seconds` is that attempt's [latency](#latency).
    `attempts` is every HTTP attempt that call spent, the answering one included (1 when
    nothing was retried). `retried` lists the failed attempts it retried past, oldest first, as
    `{error_type, http_status, request_id, latency_seconds, experimental_headers}` (`http_status`
    and `request_id` are null when the attempt got no response, for example a timeout; `latency_seconds` is that
    attempt's own latency); it is `[]` when nothing was retried.
    `images` and `distinct_images` (the image copies and the distinct assets, counts only, never
    bytes or references) are added only when the call carried image assets; a text-only call's
    line has neither.
  - A call that produced nothing to record is written before the error is re-raised, as
    `{replay_key + "!failed-N": {status, error_type, http_status, request_id, model, date,
    latency_seconds, experimental_headers, attempts, retried}}`. `status` is `invalid_response`
    (the API answered but the result failed validation, or contained the key), `error` (an HTTP or connection error, or any other
    exception that ended the call, including a request refused before anything was sent),
    `timeout` or `budget_stopped`. `error_type`, `http_status` and `request_id` describe the last
    attempt (the one that ended the call; a timeout has no request id; for `budget_stopped`
    `error_type` is `BudgetExceeded` and the other two are null). `latency_seconds` is the
    [latency](#latency) of that same attempt, and null when the call sent nothing (a budget stop
    or a refusal, including a budget stop after earlier attempts were retried). A `decide` call
    refused before anything was sent (`ImageRequestTooLarge` for an image request over a 32 MiB cap, or
    `LiveConfigError` for a request the backend is not set up for, such as image assets without
    `images=True`) is `status: "error"` with `error_type` the exception's class name,
    `http_status`, `request_id` and `latency_seconds` null, `attempts: 0` and `retried: []`; it is
    not a paid call.
    A request that fails validation is not one of these: it raises from `record` before `decide`
    is called and gets no line. `attempts` is the HTTP attempts this call spent: 0 when
    nothing was sent (a budget already spent, or a refusal as above), and otherwise includes any
    attempts made before the call failed or the budget stopped it. `retried` is as above. A failed
    line carries no `images` or `distinct_images`. The same last-attempt id is on the exception
    (`LiveResponseError.request_id`, `LiveCallError.request_id`). A failed line never replaces the
    entry of an earlier call for the same key.
  - Reconciling: within one fresh sidecar, the sum of `attempts` over its lines (including any
    `superseded` entries, below) equals `backend.ledger()["requests_made"]` for the backend that
    ran. Every request id the backend saw is on disk: as `request_id` or inside `retried`.
  - `overwrite=True` keeps the earlier entry: when a key already has a `recorded` line, the new
    line carries the earlier one (and any it already carried) under `superseded`, oldest first,
    each with its own request id, attempts and retried list.

Operational notes for a recording run:

- Every attempt counts against the budget, including each retry. `max_retries` defaults to 2, so a
  budget of N can yield fewer than N responses: a flaky run may spend three attempts on one
  request.
- Keep `TYPESAFE_LOG_LEVEL` unset (see the logging section below).
- Only `provider` and `timeout` are accepted per call (`request_kwargs`); anything else raises
  `ValueError`.
- The sidecar lives outside `fixtures/`, as above.
- A response whose serialized form contains the API key (in any spelling) is refused as an
  `invalid_response` and never written to a fixture, the sidecar or `backend.model`.

### Tolerances: what the first real recording settles

The answer classes check confidence, score and sum with bounds that allow for two-decimal
rounding (`docs/backends.md`, Tolerances). Those bounds are provisional. If a recorded response
ever fails them, `record` raises `LiveResponseError` naming the question and the field (for
example `confidence does not match the published Choice formula`) with the reported values, and
attaches the parsed body as `.response`. Nothing is loosened and nothing is written for that
response; the call is counted as spent. The orchestrator decides what to do next.

Malformed responses remain failed calls: expected serialization, JSON decoding, provenance and
numeric-validation errors become `LiveResponseError`. The error retains the request ID and a
scrubbed parsed body when one was decoded; a body that could not be decoded has `response=None`.
The sidecar records the failed attempt's headers and the failure counter includes that attempt.

The first real recording confirms whether the API rounds its numbers at all. If it does not, the
bounds should be tightened in their own reviewed change; if it rounds differently from two
decimals, they should be widened or the premise restated there. Until then no claim is made
either way.

## What is and is not logged

- This module makes no `logging` calls and prints nothing. The key is read once and passed to the
  SDK client; the backend keeps only the private strings it scrubs with, so the key is not in
  `repr`/`str` of the backend, in
  `ledger()`, in `records`, in fixtures or in the sidecar. Error messages carry the exception
  class, HTTP status, the request id and the SDK's message with every form of the key (as
  exported and trimmed) replaced by `[redacted]`. They are raised after the SDK's exception has
  been handled, so neither `__cause__` nor `__context__` carries it. An HTTP 200 that the SDK
  rejects (a missing field, a body that is not JSON) is a `LiveResponseError` whose `.response`
  is the parsed body, scrubbed the same way, or `None` for a non-JSON body.
- The SDK has its own `typesafe_sdk` logger (`TYPESAFE_LOG_LEVEL`). It redacts secret headers,
  but at DEBUG it logs request and response **bodies unredacted**, so a server that echoes the key
  in an error body would put it in the log. When the backend builds its own client it installs a
  `logging.Filter` on that logger that replaces every spelling of the key (as exported, trimmed,
  and their repr and JSON escapes) with `[redacted]` in the message and its arguments, leaves the
  rest of the line as the SDK wrote it, and removes it again in `close()` (shared and reference
  counted across backends). The filter covers the `typesafe_sdk` logger's own messages and
  arguments. It does not cover `exc_info` tracebacks (a handler formats those later) or records
  logged on child loggers such as `typesafe_sdk.x`; SDK 0.7.2 uses neither, and the `<0.8` pin keeps
  it so, but a later SDK that does needs this re-checked. **An injected client is the caller's
  responsibility:** the backend installs nothing for it, so redact its logging yourself. The request and response bodies still
  contain your state and the answers, so keep `TYPESAFE_LOG_LEVEL` unset in notebooks whose state
  is sensitive, and do not paste its output into a pull request.
- Recorded fixtures contain the answers and provenance only, never the state. Keep notebook
  output free of the key as always (`CONTRIBUTING.md` section 1).

## Lab runs

The decision labs (`src/jev_cookbook/labs/`) run offline by default and never read the key on
their own. `jev_cookbook.labs.run` is the one place that runs a selection of labs live. It
composes `LiveBackend` and does not reimplement its budget, retries, redaction or option checks.

**Opt-in needs all of these, in code and in the environment:** a `LiveSettings(model=...,
max_requests=...)` object (no model or cap is assumed), `JEV_COOKBOOK_LIVE=1`,
`TYPESAFE_API_KEY`, and the optional `live` extra. An injected `client` does not waive any of
these. A flag or a key alone changes nothing: a selection with no `LiveRun` is scripted, exactly as
`Lab.run()` always was. A live failure never falls back to scripted answers.

- **Preview.** `preview(scenarios, settings)` sends nothing and needs neither the SDK nor a key.
  It runs each scenario offline to learn its requests, then validates the whole selection: a Box
  lab needs `jev-1.14.0`, image labs need `images=True`, and a `TYPESAFE_BASE_URL` override to
  another host is refused. Every refusal raises `SelectionError` with zero requests sent. For each
  planned request the preview shows its state, the question definitions, and each image by
  reference, size and, when the lab gives one, a text description of what it shows and where it
    sits in the full image (the lab's own mapping of crop coordinates), and the image copies per
    request, counted as `LiveBackend` counts them (each
  use of a reference is one copy); image bytes are never shown. Long values are cut and labelled; `text(full=True)`
  and `as_dict(full=True)` show them whole. The estimates are labelled as estimates. Later requests
  depend on earlier answers, so a live run may send different ones.
- **One budget per run.** `LiveRun(name, settings)` owns exactly one `LiveBackend` and therefore one
  attempt cap for its whole life. Every lab in a selection, both scenarios, errors and retries draw
  on that cap. It is a context manager, and `close()` releases only a client the run built itself;
  an injected client stays yours.
- **Notebook pattern: fetch or create, never `new=True`.** `open_run(name, settings)` returns the run
  already started under `name` in this process, with the budget it has left, or starts it. Use it
  in every cell that runs a selection, and assign it (`run = open_run(...)`). Do not use `with` in a
  cell: leaving the block closes the run, and a closed run cannot be opened again. Close the run
  yourself once its work is finished. Opening a closed run raises `RunClosed` and does not
  restore its spent attempts. `RunClosed` is a subclass of `RunNameInUse` (both are `RuntimeError`),
  so catch `RunClosed` first when the two need different handling. A direct `run.backend.decide()` holds the run's busy lock for the whole
  call, so no selection can start beside it; it is refused, sending nothing, while a selection or
  another direct call is running on the run, and once `JEV_COOKBOOK_LIVE` is no longer `1`.
  `get_run(name)` fetches an existing run and raises `LookupError` if there is none. A cell that contains `new=True` refills the cap each time it runs,
  because `new=True` discards the earlier run and starts a fresh budget. Keep `new=True` out of any
  cell you re-run. Constructing `LiveRun` again with a name already used raises `RunNameInUse`,
  reporting the attempts spent. `open_run` refuses a different `settings` for the same name.
- **One selection at a time.** A second `run_selection` on a run that is still running raises
  `RunBusy`. Two selections on one run would mix their per-scenario figures.
- **Stopping.** `run_selection(scenarios, live=run)` validates everything before the first request,
  then runs the labs in order. A budget exhaustion, service or response error, configuration
  problem or lab error stops the selection: `RunReport.stop` gives the reason, the scenario, and
  the decisions, attempts and retries sent for it. Completed scenarios stay in `RunReport.results`.
  The stopped lab's successful requests are kept in `stop.partial_trace` (the scripted trace
  format, labelled partial). Nothing is sent after a stop.
- **Ctrl-C.** A KeyboardInterrupt still ends the selection. It propagates, and the report of what
  completed and was paid for is attached to it as `exc.partial_report`, with the stop reason
  `interrupted`. The run itself stays usable afterwards, and its `usage_complete` stays false,
  because the interrupted request may have been billed.
- **What a live result reports.** Per scenario: decisions (successful answers), attempts (including
  retries), retries (only retries actually sent), the model requested and the model returned, the
  answer source (`recorded`), and the attempts remaining. The run's ledger reports `usage` only when
  the service returned token counts, and never shows an absent count as zero. It also reports
  `calls_without_usage` and `usage_complete`. `usage_complete` is true only when at least one call
  succeeded, every attempt sent succeeded, and every successful call reported its counts. An attempt
  that did not succeed (a timeout, an answer that does not fit the questions, or a Ctrl-C) may have
  been processed and billed, and its counts are not kept. Once false it stays false for the run.
  Scripted results keep exactly the keys `Trial.finish` returns.
- **Decision bounds.** `MAX_DECISIONS` in `labs/catalog.py` gives the most decisions each lab
  scenario can make, as `(default, challenge)`, read from each lab's loops and early exits. Answers
  can end a lab early or skip questions, so a run may make fewer decisions than its bound, but no
  answer makes a lab ask more. `tests/test_lab_run.py` checks that scripted and alternate-answer runs
  never exceed them. A bound of `None` would mean no fixed bound; the preview would then say so.
- **Cap below the estimate.** Allowed. The preview then says the run may stop early. A cap is never
  raised to fit an estimate.
- **Model mismatch.** A pinned model (`jev-1.13.0`, `jev-1.14.0`) whose answer names a different
  model stops the run as `model mismatch`. The decision is not counted and its answer is not
  recorded, but the attempt that produced it, and any tokens the service reported, are counted. The
  check compares the exact returned name with the requested one; `jev-1.14`, `JEV-1.13.0` or a
  name with a suffix is not a pinned ID and is not checked. Aliases (`jev-latest`, `jev-preview`)
  may answer with any version and are never stopped. This check has not been tried against the
  real service, so the exact string it returns for a pinned ID is unverified. If a pinned run stops
  as `model mismatch`, do not assume the answer was wrong: read the returned name in the output,
  confirm the model ID with the service's model list, and rerun with the name it actually returns
  if that is the intended model.
- **Terminal (`python -m jev_cookbook.labs`).** The CLI is a thin wrapper over this module. Without
  `--live` every command is unchanged and scripted. `--preview` calls `preview()` and sends nothing.
  `--live` needs `--model` and `--max-requests`, the environment switch and key, and the SDK. A
  whole level or `--all` also needs `--confirm-bulk`, and shares one cap. Exit codes: `0` complete,
  `1` stopped with labelled partial results, `2` nothing was sent (bad settings, a refused selection,
  or a missing key, switch or SDK), `130` Ctrl-C. Messages go to stderr, and `--json` writes only
  JSON to stdout: a list of rows, or one object with `--preview`. No flag accepts a key. A value
  that fails its check is refused without being printed, and an unknown argument is never printed. A
  model ID or cap that passed its check can appear in later messages. See the examples in
  [the lab guide](../labs/README.md#preview-live-and-back-to-offline).

The per-call budget of `get_backend()` is unchanged, and recipes still rely on it. Only lab runs
get the shared budget described here.

## Live sections in notebooks

A decision-lab notebook can ask Jev the same question as its scripted lesson, in one code cell
(`live_section` in `jev_cookbook.labs.exercise`). It composes `labs/run.py` and keeps no results
of its own. Nothing is sent unless the reader sets two switches to `True` in that cell.

**Setup, once.**

1. Install the optional SDK: `python -m pip install -e ".[live]"` in the repository.
2. Put the key and the environment switch in your terminal, before you start Jupyter:
   `read -rs TYPESAFE_API_KEY && export TYPESAFE_API_KEY`, which keeps the key out of the shell
   history, and `export JEV_COOKBOOK_LIVE=1`. Never paste a key into a cell,
   a widget, a command argument or an output. A cell never asks for one.
3. Choose `MODEL`, a pinned name such as `jev-1.14.0`. A notebook accepts only pinned names, so each
   labelled result is for a fixed model and the answer can be checked against it. An alias such as
   `jev-latest` is refused there. The command line also accepts `jev-latest` and `jev-preview`,
   because a terminal user may want the moving model and its output records the model that answered.
   Box questions need a model that accepts a Box.
4. Choose `MAX_REQUESTS`, the cap: the most requests the run may send, retries included. A run
   sends its requests to TypeSafe's service with your key, and they may be billed.

**The cell.** `LIVE = False` and `SEND = False` are on the first two lines, so running the cell
always uses what is visible. Then:

- `LIVE = False` runs the scripted lesson offline, whatever `SEND` says. It never reads the key,
  the environment switch or a client.
- `LIVE = True` and `SEND = False` prints the preview: each request the run would make, and the
  attempts spent and left in this run. It sends nothing.
- `LIVE = True` and `SEND = True` prints the same preview, then sends, then prints one table: the
  scripted lesson beside Jev's answer for each lab, with the model requested and the model returned.
  A lab that did not run is shown as "not reached".
- Anything other than `True` or `False` for either switch is refused, and nothing is sent.

**Each run.** Running the cell again asks again. It counts against the same cap, and the cell says so
before it sends. Labs that already ran are run again, not kept. A changed model or cap for a run that
has started is refused, with the values to put back. When the cap is spent, the cell says so and
does not offer to send. Restarting the kernel starts a new cap for that notebook only.

**Interrupts.** An interrupt during the preview, during a request, or while the table is printed ends
in the same cell: it shows the outcomes received, or "no result recorded", and the attempts spent,
read from the run itself. An interrupt during the scripted lesson, before anything is sent, is an
ordinary interrupt of that cell, and nothing was sent. An interrupted request may still have been
billed.

**Saving.** A notebook saved with `SEND = True` sends again on Restart and Run All, under a full cap
after a restart. Set `SEND` back to `False` before you save.

**Edits.** A setting changed with `temporary()` reaches the call when the `with` block wraps the call,
in the same cell. An edit reaches the call whether it was made in that cell or in an earlier one. The
preview shows it only when it changes what is asked, for example a new drink option. A price or a
threshold, such as the café's surcharge, is in no request, so the preview is the same; it changes only
what Python does with the answers. With the surcharge at 125 cents, the scripted default quote is
`$7.40` where the code had `$6.90`. The cell below runs only the challenge, so it shows the change
only if Jev names a cup:

```python
with temporary(SIZE_CENTS, large=LARGE_CENTS):
    live_result = live_section(
        "cafe_cart", live=LIVE, send=SEND, model=MODEL, max_requests=MAX_REQUESTS
    )
```

Only a `temporary()` block that has already ended is gone. An edit made through a scripted backend,
or through a keyword argument of a lab's `run()`, cannot reach the call, because a scenario holds
only the default or the challenge case.

**Bounds.** A lab's decision bound (`MAX_DECISIONS`) is for its unedited code. When the requests the
preview plans are more than that bound, the preview shows "no fixed bound" for that lab and prints
"Upper bound: none. The attempt cap is the only limit." The cap still limits what is sent.

**What leaves the machine** is stated in each notebook's own text, and it is checked against the
requests that the preview prints.

## Alternative backends: the System One Adapter (S08)

Decision: **deferred; the interface seam exists now, and the adapter is not an optional extra in
this change.**

What the source says (`https://github.com/typesafe-ai/system-one-adapter-python`, catalog
source S08): `SystemOneAdapterClient` is a drop-in replacement for `typesafe_sdk`'s `system_one`
call, backed by provider SDKs (OpenAI-compatible, Anthropic, Gemini) installed as its own extras.
Its `system_one(state=, questions=, model=)` returns a `typesafe_sdk.SystemOneResponse` subclass
with extra `usage` and `debug` fields, and takes a `provider=` argument. Each provider needs its
own credentials (not `TYPESAFE_API_KEY`), and its probabilities come from a generative model
that the adapter normalizes or discretizes by option.

Why deferred: the recipes that need it (50, model comparison and calibration; 55, adaptive model
routing) have to compare backends on identical labeled tasks, which is a design question about
fixtures per backend, per-backend replay keys or files, and cost accounting, not about transport.
A premature extra would also add provider keys and a second kind of `recorded` provenance (a model
string that is not a System One model) before the fixture format of #65 and the comparison design
of those recipes exist. Recorded provenance stays honest in the meantime: an adapter call is a real
API call, and the model string is whatever the provider returns.

The seam (so nothing needs to change later):

```python
from system_one_adapter import SystemOneAdapterClient  # not a dependency of jev_cookbook

backend = LiveBackend(
    "gpt-4o-mini",  # the model string sent
    client=SystemOneAdapterClient(structured_outputs=True, llm_answer_mode="probabilities"),
    request_kwargs={"provider": "openai"},  # passed to every system_one call
    max_requests=100,
)
```

This already type-checks against the contract above: `LiveBackend` only needs `system_one` and
SDK-shaped responses, and reads no environment variable for an injected client. The adapter's
extra `usage` block is parsed like any other, so it must have the System One shape
(`input_tokens` and `output_tokens` as non-negative integers or null; anything else raises
`LiveResponseError`), and its `debug` field is not read. This snippet is a design note, not a
tested path: no test builds an adapter client. Two cautions when it is used: the adapter's own provider
retries are invisible to the request budget (set them low), and one `system_one` call may make
several provider requests, so the budget counts calls to `system_one`, not provider requests. A
later issue should decide whether a named `AdapterBackend` (own opt-in variable, own key rules, a
fixture file per backend) belongs in `jev_cookbook` or in recipes 50 and 55 themselves.
