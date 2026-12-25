# Lab notebooks

[Documentation](README.md) · [Decision labs](../labs/README.md) · [Notebook style](notebook-style.md) · [Notebook CI](notebook-ci.md)

Each decision lab can have its own notebook at `labs/<slug>/notebook.ipynb`. The
notebook lets a reader predict, run the same code the CLI runs, change one value,
and reset. It runs offline with the scripted backend. Its optional last section can ask Jev the same
question, but only when the reader sets two visible switches (see
[the optional live section](#the-optional-live-section)). It never edits the installed
package, and it never changes a lab's `run()` except as described under
[Three routes](#three-routes-for-the-editable-control).

The first one is [the café order](../labs/cafe_cart/notebook.ipynb). Its guide is
[labs/cafe_cart.md](../labs/cafe_cart.md). The workbook at `labs/notebook.ipynb` is
separate: a tour of all five levels, not a per-lab notebook.

## The cell sequence

Use the same sequence in every lab notebook. The cell ids in the café notebook
(`cafe-question`, `cafe-prediction`, and so on) show one way to name them.

1. **Question, input and mode.** A markdown cell states the question, what the lab decides,
   and that its answers are scripted (synthetic typed answers, not a model's output). A code
   cell reads the input from the lab's own trace (or prints it). It shows no answer.
2. **Prediction.** A markdown cell asks one concrete question with a fixed set of answers.
   The code cell sets `guesses["<name>"] = None`. Leave it `None` until the reader decides.
3. **Reveal.** The reveal scores the prediction with `check_prediction`, then runs the default
   and the challenge through the lab's `run()`. It shows the decisive typed answer, the
   price or outcome, and the Python rule that acted on it, read from the code.
4. **One editable control.** A single cell holds one value, such as `LARGE_CENTS = 100`. It
   changes the lab for that cell only, using one of the [three routes](#three-routes-for-the-editable-control).
5. **Feedback from new evidence.** A code cell derives the expected result from lab code,
   checks it with an `assert`, and prints what changed and what stayed fixed.
6. **Reset.** The edit ends with the control cell: `temporary` restores the original value
   when that cell finishes, so the reset cell does not need to restore anything. The reset cell
   runs the original cases again and asserts that the outcomes equal the first reveal.
7. **Reflection.** A short markdown list: what changed, what stayed fixed, and when the
   program should ask for help.

## Output policy

Committed outputs are visible on GitHub, so the order matters.

- Say near the top that the answers are scripted, as the café notebook does in its first cell.
- Nothing before the **prediction** cell may show the decision, the price or the outcome. Showing
  the input is fine.
- The prediction cell is committed as `None`, with no output and no code comment that names an
  option or an answer. A blank answer is never scored as wrong.
- Each notebook has exactly one prediction, written `guesses["name"] = None` with double quotes.
  Options in the question are double-quoted strings, also for numbers and `True`/`False`, and the
  expected value is compared as `str(...)`. `tests/lab_checks.py` rejects a second prediction.
- Use `check_prediction(guess, expected, hint)` from `jev_cookbook.labs.exercise`. The caller
  computes `expected` from the lab code, never by typing a result into the notebook. A wrong
  answer gets the hint, which should name the rule that refused it. A right one is confirmed.
  Strings match ignoring case and surrounding spaces, and a list matches a tuple with equal items.
- Compute every number in the notebook. Do not type one into prose unless a test pins it.
- No stderr output, no absolute paths, no secrets, no widgets, no `input()` prompt.
- Commit the notebook with fresh outputs from `python tools/execute_notebook.py labs/<slug>`.

### What the leak check does

Each lab declares two literals in its own `tests/test_lab_<slug>.py`:

- `ANSWER_TERMS`, the words the reveal shows (the decisive answers and outcomes);
- `PREDICTION_OPTIONS`, the choices the prediction question lists.

`tests/test_lab_ci.py` runs `leaks` from `tests/lab_checks.py` on every published notebook. Before
the prediction cell, and ignoring case, it finds any `ANSWER_TERMS` word in:

- every markdown and code cell, including code comments;
- every output: stream text and every `text/*` entry of rich output (`text/plain`, `text/html`,
  `text/markdown`);
- the question cell right before the prediction, after its quoted `PREDICTION_OPTIONS` are
  removed. A quoted option in that cell is never flagged; any other use of a term there is.

The prediction cell must have no output and must contain no term. A published notebook whose
test file lacks the declarations, or does not run the learner path, fails with the file and the
missing name. An empty term, or a declaration that is not a literal, is reported the same way.

Prices and other numbers that the reveal shows later are answers too. Declare them as terms: the
café declares `"6.15"`, the challenge total, along with its outcomes.

What the check does not do: it cannot see paraphrases (“the correct cup is the one you did not
pick”), answers spelled another way, image content, or wording that uses no declared term. A
human reader must read the notebook for those before it is merged.

## The optional live section

A lesson can end with a live section: one text cell, one code cell and a reflection, as the café and
the workbook show. The pattern is the same for all five levels. A notebook needs no backend code of
its own; it calls `live_section` from `jev_cookbook.labs.exercise` with the lab slugs that carry the
prediction. Setup, the two switches, the cap, interrupts, saving and edits are described once in
[live sections in notebooks](live.md#live-sections-in-notebooks).

The rules for a notebook's author:

- Put `LIVE = False` and `SEND = False` on the first lines of the code cell, and call
  `live_section` in that cell with `live=LIVE` and `send=SEND`. `tools/lab_ci.py` requires exactly
  these, in the same cell, and refuses a `%` or `!` line, a `**` argument, a different expression for
  the switches, and direct use of `open_run`, `LiveRun`, `LiveBackend`, `run_selection` or `get_run`.
- Pass the lab slugs, for example `"cafe_cart"`. The helper finds each lab's challenge. `run_name`
  defaults to the slugs joined with `-live`, so two notebooks cannot share a run by accident; pass
  one only when a notebook needs a name of its own, as the workbook does.
- `describe(label, evidence)` gives the text each row shows: the answer Jev can change, in the terms
  the reflection asks about. It does not show the learner's prediction unless the live case is the
  predicted case. The live cell always runs the challenge, so a prediction about another case (the
  confirmed note, a replayed turn, an edited description) would read as wrong beside the row. Where
  the prediction is shown, read it with `try: ... except NameError`, so a cell run before the
  prediction cell prints no traceback. An early stop returns `None` for a key, so read each detail
  with a default. For a list use `or []`, and for a nested mapping `or {}`. For a number or a yes/no
  value test `is None` instead: `0.0` and `False` are real answers, and `or` would turn them into
  "none". The description must not raise. If it raises anyway, the cell shows the outcome and says
  the description failed.
- An edit made with `temporary()` goes in the same cell, around the call.
- Image labs pass the same call. Their preview counts the image copies per request.

### The three cells, in brief

- **Text cell.** The heading, then one sentence that names the case: "This runs the challenge: ...",
  saying what it is. If it is not the predicted case, say that the prediction is about another one.
  Then what this lab sends (checked against the preview's requests), "No images are sent." when it is
  true, billing and the cap, restarts, saving with `SEND` back to `False`, returning to offline with
  `LIVE` back to `False`, and which edits reach the call. A control passed to `run()` as a keyword
  argument, such as `RECEIVED` passed as `received`, cannot reach the call, because the live section
  passes no arguments to `run()`. A change to a module setting reaches the call when it is in place
  for the live cell. Then "A different live answer does not make your prediction wrong." Do not write
  "the same question" unless the lab's data allows it (see Test below).
- **Code cell.** `LIVE = False`, `SEND = False`, `MODEL = "jev-1.14.0"`, `MAX_REQUESTS` set to twice
  the challenge's scripted requests, the `show_row` description and one `live_section` call.
- **Reflection.** One bold `**Reflection.**` sentence, with no heading, asking one question that the
  printed row answers and that Jev's answer can change. Do not ask about a count that every answer
  gives the same way.
- **Kinds of lab.** Say what applies, in one line each:
  - *Same request as the default* (the challenge's first request equals the default's, as in
    `teach_back`, `facet_index`, `meeting_delta` and `outline_reflow`, as well as `SAME_INPUT_CHALLENGES`):
    say "same first request", which requests are shared, and that the rest can differ. A test checks
    the first request of each lab named in the shared test's `SAME_FIRST_REQUEST`.
  - *Scripted-only challenge* (`seam_shift`, `mask_test`, `reading_load`, `contact_tournament`,
    `switchback`): the challenge changes only the scripted answers. Say that only the scripted row has
    that twist, and Jev is not given it.
  - *Python-only challenge* (`circuit_breaker`, `end_of_turn`, `repeatability`, `complaint_map`): the
    challenge changes timing, a cutoff or repeated reports in Python. Say that.
  - *Images:* name each image sent and how many copies each request carries, checked against the
    preview (`switchback` sends up to 37 copies). Box questions need `jev-1.14.0`, and say why.
  - *Made-up times* (`end_of_turn`, `circuit_breaker`): say they are the lab's own made-up times, not
    the service's response time.
  - *The lab's own budget* (`plan_compiler`, `reading_load`): name it, and say that it is not
    `MAX_REQUESTS`.
  - *Scripted-answer controls* (`mask_test`, `plan_compiler`, `message_router`, `switchback`): a
    control that edits a scripted answer does not reach a live run, because Jev's answer replaces it.
- **Test.** The shared test requires, for every lab: `show_row` as the description; the three cells
  last; exactly one question mark in the reflection; `LIVE_ROWS` with the full expected challenge row,
  whether it shows the prediction, and the word the reflection uses; and a flipped run that reaches a
  different row. Adding a lab means one line in `LIVE_ROWS` and removing it from `WAITING`. A lab may
  say "the same question" or "can reach this call" only if its line in `TEXT_MAY_SAY` allows it.

### A copy-ready example

The code cell below is the café's own live cell, copied from its notebook, and a test checks that
it stays identical to that cell. Around it, a notebook needs two short cells:

- **Text cell (markdown).** A link to [live sections in notebooks](live.md#live-sections-in-notebooks),
  what this lab sends, and the restart and saving warning from that page.
- **Code cell.** The one below.
- **Reflection (markdown).** One question that the printed rows can answer.

```python
LIVE = False  # True: use Jev instead of the scripted answers
SEND = False  # with LIVE = True: False only previews; True sends
MODEL = "jev-1.14.0"  # a pinned model name
MAX_REQUESTS = 6  # the cap for the run, retries included

from jev_cookbook.labs.exercise import live_section  # noqa: E402


def cup_and_outcome(label, result):
    cups = [
        s["result"]["answers"]["cup"]["choice"]
        for s in result["trace"]
        if "cup" in s["result"]["answers"]
    ]
    return f"cup {cups[-1] if cups else 'not asked'}; {result['outcome']}"


live_result = live_section(
    "cafe_cart",
    live=LIVE,
    send=SEND,
    model=MODEL,
    max_requests=MAX_REQUESTS,
    describe=cup_and_outcome,
)
```

## Three routes for the editable control

Pick the smallest route that changes the value the learner names. Each example below is
executed by `tests/test_lab_ci.py`, so it stays correct.

### 1. A scoped settings change with `temporary`

Use this when the value is a module-level setting, such as `SIZE_CENTS` in the café.
`temporary` changes existing entries of a mapping, or attributes of a module, and restores
them even if the block raises. A misspelled name raises before anything changes.

```python
from jev_cookbook.labs.cafe_cart import SIZE_CENTS, run
from jev_cookbook.labs.exercise import temporary

with temporary(SIZE_CENTS, large=100):
    edited = run()
assert edited["details"]["total_cents"] == 715
assert run()["details"]["total_cents"] == 690
```

A setting whose key is not a valid keyword (a tuple key, for example) cannot be passed to
`temporary`. Replace the module attribute instead, with the same `temporary` call on the module.

### 2. Calling the lab's own inner function with a different argument

Use this when the value is an argument of a function the lab already defines, such as the
budget in `reading_load.replay`. Call that function directly; the lab's `run()` stays as it is.

```python
from jev_cookbook.labs.reading_load import replay

judgments = [
    {"ferry": "active"},
    {"ferry": "active", "island": "active"},
    {"ferry": "active", "island": "active", "pawn": "active"},
    {"timer": "active"},
]
assert replay(judgments, required={"ferry": (1, 3)}, budget=1)["over_budget"] == [2, 3]
assert replay(judgments, required={"ferry": (1, 3)}, budget=2)["over_budget"] == [3]
```

### 3. A scripted backend with an edited script

Use this when the learner should change an answer the model would give, such as a cup the
customer names. Pass a `ScriptedBackend` to `run(backend=...)`. The script returns the typed
answers, so the learner edits the script, not the lab.

```python
from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.cafe_cart import run


def unsure_about_the_cup(state, questions, rng):
    if "order" in state:
        return {"drink": "chai" if state["cup"] == "Blue" else "cocoa", "size": "regular"}
    return {"cup": "ask", "size": "large"}


assert run(backend=ScriptedBackend(unsure_about_the_cup))["outcome"] == "Clarify the correction"
```

### When none of these fits

Add one optional keyword argument to the lab's `run()`, with a default that leaves behavior,
calls and traces unchanged. Test that the default run is identical to the previous one, and
that the new value changes only what the notebook shows. Do not add a parameter that is
required, and do not add prompts, widgets or a second implementation of the decision.

## Authoring example

This is the shape of a lab's prediction, reveal and reset, with the café's names. Every value
the notebook checks is computed from the lab's own result. The test runs it as written.

```python
from jev_cookbook.labs.cafe_cart import CUPS, run
from jev_cookbook.labs.exercise import check_prediction

guesses = {"cup": None}  # the reader fills this in and runs the prediction cell
default = run()
challenge = run(challenge=True)

# The expected answer comes from the code: the cups whose size the correction changed.
before = challenge["trace"][-1]["state"]["cart"]
changed = [cup for cup in CUPS if challenge["details"]["cart"][cup] != before[cup]]
expected = changed[0] if changed else "neither"
print(check_prediction(guesses["cup"], expected, "Check the rule below.").message)

# The reset: after the edit ends, the same run must give the same details as the first run.
assert run(challenge=True)["details"] == challenge["details"]
```

With `guesses["cup"] = None` the first line says the prediction is unscored. The reader then
fills in the prediction cell and runs it again.

## The learner path

`run_learner_path(notebook, folder, guess=..., edits=...)` in `tests/lab_checks.py` runs a
scratch copy of a lab's notebook in a fresh offline kernel. It sets the prediction cell to `guess`
(Python source: `None` for blank, `'"Gold"'` for wrong, `'"neither"'` for right). Optionally it
replaces one line of code in `edits`, which must occur exactly once, such as the control value. It
returns the text of each cell, how many output images each cell shows, and the executed notebook,
so the lab's own assertions can read them. The notebook file itself is not changed.

```python
import tempfile
from pathlib import Path

from tests.lab_checks import run_learner_path

result = run_learner_path(
    Path("labs/cafe_cart/notebook.ipynb"),
    Path(tempfile.mkdtemp()),
    guess='"neither"',
    edits={"LARGE_CENTS = 100": "LARGE_CENTS = 125"},
)
assert "Default quote: Quote $7.40" in result["outputs"]["cafe-feedback"]
```

Each lab calls it from its own `tests/test_lab_<slug>.py`, with blank, wrong and right
predictions, as `tests/test_lab_cafe_cart.py` does. Run it from the repository root.

## Where the tests go

- Shared helpers: `tests/test_lab_exercise.py` (for `check_prediction` and `temporary`).
- A lab's own file, `tests/test_lab_<slug>.py`, holds everything specific to that lab: its
  `ANSWER_TERMS` and `PREDICTION_OPTIONS`, its learner path (blank, wrong and right predictions,
  run as a fresh kernel on a scratch copy), its edited case, and its reset. The café's are in
  `tests/test_lab_cafe_cart.py`: see `test_the_learner_path_runs_offline_for_each_prediction`,
  `test_notebook_edit_to_100_cents_changes_only_the_default_quote` and
  `test_the_reset_after_an_edit_returns_the_original_outcomes_and_surcharge`.
- The shared checks (`tests/lab_checks.py`), discovery, the execution path, the workflow
  contract, and the examples on this page: `tests/test_lab_ci.py`. A lab's pull request does not
  need an edit to `tests/test_lab_ci.py`; it needs only its own `tests/test_lab_<slug>.py`.

## Discovery and CI

`tools/lab_ci.py` matches each `labs/<slug>/notebook.ipynb` to an entry in
`src/jev_cookbook/labs/catalog.py`. It accepts a partial rollout. It fails on a duplicate
registry entry, an unknown slug, a notebook in any other place under `labs/`, a link to a
notebook that does not exist or that leaves the repository, and a published notebook that its
guide or `labs/README.md` does not link to.

```sh
python tools/lab_ci.py check
python tools/lab_ci.py matrix
```

The `Labs` workflow (`.github/workflows/labs.yml`) runs `lab_ci.py matrix`, then executes
each published notebook and the workbook in a scratch copy with `tools/execute_notebook.py`,
compares it with the committed file using `tools/check_notebook_fresh.py`, and runs
`tools/check_hygiene.py`. Its summary job, `Labs (execute)`, is the one name to require. The
recipe workflow, `notebooks.yml`, is unchanged.

To run one lab yourself, from the repository root:

```sh
python tools/execute_notebook.py labs/cafe_cart
python tools/check_notebook_fresh.py <committed copy> labs/cafe_cart/notebook.ipynb
```

Keep a lab folder to its notebook. A lab's code lives in `src/jev_cookbook/labs/<slug>.py`,
and its guide lives in `labs/<slug>.md`.
