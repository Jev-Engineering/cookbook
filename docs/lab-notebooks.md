# Lab notebooks

[Documentation](README.md) · [Decision labs](../labs/README.md) · [Notebook style](notebook-style.md) · [Notebook CI](notebook-ci.md)

Each decision lab can have its own notebook at `labs/<slug>/notebook.ipynb`. The
notebook lets a reader predict, run the same code the CLI runs, change one value,
and reset. It runs offline with the scripted backend. Its optional last section can ask Jev the same
question, but only when the reader sets one visible switch (see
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
- Use `check_prediction(guess, expected, hint)` from `jev_cookbook.labs.exercise`. The caller
  computes `expected` from the lab code, never by typing a result into the notebook. A wrong
  answer gets the hint, which should name the rule that refused it. A right one is confirmed.
- Compute every number in the notebook. Do not type one into prose unless a test pins it.
- No stderr output, no absolute paths, no secrets, no widgets, no `input()` prompt.
- Commit the notebook with fresh outputs from `python tools/execute_notebook.py labs/<slug>`.

## The optional live section

A lesson can end with an optional live section that asks Jev the same question as the scripted
lesson. It comes after the reflection and is off unless the reader sets one visible switch. The
café (`labs/cafe_cart/notebook.ipynb`) and the workbook (`labs/notebook.ipynb`) use it. The helper
is `LiveComparison` and `LivePass` in `jev_cookbook.labs.exercise`. It composes `labs/run.py`
(`preview`, `open_run`, `run_selection`) and does not reimplement any of them.

The cells, in order:

1. **Setup text (markdown).** Install the optional SDK with `python -m pip install -e ".[live]"`.
   Set `TYPESAFE_API_KEY` and `JEV_COOKBOOK_LIVE=1` in the terminal before Jupyter starts. Say what
   leaves the machine. Never ask for a key in a cell, widget, argument or output. Say that restarting
   the kernel starts a new cap, and that a notebook saved with `LIVE = True` sends again on Restart
   and Run All.
2. **Switch (code).** `LIVE = False`, `MODEL = "..."` and `MAX_REQUESTS = ...`, one line each, with a
   comment. There is no default model and no default cap in the helper. `tools/lab_ci.py check`
   requires exactly one `LIVE = False` line in every committed notebook that has the switch.
3. **Preview (code).** `check = LiveComparison(run_name, scenarios)` (add `images=True` for an image
   lab), then `print(check.preview(live=LIVE, model=MODEL, max_requests=MAX_REQUESTS))`. It sends
   nothing and needs neither the SDK nor a key. It shows the attempts spent and left in this run,
   and the requests that a run would send. It refuses, in plain words, a model that is not a pinned
   name, a cap below 1, a Box with the wrong model, and settings that differ from the run's.
4. **Run (code).** `live_pass = None`, then `live_pass = check.run(live=LIVE, model=MODEL,
   max_requests=MAX_REQUESTS)`, then `print(live_pass.text())`. The text prints each lab once,
   the stop once when there is one, and the interruption if there was one.
5. **Table and question (code, then markdown).** One row for the scripted lesson and one for the
   live run, each with its source (the model requested and the model returned), and a question
   about what changed and why. The scripted prediction and its feedback stay as they were.

What the run does, and what it refuses:

- **Offline by default.** With `LIVE = False` the run uses the scripted scenarios. It never reads the
  key, never builds a client and never looks at `JEV_COOKBOOK_LIVE`, so Restart and Run All stays
  offline even with a key and the switch set in the environment.
- **Values the reader sees.** `run` takes the values in the switch cell at the moment it runs. It
  sends only when those values equal the last live preview of the same run in this kernel. Any other
  difference (a changed cap, a changed model, a run with no preview) is refused and sends nothing.
  Turning `LIVE` back to `False` needs no preview at all.
- **One cap per run name.** The first live run starts the cap. Running the cell again continues it,
  and labs already paid for are kept and not sent again. A lower or higher cap, or another model, is
  refused, because the run keeps the settings it started with. The refusal says what to put back.
  Do not give the section a new run name to get around a cap: that starts a new one.
- **Restarting the kernel starts a new cap.** The preview and the run both say so.
- **Interrupts.** An interrupt keeps the results that finished, shows them, and says that an
  interrupted request may still have been billed.
- **Stops.** A budget exhaustion, service error or lab error stops the run and is printed once,
  with what was sent for that lab. Nothing after the stop is sent.
- **Live results never score.** The scripted prediction is scored only against the scripted lesson.
  A valid different live answer is not a wrong prediction, and it may be wrong itself.

Edits and what they can reach. The helper runs the lab's own code, with its module settings as they
are when the run happens.

- A setting changed with `temporary()` reaches the live section only if the preview and the run are
  in the same cell and inside the same `with` block, because `temporary` changes the setting for the
  whole process. The run refuses if the requests differ from the preview, so the preview and the run
  must see the same edit. Put the edit, the preview and the run in one cell:

  ```python
  with temporary(SIZE_CENTS, large=LARGE_CENTS):
      print(check.preview(live=LIVE, model=MODEL, max_requests=MAX_REQUESTS))
      live_pass = check.run(live=LIVE, model=MODEL, max_requests=MAX_REQUESTS)
  ```

- An edit made through a scripted backend, or through a keyword argument of a lab's `run()`, cannot
  reach the live section, because a `Scenario` holds only the default or the challenge case. Authors
  of new notebooks must say so, or pick a different scenario.
- The lab's bound on decisions (`MAX_DECISIONS`) is for the unedited lab. If the requests in the
  preview are more than that bound, the preview shows no bound and says why. The cap still limits
  what is sent, so an edit that adds loop steps can exceed the bound and still stop at the cap.

Early stops: a lab can finish early without the result a cell expects. A café order can ask for a
clarification before any cup, cart or price exists, so the cell must not read
`trace[-1]["state"]["correction"]` or `details["total_cents"]` as if they were always there. The
workbook's cells read optional keys (`details.get("bounds")`) and say what happened when a step is
absent. The tests in `tests/test_live_pilot.py` run the real labs with a counting fake client to
reach early stops.

For an image lab, the same cells work. Pass `images=True` to `LiveComparison`, and use a model that
accepts a Box when the lab asks one. The workbook does this for its feeder, key and seal examples.
The preview reports the image copies each request sends; image bytes are never printed.

For the other levels, choose the scenarios that carry the prediction. The helper is the same for every
level, so an author of another notebook copies the cells and changes the run name, the scenarios and
the table.

```python
from jev_cookbook.labs.catalog import LABS
from jev_cookbook.labs.exercise import LiveComparison
from jev_cookbook.labs.run import Scenario

LIVE = False  # True sends the requests below to Jev
MODEL = "jev-1.14.0"  # a pinned name
MAX_REQUESTS = 6  # the cap for the whole run, retries included

lab = next(lab for lab in LABS if lab.slug == "cafe_cart")
check = LiveComparison("cafe-pilot", [Scenario(lab, challenge=True)])
print(check.preview(live=LIVE, model=MODEL, max_requests=MAX_REQUESTS))
live_pass = check.run(live=LIVE, model=MODEL, max_requests=MAX_REQUESTS)
print(live_pass.text())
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
