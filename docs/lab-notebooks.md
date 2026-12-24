# Lab notebooks

[Documentation](README.md) · [Decision labs](../labs/README.md) · [Notebook style](notebook-style.md) · [Notebook CI](notebook-ci.md)

Each decision lab can have its own notebook at `labs/<slug>/notebook.ipynb`. The
notebook lets a reader predict, run the same code the CLI runs, change one value,
and reset. It runs offline with the scripted backend. It never edits the installed
package, and it never adds a parameter to a lab's `run()`.

The first one is [the café order](../labs/cafe_cart/notebook.ipynb). Its guide is
[labs/cafe_cart.md](../labs/cafe_cart.md). The workbook at `labs/notebook.ipynb` is
separate: a tour of all five levels, not a per-lab notebook.

## The cell sequence

Use the same sequence in every lab notebook. The cell ids in the café notebook
(`cafe-question`, `cafe-prediction`, and so on) show one way to name them.

1. **Question and input.** A markdown cell states the question and what the lab decides.
   A code cell reads the input from the lab's own trace (or prints it). It shows no answer.
2. **Prediction.** A markdown cell asks one concrete question with a fixed set of answers.
   The code cell sets `guesses["<name>"] = None`. Leave it `None` until the reader decides.
3. **Reveal.** The reveal scores the prediction with `check_prediction`, then runs the default
   and the challenge through the lab's `run()`. It shows the decisive typed answer, the
   price or outcome, and the Python rule that acted on it, read from the code.
4. **One editable control.** A single cell holds one value, such as `LARGE_CENTS = 100`. It
   runs the lab inside `temporary(...)`, which changes a settings entry or a module attribute
   for that block only.
5. **Feedback from new evidence.** A code cell derives the expected result from lab code,
   checks it with an `assert`, and prints what changed and what stayed fixed.
6. **Reset.** A code cell leaves the `temporary` block, runs the original cases again and
   asserts that the outcomes equal the first reveal. The reset proves the original state returns.
7. **Reflection.** A short markdown list: what changed, what stayed fixed, and when the
   program should ask for help.

## Output policy

Committed outputs are visible on GitHub, so the order matters.

- Nothing before the **prediction** cell may show the decision, the price or the outcome.
  Showing the input is fine. `labs/cafe_cart/notebook.ipynb` is checked for this by
  `tests/test_lab_ci.py`.
- The prediction cell is committed as `None`, so a reader who has not answered sees it as
  unscored. A blank answer is never scored as wrong.
- Use `check_prediction(guess, expected, hint)` from `jev_cookbook.labs.exercise`. The caller
  computes `expected` from the lab code, never by typing a result into the notebook. A wrong
  answer gets the hint. A right one is confirmed.
- Compute every number in the notebook. Do not type one into prose unless a test pins it.
- No stderr output, no absolute paths, no secrets, no widgets, no `input()` prompt.
- Commit the notebook with fresh outputs from `python tools/execute_notebook.py labs/<slug>`.

## Authoring example

This is the shape of a lab cell, with the café names. Adapt the names to your lab; keep the order.

```python
from jev_cookbook.labs.cafe_cart import SIZE_CENTS, run
from jev_cookbook.labs.exercise import check_prediction, temporary

expected = "neither"  # computed from the lab's result, not typed in
verdict = check_prediction(guesses["cup"], expected, "Check the rule below.")
print(verdict.message)

with temporary(SIZE_CENTS, large=LARGE_CENTS):  # the one editable control
    edited = run()

assert run()["outcome"] == "Quote $6.90"  # the reset: original outcomes return
```

`temporary` accepts a mapping (it sets and then restores each key, removing keys it
added) or a module (it sets and restores attributes). Both restore even if the block raises.

## Where the tests go

- Shared helpers: `tests/test_lab_exercise.py`.
- A lab's edited case and its reset: `tests/test_lab_<slug>.py`. The café edits the surcharge
  to 100 and checks the $7.15 quote and the unchanged $6.15 challenge, then resets. See
  `test_notebook_edit_to_100_cents_changes_only_the_default_quote` and
  `test_the_reset_after_an_edit_returns_the_original_outcomes_and_surcharge`.
- Discovery, the execution path, and the learner path (blank, wrong, right predictions in a
  fresh kernel): `tests/test_lab_ci.py`.

## Discovery and CI

`tools/lab_ci.py` matches each `labs/<slug>/notebook.ipynb` to an entry in
`src/jev_cookbook/labs/catalog.py`. It accepts a partial rollout, and it fails on a
duplicate registry entry, an unknown slug, a link to a notebook that does not exist, or a
published notebook that its guide or `labs/README.md` does not link to.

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
