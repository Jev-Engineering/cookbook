# Getting started

[Cookbook](../README.md) · [Documentation](README.md) · [Glossary](glossary.md)

Compare two café orders, then run a notebook and try a routing rule of your own.
You need Git and Python 3.10 or newer. Once installed, these examples run offline
without an API key.

## 1. Install

```bash
git clone https://github.com/Jev-Engineering/cookbook.git
cd cookbook
python -m venv .venv
```

If your system calls Python 3 `python3`, use that name to create the environment.
On Debian or Ubuntu, `python3 -m venv .venv` can stop with “ensurepip is not available”.
Install the venv package with `sudo apt install python3-venv`, then run it again. Or, with
[uv](https://docs.astral.sh/uv/), run `uv venv --seed --clear .venv`. It replaces a partial `.venv` and installs `pip`.
Activate it with the command for your shell.

- **Linux or macOS** in Bash or Zsh — `. .venv/bin/activate`
- **Windows** in Git Bash — `source .venv/Scripts/activate`
- **Windows** in PowerShell — `.\.venv\Scripts\Activate.ps1`
- **Windows** in Command Prompt — `.venv\Scripts\activate.bat`

Run the remaining commands from the repository root. Install the cookbook and its
development tools, then try the [café lab](../labs/cafe_cart.md).

```bash
python -m pip install -e ".[dev]"
python -m jev_cookbook.labs cafe_cart --compare
```

“Make Blue a large” identifies one cup and gives a **$6.90** quote. “Make one of
those large” leaves the **$6.15** cart unchanged and asks for clarification.
Add `--trace` and look for `ask` in the final cup decision. Python knows the
new size but needs to know which drink to change.

## 2. Pick a notebook

- **Predict a decision.** The [guided workbook](../labs/notebook.ipynb) draws on the [25 labs](../labs/README.md), each with its own notebook.
- **Start the [100 recipes](../README.md#the-recipes).** [Recipe 01](../recipes/01-sentiment-classification/notebook.ipynb) classifies customer reviews.
- **Adapt an example.** [The template](../recipes/_template/notebook.ipynb) routes support tickets.

Each recipe’s README explains its questions, examples and results. The
[template](../recipes/_template/README.md) is a separate teaching example outside the catalog.

## 3. Run it offline

Pick the command for your notebook. Each one runs the cells in a fresh kernel
and **writes the outputs back to that folder’s `notebook.ipynb`**.

To run one lab once, offline, use its folder: `python tools/execute_notebook.py labs/cafe_cart` writes
that lab's outputs into its notebook. `git checkout -- labs/cafe_cart/notebook.ipynb` restores the committed copy. It also discards
your own predictions and edits in that file.

```bash
python tools/execute_notebook.py labs
python tools/execute_notebook.py recipes/01-sentiment-classification
python tools/execute_notebook.py recipes/_template
```

The [executor](recipe-template.md#executing-a-notebook) strips `JEV_COOKBOOK_*` and
`TYPESAFE_*` from the kernel environment, even if you have enabled live calls elsewhere.
Chart images can differ across plotting library versions. The examples use stored or
scripted answers, so their [metrics](offline-and-live.md) show how the code behaves
on those inputs. Measuring Jev’s performance requires live inference.

To step through the cells, install JupyterLab with `python -m pip install jupyterlab`.
Start `jupyter lab` from the repository root with `JEV_COOKBOOK_LIVE` unset or set to `0`.
Open the notebook in its own folder and select the environment you installed above.
For the workbook, clear the saved outputs before making your predictions.

## 4. Run a recipe's tests

```bash
python -m jev_cookbook.fixtures validate recipes/_template
python -m pytest recipes/_template
```

The first command checks the template’s stored examples. The tests check that each
request still matches its saved answer and that Python routes uncertain tickets to
review. Substitute `recipes/01-sentiment-classification` in both commands to check
recipe 01. For the full suite, extras and separate catalog audit, see
[Development](development.md).

## 5. Make your own recipe

Try changing one decision rule before writing a notebook. Start `python` at the
repository root and paste this example. It uses the template’s [routing code](../recipes/_template/helpers.py)
and a synthetic answer. No ticket is sent.

```python
from jev_cookbook import ChoiceAnswer, Provenance, load_helpers

helpers = load_helpers("recipes/_template")
answer = ChoiceAnswer.from_probabilities(
    {"billing": 0.85, "bug": 0.05, "account": 0.05, "none": 0.05},
    Provenance.synthetic(),
)
print(helpers.route("T-1", answer, 0.75).outcome)
print(helpers.route("T-1", answer, 0.90).outcome)
```

The answer has confidence 0.80. The first rule returns `billing-team`
and the second returns `review`. Swap the weights of `billing` and `none`. Why do
both rules now return `review`? Look at which destinations Python allows.

All 100 catalog folders already exist. The [scaffolder](recipe-template.md#the-scaffolder)
refuses to overwrite them.
For a new contribution, read the [recipe contract](../CONTRIBUTING.md) and
[template walkthrough](recipe-template.md#from-scaffold-to-a-running-notebook).

## 6. Switch to live

This step is optional and sends data. For a lab, the flags on
[Two ways to run a lab](live.md#two-ways-to-run-a-lab) cover what leaves the machine, billing, one
attempt cap and switching back. A recipe takes no flags: it goes live through the environment
variables below, with a cap per backend (default 25). Before you open a recipe, unset the key and the
switch that a lab run left in your shell. Check the recipe’s **Switch to live** section for supported
models and request counts before sending any data.
In a comparison notebook, a backend built for replay stays offline even when
another backend sends live requests.

Install the SDK with `python -m pip install -e ".[live]"`. For a live run in Jupyter,
set these variables in the shell that starts the server, then start a fresh kernel.

- `TYPESAFE_API_KEY` holds your private key. Keep it out of notebooks, fixtures and committed files.
- `JEV_COOKBOOK_LIVE` must be `1` to opt in.
- `JEV_COOKBOOK_LIVE_MODEL` selects a supported [model](https://docs.typesafe.ai/models) unless the recipe sets it in code.
- `JEV_COOKBOOK_LIVE_MAX_REQUESTS` limits attempts per backend, including retries. The default is 25.

[Recipe 01](../recipes/01-sentiment-classification/README.md#switch-to-live) needs
40 requests before retries, so the default budget would stop it early. Check the
[live setup](live.md#opt-in) and [budget guard](live.md#budget-guard) before
raising the limit. Return to [step 3](#3-run-it-offline) for an offline run.
