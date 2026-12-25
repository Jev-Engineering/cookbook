"""The 25 labs' scripted cases, through the CLI's comparison, and what each notebook really runs (#910).

The 50 scripted scenarios (25 labs, default and challenge) are the reference in
``tests/fixtures/lab_scenarios_baseline50.json``, a byte copy of what
``python -m jev_cookbook.labs --all --compare --json`` printed before the learner notebooks.

The notebook test opens every lab notebook and runs its code cells in order, in one process, with
each lab module's ``run`` wrapped so the test records every report the notebook gets back. The
default case is the first call with no keyword arguments, and the challenge is the first call with
only ``challenge=True``: the same two calls a learner reads. Each must equal the matching
comparison row (outcome, call count and details), so a notebook that runs the wrong case, or no
longer calls ``run()``, fails here.
"""

from __future__ import annotations

import ast
import functools
import importlib
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from jev_cookbook.labs.__main__ import main
from jev_cookbook.labs.catalog import LABS

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).resolve().parent / "fixtures" / "lab_scenarios_baseline50.json"


def compare_output() -> str:
    out = io.StringIO()
    with redirect_stdout(out):
        main(["--all", "--compare", "--json"])
    return out.getvalue()


@pytest.fixture(scope="module")
def rows() -> dict[tuple[str, str], dict]:
    data = json.loads(compare_output())
    return {(row["slug"], row["scenario"]): row for row in data}


def _run_notebook_recording(slug: str) -> dict[str, dict]:
    """Execute a lab notebook's code cells in this process and return its default and challenge reports."""
    notebook = json.loads((ROOT / "labs" / slug / "notebook.ipynb").read_text("utf-8"))
    module = importlib.import_module(f"jev_cookbook.labs.{slug}")
    original = module.run
    seen: list[tuple[dict, dict]] = []

    @functools.wraps(original)  # keeps the signature the notebook inspects
    def recording_run(*args, **kwargs):
        report = original(*args, **kwargs)
        seen.append((kwargs, report))
        return report

    namespace: dict = {"__name__": "__main__"}
    module.run = recording_run
    cwd = os.getcwd()
    try:
        os.chdir(ROOT / "labs" / slug)
        with redirect_stdout(io.StringIO()):
            for cell in notebook["cells"]:
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"])
                exec(compile(ast.parse(source), f"{slug}:{cell['id']}", "exec"), namespace)
    finally:
        os.chdir(cwd)
        module.run = original
    default = next((r for k, r in seen if not k), None)
    challenge = next((r for k, r in seen if k == {"challenge": True}), None)
    found = {}
    if default is not None:
        found["default"] = default
    if challenge is not None:
        found["challenge"] = challenge
    return found


def _as_json(report: dict) -> dict:
    return json.loads(json.dumps({k: report[k] for k in ("outcome", "calls", "details")}))


@pytest.fixture(scope="module")
def notebook_runs() -> dict[str, dict]:
    runs: dict[str, dict] = {}
    for lab in LABS:
        try:
            runs[lab.slug] = _run_notebook_recording(lab.slug)
        except Exception as error:  # reported per lab by the test, not as one fixture error
            runs[lab.slug] = {"__error__": f"{type(error).__name__}: {error}"}
    return runs


def test_the_comparison_is_25_labs_with_two_scripted_scenarios_each(rows):
    data = json.loads(compare_output())
    assert len(data) == 50
    assert sorted({row["slug"] for row in data}) == sorted(lab.slug for lab in LABS)
    assert len({lab.slug for lab in LABS}) == 25
    for lab in LABS:
        assert sorted(s for (slug, s) in rows if slug == lab.slug) == ["challenge", "default"]
    assert {row["mode"] for row in data} == {"scripted"}
    assert all("trace" not in row for row in data)


def test_the_fifty_scripted_scenarios_are_byte_identical_to_the_baseline():
    assert compare_output() == BASELINE.read_text("utf-8")


@pytest.mark.parametrize("lab", LABS, ids=lambda lab: lab.slug)
@pytest.mark.parametrize("scenario", ["default", "challenge"])
def test_a_notebook_really_runs_the_case_the_comparison_reports(lab, scenario, notebook_runs, rows):
    runs = notebook_runs[lab.slug]
    if "__error__" in runs:
        pytest.fail(f"{lab.slug}'s notebook does not run: {runs['__error__']}")
    assert scenario in runs, f"{lab.slug}'s notebook never calls run() for the {scenario} case"
    actual = _as_json(runs[scenario])
    expected = {k: rows[(lab.slug, scenario)][k] for k in ("outcome", "calls", "details")}
    assert actual == expected
