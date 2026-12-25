"""The live section of the café and the workbook, run in real kernels.

Each test runs cells in a fresh kernel, in the order it lists, so cell order and re-runs are real.
A fake client is installed in the kernel before the cells run; it counts every send in a file and
can interrupt a request on request. The key is a dummy assembled here. No network, no real key.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest
from jupyter_client.manager import AsyncKernelManager
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_notebook

from jev_cookbook.labs import cafe_cart
from jev_cookbook.labs import run as run_module
from jev_cookbook.labs.catalog import LABS
from jev_cookbook.labs.exercise import live_section
from jev_cookbook.labs.run import Scenario, preview

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import json  # noqa: E402

import lab_ci  # noqa: E402
from execute_notebook import KERNEL_NAME, RunningInterpreterSpecs  # noqa: E402

CAFE = ROOT / "labs" / "cafe_cart" / "notebook.ipynb"
WORKBOOK = ROOT / "labs" / "notebook.ipynb"
DUMMY = "-".join(["dummy", "not", "a", "key", "0123456789"])
LAB = {lab.slug: lab for lab in LABS}

# Installed in the kernel: a counting fake client behind the live backend, plus the two patches
# the interrupt tests need. Answers have the service's shape, as in tests/test_lab_run.py.
FAKE_PRELUDE = """
import importlib.util, json, os, sys, types

if importlib.util.find_spec("typesafe_sdk") is None:
    # The optional SDK is not installed (the py3.10 shards): a stand-in lets the live path build
    # its fake client. The fake replaces every client, so the stand-in is never called.
    _stub = types.ModuleType("typesafe_sdk")

    class RetryPolicy:
        def __init__(self, **options):
            self.options = options

    class TypeSafeClient:
        def __init__(self, **options):
            raise AssertionError("tests inject a fake client; no SDK client is built")

    class Image:
        def __init__(self, data):
            self.data = data

    _stub.RetryPolicy, _stub.TypeSafeClient, _stub.Image = RetryPolicy, TypeSafeClient, Image
    sys.modules["typesafe_sdk"] = _stub
from jev_cookbook import BoxAnswer, ChoiceAnswer, NoulAnswer, Provenance, ScoreAnswer
from jev_cookbook.labs import exercise as _exercise
from jev_cookbook.labs import run as _run


def _answer(question):
    kind, names = question["type"], list(question.get("criteria", []))
    prov = Provenance.synthetic()
    if kind == "noul":
        body = NoulAnswer(0.97, prov).to_dict()
    elif kind == "choice":
        weights = [9.0] + [1.0] * (len(names) - 1)
        body = ChoiceAnswer.from_probabilities({n: w / sum(weights) for n, w in zip(names, weights)}, prov).to_dict()
    elif kind == "score":
        weights = [1.0] * (len(names) - 1) + [9.0]
        body = ScoreAnswer.from_probabilities([w / sum(weights) for w in weights], names, prov).to_dict()
    else:
        body = BoxAnswer(dict(left=0.25, top=0.25, right=0.75, bottom=0.75), 0.95, prov).to_dict()
    body.pop("provenance", None)
    return body


class _Resp:
    request_id = "req-pilot"

    def __init__(self, body):
        self._body = body

    def model_dump_json(self):
        return json.dumps(self._body)


class _Fake:
    def system_one(self, **kwargs):
        with open(os.environ["PILOT_COUNT"], "a") as handle:
            handle.write("sent\\n")
        with open(os.environ["PILOT_COUNT"]) as handle:
            number = sum(1 for _ in handle)
        if os.environ.get("PILOT_INTERRUPT_AT") == str(number):
            raise KeyboardInterrupt
        answers = {name: _answer(q) for name, q in kwargs["questions"].items()}
        served = os.environ.get("PILOT_RETURN_MODEL") or kwargs["model"]
        return _Resp({"model": served, "usage": {"input_tokens": 1, "output_tokens": 1}, "answers": answers})

    def close(self):
        pass


_real_backend = _run.LiveBackend
_run.LiveBackend = lambda model, *, client=None, **options: _real_backend(model, client=_Fake(), **options)

_patch = os.environ.get("PILOT_PATCH")
if _patch == "before":
    def _refuse_before_any_request(*args, **kwargs):
        raise KeyboardInterrupt
    _exercise.open_run = _refuse_before_any_request
if _patch == "after":
    _orig_selection = _exercise.run_selection

    def _interrupt_after_the_last_request(scenarios, *, live=None):
        if live is None:
            return _orig_selection(scenarios)
        _orig_selection(scenarios, live=live)
        raise KeyboardInterrupt
    _exercise.run_selection = _interrupt_after_the_last_request
"""


def code_sources(path: Path) -> list[str]:
    cells = json.loads(path.read_text("utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def cell_with(path: Path, marker: str) -> str:
    return next(src for src in code_sources(path) if marker in src)


def switch(source: str, *, live=None, send=None, model=None, cap=None) -> str:
    """The same cell with its visible switches replaced, as a reader would edit them."""
    for name, value in (("LIVE", live), ("SEND", send), ("MODEL", model), ("MAX_REQUESTS", cap)):
        if value is not None:
            source, count = re.subn(
                rf"^{name} = .*$",
                f"{name} = {value!r}".replace("'", '"'),
                source,
                count=1,
                flags=re.M,
            )
            assert count == 1, name
    return source


def run_kernel(
    tmp_path, cells, *, key=True, live_env=True, interrupt_at=None, patch=None, returned_model=None
):
    """Run ``cells`` in one fresh kernel, after the fake is installed. Returns (texts, sends, errors)."""
    count = tmp_path / "count.txt"
    count.write_text("", "utf-8")
    env = dict(os.environ)
    env.pop("JEV_COOKBOOK_LIVE", None)
    env.pop("TYPESAFE_API_KEY", None)
    if key:
        env["TYPESAFE_API_KEY"] = DUMMY
    if live_env:
        env["JEV_COOKBOOK_LIVE"] = "1"
    env["PILOT_COUNT"] = str(count)
    env.pop("PILOT_INTERRUPT_AT", None)
    env.pop("PILOT_PATCH", None)
    env.pop("PILOT_RETURN_MODEL", None)
    if returned_model is not None:
        env["PILOT_RETURN_MODEL"] = returned_model
    if interrupt_at is not None:
        env["PILOT_INTERRUPT_AT"] = str(interrupt_at)
    if patch is not None:
        env["PILOT_PATCH"] = patch
    nb = new_notebook(
        cells=[new_code_cell(FAKE_PRELUDE, id="prelude")]
        + [new_code_cell(source, id=f"cell-{number}") for number, source in enumerate(cells)]
    )
    manager = AsyncKernelManager(
        kernel_name=KERNEL_NAME, kernel_spec_manager=RunningInterpreterSpecs()
    )
    client = NotebookClient(
        nb,
        km=manager,
        kernel_name=KERNEL_NAME,
        timeout=300,
        allow_errors=True,
        resources={"metadata": {"path": str(tmp_path)}},
    )
    client.execute(env=env)
    texts = [
        "".join(o.get("text", "") for o in c.outputs if o["output_type"] == "stream")
        for c in nb.cells[1:]
    ]
    errors = [o for c in nb.cells[1:] for o in c.outputs if o["output_type"] == "error"]
    sends = len([line for line in count.read_text("utf-8").splitlines() if line])
    return texts, sends, errors


def cafe_cell(**changes):
    return switch(cell_with(CAFE, "live_section("), **changes)


# -- the café, in real kernels ----------------------------------------------------------------


def test_offline_run_all_with_a_key_and_the_flag_sends_nothing(tmp_path):
    cells = code_sources(CAFE)
    texts, sends, errors = run_kernel(tmp_path, cells)
    assert not errors and sends == 0
    assert "Mode: OFFLINE" in texts[-1] and "not run (LIVE is False)" in texts[-1]


def test_offline_with_send_true_still_sends_nothing(tmp_path):
    texts, sends, errors = run_kernel(tmp_path, [cafe_cell(live=False, send=True)])
    assert not errors and sends == 0
    assert "Mode: OFFLINE" in texts[-1]


def test_the_preview_sends_nothing_and_says_so(tmp_path):
    texts, sends, errors = run_kernel(tmp_path, [cafe_cell(live=True, send=False)])
    assert not errors and sends == 0
    assert "Nothing was sent. Set SEND = True" in texts[-1]
    assert "Live run (no request is sent by this preview)" in texts[-1]
    assert "Jev live" not in texts[-1]


def test_send_runs_once_and_prints_one_table_with_source_labels(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, model="jev-1.14.0", cap=6)]
    )
    assert not errors and sends == 3
    assert "requested jev-1.14.0, returned jev-1.14.0" in texts[-1]
    assert "Attempts: 3 of 6 spent, 3 left." in texts[-1]
    assert "scripted  Clarify the correction" in texts[-1]


def test_switching_live_off_after_a_send_sends_nothing(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path,
        [
            cafe_cell(live=True, send=True, cap=6),
            cafe_cell(live=False, send=True),
        ],
    )
    assert not errors and sends == 3
    assert "Mode: OFFLINE" in texts[-1]


def test_a_lower_cap_for_a_started_run_is_refused_and_says_what_to_restore(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path,
        [
            cafe_cell(live=True, send=True, cap=6),
            cafe_cell(live=True, send=True, cap=1),
        ],
    )
    assert not errors and sends == 3
    assert "started with model jev-1.14.0 and cap 6" in texts[-1]
    assert "Put back those values" in texts[-1]


def test_a_raised_cap_for_a_started_run_is_refused(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path,
        [
            cafe_cell(live=True, send=True, cap=6),
            cafe_cell(live=True, send=True, cap=12),
        ],
    )
    assert not errors and sends == 3
    assert "Nothing was sent" in texts[-1]


def test_a_changed_model_for_a_started_run_is_refused(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path,
        [
            cafe_cell(live=True, send=True, cap=6),
            cafe_cell(live=True, send=True, cap=6, model="jev-1.13.0"),
        ],
    )
    assert not errors and sends == 3
    assert "started with model jev-1.14.0" in texts[-1]


def test_running_again_says_so_and_stays_within_the_cap(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path,
        [
            cafe_cell(live=True, send=True, cap=4),
            cafe_cell(live=True, send=True, cap=4),
        ],
    )
    assert not errors and sends == 4
    assert "Running again counts against the same cap of 4 attempts" in texts[-1]
    assert "Attempts: 4 of 4 spent, 0 left." in texts[-1]


def test_an_interrupt_during_a_request_reports_the_attempts_spent(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, cap=6)], interrupt_at=2
    )
    assert not errors and sends == 2
    assert "Interrupted." in texts[-1]
    assert "no result recorded (interrupted)" in texts[-1]
    assert "Attempts: 2 of 6 spent, 4 left." in texts[-1]


def test_an_interrupt_before_the_first_request_reports_zero_attempts(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, cap=6)], patch="before"
    )
    assert not errors and sends == 0
    assert "Interrupted." in texts[-1] and "Attempts: 0 of 6 spent, 6 left." in texts[-1]


def test_an_interrupt_after_the_last_request_reports_every_attempt(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, cap=6)], patch="after"
    )
    assert not errors and sends == 3
    assert "Interrupted." in texts[-1] and "no result recorded (interrupted)" in texts[-1]
    assert "Attempts: 3 of 6 spent, 3 left." in texts[-1]


def test_switches_that_are_not_true_or_false_are_refused(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path,
        [
            cafe_cell(live="yes", send=True),
            cafe_cell(live=True, send=1),
        ],
    )
    assert not errors and sends == 0
    assert (
        texts[-2].count("must each be True or False") == 1
        and texts[-1].count("must each be True or False") == 1
    )


def test_a_pasted_key_as_model_or_cap_is_refused_and_never_printed(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path,
        [
            cafe_cell(live=True, send=True, model=DUMMY),
            cafe_cell(live=True, send=True, cap=DUMMY),
        ],
    )
    assert not errors and sends == 0
    assert DUMMY not in "".join(texts)
    assert "MODEL must be a pinned model name" in texts[-2]
    assert "MAX_REQUESTS must be a whole number" in texts[-1]


def test_a_returned_model_that_differs_from_the_pinned_one_stops_the_run(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, cap=6)], returned_model="jev-9.9.9"
    )
    assert not errors and sends == 1  # the first answer is refused, and nothing after it is sent
    assert "stopped in cafe_cart/challenge (model mismatch)" in texts[-1]
    assert "Jev live  not reached" in texts[-1]
    assert "Attempts: 1 of 6 spent, 5 left." in texts[-1]


def test_the_same_input_note_is_in_the_workbook_preview(tmp_path):
    setup = cell_with(WORKBOOK, "labs = {lab.slug")
    source = switch(cell_with(WORKBOOK, "live_section("), live=True, send=False, cap=30)
    texts, sends, errors = run_kernel(tmp_path, [setup, source])
    assert not errors and sends == 0
    assert (
        "Same input: contact_tournament/challenge, switchback/challenge changes only scripted answers."
        in texts[-1]
    )


def test_without_the_environment_switch_a_send_is_refused_and_nothing_is_sent(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, cap=6)], live_env=False
    )
    assert not errors and sends == 0
    assert "Refused:" in texts[-1] and DUMMY not in "".join(texts)


def test_without_a_key_a_send_is_refused_and_nothing_is_sent(tmp_path):
    texts, sends, errors = run_kernel(tmp_path, [cafe_cell(live=True, send=True, cap=6)], key=False)
    assert not errors and sends == 0
    assert "Refused:" in texts[-1]


# -- the workbook, in a real kernel -------------------------------------------------------------


def test_the_workbook_sends_its_five_examples_within_the_cap(tmp_path):
    source = switch(cell_with(WORKBOOK, "live_section("), live=True, send=True, cap=30)
    setup = cell_with(WORKBOOK, "labs = {lab.slug")
    texts, sends, errors = run_kernel(tmp_path, [setup, source])
    assert not errors
    assert 0 < sends <= 30
    assert "Jev live" in texts[-1] and "Attempts:" in texts[-1]
    assert DUMMY not in "".join(texts)


def test_the_workbook_offline_run_all_sends_nothing(tmp_path):
    texts, sends, errors = run_kernel(tmp_path, code_sources(WORKBOOK))
    assert not errors and sends == 0
    assert "0 correct in 0 attempts. 5 unanswered." in "".join(texts)


# -- the helper, in process -----------------------------------------------------------------------


def test_the_helper_builds_no_backend_for_a_refused_switch(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("a backend was built")

    monkeypatch.setattr(run_module, "LiveBackend", never)
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    scenario = [Scenario(LAB["cafe_cart"], True)]
    result = live_section(
        "pilot-refused", scenario, live="yes", send=True, model="jev-1.14.0", max_requests=3
    )
    assert result["mode"] == "refused"


def test_a_lab_past_its_bound_shows_no_bound(monkeypatch):
    monkeypatch.setattr(cafe_cart, "CUPS", ("Blue", "Gold", "Red", "Green"))
    plan = preview([Scenario(LAB["cafe_cart"], True)])
    assert plan.decisions_at_most is None
    assert plan.scenarios[0].decisions_at_most is None


def test_the_notebooks_link_to_the_setup_once():
    for path in (CAFE, WORKBOOK):
        text = path.read_text("utf-8")
        assert "docs/live.md#live-sections-in-notebooks" in text
        assert "Restarting the kernel starts a new cap" in text
    assert "## Live sections in notebooks" in (ROOT / "docs" / "live.md").read_text("utf-8")


# -- tools/lab_ci.py's switch rule -----------------------------------------------------------------


def notebook_with(tmp_path, sources):
    path = tmp_path / "nb.ipynb"
    cells = [
        {
            "cell_type": "code",
            "source": s,
            "outputs": [],
            "metadata": {},
            "execution_count": None,
            "id": f"c{i}",
        }
        for i, s in enumerate(sources)
    ]
    path.write_text(
        json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), "utf-8"
    )
    return path


OK_SWITCH = "LIVE = False  # True: live\nSEND = False  # True: send\n"
OK_CALL = "live_section('x', [], live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n"


def test_lab_ci_accepts_the_two_switches_off(tmp_path):
    assert lab_ci.live_switch_problems(notebook_with(tmp_path, [OK_SWITCH + OK_CALL]), "nb") == []


@pytest.mark.parametrize(
    "source",
    [
        "LIVE: bool = True\nSEND = False\n" + OK_CALL,
        "LIVE = False\nSEND = False\nif True:\n    LIVE = True\n" + OK_CALL,
        "LIVE = False\nSEND = False\nlive_section('x', [], live=True, send=SEND, model='m', max_requests=1)\n",
        "LIVE = False\nSEND = False\nlive_section('x', [], live=LIVE, send=True, model='m', max_requests=1)\n",
        "LIVE = False\n" + OK_CALL,
        "LIVE = False\nLIVE = False\nSEND = False\n" + OK_CALL,
        "LIVE = False\nSEND = False\nLIVE += True\n" + OK_CALL,
    ],
)
def test_lab_ci_refuses_a_switch_that_is_on_or_missing_or_duplicated(tmp_path, source):
    assert lab_ci.live_switch_problems(notebook_with(tmp_path, [source]), "nb")


def test_the_committed_notebooks_pass_the_switch_rule():
    assert lab_ci.live_switch_problems(CAFE, "labs/cafe_cart/notebook.ipynb") == []
    assert lab_ci.live_switch_problems(WORKBOOK, "labs/notebook.ipynb") == []
