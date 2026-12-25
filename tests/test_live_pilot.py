"""The live section of the café and the workbook, run in real kernels.

Each test runs cells in a fresh kernel, in the order it lists, so cell order and re-runs are real.
A fake client is installed in the kernel before the cells run; it counts every send in a file and
can interrupt a request on request. The key is a dummy assembled here. No network, no real key.
"""

from __future__ import annotations

import atexit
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
from execute_notebook import KERNEL_NAME, RunningInterpreterSpecs, retry_failed_starts  # noqa: E402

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
        if os.environ.get("PILOT_ECHO_KEY"):
            raise RuntimeError("the service echoed " + os.environ["TYPESAFE_API_KEY"])
        answers = {name: _answer(q) for name, q in kwargs["questions"].items()}
        if os.environ.get("PILOT_ASK_DRINK") and "drink" in answers:
            answers["drink"] = ChoiceAnswer.from_probabilities(
                {"chai": 0.01, "cocoa": 0.01, "ask": 0.98}, Provenance.synthetic()
            ).to_dict()
            answers["drink"].pop("provenance", None)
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
if _patch == "print_interrupt":
    _orig_table = _exercise._print_table

    def _interrupt_while_printing(labels, scripted, rows, describe, missing):
        if rows:
            raise KeyboardInterrupt
        return _orig_table(labels, scripted, rows, describe, missing)
    _exercise._print_table = _interrupt_while_printing
if _patch == "preview_interrupt_second":
    _orig_preview = _exercise.preview
    _sends_planned = {"n": 0}

    def _preview_once_then_interrupt(scenarios, settings=None):
        if settings is None:
            return _orig_preview(scenarios)
        _sends_planned["n"] += 1
        if _sends_planned["n"] == 2:
            raise KeyboardInterrupt
        return _orig_preview(scenarios, settings)
    _exercise.preview = _preview_once_then_interrupt
if _patch == "rows_interrupt":
    _orig_rows = _exercise._rows
    _rows_calls = {"n": 0}

    def _rows_interrupted_once(state):
        _rows_calls["n"] += 1
        if _rows_calls["n"] == 1:
            raise KeyboardInterrupt
        return _orig_rows(state)
    _exercise._rows = _rows_interrupted_once
if _patch == "lab_echo":
    from jev_cookbook.labs import cafe_cart as _echo_cafe

    _orig_echo_cafe = _echo_cafe.run

    def _echoing_run(*, challenge=False, backend=None):
        if challenge and backend is not None:
            raise RuntimeError("the lab echoed " + os.environ["TYPESAFE_API_KEY"])
        return _orig_echo_cafe(challenge=challenge, backend=backend)
    _echo_cafe.run = _echoing_run
if _patch in ("cafe_early", "cafe_default_early"):
    from jev_cookbook import ScriptedBackend as _Scripted
    from jev_cookbook.labs import cafe_cart as _cafe

    def _ask_drink(state, questions, rng):
        if "order" in state:
            return {"drink": "ask", "size": "regular"}
        return {"cup": "Blue", "size": "regular"}
    _orig_cafe = _cafe.run
    _stopped = _orig_cafe(challenge=True, backend=_Scripted(_ask_drink))
    _stopped_default = _orig_cafe(challenge=False, backend=_Scripted(_ask_drink))

    def _cafe_run(*, challenge=False, backend=None):
        if _patch == "cafe_early" and challenge:
            return _stopped
        if _patch == "cafe_default_early" and not challenge:
            return _stopped_default
        return _orig_cafe(challenge=challenge, backend=backend)
    _cafe.run = _cafe_run
if _patch == "workbook_early":
    from jev_cookbook.labs import switchback as _switchback
    from jev_cookbook.labs.catalog import Lab as _Lab

    _early = {
        ("ocr_check", True): {"mode": "scripted", "calls": 1, "trace": [], "outcome": "Review plate visibility", "details": {"candidate": "4821"}},
        ("contact_tournament", True): {"mode": "scripted", "calls": 2, "trace": [], "outcome": "Review the final", "details": {"finalists": [3, 7], "candidate": 7}},
        ("cafe_cart", True): {"mode": "scripted", "calls": 1, "trace": [], "outcome": "Clarify the original order", "details": {"cup": "Gold", "cart": {}, "total_cents": None}},
    }
    _orig_lab_run = _Lab.run

    def _lab_run(self, *, challenge=False, backend=None):
        return _early.get((self.slug, challenge)) or _orig_lab_run(self, challenge=challenge, backend=backend)
    _Lab.run = _lab_run
    _orig_switchback = _switchback.run

    def _switchback_early(*, challenge=False, backend=None):
        # The real lab with ballots A, A: the two votes name different tiles, so it stops at the
        # votes and returns tile, proposal and readings as None, as it does for every early stop.
        if challenge:
            return _orig_switchback(challenge=challenge, backend=backend, ballots=("A", "A"))
        return _orig_switchback(challenge=challenge, backend=backend)
    _switchback.run = _switchback_early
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


def _start_and_run(nb, env, count, tmp_path):
    """One attempt: a new kernel, the cells run once. A start that fails (a port clash, a kernel that
    dies before it answers) is retried by ``retry_failed_starts``; a failure in a cell is not, since
    cell errors are recorded in the outputs and nothing here raises for them. Each attempt clears
    the send count, because a failed start ran no cell and sent nothing."""
    count.write_text("", "utf-8")
    for cell in nb.cells[1:]:
        cell.outputs = []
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
    try:
        client.execute(env=env)
    except BaseException:
        # nbclient registers an exit-time cleanup and does not remove it after a failed start.
        atexit.unregister(client._cleanup_kernel)
        raise


def run_kernel(
    tmp_path,
    cells,
    *,
    key=True,
    live_env=True,
    interrupt_at=None,
    patch=None,
    returned_model=None,
    extra_env=None,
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
    env.update(extra_env or {})
    if interrupt_at is not None:
        env["PILOT_INTERRUPT_AT"] = str(interrupt_at)
    if patch is not None:
        env["PILOT_PATCH"] = patch
    nb = new_notebook(
        cells=[new_code_cell(FAKE_PRELUDE, id="prelude")]
        + [new_code_cell(source, id=f"cell-{number}") for number, source in enumerate(cells)]
    )
    retry_failed_starts(lambda: _start_and_run(nb, env, count, tmp_path), "pilot kernel")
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
    assert "images: no" in texts[-1] and "3 requests scripted" in texts[-1]
    assert "Jev live" not in texts[-1]


def test_send_runs_once_and_prints_one_table_with_source_labels(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, model="jev-1.14.0", cap=6)]
    )
    assert not errors and sends == 3
    assert "requested jev-1.14.0, returned jev-1.14.0" in texts[-1]
    assert "Attempts: 3 of 6 spent, 3 left." in texts[-1]
    assert "scripted  cup ask; Clarify the correction" in texts[-1]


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
    assert "removed: not reached" in texts[-1]  # the switchback stopped before its readings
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
    result = live_section("cafe_cart", live="yes", send=True, model="jev-1.14.0", max_requests=3)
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
        assert "Restarting the kernel starts the count again" in text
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


# -- early stops, redaction, and the paid results that must survive ---------------------------


def café_all():
    return code_sources(CAFE)


def wb_all():
    return code_sources(WORKBOOK)


def test_cafe_live_clarification_before_any_cart_is_described_through_the_real_lab(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, cap=6)], extra_env={"PILOT_ASK_DRINK": "1"}
    )
    assert not errors and sends == 1  # the drink question is refused at once: one request
    assert "cup not asked; Clarify the original order" in texts[-1]
    assert "Attempts: 1 of 6 spent, 5 left." in texts[-1]


def test_cafe_a_clarification_before_any_cart_is_described_not_raised(tmp_path):
    texts, sends, errors = run_kernel(tmp_path, café_all(), patch="cafe_early")
    assert not errors
    printed = "".join(texts)
    assert "The lab stopped before the correction, so there is no resize to score." in printed
    assert "none: the lab stopped before a correction was read" in printed
    assert "no price yet" in printed


def test_cafe_a_default_case_that_stops_before_a_price_is_described(tmp_path):
    texts, sends, errors = run_kernel(tmp_path, café_all(), patch="cafe_default_early")
    assert not errors
    assert "The default case stopped before a price" in "".join(texts)


def test_workbook_early_stops_are_described_in_every_cell_that_reads_them(tmp_path):
    texts, sends, errors = run_kernel(tmp_path, wb_all(), patch="workbook_early")
    assert not errors and sends == 0
    printed = "".join(texts)
    assert "The drawer check did not reach a box: Review plate visibility" in printed
    assert "No coordinates were released on this path. The released value here is False." in printed
    assert "The café stopped before it read a correction" in printed
    assert "the lab stopped before all of a tile, a proposed box and readings existed" in printed
    assert "observed nothing: the lab stopped first" in printed


def test_a_failure_that_repeats_the_key_is_redacted_in_the_cell_output(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, cap=6)], extra_env={"PILOT_ECHO_KEY": "1"}
    )
    assert not errors and sends == 1
    assert "The live run stopped in cafe_cart/challenge" in texts[-1]
    assert "the service echoed" in texts[-1]
    assert DUMMY not in "".join(texts)


def test_a_lab_error_that_repeats_the_key_is_redacted_by_the_run(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, cap=6)], patch="lab_echo"
    )
    assert not errors and sends == 0
    assert "The live run stopped in cafe_cart/challenge (lab error)" in texts[-1]
    assert "the lab echoed" in texts[-1]
    assert DUMMY not in "".join(texts)


def test_a_live_stop_is_printed_once(tmp_path):
    texts, sends, errors = run_kernel(tmp_path, [cafe_cell(live=True, send=True, cap=2)])
    assert not errors and sends == 2
    assert texts[-1].count("This run's cap is spent. Restart the kernel to start a new cap.") == 1


def test_workbook_a_cap_stop_through_the_real_labs_is_described(tmp_path):
    setup = cell_with(WORKBOOK, "labs = {lab.slug")
    source = switch(cell_with(WORKBOOK, "live_section("), live=True, send=True, cap=2)
    texts, sends, errors = run_kernel(tmp_path, [setup, source])
    assert not errors and sends == 2
    assert "This run's cap is spent." in texts[-1]
    assert "not reached" in texts[-1]


def test_a_spent_cap_is_not_offered_again(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path,
        [
            cafe_cell(live=True, send=True, cap=2),
            cafe_cell(live=True, send=True, cap=2),
        ],
    )
    assert not errors and sends == 2
    assert "This run's cap is spent." in texts[-1]
    assert "Set SEND = True" not in texts[-1]
    assert "Sending now" not in texts[-1]


def test_a_describe_that_raises_still_shows_the_outcome_and_the_attempts(tmp_path):
    cell = switch(cell_with(CAFE, "live_section("), live=True, send=True, cap=6).replace(
        "describe=cup_and_outcome", "describe=lambda label, evidence: 1 / 0"
    )
    texts, sends, errors = run_kernel(tmp_path, [cell])
    assert not errors and sends == 3
    assert "Jev live  Quote $6.50 (describe failed: ZeroDivisionError)" in texts[-1]
    assert "Attempts: 3 of 6 spent, 3 left." in texts[-1]


def test_an_interrupt_while_printing_still_shows_the_outcomes_and_the_attempts(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, cap=6)], patch="print_interrupt"
    )
    assert not errors and sends == 3
    assert "cafe_cart/challenge: Quote $" in texts[-1]
    assert "Attempts: 3 of 6 spent, 3 left." in texts[-1]


def test_an_interrupt_in_the_preview_of_a_second_call_reports_the_run_count(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path,
        [cafe_cell(live=True, send=True, cap=6), cafe_cell(live=True, send=True, cap=6)],
        patch="preview_interrupt_second",
    )
    assert not errors and sends == 3
    assert "Interrupted." in texts[-1]
    assert "Attempts: 3 of 6 spent, 3 left." in texts[-1]


def test_a_key_removed_mid_run_is_refused_plainly(tmp_path):
    remove_key = "import os\nos.environ.pop('TYPESAFE_API_KEY', None)\n"
    texts, sends, errors = run_kernel(
        tmp_path,
        [
            cafe_cell(live=True, send=True, cap=6),
            remove_key,
            cafe_cell(live=True, send=True, cap=6),
        ],
    )
    assert not errors and sends == 3
    assert "Refused:" in texts[-1]
    assert "Sending now" not in texts[-1]
    assert DUMMY not in "".join(texts)


def test_an_sdk_without_image_support_is_refused_plainly(tmp_path):
    setup = cell_with(WORKBOOK, "labs = {lab.slug")
    no_images = (
        "import types\nimport jev_cookbook.labs.run as _run\n"
        "_run.check_live_environment = lambda: types.SimpleNamespace()\n"
    )
    source = switch(cell_with(WORKBOOK, "live_section("), live=True, send=True, cap=30)
    texts, sends, errors = run_kernel(tmp_path, [setup, no_images, source])
    assert not errors and sends == 0
    assert "Refused:" in texts[-1] and "image" in texts[-1]


# -- the copy-ready example and the lab CI loopholes -----------------------------------------------


def test_the_docs_example_is_the_cafe_cell_itself():
    docs = (ROOT / "docs" / "lab-notebooks.md").read_text("utf-8")
    start = docs.index("### A copy-ready example")
    block = docs[docs.index("```python", start) + len("```python") :]
    block = block[: block.index("```")]
    assert block.strip() == cell_with(CAFE, "live_section(").strip()


LOOPHOLES = [
    ("a magic line", "%pip install jev_cookbook\nLIVE = False\nSEND = False\n"),
    (
        "live=not LIVE",
        "LIVE = False\nSEND = False\nlive_section('cafe_cart', live=not LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "live=ON",
        "ON = True\nLIVE = False\nSEND = False\nlive_section('cafe_cart', live=ON, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "a ** unpacking",
        "LIVE = False\nSEND = False\nlive_section('cafe_cart', live=LIVE, send=SEND, **{'model': 'jev-1.14.0', 'max_requests': 3})\n",
    ),
    (
        "the call in another cell",
        [
            "LIVE = False\nSEND = False\n",
            "live_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
        ],
    ),
    (
        "a second call in another cell",
        [
            "LIVE = False\nSEND = False\n",
            "live_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
            "live_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
        ],
    ),
    (
        "open_run as a module attribute",
        "LIVE = False\nSEND = False\nimport jev_cookbook.labs.run as run_module\nrun_module.open_run(None)\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "open_run as a bare name",
        "LIVE = False\nSEND = False\nopen_run('cafe_cart', None)\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "open_run directly",
        "LIVE = False\nSEND = False\nfrom jev_cookbook.labs.run import open_run\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "LiveBackend directly",
        "LIVE = False\nSEND = False\nfrom jev_cookbook.live import LiveBackend\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "live_section taken as a value through the module",
        "LIVE = False\nSEND = False\nfrom jev_cookbook.labs import exercise\ngo = exercise.live_section\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "live_section wrapped in partial",
        "LIVE = False\nSEND = False\nfrom functools import partial\nfrom jev_cookbook.labs.exercise import live_section\ngo = partial(live_section, 'cafe_cart', live=True, send=True, model='jev-1.14.0', max_requests=3)\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "os.system",
        "LIVE = False\nSEND = False\nimport os\nos.system('true')\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "os.popen",
        "LIVE = False\nSEND = False\nimport os\nos.popen('true')\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "os.system through a from-import",
        "LIVE = False\nSEND = False\nfrom os import system\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "runpy",
        "LIVE = False\nSEND = False\nimport runpy\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "a star import",
        "LIVE = False\nSEND = False\nfrom jev_cookbook.labs.exercise import *\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
]


@pytest.mark.parametrize("name,source", LOOPHOLES, ids=[name for name, _ in LOOPHOLES])
def test_lab_ci_closes_each_loophole(tmp_path, name, source):
    sources = source if isinstance(source, list) else [source]
    path = notebook_with(tmp_path, sources)
    assert lab_ci.live_switch_problems(path, "nb"), name


# -- the workbook: Box refusal, scripted scoring, return to offline, saved outputs ---------------


def wb_lesson_cells():
    """The workbook's scripted cells, in order, without its live cell (which is last)."""
    live = cell_with(WORKBOOK, "live_section(")
    return [src for src in code_sources(WORKBOOK) if src != live]


def wb_live_cell(**changes):
    return switch(cell_with(WORKBOOK, "live_section("), **changes)


def test_the_workbook_refuses_a_model_that_cannot_take_a_box_before_anything_is_sent(tmp_path):
    setup = cell_with(WORKBOOK, "labs = {lab.slug")
    texts, sends, errors = run_kernel(
        tmp_path, [setup, wb_live_cell(live=True, send=True, model="jev-1.13.0", cap=30)]
    )
    assert not errors and sends == 0
    assert "Refused:" in texts[-1] and "Box" in texts[-1]


def test_the_workbook_scripted_predictions_and_scoring_are_the_same_after_a_live_run(tmp_path):
    """The scoring after a live run equals the scoring the committed notebook saved, so a live
    value that reached it (even one written by the live cell itself) would fail here."""
    lesson = wb_lesson_cells()
    score = cell_with(WORKBOOK, "for name, expected in observed.items()")
    saved = next(
        c for c in json.loads(WORKBOOK.read_text("utf-8"))["cells"] if c.get("id") == "run-28"
    )
    committed = "".join("".join(o.get("text", [])) for o in saved["outputs"])
    (tmp_path / "offline").mkdir()
    (tmp_path / "live").mkdir()
    offline, sends0, errors0 = run_kernel(
        tmp_path / "offline", [*lesson, wb_live_cell(live=False, send=False), score]
    )
    live, sends, errors = run_kernel(
        tmp_path / "live", [*lesson, wb_live_cell(live=True, send=True, cap=30), score]
    )
    assert not errors0 and not errors and sends0 == 0 and sends > 0
    assert offline[:-2] == live[:-2]  # every scripted cell prints the same
    assert offline[-1] == committed
    assert live[-1] == committed


def test_the_workbook_returns_to_offline_and_its_lesson_restarts_from_its_starting_state(tmp_path):
    lesson = wb_lesson_cells()
    live_on = wb_live_cell(live=True, send=True, cap=30)
    live_off = wb_live_cell(live=False, send=True)
    (tmp_path / "on").mkdir()
    (tmp_path / "full").mkdir()
    _, sends_on, errors_on = run_kernel(tmp_path / "on", [*lesson, live_on])
    full, sends_full, errors = run_kernel(tmp_path / "full", [*lesson, live_on, live_off, *lesson])
    assert not errors_on and not errors
    assert sends_on > 0
    assert sends_full == sends_on  # switching back sends nothing
    n = len(lesson)
    assert "Mode: OFFLINE" in full[n + 1] and "not run (LIVE is False)" in full[n + 1]
    # The lesson run again after the live run prints what the lesson prints from its starting state.
    (tmp_path / "base").mkdir()
    base, _, _ = run_kernel(tmp_path / "base", lesson)
    assert full[n + 2 :] == base


def test_the_committed_live_outputs_say_offline_hold_no_key_and_the_setup_states_the_warnings():
    for path in (CAFE, WORKBOOK):
        cells = json.loads(path.read_text("utf-8"))["cells"]
        live = [
            c for c in cells if c["cell_type"] == "code" and "live_section(" in "".join(c["source"])
        ]
        assert len(live) == 1, path.name
        live_text = "".join("".join(o.get("text", [])) for o in live[0].get("outputs", []))
        assert "Mode: OFFLINE" in live_text and "Mode: LIVE" not in live_text, path.name
        saved = "".join("".join(o.get("text", [])) for c in cells for o in c.get("outputs", []))
        assert DUMMY not in saved
        assert not re.search(r"TYPESAFE_API_KEY\s*=\s*\S", saved)
        assert not re.search(r"sk-[A-Za-z0-9]{8,}", saved)
        prose = " ".join(
            "".join(c["source"]) for c in cells if c["cell_type"] == "markdown"
        ).split()
        prose = " ".join(prose)
        assert "Restarting the kernel starts the count again" in prose, path.name
        assert "sends again on Restart and Run All" in prose, path.name
        assert "may be billed" in prose, path.name
        assert "the most requests this cell can send" in prose, path.name
        assert "back to `False` before you save" in prose, path.name


ACCIDENTAL = [
    (
        "live_section imported under another name",
        "LIVE = False\nSEND = False\nfrom jev_cookbook.labs.exercise import live_section as ls\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "live_section held in a variable",
        "LIVE = False\nSEND = False\nls = live_section\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "live_section through partial",
        "LIVE = False\nSEND = False\nimport functools\nfunctools.partial(live_section, live=True)\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "a switch named by an import alias",
        "LIVE = False\nSEND = False\nimport os as LIVE\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "a switch bound by a match pattern",
        "LIVE = False\nSEND = False\nmatch 1:\n    case SEND:\n        pass\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "a switch set through globals()",
        "LIVE = False\nSEND = False\nglobals().update({'LIVE': True})\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "get_backend",
        "LIVE = False\nSEND = False\nget_backend('jev-1.14.0')\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "the SDK client by name",
        "LIVE = False\nSEND = False\nTypeSafeClient(api_key='x')\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "the command line's main",
        "LIVE = False\nSEND = False\nfrom jev_cookbook.labs.__main__ import main\nmain(['--live'])\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "subprocess",
        "LIVE = False\nSEND = False\nimport subprocess\nsubprocess.run(['python', '-m', 'jev_cookbook.labs', '--live'])\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "main imported and not used",
        "LIVE = False\nSEND = False\nfrom jev_cookbook.labs.__main__ import main\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "subprocess imported and not used",
        "LIVE = False\nSEND = False\nimport subprocess\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "exec",
        "LIVE = False\nSEND = False\nexec('live_section(\\\"cafe_cart\\\", live=True, send=True, model=\\\"jev-1.14.0\\\", max_requests=3)')\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
    (
        "two live_section calls in one cell",
        "LIVE = False\nSEND = False\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ),
]


@pytest.mark.parametrize(
    "source",
    [
        "LIVE = False\nSEND = False\nimport platform\nplatform.system()\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
        "LIVE = False\nSEND = False\nsystem = 1\nlive_section('cafe_cart', live=LIVE, send=SEND, model='jev-1.14.0', max_requests=3)\n",
    ],
    ids=["platform.system()", "a variable named system"],
)
def test_lab_ci_accepts_platform_system_and_a_variable_named_system(tmp_path, source):
    """Fails if either is refused again: only os.system and from os import system are refused."""
    assert lab_ci.live_switch_problems(notebook_with(tmp_path, [source]), "nb") == []


@pytest.mark.parametrize("name,source", ACCIDENTAL, ids=[name for name, _ in ACCIDENTAL])
def test_lab_ci_closes_each_accidental_route(tmp_path, name, source):
    assert lab_ci.live_switch_problems(notebook_with(tmp_path, [source]), "nb"), name


def test_a_port_clash_at_kernel_start_is_retried_and_the_send_count_restarts(tmp_path, monkeypatch):
    real = _start_and_run
    attempts = {"n": 0}

    def clash_once(nb, env, count, path):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("Kernel died before replying to kernel_info: Address already in use")
        return real(nb, env, count, path)

    monkeypatch.setattr(sys.modules[__name__], "_start_and_run", clash_once)
    texts, sends, errors = run_kernel(tmp_path, [cafe_cell(live=True, send=True, cap=6)])
    assert attempts["n"] == 2
    assert not errors and sends == 3  # the failed start sent nothing, so the count is the run's own


def test_a_dead_kernel_is_not_retried(tmp_path, monkeypatch):
    from nbclient.exceptions import DeadKernelError

    attempts = {"n": 0}

    def dies(nb, env, count, path):
        attempts["n"] += 1
        raise DeadKernelError("Kernel died before replying to kernel_info: Address already in use")

    monkeypatch.setattr(sys.modules[__name__], "_start_and_run", dies)
    with pytest.raises(DeadKernelError):
        run_kernel(tmp_path, [cafe_cell(live=True, send=True, cap=6)])
    assert attempts["n"] == 1


def test_a_failing_cell_is_recorded_once_and_never_retried(tmp_path, monkeypatch):
    real = _start_and_run
    attempts = {"n": 0}

    def counting(nb, env, count, path):
        attempts["n"] += 1
        return real(nb, env, count, path)

    monkeypatch.setattr(sys.modules[__name__], "_start_and_run", counting)
    texts, sends, errors = run_kernel(tmp_path, ["raise ValueError('a cell failed')"])
    assert attempts["n"] == 1
    assert errors and errors[0]["ename"] == "ValueError"


def test_an_interrupt_between_the_last_answer_and_the_table_keeps_the_results(tmp_path):
    texts, sends, errors = run_kernel(
        tmp_path, [cafe_cell(live=True, send=True, cap=6)], patch="rows_interrupt"
    )
    assert not errors and sends == 3
    assert "cafe_cart/challenge: Quote $" in texts[-1]
    assert "Attempts: 3 of 6 spent, 3 left." in texts[-1]


def test_one_request_is_said_in_the_singular():
    text = preview([Scenario(LAB["date_anchor"], True)]).text()
    assert " 1 request scripted, " in text
    assert "at most no fixed bound" not in text
