"""The live section of the individual lab notebooks (#918), run in real kernels.

One kernel per lab. Each kernel runs the notebook's own code cells, in order, plus a few cells the
checks need: the same cells in reverse order, the live cell in preview and sending modes, the
reveal again, a probe of the description function, an alternate-answer run, an interrupt, a spent
cap, and a missing key.

The kernel starts with a fake client. It counts every send in a file and answers each request from
the lab's own scripted trace: the n-th request with a given state gets the n-th scripted answer for
that state, so labs that repeat a state (seam_shift, workflow_graph, repeatability, mask_test,
plan_compiler, switchback) answer correctly. A separate run answers with flipped answers, which
the scripted lesson never gives. No network and no real key: the key is a dummy assembled here.

Where a check needs a fresh cap, one cell empties the run registry (``jev_cookbook.labs.run._RUNS``).
That is all a kernel restart does to a cap. No notebook cell does this.

Lab data, one line per lab: ``LIVE_ROWS`` (what the challenge's row must print, whether the row
shows the learner's prediction, and the word the reflection must use). ``LIVE_LABS`` is the same set
of labs. ``PILOT_LABS`` (the café, which tests/test_live_pilot.py runs in full) and ``WAITING`` (the
labs without a section yet) are the other two lists. A published lab must be in exactly one list.
"""

from __future__ import annotations

import ast
import atexit
import json
import os
import re
import sys
from pathlib import Path

import pytest
from jupyter_client.manager import AsyncKernelManager
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_notebook

from jev_cookbook.labs.catalog import LABS, SAME_INPUT_CHALLENGES
from jev_cookbook.labs.run import Scenario, preview

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import lab_ci  # noqa: E402
from execute_notebook import KERNEL_NAME, RunningInterpreterSpecs, retry_failed_starts  # noqa: E402

DUMMY = "-".join(["dummy", "not", "a", "key", "0123456789"])
MODEL = "jev-1.14.0"
DESCRIBE = "show_row"
WRONG_GUESS = '"zz-not-an-option"'
LAB = {lab.slug: lab for lab in LABS}

# The challenge's printed row (scripted, and the same from the fake), the prediction rule, and the
# word the reflection asks about. A row shows the prediction only where the live case is the
# predicted case.
LIVE_ROWS = {
    "date_anchor": ("pickup none; Confirm which day is pickup", False, "pickup date"),
    "meeting_delta": ("4 decisions; commitments [2]; Captured 1 commitment", False, "commitments"),
    "smart_lights": ("predicted zz-not-an-option; Reject unsupported combination", True, "outcome"),
    "question_lint": (
        "status revise; findings bundled, unsupported; Revise draft -> bundled, unsupported",
        False,
        "findings",
    ),
    "facet_index": (
        "judged again 1; refillable writing tools 1; Found 1 refillable writing tool",
        False,
        "refillable writing tools",
    ),
    "quiet_cues": ("chant cue silence; Timeout -> silence / Chant -> silence", False, "cue"),
    "outline_reflow": ("12 calls; review lines [4]; Review the marked lines", False, "review"),
    "teach_back": (
        "4 calls; checked off order on line 2; Ask how to handle an even count",
        False,
        "check off",
    ),
    "seam_shift": (
        "best-scored crop at 480 covers 0%; Winning crop covers 0% of the target width",
        False,
        "cover",
    ),
    "contact_tournament": ("candidate 7; Review key 7", False, "candidate"),
    "mask_test": (
        "predicted zz-not-an-option; Largest drop selects E. Accept A after checks.",
        True,
        "accept",
    ),
    "probability_islands": ("top cell A7; Withhold the location", False, "top cell"),
    "switchback": ("proposal 140, 380, 220, 460; Review the proposed seal", False, "proposal"),
    "feeder_visits": (
        "predicted zz-not-an-option; left 2 and right 1 visits; Logged 3 feeder visits",
        True,
        "visits",
    ),
    "ocr_check": (
        "predicted zz-not-an-option; matches 0.840 and 0.120; Review OCR candidate",
        True,
        "matches",
    ),
    "circuit_breaker": ("Breaker open; probe ticket 2; retry tick 8", False, "probe ticket"),
    "repeatability": (
        "0/12 pairs disagree, 3/12 decisions correct; cutoff 0.75; disagreement rate 0.00",
        False,
        "disagree",
    ),
    "reading_load": (
        "Review the dropped condition; over budget at clauses 3",
        False,
        "over budget",
    ),
    "message_router": (
        "Replay index; cancelled changelog; queued jobs held none; blocked by none",
        False,
        "cancel",
    ),
    "proxy_drift": (
        "Proxy still active. Readers saw 5 errors. Wrong at events 4, 5, 7, 9, 11; withheld none",
        False,
        "retire",
    ),
    "plan_compiler": (
        "Budget exhausted before window. Hold for review.; asked offers, named; pending window",
        False,
        "pending",
    ),
    "complaint_map": (
        "Highest mean impact in NE; per report NW 0.46, NE 0.80, SW 0.10, SE no rating",
        False,
        "highest",
    ),
    "workflow_graph": (
        "Review required. Unreachable steps include label; destinations named 4",
        False,
        "review",
    ),
    "end_of_turn": (
        "Kept the full request at 1640 ms (silence alone cuts off at 900 ms); cut off no; judgments 3",
        False,
        "cut off",
    ),
}
LIVE_LABS = tuple(LIVE_ROWS)
# Labs whose challenge sends the same first request as the default (checked by a test below). Their
# text says so; the labs in SAME_INPUT_CHALLENGES do too.
SAME_FIRST_REQUEST = ("teach_back", "facet_index", "meeting_delta", "outline_reflow")
PILOT_LABS = ("cafe_cart",)
WAITING = ()

REQUIRED_TEXT = (
    "requests to TypeSafe's service with your key",
    "may be billed",
    "`MAX_REQUESTS` is the cap",
    "Restarting the kernel starts the count again",
    "Restart and Run All",
    "set `SEND` back to `False` before you save",
    "set `LIVE` back to `False`",
    "reach this call",
    "This runs the challenge",
    "does not make your prediction wrong",
)
# Sentences that only one lab needs, checked in its own text cell.
EXTRA_TEXT = {"smart_lights": ("A changed table is never sent",)}
# Questions the flipped run keeps as scripted, per lab. The ocr_check visibility check, flipped to
# "not visible", stops the run before its row; the other questions still flip.
FLIP_KEEP: dict[str, tuple[str, ...]] = {"ocr_check": ("visible",)}
# A sentence that would claim an edit reaches the call, or that the reader asked the same question.
FORBIDDEN_TEXT = ("can reach this call", "same question")
# Per lab, the forbidden phrases its text may still say because they are true for that lab.
TEXT_MAY_SAY: dict[str, tuple[str, ...]] = {}


def forbidden_phrases(prose: str, allowed: tuple[str, ...] = ()) -> list[str]:
    """The forbidden phrases the text says, other than the ones this lab is allowed to say."""
    return [phrase for phrase in FORBIDDEN_TEXT if phrase in prose and phrase not in allowed]


def table_row(line: str) -> str:
    """The row text of a scripted or Jev live line, without its label and the requested model."""
    if "scripted  " in line:
        return line.split("scripted  ", 1)[1].strip()
    return line.split("Jev live  ", 1)[1].split("   [")[0].strip()


# Runs in the kernel before any cell. The fake answers from the lab's own scripted trace.
PRELUDE = r'''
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
from jev_cookbook.labs import run as _run
from jev_cookbook.labs.catalog import LABS as _LABS

os.environ["LIVE_PHASE"] = "pre"
_slug = os.environ["LIVE_SLUG"]
_scripted = next(lab for lab in _LABS if lab.slug == _slug).run(challenge=True)
_SCRIPT_DETAILS = _scripted["details"]
_BY_KEY = {}
for _step in _scripted["trace"]:
    _key = json.dumps(_step["state"], sort_keys=True, default=str)
    _BY_KEY.setdefault(_key, []).append(
        {
            name: {k: v for k, v in body.items() if k != "provenance"}
            for name, body in _step["result"]["answers"].items()
        }
    )
_CURSOR = {}


def _confident(names, top):
    """Probability 0.9 on ``top`` and the rest shared evenly: a confident, different answer."""
    rest = 0.1 / (len(names) - 1) if len(names) > 1 else 0.0
    return [0.9 if i == top else rest for i in range(len(names))]


def _flipped(answers, questions):
    """The same questions with other, confident answers: each choice or score moves to the option
    after the scripted top one, and noul is complemented. Box answers are kept."""
    out = {}
    for name, body in answers.items():
        if name not in questions:
            # The scripted answer for this state is for another question the request does not ask.
            continue
        question, prov = questions[name], Provenance.synthetic()
        if body["type"] == "choice":
            names = list(question["criteria"])
            probs = [float(body["probabilities"][n]) for n in names]
            top = probs.index(max(probs))
            values = _confident(names, (top + 1) % len(names))
            out[name] = ChoiceAnswer.from_probabilities(dict(zip(names, values)), prov).to_dict()
        elif body["type"] == "noul":
            out[name] = NoulAnswer(1.0 - float(body["noul"]), prov).to_dict()
        elif body["type"] == "score":
            levels = list(question["criteria"])
            probs = [float(body["probabilities"][str(i)]) for i in range(len(levels))]
            top = probs.index(max(probs))
            out[name] = ScoreAnswer.from_probabilities(
                _confident(levels, (top + 1) % len(levels)), levels, prov
            ).to_dict()
        else:
            out[name] = dict(body)
        out[name].pop("provenance", None)
    return out


def _neutral(questions):
    """A valid answer to questions the scripted lesson never asked in this state: uniform choices
    and scores, a middling noul, and a plain box."""
    out = {}
    for name, question in questions.items():
        prov = Provenance.synthetic()
        if question["type"] == "choice":
            names = list(question["criteria"])
            out[name] = ChoiceAnswer.from_probabilities({n: 1.0 / len(names) for n in names}, prov).to_dict()
        elif question["type"] == "noul":
            out[name] = NoulAnswer(0.5, prov).to_dict()
        elif question["type"] == "score":
            levels = list(question["criteria"])
            out[name] = ScoreAnswer.from_probabilities([1.0 / len(levels)] * len(levels), levels, prov).to_dict()
        else:
            out[name] = BoxAnswer(dict(left=0.25, top=0.25, right=0.75, bottom=0.75), 0.9, prov).to_dict()
        out[name].pop("provenance", None)
    return out


class _Resp:
    request_id = "req-live-notebook"

    def __init__(self, body):
        self._body = body

    def model_dump_json(self):
        return json.dumps(self._body)


def _first_option_answers(answers, questions):
    """Each choice moves to its first option with probability 0.9, so a lab that needs a decided
    answer gets one. Other answers and any question the request asks but the script lacks are valid."""
    out = {}
    for name, body in answers.items():
        if name not in questions:
            continue
        if body["type"] == "choice":
            names = list(questions[name]["criteria"])
            rest = (1.0 - 0.9) / (len(names) - 1)
            probs = {n: (0.9 if i == 0 else rest) for i, n in enumerate(names)}
            out[name] = ChoiceAnswer.from_probabilities(probs, Provenance.synthetic()).to_dict()
            out[name].pop("provenance", None)
        else:
            out[name] = dict(body)
    out.update(_neutral({n: q for n, q in questions.items() if n not in out}))
    return {name: out[name] for name in questions}


class _Fake:
    def system_one(self, **kwargs):
        key = json.dumps(kwargs["state"], sort_keys=True, default=str)
        phase = os.environ.get("LIVE_PHASE", "")
        record = {"phase": phase, "state": key, "questions": sorted(kwargs["questions"])}
        with open(os.environ["LIVE_COUNT"], "a") as handle:
            handle.write(json.dumps(record) + "\n")
        with open(os.environ["LIVE_COUNT"]) as handle:
            number = sum(1 for line in handle if json.loads(line)["phase"] == phase)
        if os.environ.get("LIVE_INTERRUPT_AT") == str(number):
            raise KeyboardInterrupt
        queue = _BY_KEY.get(key)
        if not queue:
            # A request the scripted lesson never makes: answer it validly. The sends are still
            # checked against the scripted states, so an extra request fails the test.
            answers = _neutral(kwargs["questions"])
        else:
            index = _CURSOR.get(key, 0)
            _CURSOR[key] = index + 1
            answers = queue[min(index, len(queue) - 1)]
            if os.environ.get("LIVE_ANSWERS") == "flipped":
                # Other answers can change which points a lab still asks about, so answer exactly
                # the questions this request asks, and fail if one of them has no answer.
                # A question the scripted answers never gave for this state gets a valid answer.
                flipped = _flipped(answers, kwargs["questions"])
                # Questions a lab keeps as scripted (FLIP_KEEP): a visibility check that the
                # flip would turn into a stop before the row this lab shows.
                for _kept in os.environ.get("LIVE_KEEP", "").split(","):
                    if _kept in answers:
                        flipped[_kept] = dict(answers[_kept])
                missing = {n: q for n, q in kwargs["questions"].items() if n not in flipped}
                answers = {**flipped, **_neutral(missing)}
                answers = {name: answers[name] for name in kwargs["questions"]}
            if os.environ.get("LIVE_ANSWERS") == "first_option":
                answers = _first_option_answers(answers, kwargs["questions"])
        if sorted(answers) != sorted(kwargs["questions"]):
            raise AssertionError("the answers do not match the questions asked")
        body = {"model": kwargs["model"], "usage": {"input_tokens": 1, "output_tokens": 1}}
        return _Resp({**body, "answers": answers})

    def close(self):
        pass


_real_backend = _run.LiveBackend
_run.LiveBackend = lambda model, *, client=None, **options: _real_backend(
    model, client=_Fake(), **options
)
'''

PROBE = f"""
for _evidence in (
    {{}},
    {{"outcome": "stopped early"}},
    {{"outcome": "no pickup", "trace": [], "details": {{}}}},
    {{"outcome": "stopped early", "trace": [], "details": {{key: None for key in _SCRIPT_DETAILS}}}},
):
    print("PROBE", {DESCRIBE}("probe", _evidence))
"""


def notebook_path(slug: str) -> Path:
    return ROOT / "labs" / slug / "notebook.ipynb"


def cells_of(slug: str) -> list[dict]:
    return json.loads(notebook_path(slug).read_text("utf-8"))["cells"]


def source(cell: dict) -> str:
    text = cell["source"]
    return "".join(text) if isinstance(text, list) else text


def live_cell(slug: str) -> dict:
    return next(
        c for c in cells_of(slug) if c["cell_type"] == "code" and "live_section(" in source(c)
    )


def planned_requests(slug: str) -> int:
    """The requests the lab's challenge sends in a live run, as the preview counts them."""
    return len(preview([Scenario(LAB[slug], challenge=True)]).scenarios[0].requests)


def notebook_cap(slug: str) -> int:
    return int(re.search(r"^MAX_REQUESTS = (\d+)", source(live_cell(slug)), re.M).group(1))


def switch(text: str, **values) -> str:
    """The same cell with its visible switches replaced, as a reader would set them."""
    for name, value in values.items():
        text, count = re.subn(
            rf"^{name} = .*$", f"{name} = {value!r}".replace("'", '"'), text, count=1, flags=re.M
        )
        assert count == 1, name
    return text


def guessed(text: str) -> str:
    """The prediction line with a wrong answer, so the feedback is a hint rather than 'unscored'."""
    return re.sub(r'guesses\["(\w+)"\] = None', rf'guesses["\1"] = {WRONG_GUESS}', text)


def cell_plan(slug: str) -> list[tuple[str, str]]:
    """The cells of one kernel, as (cell id, source), in the order the checks need."""
    code = [c for c in cells_of(slug) if c["cell_type"] == "code"]
    live = live_cell(slug)
    live_text = source(live)
    reveal = next(c for c in code if "check_prediction(" in source(c))
    return [
        *[(f"rev-{c['id']}", guessed(source(c))) for c in reversed(code)],
        *[(f"fwd-{c['id']}", guessed(source(c))) for c in code],
        ("preview", switch(live_text, LIVE=True, SEND=False)),
        (
            "send-prep",
            'os.environ["LIVE_PHASE"] = "full"; os.environ.pop("LIVE_ANSWERS", None); _CURSOR.clear()',
        ),
        ("send", switch(live_text, LIVE=True, SEND=True)),
        ("reveal-again", guessed(source(reveal))),
        ("offline", switch(live_text, LIVE=False, SEND=True)),
        ("probe", PROBE),
        (
            "alt-prep",
            'os.environ["LIVE_PHASE"] = "alt"; os.environ["LIVE_ANSWERS"] = "flipped"; _CURSOR.clear()\n'
            "_run._RUNS.clear()",
        ),
        ("alt", switch(live_text, LIVE=True, SEND=True)),
        (
            "interrupt-prep",
            'os.environ["LIVE_PHASE"] = "interrupt"; os.environ["LIVE_INTERRUPT_AT"] = "1"\n'
            'os.environ.pop("LIVE_ANSWERS", None); _CURSOR.clear()\n'
            "_run._RUNS.clear()",
        ),
        ("interrupt", switch(live_text, LIVE=True, SEND=True)),
        (
            "cap-prep",
            'os.environ["LIVE_PHASE"] = "cap1"; os.environ.pop("LIVE_INTERRUPT_AT", None)\n'
            "_run._RUNS.clear()",
        ),
        ("cap1", switch(live_text, LIVE=True, SEND=True, MAX_REQUESTS=1)),
        ("cap2-prep", 'os.environ["LIVE_PHASE"] = "cap2"'),
        ("cap2", switch(live_text, LIVE=True, SEND=True, MAX_REQUESTS=1)),
        (
            "nokey-prep",
            'os.environ["LIVE_PHASE"] = "nokey"; os.environ.pop("TYPESAFE_API_KEY", None)\n'
            "_run._RUNS.clear()",
        ),
        ("nokey", switch(live_text, LIVE=True, SEND=True)),
    ]


def _start_and_run(nb, env, count, tmp_path):
    """One attempt: a fresh kernel runs the cells once. A start that fails is retried by
    ``retry_failed_starts``; a failing cell is recorded in its outputs and does not raise. Each
    attempt clears the send count, because a failed start ran no cell and sent nothing."""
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


def run_lab_kernel(slug: str, tmp_path: Path, *, key: bool = True, alt_answers: str = "flipped"):
    """Run one lab's cell plan in one fresh kernel. Returns (texts, errors, records).

    ``alt_answers`` names the answers of the "alt" phase: "flipped" (the default) or "first_option".
    """
    count = tmp_path / "sends.jsonl"
    count.write_text("", "utf-8")
    env = dict(os.environ)
    for name in ("JEV_COOKBOOK_LIVE", "TYPESAFE_API_KEY", "LIVE_COUNT", "LIVE_PHASE", "LIVE_SLUG"):
        env.pop(name, None)
    if key:
        env["TYPESAFE_API_KEY"] = DUMMY
    env["JEV_COOKBOOK_LIVE"] = "1"
    env["LIVE_COUNT"] = str(count)
    env["LIVE_SLUG"] = slug
    env["LIVE_KEEP"] = ",".join(FLIP_KEEP.get(slug, ()))
    env.pop("LIVE_INTERRUPT_AT", None)
    env.pop("LIVE_ANSWERS", None)
    nb = new_notebook(
        cells=[new_code_cell(PRELUDE, id="prelude")]
        + [
            new_code_cell(
                text.replace(
                    'os.environ["LIVE_ANSWERS"] = "flipped"',
                    f'os.environ["LIVE_ANSWERS"] = "{alt_answers}"',
                )
                if cell_id == "alt-prep"
                else text,
                id=cell_id,
            )
            for cell_id, text in cell_plan(slug)
        ]
    )
    retry_failed_starts(lambda: _start_and_run(nb, env, count, tmp_path), "live notebook kernel")
    texts, errors = {}, {}
    for cell in nb.cells[1:]:
        texts[cell.id] = "".join(
            o.get("text", "") for o in cell.outputs if o["output_type"] == "stream"
        )
        errors[cell.id] = [o for o in cell.outputs if o["output_type"] == "error"]
    records = [json.loads(line) for line in count.read_text("utf-8").splitlines() if line]
    return texts, errors, records


def listed_questions(text: str) -> list[list[str]]:
    """The question names of each request the preview printed, in order."""
    requests: list[list[str]] = []
    for line in text.splitlines():
        if re.match(r"^    request \d+ ", line):
            requests.append([])
        elif requests and re.match(r"^      question \S+ \(", line):
            requests[-1].append(line.split()[1])
    return requests


def check_section(slug: str, texts, errors, records, planned: int, cap: int) -> None:
    """The checks every live section must pass in a kernel. Labs with other data run the same."""
    phase = {
        name: [r for r in records if r["phase"] == name] for name in {r["phase"] for r in records}
    }
    live_id = live_cell(slug)["id"]
    reveal = next(
        c["id"]
        for c in cells_of(slug)
        if c["cell_type"] == "code" and "check_prediction(" in source(c)
    )

    # Cells run out of order, and the offline run, send nothing.
    failed = [
        cell_id for cell_id, found in errors.items() if found and not cell_id.startswith("rev-")
    ]
    assert failed == [], failed
    assert phase.get("pre", []) == []
    assert "NameError" not in texts[f"rev-{live_id}"]  # the live cell run before its prediction
    assert (
        "Mode: OFFLINE. The scripted answers only; nothing is sent, whatever SEND says."
        in texts[f"fwd-{live_id}"]
    )
    assert "Sending now." not in texts[f"fwd-{live_id}"]

    # The feedback on the prediction is the same before and after a live run.
    assert "Not yet." in texts[f"fwd-{reveal}"]
    assert texts["reveal-again"] == texts[f"fwd-{reveal}"]

    # LIVE alone previews and sends nothing.
    assert "Mode: LIVE." in texts["preview"]
    assert (
        "Nothing was sent. Set SEND = True and run this cell to send these values."
        in texts["preview"]
    )
    assert len(listed_questions(texts["preview"])) == planned

    # Both switches send exactly the requests the preview lists, once each.
    sent = phase.get("full", [])
    assert len(sent) == planned
    assert [r["questions"] for r in sent] == [sorted(q) for q in listed_questions(texts["send"])]
    assert [r["state"] for r in sent] == [
        json.dumps(step["state"], sort_keys=True, default=str)
        for step in LAB[slug].run(challenge=True)["trace"]
    ]
    assert f"Attempts: {planned} of {cap} spent, {cap - planned} left." in texts["send"]
    assert f"requested {MODEL}, returned {MODEL}" in texts["send"]
    rows = _table_rows(texts["send"])
    assert len(rows) == 2 and "not run" not in texts["send"] and "stopped in" not in texts["send"]

    # Other answers run too: a row or a plain stop, never a failed description.
    alt = phase.get("alt", [])
    assert len(alt) <= cap
    assert all(not found for cell_id, found in errors.items() if cell_id == "alt")
    assert "Mode: LIVE." in texts["alt"] and "Jev live" in texts["alt"]
    assert "describe failed" not in texts["alt"]

    # The description survives a partial result, a missing key and details that are all None.
    probes = [line for line in texts["probe"].splitlines() if line.startswith("PROBE ")]
    assert len(probes) == 4 and all("describe failed" not in p for p in probes)
    assert "no outcome recorded" in probes[0]
    assert "stopped early" in probes[1]
    assert "no pickup" in probes[2]
    assert "stopped early" in probes[3]

    # Returning to offline sends nothing more.
    assert "Mode: OFFLINE" in texts["offline"]
    assert len([r for r in records if r["phase"] == "full"]) == planned

    # An interrupt keeps the count and says the request may still be billed.
    assert len(phase.get("interrupt", [])) == 1
    assert "Interrupted." in texts["interrupt"]
    assert "an interrupted request may still be billed" in texts["interrupt"]
    assert "no result recorded (interrupted)" in texts["interrupt"]
    assert f"Attempts: 1 of {cap} spent, {cap - 1} left." in texts["interrupt"]

    # A spent cap stops the run and refuses the next send.
    assert len(phase.get("cap1", [])) == 1
    assert "Attempts: 1 of 1 spent, 0 left." in texts["cap1"]
    if planned > 1:
        assert "This run's cap is spent. Restart the kernel to start a new cap." in texts["cap1"]
    assert phase.get("cap2", []) == []
    assert (
        texts["cap2"].count("This run's cap is spent. Restart the kernel to start a new cap.") == 1
    )

    # A missing key refuses before anything is sent.
    assert phase.get("nokey", []) == []
    assert "Refused:" in texts["nokey"] and "TYPESAFE_API_KEY" in texts["nokey"]

    # No key in any output, error or record.
    assert all(DUMMY not in text for text in texts.values())
    assert all(DUMMY not in json.dumps(e) for found in errors.values() for e in found)
    assert DUMMY not in json.dumps(records)


def coverage_problems(
    published: set[str],
    has_section: dict[str, bool],
    *,
    live: tuple[str, ...] = LIVE_LABS,
    pilot: tuple[str, ...] = PILOT_LABS,
    waiting: tuple[str, ...] = WAITING,
) -> list[str]:
    """Why the published labs and the three lists do not agree. Empty when they agree."""
    listed = [*live, *pilot, *waiting]
    problems = []
    for name in sorted({n for n in listed if listed.count(n) > 1}):
        problems.append(f"{name} is listed more than once")
    for name in listed:
        if name not in published:
            problems.append(f"{name} is listed but is not a published lab notebook")
    for slug in sorted(published):
        section = has_section.get(slug, False)
        if slug in live or slug in pilot:
            if not section:
                problems.append(f"{slug} is listed as having a live section but has none")
        elif slug in waiting:
            if section:
                problems.append(f"{slug} has a live section but is still listed as waiting")
        else:
            problems.append(f"{slug} is neither covered nor listed as waiting")
    return problems


def _published() -> set[str]:
    return set(lab_ci.check(ROOT)[1])


def _has_section() -> dict[str, bool]:
    return {
        slug: any("live_section(" in source(c) for c in cells_of(slug) if c["cell_type"] == "code")
        for slug in _published()
    }


# -- which labs have a section, and which are waiting --------------------------------------


def test_every_published_lab_is_covered_or_waiting():
    published, has = _published(), _has_section()
    assert len(published) == len(PILOT_LABS) + len(LIVE_LABS) + len(WAITING)
    assert coverage_problems(published, has) == []


def test_the_row_table_and_the_live_list_name_the_same_labs():
    assert set(LIVE_ROWS) == set(LIVE_LABS) and len(LIVE_LABS) == len(set(LIVE_LABS))


def test_a_name_in_the_waiting_list_that_is_not_a_lab_fails():
    published, has = _published(), _has_section()
    problems = coverage_problems(published, has, waiting=(*WAITING, "no_such_lab"))
    assert problems == ["no_such_lab is listed but is not a published lab notebook"]


def test_a_lab_without_a_section_that_is_not_waiting_fails():
    published, has = _published(), _has_section()
    problems = coverage_problems(published | {"no_section_lab"}, {**has, "no_section_lab": False})
    assert problems == ["no_section_lab is neither covered nor listed as waiting"]


def test_a_waiting_lab_that_has_a_section_fails():
    published, has = _published(), _has_section()
    problems = coverage_problems(
        published | {"sectioned_lab"},
        {**has, "sectioned_lab": True},
        waiting=(*WAITING, "sectioned_lab"),
    )
    assert problems == ["sectioned_lab has a live section but is still listed as waiting"]


def test_a_lab_listed_as_live_without_a_section_fails():
    published, has = _published(), _has_section()
    problems = coverage_problems(
        published | {"ghost_lab"}, {**has, "ghost_lab": False}, live=(*LIVE_LABS, "ghost_lab")
    )
    assert problems == ["ghost_lab is listed as having a live section but has none"]


def test_the_lists_work_when_nothing_is_waiting():
    """With nothing waiting, a lab with a section is covered and a lab without one is named."""
    published, has = {"made_up_live", "made_up_bare"}, {"made_up_live": True, "made_up_bare": False}
    assert coverage_problems(published, has, live=("made_up_live",), pilot=(), waiting=()) == [
        "made_up_bare is neither covered nor listed as waiting"
    ]
    assert (
        coverage_problems(
            {"made_up_live"}, {"made_up_live": True}, live=("made_up_live",), pilot=(), waiting=()
        )
        == []
    )


# -- the notebook text and switches, read without a kernel --------------------------------


@pytest.mark.parametrize("slug", LIVE_LABS)
def test_the_section_is_three_cells_with_switches_off_and_a_cap_of_twice_the_requests(slug):
    cells = cells_of(slug)
    text, code, reflection = cells[-3:]
    assert [text["cell_type"], code["cell_type"], reflection["cell_type"]] == [
        "markdown",
        "code",
        "markdown",
    ]
    assert code["id"] == live_cell(slug)["id"]
    body = source(code)
    assert re.search(r"^LIVE = False\b", body, re.M)
    assert re.search(r"^SEND = False\b", body, re.M)
    assert re.search(rf'^MODEL = "{MODEL}"', body, re.M)
    assert notebook_cap(slug) == 2 * planned_requests(slug)
    assert f'live_section(\n    "{slug}",' in body and f"describe={DESCRIBE}," in body
    assert f"def {DESCRIBE}(" in body
    prose = " ".join(source(text).split())  # a wrap between two words is not a change of text
    for phrase in REQUIRED_TEXT + EXTRA_TEXT.get(slug, ()):
        assert phrase in prose, phrase
    assert forbidden_phrases(prose, TEXT_MAY_SAY.get(slug, ())) == []
    if not any(p.images for p in preview([Scenario(LAB[slug], challenge=True)]).scenarios):
        assert "No images are sent." in prose
    if slug in SAME_INPUT_CHALLENGES or slug in SAME_FIRST_REQUEST:
        assert "same first request" in prose
    line = " ".join(source(reflection).split())
    assert line.startswith("**Reflection.** ") and "## " not in source(reflection)
    assert line.count("?") == 1 and line.endswith("?")
    assert LIVE_ROWS[slug][2] in line


def test_a_forbidden_phrase_is_allowed_only_where_the_lab_data_allows_it():
    assert forbidden_phrases("we say the same question", ()) == ["same question"]
    assert forbidden_phrases("we say the same question", ("same question",)) == []
    assert forbidden_phrases("it cannot reach this call", ()) == []


@pytest.mark.parametrize("slug", LIVE_LABS)
def test_the_committed_notebook_holds_no_key(slug):
    assert DUMMY not in notebook_path(slug).read_text("utf-8")


# -- one kernel per lab ---------------------------------------------------------------------


def _table_rows(text: str) -> list[str]:
    """The table's scripted and Jev rows. The preview's "request scripted," lines do not match."""
    return [
        line
        for line in text.splitlines()
        if re.search(r" scripted {2}\S", line) or "Jev live  " in line
    ]


@pytest.mark.parametrize("slug", LIVE_LABS)
def test_the_section_in_a_kernel_sends_what_the_preview_lists_and_stops_as_it_says(slug, tmp_path):
    texts, errors, records = run_lab_kernel(slug, tmp_path)
    check_section(slug, texts, errors, records, planned_requests(slug), notebook_cap(slug))

    # The challenge row prints what its row says, and only the labs whose live case is the
    # predicted case print the learner's prediction.
    expected, shows_prediction, _ = LIVE_ROWS[slug]
    scripted = [line for line in _table_rows(texts["send"]) if "scripted  " in line]
    jev = [line for line in _table_rows(texts["send"]) if "Jev live" in line]
    assert len(scripted) == 1 and len(jev) == 1
    assert table_row(scripted[0]) == expected
    assert table_row(jev[0]) == expected
    assert ("predicted " in expected) is shows_prediction

    # Other, confident answers reach a different live row, and it is printed.
    other = [line for line in texts["alt"].splitlines() if "Jev live" in line]
    assert len(other) == 1 and "not reached" not in other[0] and "not run" not in other[0]
    assert "stopped in" not in texts["alt"]
    assert table_row(other[0]) != expected


@pytest.mark.parametrize("slug", SAME_FIRST_REQUEST)
def test_the_challenge_sends_the_default_first_request_for_the_labs_that_say_so(slug):
    default = LAB[slug].run()["trace"][0]
    challenge = LAB[slug].run(challenge=True)["trace"][0]
    assert default["state"] == challenge["state"]
    assert sorted(default["result"]["answers"]) == sorted(challenge["result"]["answers"])


def test_date_anchor_prints_a_pickup_date_when_jev_decides_the_day(tmp_path):
    """The scripted challenge leaves the day undecided, so its row says "pickup none". A first-option
    answer must print the date the lab computes: the next Thursday after the receipt, 2027-01-07.
    A row fixed at "pickup none" fails here."""
    texts, errors, _ = run_lab_kernel("date_anchor", tmp_path, alt_answers="first_option")
    assert not errors["alt"]
    rows = [line for line in texts["alt"].splitlines() if "Jev live" in line]
    assert len(rows) == 1 and "pickup 2027-01-07" in rows[0], rows
    assert "pickup none" not in rows[0]


# -- the shared requests, request by request, and the numbers the texts name ----------------

# How many leading requests a challenge shares with its default, request by request (the state, the
# question names and their wording). Each text says so; a longer list is a false sentence.
SHARED_LEADING = {
    "teach_back": 2,
    "facet_index": 3,
    "meeting_delta": 3,
    "outline_reflow": 1,
    "reading_load": 4,
    "seam_shift": 2,
    "contact_tournament": 3,
    "mask_test": 12,
    "switchback": 6,
    "repeatability": 6,
}
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 6: "six", 8: "eight", 12: "twelve"}
TEXT_LABS = (
    "circuit_breaker",
    "repeatability",
    "reading_load",
    "message_router",
    "proxy_drift",
    "plan_compiler",
    "complaint_map",
    "workflow_graph",
    "end_of_turn",
)


def _requests(trace):
    return [
        (json.dumps(step["state"], sort_keys=True, default=str), sorted(step["questions"]))
        for step in trace
    ]


@pytest.mark.parametrize("slug", sorted(SHARED_LEADING))
def test_the_requests_a_text_calls_shared_are_the_default_ones(slug):
    default = _requests(LAB[slug].run()["trace"])
    challenge = _requests(LAB[slug].run(challenge=True)["trace"])
    n = SHARED_LEADING[slug]
    assert len(default) >= n and len(challenge) >= n
    assert default[:n] == challenge[:n]
    if n < min(len(default), len(challenge)):
        assert default[n] != challenge[n], f"request {n + 1} is shared, but the text says it is not"
    # The same requests in full: the state and the wording of every question, not only its name.
    default_full = _wording(LAB[slug].run()["trace"])
    challenge_full = _wording(LAB[slug].run(challenge=True)["trace"])
    assert default_full[:n] == challenge_full[:n]
    if n < min(len(default_full), len(challenge_full)):
        assert default_full[n] != challenge_full[n], f"request {n + 1} is shared in wording"


def _wording(trace):
    """Each request's state and each question's full definition, as JSON text."""
    return [
        (
            json.dumps(step["state"], sort_keys=True, default=str),
            json.dumps(step["questions"], sort_keys=True, default=str),
        )
        for step in trace
    ]


@pytest.mark.parametrize("slug", TEXT_LABS)
def test_the_text_names_the_scripted_request_count(slug):
    prose = " ".join(source(cells_of(slug)[-3]).split())
    assert f"{NUMBER_WORDS[planned_requests(slug)]} requests" in prose


def show_row_of(slug):
    """The notebook's own show_row, taken from its live code cell and nothing else."""
    tree = ast.parse(source(live_cell(slug)))
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == DESCRIBE)
    namespace: dict = {}
    exec(compile(ast.Module(body=[func], type_ignores=[]), slug, "exec"), namespace)
    return namespace[DESCRIBE]


def test_message_router_names_a_held_first_message_and_its_blocker():
    show = show_row_of("message_router")
    held_first = {
        "outcome": "Review the message",
        "details": {"cancelled": [], "held": [], "blocked_by": "lead"},
    }
    assert (
        show("x", held_first)
        == "Review the message; cancelled none; queued jobs held none; blocked by lead"
    )
    held_jobs = {
        "outcome": "Replay index",
        "details": {"cancelled": ["changelog"], "held": ["index"], "blocked_by": "correction"},
    }
    assert (
        show("x", held_jobs)
        == "Replay index; cancelled changelog; queued jobs held index; blocked by correction"
    )
    assert (
        show("x", {})
        == "no outcome recorded; cancelled none; queued jobs held none; blocked by none"
    )


def test_complaint_map_prints_a_real_zero_mean_and_no_rating_only_for_none():
    show = show_row_of("complaint_map")
    cells = {
        "NW": {"per_report": 0.0},
        "NE": {"per_report": None},
        "SW": {"per_report": 1.5},
    }
    row = show("x", {"outcome": "Highest mean impact in SW", "details": {"cells": cells}})
    assert row.endswith("per report NW 0.00, NE no rating, SW 1.50, SE no rating"), row


def test_workflow_graph_counts_only_destinations_that_are_named():
    show = show_row_of("workflow_graph")
    answers = {
        "check": {"choice": "test"},
        "intake.next": {"choice": "check"},
        "label.next": {"choice": "unknown"},
        "check.yes": {"choice": "shelve"},
    }
    evidence = {
        "outcome": "Review required. Unresolved choice for label.next",
        "trace": [{"result": {"answers": answers}}],
    }
    assert (
        show("x", evidence)
        == "Review required. Unresolved choice for label.next; destinations named 2"
    )
    assert show("x", {}) == "no outcome recorded; destinations named 0"


# -- the numbers the image texts state, against the preview and the requests really sent -----

IMAGE_TEXT_LABS = (
    "seam_shift",
    "contact_tournament",
    "mask_test",
    "probability_islands",
    "switchback",
    "feeder_visits",
    "ocr_check",
)
_WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}


def _as_number(token: str):
    return int(token) if token.isdigit() else _WORD_NUMBERS.get(token.lower())


def _numbers_before(pattern: str, prose: str) -> list:
    return [_as_number(token) for token in re.findall(pattern, prose, re.I)]


def _image_facts(slug: str) -> dict:
    """What the preview says and what the challenge's requests carry, counted from the code."""
    scenario = preview([Scenario(LAB[slug], challenge=True)]).scenarios[0]
    trace = LAB[slug].run(challenge=True)["trace"]
    pictures = {digest for step in trace for digest in step["assets"].values()}
    return {
        "requests": len(scenario.requests),
        "copies": scenario.image_copies_scripted,
        "most_in_one": scenario.max_images_per_decision,
        "distinct": len(pictures),
    }


@pytest.mark.parametrize("slug", IMAGE_TEXT_LABS)
def test_the_counts_in_an_image_text_match_the_preview_and_the_requests_sent(slug):
    facts = _image_facts(slug)
    prose = " ".join(source(cells_of(slug)[-3]).split())
    requests = _numbers_before(r"\b(\w+) requests\b", prose)
    assert facts["requests"] in requests, (facts, requests)
    assert all(n <= facts["requests"] for n in requests if n is not None), requests
    assert facts["copies"] in _numbers_before(r"\b(\w+) image cop(?:y|ies)\b", prose), facts
    distinct = _numbers_before(r"\b(\w+) distinct pictures\b", prose)
    if slug == "mask_test":
        assert distinct == [facts["distinct"]], (facts, distinct)
    if distinct:
        assert distinct == [facts["distinct"]], (facts, distinct)
    most = _numbers_before(r"\bat most (\w+) in one request\b", prose)
    if slug == "switchback":
        assert most == [facts["most_in_one"]], (facts, most)
    elif most:
        assert most == [facts["most_in_one"]], (facts, most)


def test_the_switchback_text_names_the_scripted_second_reading_by_its_kind():
    prose = " ".join(source(cells_of("switchback")[-3]).split())
    readings = re.findall(r"a second (\w+) reading of (0\.\d+)", prose)
    assert readings == [("design", "0.91")], readings
    script = LAB["switchback"].run(challenge=True)["trace"]
    pattern = [s for s in script if "pattern" in s["questions"]][1]
    assert pattern["result"]["answers"]["pattern"]["noul"] == 0.91


@pytest.mark.parametrize("slug", ("seam_shift", "contact_tournament", "mask_test", "switchback"))
def test_the_shared_requests_sentence_names_the_shared_count(slug):
    prose = " ".join(source(cells_of(slug)[-3]).split())
    sentences = [s for s in prose.split(". ") if "are the same as the default's" in s]
    assert sentences, "no sentence says which requests are the same as the default's"
    words = {NUMBER_WORDS[SHARED_LEADING[slug]]}
    if SHARED_LEADING[slug] == 2:
        words.add("both")
    assert any(w in sentences[0].lower() for w in words), (slug, sentences[0])
