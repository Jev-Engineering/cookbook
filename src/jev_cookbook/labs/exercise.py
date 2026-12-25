"""Small helpers for the notebook exercises: score a prediction, and try one edit safely."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from jev_cookbook.live import LiveConfigError, check_live_environment

from .catalog import LABS
from .run import (
    PINNED_MODEL,
    LiveSettings,
    RunNameInUse,
    Scenario,
    SelectionError,
    get_run,
    open_run,
    preview,
    run_selection,
)

UNSCORED = "unscored"
WRONG = "wrong"
RIGHT = "right"


def _comparable(value: Any) -> Any:
    """Strings ignore case and surrounding spaces; a list and a tuple with equal items are equal."""
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, (list, tuple)):
        return tuple(_comparable(item) for item in value)
    return value


@dataclass(frozen=True)
class Verdict:
    status: str
    message: str


def check_prediction(guess: Any, expected: Any, hint: str) -> Verdict:
    """Score a learner's prediction against a value the caller computed from lab code.

    A blank answer (None or an empty string) is unscored, a wrong one gets the hint, and a right
    one is confirmed. Strings match ignoring case and surrounding spaces, and a list matches a
    tuple with equal items. Nothing here reads input, so a notebook never blocks on a prompt.
    """
    if guess is None or (isinstance(guess, str) and not guess.strip()):
        return Verdict(
            UNSCORED,
            "No prediction yet. Fill in the prediction cell, run it, then run this cell again.",
        )
    if _comparable(guess) == _comparable(expected):
        return Verdict(RIGHT, "Right. The code gives this answer.")
    return Verdict(WRONG, f"Not yet. {hint}")


@contextmanager
def temporary(target: MutableMapping[str, Any] | Any, /, **changes: Any) -> Iterator[None]:
    """Change existing entries of a settings mapping, or attributes of a module, then restore them.

    Every name must already exist, so a misspelled key raises KeyError or AttributeError before
    anything changes. The original values come back even if the block raises. A key whose name is
    not a valid Python keyword (such as a tuple key) cannot be passed here: replace the module
    attribute instead, or use one of the other routes in docs/lab-notebooks.md.
    """
    is_mapping = isinstance(target, Mapping)
    for name in changes:
        if is_mapping and name not in target:
            raise KeyError(f"no setting named {name!r} to change")
        if not is_mapping and not hasattr(target, name):
            raise AttributeError(f"{target!r} has no attribute {name!r} to change")
    saved = {name: target[name] if is_mapping else getattr(target, name) for name in changes}
    try:
        for name, value in changes.items():
            if is_mapping:
                target[name] = value
            else:
                setattr(target, name, value)
        yield
    finally:
        for name, value in saved.items():
            if is_mapping:
                target[name] = value
            else:
                setattr(target, name, value)


# -- one live section per notebook ----------------------------------------------------------
#
# A notebook's live section is one call, in one code cell. It composes labs/run.py and keeps no
# results: each call asks again, inside the cap of the run it names, and prints what it knows.


def stop_explanation(stop: Any) -> str:
    """One plain sentence: what stopped, where, and what was already sent for that lab."""
    if stop.reason == "budget exhausted":
        return "This run's cap is spent. Restart the kernel to start a new cap."
    attempts = f"{stop.attempts} attempt{'s' if stop.attempts != 1 else ''}"
    return (
        f"The live run stopped in {stop.scenario} ({stop.reason}): {stop.message} "
        f"Sent so far in that lab: {attempts}. Nothing after the stop was sent."
    )


def _outcome(label: str, evidence: dict[str, Any]) -> str:
    return evidence["outcome"]


def _described(describe, label: str, evidence: dict[str, Any]) -> str:
    """The notebook's text for a result. If it raises, the paid outcome is still shown."""
    try:
        return describe(label, evidence)
    except Exception as exc:  # a bad describe must not hide what was received
        return f"{evidence['outcome']} (describe failed: {type(exc).__name__})"


def _attempts(run_name: str, cap: int) -> str:
    """The attempts spent and left, from the run itself, so an interrupt reports the true count."""
    try:
        run = get_run(run_name)
    except LookupError:
        return f"Attempts: 0 of {cap} spent, {cap} left."
    return f"Attempts: {run.requests_made} of {run.live.max_requests} spent, {run.requests_remaining} left."


def _print_table(labels, scripted, rows, describe, missing) -> None:
    for label in labels:
        print(f"{label:<30} scripted  {_described(describe, label, scripted[label])}")
        if label in rows:
            evidence, source = rows[label]
            print(f"{'':<30} Jev live  {_described(describe, label, evidence)}   [{source}]")
        else:
            print(f"{'':<30} Jev live  {missing}")


def _source(live: dict[str, Any]) -> str:
    returned = live.get("model_returned") or ["none"]
    return f"requested {live['model_requested']}, returned {', '.join(returned)}"


def _send(run_name, scenarios, settings, model, max_requests, send, state) -> str:
    """Print the preview, then send if asked. Keeps the run and the report in ``state``."""
    print(preview(scenarios, settings).text())  # SelectionError propagates: nothing was sent
    try:
        started = get_run(run_name)
    except LookupError:
        started = None
    if started is not None and not started.closed:
        print(_attempts(run_name, max_requests))
    if started is not None and started.settings != settings:
        print(
            f"Refused: run '{run_name}' started with model {started.settings.model} and cap "
            f"{started.settings.max_requests}; these cells ask for {model} and {max_requests}. "
            "Nothing was sent. Put back those values to continue, or restart the kernel, which "
            "starts a new cap. A saved notebook with SEND = True sends again on Restart and Run All."
        )
        return "refused"
    if started is not None and not started.closed and started.requests_remaining == 0:
        print("This run's cap is spent. Restart the kernel to start a new cap.")
        return "refused"
    if not send:
        print("Nothing was sent. Set SEND = True and run this cell to send these values.")
        return "preview"
    try:
        check_live_environment()  # the key, the switch and the SDK, before anything is announced
        state["run"] = open_run(run_name, settings)
    except RunNameInUse as exc:
        print(f"Refused: {exc} Nothing was sent. Restart the kernel to start a new cap.")
        return "refused"
    except LiveConfigError as exc:  # a key, the switch or the SDK is missing
        print(f"Refused: {exc}")
        return "refused"
    print(
        f"Sending now. Running again counts against the same cap of {max_requests} attempts; "
        "labs already run are run again, not kept."
    )
    try:
        state["report"] = run_selection(scenarios, live=state["run"])
    except LiveConfigError as exc:  # removed or changed after the run began, or no image support
        print(f"Refused: {exc}")
        return "refused"
    return "sent"


def _rows(state) -> dict[str, tuple[dict[str, Any], str]]:
    report = state["report"]
    if report is None:
        return {}
    return {r.scenario.label: (r.evidence, _source(r.live)) for r in report.results}


def _show(labels, scripted, state, describe, run_name, max_requests) -> None:
    """Print the table, the attempts and any stop. If this printing is interrupted, a plain
    fallback still shows the outcomes received and the attempts spent."""
    missing = "no result recorded (interrupted)" if state["interrupted"] else "not reached"
    try:
        rows = _rows(state)
        _print_table(labels, scripted, rows, describe, missing)
        print(_attempts(run_name, max_requests))
        report = state["report"]
        if report is not None and report.stop is not None and not state["interrupted"]:
            print(stop_explanation(report.stop))
    except KeyboardInterrupt:
        rows = _rows(state)
        for label in labels:
            print(f"{label}: {rows[label][0]['outcome'] if label in rows else missing}")
        print(_attempts(run_name, max_requests))


def live_section(
    labs: str | Sequence[str],
    *,
    live: bool,
    send: bool,
    model: str,
    max_requests: int,
    run_name: str | None = None,
    describe: Callable[[str, dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Show the scripted lesson beside Jev's answers, for the challenge of each lab in ``labs``.

    ``labs`` is a lab slug or a sequence of them. ``live=False`` runs offline, whatever ``send``
    says. ``live=True, send=False`` prints the preview and sends nothing. ``live=True, send=True``
    prints the preview, sends, then prints one table. Anything but True or False for a switch is
    refused, and so is a model that is not a pinned name. ``run_name`` (default: the slugs joined,
    plus ``-live``) names the run that owns the cap; a changed model or cap for a started run is
    refused, and only a kernel restart starts a new cap. An interrupt at any point ends in the same
    table. ``describe(label, evidence)`` gives the text of each result; if it raises, the outcome is
    shown instead. Returns ``{"mode": ..., "results": {label: evidence}}`` for this call.
    """
    slugs = [labs] if isinstance(labs, str) else list(labs)
    by_slug = {lab.slug: lab for lab in LABS}
    scenarios = tuple(Scenario(by_slug[slug], challenge=True) for slug in slugs)
    name = run_name or "-".join(slugs) + "-live"
    describe = describe or _outcome
    labels = [s.label for s in scenarios]
    if type(live) is not bool or type(send) is not bool:
        print("LIVE and SEND must each be True or False. Nothing was sent.")
        return {"mode": "refused", "results": {}}
    state: dict[str, Any] = {"run": None, "report": None, "interrupted": False}
    scripted: dict[str, dict[str, Any]] = {}
    try:
        scripted = {r.scenario.label: r.evidence for r in run_selection(scenarios).results}
        if not live:
            print("Mode: OFFLINE. The scripted answers only; nothing is sent, whatever SEND says.")
            _print_table(labels, scripted, {}, describe, "not run (LIVE is False)")
            return {"mode": "offline", "results": {}}
        print("Mode: LIVE.")
        if type(model) is not str or not PINNED_MODEL.fullmatch(model):
            print("MODEL must be a pinned model name such as jev-1.14.0. Nothing was sent.")
            return {"mode": "refused", "results": {}}
        if type(max_requests) is not int or max_requests < 1:
            print("MAX_REQUESTS must be a whole number of at least 1. Nothing was sent.")
            return {"mode": "refused", "results": {}}
        images = any(p.images or p.box for p in preview(scenarios).scenarios)
        settings = LiveSettings(model=model, max_requests=max_requests, images=images)
        mode = _send(name, scenarios, settings, model, max_requests, send, state)
        if mode == "sent":
            _show(labels, scripted, state, describe, name, max_requests)
    except SelectionError as exc:
        print(f"Refused: {exc}")
        return {"mode": "refused", "results": {}}
    except KeyboardInterrupt:
        if not scripted:
            print("Interrupted before the scripted lesson finished. Nothing was sent.")
            return {"mode": "interrupted", "results": {}}
        state["interrupted"] = True
        print(
            "Interrupted. The rows show what finished; an interrupted request may still be billed."
        )
        _show(labels, scripted, state, describe, name, max_requests)
        mode = "sent"
    if mode != "sent":
        return {"mode": mode, "results": {}}
    report = state["report"]
    done = {} if report is None else {r.scenario.label: r.evidence for r in report.results}
    return {"mode": "sent", "results": done}
