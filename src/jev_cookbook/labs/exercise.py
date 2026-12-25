"""Small helpers for the notebook exercises: score a prediction, and try one edit safely."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

from jev_cookbook.live import LiveConfigError

from .run import (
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


# -- an optional live pass for a notebook ----------------------------------------------------
#
# A notebook's live section calls LiveComparison.preview() and LiveComparison.run() with the
# values the reader sees in the switch cell. Both compose labs/run.py and reimplement none of it.
# The helper has no default model or cap. LIVE = False always means offline.

# The pinned-model rule of labs/run.py in PR #930, repeated here until #930 is on main; then import it.
PINNED_MODEL = re.compile(r"jev-\d+\.\d+\.\d+")
REFUSED_MODEL = "MODEL must be a pinned model name such as jev-1.14.0. Nothing was sent. The value is not shown."

# Process state keyed by run name, as labs/run.py keeps its runs. A kernel restart clears it,
# which also starts a new cap.
_SHOWN: dict[
    str, tuple[tuple, str]
] = {}  # settings and request fingerprint of the last live preview
_KEPT: dict[
    str, dict[str, tuple[dict, str]]
] = {}  # results already paid for: label -> (evidence, source)


def _fingerprint(plan: Any) -> str:
    """The requests a preview describes, as plain data. An edit that changes them changes this."""
    return json.dumps(plan.as_dict(full=True)["scenarios"], sort_keys=True, default=str)


def _shown_plan(plan: Any) -> Any:
    """The bound counts the unedited lab. Once the scripted requests exceed it, show no bound."""
    if plan.decisions_at_most is not None and plan.decisions_scripted > plan.decisions_at_most:
        return replace(
            plan,
            scenarios=tuple(replace(s, decisions_at_most=None) for s in plan.scenarios),
            decisions_at_most=None,
            attempts_at_most=None,
            may_stop_early=True,
            notes=(
                *plan.notes,
                "These requests are more than the lab's own bound, which is for the unedited lab. "
                "No bound is shown.",
            ),
        )
    return plan


def _run_state(name: str, settings: LiveSettings) -> str:
    """Attempts spent and left, and whether the values shown would be refused."""
    try:
        run = get_run(name)
    except LookupError:
        return f"Run '{name}': not started. Its cap starts with the first live run."
    if run.closed:
        return (
            f"Run '{name}' is closed: {run.requests_made} of {run.live.max_requests} attempts were "
            "spent, and a closed run cannot continue. Restarting the kernel starts a new cap."
        )
    line = (
        f"Run '{name}': {run.requests_made} of {run.live.max_requests} attempts spent, "
        f"{run.requests_remaining} left."
    )
    if run.settings != settings:
        line += (
            f" It was started with model {run.settings.model} and cap {run.settings.max_requests}, "
            f"and these cells show {settings.model} and {settings.max_requests}, so nothing is sent. "
            "Put back the values it started with to continue, or restart the kernel. A restart "
            "starts a new cap, and a notebook saved with LIVE = True sends again on Restart and Run "
            "All: set LIVE = False before you save."
        )
    return line


def _source(live: dict[str, Any]) -> str:
    returned = live.get("model_returned") or []
    got = ", ".join(returned) if returned else "none returned"
    return f"Jev live, requested {live['model_requested']}, returned {got}"


class LiveComparison:
    """One notebook's live pass over some lab scenarios, under one named run and one cap.

    ``preview(live=..., model=..., max_requests=...)`` describes what a run would send, with the
    attempts already spent and left, and sends nothing. ``run(live=..., model=..., max_requests=...)``
    sends only when ``live`` is True and the values match the last preview of this run. False always
    runs offline. Any other difference is refused with a plain message, and nothing is sent.
    """

    def __init__(
        self, run_name: str, scenarios: Sequence[Scenario], *, images: bool = False
    ) -> None:
        if type(images) is not bool:
            raise TypeError("images must be True or False")
        self.run_name = run_name
        self.scenarios = tuple(scenarios)
        self.images = images

    def _settings(self, model: Any, max_requests: Any) -> LiveSettings:
        if type(model) is not str or not PINNED_MODEL.fullmatch(model):
            raise ValueError(REFUSED_MODEL)
        return LiveSettings(model=model, max_requests=max_requests, images=self.images)

    def preview(self, *, live: bool, model: str, max_requests: int) -> str:
        """Text for the cell. Sends nothing; it records the values so that ``run`` can check them."""
        if type(live) is not bool:
            return "LIVE must be True or False. Nothing was sent."
        mode = (
            "Mode: LIVE. Nothing is sent by this preview."
            if live
            else "Mode: OFFLINE. Nothing is sent. This is what LIVE = True would send."
        )
        try:
            settings = self._settings(model, max_requests)
            plan = preview(self.scenarios, settings)
        except (ValueError, TypeError, SelectionError) as exc:
            return f"{mode}\nRefused: {exc}"
        if live:
            _SHOWN[self.run_name] = ((model, max_requests, self.images), _fingerprint(plan))
        return "\n".join([mode, _run_state(self.run_name, settings), _shown_plan(plan).text()])

    def run(self, *, live: bool, model: str, max_requests: int) -> LivePass:
        """Run the scenarios. A lab already paid for in this run is kept, not sent again."""
        if type(live) is not bool:
            return LivePass.refused("LIVE must be True or False. Nothing was sent.")
        if not live:
            report = run_selection(self.scenarios)
            kept = {r.scenario.label: (r.evidence, "scripted (offline)") for r in report.results}
            labels = tuple(s.label for s in self.scenarios)
            return LivePass("offline", labels, kept=kept, fresh=frozenset(kept))
        try:
            settings = self._settings(model, max_requests)
        except ValueError as exc:
            return LivePass.refused(str(exc))
        shown = _SHOWN.get(self.run_name)
        if shown is None or shown[0] != (model, max_requests, self.images):
            return LivePass.refused(
                "The preview does not show these values. Run the preview cell with them first. "
                "Nothing was sent."
            )
        try:
            plan = preview(self.scenarios, settings)
        except SelectionError as exc:
            return LivePass.refused(str(exc))
        if _fingerprint(plan) != shown[1]:
            return LivePass.refused(
                "The requests changed since the preview, for example because an edit is active. "
                "Run the preview in the same cell as the run. Nothing was sent."
            )
        try:
            live_run = open_run(self.run_name, settings)
        except RunNameInUse:
            return LivePass.refused(_run_state(self.run_name, settings) + " Nothing was sent.")
        except LiveConfigError as exc:
            return LivePass.refused(str(exc))
        labels = tuple(s.label for s in self.scenarios)
        kept = _KEPT.setdefault(self.run_name, {})
        pending = tuple(s for s in self.scenarios if s.label not in kept)
        report, interrupted = None, False
        if pending:
            try:
                report = run_selection(pending, live=live_run)
            except KeyboardInterrupt as interrupt:
                report, interrupted = interrupt.partial_report, True
        fresh = set()
        if report is not None:
            for result in report.results:
                label = result.scenario.label
                kept[label] = (result.evidence, _source(result.live))
                fresh.add(label)
        return LivePass(
            "interrupted" if interrupted else "live",
            labels,
            kept=dict(kept),
            fresh=frozenset(fresh),
            stop=None if report is None else report.stop,
            live_run=live_run,
        )


class LivePass:
    """What one ``LiveComparison.run()`` produced. ``status`` is offline, live, interrupted or refused.

    ``kept`` maps each lab label to its result and source. ``fresh`` lists the labels this run
    produced; the rest were paid for by an earlier run in this kernel.
    """

    def __init__(
        self,
        status: str,
        labels: Sequence[str] = (),
        *,
        message: str = "",
        kept: Mapping[str, tuple[dict, str]] | None = None,
        fresh: frozenset = frozenset(),
        stop: Any = None,
        live_run: Any = None,
    ) -> None:
        self.status = status
        self.labels = tuple(labels)
        self.message = message
        self.kept = dict(kept or {})
        self.fresh = frozenset(fresh)
        self.stop = stop  # a Stop from labs/run.py
        self.live_run = live_run

    @classmethod
    def refused(cls, message: str) -> LivePass:
        return cls("refused", message=message)

    def evidence(self, label: str) -> dict[str, Any] | None:
        """The lab's own result for ``label``, from this run or an earlier one; None if not reached."""
        entry = self.kept.get(label)
        return None if entry is None else entry[0]

    def source(self, label: str) -> str:
        entry = self.kept.get(label)
        if entry is None:
            return ""
        return entry[1] if label in self.fresh else f"{entry[1]}, kept from an earlier run"

    def text(self) -> str:
        if self.status == "refused":
            return f"Refused. {self.message}"
        if self.status == "offline":
            lines = ["Mode: OFFLINE. The scripted answers; nothing was sent."]
        else:
            run = self.live_run
            lines = [
                f"Mode: LIVE. Run '{run.name}': {run.requests_made} of {run.live.max_requests} "
                f"attempts spent, {run.requests_remaining} left."
            ]
        for label in self.labels:
            entry = self.kept.get(label)
            if entry is None:
                lines.append(f"  {label:<30} not reached in this run")
            else:
                lines.append(f"  {label:<30} {entry[0]['outcome']}  [{self.source(label)}]")
        if self.status == "interrupted":
            lines.append(
                "Interrupted. The rows above are what finished. An interrupted request may still "
                "have been billed. Running the cell again continues the same cap, and finished labs "
                "are not sent again."
            )
        if self.stop is not None:
            lines.append(stop_explanation(self.stop))
        return "\n".join(lines)


def stop_explanation(stop: Any) -> str:
    """One plain sentence for a learner: what stopped, where, and what was already sent."""
    return (
        f"The live run stopped in {stop.scenario} ({stop.reason}): {stop.message} "
        f"Sent so far in that lab: {stop.attempts} attempts. Nothing after the stop was sent."
    )
