"""Small helpers for the notebook exercises: score a prediction, and try one edit safely."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .run import (
    LiveSettings,
    Preview,
    RunReport,
    Scenario,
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
# A notebook's live section calls LiveComparison and nothing else. It composes labs/run.py
# (preview, open_run, run_selection) and reimplements none of it. The notebook owns the visible
# switch (LIVE), the model and the cap; this module has no default for any of them.

OFFLINE_MODE_LINE = (
    "Mode: OFFLINE. The scripted answers above; no request is sent, even if a key is set."
)


class LiveComparison:
    """One notebook's optional live pass over some lab scenarios, with its own attempt cap.

    ``live=False`` (the notebook's ``LIVE = False``) runs the scripted scenarios and never
    touches the live backend, the key or the environment. ``live=True`` needs ``JEV_COOKBOOK_LIVE=1``,
    the key and the optional SDK, all set outside the notebook; ``run()`` refuses otherwise and
    sends nothing. ``run_name`` names the one run that owns the cap: re-running a cell continues
    it with the attempts left and never refills it. ``client`` is a test seam only: it is given
    once, when the run starts. A notebook never passes it.
    """

    def __init__(
        self,
        run_name: str,
        scenarios: Sequence[Scenario],
        *,
        live: bool,
        model: str,
        max_requests: int,
        images: bool = False,
        client: Any = None,
    ) -> None:
        # Validated even when offline, so a bad model or cap shows before the switch is turned on.
        self.settings = LiveSettings(model=model, max_requests=max_requests, images=images)
        if type(live) is not bool:
            raise TypeError("LIVE must be True or False")
        self.run_name = run_name
        self.scenarios = tuple(scenarios)
        self.live = live
        self._client = client

    def preview(self) -> Preview:
        """What a run would do, with nothing sent. Print ``.text()`` before ``run()``."""
        return preview(self.scenarios, self.settings if self.live else None)

    def summary(self) -> str:
        """A short preview for a notebook cell: what would be sent, sent by no one yet.

        The full request-by-request text is ``preview().text()``. This summary names each
        scenario's questions and images instead of quoting them, so it stays readable.
        """
        plan = self.preview()
        if plan.mode == "live":
            lines = [
                self.mode_line(),
                f"Model {plan.model}. Cap: {plan.max_requests} attempts for the whole run, "
                f"retries included ({plan.max_retries} retries per decision). "
                f"Images: {'yes' if plan.images else 'no'}.",
            ]
        else:
            lines = ["Scripted preview: nothing is sent, and no key or SDK is needed."]
        for scenario in plan.scenarios:
            notes = []
            if scenario.questions:
                notes.append("questions: " + ", ".join(scenario.questions))
            if scenario.box:
                notes.append("a Box")
            if scenario.images:
                notes.append(f"{scenario.image_copies_scripted} image copies")
            lines.append(
                f"  {scenario.label:<30} {scenario.decisions_scripted} requests scripted"
                + (f"; {'; '.join(notes)}" if notes else "")
            )
        lines.append(
            f"Estimate: {plan.decisions_scripted} requests if every answer arrives first time."
        )
        if plan.attempts_at_most is not None:
            early = ", so the run may stop early" if plan.may_stop_early else ""
            lines.append(
                f"With retries, at most {plan.attempts_at_most} attempts; the cap is "
                f"{plan.max_requests}{early}."
            )
        lines.append("Later requests depend on earlier answers, so a live run may send others.")
        lines.append("The request-by-request text is preview().text().")
        return "\n".join(lines)

    def mode_line(self) -> str:
        if not self.live:
            return OFFLINE_MODE_LINE
        return (
            f"Mode: LIVE. Jev model {self.settings.model}, one cap of "
            f"{self.settings.max_requests} attempts for this whole run, retries included."
        )

    def run(self) -> LivePass:
        """Run the scenarios once more under the same cap. A stop is returned, never raised."""
        if not self.live:
            report = run_selection(self.scenarios)
            return LivePass(OFFLINE_MODE_LINE, report, None)
        try:
            get_run(self.run_name)
            started = True
        except LookupError:
            started = False
        live_run = open_run(self.run_name, self.settings, client=None if started else self._client)
        report = run_selection(self.scenarios, live=live_run)
        return LivePass(self.mode_line(), report, live_run)


@dataclass(frozen=True)
class LivePass:
    """The outcome of one ``LiveComparison.run()``: its mode, what each scenario returned, and
    why it stopped, if it did. Labels are ``"<slug>/default"`` or ``"<slug>/challenge"``."""

    mode_line: str
    report: RunReport
    live_run: Any  # a LiveRun, or None when offline

    @property
    def live(self) -> bool:
        return self.live_run is not None

    @property
    def source(self) -> str:
        """The source label a table should show beside each result."""
        if not self.live:
            return "scripted (offline)"
        return f"Jev live, {self.live_run.live.requested_model}"

    @property
    def stop(self) -> Any:  # a Stop, or None
        return self.report.stop

    def evidence(self, label: str) -> dict[str, Any] | None:
        """The lab's own result for ``label``, or None when the run stopped before reaching it."""
        for result in self.report.results:
            if result.scenario.label == label:
                return result.evidence
        return None

    def text(self) -> str:
        """Plain lines for the cell: the mode, each finished scenario, and any stop."""
        return f"{self.mode_line}\n{self.report.text()}".rstrip()


def stop_explanation(stop: Any) -> str:
    """One plain sentence for a learner: what stopped, where, and what was already sent."""
    return (
        f"The live run stopped in {stop.scenario} ({stop.reason}): {stop.message} "
        f"Sent so far in that lab: {stop.attempts} attempts. Nothing after the stop was sent."
    )
