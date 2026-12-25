"""Run a selection of labs offline or live, with one attempt cap for the whole run.

Three pieces, all composed from ``jev_cookbook.live``. Nothing here reimplements budgets,
retries, redaction or option checks.

- ``preview(scenarios, settings)`` sends nothing and needs neither the SDK nor a key. It runs
  each scenario offline to learn its questions and images, then checks the whole selection
  against the settings. Any problem raises ``SelectionError`` before anything could be sent.
- ``LiveRun(name, settings)`` owns exactly one ``LiveBackend``, and so exactly one attempt cap,
  for its whole life. It closes only the client it built. A name is unique in this process:
  building a second run with the same name raises ``RunNameInUse`` instead of quietly refilling
  the cap; ``new=True`` is the explicit way to start a fresh budget.
- ``run_selection(scenarios, live=...)`` runs the labs in order with ``live.backend`` as their
  backend. Without ``live`` every lab runs scripted, exactly as ``Lab.run()`` does. A live
  failure stops the run and is reported with the completed results; it never falls back to
  scripted answers.

See the "Lab runs" section of ``docs/live.md``.
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Any

from PIL import Image

from jev_cookbook.answers import DecisionResult, Usage
from jev_cookbook.backends import LIVE_ENV
from jev_cookbook.live import (
    API_KEY_ENV,
    BOX_MODELS,
    DEFAULT_MAX_RETRIES,
    BudgetExceeded,
    LiveBackend,
    LiveCallError,
    LiveConfigError,
    LiveResponseError,
    check_live_environment,
    check_official_endpoint,
    redact_message,
    validate_live_options,
)
from jev_cookbook.vision import image_reference, image_request_profile, validate_image_asset

from .catalog import LABS, SAME_INPUT_CHALLENGES, Lab
from .trial import observe_requests

# A pinned model ID such as jev-1.13.0. An alias (jev-latest) may answer with any version.
PINNED_MODEL = re.compile(r"jev-\d+\.\d+\.\d+")

__all__ = [
    "LiveRun",
    "ModelMismatch",
    "RunBusy",
    "RunClosed",
    "get_run",
    "open_run",
    "LiveSettings",
    "Preview",
    "RunNameInUse",
    "RunReport",
    "Scenario",
    "SelectionError",
    "preview",
    "run_selection",
]


class SelectionError(ValueError):
    """The selection cannot run with these settings. Raised before any request is sent."""


class RunNameInUse(RuntimeError):
    """A run with this name already started in this process, so its budget is not refilled."""


class RunClosed(RunNameInUse):
    """A closed run cannot be used again, and its spent attempts are not restored."""


class ModelMismatch(RuntimeError):
    """The service answered with a different model than the pinned one that was requested."""


def _closed_error(run: LiveRun) -> RunClosed:
    """The one message every closed-run path raises, so a reader is not pointed to a refill."""
    return RunClosed(
        f"live run {run.name!r} is closed and cannot be used again: "
        f"{run.requests_made} of {run.live.max_requests} attempts were spent, and opening it "
        "again does not restore them."
    )


@dataclass(frozen=True)
class LiveSettings:
    """The explicit live choices for one run. There are no defaults for the model or the cap."""

    model: str
    max_requests: int
    max_retries: int = DEFAULT_MAX_RETRIES
    images: bool = False
    long_context: bool = False

    def __post_init__(self) -> None:
        validate_live_options(
            self.model,
            max_requests=self.max_requests,
            max_retries=self.max_retries,
            images=self.images,
            long_context=self.long_context,
        )


@dataclass(frozen=True)
class Scenario:
    """One lab, default or challenge scenario."""

    lab: Lab
    challenge: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.lab, Lab) or self.lab not in LABS:
            raise SelectionError(f"not a lab in the catalog: {self.lab!r}")
        if type(self.challenge) is not bool:
            raise SelectionError("challenge must be a bool")

    @property
    def label(self) -> str:
        return f"{self.lab.slug}/{'challenge' if self.challenge else 'default'}"


# -- preview -----------------------------------------------------------------------------


SHOWN_TEXT = 80  # longest string shown in full in a preview; longer ones are cut and labelled
SHOWN_ITEMS = 10  # longest list shown in full; the rest are counted
DEPENDENCY_NOTE = (
    "The requests below are the scripted path. Later requests depend on earlier answers, so a "
    "live run may send different ones once a live answer differs from the scripted one."
)


def _shown(value: Any) -> Any:
    """A copy of ``value`` that a reader can scan: long strings and lists are cut, and labelled."""
    if isinstance(value, str):
        if len(value) > SHOWN_TEXT:
            return f"{value[:SHOWN_TEXT]}... [truncated: {len(value)} characters]"
        return value
    if isinstance(value, Mapping):
        return {str(key): _shown(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_shown(item) for item in value[:SHOWN_ITEMS]]
        if len(value) > SHOWN_ITEMS:
            items.append(f"... [truncated: {len(value) - SHOWN_ITEMS} more items]")
        return items
    return value


@dataclass(frozen=True)
class PlannedRequest:
    """One request of the scripted path. Images are named and sized; their bytes are never shown."""

    number: int
    state: Any  # shown form: long values cut and labelled
    questions: tuple[dict[str, Any], ...]  # shown form
    images: tuple[dict[str, Any], ...]  # one entry per distinct reference: name and size
    image_copies: int  # every use of a reference, as LiveBackend counts them
    distinct_images: int
    state_full: Any  # uncut, for preview(...).text(full=True)
    questions_full: tuple[dict[str, Any], ...]


def _planned_request(
    number: int, state: Any, questions: Mapping[str, Any], assets: Any
) -> PlannedRequest:
    shown_questions, full_questions = [], []
    for name, question in questions.items():
        described = question.to_dict()
        entry: dict[str, Any] = {
            "name": name,
            "type": described["type"],
            "instructions": _shown(described["instructions"]),
        }
        whole: dict[str, Any] = {
            "name": name,
            "type": described["type"],
            "instructions": described["instructions"],
        }
        if described.get("criteria"):
            entry["criteria"] = _shown(described["criteria"])
            whole["criteria"] = deepcopy(described["criteria"])
        shown_questions.append(entry)
        full_questions.append(whole)
    profile = image_request_profile(state, questions, assets)
    shown_images = []
    for reference, asset in (assets or {}).items():
        with Image.open(io.BytesIO(validate_image_asset(asset))) as image:
            width, height = image.size
        shown_images.append(
            {"reference": reference, "width": width, "height": height, "format": asset["format"]}
        )
    return PlannedRequest(
        number=number,
        state=_shown(deepcopy(state)),
        questions=tuple(shown_questions),
        images=tuple(shown_images),
        image_copies=profile.copies,
        distinct_images=profile.distinct_assets,
        state_full=deepcopy(state),
        questions_full=tuple(full_questions),
    )


def _request_view(request: PlannedRequest, full: bool) -> dict[str, Any]:
    if full:
        return {
            "number": request.number,
            "state": request.state_full,
            "questions": list(request.questions_full),
            "images": list(request.images),
        }
    return {
        "number": request.number,
        "state": request.state,
        "questions": list(request.questions),
        "images": list(request.images),
    }


@dataclass(frozen=True)
class PlannedScenario:
    label: str
    title: str
    level: str
    decisions_scripted: int
    decisions_at_most: int | None
    questions: tuple[str, ...]
    box: bool
    images: bool
    image_copies_scripted: int
    max_images_per_decision: int
    same_input: bool  # a challenge that changes only scripted answers: live sends the default input
    requests: tuple[PlannedRequest, ...]


@dataclass(frozen=True)
class Preview:
    """What a run would do. Every number is an estimate or a bound, never a measurement."""

    mode: str  # "live" or "scripted"
    scenarios: tuple[PlannedScenario, ...]
    model: str | None
    max_requests: int | None
    max_retries: int | None
    images: bool | None
    long_context: bool | None
    decisions_scripted: int
    decisions_at_most: int | None
    attempts_at_most: int | None
    may_stop_early: bool | None
    notes: tuple[str, ...]

    def as_dict(self, *, full: bool = False) -> dict[str, Any]:
        """Plain data. Long values are cut unless ``full=True``, as in ``text``."""
        out = asdict(self)
        for scenario_out, scenario in zip(out["scenarios"], self.scenarios, strict=True):
            scenario_out["requests"] = [_request_view(r, full) for r in scenario.requests]
        return out

    def text(self, *, full: bool = False) -> str:
        """Plain ASCII lines for a terminal or a notebook cell.

        Long state values and instructions are cut and labelled by default. ``full=True`` prints
        every value in full.
        """
        lines = []
        if self.mode == "live":
            lines.append(
                f"Live run (no request is sent by this preview). Model requested: {self.model}."
            )
            lines.append(
                f"Attempt cap for the whole selection: {self.max_requests}; "
                f"retries per decision: {self.max_retries}; images: "
                f"{'yes' if self.images else 'no'}; long context: "
                f"{'yes' if self.long_context else 'no'}."
            )
        else:
            lines.append("Scripted run: offline, no request is sent, no key or SDK needed.")
        for s in self.scenarios:
            bound = (
                "no fixed bound"
                if s.decisions_at_most is None
                else f"at most {s.decisions_at_most} decisions"
            )
            lines.append(
                f"  {s.label:<28} {s.decisions_scripted:>2} "
                f"request{'' if s.decisions_scripted == 1 else 's'} scripted, {bound}"
            )
            if s.images:
                lines.append(
                    f"    images: {s.image_copies_scripted} copies scripted "
                    f"(each use of a reference counts), at most {s.max_images_per_decision} "
                    "in one request"
                )
            for request in s.requests:
                view = _request_view(request, full)
                state = json.dumps(view["state"], ensure_ascii=True, sort_keys=True)
                lines.append(f"    request {request.number}  state: {state}")
                for q in view["questions"]:
                    detail = f"{q['name']} ({q['type']}): {json.dumps(q['instructions'])}"
                    if "criteria" in q:
                        detail += f" options: {json.dumps(q['criteria'], ensure_ascii=True)}"
                    lines.append(f"      question {detail}")
                for image in request.images:
                    lines.append(
                        f"      image {image['reference']}: {image['width']}x{image['height']} "
                        f"{image['format']} (bytes not shown)"
                    )
                    if image["description"]:
                        lines.append(f"        shows: {image['description']}")
        lines.append(
            f"Estimate: about {self.decisions_scripted} requests if every answer arrives first time."
        )
        if self.decisions_at_most is None:
            lines.append("Upper bound: none. The attempt cap is the only limit.")
        else:
            lines.append(f"Upper bound: {self.decisions_at_most} decisions.")
        if self.attempts_at_most is not None:
            lines.append(
                f"Attempts, retries included: at most {self.attempts_at_most}; cap {self.max_requests}."
            )
        if self.may_stop_early is None or self.may_stop_early:
            lines.append(
                "The run may stop early when the cap is reached. Nothing is raised to avoid it."
            )
        lines.extend(self.notes)
        return "\n".join(lines)


def _checked(scenarios: Sequence[Scenario]) -> tuple[Scenario, ...]:
    chosen = tuple(scenarios)
    if not chosen:
        raise SelectionError("select at least one lab scenario")
    for scenario in chosen:
        if not isinstance(scenario, Scenario):
            raise SelectionError(f"expected Scenario objects, got {type(scenario).__name__}")
    return chosen


def _plan(scenario: Scenario) -> PlannedScenario:
    """Run the lab offline once, reading each request as it goes. Nothing is sent."""
    requests: list[PlannedRequest] = []

    def observe(
        state: Any, questions: Mapping[str, Any], assets: Any, describe: Mapping[str, str]
    ) -> None:
        request = _planned_request(len(requests) + 1, state, questions, assets)
        images = tuple(
            {**image, "description": describe.get(image["reference"], "")}
            for image in request.images
        )
        requests.append(replace(request, images=images))

    with observe_requests(observe):
        evidence = scenario.lab.run(challenge=scenario.challenge)
    trace = evidence["trace"]
    copies = [r.image_copies for r in requests]
    return PlannedScenario(
        label=scenario.label,
        title=scenario.lab.title,
        level=scenario.lab.level,
        decisions_scripted=len(trace),
        decisions_at_most=scenario.lab.max_decisions(challenge=scenario.challenge),
        questions=tuple(sorted({name for entry in trace for name in entry["questions"]})),
        box=any(q["type"] == "box" for entry in trace for q in entry["questions"].values()),
        images=any(bool(r.images) for r in requests),
        image_copies_scripted=sum(copies),
        max_images_per_decision=max(copies, default=0),
        requests=tuple(requests),
        same_input=scenario.challenge and scenario.lab.slug in SAME_INPUT_CHALLENGES,
    )


def _same_input_note(planned: Sequence[PlannedScenario]) -> tuple[str, ...]:
    labels = [p.label for p in planned if p.same_input]
    if not labels:
        return ()
    return (
        f"Same input: {', '.join(labels)} changes only scripted answers. A live challenge sends "
        "the same first request as its default. Later requests depend on the answers, live or "
        "scripted, so they may differ.",
    )


def _bounded(planned: PlannedScenario) -> PlannedScenario:
    """A lab's bound counts its unedited code. Once the requests planned here exceed it (for
    example after a setting was changed), the bound is no longer true, so none is shown."""
    if (
        planned.decisions_at_most is not None
        and planned.decisions_scripted > planned.decisions_at_most
    ):
        return replace(planned, decisions_at_most=None)
    return planned


def preview(scenarios: Sequence[Scenario], settings: LiveSettings | None = None) -> Preview:
    """Describe a run without sending anything. Raises ``SelectionError`` for a bad selection.

    With ``settings=None`` the preview describes the scripted run. With settings it also
    checks the whole selection against them: a Box lab needs ``jev-1.14.0``, image labs need
    ``images=True``, and a ``TYPESAFE_BASE_URL`` override to another host is refused. It does
    not import the SDK or read the key.
    """
    chosen = _checked(scenarios)
    planned = tuple(_bounded(_plan(scenario)) for scenario in chosen)
    scripted = sum(p.decisions_scripted for p in planned)
    at_most_each = [p.decisions_at_most for p in planned]
    at_most = None if None in at_most_each else sum(at_most_each)
    if settings is None:
        return Preview(
            mode="scripted",
            scenarios=planned,
            model=None,
            max_requests=None,
            max_retries=None,
            images=None,
            long_context=None,
            decisions_scripted=scripted,
            decisions_at_most=at_most,
            attempts_at_most=None,
            may_stop_early=None,
            notes=(
                DEPENDENCY_NOTE,
                "A live run also needs a LiveSettings object, JEV_COOKBOOK_LIVE=1, "
                f"{API_KEY_ENV} and the optional SDK. Each is checked before the first request.",
                *_same_input_note(planned),
            ),
        )

    try:
        check_official_endpoint()
    except LiveConfigError as exc:
        raise SelectionError(f"{exc} Nothing was sent.") from None
    problems = []
    for scenario, p in zip(chosen, planned, strict=True):
        if p.box and settings.model not in BOX_MODELS:
            problems.append(
                f"{scenario.label} has a Box question, which needs model "
                f"{sorted(BOX_MODELS)[0]!r}; got {settings.model!r}"
            )
        if (p.images or p.box) and not settings.images:
            problems.append(
                f"{scenario.label} sends images or Box questions, which need images=True"
            )
    if problems:
        raise SelectionError("; ".join(problems) + ". Nothing was sent.")

    attempts = None if at_most is None else at_most * (settings.max_retries + 1)
    if attempts is None:
        may_stop_early: bool | None = True
    else:
        may_stop_early = attempts > settings.max_requests
    notes = [
        DEPENDENCY_NOTE,
        "The attempt cap counts every request, retries included. The estimate above assumes "
        "no failures; the cap is what protects you.",
        "Token usage is reported by the service only when it returns it. None is estimated here.",
        *_same_input_note(planned),
    ]
    return Preview(
        mode="live",
        scenarios=planned,
        model=settings.model,
        max_requests=settings.max_requests,
        max_retries=settings.max_retries,
        images=settings.images,
        long_context=settings.long_context,
        decisions_scripted=scripted,
        decisions_at_most=at_most,
        attempts_at_most=attempts,
        may_stop_early=may_stop_early,
        notes=tuple(notes),
    )


# -- the run -----------------------------------------------------------------------------

_RUNS: dict[str, LiveRun] = {}
_RUNS_LOCK = threading.Lock()


class RunBusy(RuntimeError):
    """Another selection is already running on this live run. Wait for it; results would mix."""


# The run whose selection is executing in this context, so its own labs may call the backend.
_IN_SELECTION: ContextVar[object | None] = ContextVar("live_selection_run", default=None)


class _Metered:
    """The backend a lab sees: the run's one LiveBackend, counting what was actually sent."""

    mode = "live"

    def __init__(self, run: LiveRun) -> None:
        self._run = run
        self.decisions = 0
        self.retries = 0
        self.log: list[tuple[str, str]] = []
        self.trace: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        return self._run.live.model

    def decide(self, state: Any, questions: Any, *, assets: Any = None) -> DecisionResult:
        if _IN_SELECTION.get() is self._run:
            # Inside this run's own selection, which already holds the busy lock.
            return self._decide(state, questions, assets)
        # A direct call holds the busy lock for its whole duration, so no selection can start
        # while it is in flight and a selection cannot interleave with it.
        if not self._run._busy.acquire(blocking=False):
            raise RunBusy(
                f"live run {self._run.name!r} is busy: a selection or another direct call is "
                "running on it. Wait for it to finish. Nothing was sent."
            )
        try:
            return self._decide(state, questions, assets)
        finally:
            self._run._busy.release()

    def _decide(self, state: Any, questions: Any, assets: Any) -> DecisionResult:
        if self._run.closed:
            raise _closed_error(self._run)
        if os.environ.get(LIVE_ENV, "") != "1":
            raise LiveConfigError(
                f"{LIVE_ENV} is not 1 any more, so this live run refuses to send. Nothing was sent."
            )
        before = self._run.live.requests_made
        try:
            result = self._run.live.decide(state, questions, assets=assets)
        finally:
            # Every attempt after the first in this call is a retry that was really sent. A retry
            # decided on but refused by the budget was never sent, so it is not counted.
            self.retries += max(0, self._run.live.requests_made - before - 1)
        requested = self._run.live.requested_model
        if PINNED_MODEL.fullmatch(requested) and result.model != requested:
            # Refused before it is counted or recorded: the answer is not used, and the lab stops.
            raise ModelMismatch(
                f"model {requested!r} was requested, but the service answered with "
                f"{result.model!r}. That answer is not used and nothing else is sent. Check the "
                "model ID, or request the model it returned on purpose."
            )
        self.decisions += 1
        sources = {answer.provenance.source for answer in result.answers.values()}
        self.log.append((result.model, ",".join(sorted(sources))))
        self.trace.append(_trace_entry(state, questions, assets, result))
        return result


def _trace_entry(state: Any, questions: Any, assets: Any, result: DecisionResult) -> dict[str, Any]:
    """The same record a scripted Trial keeps: references for images, never their bytes."""
    return {
        "state": deepcopy(state),
        "questions": {name: q.to_dict() for name, q in questions.items()},
        "assets": {ref: image_reference(asset) for ref, asset in (assets or {}).items()},
        "result": result.to_dict(),
    }


class LiveRun:
    """One deliberate live run: one LiveBackend, one attempt cap, for its whole life.

    Use it as a context manager, or call ``close()``. Names are unique in the process.
    ``open_run(name, settings)`` is the notebook pattern: it returns the run already started under
    that name, with its remaining budget, or starts it. Constructing ``LiveRun`` with a name that is
    taken raises ``RunNameInUse``. ``new=True`` discards the earlier run and starts a fresh budget
    on purpose, so a cell containing ``new=True`` refills the cap every time it runs. Keep it out
    of any cell that is re-run. Live runs need ``JEV_COOKBOOK_LIVE=1``, ``TYPESAFE_API_KEY`` and the
    SDK, even when a ``client`` is injected; the key is read from the environment only when no
    client is injected. One selection at a time: a second ``run_selection`` on the same run
    raises ``RunBusy``.
    """

    def __init__(
        self,
        name: str,
        settings: LiveSettings,
        *,
        client: Any = None,
        new: bool = False,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if type(name) is not str or not name.strip():
            raise ValueError("a live run needs a name, such as 'cafe-tour'")
        if not isinstance(settings, LiveSettings):
            raise TypeError("settings must be a LiveSettings")
        check_live_environment()
        with _RUNS_LOCK:
            previous = _RUNS.get(name)
            if previous is not None and previous.closed and not new:
                raise _closed_error(previous)
            if previous is not None and not new:
                raise RunNameInUse(
                    f"live run {name!r} already started in this process: "
                    f"{previous.requests_made} of {previous.live.max_requests} attempts spent. "
                    "Constructing it again does not refill the cap. Use open_run(name, settings) "
                    "to continue it, or pass new=True to start a new budget on purpose."
                )
            self.name = name
            self.settings = settings
            self._closed = False
            self._busy = threading.Lock()
            self.live = LiveBackend(
                settings.model,
                client=client,
                max_requests=settings.max_requests,
                max_retries=settings.max_retries,
                images=settings.images,
                long_context=settings.long_context,
                sleep=sleep,
            )
            self._metered = _Metered(self)
            _RUNS[name] = self
        if previous is not None:
            previous.close()

    @property
    def backend(self) -> Any:
        """The backend to pass to ``Lab.run(backend=...)``."""
        return self._metered

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def requests_made(self) -> int:
        return self.live.requests_made

    @property
    def requests_remaining(self) -> int:
        return self.live.requests_remaining

    def close(self) -> None:
        """Release the client this run built. An injected client stays yours."""
        if not self._closed:
            self._closed = True
            self.live.close()

    def __enter__(self) -> LiveRun:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"LiveRun({self.name!r}, requests={self.requests_made}/{self.live.max_requests}, "
            f"closed={self._closed})"
        )

    def ledger(self) -> dict[str, Any]:
        """Plain data for the whole run. Usage appears only when the service returned it.

        ``calls_without_usage`` counts successful calls that returned no token counts.
        ``usage_complete`` is true only when at least one call succeeded, every attempt sent
        succeeded (``successful_calls == requests_made``), and every successful call reported its
        counts. An attempt that did not succeed (a timeout, an answer that does not fit the
        questions, or a request interrupted by Ctrl-C) may still have been processed and billed,
        and its counts are not kept, so the total is then partial. Once false it stays false for
        the run.
        """
        base = self.live.ledger()
        out: dict[str, Any] = {
            "name": self.name,
            "requested_model": base["requested_model"],
            "model": base["model"],
            "max_requests": base["max_requests"],
            "max_retries": self.settings.max_retries,
            "requests_made": base["requests_made"],
            "requests_remaining": self.requests_remaining,
            "decisions": self._metered.decisions,
            "retries": self._metered.retries,
            "failed_attempts": base["failed_attempts"],
            "request_ids": base["request_ids"],
            "calls_without_usage": base["calls_without_usage"],
            "usage_complete": base["successful_calls"] > 0
            and base["successful_calls"] == base["requests_made"]
            and base["calls_without_usage"] == 0,
        }
        usage = _usage_fields(self.live.usage_total)
        if usage:
            out["usage"] = usage
        return out


def get_run(name: str) -> LiveRun:
    """The run already started under ``name`` in this process, with its budget as it stands."""
    with _RUNS_LOCK:
        run = _RUNS.get(name)
    if run is None:
        raise LookupError(f"no live run named {name!r} in this process; start it with open_run()")
    return run


def open_run(
    name: str,
    settings: LiveSettings,
    *,
    client: Any = None,
    sleep: Callable[[float], None] = time.sleep,
) -> LiveRun:
    """Continue the run named ``name`` if this process has it, otherwise start it.

    This is the notebook pattern. An existing run is returned unchanged, so its remaining budget
    is what is left and the cap is never refilled. ``settings`` must equal the run's settings, and
    ``client`` can only be given when the run is started. Never pass ``new=True`` here.
    """
    with _RUNS_LOCK:
        existing = _RUNS.get(name)
    if existing is None:
        return LiveRun(name, settings, client=client, sleep=sleep)
    if existing.closed:
        raise _closed_error(existing)
    if client is not None:
        raise ValueError(f"live run {name!r} already exists, so a client cannot be set for it now")
    if existing.settings != settings:
        raise RunNameInUse(
            f"live run {name!r} exists with different settings; keep the settings it started with "
            "or start a new run with a new name"
        )
    return existing


def _usage_fields(usage: Usage) -> dict[str, int]:
    """Only the counts the service reported. A missing count is absent, never zero."""
    return {
        name: value
        for name, value in (
            ("input_tokens", usage.input_tokens),
            ("output_tokens", usage.output_tokens),
        )
        if value is not None
    }


@dataclass(frozen=True)
class ScenarioResult:
    scenario: Scenario
    evidence: dict[str, Any]
    live: dict[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "lab": self.scenario.lab.slug,
            "scenario": "challenge" if self.scenario.challenge else "default",
            "evidence": self.evidence,
        }
        if self.live is not None:
            out["live"] = self.live
        return out


@dataclass(frozen=True)
class Stop:
    """Why a live run stopped early. Results before it are kept; the stopped lab's partial is too.

    ``decisions``, ``attempts`` and ``retries`` count what was really sent and answered for the
    stopped scenario. ``partial_trace`` holds its successful requests in the scripted trace format,
    labelled partial because the lab did not finish.
    """

    reason: str
    scenario: str
    message: str
    decisions: int
    attempts: int
    retries: int
    partial_trace: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class RunReport:
    mode: str
    results: tuple[ScenarioResult, ...]
    stop: Stop | None
    ledger: dict[str, Any] | None

    @property
    def complete(self) -> bool:
        return self.stop is None

    def as_dict(self) -> dict[str, Any]:
        stopped = None
        if self.stop is not None:
            stopped = {**asdict(self.stop), "partial": True}
        return {
            "mode": self.mode,
            "complete": self.complete,
            "results": [r.as_dict() for r in self.results],
            "stopped": stopped,
            "ledger": self.ledger,
        }

    def text(self) -> str:
        lines = []
        for r in self.results:
            label = f"{r.scenario.label:<28}"
            if r.live is None:
                lines.append(
                    f"{label} scripted {r.evidence['calls']:>2} decisions   {r.evidence['outcome']}"
                )
            else:
                lines.append(
                    f"{label} live     {r.live['decisions']:>2} decisions, "
                    f"{r.live['attempts']} attempts, {r.live['retries']} retries   "
                    f"{r.evidence['outcome']}"
                )
        if self.stop is not None:
            s = self.stop
            lines.append(
                f"STOPPED ({s.reason}) in {s.scenario}; partial: {s.decisions} decisions, "
                f"{s.attempts} attempts, {s.retries} retries, {len(s.partial_trace)} trace "
                f"entries kept. {s.message}"
            )
        if self.ledger is not None:
            lines.append(
                f"Attempts {self.ledger['requests_made']} of {self.ledger['max_requests']}; "
                f"remaining {self.ledger['requests_remaining']}."
            )
        return "\n".join(lines)


def _stop_reason(exc: BaseException) -> str:
    if isinstance(exc, ModelMismatch):
        return "model mismatch"
    if isinstance(exc, BudgetExceeded):
        return "budget exhausted"
    if isinstance(exc, LiveResponseError):
        return "unusable response"
    if isinstance(exc, LiveCallError):
        return "service error"
    if isinstance(exc, LiveConfigError):
        return "configuration"
    return "lab error"


def run_selection(scenarios: Sequence[Scenario], *, live: LiveRun | None = None) -> RunReport:
    """Run the selection in order. Validation finishes before the first request.

    Without ``live`` every scenario runs scripted through ``Lab.run()`` and errors propagate, as
    they always have. With ``live`` each scenario runs against ``live.backend``. A failure
    (budget exhausted, service or response error, configuration, or an error inside a lab)
    stops the selection and is returned as ``RunReport.stop``, next to the scenarios that
    finished. The run is not closed here; the caller owns it.

    A KeyboardInterrupt is not swallowed: it propagates, with the report of what completed and
    was paid for attached as ``exc.partial_report``. A second selection on the same run while
    one is active raises ``RunBusy``.
    """
    chosen = _checked(scenarios)
    if live is None:
        results = tuple(ScenarioResult(s, s.lab.run(challenge=s.challenge), None) for s in chosen)
        return RunReport(mode="scripted", results=results, stop=None, ledger=None)

    if not isinstance(live, LiveRun):
        raise TypeError("live must be a LiveRun")
    if not live._busy.acquire(blocking=False):
        raise RunBusy(
            f"live run {live.name!r} is already running a selection. Wait for it to finish; "
            "a second selection on the same run would mix the per-scenario figures."
        )
    token = _IN_SELECTION.set(live)
    try:
        return _run_live(chosen, live)
    finally:
        _IN_SELECTION.reset(token)
        live._busy.release()


def _run_live(chosen: tuple[Scenario, ...], live: LiveRun) -> RunReport:
    if live.closed:
        raise _closed_error(live)
    plan = preview(chosen, live.settings)  # raises before any request
    sdk = check_live_environment()
    if any(p.images or p.box for p in plan.scenarios) and not hasattr(sdk, "Image"):
        raise LiveConfigError("image labs require typesafe-sdk>=0.7.5,<0.8. Nothing was sent.")

    results: list[ScenarioResult] = []
    stop: Stop | None = None
    metered = live._metered
    for scenario in chosen:
        before = (
            metered.decisions,
            metered.retries,
            live.requests_made,
            len(metered.log),
            len(metered.trace),
        )
        try:
            evidence = scenario.lab.run(challenge=scenario.challenge, backend=live.backend)
        except KeyboardInterrupt as interrupt:
            stop = _stopped(live, scenario, before, "interrupted", "the run was interrupted")
            interrupt.partial_report = RunReport(
                mode="live", results=tuple(results), stop=stop, ledger=live.ledger()
            )
            raise
        except Exception as exc:  # any failure stops the run; nothing falls back to scripts
            message = redact_message(f"{type(exc).__name__}: {exc}")
            stop = _stopped(live, scenario, before, _stop_reason(exc), message)
            break
        models = [m for m, _ in metered.log[before[3] :]]
        sources = sorted({s for _, s in metered.log[before[3] :]})
        results.append(
            ScenarioResult(
                scenario,
                evidence,
                {
                    "model_requested": live.live.requested_model,
                    "model_returned": sorted(set(models)) or None,
                    "source": sources or None,
                    "decisions": metered.decisions - before[0],
                    "attempts": live.requests_made - before[2],
                    "retries": metered.retries - before[1],
                    "remaining": live.requests_remaining,
                },
            )
        )
    return RunReport(mode="live", results=tuple(results), stop=stop, ledger=live.ledger())


def _stopped(
    live: LiveRun,
    scenario: Scenario,
    before: tuple[int, int, int, int, int],
    reason: str,
    message: str,
) -> Stop:
    metered = live._metered
    return Stop(
        reason=reason,
        scenario=scenario.label,
        message=message,
        decisions=metered.decisions - before[0],
        attempts=live.requests_made - before[2],
        retries=metered.retries - before[1],
        partial_trace=tuple(metered.trace[before[4] :]),
    )
