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
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

from PIL import Image

from jev_cookbook.answers import DecisionResult, Usage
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
from jev_cookbook.vision import validate_image_asset

from .catalog import LABS, Lab
from .trial import observe_requests

__all__ = [
    "LiveRun",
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
    state: Any
    questions: tuple[dict[str, Any], ...]
    images: tuple[dict[str, Any], ...]


def _planned_request(
    number: int, state: Any, questions: Mapping[str, Any], assets: Any
) -> PlannedRequest:
    shown_questions = []
    for name, question in questions.items():
        described = question.to_dict()
        entry: dict[str, Any] = {
            "name": name,
            "type": described["type"],
            "instructions": _shown(described["instructions"]),
        }
        if described.get("criteria"):
            entry["criteria"] = _shown(described["criteria"])
        shown_questions.append(entry)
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
    )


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

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def text(self) -> str:
        """Plain ASCII lines for a terminal or a notebook cell."""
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
            at_most = "no fixed bound" if s.decisions_at_most is None else s.decisions_at_most
            lines.append(
                f"  {s.label:<28} {s.decisions_scripted:>2} requests scripted, "
                f"at most {at_most} decisions"
            )
            for request in s.requests:
                state = json.dumps(request.state, ensure_ascii=True, sort_keys=True)
                lines.append(f"    request {request.number}  state: {state}")
                for q in request.questions:
                    detail = f"{q['name']} ({q['type']}): {json.dumps(q['instructions'])}"
                    if "criteria" in q:
                        detail += f" options: {json.dumps(q['criteria'], ensure_ascii=True)}"
                    lines.append(f"      question {detail}")
                for image in request.images:
                    lines.append(
                        f"      image {image['reference']}: {image['width']}x{image['height']} "
                        f"{image['format']} (bytes not shown)"
                    )
        lines.append(DEPENDENCY_NOTE)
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

    def observe(state: Any, questions: Mapping[str, Any], assets: Any) -> None:
        requests.append(_planned_request(len(requests) + 1, state, questions, assets))

    with observe_requests(observe):
        evidence = scenario.lab.run(challenge=scenario.challenge)
    trace = evidence["trace"]
    copies = [len(entry["assets"]) for entry in trace]
    return PlannedScenario(
        label=scenario.label,
        title=scenario.lab.title,
        level=scenario.lab.level,
        decisions_scripted=len(trace),
        decisions_at_most=scenario.lab.max_decisions(challenge=scenario.challenge),
        questions=tuple(sorted({name for entry in trace for name in entry["questions"]})),
        box=any(q["type"] == "box" for entry in trace for q in entry["questions"].values()),
        images=any(copies),
        image_copies_scripted=sum(copies),
        max_images_per_decision=max(copies, default=0),
        requests=tuple(requests),
    )


def preview(scenarios: Sequence[Scenario], settings: LiveSettings | None = None) -> Preview:
    """Describe a run without sending anything. Raises ``SelectionError`` for a bad selection.

    With ``settings=None`` the preview describes the scripted run. With settings it also
    checks the whole selection against them: a Box lab needs ``jev-1.14.0``, image labs need
    ``images=True``, and a ``TYPESAFE_BASE_URL`` override to another host is refused. It does
    not import the SDK or read the key.
    """
    chosen = _checked(scenarios)
    planned = tuple(_plan(scenario) for scenario in chosen)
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
            ),
        )

    check_official_endpoint()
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


class _Metered:
    """The backend a lab sees: the run's one LiveBackend, counting successes and retries."""

    mode = "live"

    def __init__(self, run: LiveRun) -> None:
        self._run = run
        self.decisions = 0
        self.retries = 0
        self.log: list[tuple[str, str]] = []

    @property
    def model(self) -> str:
        return self._run.live.model

    def decide(self, state: Any, questions: Any, *, assets: Any = None) -> DecisionResult:
        if self._run.closed:
            raise RuntimeError(f"live run {self._run.name!r} is closed; start a new run")
        try:
            result = self._run.live.decide(state, questions, assets=assets)
        finally:
            # ``last_retried`` is reset at the start of every decide, so it is this call's list.
            self.retries += len(self._run.live.last_retried)
        self.decisions += 1
        sources = {answer.provenance.source for answer in result.answers.values()}
        self.log.append((result.model, ",".join(sorted(sources))))
        return result


class LiveRun:
    """One deliberate live run: one LiveBackend, one attempt cap, for its whole life.

    Use it as a context manager, or call ``close()``. Constructing a second run with the same
    ``name`` in the same process raises ``RunNameInUse``, so a re-run notebook cell cannot
    refill the cap. Pass ``new=True`` to discard the earlier run (it is closed) and start a fresh
    budget on purpose. Live runs need ``JEV_COOKBOOK_LIVE=1``, ``TYPESAFE_API_KEY`` and the SDK,
    even when a ``client`` is injected; the key is read from the environment only when no client
    is injected.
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
            if previous is not None and not new:
                raise RunNameInUse(
                    f"live run {name!r} already started in this process: "
                    f"{previous.requests_made} of {previous.live.max_requests} attempts spent. "
                    "Constructing it again does not refill the cap. Use the existing run "
                    "object, or pass new=True to start a new budget on purpose."
                )
            self.name = name
            self.settings = settings
            self._closed = False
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
        """Plain data for the whole run. Usage appears only when the service returned it."""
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
        }
        usage = _usage_fields(self.live.usage_total)
        if usage:
            out["usage"] = usage
        return out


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
    """Why a live run stopped early. Its results before this point are still in the report."""

    reason: str
    scenario: str
    message: str
    decisions: int
    attempts: int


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
        return {
            "mode": self.mode,
            "complete": self.complete,
            "results": [r.as_dict() for r in self.results],
            "stopped": None if self.stop is None else asdict(self.stop),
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
                f"STOPPED ({s.reason}) in {s.scenario} after {s.decisions} decisions and "
                f"{s.attempts} attempts: {s.message}"
            )
        if self.ledger is not None:
            lines.append(
                f"Attempts {self.ledger['requests_made']} of {self.ledger['max_requests']}; "
                f"remaining {self.ledger['requests_remaining']}."
            )
        return "\n".join(lines)


def _stop_reason(exc: BaseException) -> str:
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
    """
    chosen = _checked(scenarios)
    if live is None:
        results = tuple(ScenarioResult(s, s.lab.run(challenge=s.challenge), None) for s in chosen)
        return RunReport(mode="scripted", results=results, stop=None, ledger=None)

    if not isinstance(live, LiveRun):
        raise TypeError("live must be a LiveRun")
    if live.closed:
        raise RuntimeError(f"live run {live.name!r} is closed; start a new run")
    plan = preview(chosen, live.settings)  # raises before any request
    sdk = check_live_environment()
    if any(p.images or p.box for p in plan.scenarios) and not hasattr(sdk, "Image"):
        raise LiveConfigError("image labs require typesafe-sdk>=0.7.5,<0.8. Nothing was sent.")

    results: list[ScenarioResult] = []
    stop: Stop | None = None
    for scenario in chosen:
        metered = live._metered
        before = (metered.decisions, metered.retries, live.requests_made, len(metered.log))
        try:
            evidence = scenario.lab.run(challenge=scenario.challenge, backend=live.backend)
        except Exception as exc:  # any failure stops the run; nothing falls back to scripts
            stop = Stop(
                reason=_stop_reason(exc),
                scenario=scenario.label,
                message=redact_message(f"{type(exc).__name__}: {exc}"),
                decisions=metered.decisions - before[0],
                attempts=live.requests_made - before[2],
            )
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
