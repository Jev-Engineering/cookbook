"""Typed answers for offline tests of the live route, shared by the decision labs.

The live route (``run_selection`` with a ``LiveRun``, or a lab's ``run(backend=live.backend)``)
sends each request to a client's ``system_one``. ``TypedService`` plays that client without a
network: it counts every request and answers each request from ``respond(state, questions)``,
which returns one spec per question the lab asks in that request.

- Choice: ``{option: probability}`` over the options (they should sum to 1), or the option name
  alone for a certain answer. An option the question does not list is an error.
- Noul: a probability between 0 and 1.
- Score: a list of probabilities, one per level, in the order the question lists its levels.
- Box: ``(edges, confidence)``, where ``edges`` has top, bottom, left and right in 0 to 1 and
  ``confidence`` is a number or ``None``.

A spec for a question the lab did not ask, or no spec for one it did, is an error. Answers are
built with the package's own answer classes, so validation and the published confidence formulas
apply as they do to a real response. Only decision inference goes through here; a lab's actions
(orders, queues, lights, imports) stay local. The dummy key is assembled at run time, and no SDK
client is built.

Part 2 of #915 and #916 use the same helpers. Keep these names and shapes stable.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
import types
from collections.abc import Callable, Mapping
from typing import Any

from jev_cookbook import BoxAnswer, ChoiceAnswer, NoulAnswer, Provenance, ScoreAnswer
from jev_cookbook.labs import run as run_module
from jev_cookbook.labs.catalog import LABS
from jev_cookbook.labs.run import LiveRun, LiveSettings, Scenario, run_selection

DUMMY = "-".join(["dummy", "not", "a", "key", "0123456789"])
MODEL = "jev-1.13.0"
BOX_MODEL = "jev-1.14.0"
SYN = Provenance.synthetic()
LAB = {lab.slug: lab for lab in LABS}
_RUN_IDS = itertools.count(1)


def _run_name(slug: str, kind: str) -> str:
    """A new name for each live run, so one test can run the same lab more than once."""
    return f"{slug}-{kind}-{next(_RUN_IDS)}"


Respond = Callable[[Any, Mapping[str, Any]], Mapping[str, Any]]


class Resp:
    """SDK-shaped response: ``model_dump_json`` and a ``request_id`` property."""

    def __init__(self, body: dict[str, Any], request_id: str = "req-typed") -> None:
        self._body = body
        self._rid = request_id

    def model_dump_json(self) -> str:
        return json.dumps(self._body)

    @property
    def request_id(self) -> str:
        return self._rid


def answer_body(question: Mapping[str, Any], spec: Any) -> dict[str, Any]:
    """One API-shaped answer for ``question`` built from ``spec`` (see the module docstring)."""
    kind = question["type"]
    if kind == "noul":
        body = NoulAnswer(float(spec), SYN).to_dict()
    elif kind == "choice":
        names = list(question["criteria"])
        if isinstance(spec, str):
            spec = {spec: 1.0}
        unknown = sorted(set(spec) - set(names))
        if unknown:
            raise ValueError(f"options {unknown} are not in the choice's criteria {names}")
        probabilities = {name: float(spec.get(name, 0.0)) for name in names}
        body = ChoiceAnswer.from_probabilities(probabilities, SYN).to_dict()
    elif kind == "score":
        levels = list(question["criteria"])
        body = ScoreAnswer.from_probabilities([float(p) for p in spec], levels, SYN).to_dict()
    elif kind == "box":
        edges, confidence = spec
        body = BoxAnswer(dict(edges), confidence, SYN).to_dict()
    else:
        raise TypeError(f"no typed spec for a {kind!r} question")
    del body["provenance"]
    return body


class TypedService:
    """Counts every request the live route sends and answers each one from ``respond``."""

    def __init__(self, respond: Respond, *, model: str = MODEL) -> None:
        self.respond = respond
        self.model = model
        self.calls: list[dict[str, Any]] = []
        self.closed = 0

    def system_one(self, **kwargs: Any) -> Resp:
        self.calls.append(kwargs)
        questions = kwargs["questions"]
        specs = dict(self.respond(kwargs["state"], questions))
        extra = sorted(set(specs) - set(questions))
        if extra:
            raise AssertionError(f"a typed answer was given for {extra}, which the lab never asked")
        missing = sorted(set(questions) - set(specs))
        if missing:
            raise AssertionError(f"no typed answer for the asked question(s) {missing}")
        answers = {name: answer_body(question, specs[name]) for name, question in questions.items()}
        usage = {"input_tokens": 120, "output_tokens": 7}
        return Resp({"model": kwargs["model"], "usage": usage, "answers": answers})

    def close(self) -> None:
        self.closed += 1


def settings(**kw: Any) -> LiveSettings:
    base: dict[str, Any] = dict(model=MODEL, max_requests=25, max_retries=2)
    base.update(kw)
    return LiveSettings(**base)


def enable_live(monkeypatch):
    """Live mode switched on with a dummy key, and a clean run registry for each test."""
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    monkeypatch.setattr(run_module, "_RUNS", {})
    if importlib.util.find_spec("typesafe_sdk") is None:
        # The py3.10 shards do not install the optional SDK; the run never builds a client.
        stub = types.ModuleType("typesafe_sdk")

        class RetryPolicy:
            def __init__(self, **options: Any) -> None:
                self.options = options

        stub.RetryPolicy = RetryPolicy
        monkeypatch.setitem(sys.modules, "typesafe_sdk", stub)
    return monkeypatch


def fixed(**specs: Any) -> Respond:
    """A respond function that gives the same specs for every request."""
    return lambda state, questions: specs


def capped(name: str, respond: Respond, max_requests: int = 25) -> tuple[LiveRun, TypedService]:
    """An open live run with its own cap, not yet entered. Use it as a context manager for several calls.

    The name gets a counter suffix, so one test can open more than one run.
    """
    service = TypedService(respond)
    live = LiveRun(
        _run_name(name, "open"),
        settings(max_requests=max_requests),
        client=service,
        sleep=lambda s: None,
    )
    return live, service


def route_capped(
    slug: str, respond: Respond, *, max_requests: int, challenge: bool = False, **kwargs: Any
):
    """Run one original scenario on the live route under a request cap. It must stop at the cap.

    Returns ``(report, service)``: ``service.calls`` holds every request that was really sent. A run
    that finishes under its cap, or stops for any other reason, fails the assertion here.
    """
    service = TypedService(respond)
    cap = settings(max_requests=max_requests, **kwargs)
    with LiveRun(_run_name(slug, "capped"), cap, client=service, sleep=lambda s: None) as live:
        report = run_selection([Scenario(LAB[slug], challenge)], live=live)
    # A mistyped answer also stops a run, with another reason. Only the budget may pass as a cap.
    stop = report.stop
    assert stop is not None and stop.reason == "budget exhausted", (
        f"expected a stop at the request cap ('budget exhausted'), got {stop!r}"
    )
    return report, service


def route_run(slug: str, respond: Respond, *, challenge: bool = False, **kwargs: Any):
    """Run one original scenario through ``run_selection`` on the live route.

    Returns ``(evidence, live, service)``: the lab's own evidence, the run's per-scenario
    ledger, and the service that counted every request. A run that stopped is an error here;
    use ``route_capped`` to test a stop.
    """
    service = TypedService(respond)
    with LiveRun(
        _run_name(slug, "typed"), settings(**kwargs), client=service, sleep=lambda s: None
    ) as live:
        report = run_selection([Scenario(LAB[slug], challenge)], live=live)
    assert report.stop is None, report.stop
    result = report.results[0]
    return result.evidence, result.live, service


def live_lab(
    slug: str,
    respond: Respond,
    lab_run: Callable[..., dict],
    *,
    live_settings: Mapping[str, Any] | None = None,
    **lab_kwargs: Any,
):
    """Call a lab's own ``run`` with the live backend, for cases the scenarios do not cover.

    ``lab_run`` is the lab's ``run``, or one of its helpers given the live backend through
    ``backend=``. ``live_settings`` (``model``, ``max_requests``, ``images`` and so on) builds the
    run's settings; ``lab_kwargs`` go to the lab. Returns ``(evidence, service)``.
    """
    service = TypedService(respond)
    cap = settings(**(live_settings or {}))
    with LiveRun(_run_name(slug, "direct"), cap, client=service, sleep=lambda s: None) as live:
        evidence = lab_run(backend=live.backend, **lab_kwargs)
    return evidence, service
