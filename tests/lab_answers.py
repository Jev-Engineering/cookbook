"""Typed answers for offline tests of the live route, shared by the decision labs.

The live route (``run_selection`` with a ``LiveRun``, or a lab's ``run(backend=live.backend)``)
sends each request to a client's ``system_one``. ``TypedService`` plays that client without a
network: it counts every request and answers each question from ``respond(state, questions)``,
which returns one spec per question name.

- Choice: ``{option: probability}`` over the options (they should sum to 1), or the option name
  alone for a certain answer.
- Noul: a probability between 0 and 1.
- Score: a list of probabilities, one per level, in the order the question lists its levels.

Answers are built with the package's own answer classes, so the published confidence formulas and
validation apply exactly as they do to a real response. Only decision inference goes through here;
a lab's actions (orders, queues, lights, imports) stay local. The dummy key is assembled at run
time, and no SDK client is built.

Part 2 of #915 and #916 use the same helpers, so keep these names and shapes stable.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from jev_cookbook import ChoiceAnswer, NoulAnswer, Provenance, ScoreAnswer
from jev_cookbook.labs import run as run_module
from jev_cookbook.labs.catalog import LABS
from jev_cookbook.labs.run import LiveRun, LiveSettings, Scenario, run_selection

DUMMY = "-".join(["dummy", "not", "a", "key", "0123456789"])
MODEL = "jev-1.13.0"
SYN = Provenance.synthetic()
LAB = {lab.slug: lab for lab in LABS}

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
            probabilities = {name: 1.0 if name == spec else 0.0 for name in names}
        else:
            probabilities = {name: float(spec.get(name, 0.0)) for name in names}
        body = ChoiceAnswer.from_probabilities(probabilities, SYN).to_dict()
    elif kind == "score":
        levels = list(question["criteria"])
        body = ScoreAnswer.from_probabilities([float(p) for p in spec], levels, SYN).to_dict()
    else:
        raise TypeError(f"TypedService has no spec for a {kind!r} question")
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
        specs = self.respond(kwargs["state"], kwargs["questions"])
        answers = {
            name: answer_body(question, specs[name])
            for name, question in kwargs["questions"].items()
        }
        usage = {"input_tokens": 120, "output_tokens": 7}
        return Resp({"model": kwargs["model"], "usage": usage, "answers": answers})

    def close(self) -> None:
        self.closed += 1


def settings(**kw: Any) -> LiveSettings:
    base: dict[str, Any] = dict(model=MODEL, max_requests=25, max_retries=2)
    base.update(kw)
    return LiveSettings(**base)


@pytest.fixture
def typed_live(monkeypatch):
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


def route_run(slug: str, respond: Respond, *, challenge: bool = False, **kwargs: Any):
    """Run one original scenario through ``run_selection`` on the live route.

    Returns ``(evidence, live, service)``: the lab's own evidence, the run's per-scenario
    ledger, and the service that counted every request.
    """
    service = TypedService(respond)
    with LiveRun(f"{slug}-typed", settings(**kwargs), client=service, sleep=lambda s: None) as live:
        report = run_selection([Scenario(LAB[slug], challenge)], live=live)
    assert report.stop is None, report.stop
    result = report.results[0]
    return result.evidence, result.live, service


def live_lab(slug: str, respond: Respond, lab_run: Callable[..., dict], **kwargs: Any):
    """Call a lab's own ``run`` with the live backend, for cases the scenarios do not cover.

    ``lab_run`` is the lab's ``run`` (or one of its helpers, given the live backend through
    ``backend=``). Returns ``(evidence, service)``; the requests are the ones the service counted.
    """
    service = TypedService(respond)
    with LiveRun(f"{slug}-direct", settings(), client=service, sleep=lambda s: None) as live:
        evidence = lab_run(backend=live.backend, **kwargs)
    return evidence, service
