"""Lab runs: preview, one budget per run, validation before sending, and redaction.

Everything here is offline. Live behaviour goes through a counting fake service (or a fake
SDK client) and never reaches the network. The dummy key is assembled at run time.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import random
import sys
import threading
import traceback
import types

import pytest

from jev_cookbook import (
    BoxAnswer,
    ChoiceAnswer,
    LiveCallError,
    LiveConfigError,
    Noul,
    NoulAnswer,
    Provenance,
    ScoreAnswer,
    ScriptedBackend,
)
from jev_cookbook.labs import run as run_module
from jev_cookbook.labs.catalog import LABS, MAX_DECISIONS, Lab
from jev_cookbook.labs.run import (
    LiveRun,
    LiveSettings,
    RunBusy,
    RunClosed,
    RunNameInUse,
    Scenario,
    SelectionError,
    get_run,
    open_run,
    preview,
    run_selection,
)

DUMMY = "-".join(["dummy", "not", "a", "key", "0123456789"])
MODEL = "jev-1.13.0"
BOX_MODEL = "jev-1.14.0"
SYN = Provenance.synthetic()
LAB = {lab.slug: lab for lab in LABS}


def scenario(slug: str, challenge: bool = False) -> Scenario:
    return Scenario(LAB[slug], challenge)


# -- fakes -------------------------------------------------------------------------------


class Resp:
    """SDK-shaped response: ``model_dump_json`` and a ``request_id`` property."""

    def __init__(self, body, request_id="req-1"):
        self._body = body
        self._rid = request_id

    def model_dump_json(self):
        return json.dumps(self._body)

    @property
    def request_id(self):
        return self._rid


class ApiError(Exception):
    def __init__(self, status, msg="boom"):
        super().__init__(msg)
        self.status = status
        self.request_id = f"req-err-{status}"


def _answer(question: dict) -> dict:
    """An API-shaped answer for one question: the first option or level is favoured."""
    kind = question["type"]
    if kind == "noul":
        body = NoulAnswer(0.97, SYN).to_dict()
    elif kind == "choice":
        names = list(question["criteria"])
        weights = [9.0] + [1.0] * (len(names) - 1)
        probs = {n: w / sum(weights) for n, w in zip(names, weights, strict=True)}
        body = ChoiceAnswer.from_probabilities(probs, SYN).to_dict()
    elif kind == "score":
        levels = list(question["criteria"])
        weights = [1.0] * (len(levels) - 1) + [9.0]
        probs = [w / sum(weights) for w in weights]
        body = ScoreAnswer.from_probabilities(probs, levels, SYN).to_dict()
    else:
        body = BoxAnswer(dict(left=0.25, top=0.25, right=0.75, bottom=0.75), 0.95, SYN).to_dict()
    del body["provenance"]
    return body


class FakeService:
    """Counts every send. Plays ``outcomes`` in order (None answers normally), then answers."""

    def __init__(self, *outcomes, usage=True):
        self.outcomes = list(outcomes)
        self.usage = usage
        self.calls = []
        self.closed = 0

    def system_one(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcomes.pop(0) if self.outcomes else None
        if out is None:
            body = {
                "model": kwargs["model"],
                "usage": {"input_tokens": 120, "output_tokens": 7} if self.usage else None,
                "answers": {name: _answer(q) for name, q in kwargs["questions"].items()},
            }
            out = Resp(body)
        if isinstance(out, BaseException):
            raise out
        return out

    def close(self):
        self.closed += 1


def settings(**kw) -> LiveSettings:
    base = dict(model=MODEL, max_requests=25, max_retries=2)
    base.update(kw)
    return LiveSettings(**base)


@pytest.fixture(autouse=True)
def sdk_for_fake_clients(monkeypatch):
    """An explicit live run needs the SDK installed, even with a fake client (the rule under test).

    The py3.10 CI shards do not install the optional extra, so there a stand-in module supplies
    the names the cookbook reads. The 3.14 shards run with the real SDK.
    """
    if importlib.util.find_spec("typesafe_sdk") is None:
        stub = types.ModuleType("typesafe_sdk")

        class RetryPolicy:
            def __init__(self, **options):
                self.options = options

        class TypeSafeClient:
            def __init__(self, **options):
                raise AssertionError("tests inject a fake client; no SDK client is built")

        class Image:
            def __init__(self, data):
                self.data = data

        stub.RetryPolicy, stub.TypeSafeClient, stub.Image = RetryPolicy, TypeSafeClient, Image
        monkeypatch.setitem(sys.modules, "typesafe_sdk", stub)


@pytest.fixture
def live_env(monkeypatch):
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    monkeypatch.setattr(run_module, "_RUNS", {})
    return monkeypatch


@pytest.fixture
def no_sleep(monkeypatch):
    return lambda seconds: None


# -- configuration and preview -------------------------------------------------------------


def test_no_selection_is_scripted_even_with_key_and_flag(live_env):
    report = run_selection([scenario("cafe_cart"), scenario("date_anchor", True)])
    assert report.mode == "scripted" and report.complete and report.ledger is None
    for result in report.results:
        assert result.live is None
        assert result.evidence["mode"] == "scripted"
        assert set(result.evidence) == {"mode", "calls", "trace", "outcome", "details"}
    assert report.results[0].evidence == LAB["cafe_cart"].run()


@pytest.mark.parametrize(
    "flag, key",
    [("1", None), (None, DUMMY), ("0", DUMMY)],
    ids=["flag-only", "key-only", "flag-zero"],
)
def test_flag_or_key_alone_changes_nothing(monkeypatch, flag, key):
    monkeypatch.setattr(run_module, "_RUNS", {})
    if flag is None:
        monkeypatch.delenv("JEV_COOKBOOK_LIVE", raising=False)
    else:
        monkeypatch.setenv("JEV_COOKBOOK_LIVE", flag)
    if key is None:
        monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    else:
        monkeypatch.setenv("TYPESAFE_API_KEY", key)
    service = FakeService()
    with pytest.raises(LiveConfigError):
        LiveRun("alone", settings(), client=service)
    assert service.calls == []
    report = run_selection([scenario("cafe_cart")])
    assert report.mode == "scripted"


def test_missing_sdk_is_refused_before_anything_is_sent(live_env, monkeypatch):
    monkeypatch.setitem(sys.modules, "typesafe_sdk", None)
    service = FakeService()
    with pytest.raises(LiveConfigError, match=r"jev_cookbook\[live\]"):
        LiveRun("nosdk", settings(), client=service)
    assert service.calls == []


def test_preview_needs_neither_sdk_nor_key_and_builds_no_client(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("JEV_COOKBOOK_LIVE", raising=False)
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    monkeypatch.setitem(sys.modules, "typesafe_sdk", None)

    def no_client(*args, **kwargs):
        raise AssertionError("the preview must not construct a backend")

    monkeypatch.setattr(run_module, "LiveBackend", no_client)
    plan = preview([scenario("cafe_cart"), scenario("seam_shift", True)], settings(images=True))
    assert plan.mode == "live" and plan.model == MODEL and plan.max_requests == 25
    assert plan.decisions_scripted == 3 + 2
    assert plan.decisions_at_most == 3 + 2
    assert plan.attempts_at_most == 5 * 3 and plan.may_stop_early is False
    assert "Estimate" in plan.text() and "about 5 requests" in plan.text()
    json.dumps(plan.as_dict(), allow_nan=False)


def test_preview_says_when_the_cap_may_stop_the_run():
    plan = preview(
        [scenario("feeder_visits")], settings(max_requests=4, max_retries=0, images=True)
    )
    assert plan.decisions_at_most == 5 and plan.attempts_at_most == 5
    assert plan.may_stop_early is True
    assert "may stop early" in plan.text()
    assert plan.max_requests == 4  # never raised to fit the estimate


def test_scripted_preview_sends_nothing_and_says_so():
    plan = preview([scenario("switchback")])
    assert plan.mode == "scripted" and plan.decisions_at_most == 8
    assert plan.attempts_at_most is None and plan.may_stop_early is None
    assert "no request is sent" in plan.text().lower()


def test_lab_without_a_fixed_bound_is_described_as_unbounded():
    lab = Lab("date_anchor", "x", "Beginner")
    assert lab.max_decisions() == MAX_DECISIONS["date_anchor"][0]
    original = MAX_DECISIONS["date_anchor"]
    try:
        MAX_DECISIONS["date_anchor"] = (None, None)
        plan = preview([scenario("date_anchor")], settings())
        assert plan.decisions_at_most is None and plan.attempts_at_most is None
        assert "no fixed bound" in plan.text()
    finally:
        MAX_DECISIONS["date_anchor"] = original


@pytest.mark.parametrize("bad", [dict(model=""), dict(max_requests=0), dict(max_retries=-1)])
def test_invalid_settings_are_refused_at_construction(bad):
    with pytest.raises((ValueError, TypeError)):
        settings(**bad)


def test_bool_budget_is_refused():
    with pytest.raises((ValueError, TypeError)):
        settings(max_requests=True)


def test_every_lab_bound_covers_its_scripted_run():
    for lab in LABS:
        for challenge in (False, True):
            bound = lab.max_decisions(challenge=challenge)
            scripted = len(lab.run(challenge=challenge)["trace"])
            assert bound is not None and scripted <= bound, (lab.slug, challenge)


def test_box_lab_refuses_other_models_and_images_before_any_request(live_env, no_sleep):
    service = FakeService()
    live = LiveRun("box", settings(model="jev-latest", images=True), client=service)
    with pytest.raises(SelectionError, match="jev-1.14.0"):
        run_selection([scenario("ocr_check")], live=live)
    live.close()
    service = FakeService()
    live = LiveRun("box2", settings(model=BOX_MODEL, images=False), client=service)
    with pytest.raises(SelectionError, match="images=True"):
        run_selection([scenario("ocr_check")], live=live)
    assert service.calls == []
    live.close()


def test_whole_selection_is_checked_before_the_first_lab_runs(live_env):
    service = FakeService()
    live = LiveRun("whole", settings(model=MODEL, images=False), client=service)
    with pytest.raises(SelectionError):
        run_selection([scenario("cafe_cart"), scenario("probability_islands")], live=live)
    assert service.calls == []
    assert live.requests_made == 0
    live.close()


def test_disallowed_endpoint_is_refused_with_zero_requests(live_env, monkeypatch):
    monkeypatch.setenv("TYPESAFE_BASE_URL", "https://example.invalid")
    with pytest.raises(SelectionError, match="TYPESAFE_BASE_URL"):
        preview([scenario("cafe_cart")], settings())
    service = FakeService()
    with pytest.raises(LiveConfigError):
        LiveRun("endpoint", settings(), client=service)
    assert service.calls == []


def test_image_labs_need_images_enabled_in_settings(live_env):
    with pytest.raises(SelectionError, match="images=True"):
        preview([scenario("cafe_cart"), scenario("seam_shift")], settings(images=False))


# -- one budget per run ---------------------------------------------------------------------


def test_live_run_reports_decisions_attempts_model_and_source(live_env, no_sleep):
    service = FakeService()
    with LiveRun("tour", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("cafe_cart")], live=live)
    assert report.mode == "live" and report.complete
    result = report.results[0]
    assert result.evidence["mode"] == "live"
    assert result.live == {
        "model_requested": MODEL,
        "model_returned": [MODEL],
        "source": ["recorded"],
        "decisions": 3,
        "attempts": 3,
        "retries": 0,
        "remaining": 22,
    }
    assert report.ledger["usage"] == {"input_tokens": 360, "output_tokens": 21}
    assert len(service.calls) == 3 and service.closed == 0


def test_usage_is_absent_when_the_service_returns_none(live_env, no_sleep):
    service = FakeService(usage=False)
    with LiveRun("nousage", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor")], live=live)
    assert "usage" not in report.ledger
    assert "input_tokens" not in report.ledger


def test_cap_two_one_retry_then_one_further_attempt_leaves_zero_and_sends_no_third(
    live_env, no_sleep
):
    # date_anchor: 503, the retry succeeds (2 attempts, cap spent). cafe_cart needs 3 decisions.
    service = FakeService(ApiError(503))
    with LiveRun("cap2", settings(max_requests=2), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor"), scenario("cafe_cart")], live=live)
        assert live.requests_remaining == 0
    assert len(service.calls) == 2
    assert [r.scenario.lab.slug for r in report.results] == ["date_anchor"]
    assert report.results[0].live["attempts"] == 2 and report.results[0].live["retries"] == 1
    assert report.stop.reason == "budget exhausted"
    assert report.stop.scenario == "cafe_cart/default" and report.stop.attempts == 0
    assert report.ledger["requests_remaining"] == 0


def test_cap_two_second_decision_of_the_same_lab_is_refused_without_a_send(live_env, no_sleep):
    service = FakeService()
    with LiveRun("cap2b", settings(max_requests=2), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("cafe_cart")], live=live)
    assert len(service.calls) == 2
    assert report.stop.reason == "budget exhausted"
    assert report.stop.decisions == 2 and report.stop.attempts == 2


def test_cap_two_with_one_retry_that_also_fails_stops_as_service_error(live_env, no_sleep):
    service = FakeService(ApiError(503), ApiError(503))
    with LiveRun(
        "retryfail", settings(max_requests=2, max_retries=1), client=service, sleep=no_sleep
    ) as live:
        report = run_selection([scenario("date_anchor"), scenario("smart_lights")], live=live)
    assert len(service.calls) == 2
    assert report.results == ()
    assert report.stop.reason == "service error" and report.stop.attempts == 2


def test_timeout_counts_as_spent_and_stops_the_run(live_env, no_sleep):
    service = FakeService(TimeoutError("slow"), TimeoutError("slow"))
    with LiveRun(
        "timeout", settings(max_requests=5, max_retries=1), client=service, sleep=no_sleep
    ) as live:
        report = run_selection([scenario("date_anchor")], live=live)
    assert len(service.calls) == 2 and live.requests_made == 2
    assert report.stop.reason == "service error" and report.stop.attempts == 2


def test_authentication_failure_stops_after_one_attempt(live_env, no_sleep):
    service = FakeService(ApiError(401))
    with LiveRun("auth", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor"), scenario("smart_lights")], live=live)
    assert len(service.calls) == 1
    assert report.results == () and report.stop.reason == "service error"
    assert report.stop.attempts == 1


def test_a_failed_live_request_never_switches_to_scripted_answers(live_env, no_sleep):
    service = FakeService(ApiError(400))
    with LiveRun("nofallback", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("cafe_cart")], live=live)
    assert report.mode == "live" and report.results == ()
    assert len(service.calls) == 1


def test_partial_progress_is_kept_with_a_labelled_stop(live_env, no_sleep):
    # date_anchor (1 decision) answers normally; cafe_cart's first request fails with 401.
    service = FakeService(None, ApiError(401))
    with LiveRun("partial", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor"), scenario("cafe_cart")], live=live)
    assert [r.scenario.lab.slug for r in report.results] == ["date_anchor"]
    assert report.stop is not None and report.stop.scenario == "cafe_cart/default"
    assert len(service.calls) == 2
    assert "STOPPED (service error)" in report.text()


def test_budget_is_shared_across_labs_and_both_scenarios(live_env, no_sleep):
    service = FakeService()
    with LiveRun("shared", settings(max_requests=4), client=service, sleep=no_sleep) as live:
        report = run_selection(
            [scenario("date_anchor"), scenario("smart_lights"), scenario("date_anchor", True)],
            live=live,
        )
    assert len(service.calls) == 3 and live.requests_remaining == 1
    assert report.complete and report.ledger["requests_remaining"] == 1


def test_a_second_selection_on_the_same_run_uses_the_remaining_budget(live_env, no_sleep):
    service = FakeService()
    with LiveRun("rerun", settings(max_requests=3), client=service, sleep=no_sleep) as live:
        first = run_selection([scenario("date_anchor")], live=live)
        second = run_selection([scenario("smart_lights"), scenario("cafe_cart")], live=live)
    assert first.complete and len(first.results) == 1
    assert [r.scenario.lab.slug for r in second.results] == ["smart_lights"]
    assert second.stop is not None and second.stop.reason == "budget exhausted"
    assert len(service.calls) == 3


def test_constructing_the_run_again_does_not_refill_the_cap(live_env, no_sleep):
    service = FakeService()
    live = LiveRun("cell", settings(max_requests=2), client=service, sleep=no_sleep)
    run_selection([scenario("date_anchor")], live=live)
    with pytest.raises(RunNameInUse, match="does not refill"):
        LiveRun("cell", settings(max_requests=2), client=service, sleep=no_sleep)
    report = run_selection([scenario("smart_lights"), scenario("date_anchor")], live=live)
    assert len(service.calls) == 2 and report.stop.reason == "budget exhausted"
    live.close()


def test_new_true_is_the_explicit_fresh_budget_and_closes_the_old_run(live_env, no_sleep):
    service = FakeService()
    old = LiveRun("explicit", settings(max_requests=1), client=service, sleep=no_sleep)
    run_selection([scenario("date_anchor")], live=old)
    fresh = LiveRun("explicit", settings(max_requests=1), client=service, new=True, sleep=no_sleep)
    assert old.closed and fresh.requests_remaining == 1
    with pytest.raises(RuntimeError, match="closed"):
        run_selection([scenario("date_anchor")], live=old)
    report = run_selection([scenario("date_anchor")], live=fresh)
    assert report.complete and len(service.calls) == 2
    fresh.close()


def test_name_guard_holds_after_close(live_env, no_sleep):
    service = FakeService()
    with LiveRun("closed-name", settings(), client=service, sleep=no_sleep):
        pass
    with pytest.raises(RunNameInUse):
        LiveRun("closed-name", settings(), client=service, sleep=no_sleep)


def test_run_needs_a_name(live_env):
    with pytest.raises(ValueError):
        LiveRun("  ", settings(), client=FakeService())


def test_closes_only_the_client_it_created(live_env, monkeypatch, no_sleep):
    import typesafe_sdk

    created = []

    class SdkClient(FakeService):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs
            created.append(self)

    monkeypatch.setattr(typesafe_sdk, "TypeSafeClient", SdkClient)
    live = LiveRun("own", settings(), sleep=no_sleep)
    assert created[0].kwargs["api_key"] == DUMMY
    report = run_selection([scenario("date_anchor")], live=live)
    assert report.complete
    live.close()
    assert created[0].closed == 1

    injected = FakeService()
    live = LiveRun("injected", settings(), client=injected, sleep=no_sleep)
    live.close()
    assert injected.closed == 0


def test_live_images_and_box_labs_run_with_their_permissions(live_env, no_sleep):
    service = FakeService()
    with LiveRun("images", settings(model=BOX_MODEL, images=True), client=service) as live:
        report = run_selection([scenario("ocr_check"), scenario("seam_shift")], live=live)
    assert report.complete, report.stop
    assert report.results[0].live["decisions"] == 2
    assert report.results[1].live["decisions"] == 2
    assert any("assets" in c and c["assets"] for c in service.calls)


def test_image_selection_without_images_refuses_even_with_a_good_service(live_env, no_sleep):
    service = FakeService()
    with LiveRun("noimg", settings(model=BOX_MODEL), client=service, sleep=no_sleep) as live:
        with pytest.raises(SelectionError):
            run_selection([scenario("seam_shift")], live=live)
    assert service.calls == []


# -- redaction -----------------------------------------------------------------------------


def test_the_key_appears_in_no_output_repr_json_trace_log_or_traceback(live_env, no_sleep, caplog):
    caplog.set_level(logging.DEBUG)
    echo = f"the service echoed {DUMMY} back"
    service = FakeService(ApiError(401, echo), ApiError(401, echo))
    with LiveRun("redact", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("cafe_cart")], live=live)
        plan = preview([scenario("cafe_cart")], settings())
        outputs = [
            repr(report),
            repr(live),
            report.text(),
            plan.text(),
            json.dumps(report.as_dict(), allow_nan=False),
            json.dumps(plan.as_dict(), allow_nan=False),
            json.dumps(live.ledger(), allow_nan=False),
        ]
        # The library's own error, raised by a real decide, then chained the way a lab would.
        try:
            live.backend.decide({"text": "x"}, {"ok": Noul(instructions="Is it ok?")})
        except LiveCallError as exc:
            try:
                raise RuntimeError("lab failed") from exc
            except RuntimeError as wrapped:
                outputs.append("".join(traceback.format_exception(wrapped)))
                outputs.append(str(wrapped.__cause__))
    assert report.stop is not None and report.stop.reason == "service error"
    outputs.append(caplog.text)
    for text in outputs:
        assert DUMMY not in text
    assert DUMMY in echo  # the echo really did contain the key, so the scrub was exercised


def test_stop_message_is_scrubbed_of_the_key(live_env, no_sleep):
    service = FakeService(ApiError(401, f"bad key {DUMMY}"))
    with LiveRun("scrub", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor")], live=live)
    assert DUMMY not in report.stop.message


def test_key_read_by_sdk_client_is_not_in_results(live_env, monkeypatch, no_sleep):
    import typesafe_sdk

    class SdkClient(FakeService):
        def __init__(self, **kwargs):
            super().__init__(ApiError(403, f"forbidden for {kwargs['api_key']}"))

    monkeypatch.setattr(typesafe_sdk, "TypeSafeClient", SdkClient)
    with LiveRun("sdkkey", settings(), sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor")], live=live)
        blob = json.dumps(report.as_dict(), allow_nan=False) + repr(report) + repr(live)
    assert DUMMY not in blob
    assert DUMMY not in report.stop.message


# -- alternate answers never exceed the bound -----------------------------------------------

STYLES = ("yes", "no", "middle", "first", "last", "random")


def _spec(question, style: str, rng: random.Random):
    if type(question).__name__ == "Noul":
        return {"yes": 0.99, "no": 0.01, "middle": 0.5, "first": 0.9, "last": 0.1}.get(
            style, rng.random()
        )
    if type(question).__name__ == "Choice":
        names = list(question.criteria)
        if style == "random":
            return {n: rng.random() for n in names}
        if style == "middle":
            return {n: 1.0 for n in names}
        if style == "no":
            pick = next((n for n in names if n in ("ask", "NONE", "unknown", "review")), names[-1])
        elif style == "last":
            pick = names[-1]
        else:
            pick = names[0]
        return {pick: 1.0}
    if type(question).__name__ == "Score":
        levels = len(question.criteria)
        if style == "random":
            return [rng.random() for _ in range(levels)]
        if style == "middle":
            return [1.0] * levels
        index = {"yes": levels - 1, "no": 0, "first": 0, "last": levels - 1}.get(style, 0)
        return [1.0 if i == index else 0.0 for i in range(levels)]
    # Box: a centred box, a tiny box, or a random one with a random confidence.
    if style == "random":
        x1, x2 = sorted(rng.random() for _ in range(2))
        y1, y2 = sorted(rng.random() for _ in range(2))
        while x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
            x1, x2 = sorted(rng.random() for _ in range(2))
            y1, y2 = sorted(rng.random() for _ in range(2))
        edges = dict(left=x1, top=y1, right=x2, bottom=y2)
        return BoxAnswer(edges, rng.random(), SYN)
    edges = dict(left=0.25, top=0.25, right=0.75, bottom=0.75)
    if style == "no":
        edges = dict(left=0.45, top=0.45, right=0.55, bottom=0.55)
    return BoxAnswer(edges, 0.95, SYN)


def _alternate(style: str, seed: int):
    def script(state, questions, _rng):
        key = json.dumps(state, sort_keys=True, default=str)
        out = {}
        for name, q in questions.items():
            rng = random.Random(f"{seed}:{style}:{name}:{key}")
            out[name] = _spec(q, style, rng)
        return out

    return script


class Counting:
    """Counts every decide the lab asks for, whether or not the answers were usable."""

    mode = "scripted"
    model = "synthetic"

    def __init__(self, inner):
        self.inner = inner
        self.count = 0

    def decide(self, state, questions, *, assets=None):
        self.count += 1
        return self.inner.decide(state, questions, assets=assets)


@pytest.mark.parametrize("lab", LABS, ids=lambda lab: lab.slug)
def test_no_answer_pattern_exceeds_the_decision_bound(lab):
    for challenge in (False, True):
        bound = lab.max_decisions(challenge=challenge)
        assert bound is not None
        counts = []
        for style in STYLES:
            for seed in (0, 1) if style == "random" else (0,):
                backend = Counting(ScriptedBackend(_alternate(style, seed)))
                try:
                    lab.run(challenge=challenge, backend=backend)
                except Exception:
                    pass  # odd answers may make a lab raise; decisions made still count
                counts.append(backend.count)
        assert max(counts) <= bound, (lab.slug, challenge, max(counts), bound)


# -- what a preview shows -------------------------------------------------------------------


def test_preview_names_each_image_with_its_size_and_never_its_bytes():
    plan = preview([scenario("seam_shift", True)], settings(images=True))
    text = plan.text()
    assert "image <tile_0>: 320x320 png (bytes not shown)" in text
    assert "request 1" in text and "request 2" in text
    blob = json.dumps(plan.as_dict(), allow_nan=False)
    for shown in (text, blob):
        assert "data_base64" not in shown
        assert "iVBORw0KGgo" not in shown  # the PNG signature in base64
    images = [img for req in plan.scenarios[0].requests for img in req.images]
    assert {img["reference"] for img in images} == {
        "<tile_0>",
        "<tile_320>",
        "<tile_640>",
        "<tile_160>",
        "<tile_480>",
    }
    assert all(img["width"] == 320 and img["height"] == 320 for img in images)


def test_preview_shows_each_request_state_and_question_definitions():
    plan = preview([scenario("cafe_cart")])
    requests = plan.scenarios[0].requests
    assert [r.number for r in requests] == [1, 2, 3]
    first = requests[0]
    assert first.state == {
        "cup": "Blue",
        "order": "A regular chai for Blue and a regular cocoa for Gold.",
    }
    assert {q["name"] for q in first.questions} == {"drink", "size"}
    assert "Which drink goes in this cup?" in plan.text()
    assert 'request 1  state: {"cup": "Blue"' in plan.text()


def test_long_values_and_lists_are_cut_and_say_so():
    long_text = "x" * 200
    shown = run_module._shown({"text": long_text, "items": list(range(12))})
    assert shown["text"].startswith("x" * 80)
    assert shown["text"].endswith("[truncated: 200 characters]")
    assert shown["items"][-1] == "... [truncated: 2 more items]"
    assert len(shown["items"]) == 11


def test_preview_says_later_requests_depend_on_earlier_answers():
    scripted = preview([scenario("cafe_cart")])
    live = preview([scenario("cafe_cart")], settings())
    for plan in (scripted, live):
        assert run_module.DEPENDENCY_NOTE in plan.notes
        assert "Later requests depend on earlier answers" in plan.text()


def test_observing_a_run_changes_neither_its_evidence_nor_leaves_an_observer_behind():
    from jev_cookbook.labs import trial as trial_module

    before = LAB["teach_back"].run()
    preview([scenario("teach_back")])
    assert LAB["teach_back"].run() == before
    assert trial_module._OBSERVERS.get() == ()


# -- review fixes: retries, partial results, interrupts, names, busy runs --------------------


class Boom(FakeService):
    """Every attempt fails with the same error, so every retry is one the run tries to send."""

    def __init__(self, error, count=10):
        super().__init__(*([error] * count))


@pytest.mark.parametrize(
    "error",
    [ApiError(503), ApiError(429), TimeoutError("slow"), ConnectionError("reset")],
    ids=["503", "429", "timeout", "connection"],
)
def test_retries_count_only_the_retries_actually_sent_at_cap_one(live_env, no_sleep, error):
    service = Boom(error)
    with LiveRun("cap1", settings(max_requests=1), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor")], live=live)
    assert len(service.calls) == 1
    assert report.stop.reason in ("budget exhausted", "service error")
    assert report.stop.attempts == 1 and report.stop.retries == 0
    assert report.ledger["requests_made"] == 1 and report.ledger["retries"] == 0


@pytest.mark.parametrize(
    "error",
    [ApiError(503), ApiError(429), TimeoutError("slow"), ConnectionError("reset")],
    ids=["503", "429", "timeout", "connection"],
)
def test_retries_count_only_the_retries_actually_sent_at_cap_two(live_env, no_sleep, error):
    service = Boom(error)
    with LiveRun("cap2fail", settings(max_requests=2), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor")], live=live)
    # First attempt fails, one retry is sent and fails, the next retry is refused by the budget.
    assert len(service.calls) == 2
    assert report.stop.reason == "budget exhausted"
    assert report.stop.attempts == 2 and report.stop.retries == 1
    assert report.ledger["requests_made"] == 2 and report.ledger["retries"] == 1


def test_a_stopped_lab_keeps_its_partial_trace_and_retry_count(live_env, no_sleep):
    service = FakeService(None, ApiError(503))  # cafe_cart: one good decision, then a retry
    with LiveRun("partial-trace", settings(max_requests=3), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("cafe_cart")], live=live)
    assert report.stop.decisions == 2 and report.stop.retries == 1
    assert len(report.stop.partial_trace) == 2
    entry = report.stop.partial_trace[0]
    assert set(entry) == {"state", "questions", "assets", "result"}
    assert "partial" in report.as_dict()["stopped"] and report.as_dict()["stopped"]["partial"]
    assert "partial:" in report.text()
    json.dumps(report.as_dict(), allow_nan=False)
    # A key in the state of the partial trace (not only an extra field) must be caught too.
    assert DUMMY not in json.dumps(report.as_dict(), allow_nan=False, default=str)


def test_ctrl_c_keeps_the_completed_paid_results_and_still_ends_the_run(live_env, no_sleep):
    service = FakeService(None, None, KeyboardInterrupt())  # date_anchor, then cafe_cart's 2nd
    with LiveRun("ctrlc", settings(), client=service, sleep=no_sleep) as live:
        with pytest.raises(KeyboardInterrupt) as err:
            run_selection([scenario("date_anchor"), scenario("cafe_cart")], live=live)
        partial = err.value.partial_report
        assert [r.scenario.lab.slug for r in partial.results] == ["date_anchor"]
        assert partial.stop.reason == "interrupted" and partial.stop.decisions == 1
        assert partial.ledger["decisions"] == 2 and partial.ledger["requests_made"] == 3
        assert len(service.calls) == 3
        # Not poisoned: the busy lock was released, so the same run can continue.
        report = run_selection([scenario("smart_lights")], live=live)
        assert report.complete


def test_the_ledger_says_when_usage_is_partial(live_env, no_sleep):
    class ToggleUsage(FakeService):
        def system_one(self, **kwargs):
            out = super().system_one(**kwargs)
            self.usage = False  # only the first call reports tokens
            return out

    service = ToggleUsage()
    with LiveRun("usage", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("cafe_cart")], live=live)
    assert report.ledger["calls_without_usage"] == 2
    assert report.ledger["usage_complete"] is False
    assert report.ledger["usage"] == {"input_tokens": 120, "output_tokens": 7}


def test_the_ledger_reports_complete_usage_only_when_every_call_reported_it(live_env, no_sleep):
    service = FakeService()
    with LiveRun("usage-ok", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor")], live=live)
    assert report.ledger["calls_without_usage"] == 0
    assert report.ledger["usage_complete"] is True


def test_fetching_an_existing_run_continues_its_remaining_budget(live_env, no_sleep):
    service = FakeService()
    first = open_run("nb", settings(max_requests=3), client=service, sleep=no_sleep)
    run_selection([scenario("date_anchor")], live=first)
    again = open_run("nb", settings(max_requests=3), sleep=no_sleep)
    assert again is first and again.requests_remaining == 2
    report = run_selection([scenario("smart_lights")], live=again)
    assert report.complete and again.requests_remaining == 1
    assert get_run("nb") is first
    first.close()


def test_open_run_refuses_different_settings_and_a_client_for_an_existing_run(live_env, no_sleep):
    service = FakeService()
    run = open_run("settle", settings(max_requests=3), client=service, sleep=no_sleep)
    with pytest.raises(RunNameInUse, match="different settings"):
        open_run("settle", settings(max_requests=9), sleep=no_sleep)
    with pytest.raises(ValueError, match="cannot be set"):
        open_run("settle", settings(max_requests=3), client=FakeService(), sleep=no_sleep)
    run.close()


def test_get_run_refuses_an_unknown_name(live_env):
    with pytest.raises(LookupError, match="open_run"):
        get_run("never-started")


def test_a_second_selection_on_the_same_run_is_refused_while_one_runs(live_env, no_sleep):
    started = threading.Event()
    release = threading.Event()

    class Held(FakeService):
        def system_one(self, **kwargs):
            started.set()
            release.wait(timeout=30)
            return super().system_one(**kwargs)

    service = Held()
    live = LiveRun("busy", settings(), client=service, sleep=no_sleep)
    results = {}

    def first():
        results["first"] = run_selection([scenario("date_anchor")], live=live)

    thread = threading.Thread(target=first)
    thread.start()
    try:
        assert started.wait(timeout=30)
        with pytest.raises(RunBusy, match="already running"):
            run_selection([scenario("smart_lights")], live=live)
    finally:
        release.set()
        thread.join(timeout=60)
    assert results["first"].complete
    assert len(service.calls) == 1
    live.close()


def test_a_closed_run_refuses_a_direct_decide_without_sending(live_env, no_sleep):
    service = FakeService()
    live = LiveRun("closedguard", settings(), client=service, sleep=no_sleep)
    live.close()
    with pytest.raises(RuntimeError, match="closed"):
        live.backend.decide({"text": "x"}, {"ok": Noul(instructions="Is it ok?")})
    assert service.calls == []


def test_the_stop_message_is_scrubbed_even_when_a_lab_raises_the_key(
    live_env, no_sleep, monkeypatch
):
    original = Lab.run

    def leaky(self, challenge=False, backend=None):
        if backend is None:  # the preview's offline planning run stays normal
            return original(self, challenge=challenge)
        raise RuntimeError(f"the lab echoed {DUMMY}")

    monkeypatch.setattr(Lab, "run", leaky)
    service = FakeService()
    with LiveRun("leak", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor")], live=live)
    assert report.stop.reason == "lab error"
    assert DUMMY not in report.stop.message and DUMMY not in report.text()


def test_run_selection_checks_the_environment_again_before_sending(live_env, no_sleep, monkeypatch):
    service = FakeService()
    with LiveRun("envchange", settings(), client=service, sleep=no_sleep) as live:
        monkeypatch.delenv("TYPESAFE_API_KEY")
        with pytest.raises(LiveConfigError, match="TYPESAFE_API_KEY"):
            run_selection([scenario("date_anchor")], live=live)
    assert service.calls == []


def test_the_dependency_note_is_printed_once_in_both_modes():
    for plan in (preview([scenario("cafe_cart")]), preview([scenario("cafe_cart")], settings())):
        assert plan.text().count(run_module.DEPENDENCY_NOTE) == 1


def test_full_text_is_available_on_request_and_cut_by_default():
    plan = preview([scenario("teach_back")])
    cut = plan.text()
    whole = plan.text(full=True)
    assert "[truncated" in cut and "[truncated" not in whole
    assert "For 2, 4, 8, 10 I get 6." in whole or "I average those two." in whole
    assert "[truncated" in json.dumps(plan.as_dict())
    assert "[truncated" not in json.dumps(plan.as_dict(full=True))


def test_observers_do_not_mix_between_concurrent_previews():
    expected = [len(r.state) for r in preview([scenario("cafe_cart")]).scenarios[0].requests]
    outcomes = []

    def worker():
        for _ in range(3):
            plan = preview([scenario("cafe_cart")])
            outcomes.append([len(r.state) for r in plan.scenarios[0].requests])

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert outcomes and all(o == expected for o in outcomes)


# -- second review round ---------------------------------------------------------------------


def test_usage_is_not_complete_after_an_unusable_response_that_carried_usage(live_env, no_sleep):
    bad = Resp({"model": MODEL, "usage": {"input_tokens": 500, "output_tokens": 50}, "answers": {}})
    service = FakeService(None, bad)  # cafe_cart: one good decision, then a paid unusable one
    with LiveRun("unusable", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("cafe_cart")], live=live)
    assert report.stop.reason == "unusable response"
    assert report.ledger["failed_attempts"] == 1
    assert report.ledger["usage"] == {"input_tokens": 120, "output_tokens": 7}
    assert report.ledger["usage_complete"] is False


def test_usage_is_not_complete_after_a_timeout_that_was_retried(live_env, no_sleep):
    service = FakeService(TimeoutError("slow"))  # retried once, then answered normally
    with LiveRun("timedout", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor")], live=live)
    assert report.complete and report.ledger["failed_attempts"] == 1
    assert report.ledger["calls_without_usage"] == 0
    assert report.ledger["usage_complete"] is False


@pytest.mark.parametrize(
    "slug, challenge, copies, most_in_one_request",
    [
        ("seam_shift", False, 5, 3),
        ("feeder_visits", False, 5, 1),
        ("ocr_check", False, 2, 1),
        ("contact_tournament", False, 10, 2),
        ("probability_islands", False, 2, 1),
        ("mask_test", False, 36, 3),
        ("switchback", False, 37, 9),
    ],
)
def test_image_copies_are_counted_per_use_as_the_backend_counts_them(
    slug, challenge, copies, most_in_one_request
):
    from jev_cookbook.vision import image_request_profile

    plan = preview([scenario(slug, challenge)]).scenarios[0]
    assert plan.image_copies_scripted == copies
    assert plan.max_images_per_decision == most_in_one_request
    # Each request's count is the backend's own profile for that request.
    assert sum(r.image_copies for r in plan.requests) == copies
    assert all(r.distinct_images <= r.image_copies for r in plan.requests)
    assert image_request_profile({}, {}, None).copies == 0


def test_the_preview_line_states_the_image_copies(monkeypatch):
    text = preview([scenario("mask_test")]).text()
    assert "images: 36 copies scripted (each use of a reference counts)" in text
    assert "at most 3 in one request" in text


def test_a_closed_run_cannot_be_opened_again_and_the_message_does_not_suggest_a_refill(
    live_env, no_sleep
):
    service = FakeService()
    run = open_run("closed-cell", settings(max_requests=2), client=service, sleep=no_sleep)
    run_selection([scenario("date_anchor")], live=run)
    run.close()
    with pytest.raises(RuntimeError, match="closed and cannot be used again") as err:
        open_run("closed-cell", settings(max_requests=2), sleep=no_sleep)
    assert "1 of 2 attempts were spent" in str(err.value)
    assert "new=True" not in str(err.value) and "new budget" not in str(err.value)
    assert len(service.calls) == 1


def test_two_cells_can_share_one_run_when_they_do_not_use_with(live_env, no_sleep):
    service = FakeService()
    cell_one = open_run("shared-cells", settings(max_requests=3), client=service, sleep=no_sleep)
    run_selection([scenario("date_anchor")], live=cell_one)
    cell_two = open_run("shared-cells", settings(max_requests=3), sleep=no_sleep)
    report = run_selection([scenario("smart_lights")], live=cell_two)
    assert report.complete and cell_two is cell_one and len(service.calls) == 2
    cell_two.close()


def test_a_direct_decide_is_refused_once_the_live_switch_is_off(live_env, no_sleep, monkeypatch):
    service = FakeService()
    with LiveRun("switchoff", settings(), client=service, sleep=no_sleep) as live:
        monkeypatch.setenv("JEV_COOKBOOK_LIVE", "0")
        with pytest.raises(LiveConfigError, match="JEV_COOKBOOK_LIVE"):
            live.backend.decide({"text": "x"}, {"ok": Noul(instructions="Is it ok?")})
    assert service.calls == []


def test_a_direct_decide_from_outside_while_a_selection_runs_is_refused(live_env, no_sleep):
    started = threading.Event()
    release = threading.Event()

    class Held(FakeService):
        def system_one(self, **kwargs):
            started.set()
            release.wait(timeout=30)
            return super().system_one(**kwargs)

    service = Held()
    live = LiveRun("direct-busy", settings(), client=service, sleep=no_sleep)
    thread = threading.Thread(target=lambda: run_selection([scenario("date_anchor")], live=live))
    thread.start()
    try:
        assert started.wait(timeout=30)
        with pytest.raises(RunBusy, match="busy"):
            live.backend.decide({"text": "x"}, {"ok": Noul(instructions="Is it ok?")})
    finally:
        release.set()
        thread.join(timeout=60)
    assert len(service.calls) == 1  # only the selection's own request was sent
    live.close()


def test_partial_trace_holds_only_the_stopped_labs_requests(live_env, no_sleep):
    service = FakeService(None, None, ApiError(401))  # date_anchor ok; cafe_cart: one ok, then 401
    with LiveRun("second-lab", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor"), scenario("cafe_cart")], live=live)
    assert [r.scenario.lab.slug for r in report.results] == ["date_anchor"]
    assert report.stop.scenario == "cafe_cart/default"
    assert len(report.stop.partial_trace) == 1
    entry = report.stop.partial_trace[0]
    assert "cup" in entry["state"] and "message" not in entry["state"]


def test_concurrent_previews_do_not_see_each_others_requests(monkeypatch):
    sequential = preview([scenario("cafe_cart")]).as_dict()
    original = run_module._planned_request
    first = {}
    first_started = threading.Event()
    second_done = threading.Event()

    def held(number, state, questions, assets):
        # The first preview pauses on its first request until the second preview has finished.
        if threading.current_thread() is first["thread"] and number == 1:
            first_started.set()
            second_done.wait(timeout=60)
        return original(number, state, questions, assets)

    monkeypatch.setattr(run_module, "_planned_request", held)
    results = {}

    def run_first():
        results["first"] = preview([scenario("cafe_cart")]).as_dict()

    def run_second():
        first_started.wait(timeout=60)
        preview([scenario("outline_reflow")])  # its requests must not reach the first preview
        second_done.set()

    first["thread"] = threading.Thread(target=run_first)
    second = threading.Thread(target=run_second)
    first["thread"].start()
    second.start()
    first["thread"].join(timeout=120)
    second.join(timeout=120)
    assert results["first"] == sequential


# -- third review round ----------------------------------------------------------------------


def test_usage_stays_incomplete_after_ctrl_c_on_the_partial_report_and_after_resuming(
    live_env, no_sleep
):
    service = FakeService(None, KeyboardInterrupt())  # cafe_cart: one answer, then Ctrl-C
    with LiveRun("ctrlc-usage", settings(), client=service, sleep=no_sleep) as live:
        with pytest.raises(KeyboardInterrupt) as err:
            run_selection([scenario("cafe_cart")], live=live)
        partial = err.value.partial_report.ledger
        assert partial["requests_made"] == 2 and partial["decisions"] == 1
        assert partial["usage_complete"] is False
        report = run_selection([scenario("smart_lights")], live=live)
        assert report.complete
        assert report.ledger["usage_complete"] is False
        assert report.ledger["requests_made"] == 3


def test_usage_is_complete_only_when_every_attempt_succeeded_and_reported(live_env, no_sleep):
    service = FakeService()
    with LiveRun("usage-positive", settings(), client=service, sleep=no_sleep) as live:
        report = run_selection([scenario("date_anchor")], live=live)
    assert report.ledger["requests_made"] == 1
    assert report.ledger["usage_complete"] is True


def test_a_direct_decide_holds_the_busy_lock_for_its_whole_duration(live_env, no_sleep):
    started = threading.Event()
    release = threading.Event()

    class Held(FakeService):
        def system_one(self, **kwargs):
            started.set()
            release.wait(timeout=30)
            return super().system_one(**kwargs)

    service = Held()
    live = LiveRun("direct-lock", settings(), client=service, sleep=no_sleep)
    direct = {}

    def call():
        direct["result"] = live.backend.decide(
            {"text": "x"}, {"ok": Noul(instructions="Is it ok?")}
        )

    thread = threading.Thread(target=call)
    thread.start()
    try:
        assert started.wait(timeout=30)
        # The direct call is in flight, so a selection cannot start alongside it.
        with pytest.raises(RunBusy, match="already running"):
            run_selection([scenario("date_anchor")], live=live)
    finally:
        release.set()
        thread.join(timeout=60)
    assert "result" in direct and len(service.calls) == 1
    # Once the direct call has finished, the lock is free again.
    assert run_selection([scenario("date_anchor")], live=live).complete
    live.close()


def test_the_selection_context_is_reset_after_every_way_a_selection_ends(live_env, no_sleep):
    service = FakeService(None, KeyboardInterrupt())
    live = LiveRun("ctx-reset", settings(), client=service, sleep=no_sleep)
    run_selection([scenario("date_anchor")], live=live)
    assert run_module._IN_SELECTION.get() is None
    with pytest.raises(KeyboardInterrupt):
        run_selection([scenario("cafe_cart")], live=live)
    assert run_module._IN_SELECTION.get() is None
    live.close()
    with pytest.raises(RunClosed):
        run_selection([scenario("date_anchor")], live=live)
    assert run_module._IN_SELECTION.get() is None


def test_every_closed_run_path_gives_the_same_message_and_no_refill_hint(live_env, no_sleep):
    service = FakeService()
    live = LiveRun("closed-msg", settings(max_requests=2), client=service, sleep=no_sleep)
    run_selection([scenario("date_anchor")], live=live)
    live.close()
    messages = []
    for attempt in (
        lambda: LiveRun("closed-msg", settings(max_requests=2), client=service, sleep=no_sleep),
        lambda: open_run("closed-msg", settings(max_requests=2), sleep=no_sleep),
        lambda: run_selection([scenario("date_anchor")], live=live),
        lambda: live.backend.decide({"text": "x"}, {"ok": Noul(instructions="Is it ok?")}),
    ):
        with pytest.raises(RunClosed) as err:
            attempt()
        messages.append(str(err.value))
    assert len(set(messages)) == 1
    assert "closed and cannot be used again" in messages[0]
    for text in messages:
        assert "new=True" not in text and "new budget" not in text and "refill" not in text
        assert "start a new run" not in text
    assert len(service.calls) == 1
