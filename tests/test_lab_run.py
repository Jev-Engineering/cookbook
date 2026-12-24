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
    RunNameInUse,
    Scenario,
    SelectionError,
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
    with pytest.raises(LiveConfigError):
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
    assert trial_module._OBSERVERS == []
