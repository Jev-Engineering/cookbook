"""LiveBackend and the recorder, with the HTTP layer mocked: no network, no key, no SDK."""

from __future__ import annotations

import base64
import decimal
import io
import json
import subprocess
import sys
import threading
import traceback
import types
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from jev_cookbook import (
    Backend,
    BudgetExceeded,
    Choice,
    ChoiceAnswer,
    DecisionResult,
    FixtureError,
    LiveBackend,
    LiveBackendUnavailable,
    LiveCallError,
    LiveConfigError,
    LiveResponseError,
    Noul,
    NoulAnswer,
    Provenance,
    RecordConflict,
    ReplayBackend,
    Score,
    ScoreAnswer,
    Usage,
    get_backend,
    merge_responses,
    record,
    replay_key,
)
from jev_cookbook import live as live_module
from jev_cookbook.live import _dump, dump_responses

# A stand-in secret assembled at run time so no literal in this file looks like a credential.
SECRET = "-".join(["not", "a", "real", "key", "x" * 12])

STATE = {"document": "I was charged twice. Please fix this ASAP."}
QUESTIONS = {
    "billing": Noul(instructions="This ticket is about billing."),
    "tone": Choice(criteria={"calm": None, "angry": None}, instructions="Tone?"),
    "urgency": Score(criteria=["can wait", "today"], instructions="How urgent?"),
}
MODEL = "jev-1.13.0"
DAY = "2026-10-06"
SYN = Provenance.synthetic()


def api_body(model=MODEL, usage=None, *, noul=0.97, tone=None, urgency=None):
    """What the API sends: answers without provenance, level keys as JSON strings."""
    tone = tone or ChoiceAnswer.from_probabilities({"calm": 0.1, "angry": 0.9}, SYN)
    urgency = urgency or ScoreAnswer.from_probabilities([0.2, 0.8], ["can wait", "today"], SYN)
    answers = {
        "billing": NoulAnswer(noul, SYN).to_dict(),
        "tone": tone.to_dict(),
        "urgency": urgency.to_dict(),
    }
    for a in answers.values():
        del a["provenance"]
    return {
        "model": model,
        "usage": {"input_tokens": 120, "output_tokens": 0} if usage is None else usage,
        "answers": answers,
    }


class Resp:
    """SDK-shaped response: ``model_dump_json`` and a ``request_id`` property."""

    def __init__(self, body, request_id="req-1"):
        self._body = body
        self._rid = request_id

    def model_dump_json(self):
        return json.dumps(self._body)

    @property
    def request_id(self):
        if self._rid is None:
            raise RuntimeError("The response did not include a request ID.")
        return self._rid


class ApiError(Exception):
    def __init__(self, status, msg="boom", retry_after_ms=None):
        super().__init__(msg)
        self.status = status
        self.request_id = f"req-err-{status}"
        if retry_after_ms is not None:
            self.retry_after_ms = retry_after_ms


class FakeClient:
    """Plays a script of outcomes (responses or exceptions) and records every call."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def system_one(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcomes.pop(0) if self.outcomes else Resp(api_body())
        if isinstance(out, BaseException):
            raise out
        return out


def make(*outcomes, **kw):
    kw.setdefault("today", lambda: DAY)
    kw.setdefault("sleep", lambda s: None)
    client = FakeClient(*outcomes)
    return LiveBackend(kw.pop("model", "jev-latest"), client=client, **kw), client


def clock_of(*readings):
    """A clock that returns the given readings in turn: two per HTTP attempt, before and after."""
    it = iter(readings)
    return lambda: next(it)


# -- protocol, provenance, shapes ------------------------------------------------------------


def test_satisfies_backend_protocol_and_mode():
    backend, _ = make()
    assert isinstance(backend, Backend)
    assert backend.mode == "live"


def test_model_is_requested_then_returned():
    backend, client = make(model="jev-latest")
    assert backend.model == "jev-latest"
    result = backend.decide(STATE, QUESTIONS)
    assert client.calls[0]["model"] == "jev-latest"  # the alias is what is sent
    assert backend.model == MODEL == result.model  # the returned ID afterwards
    assert backend.requested_model == "jev-latest"


def test_result_is_recorded_with_returned_model_and_date():
    backend, _ = make()
    result = backend.decide(STATE, QUESTIONS)
    assert result.source == "recorded"
    for a in result.answers.values():
        assert a.provenance == Provenance.recorded(MODEL, DAY)
    assert result.usage == Usage(120, 0)
    assert set(result.to_dict()) == {"model", "usage", "answers"}  # shape unchanged


def test_request_is_built_from_the_question_objects():
    backend, client = make(request_kwargs={"provider": "x"})
    backend.decide(STATE, QUESTIONS)
    call = client.calls[0]
    assert call["state"] == STATE
    assert call["provider"] == "x"
    assert call["questions"] == {
        "billing": {"type": "noul", "instructions": "This ticket is about billing."},
        "tone": {
            "type": "choice",
            "instructions": "Tone?",
            "criteria": {"calm": None, "angry": None},
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent?",
            "criteria": ["can wait", "today"],
        },
    }
    assert list(call["questions"]["tone"]["criteria"]) == ["calm", "angry"]


def test_mapping_response_with_int_level_keys_goes_through_json():
    body = api_body()
    for field in ("probabilities", "legend"):
        body["answers"]["urgency"][field] = {
            int(k): v for k, v in body["answers"]["urgency"][field].items()
        }
    backend, _ = make(body)
    assert backend.decide(STATE, QUESTIONS)["urgency"].legend[1] == "today"


def test_request_id_is_kept_beside_the_result_not_in_it():
    backend, _ = make(Resp(api_body(), "req-42"), Resp(api_body(), None))
    first = backend.decide(STATE, QUESTIONS)
    assert backend.last_request_id == "req-42"
    assert "req-42" not in json.dumps(first.to_dict())
    backend.decide(STATE, QUESTIONS)
    assert backend.request_ids == ("req-42", None)


def test_rounded_two_decimal_response_loads():
    tone = {"type": "choice", "choice": "calm", "probabilities": {"calm": 0.58, "angry": 0.42}}
    tone["confidence"] = 0.17  # true p = 0.5849 gives 0.1698
    body = api_body()
    body["answers"]["tone"] = tone
    backend, _ = make(body)
    assert backend.decide(STATE, QUESTIONS)["tone"].confidence == 0.17


@pytest.mark.parametrize(
    "mutate, field",
    [
        (lambda b: b["answers"]["tone"].update(confidence=0.99), "confidence"),
        (lambda b: b["answers"]["urgency"].update(score=0.1), "score"),
        (lambda b: b["answers"]["billing"].update(noul=1.5), "noul"),
        (
            lambda b: b["answers"]["tone"].update(probabilities={"calm": 0.5, "angry": 0.1}),
            "probabilities",
        ),
    ],
)
def test_invalid_answer_is_surfaced_naming_question_and_field(mutate, field):
    body = api_body()
    mutate(body)
    backend, _ = make(body)
    with pytest.raises(LiveResponseError) as err:
        backend.decide(STATE, QUESTIONS)
    assert field in str(err.value)
    assert "Nothing was loosened" in str(err.value)
    assert err.value.response["model"] == MODEL
    assert backend.requests_made == 1  # the call was made and counted
    assert backend.records == ()  # but nothing counts as a recorded result


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b["answers"].pop("urgency"),
        lambda b: b["answers"].update(extra=b["answers"]["billing"]),
        lambda b: b["answers"].update(billing=b["answers"]["tone"]),
        lambda b: b.update(model=""),
        lambda b: b.pop("answers"),
        lambda b: b["answers"]["tone"].update(type="mystery"),
    ],
)
def test_response_that_does_not_fit_the_questions_is_an_error(mutate):
    body = api_body()
    mutate(body)
    backend, _ = make(body)
    with pytest.raises(LiveResponseError):
        backend.decide(STATE, QUESTIONS)


# -- usage -----------------------------------------------------------------------------------


def test_usage_none_and_ints_are_mapped_and_summed():
    backend, _ = make(
        Resp(api_body(usage={"input_tokens": None, "output_tokens": None})),
        Resp(api_body(usage={"input_tokens": 10, "output_tokens": None})),
        Resp(api_body(usage={"input_tokens": 5, "output_tokens": 0})),
    )
    assert backend.usage_total == Usage(None, None)
    r1 = backend.decide(STATE, QUESTIONS)
    assert r1.usage == Usage(None, None) and backend.usage_total == Usage(None, None)
    backend.decide(STATE, QUESTIONS)
    assert backend.usage_total == Usage(10, None)
    backend.decide(STATE, QUESTIONS)
    assert backend.usage_total == Usage(15, 0)
    ledger = backend.ledger()
    assert ledger["input_tokens"] == 15 and ledger["output_tokens"] == 0
    assert ledger["calls_without_usage"] == 2  # the first two did not report both counts
    assert ledger["successful_calls"] == 3


def test_usage_block_may_be_missing():
    body = api_body()
    del body["usage"]
    backend, _ = make(body)
    assert backend.decide(STATE, QUESTIONS).usage == Usage()


@pytest.mark.parametrize(
    "bad", [{"input_tokens": 1.5}, {"output_tokens": -1}, {"input_tokens": True}]
)
def test_bad_usage_is_an_error_not_a_guess(bad):
    backend, _ = make(api_body(usage=bad))
    with pytest.raises(LiveResponseError, match="usage"):
        backend.decide(STATE, QUESTIONS)


# -- budget and retries ----------------------------------------------------------------------


def test_budget_guard_stops_a_run_before_sending():
    backend, client = make(max_requests=2)
    backend.decide(STATE, QUESTIONS)
    backend.decide(STATE, QUESTIONS)
    assert (backend.requests_made, backend.requests_remaining) == (2, 0)
    with pytest.raises(BudgetExceeded, match="2 of 2"):
        backend.decide(STATE, QUESTIONS)
    assert len(client.calls) == 2  # the third was never sent
    assert backend.requests_made == 2


def test_retries_count_toward_the_budget():
    backend, client = make(ApiError(503), ApiError(503), max_requests=2, max_retries=5)
    with pytest.raises(BudgetExceeded):
        backend.decide(STATE, QUESTIONS)
    assert len(client.calls) == 2 and backend.requests_made == 2


def test_retry_then_success_with_backoff():
    sleeps = []
    backend, client = make(
        ApiError(429, retry_after_ms=2000),
        ConnectionError("down"),
        ApiError(503),
        sleep=sleeps.append,
        max_retries=3,
    )
    backend.decide(STATE, QUESTIONS)
    assert len(client.calls) == 4 and backend.requests_made == 4
    assert sleeps == [2.0, 1.0, 2.0]  # Retry-After, then 0.5 * 2 ** (attempt - 1)
    assert backend.ledger()["failed_attempts"] == 3


def test_timeout_counts_as_spent_and_exhausted_retries_raise():
    backend, client = make(TimeoutError("slow"), TimeoutError("slow"), max_retries=1)
    with pytest.raises(LiveCallError) as err:
        backend.decide(STATE, QUESTIONS)
    assert "counts as spent" in str(err.value)
    assert backend.requests_made == 2 and len(client.calls) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_non_retryable_status_is_not_retried(status):
    backend, client = make(ApiError(status))
    with pytest.raises(LiveCallError) as err:
        backend.decide(STATE, QUESTIONS)
    assert err.value.status == status and err.value.request_id == f"req-err-{status}"
    assert len(client.calls) == 1 and backend.requests_made == 1


def test_unknown_exception_is_wrapped_not_retried():
    backend, client = make(RuntimeError("odd"))
    with pytest.raises(LiveCallError, match="odd"):
        backend.decide(STATE, QUESTIONS)
    assert len(client.calls) == 1


def test_constructor_validation():
    for kw in ({"max_requests": 0}, {"max_requests": True}, {"max_retries": -1}):
        with pytest.raises(ValueError):
            LiveBackend("m", client=FakeClient(), **kw)
    for model in ("", " ", None):
        with pytest.raises(ValueError):
            LiveBackend(model, client=FakeClient())


# -- configuration and the key ---------------------------------------------------------------


@pytest.fixture
def clean_env(monkeypatch):
    for name in (
        "JEV_COOKBOOK_LIVE",
        "TYPESAFE_API_KEY",
        "JEV_COOKBOOK_LIVE_MODEL",
        "JEV_COOKBOOK_LIVE_MAX_REQUESTS",
        "TYPESAFE_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


class FakeSdkClient:
    def __init__(self, *, api_key=None, retry=None, **kw):
        self.api_key = api_key
        self.kw = kw
        self.retry = retry
        self.closed = False
        if api_key.startswith("reject"):
            raise ValueError(f"bad key {api_key}")

    def system_one(self, **kwargs):
        raise ApiError(500, f"server echoed {self.api_key}")

    def close(self):
        self.closed = True


def install_fake_sdk(monkeypatch):
    sdk = types.ModuleType("typesafe_sdk")
    sdk.TypeSafeClient = FakeSdkClient
    sdk.RetryPolicy = lambda **kw: types.SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, "typesafe_sdk", sdk)


def test_missing_opt_in_is_actionable(clean_env):
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    with pytest.raises(LiveConfigError) as err:
        LiveBackend("jev-latest")
    text = str(err.value)
    assert "JEV_COOKBOOK_LIVE=1" in text and SECRET not in text
    assert isinstance(err.value, LiveBackendUnavailable)


def test_missing_key_is_actionable(clean_env):
    clean_env.setenv("JEV_COOKBOOK_LIVE", "1")
    with pytest.raises(LiveConfigError) as err:
        LiveBackend("jev-latest")
    assert "TYPESAFE_API_KEY" in str(err.value) and "JEV_COOKBOOK_LIVE=1" in str(err.value)
    clean_env.setenv("TYPESAFE_API_KEY", "   ")
    with pytest.raises(LiveConfigError, match="TYPESAFE_API_KEY"):
        LiveBackend("jev-latest")


def test_missing_sdk_names_the_extra(clean_env):
    clean_env.setenv("JEV_COOKBOOK_LIVE", "1")
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    clean_env.setitem(sys.modules, "typesafe_sdk", None)  # makes `import typesafe_sdk` fail
    with pytest.raises(LiveConfigError) as err:
        LiveBackend("jev-latest")
    assert "pip install -e '.[live]'" in str(err.value) and SECRET not in str(err.value)


def test_builds_the_sdk_client_with_retries_off_and_never_leaks_the_key(clean_env):
    clean_env.setenv("JEV_COOKBOOK_LIVE", "1")
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    install_fake_sdk(clean_env)
    backend = LiveBackend("jev-latest", sleep=lambda s: None)
    assert backend._client.api_key == SECRET
    assert backend._client.retry.max_retries == 0  # this class owns retries
    for text in (repr(backend), str(backend), repr(backend.ledger()), repr(backend.usage_total)):
        assert SECRET not in text
    # An error from the client that echoes the key reaches the caller scrubbed.
    with pytest.raises(LiveCallError) as err:
        backend.decide(STATE, QUESTIONS)
    assert SECRET not in str(err.value) and "[redacted]" in str(err.value)
    assert err.value.__cause__ is None
    backend.close()
    assert backend._client.closed


def test_sdk_rejecting_the_key_is_scrubbed(clean_env):
    clean_env.setenv("JEV_COOKBOOK_LIVE", "1")
    clean_env.setenv("TYPESAFE_API_KEY", "reject-" + SECRET)
    install_fake_sdk(clean_env)
    with pytest.raises(LiveConfigError) as err:
        LiveBackend("jev-latest")
    assert SECRET not in str(err.value) and "TYPESAFE_API_KEY" in str(err.value)
    assert err.value.__cause__ is None


def test_injected_client_reads_no_environment(clean_env):
    backend = LiveBackend("jev-latest", client=FakeClient())  # no opt-in, no key
    assert backend.mode == "live"
    backend.close()  # an injected client is not closed


def test_get_backend_live_needs_an_explicit_model(clean_env):
    clean_env.setenv("JEV_COOKBOOK_LIVE", "1")
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    install_fake_sdk(clean_env)
    with pytest.raises(LiveConfigError, match="JEV_COOKBOOK_LIVE_MODEL"):
        get_backend(fixtures={})
    clean_env.setenv("JEV_COOKBOOK_LIVE_MODEL", MODEL)
    clean_env.setenv("JEV_COOKBOOK_LIVE_MAX_REQUESTS", "3")
    backend = get_backend(fixtures="ignored-in-live-mode.json")
    assert isinstance(backend, LiveBackend) and backend.mode == "live"
    assert (backend.requested_model, backend.max_requests) == (MODEL, 3)
    clean_env.setenv("JEV_COOKBOOK_LIVE_MAX_REQUESTS", "zero")
    with pytest.raises(LiveConfigError, match="MAX_REQUESTS"):
        get_backend(fixtures={})


def test_importing_and_injecting_works_with_the_sdk_blocked():
    probe = r"""
import importlib.abc, os, sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"typesafe", "typesafe_sdk"}:
            raise ImportError("blocked: " + name)

sys.meta_path.insert(0, Block())
import jev_cookbook
from jev_cookbook import LiveBackend, LiveConfigError

assert not any(m.startswith("typesafe") for m in sys.modules)
LiveBackend("m", client=object())  # injected: needs no SDK
os.environ["JEV_COOKBOOK_LIVE"] = "1"
os.environ["TYPESAFE_API_KEY"] = "-".join(["placeholder", "value"])
try:
    LiveBackend("m")
except LiveConfigError as exc:
    assert "pip install -e '.[live]'" in str(exc)
else:
    raise SystemExit("expected LiveConfigError")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


# -- recorder --------------------------------------------------------------------------------


def two_requests():
    other = {"document": "Where is my refund?"}
    return [(STATE, QUESTIONS), (other, QUESTIONS)]


def test_recorded_fixture_replays_byte_for_byte(tmp_path):
    path = tmp_path / "fixtures" / "responses.json"
    backend, _ = make(Resp(api_body(), "r1"), Resp(api_body(noul=0.12), "r2"))
    report = record(backend, two_requests(), path)
    assert len(report.written) == 2 and report.requests == 2 and report.model == MODEL
    text = path.read_bytes().decode("utf-8")
    assert "\r" not in text and text.endswith("}\n")
    stored = json.loads(text)
    assert list(stored) == sorted(stored)
    replay = ReplayBackend.from_json(path)
    assert (replay.mode, replay.model, replay.recorded_dates) == ("recorded", MODEL, (DAY,))
    for state, questions in two_requests():
        key = replay_key(state, questions)
        replayed = replay.decide(state, questions)
        assert json.dumps(replayed.to_dict()) == json.dumps(stored[key])  # byte for byte
    assert dump_responses(stored).encode("utf-8") == path.read_bytes()
    assert replay.decide(*two_requests()[1])["billing"].noul == 0.12


def test_recorded_responses_equal_the_live_results(tmp_path):
    path = tmp_path / "r.json"
    backend, _ = make()
    live = backend.decide(STATE, QUESTIONS)
    backend2, _ = make()
    record(backend2, [(STATE, QUESTIONS)], path)
    assert ReplayBackend.from_json(path).decide(STATE, QUESTIONS) == live


def test_record_merges_and_skips_existing_keys_without_calling(tmp_path):
    path = tmp_path / "r.json"
    first, _ = make()
    record(first, [two_requests()[0]], path)
    before = path.read_bytes()
    again, c2 = make()
    report = record(again, two_requests(), path)
    assert len(c2.calls) == 1  # only the new key was requested
    assert report.skipped == (replay_key(*two_requests()[0]),)
    assert len(report.written) == 1
    assert set(json.loads(path.read_text("utf-8"))) == {replay_key(*r) for r in two_requests()}
    assert path.read_bytes() != before
    none, c3 = make()
    report = record(none, two_requests(), path)
    assert c3.calls == [] and report.requests == 0 and report.written == ()


def test_overwrite_replaces_only_when_told(tmp_path):
    path = tmp_path / "r.json"
    record(make()[0], [(STATE, QUESTIONS)], path)
    key = replay_key(STATE, QUESTIONS)
    changed, client = make(Resp(api_body(noul=0.5)))
    report = record(changed, [(STATE, QUESTIONS)], path, overwrite=True)
    assert report.written == (key,) and len(client.calls) == 1
    assert json.loads(path.read_text("utf-8"))[key]["answers"]["billing"]["noul"] == 0.5
    same, _ = make(Resp(api_body(noul=0.5)))
    assert record(same, [(STATE, QUESTIONS)], path, overwrite=True).unchanged == (key,)


def test_merge_refuses_a_different_answer_for_an_existing_key(tmp_path):
    path = tmp_path / "r.json"
    backend, _ = make()
    record(backend, [(STATE, QUESTIONS)], path)
    key = replay_key(STATE, QUESTIONS)
    stored = json.loads(path.read_text("utf-8"))
    different = json.loads(json.dumps(stored[key]))
    different["answers"]["billing"]["noul"] = 0.01
    before = path.read_bytes()
    with pytest.raises(RecordConflict, match=key):
        merge_responses(path, {key: different})
    assert path.read_bytes() == before
    assert merge_responses(path, {key: stored[key]}) == ([], [key])  # identical: a no-op
    assert merge_responses(path, {key: different}, overwrite=True) == ([key], [])


def test_mixed_model_or_synthetic_file_is_refused_unchanged(tmp_path):
    path = tmp_path / "r.json"
    record(make()[0], [(STATE, QUESTIONS)], path)
    before = path.read_bytes()
    other_model, _ = make(Resp(api_body(model="jev-9.9.9")))
    with pytest.raises(RecordConflict, match="more than one model"):
        record(other_model, [two_requests()[1]], path)
    assert path.read_bytes() == before
    syn = DecisionResult({"billing": NoulAnswer(0.5, SYN)}, "synthetic").to_dict()
    with pytest.raises(RecordConflict, match="mix"):
        merge_responses(path, {"a" * 64: syn})
    assert path.read_bytes() == before


def test_failure_mid_run_keeps_what_was_already_recorded(tmp_path):
    path = tmp_path / "r.json"
    backend, _ = make(Resp(api_body()), ApiError(400, "bad"))
    with pytest.raises(LiveCallError):
        record(backend, two_requests(), path)
    assert set(json.loads(path.read_text("utf-8"))) == {replay_key(*two_requests()[0])}
    assert ReplayBackend.from_json(path).model == MODEL


def test_budget_stops_the_recorder_and_keeps_earlier_responses(tmp_path):
    path = tmp_path / "r.json"
    backend, client = make(max_requests=1)
    with pytest.raises(BudgetExceeded):
        record(backend, two_requests(), path)
    assert len(client.calls) == 1 and len(json.loads(path.read_text("utf-8"))) == 1


def test_record_surfaces_an_invalid_answer_and_writes_nothing_for_it(tmp_path):
    path = tmp_path / "r.json"
    bad = api_body()
    bad["answers"]["tone"]["confidence"] = 0.99
    backend, _ = make(bad)
    with pytest.raises(LiveResponseError, match="'tone'.*confidence"):
        record(backend, [(STATE, QUESTIONS)], path)
    assert not path.exists()


def test_record_writes_an_optional_request_id_sidecar(tmp_path):
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    backend, _ = make(
        Resp(api_body(usage={"input_tokens": 7, "output_tokens": None}), "req-9"),
        clock=clock_of(1.0, 1.25),
    )
    report = record(backend, [(STATE, QUESTIONS)], path, ledger_path=ledger)
    key = replay_key(STATE, QUESTIONS)
    assert report.ledger_path == ledger
    assert json.loads(ledger.read_text("utf-8")) == {
        key: {
            "status": "recorded",
            "request_id": "req-9",
            "model": MODEL,
            "date": DAY,
            "input_tokens": 7,
            "output_tokens": None,
            "latency_seconds": 0.25,
            "experimental_headers": {},
            "attempts": 1,
            "retried": [],
        }
    }
    assert "req-9" not in path.read_text("utf-8")  # the stored-response shape is untouched
    plain, _ = make()
    assert record(plain, [(STATE, QUESTIONS)], tmp_path / "other.json").ledger_path is None


def test_recorder_output_never_contains_the_key(tmp_path, clean_env):
    clean_env.setenv("JEV_COOKBOOK_LIVE", "1")
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    backend, _ = make()
    record(backend, [(STATE, QUESTIONS)], path, ledger_path=ledger)
    for p in (path, ledger):
        assert SECRET not in p.read_text("utf-8")
    assert not list(tmp_path.glob(".responses-*"))  # no temp files left behind


def test_duplicate_requests_in_one_run_are_sent_once(tmp_path):
    backend, client = make()
    report = record(backend, [(STATE, QUESTIONS), (STATE, QUESTIONS)], tmp_path / "r.json")
    assert len(client.calls) == 1 and len(report.written) == 1


# -- fix round 1: key scrubbing, request kwargs, ledger after a partial run -----------------

PADDED = ["  " + SECRET + " \r\n", SECRET + "\r", SECRET]


def everything_said_about(exc, *extra):
    """Every string a caller could print: str, repr, args and the formatted chain."""
    seen, texts, e = set(), list(extra), exc
    stack = [exc]
    while stack:
        e = stack.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        texts += [str(e), repr(e), repr(e.args)]
        stack += [e.__cause__, e.__context__]
    texts.append("".join(traceback.format_exception(exc)))
    return "\n".join(texts), seen


@pytest.mark.parametrize("raw", PADDED)
def test_key_variants_never_reach_messages_tracebacks_or_the_ledger(clean_env, raw):
    clean_env.setenv("JEV_COOKBOOK_LIVE", "1")
    clean_env.setenv("TYPESAFE_API_KEY", raw)
    install_fake_sdk(clean_env)
    backend = LiveBackend("jev-latest", sleep=lambda s: None, max_retries=0)
    with pytest.raises(LiveCallError) as err:
        backend.decide(STATE, QUESTIONS)  # the fake SDK echoes the trimmed key it was given
    text, chain = everything_said_about(
        err.value, repr(backend), repr(backend.ledger()), repr(backend.records)
    )
    assert SECRET not in text and raw not in text and "[redacted]" in text
    assert err.value.__cause__ is None and err.value.__context__ is None
    assert len(chain) == 1  # the SDK exception is nowhere on the chain


def test_base_url_other_than_the_official_host_is_refused(clean_env):
    clean_env.setenv("JEV_COOKBOOK_LIVE", "1")
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    install_fake_sdk(clean_env)
    clean_env.setenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai.evil.example")
    with pytest.raises(LiveConfigError, match="TYPESAFE_BASE_URL") as err:
        LiveBackend("jev-latest")
    assert SECRET not in str(err.value)
    for ok in ("https://api.typesafe.ai", "https://API.typesafe.ai/", "  "):
        clean_env.setenv("TYPESAFE_BASE_URL", ok)
        backend = LiveBackend("jev-latest")
        # the host is also passed explicitly, so the SDK never consults the variable
        assert backend._client.kw["base_url"] == "https://api.typesafe.ai"


@pytest.mark.parametrize(
    "name",
    ["retry", "extra_body", "extra_headers", "state", "questions", "model", "response_model"],
)
def test_request_kwargs_that_change_what_is_sent_are_rejected(name):
    with pytest.raises(ValueError, match=name):
        LiveBackend("m", client=FakeClient(), request_kwargs={name: object()})


def test_allowed_request_kwargs_are_forwarded():
    backend, client = make(request_kwargs={"provider": "openai", "timeout": 5})
    backend.decide(STATE, QUESTIONS)
    assert client.calls[0]["provider"] == "openai" and client.calls[0]["timeout"] == 5
    assert "retry" not in client.calls[0]  # a client without a retry parameter gets none


class ValidationError(Exception):
    """Shaped like typesafe_sdk's TypeSafeAPIResponseValidationError (duck typing)."""

    def __init__(self, body, field_path="answers"):
        super().__init__(200, body, field_path)
        self.status, self.body, self.field_path = 200, body, field_path


def test_a_200_the_sdk_rejects_is_a_response_error_with_the_scrubbed_body(clean_env):
    clean_env.setenv("TYPESAFE_API_KEY", " " + SECRET + "\r")
    body = {"model": MODEL, "echo": f"saw {SECRET}", SECRET: 1, "rows": [SECRET]}
    backend, _ = make(ValidationError(body))
    with pytest.raises(LiveResponseError, match="answers") as err:
        backend.decide(STATE, QUESTIONS)
    assert err.value.response == {
        "model": MODEL,
        "echo": "saw [redacted]",
        "[redacted]": 1,
        "rows": ["[redacted]"],
    }
    assert not isinstance(err.value, LiveCallError)
    assert SECRET not in everything_said_about(err.value)[0]
    assert backend.requests_made == 1 and backend.ledger()["failed_attempts"] == 1


def test_a_200_with_a_text_body_has_no_parsed_response():
    backend, _ = make(ValidationError("<html>nope</html>", "$"))
    with pytest.raises(LiveResponseError, match="nope") as err:
        backend.decide(STATE, QUESTIONS)
    assert err.value.response is None


def test_failure_on_the_second_call_leaves_a_ledger_with_the_first_request_id(tmp_path):
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    backend, _ = make(
        Resp(api_body(), "req-paid"), ApiError(400, "bad"), clock=clock_of(0.0, 0.5, 1.0, 1.125)
    )
    with pytest.raises(LiveCallError):
        record(backend, two_requests(), path, ledger_path=ledger)
    first = replay_key(*two_requests()[0])
    assert set(json.loads(path.read_text("utf-8"))) == {first}
    side = json.loads(ledger.read_text("utf-8"))
    second = replay_key(*two_requests()[1])
    assert set(side) == {first, second + "!failed-1"}
    assert side[first]["request_id"] == "req-paid" and side[first]["status"] == "recorded"
    assert side[second + "!failed-1"] == {
        "status": "error",
        "error_type": "ApiError",
        "http_status": 400,
        "request_id": "req-err-400",
        "model": "jev-latest",
        "date": DAY,
        "latency_seconds": 0.125,
        "experimental_headers": {},
        "attempts": 1,
        "retried": [],
    }
    assert backend.ledger()["request_ids"] == ["req-paid"]
    assert not list(tmp_path.glob(".responses-*"))


def test_budget_exhaustion_leaves_the_ledger_consistent(tmp_path):
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    backend, _ = make(Resp(api_body(), "req-1"), max_requests=1)
    with pytest.raises(BudgetExceeded):
        record(backend, two_requests(), path, ledger_path=ledger)
    side = json.loads(ledger.read_text("utf-8"))
    second = replay_key(*two_requests()[1])
    assert set(side) == set(json.loads(path.read_text("utf-8"))) | {second + "!failed-1"}
    stopped = side[second + "!failed-1"]
    assert stopped["status"] == "budget_stopped" and stopped["attempts"] == 0
    assert stopped["request_id"] is None


def test_ledger_entry_is_kept_even_when_the_merge_fails(tmp_path):
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    backend, _ = make(Resp(api_body("jev-1.13.0"), "r1"), Resp(api_body("jev-1.14.0"), "r2"))
    with pytest.raises(RecordConflict):
        record(backend, two_requests(), path, ledger_path=ledger)
    assert {v["request_id"] for v in json.loads(ledger.read_text("utf-8")).values()} == {"r1", "r2"}


def test_a_paid_response_from_a_moved_alias_is_kept_in_a_side_file(tmp_path):
    path = tmp_path / "responses.json"
    backend, _ = make(Resp(api_body("jev-1.13.0"), "r1"), Resp(api_body("jev-1.14.0"), "r2"))
    with pytest.raises(RecordConflict, match="more than one model|kept in") as err:
        record(backend, two_requests(), path)
    second = replay_key(*two_requests()[1])
    side = tmp_path / "responses.drift-jev-1.14.0.json"
    assert err.value.saved_to == side and err.value.result.model == "jev-1.14.0"
    assert set(json.loads(side.read_text("utf-8"))) == {second}
    assert ReplayBackend.from_json(side).model == "jev-1.14.0"
    assert ReplayBackend.from_json(path).model == "jev-1.13.0"  # the main file is untouched
    assert set(json.loads(path.read_text("utf-8"))) == {replay_key(*two_requests()[0])}
    assert not (tmp_path / "responses-jev-1.14.0.json").exists()  # not a fixture-shaped name
    assert "drift" in str(err.value)


# -- fix round 2: every paid call has a ledger line; the key never reaches a fixture ----------


def sidecar_after(tmp_path, backend, requests=None):
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    with pytest.raises(Exception) as err:
        record(backend, requests or [(STATE, QUESTIONS)], path, ledger_path=ledger)
    return err.value, json.loads(ledger.read_text("utf-8")), path


def test_validation_failure_puts_the_request_id_on_the_error_and_in_the_sidecar(tmp_path):
    bad = api_body()
    bad["answers"]["tone"]["confidence"] = 0.99
    backend, _ = make(Resp(bad, "req-bad"))
    exc, side, path = sidecar_after(tmp_path, backend)
    assert isinstance(exc, LiveResponseError) and exc.request_id == "req-bad"
    line = side[replay_key(STATE, QUESTIONS) + "!failed-1"]
    assert line["status"] == "invalid_response" and line["request_id"] == "req-bad"
    assert line["error_type"] == "LiveResponseError" and line["attempts"] == 1
    assert not path.exists()


def test_validation_failure_after_a_success_keeps_both_ledger_lines(tmp_path):
    bad = api_body()
    bad["answers"]["tone"]["confidence"] = 0.99
    backend, _ = make(Resp(api_body(), "req-1"), Resp(bad, "req-2"))
    exc, side, path = sidecar_after(tmp_path, backend, two_requests())
    assert exc.request_id == "req-2"
    assert {v["request_id"] for v in side.values()} == {"req-1", "req-2"}
    assert len(side) == 2 and len(json.loads(path.read_text("utf-8"))) == 1


def test_sdk_style_validation_error_carries_its_request_id(tmp_path):
    err = ValidationError({"model": MODEL}, "usage")
    err.request_id = "req-v"
    backend, _ = make(err)
    exc, side, _ = sidecar_after(tmp_path, backend)
    assert exc.request_id == "req-v"
    assert list(side.values())[0]["request_id"] == "req-v"


def test_http_error_is_in_the_sidecar_with_its_status_and_request_id(tmp_path):
    backend, _ = make(ApiError(429, "slow"), max_retries=0)
    exc, side, _ = sidecar_after(tmp_path, backend)
    assert isinstance(exc, LiveCallError) and exc.request_id == "req-err-429"
    line = side[replay_key(STATE, QUESTIONS) + "!failed-1"]
    assert (line["status"], line["http_status"]) == ("error", 429)
    assert line["request_id"] == "req-err-429"


def test_a_retried_call_is_one_ledger_line_counting_its_attempts(tmp_path):
    backend, _ = make(ApiError(500), ApiError(500), ApiError(500), max_retries=2)
    _, side, _ = sidecar_after(tmp_path, backend)
    assert list(side.values())[0]["attempts"] == 3 == backend.requests_made


def test_timeout_is_in_the_sidecar_without_a_request_id(tmp_path):
    backend, _ = make(TimeoutError("slow"), max_retries=0)
    exc, side, _ = sidecar_after(tmp_path, backend)
    assert isinstance(exc, LiveCallError) and exc.request_id is None
    line = side[replay_key(STATE, QUESTIONS) + "!failed-1"]
    assert line["status"] == "timeout" and line["request_id"] is None
    assert line["http_status"] is None and line["attempts"] == 1


def test_budget_stop_is_in_the_sidecar(tmp_path):
    backend, _ = make(max_requests=1)
    backend.decide(*two_requests()[0])
    exc, side, _ = sidecar_after(tmp_path, backend, two_requests()[1:])
    assert isinstance(exc, BudgetExceeded)
    assert list(side.values())[0]["status"] == "budget_stopped"


def test_two_failures_for_one_key_do_not_overwrite_each_other(tmp_path):
    ledger = tmp_path / "ledger.json"
    for _ in range(2):
        backend, _ = make(ApiError(400), max_retries=0)
        with pytest.raises(LiveCallError):
            record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=ledger)
    key = replay_key(STATE, QUESTIONS)
    assert set(json.loads(ledger.read_text("utf-8"))) == {key + "!failed-1", key + "!failed-2"}


def test_a_failed_call_needs_no_ledger_path_and_the_error_still_propagates(tmp_path):
    backend, _ = make(ApiError(400), max_retries=0)
    with pytest.raises(LiveCallError):
        record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("where", ["fixtures", "recipes/01/fixtures", "fixtures/sub", "Fixtures"])
def test_a_ledger_inside_a_fixtures_directory_is_refused_before_any_call(tmp_path, where):
    backend, client = make()
    with pytest.raises(ValueError, match="fixtures/"):
        record(
            backend,
            [(STATE, QUESTIONS)],
            tmp_path / "r.json",
            ledger_path=tmp_path / where / "ledger.json",
        )
    assert client.calls == [] and backend.requests_made == 0
    assert not (tmp_path / where).exists()


def test_a_ledger_beside_but_not_inside_fixtures_is_accepted(tmp_path):
    backend, _ = make()
    report = record(
        backend,
        [(STATE, QUESTIONS)],
        tmp_path / "fixtures" / "responses.json",
        ledger_path=tmp_path / "ledger.json",
    )
    assert report.ledger_path == tmp_path / "ledger.json"


def test_a_200_that_echoes_the_key_is_refused_and_nothing_is_written(tmp_path, clean_env):
    clean_env.setenv("TYPESAFE_API_KEY", " " + SECRET + "\r")
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    backend, _ = make(Resp(api_body(model=f"jev-{SECRET}"), "req-echo"))
    with pytest.raises(LiveResponseError) as err:
        record(backend, [(STATE, QUESTIONS)], path, ledger_path=ledger)
    assert SECRET not in everything_said_about(err.value, repr(backend), repr(backend.ledger()))[0]
    assert err.value.request_id == "req-echo"
    assert not path.exists() and backend.records == ()
    assert backend.model == "jev-latest"  # the echoed string never became the model
    assert SECRET not in ledger.read_text("utf-8")
    assert list(json.loads(ledger.read_text("utf-8")).values())[0]["status"] == "invalid_response"


def test_a_response_with_the_key_is_counted_as_a_failed_attempt(clean_env):
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    backend, _ = make(Resp(api_body(model=SECRET), "r"))
    with pytest.raises(LiveResponseError, match="API key"):
        backend.decide(STATE, QUESTIONS)
    assert backend.ledger()["failed_attempts"] == 1


def test_a_clean_response_is_unaffected_by_the_key_scan(clean_env):
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    backend, _ = make(Resp(api_body(), "r"))
    assert backend.decide(STATE, QUESTIONS).model == MODEL


# -- fix round 3: retried attempts are on disk; history survives; the sidecar is its own file ---


def doc(n):
    return [({"document": f"ticket {n}"}, QUESTIONS)]


def test_sidecar_attempts_add_up_to_requests_made_and_keep_retried_request_ids(tmp_path):
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    backend, _ = make(
        Resp(api_body(), "req-a"),  # A: one attempt
        TimeoutError("slow"),  # B: timeout, 500, then a 200
        ApiError(500),
        Resp(api_body(), "req-b"),
        ApiError(400),  # C: fails at once
        ApiError(503),  # D: retried until the budget stops it
        ApiError(503),
        max_requests=7,
        max_retries=2,
        # Seven attempts, two readings each: A 0.5 s; B 1.0 s (timeout), 2.0 s (500), 0.25 s (200);
        # C 0.75 s; D 0.125 s and 0.375 s.
        clock=clock_of(
            0.0, 0.5, 10.0, 11.0, 20.0, 22.0, 30.0, 30.25, 40.0, 40.75, 50.0, 50.125, 60.0, 60.375
        ),
    )
    record(backend, doc(1), path, ledger_path=ledger)
    record(backend, doc(2), path, ledger_path=ledger)
    with pytest.raises(LiveCallError):
        record(backend, doc(3), path, ledger_path=ledger)
    with pytest.raises(BudgetExceeded):
        record(backend, doc(4), path, ledger_path=ledger)
    side = json.loads(ledger.read_text("utf-8"))
    keys = [replay_key(*doc(n)[0]) for n in (1, 2, 3, 4)]
    assert sorted(side) == sorted([keys[0], keys[1], keys[2] + "!failed-1", keys[3] + "!failed-1"])
    assert sum(v["attempts"] for v in side.values()) == backend.ledger()["requests_made"] == 7
    assert [side[k]["attempts"] for k in (keys[0], keys[1])] == [1, 3]
    assert side[keys[1]]["request_id"] == "req-b"
    assert side[keys[1]]["retried"] == [
        {
            "error_type": "TimeoutError",
            "http_status": None,
            "request_id": None,
            "latency_seconds": 1.0,
            "experimental_headers": {},
        },
        {
            "error_type": "ApiError",
            "http_status": 500,
            "request_id": "req-err-500",
            "latency_seconds": 2.0,
            "experimental_headers": {},
        },
    ]
    assert side[keys[0]]["retried"] == [] and side[keys[2] + "!failed-1"]["retried"] == []
    stopped = side[keys[3] + "!failed-1"]
    assert stopped["status"] == "budget_stopped" and stopped["attempts"] == 2
    assert [r["request_id"] for r in stopped["retried"]] == ["req-err-503", "req-err-503"]
    assert side[keys[0]]["latency_seconds"] == 0.5 and side[keys[1]]["latency_seconds"] == 0.25
    assert side[keys[2] + "!failed-1"]["latency_seconds"] == 0.75
    # The budget stopped D before a third attempt was sent, so no attempt ended the call.
    assert stopped["latency_seconds"] is None
    assert [r["latency_seconds"] for r in stopped["retried"]] == [0.125, 0.375]
    assert "req-err-500" in ledger.read_text("utf-8")


def test_a_failed_call_after_retries_lists_them_on_the_failed_line(tmp_path):
    backend, _ = make(
        ApiError(502), ApiError(400), max_retries=2, clock=clock_of(0.0, 0.5, 1.0, 1.25)
    )
    _, side, _ = sidecar_after(tmp_path, backend)
    line = list(side.values())[0]
    assert line["attempts"] == 2 and line["http_status"] == 400
    assert line["retried"] == [
        {
            "error_type": "ApiError",
            "http_status": 502,
            "request_id": "req-err-502",
            "latency_seconds": 0.5,
            "experimental_headers": {},
        }
    ]
    assert line["latency_seconds"] == 0.25


def test_retried_entries_are_scrubbed(tmp_path, clean_env):
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    err = ApiError(500)
    err.request_id = f"id-{SECRET}"
    backend, _ = make(err, Resp(api_body(), "r"), max_retries=1)
    record(backend, doc(1), tmp_path / "r.json", ledger_path=tmp_path / "l.json")
    text = (tmp_path / "l.json").read_text("utf-8")
    assert SECRET not in text and "[redacted]" in text


def test_overwrite_keeps_the_earlier_sidecar_entry_as_history(tmp_path):
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    backend, _ = make(
        Resp(api_body(), "req-old"), Resp(api_body(), "req-mid"), Resp(api_body(), "req-new")
    )
    for _ in range(3):
        record(backend, doc(1), path, ledger_path=ledger, overwrite=True)
    line = json.loads(ledger.read_text("utf-8"))[replay_key(*doc(1)[0])]
    assert line["request_id"] == "req-new"
    assert [h["request_id"] for h in line["superseded"]] == ["req-old", "req-mid"]
    assert all("superseded" not in h for h in line["superseded"])
    assert (
        "superseded"
        not in json.loads(ledger.read_text("utf-8"))[replay_key(*doc(1)[0])]["superseded"][0]
    )


def test_a_first_recording_has_no_history_field(tmp_path):
    backend, _ = make()
    record(backend, doc(1), tmp_path / "r.json", ledger_path=tmp_path / "l.json")
    line = list(json.loads((tmp_path / "l.json").read_text("utf-8")).values())[0]
    assert "superseded" not in line


def test_the_ledger_may_not_be_the_responses_file(tmp_path):
    backend, client = make()
    same = tmp_path / "r.json"
    with pytest.raises(ValueError, match="same file"):
        record(backend, doc(1), same, ledger_path=same)
    with pytest.raises(ValueError, match="same file"):
        record(backend, doc(1), same, ledger_path=tmp_path / "sub" / ".." / "r.json")
    assert client.calls == [] and not same.exists()


def test_a_hard_link_to_the_responses_file_is_refused(tmp_path):
    import os

    backend, client = make()
    same, link = tmp_path / "r.json", tmp_path / "link.json"
    same.write_text("{}" + chr(10), encoding="utf-8")
    try:
        os.link(same, link)
    except OSError:
        pytest.skip("hard links are not available here")
    with pytest.raises(ValueError, match="same file"):
        record(backend, doc(1), same, ledger_path=link)
    assert client.calls == []


def test_dump_responses_is_public_and_the_private_name_is_the_same_object():
    """#209: recipes get a public, documented name. ``_dump`` stays only as a transitional alias;
    it must be the very same function while it exists, so the two cannot drift."""
    import jev_cookbook
    import jev_cookbook.live as live

    assert jev_cookbook.dump_responses is dump_responses is live._dump is _dump
    assert "dump_responses" in jev_cookbook.__all__ and "dump_responses" in live.__all__
    assert dump_responses.__doc__ and "responses.json" in dump_responses.__doc__


def test_dump_responses_text_is_exactly_the_stored_form():
    """Top-level keys sorted, nested order kept, 2-space indent, UTF-8 not escaped, one final LF,
    and the input mapping is not mutated. A sort_keys=True writer would fail the nested-order
    assertion; an ensure_ascii writer would fail the UTF-8 one."""
    data = {"b": {"z": 1, "a": "caf\u00e9"}, "a": {"y": 2}}
    before = json.dumps(data)
    text = dump_responses(data)
    expected = (
        '{\n  "a": {\n    "y": 2\n  },\n  "b": {\n    "z": 1,\n    "a": "caf\u00e9"\n  }\n}\n'
    )
    assert text == expected
    assert json.dumps(data) == before
    assert "\r" not in text and not text.endswith("\n\n")
    assert json.loads(text) == data


def test_a_text_only_live_ledger_summary_has_exactly_its_original_fields():
    # Image counts (#313) appear only for a request that carried images; a text-only summary is
    # key for key what it was before they existed.
    backend, _ = make(Resp(api_body()))
    backend.decide(STATE, QUESTIONS)
    assert list(backend.ledger()) == [
        "requested_model",
        "model",
        "max_requests",
        "requests_made",
        "successful_calls",
        "failed_attempts",
        "input_tokens",
        "output_tokens",
        "calls_without_usage",
        "request_ids",
    ]
    assert backend.records[0].images == backend.records[0].distinct_images == 0


# -- latency capture: per attempt, around the client call, in the ledger only ----------------


def test_latency_window_is_the_client_call_and_nothing_around_it(monkeypatch):
    events = []
    readings = iter([10.0, 10.25])

    def clock():
        events.append(f"clock(requests_made={backend.requests_made})")
        return next(readings)

    class TimedClient:
        def system_one(self, **kwargs):
            events.append(f"client(requests_made={backend.requests_made})")
            return Resp(api_body())

    real_parse = live_module._parse_response

    def parse(*args, **kwargs):
        events.append("parse")
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(live_module, "_parse_response", parse)
    backend = LiveBackend(
        "jev-latest",
        client=TimedClient(),
        clock=clock,
        today=lambda: DAY,
        sleep=lambda seconds: events.append("sleep"),
    )
    backend.decide(STATE, QUESTIONS)
    # The attempt is already counted when the first reading is taken, and the second reading
    # comes before the response is validated.
    assert events == [
        "clock(requests_made=1)",
        "client(requests_made=1)",
        "clock(requests_made=1)",
        "parse",
    ]
    assert backend.records[0].latency_seconds == 0.25
    assert backend.last_latency_seconds == 0.25


def test_the_latency_window_starts_after_the_request_is_built(monkeypatch):
    events = []
    readings = iter([10.0, 10.25])
    real_plain_json = live_module.plain_json

    def plain_json(*args, **kwargs):
        events.append("build")
        return real_plain_json(*args, **kwargs)

    def clock():
        events.append("clock")
        return next(readings)

    class TimedClient:
        def system_one(self, **kwargs):
            events.append("client")
            return Resp(api_body())

    monkeypatch.setattr(live_module, "plain_json", plain_json)
    backend = LiveBackend("jev-latest", client=TimedClient(), clock=clock, today=lambda: DAY)
    backend.decide(STATE, QUESTIONS)
    # Serializing the state happens before the first reading, so it is not in latency_seconds.
    first_clock = events.index("clock")
    assert "build" in events[:first_clock]
    assert events[first_clock:] == ["clock", "client", "clock"]


def test_a_keyword_given_twice_to_the_client_call_is_still_an_error():
    backend, client = make(Resp(api_body()))
    backend._call_extra = {"model": "jev-other"}  # collides with the model keyword
    # As before latency capture: the duplicate is refused (and reported as a failed call), never
    # resolved by letting one value replace the other.
    with pytest.raises(live_module.LiveCallError, match="multiple values for keyword argument"):
        backend.decide(STATE, QUESTIONS)
    assert client.calls == []


@pytest.mark.parametrize("part", ["instructions", "criteria"])
@pytest.mark.parametrize("shape", ["deep", "cyclic"])
def test_mutated_deep_or_cyclic_questions_fail_before_copying_or_spending(part, shape):
    question = Noul(instructions={"rule": "shallow"}, criteria={"true": "shallow"})
    if shape == "deep":
        nested = "leaf"
        for _ in range(5000):
            nested = [nested]
    else:
        nested = []
        nested.append(nested)
    if part == "instructions":
        question.instructions["rule"] = nested
    else:
        question.criteria["true"] = nested
    backend, client = make()
    with pytest.raises(ValueError, match="nested deeper than 64 levels") as error:
        backend.decide("state", {"q": question})
    assert "question 'q'" in str(error.value)
    assert client.calls == [] and backend.requests_made == 0
    assert backend.ledger()["failed_attempts"] == 0 and backend.records == ()
    assert backend.last_retried == () and backend.last_latency_seconds is None


def test_retries_normalize_once_and_isolate_mutable_payloads_options_and_headers(monkeypatch):
    snapshots, builds = [], []
    state = {"document": {"parts": ["original"]}}
    questions = {**deepcopy(QUESTIONS), "billing": Noul(instructions={"rule": ["billing"]})}
    options = {"timeout": {"connect": 5.0}, "provider": "offline-provider"}
    original_state, original_questions = deepcopy(state), deepcopy(questions)
    real_plain = live_module.plain_json

    def plain(value, *args, **kwargs):
        builds.append(deepcopy(value))
        return real_plain(value, *args, **kwargs)

    monkeypatch.setattr(live_module, "plain_json", plain)

    class MutatingClient:
        def system_one(self, **kwargs):
            snapshots.append(deepcopy(kwargs))
            kwargs["state"]["document"]["parts"].append("transport")
            kwargs["questions"]["billing"]["instructions"]["rule"].append("transport")
            kwargs["timeout"]["connect"] = 99.0
            kwargs["extra_headers"].clear()
            kwargs["extra_headers"]["Authorization"] = "offline-placeholder"
            if len(snapshots) == 1:
                assert state == original_state and questions == original_questions
                # Simulate caller edits while the first attempt is in flight.
                state["document"]["parts"].append("caller")
                questions["billing"].instructions["rule"].append("caller")
                questions["tone"].criteria["caller-option"] = None
                options["timeout"]["connect"] = 77.0
                raise ApiError(503)
            return Resp(api_body())

    backend = LiveBackend(
        "jev-latest",
        client=MutatingClient(),
        request_kwargs=options,
        long_context=True,
        today=lambda: DAY,
        sleep=lambda _: None,
        clock=clock_of(0.0, 0.25, 1.0, 1.5),
    )
    options["timeout"]["connect"] = 6.0  # constructor keeps its own options snapshot
    key = replay_key(state, questions)
    result = backend.decide(state, questions)
    assert result.model == MODEL
    assert snapshots[0] == snapshots[1]
    assert snapshots[1]["state"] == original_state
    assert snapshots[1]["questions"]["billing"]["instructions"] == {"rule": ["billing"]}
    assert snapshots[1]["timeout"] == {"connect": 5.0}
    assert snapshots[1]["extra_headers"] == {"TypeSafe-Danger-Zone-Long-Context": "true"}
    assert builds == [original_state]
    assert state == {"document": {"parts": ["original", "caller"]}}
    assert questions["billing"].instructions == {"rule": ["billing", "caller"]}
    assert backend.records[0].replay_key == key
    assert backend.requests_made == 2 and backend.last_latency_seconds == 0.5
    assert backend.last_retried[0]["latency_seconds"] == 0.25
    assert backend.last_retried[0]["experimental_headers"] == snapshots[1]["extra_headers"]


def test_each_attempt_is_timed_and_the_backoff_sleep_is_outside_every_window():
    events = []
    readings = iter([0.0, 0.5, 1.0, 3.0])

    def clock():
        events.append("clock")
        return next(readings)

    client = FakeClient(ApiError(503), Resp(api_body()))
    original = client.system_one

    def logged(**kwargs):
        events.append("client")
        return original(**kwargs)

    client.system_one = logged
    backend = LiveBackend(
        "jev-latest",
        client=client,
        clock=clock,
        today=lambda: DAY,
        sleep=lambda seconds: events.append(f"sleep({seconds})"),
    )
    backend.decide(STATE, QUESTIONS)
    assert events == ["clock", "client", "clock", "sleep(0.5)", "clock", "client", "clock"]
    assert [r["latency_seconds"] for r in backend.last_retried] == [0.5]
    assert backend.records[0].latency_seconds == 2.0
    assert backend.last_latency_seconds == 2.0


def _raising_clock():
    raise RuntimeError("the clock is broken")


@pytest.mark.parametrize(
    "make_clock, expected",
    [
        (lambda: clock_of(1.0, 3.5), 2.5),
        (lambda: clock_of(5.0, 7.0), 2.0),
        (lambda: clock_of(5, 7), None),
        (lambda: clock_of(0, 250_000_000), None),  # perf_counter_ns-style readings
        (lambda: clock_of(1.0, 2), None),
        (lambda: clock_of(False, True), None),
        (lambda: clock_of(decimal.Decimal("1.0"), decimal.Decimal("1.25")), None),
        (lambda: clock_of(2.0, 2.0), 0.0),
        (lambda: clock_of(0.1, 0.3), 0.2),  # 0.3 - 0.1 is 0.19999999999999998 before rounding
        (lambda: clock_of(5.0, 4.0), None),
        (lambda: clock_of(1.0, float("nan")), None),
        (lambda: clock_of(1.0, float("inf")), None),
        (lambda: clock_of(None, 1.0), None),
        (lambda: clock_of(1.0, "x"), None),
        (lambda: _raising_clock, None),
        # inf - inf on Decimal raises decimal.InvalidOperation, an ArithmeticError of its own
        (lambda: clock_of(decimal.Decimal("Infinity"), decimal.Decimal("Infinity")), None),
    ],
)
def test_latency_is_none_unless_the_clock_gives_a_finite_non_negative_difference(
    make_clock, expected
):
    backend, _ = make(Resp(api_body()), clock=make_clock())
    backend.decide(STATE, QUESTIONS)
    # A clock that cannot measure never loses the paid response; the latency is just missing.
    assert len(backend.records) == 1 and backend.requests_made == 1
    assert backend.records[0].latency_seconds == expected
    assert backend.last_latency_seconds == expected


def test_the_clock_must_be_callable():
    with pytest.raises(TypeError, match="callable"):
        LiveBackend("jev-latest", client=FakeClient(), clock=5)


@pytest.mark.parametrize("readings", [(0, 250_000_000), (1.0, 2), (float("inf"), 1.0)])
def test_invalid_clock_readings_preserve_recorded_responses_without_claiming_timing(
    tmp_path, readings
):
    backend, _ = make(Resp(api_body()), clock=clock_of(*readings))
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    report = record(backend, [(STATE, QUESTIONS)], path, ledger_path=ledger)
    key = replay_key(STATE, QUESTIONS)
    result = ReplayBackend.from_json(path).decide(STATE, QUESTIONS)
    assert report.written == (key,)
    assert result.model == MODEL and result["billing"].noul == 0.97
    assert result.usage == Usage(120, 0)
    assert all(a.provenance == Provenance.recorded(MODEL, DAY) for a in result.answers.values())
    assert backend.requests_made == 1 and len(backend.records) == 1
    assert backend.last_latency_seconds is None
    assert backend.records[0].latency_seconds is None
    assert json.loads(ledger.read_text())[key]["latency_seconds"] is None


def test_a_call_record_built_without_a_latency_has_none():
    assert live_module.CallRecord("k", "m", None, Usage(), DAY).latency_seconds is None


def test_the_ledger_line_holds_the_latency_and_the_responses_file_and_keys_do_not(tmp_path):
    for name, readings in (("fast", (0.0, 0.25)), ("slow", (100.0, 107.5))):
        backend, _ = make(Resp(api_body(), "req-1"), clock=clock_of(*readings))
        record(
            backend,
            [(STATE, QUESTIONS)],
            tmp_path / name / "r.json",
            ledger_path=tmp_path / f"{name}-ledger.json",
        )
    fast = (tmp_path / "fast" / "r.json").read_text("utf-8")
    slow = (tmp_path / "slow" / "r.json").read_text("utf-8")
    assert fast == slow and "latency" not in fast
    key = replay_key(STATE, QUESTIONS)
    assert set(json.loads(fast)) == {key}
    ledger = {
        n: json.loads((tmp_path / f"{n}-ledger.json").read_text("utf-8")) for n in ("fast", "slow")
    }
    assert ledger["fast"][key]["latency_seconds"] == 0.25
    assert ledger["slow"][key]["latency_seconds"] == 7.5


def test_a_failed_line_has_the_latency_of_the_attempt_that_ended_the_call(tmp_path):
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    backend, _ = make(
        ApiError(400),
        Resp({"model": MODEL, "answers": {}}),
        clock=clock_of(0.0, 0.75, 10.0, 10.5),
    )
    with pytest.raises(LiveCallError):
        record(backend, doc(1), path, ledger_path=ledger)
    with pytest.raises(LiveResponseError):
        record(backend, doc(2), path, ledger_path=ledger)
    side = json.loads(ledger.read_text("utf-8"))
    keys = [replay_key(*doc(n)[0]) for n in (1, 2)]
    assert side[keys[0] + "!failed-1"]["latency_seconds"] == 0.75
    assert side[keys[1] + "!failed-1"]["latency_seconds"] == 0.5
    assert backend.last_latency_seconds == 0.5


def test_a_call_that_sends_nothing_has_no_latency_not_the_previous_calls():
    backend, _ = make(Resp(api_body()), clock=clock_of(0.0, 0.25), max_requests=1)
    backend.decide(STATE, QUESTIONS)
    assert backend.last_latency_seconds == 0.25
    with pytest.raises(ValueError):
        backend.decide(STATE, {})
    assert backend.last_latency_seconds is None
    with pytest.raises(BudgetExceeded):
        backend.decide({"document": "other"}, QUESTIONS)
    assert backend.last_latency_seconds is None


LEDGER_LINE = {"status": "recorded", "model": MODEL, "date": DAY}


def write_ledger(tmp_path, lines):
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(lines), encoding="utf-8")
    return path


def test_load_ledger_latency_reads_what_record_wrote(tmp_path):
    backend, _ = make(Resp(api_body()), clock=clock_of(1.0, 1.25))
    record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=tmp_path / "l.json")
    found = live_module.load_ledger_latency(tmp_path / "l.json", replay_key(STATE, QUESTIONS))
    assert found == live_module.LedgerLatency(0.25, DAY, MODEL)


@pytest.mark.parametrize(
    "lines",
    [
        {"k!failed-1": {**LEDGER_LINE, "latency_seconds": 9.0}},
        {"k": {**LEDGER_LINE, "status": "error", "latency_seconds": 9.0}},
        {"k": 5},
    ],
)
def test_load_ledger_latency_is_none_when_nothing_was_measured(tmp_path, lines):
    assert live_module.load_ledger_latency(write_ledger(tmp_path, lines), "k") is None


@pytest.mark.parametrize("line", [dict(LEDGER_LINE), {**LEDGER_LINE, "latency_seconds": None}])
def test_a_recorded_line_without_a_latency_keeps_its_date_and_model(tmp_path, line):
    path = write_ledger(tmp_path, {"k": line})
    expected = live_module.LedgerLatency(None, DAY, MODEL)
    assert live_module.load_ledger_latency(path, "k") == expected
    assert live_module.load_ledger_latency(path, "k", result=_recorded()) == expected
    # The model and date are checked against the result even though no latency was captured.
    with pytest.raises(ValueError, match="recorded with"):
        live_module.load_ledger_latency(path, "k", result=_recorded(model="jev-1.14.0"))
    with pytest.raises(ValueError, match="dated"):
        live_module.load_ledger_latency(path, "k", result=_recorded(date="2026-11-01"))


def test_a_key_the_ledger_has_never_seen_is_an_error_not_unmeasured(tmp_path):
    path = write_ledger(tmp_path, {"other": dict(LEDGER_LINE, latency_seconds=1.0)})
    with pytest.raises(KeyError, match="no line for replay key k"):
        live_module.load_ledger_latency(path, "k")
    with pytest.raises(KeyError):
        live_module.load_ledger_latency(write_ledger(tmp_path, {}), "k")
    # A key with only failed lines is known and was not measured.
    path = write_ledger(tmp_path, {"k!failed-1": {**LEDGER_LINE, "status": "error"}})
    assert live_module.load_ledger_latency(path, "k") is None


def _recorded(model=MODEL, date=DAY):
    return DecisionResult({"q": NoulAnswer(0.5, Provenance.recorded(model, date))}, model)


@pytest.mark.parametrize("latency", [None, 0.5])
@pytest.mark.parametrize(
    "answers", [{}, {"q": NoulAnswer(0.5, SYN)}], ids=["empty", "synthetic-only"]
)
def test_load_ledger_latency_requires_a_recorded_answer_to_cross_check(tmp_path, latency, answers):
    path = write_ledger(tmp_path, {"k": {**LEDGER_LINE, "latency_seconds": latency}})
    result = types.SimpleNamespace(model=MODEL, answers=answers)
    with pytest.raises(ValueError, match="at least one recorded answer"):
        live_module.load_ledger_latency(path, "k", result=result)


@pytest.mark.parametrize("latency", [None, 0.5])
def test_load_ledger_latency_explains_missing_answer_provenance(tmp_path, latency):
    path = write_ledger(tmp_path, {"k": {**LEDGER_LINE, "latency_seconds": latency}})
    result = types.SimpleNamespace(model=MODEL, answers={"q": types.SimpleNamespace()})
    with pytest.raises(TypeError, match="answer must provide provenance"):
        live_module.load_ledger_latency(path, "k", result=result)


def test_the_result_must_be_the_response_the_ledger_line_describes(tmp_path):
    path = write_ledger(tmp_path, {"k": {**LEDGER_LINE, "latency_seconds": 0.5}})
    expected = live_module.LedgerLatency(0.5, DAY, MODEL)
    assert live_module.load_ledger_latency(path, "k", result=_recorded()) == expected
    with pytest.raises(ValueError, match="recorded with 'jev-1.13.0'.*'jev-1.14.0'"):
        live_module.load_ledger_latency(path, "k", result=_recorded(model="jev-1.14.0"))
    with pytest.raises(ValueError, match="dated 2026-10-06.*2026-11-01"):
        live_module.load_ledger_latency(path, "k", result=_recorded(date="2026-11-01"))
    # Without a result nothing is compared, as before.
    assert live_module.load_ledger_latency(path, "k") == expected


def test_a_latency_too_large_for_a_float_is_a_value_error(tmp_path):
    path = tmp_path / "ledger.json"
    line = json.dumps(LEDGER_LINE)[:-1] + ', "latency_seconds": 1' + "0" * 400 + "}"
    path.write_text('{"k": ' + line + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="finite, non-negative"):
        live_module.load_ledger_latency(path, "k")


def test_a_zero_latency_is_a_measurement_not_a_missing_one(tmp_path):
    path = write_ledger(tmp_path, {"k": {**LEDGER_LINE, "latency_seconds": 0}})
    assert live_module.load_ledger_latency(path, "k") == live_module.LedgerLatency(0.0, DAY, MODEL)


def test_only_the_line_under_the_key_is_read_not_its_history(tmp_path):
    old = {**LEDGER_LINE, "latency_seconds": 99.0}
    path = write_ledger(tmp_path, {"k": {**LEDGER_LINE, "latency_seconds": 2, "superseded": [old]}})
    assert live_module.load_ledger_latency(path, "k") == live_module.LedgerLatency(2.0, DAY, MODEL)


@pytest.mark.parametrize(
    "change",
    [
        {"latency_seconds": -1.0},
        {"latency_seconds": True},
        {"latency_seconds": "1"},
        {"latency_seconds": float("nan")},
        {"latency_seconds": float("inf")},
        {"latency_seconds": 1.0, "date": None},
        {"latency_seconds": 1.0, "model": ""},
        {"latency_seconds": 1.0, "date": "yesterday"},
        {"latency_seconds": 1.0, "date": "2026-02-30"},
        {"latency_seconds": None, "date": "20261031"},
    ],
)
def test_load_ledger_latency_rejects_a_malformed_recorded_line(tmp_path, change):
    path = write_ledger(tmp_path, {"k": {**LEDGER_LINE, **change}})
    with pytest.raises(ValueError):
        live_module.load_ledger_latency(path, "k")


def test_load_ledger_latency_refuses_a_missing_file_and_a_non_text_key(tmp_path):
    with pytest.raises(FileNotFoundError):
        live_module.load_ledger_latency(tmp_path / "nope.json", "k")
    with pytest.raises(TypeError):
        live_module.load_ledger_latency(write_ledger(tmp_path, {}), 5)


def _batch_latency(path, key, *, result=None):
    return live_module.load_ledger_latencies(path, [key], results={key: result})[key]


def test_batch_ledger_loader_parses_once_in_requested_order_and_does_not_cache(
    tmp_path, monkeypatch
):
    path = write_ledger(
        tmp_path,
        {
            "a": {**LEDGER_LINE, "latency_seconds": 0.25},
            "b": dict(LEDGER_LINE),
            "c": {**LEDGER_LINE, "latency_seconds": 0},
            "failed!failed-1": {"status": "timeout", "latency_seconds": 99},
            "unselected": {"status": "recorded", "date": "bad", "latency_seconds": -1},
        },
    )
    parses = []
    real_load = live_module.json.load

    def load(*args, **kwargs):
        parses.append(1)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(live_module.json, "load", load)
    keys = ["c", "a", "failed", "b"]
    found = live_module.load_ledger_latencies(path, iter(keys), results={"a": _recorded()})
    assert list(found) == keys and parses == [1]
    assert found == {
        "c": live_module.LedgerLatency(0.0, DAY, MODEL),
        "a": live_module.LedgerLatency(0.25, DAY, MODEL),
        "failed": None,
        "b": live_module.LedgerLatency(None, DAY, MODEL),
    }
    assert "load_ledger_latencies" in live_module.__all__
    path.write_text(json.dumps({"a": {**LEDGER_LINE, "latency_seconds": 0.75}}))
    assert live_module.load_ledger_latencies(path, ["a"])["a"].latency_seconds == 0.75
    assert parses == [1, 1] and found["a"].latency_seconds == 0.25


@pytest.mark.parametrize("loader", [live_module.load_ledger_latency, _batch_latency])
@pytest.mark.parametrize("seconds", [None, 0, 0.25])
def test_single_and_batch_loaders_share_current_line_and_result_checks(tmp_path, loader, seconds):
    line = {
        **LEDGER_LINE,
        "latency_seconds": seconds,
        "superseded": [{"latency_seconds": 99}],
        "retried": [{"latency_seconds": -1}],
    }
    path = write_ledger(tmp_path, {"k": line, "k!failed-1": {"latency_seconds": 88}})
    expected = live_module.LedgerLatency(None if seconds is None else float(seconds), DAY, MODEL)
    assert loader(path, "k", result=_recorded()) == expected
    with pytest.raises(ValueError, match="recorded with"):
        loader(path, "k", result=_recorded(model="jev-1.14.0"))
    with pytest.raises(ValueError, match="dated"):
        loader(path, "k", result=_recorded(date="2026-11-01"))
    with pytest.raises(ValueError, match="at least one recorded answer"):
        loader(path, "k", result=types.SimpleNamespace(model=MODEL, answers={}))
    with pytest.raises(ValueError, match="at least one recorded answer"):
        loader(
            path,
            "k",
            result=types.SimpleNamespace(model=MODEL, answers={"q": NoulAnswer(0.5, SYN)}),
        )
    with pytest.raises(TypeError, match="provenance"):
        loader(path, "k", result=types.SimpleNamespace(model=MODEL, answers={"q": object()}))


@pytest.mark.parametrize("loader", [live_module.load_ledger_latency, _batch_latency])
@pytest.mark.parametrize(
    "change",
    [
        {"latency_seconds": True},
        {"latency_seconds": -1},
        {"latency_seconds": "1"},
        {"latency_seconds": float("nan")},
        {"latency_seconds": float("inf")},
        {"latency_seconds": 10**400},
        {"date": "2026-02-30"},
        {"date": "20261031"},
        {"model": ""},
        {"model": None},
    ],
)
def test_single_and_batch_loaders_refuse_malformed_selected_recordings(tmp_path, loader, change):
    path = write_ledger(tmp_path, {"k": {**LEDGER_LINE, **change}})
    with pytest.raises(ValueError):
        loader(path, "k")


@pytest.mark.parametrize("loader", [live_module.load_ledger_latency, _batch_latency])
def test_single_and_batch_loaders_keep_unknown_failed_and_unmeasured_distinct(tmp_path, loader):
    path = write_ledger(tmp_path, {"k!failed-1": {"status": "error"}, "other": dict(LEDGER_LINE)})
    assert loader(path, "k") is None
    assert loader(path, "other") == live_module.LedgerLatency(None, DAY, MODEL)
    with pytest.raises(KeyError):
        loader(path, "unknown")
    with pytest.raises(FileNotFoundError):
        loader(tmp_path / "absent.json", "k")
    for line in (5, {"status": "error"}, {"status": "unknown"}):
        assert loader(write_ledger(tmp_path, {"k": line}), "k") is None


@pytest.mark.parametrize(
    "source",
    [
        '{"k": {}, "k": {}}',
        '{"k": {"date": "one", "date": "two"}}',
        '{"unselected": {"x": 1, "x": 2}, "k": {}}',
        "[]",
    ],
)
def test_batch_ledger_rejects_global_duplicate_json_keys_and_non_object_root(tmp_path, source):
    path = tmp_path / "ledger.json"
    path.write_text(source)
    with pytest.raises(FixtureError):
        live_module.load_ledger_latencies(path, ["k"])


@pytest.mark.parametrize(
    "keys,results,error",
    [
        (["k", "k"], None, ValueError),
        ("k", None, TypeError),
        ([True], None, TypeError),
        (["k"], [], TypeError),
        (["k"], {"other": _recorded()}, ValueError),
        (["k"], {1: _recorded()}, TypeError),
    ],
)
def test_batch_ledger_validates_key_selection_and_result_mapping(tmp_path, keys, results, error):
    with pytest.raises(error):
        live_module.load_ledger_latencies(
            write_ledger(tmp_path, {"k": LEDGER_LINE}), keys, results=results
        )


def test_batch_ledger_empty_selection_still_checks_the_snapshot(tmp_path):
    path = write_ledger(tmp_path, {"unselected": {"status": "recorded", "date": "bad"}})
    assert live_module.load_ledger_latencies(path, []) == {}
    path.write_text("[]")
    with pytest.raises(FixtureError):
        live_module.load_ledger_latencies(path, [])


# -- experimental-header provenance: fake clients only, with no optional SDK ----------------


@pytest.mark.parametrize("images", [False, True])
@pytest.mark.parametrize("long_context", [False, True])
def test_experimental_headers_record_the_text_request_not_the_images_permission(
    tmp_path, images, long_context
):
    backend, client = make(images=images, long_context=long_context)
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    record(backend, [(STATE, QUESTIONS)], path, ledger_path=ledger)
    expected = {"TypeSafe-Danger-Zone-Long-Context": "true"} if long_context else {}
    key = replay_key(STATE, QUESTIONS)
    assert client.calls[0].get("extra_headers", {}) == expected
    assert backend.records[0].experimental_headers == expected
    assert json.loads(ledger.read_text())[key]["experimental_headers"] == expected
    # Identical answers/provenance and replay keys under every flag setting.
    plain, _ = make()
    plain_path = tmp_path / "plain.json"
    record(plain, [(STATE, QUESTIONS)], plain_path)
    assert path.read_bytes() == plain_path.read_bytes()
    assert ReplayBackend.from_json(path).decide(STATE, QUESTIONS).model == MODEL


def test_experimental_headers_follow_mixed_image_and_text_requests_without_the_sdk(
    tmp_path, monkeypatch
):
    from PIL import Image

    data = io.BytesIO()
    Image.new("RGB", (280, 280), "pink").save(data, format="PNG")
    assets = {
        "offline-photo": {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(data.getvalue()).decode("ascii"),
        }
    }
    monkeypatch.setattr(live_module, "_import_sdk", lambda: types.SimpleNamespace(Image=bytes))
    backend, client = make(images=True, long_context=True)
    requests = [
        ({"document": "text before"}, QUESTIONS),
        ({"document": "offline-photo"}, QUESTIONS, assets),
        ({"document": "text after"}, QUESTIONS),
    ]
    ledger = tmp_path / "ledger.json"
    record(backend, requests, tmp_path / "r.json", ledger_path=ledger)
    long_only = {"TypeSafe-Danger-Zone-Long-Context": "true"}
    both = {**long_only, "TypeSafe-Danger-Zone-Images": "true"}
    expected = [long_only, both, long_only]
    assert [call["extra_headers"] for call in client.calls] == expected
    assert [rec.experimental_headers for rec in backend.records] == expected
    side = json.loads(ledger.read_text())
    assert [side[rec.replay_key]["experimental_headers"] for rec in backend.records] == expected
    assert client.calls[1]["assets"] == {"offline-photo": data.getvalue()}


def test_experimental_headers_are_per_attempt_snapshots_not_client_header_mappings(tmp_path):
    sent = []

    class MutatingClient:
        def system_one(self, **kwargs):
            sent.append(dict(kwargs["extra_headers"]))
            # Synthetic arbitrary headers must never become recorder metadata; mutating the
            # dictionary retained by the client must not rewrite an earlier attempt's snapshot.
            kwargs["extra_headers"].clear()
            kwargs["extra_headers"]["Authorization"] = "offline-placeholder"
            backend.long_context = False
            if len(sent) == 1:
                raise ApiError(503)
            return Resp(api_body())

    backend = LiveBackend(
        "jev-latest",
        client=MutatingClient(),
        long_context=True,
        today=lambda: DAY,
        sleep=lambda _: None,
    )
    ledger = tmp_path / "ledger.json"
    record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=ledger)
    expected = {"TypeSafe-Danger-Zone-Long-Context": "true"}
    assert sent == [expected, expected]
    assert backend.records[0].experimental_headers == expected
    line = json.loads(ledger.read_text())[replay_key(STATE, QUESTIONS)]
    assert line["experimental_headers"] == expected
    assert line["retried"][0]["experimental_headers"] == expected
    assert "Authorization" not in ledger.read_text()
    retry = backend.last_retried[0]
    retry["experimental_headers"].clear()
    assert backend.last_retried[0]["experimental_headers"] == expected


@pytest.mark.parametrize(
    "outcome",
    [
        ApiError(400),
        ValidationError({"model": MODEL}, "answers"),
        Resp({"model": MODEL, "answers": {}}),
    ],
)
def test_failed_attempts_keep_experimental_headers_on_the_exception_and_sidecar(tmp_path, outcome):
    backend, client = make(outcome, long_context=True)
    ledger = tmp_path / "ledger.json"
    with pytest.raises((LiveCallError, LiveResponseError)) as error:
        record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=ledger)
    expected = {"TypeSafe-Danger-Zone-Long-Context": "true"}
    assert client.calls[0]["extra_headers"] == expected
    assert error.value.experimental_headers == expected
    assert list(json.loads(ledger.read_text()).values())[0]["experimental_headers"] == expected


LONG_HEADERS = {"TypeSafe-Danger-Zone-Long-Context": "true"}


def test_call_record_stays_hashable_with_experimental_headers(tmp_path):
    backend, _ = make(long_context=True)
    record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json")
    rec = backend.records[0]
    assert rec.experimental_headers == LONG_HEADERS
    assert isinstance(hash(rec), int)
    assert len({rec, rec}) == 1
    unknown = live_module.CallRecord("k", MODEL, None, Usage(), DAY)
    assert isinstance(hash(unknown), int)


def test_recorded_experimental_headers_are_read_only_and_detached_from_the_caller():
    source = dict(LONG_HEADERS)
    rec = live_module.CallRecord("k", MODEL, None, Usage(), DAY, experimental_headers=source)
    source["X"] = "y"
    source.clear()
    assert rec.experimental_headers == LONG_HEADERS
    with pytest.raises(TypeError):
        rec.experimental_headers["X"] = "y"  # type: ignore[index]
    with pytest.raises(TypeError):
        rec.experimental_headers.clear()  # type: ignore[union-attr]
    assert rec.experimental_headers == LONG_HEADERS


def test_backend_record_headers_cannot_be_rewritten_through_the_public_records(tmp_path):
    backend, _ = make(ApiError(503), long_context=True)
    ledger = tmp_path / "ledger.json"
    record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=ledger)
    rec = backend.records[0]
    with pytest.raises(TypeError):
        rec.experimental_headers["X"] = "y"  # type: ignore[index]
    assert backend.records[0].experimental_headers == LONG_HEADERS
    assert backend.last_retried[0]["experimental_headers"] == LONG_HEADERS


def _frozen_with_every_mutator(headers):
    for mutate in (
        lambda h: h.__setitem__("X", "y"),
        lambda h: h.__delitem__(next(iter(h))),
        lambda h: h.clear(),
        lambda h: h.pop(next(iter(h))),
        lambda h: h.popitem(),
        lambda h: h.setdefault("X", "y"),
        lambda h: h.update({"X": "y"}),
        lambda h: h.__ior__({"X": "y"}),
    ):
        with pytest.raises(TypeError):
            mutate(headers)
        assert headers == LONG_HEADERS


def test_backend_record_converts_copies_and_pickles_like_a_plain_record(tmp_path):
    import copy
    import dataclasses
    import pickle

    backend, _ = make(long_context=True)
    record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json")
    rec = backend.records[0]
    _frozen_with_every_mutator(rec.experimental_headers)
    assert dataclasses.asdict(rec)["experimental_headers"] == LONG_HEADERS
    assert LONG_HEADERS in dataclasses.astuple(rec)
    for clone in (copy.deepcopy(rec), copy.copy(rec), pickle.loads(pickle.dumps(rec))):
        assert clone == rec and hash(clone) == hash(rec)
        assert clone.experimental_headers == LONG_HEADERS
        _frozen_with_every_mutator(clone.experimental_headers)
    assert json.dumps(rec.experimental_headers) == json.dumps(LONG_HEADERS)


def test_call_record_equality_includes_experimental_headers():
    base = ("k", MODEL, None, Usage(), DAY)
    long = live_module.CallRecord(*base, experimental_headers=LONG_HEADERS)
    assert long == live_module.CallRecord(*base, experimental_headers=dict(LONG_HEADERS))
    assert long != live_module.CallRecord(*base, experimental_headers={})
    assert live_module.CallRecord(*base, experimental_headers={}) != live_module.CallRecord(*base)
    assert hash(long) == hash(live_module.CallRecord(*base, experimental_headers={}))


def test_retry_then_success_attempt_snapshots_are_independent(tmp_path):
    backend, _ = make(ApiError(503), ApiError(503), long_context=True)
    ledger = tmp_path / "ledger.json"
    record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=ledger)
    assert len(backend.last_retried) == 2
    first, second = backend.last_retried
    assert first["experimental_headers"] is not second["experimental_headers"]
    first["experimental_headers"]["X"] = "first"
    assert backend.last_retried[1]["experimental_headers"] == LONG_HEADERS
    assert backend.last_retried[0]["experimental_headers"] == LONG_HEADERS
    assert backend.records[0].experimental_headers == LONG_HEADERS
    line = json.loads(ledger.read_text())[replay_key(STATE, QUESTIONS)]
    assert line["experimental_headers"] == LONG_HEADERS
    assert [r["experimental_headers"] for r in line["retried"]] == [LONG_HEADERS] * 2


def test_retry_then_failure_exception_headers_do_not_alias_earlier_attempts(tmp_path):
    backend, _ = make(ApiError(503), ApiError(400), long_context=True)
    ledger = tmp_path / "ledger.json"
    with pytest.raises(LiveCallError) as error:
        record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=ledger)
    assert error.value.experimental_headers == LONG_HEADERS
    error.value.experimental_headers["X"] = "mutated"
    error.value.experimental_headers.clear()
    assert backend.last_retried[0]["experimental_headers"] == LONG_HEADERS
    line = list(json.loads(ledger.read_text()).values())[0]
    assert line["experimental_headers"] == LONG_HEADERS
    assert line["retried"][0]["experimental_headers"] == LONG_HEADERS


def test_experimental_headers_are_empty_when_budget_prevents_the_final_attempt(tmp_path):
    backend, client = make(ApiError(503), long_context=True, max_requests=1)
    ledger = tmp_path / "ledger.json"
    with pytest.raises(BudgetExceeded):
        record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=ledger)
    assert len(client.calls) == 1
    line = list(json.loads(ledger.read_text()).values())[0]
    assert line["experimental_headers"] == {}
    assert line["retried"][0]["experimental_headers"] == {
        "TypeSafe-Danger-Zone-Long-Context": "true",
    }


def test_legacy_header_provenance_stays_unknown_and_survives_overwrite(tmp_path):
    old_record = live_module.CallRecord("k", MODEL, None, Usage(), DAY)
    assert old_record.experimental_headers is None
    backend, _ = make()
    ledger = tmp_path / "ledger.json"
    record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=ledger)
    key = replay_key(STATE, QUESTIONS)
    old = json.loads(ledger.read_text())
    del old[key]["experimental_headers"]  # a sidecar written before header provenance
    ledger.write_text(json.dumps(old))
    assert live_module.load_ledger_latency(ledger, key).model == MODEL
    record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=ledger, overwrite=True)
    line = json.loads(ledger.read_text())[key]
    assert line["experimental_headers"] == {}
    assert line["superseded"] == [old[key]]
    assert "experimental_headers" not in line["superseded"][0]


@pytest.mark.parametrize("malformed_type", [[], {}, [SECRET], {"echo": SECRET}])
@pytest.mark.parametrize("sdk_shaped_response", [False, True])
def test_malformed_answer_types_keep_failure_header_provenance_and_redaction(
    tmp_path, clean_env, malformed_type, sdk_shaped_response
):
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    body = api_body()
    body["answers"]["billing"]["type"] = malformed_type
    response = Resp(body, "req-malformed") if sdk_shaped_response else body
    backend, client = make(response, long_context=True, clock=clock_of(0.0, 0.25))
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    with pytest.raises(LiveResponseError, match="answer 'billing' has an unknown type") as error:
        record(backend, [(STATE, QUESTIONS)], path, ledger_path=ledger)
    expected_headers = {"TypeSafe-Danger-Zone-Long-Context": "true"}
    assert client.calls[0]["extra_headers"] == expected_headers
    assert error.value.experimental_headers == expected_headers
    assert error.value.latency_seconds == 0.25
    assert error.value.request_id == ("req-malformed" if sdk_shaped_response else None)
    assert error.value.response["answers"]["billing"]["type"] == json.loads(
        json.dumps(malformed_type).replace(SECRET, "[redacted]")
    )
    assert SECRET not in everything_said_about(error.value)[0]
    assert error.value.__cause__ is None and error.value.__context__ is None
    line = json.loads(ledger.read_text())[replay_key(STATE, QUESTIONS) + "!failed-1"]
    assert line["status"] == "invalid_response" and line["error_type"] == "LiveResponseError"
    assert line["experimental_headers"] == expected_headers
    assert line["request_id"] == error.value.request_id
    assert line["latency_seconds"] == 0.25
    assert SECRET not in ledger.read_text()
    assert backend.requests_made == 1 and backend.ledger()["failed_attempts"] == 1
    assert backend.records == () and not path.exists()


# -- one malformed-data boundary: JSON conversion, provenance, answers and result ------------


def boundary_body(case):
    body = api_body()
    body["echo"] = SECRET
    if case == "reserved_model":
        body["model"] = "synthetic"
    elif case == "deep_reserved_model":
        body["model"] = "synthetic"
        for _ in range(600):
            body["echo"] = [body["echo"]]
    elif case == "huge_noul":
        body["answers"]["billing"]["noul"] = 10**400
    elif case == "huge_choice":
        body["answers"]["tone"]["probabilities"]["calm"] = 10**400
    elif case == "huge_score":
        body["answers"]["urgency"]["score"] = 10**400
    else:
        body["answers"]["tone"]["choice"] = []
    return body


@pytest.mark.parametrize(
    "case",
    [
        "reserved_model",
        "deep_reserved_model",
        "huge_noul",
        "huge_choice",
        "huge_score",
        "choice_type",
    ],
)
@pytest.mark.parametrize("sdk_shaped", [False, True])
def test_malformed_data_boundary_keeps_paid_metadata_and_scrubbed_body(
    tmp_path, clean_env, case, sdk_shaped
):
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    body = boundary_body(case)
    backend, client = make(
        Resp(body, "req-boundary") if sdk_shaped else body,
        long_context=True,
        clock=clock_of(0.0, 0.25),
    )
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    with pytest.raises(LiveResponseError) as error:
        record(backend, [(STATE, QUESTIONS)], path, ledger_path=ledger)
    expected = {"TypeSafe-Danger-Zone-Long-Context": "true"}
    assert error.value.experimental_headers == client.calls[0]["extra_headers"] == expected
    assert error.value.latency_seconds == 0.25
    assert error.value.request_id == ("req-boundary" if sdk_shaped else None)
    assert error.value.response is not None
    echo = error.value.response["echo"]
    while isinstance(echo, list):
        echo = echo[0]
    assert echo == "[redacted]"
    assert SECRET not in everything_said_about(error.value)[0]
    assert error.value.__cause__ is None and error.value.__context__ is None
    line = json.loads(ledger.read_text())[replay_key(STATE, QUESTIONS) + "!failed-1"]
    assert line["status"] == "invalid_response" and line["error_type"] == "LiveResponseError"
    assert line["experimental_headers"] == expected and line["latency_seconds"] == 0.25
    assert line["request_id"] == error.value.request_id and line["attempts"] == 1
    assert backend.requests_made == 1 and backend.ledger()["failed_attempts"] == 1
    assert backend.records == () and not path.exists()


class MalformedJsonResponse:
    request_id = "req-json-boundary"

    def __init__(self, case):
        self.case = case

    def model_dump_json(self):
        if self.case == "malformed_json":
            return "{" + SECRET
        if self.case == "invalid_encoding":
            return b"\xff"
        if self.case == "deep_json":
            return "[" * 2000 + "0" + "]" * 2000
        if self.case == "non_object":
            return "[]"
        if self.case == "wrong_dump_type":
            return None
        error = {
            "value_error": ValueError,
            "type_error": TypeError,
            "overflow": OverflowError,
            "recursion": RecursionError,
        }[self.case]
        raise error("offline serializer echoed " + SECRET)


@pytest.mark.parametrize(
    "case",
    [
        "malformed_json",
        "invalid_encoding",
        "deep_json",
        "non_object",
        "wrong_dump_type",
        "value_error",
        "type_error",
        "overflow",
        "recursion",
    ],
)
def test_malformed_data_boundary_normalizes_sdk_serialization_and_json_decode_failures(
    tmp_path, clean_env, case
):
    clean_env.setenv("TYPESAFE_API_KEY", SECRET)
    backend, _ = make(MalformedJsonResponse(case), long_context=True, clock=clock_of(0.0, 0.25))
    path, ledger = tmp_path / "r.json", tmp_path / "ledger.json"
    with pytest.raises(LiveResponseError) as error:
        record(backend, [(STATE, QUESTIONS)], path, ledger_path=ledger)
    assert error.value.response is None and error.value.request_id == "req-json-boundary"
    assert error.value.latency_seconds == 0.25
    assert SECRET not in everything_said_about(error.value)[0]
    assert error.value.__cause__ is None and error.value.__context__ is None
    line = json.loads(ledger.read_text())[replay_key(STATE, QUESTIONS) + "!failed-1"]
    assert line["status"] == "invalid_response" and line["request_id"] == "req-json-boundary"
    assert line["experimental_headers"] == {"TypeSafe-Danger-Zone-Long-Context": "true"}
    assert line["latency_seconds"] == 0.25 and line["attempts"] == 1
    assert backend.ledger()["failed_attempts"] == 1 and not path.exists()


# -- failed-attempt latency belongs to the exception, even when calls interleave -------------


@pytest.mark.parametrize(
    "outcome, error_type",
    [
        (ApiError(400), LiveCallError),
        (TimeoutError("offline timeout"), LiveCallError),
        (ValidationError({"model": MODEL}, "answers"), LiveResponseError),
        (Resp({"model": MODEL, "answers": {}}), LiveResponseError),
        ({"model": MODEL, "answers": {"billing": {"type": []}}}, LiveResponseError),
        ({"model": MODEL, "answers": {"billing": {"type": {}}}}, LiveResponseError),
        (boundary_body("reserved_model"), LiveResponseError),
        (Resp(boundary_body("reserved_model")), LiveResponseError),
        (boundary_body("huge_noul"), LiveResponseError),
        (Resp(boundary_body("huge_noul")), LiveResponseError),
        (MalformedJsonResponse("malformed_json"), LiveResponseError),
    ],
)
@pytest.mark.parametrize("intervening_call", ["success", "refused"])
def test_interleaved_failure_ledger_uses_the_exceptions_own_latency(
    tmp_path, outcome, error_type, intervening_call
):
    failed = threading.Event()
    resume = threading.Event()
    first_thread_clock = clock_of(0.0, 0.25)
    main_thread_clock = clock_of(10.0, 19.0)
    main_thread = threading.get_ident()
    backend, _ = make(
        outcome,
        Resp(api_body()),
        max_retries=0,
        clock=lambda: (
            main_thread_clock if threading.get_ident() == main_thread else first_thread_clock
        )(),
    )
    decide = backend.decide
    raised = []

    def pause_failed_decide(state, questions, **kwargs):
        try:
            return decide(state, questions, **kwargs)
        except error_type as error:
            if state == STATE:
                raised.append(error)
                failed.set()
                assert resume.wait(5), "the intervening offline call did not finish"
            raise

    backend.decide = pause_failed_decide
    ledger = tmp_path / "ledger.json"
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            record,
            backend,
            [(STATE, QUESTIONS)],
            tmp_path / "r.json",
            ledger_path=ledger,
        )
        try:
            assert failed.wait(5), "the offline failed attempt did not finish"
            if intervening_call == "success":
                backend.decide({"document": "other call"}, QUESTIONS)
                assert backend.last_latency_seconds == 9.0
                assert backend.records[0].latency_seconds == 9.0
            else:
                with pytest.raises(ValueError, match="non-empty"):
                    backend.decide({"document": "other call"}, {})
                assert backend.last_latency_seconds is None
        finally:
            resume.set()
        with pytest.raises(error_type) as error:
            future.result(timeout=5)
    assert error.value is raised[0]
    line = json.loads(ledger.read_text())[replay_key(STATE, QUESTIONS) + "!failed-1"]
    assert line["latency_seconds"] == 0.25
    assert error.value.latency_seconds == 0.25
    assert backend.ledger()["failed_attempts"] == 1


@pytest.mark.parametrize("error_type", [LiveCallError, LiveResponseError])
def test_manually_constructed_live_errors_default_to_unknown_latency(error_type):
    assert error_type("offline error").latency_seconds is None


@pytest.mark.parametrize("readings", [(1.0, float("nan")), (5.0, 4.0), (0, 250_000_000), (1.0, 2)])
def test_failed_attempt_exception_keeps_an_unmeasurable_latency_as_none(tmp_path, readings):
    backend, _ = make(ApiError(400), clock=clock_of(*readings))
    ledger = tmp_path / "ledger.json"
    with pytest.raises(LiveCallError) as error:
        record(backend, [(STATE, QUESTIONS)], tmp_path / "r.json", ledger_path=ledger)
    assert error.value.latency_seconds is None
    assert list(json.loads(ledger.read_text()).values())[0]["latency_seconds"] is None
