"""Opt-in live backend and response recorder (see ``docs/live.md``).

``LiveBackend`` sends the same question definitions a notebook uses offline to the TypeSafe
System One API through ``typesafe_sdk`` and returns ordinary ``DecisionResult`` objects whose
answers carry ``Provenance.recorded(model_returned, utc_date)``. ``record`` runs requests
through a live backend and writes the responses into a ``ReplayBackend.from_json`` file.

Importing this module never imports ``typesafe_sdk``, reads an environment variable, or
touches the network. The SDK is imported (and ``TYPESAFE_API_KEY`` read) only when a
``LiveBackend`` has to build its own client.
"""

from __future__ import annotations

import datetime
import inspect
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._canonical import finite_number, is_iso_date, plain_json, recorded_answer_dates
from .answers import DecisionResult, Provenance, Usage, answer_from_dict
from .backends import (
    LIVE_ENV,
    Assets,
    FixtureError,
    LiveBackendUnavailable,
    ReplayBackend,
    _check_request,
    _check_result,
    _request_key,
    replay_key,
)
from .questions import Box, Question

__all__ = [
    "API_KEY_ENV",
    "BudgetExceeded",
    "CallRecord",
    "LedgerLatency",
    "LiveBackend",
    "LiveCallError",
    "LiveConfigError",
    "LiveResponseError",
    "RecordConflict",
    "RecordReport",
    "check_live_environment",
    "check_official_endpoint",
    "dump_responses",
    "live_backend_from_env",
    "redact_message",
    "load_ledger_latencies",
    "load_ledger_latency",
    "merge_responses",
    "record",
]

API_KEY_ENV = "TYPESAFE_API_KEY"
MODEL_ENV = "JEV_COOKBOOK_LIVE_MODEL"
MAX_REQUESTS_ENV = "JEV_COOKBOOK_LIVE_MAX_REQUESTS"
DEFAULT_MAX_REQUESTS = 25
DEFAULT_MAX_RETRIES = 2
# Same statuses the SDK's default RetryPolicy retries (typesafe-sdk 0.7: 408, 429, 5xx).
RETRY_STATUSES = frozenset({408, 429} | set(range(500, 600)))
BACKOFF_INITIAL = 0.5
BACKOFF_MAX = 8.0
RETRY_AFTER_MAX = 30.0
_MESSAGE_LIMIT = 300
OFFICIAL_BASE_URL = "https://api.typesafe.ai"
BASE_URL_ENV = "TYPESAFE_BASE_URL"
SDK_LOGGER = "typesafe_sdk"
# The only per-call options a recorder may pass through. Everything else (retry, extra_body,
# extra_headers, state, questions, model, response_model, ...) can change what is sent or how
# many times, so it is rejected rather than forwarded.
ALLOWED_REQUEST_KWARGS = frozenset({"provider", "timeout"})
BOX_MODELS = frozenset({"jev-1.14.0"})


class LiveConfigError(LiveBackendUnavailable):
    """The opt-in, the key, or the SDK is missing. The message says what to do."""


class BudgetExceeded(RuntimeError):
    """The per-backend request budget is spent; no request was sent."""


class LiveCallError(RuntimeError):
    """A request failed. ``status`` and ``request_id`` are set when the API answered.

    A timeout or a connection error has neither, because no response came back.
    ``experimental_headers`` snapshots the experimental headers passed to the client.
    ``latency_seconds`` is that failed attempt's time, or ``None`` if it was not measurable.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        request_id: str | None = None,
        error_type: str = "",
        experimental_headers: Mapping[str, str] | None = None,
        latency_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.request_id = request_id
        self.error_type = error_type
        self.experimental_headers = dict(experimental_headers or {})
        self.latency_seconds = latency_seconds


class LiveResponseError(ValueError):
    """The API answered, but the response is not a valid decision result.

    The call was made and counted. ``response`` holds the parsed JSON body when there was
    one, so the orchestrator can inspect it; nothing is loosened to make it pass.
    ``request_id`` is the response's ``x-typesafe-request-id`` when it had one: the paid call
    can be found by it even though nothing was recorded. ``experimental_headers`` snapshots
    the experimental headers passed to the client on that attempt. ``latency_seconds`` is
    that attempt's time, or ``None`` if it was not measurable.
    """

    def __init__(
        self,
        message: str,
        *,
        response: Mapping[str, Any] | None = None,
        request_id: str | None = None,
        experimental_headers: Mapping[str, str] | None = None,
        latency_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.response = response
        self.request_id = request_id
        self.experimental_headers = dict(experimental_headers or {})
        self.latency_seconds = latency_seconds


class RecordConflict(ValueError):
    """A responses file already holds a different response under this replay key.

    When the conflict happens after a paid call, ``result`` holds that ``DecisionResult`` and
    ``saved_to`` the drift file it was kept in (``None`` if even that write failed).
    """

    result: DecisionResult | None = None
    saved_to: Path | None = None


class _FrozenHeaders(dict):  # type: ignore[type-arg]
    """A read-only ``dict`` snapshot that still copies, pickles and converts like a dict."""

    def _read_only(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("experimental_headers is a read-only snapshot")

    __setitem__ = __delitem__ = __ior__ = _read_only  # type: ignore[assignment]
    clear = pop = popitem = setdefault = update = _read_only  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (dict(self),))


@dataclass(frozen=True)
class CallRecord:
    """Ledger line for one successful call (no key, no state, no answers).

    ``latency_seconds`` is the wall-clock time of the HTTP attempt that produced the response,
    measured by the backend's clock around the ``client.system_one`` call (see ``LiveBackend``),
    or ``None`` when the clock gave no usable reading. It is never part of a stored response or
    a replay key. ``experimental_headers`` snapshots the experimental header names and values
    passed to the client on the answering attempt; ``None`` means unknown for older callers.
    The mapping is stored as a read-only copy and left out of the hash, so a record stays
    hashable and a caller's dict (or a later change to it) cannot rewrite the snapshot.
    """

    replay_key: str
    model: str
    request_id: str | None
    usage: Usage
    date: str
    images: int = 0
    distinct_images: int = 0
    latency_seconds: float | None = None
    experimental_headers: Mapping[str, str] | None = field(default=None, hash=False)

    def __post_init__(self) -> None:
        if self.experimental_headers is not None:
            object.__setattr__(
                self, "experimental_headers", _FrozenHeaders(self.experimental_headers)
            )


def _secret_variants(*raw: str | None) -> tuple[str, ...]:
    """Every form of the key that may be echoed: as given, and trimmed (what the SDK sends)."""
    forms = set()
    for value in raw:
        if value and value.strip():
            forms.update((value, value.strip()))
    return tuple(sorted(forms, key=len, reverse=True))


def _redact(text: str, secrets: Iterable[str]) -> str:
    for secret in secrets:
        text = text.replace(secret, "[redacted]")
    return text


def _scrub(text: str, secrets: Iterable[str]) -> str:
    text = _redact(text, secrets)
    return text if len(text) <= _MESSAGE_LIMIT else text[:_MESSAGE_LIMIT] + "..."


def _redact_data(data: Any, secrets: tuple[str, ...]) -> Any:
    """Copy parsed JSON with secrets removed, without recursing on a deep invalid body."""
    pending: list[tuple[Any, Any]] = []
    copies: dict[int, Any] = {}

    def copy(value: Any) -> Any:
        if isinstance(value, str):
            return _redact(value, secrets)
        if not isinstance(value, (Mapping, list)):
            return value
        if id(value) not in copies:
            target: Any = {} if isinstance(value, Mapping) else []
            copies[id(value)] = target
            pending.append((value, target))
        return copies[id(value)]

    result = copy(data)
    while pending:
        original, target = pending.pop()
        if isinstance(original, Mapping):
            for key, value in original.items():
                target[_redact(key, secrets) if isinstance(key, str) else key] = copy(value)
        else:
            target.extend(copy(value) for value in original)
    return result


def _wire_variants(*raw: str | None) -> tuple[str, ...]:
    """``_secret_variants`` plus the escaped spellings a repr or JSON dump of the text shows."""
    forms = set()
    for value in _secret_variants(*raw):
        forms.update(
            (value, repr(value)[1:-1], repr(value.encode())[2:-1], json.dumps(value)[1:-1])
        )
    return tuple(sorted((f for f in forms if f), key=len, reverse=True))


class _RedactingFilter(logging.Filter):
    """Replace every registered key variant in a record before any handler sees it.

    One instance serves the ``typesafe_sdk`` logger for all backends that built their own
    client; variants are reference counted, so ``close()`` of one backend does not unprotect
    another. It runs after the SDK's own header filter, which was added at import.
    """

    def __init__(self) -> None:
        super().__init__()
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def add(self, variants: Iterable[str]) -> None:
        with self._lock:
            for v in variants:
                self._counts[v] = self._counts.get(v, 0) + 1

    def discard(self, variants: Iterable[str]) -> bool:
        """Drop one reference to each variant; True when no variant is registered any more."""
        with self._lock:
            for v in variants:
                if v in self._counts:
                    self._counts[v] -= 1
                    if self._counts[v] <= 0:
                        del self._counts[v]
            return not self._counts

    def filter(self, record: logging.LogRecord) -> bool:
        with self._lock:
            secrets = tuple(sorted(self._counts, key=len, reverse=True))
        if not secrets:
            return True
        try:
            message = record.getMessage()
        except Exception:  # a malformed record: show it without its arguments, never raw
            message = str(record.msg)
        if any(s in message for s in secrets):
            record.msg = _redact(message, secrets)
            record.args = None
        return True


_LOG_FILTER = _RedactingFilter()


def _protect_sdk_logger(variants: Iterable[str]) -> None:
    logger = logging.getLogger(SDK_LOGGER)
    if _LOG_FILTER not in logger.filters:
        logger.addFilter(_LOG_FILTER)
    _LOG_FILTER.add(variants)


def _release_sdk_logger(variants: Iterable[str]) -> None:
    if _LOG_FILTER.discard(variants):
        logging.getLogger(SDK_LOGGER).removeFilter(_LOG_FILTER)


def _today_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


def _elapsed_seconds(start: Any, end: Any) -> float | None:
    """Seconds from one clock reading to the next, or ``None`` when that is not a measurement.

    Readings must be finite floats in seconds, as returned by ``time.perf_counter``. Integer
    clocks such as ``time.perf_counter_ns`` are refused, rather than treated as seconds.
    An unusable or negative difference is reported as missing and never clamped or guessed.
    A valid difference is rounded to nine decimal places (a nanosecond), which removes
    floating-point subtraction noise such as ``0.20000000000000018``.
    """
    if type(start) is not float or type(end) is not float:
        return None
    if not (math.isfinite(start) and math.isfinite(end)):
        return None
    try:
        seconds = finite_number(end - start, "latency_seconds")
    except ValueError:
        return None
    return round(seconds, 9)


def _import_sdk() -> Any:
    try:
        import typesafe_sdk
    except ImportError:
        raise LiveConfigError(
            "the live backend needs the optional typesafe-sdk package. From a checkout of the "
            "repository, install it with python -m pip install -e '.[live]' (or pip install "
            "typesafe-sdk). 'jev_cookbook[live]' is not on PyPI and does not install. Then set "
            f"{LIVE_ENV}=1 and {API_KEY_ENV}. Offline runs do not need it."
        ) from None
    return typesafe_sdk


def validate_live_options(
    model: str,
    *,
    max_requests: int = DEFAULT_MAX_REQUESTS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    images: bool = False,
    long_context: bool = False,
) -> None:
    """Check the options of a live backend without building a client or reading the key.

    Raises ``ValueError`` or ``TypeError`` for a bad model, budget or flag. Both
    ``LiveBackend`` and the lab runner (``jev_cookbook.labs.run``) call this, so a preview
    refuses the same settings a live run would.
    """
    if type(model) is not str or not model.strip():
        raise ValueError("model must be a non-empty string such as 'jev-latest'")
    for name, value in (("images", images), ("long_context", long_context)):
        if type(value) is not bool:
            raise TypeError(f"{name} must be a bool")
    for name, value, low in (
        ("max_requests", max_requests, 1),
        ("max_retries", max_retries, 0),
    ):
        if type(value) is not int or value < low:
            raise ValueError(f"{name} must be an int >= {low}, got {value!r}")


def check_official_endpoint() -> None:
    """Refuse a ``TYPESAFE_BASE_URL`` that would send the key to another host. No key is read."""
    _check_base_url()


def check_live_environment() -> Any:
    """Refuse a live run before any client exists, and return the SDK module.

    Checks the explicit ``JEV_COOKBOOK_LIVE=1`` switch, that ``TYPESAFE_API_KEY`` is set, that the
    endpoint is the official one, and that the optional SDK imports. Sends nothing.
    """
    _read_key()
    _check_base_url()
    return _import_sdk()


def redact_message(text: str) -> str:
    """``text`` with the key from the environment removed, for an error message to show."""
    return _redact(text, _secret_variants(os.environ.get(API_KEY_ENV)))


def _check_base_url() -> None:
    """Refuse to send the key anywhere but the official host (the SDK reads this variable)."""
    raw = os.environ.get(BASE_URL_ENV, "").strip()
    if raw and raw.rstrip("/").lower() != OFFICIAL_BASE_URL:
        raise LiveConfigError(
            f"{BASE_URL_ENV} is set to a host other than {OFFICIAL_BASE_URL}, and the SDK would "
            f"send {API_KEY_ENV} there. Unset it for a live run. To use another endpoint on "
            "purpose, build the client yourself and pass LiveBackend(model, client=...)."
        )


def _read_key() -> str:
    flag = os.environ.get(LIVE_ENV, "")
    if flag != "1":
        raise LiveConfigError(
            f"live calls are opt-in: set {LIVE_ENV}=1 in the environment to allow them "
            f"(it is {'unset' if flag == '' else repr(flag)} now). Offline runs use fixtures "
            "and make no call."
        )
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise LiveConfigError(
            f"{API_KEY_ENV} is not set. Create a key at the TypeSafe console, export it as "
            f"{API_KEY_ENV} in the environment (never in a notebook, fixture or file you commit), "
            f"and keep {LIVE_ENV}=1."
        )
    return key


def _question_payload(question: Question) -> dict[str, Any]:
    """The raw-dictionary form the SDK accepts: only the fields that are set."""
    data = question.to_dict()
    return {k: v for k, v in data.items() if k == "type" or v is not None}


def _usage_from(raw: Any) -> Usage:
    """Map the API's usage block to ``Usage``; counts must be non-negative ints or null."""
    if raw is None:
        return Usage()
    if not isinstance(raw, Mapping):
        raise LiveResponseError(f"usage must be an object, got {type(raw).__name__}")
    values: dict[str, int | None] = {}
    for name in ("input_tokens", "output_tokens"):
        v = raw.get(name)
        if v is not None and (type(v) is not int or v < 0):
            raise LiveResponseError(f"usage.{name} must be a non-negative integer or null: {v!r}")
        values[name] = v
    return Usage(values["input_tokens"], values["output_tokens"])


def _response_json(response: Any) -> dict[str, Any]:
    """Parse a response object (SDK model or mapping) through JSON into plain data.

    The SDK's strict models reject Python dicts with string level keys, and their Python
    dumps hold ``int`` level keys, so the JSON text is the one lossless common form.
    """
    if hasattr(response, "model_dump_json"):
        text = response.model_dump_json()
    elif isinstance(response, Mapping):
        try:
            text = json.dumps(response, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise LiveResponseError(f"response is not JSON-serializable: {exc}") from None
    else:
        raise LiveResponseError(
            f"response must be an SDK response model or a mapping, got {type(response).__name__}"
        )
    data = json.loads(text)
    if not isinstance(data, dict):
        raise LiveResponseError("response body is not a JSON object", response=None)
    return data


def _request_id(response: Any) -> str | None:
    try:
        rid = response.request_id
    except Exception:  # SDK raises when the header is absent; a mapping has no attribute
        return None
    return rid if isinstance(rid, str) and rid else None


def _parse_response(
    response: Any, questions: Mapping[str, Question], date: str
) -> tuple[DecisionResult, str | None]:
    """Turn an API response into a recorded ``DecisionResult`` (validated, not loosened)."""
    rid = _request_id(response)
    data = None
    try:
        data = _response_json(response)
        return _parse_response_data(data, questions, date, rid)
    except LiveResponseError as exc:
        problem = (str(exc), exc.response)
    except (ValueError, TypeError, ArithmeticError, RecursionError) as exc:
        # JSON decoding, provenance and numeric validation reject malformed data through
        # this one boundary. Keep the parsed body when available, and detach the raw error.
        problem = (f"the API response fails validation ({type(exc).__name__}): {exc}", data)
    raise LiveResponseError(problem[0], response=problem[1], request_id=rid) from None


def _parse_response_data(
    data: dict[str, Any], questions: Mapping[str, Question], date: str, rid: str | None
) -> tuple[DecisionResult, str | None]:
    """Validate decoded data; the caller normalizes expected malformed-data exceptions."""
    model = data.get("model")
    if type(model) is not str or not model:
        raise LiveResponseError("response has no model string", response=data, request_id=rid)
    answers_raw = data.get("answers")
    if not isinstance(answers_raw, dict):
        raise LiveResponseError("response has no answers object", response=data, request_id=rid)
    try:
        usage = _usage_from(data.get("usage"))
    except LiveResponseError as exc:
        raise LiveResponseError(str(exc), response=data, request_id=rid) from None
    provenance = Provenance.recorded(model, date).to_dict()
    answers = {}
    for name, raw in answers_raw.items():
        if not isinstance(raw, dict):
            raise LiveResponseError(
                f"answer {name!r} is not an object", response=data, request_id=rid
            )
        fields_by_type = {
            "noul": ("noul",),
            "choice": ("choice", "probabilities", "confidence"),
            "score": ("score", "probabilities", "confidence", "legend"),
            "box": ("box", "confidence"),
        }
        kind = raw.get("type")
        fields = fields_by_type.get(kind) if type(kind) is str else None
        if fields is None:
            raise LiveResponseError(
                f"answer {name!r} has an unknown type {raw.get('type')!r}",
                response=data,
                request_id=rid,
            )
        stored = {"type": raw["type"], **{f: raw[f] for f in fields if f in raw}}
        stored["provenance"] = dict(provenance)
        try:
            answers[name] = answer_from_dict(stored)
        except (ValueError, TypeError) as exc:
            shown = {k: v for k, v in stored.items() if k not in ("provenance", "legend")}
            raise LiveResponseError(
                f"the API returned an answer for question {name!r} ({raw['type']}) that fails "
                f"validation: {exc}. Reported values: {shown!r}. Nothing was loosened; see "
                "docs/live.md (Tolerances).",
                response=data,
                request_id=rid,
            ) from None
    try:
        result = DecisionResult(answers, model, usage)
        _check_result(questions, result)
    except (ValueError, TypeError, FixtureError) as exc:
        raise LiveResponseError(
            f"the API response does not fit the questions asked: {exc}",
            response=data,
            request_id=rid,
        ) from None
    return result, rid


def _is_retryable(exc: BaseException) -> bool:
    status = getattr(exc, "status", None)
    if type(status) is int:
        return status in RETRY_STATUSES
    # typesafe_sdk's connection and timeout errors subclass the builtins.
    return isinstance(exc, (ConnectionError, TimeoutError))


def _is_validation_error(exc: BaseException) -> bool:
    return (
        type(getattr(exc, "field_path", None)) is str and type(getattr(exc, "status", None)) is int
    )


def _response_validation_error(exc: BaseException, secrets: tuple[str, ...]) -> LiveResponseError:
    """A 200 the SDK rejected: keep the (scrubbed) body, as docs/live.md promises."""
    path = _redact(str(getattr(exc, "field_path", "")), secrets)
    body = getattr(exc, "body", None)
    msg = f"the API answered HTTP {getattr(exc, 'status', 200)} but the body is not a valid result"
    if path:
        msg += f" (invalid or missing field {path!r})"
    parsed = None
    if isinstance(body, Mapping):
        parsed = _redact_data(body, secrets)
    elif isinstance(body, str) and body:
        msg += f". The body was not a JSON object. It begins: {_scrub(body, secrets)!r}"
    rid = getattr(exc, "request_id", None)
    rid = _redact(rid, secrets) if isinstance(rid, str) and rid else None
    return LiveResponseError(msg, response=parsed, request_id=rid)


def _takes_retry(client: Any) -> bool:
    """True when ``client.system_one`` has a per-call ``retry`` parameter (the SDK's does)."""
    try:
        return "retry" in inspect.signature(client.system_one).parameters
    except (TypeError, ValueError, AttributeError):
        return False


def _describe_failure(exc: BaseException, secrets: tuple[str, ...]) -> LiveCallError:
    status = getattr(exc, "status", None)
    status = status if type(status) is int else None
    rid = getattr(exc, "request_id", None)
    rid = rid if isinstance(rid, str) else None
    kind = type(exc).__name__
    if isinstance(exc, TimeoutError):
        what = "the request timed out (it may have reached the server, so it counts as spent)"
    elif isinstance(exc, ConnectionError):
        what = "the request could not reach the API"
    elif status is not None:
        what = f"the API returned HTTP {status}"
    else:
        what = "the request failed"
    detail = _scrub(str(exc), secrets)
    hint = ""
    if status == 401:
        hint = f" Check {API_KEY_ENV}."
    rid = _redact(rid, secrets) if rid else rid
    msg = f"{what} ({kind}{f', request id {rid}' if rid else ''}).{hint}"
    if detail:
        msg += f" Detail: {detail}"
    return LiveCallError(msg, status=status, request_id=rid, error_type=kind)


class LiveBackend:
    """Backend that answers by calling the TypeSafe System One API.

    ``model`` is required and passed explicitly (an alias such as ``"jev-latest"`` or a
    pinned ID such as ``"jev-1.13.0"``); ``self.model`` is that requested string until the
    first response, then the model string the API returned. ``mode`` is ``"live"``.

    ``client`` is injectable: any object with ``system_one(state=..., questions=..., model=...)``
    returning an SDK-style response (or a mapping of that JSON shape). With no ``client`` the
    backend reads ``TYPESAFE_API_KEY`` (requires ``JEV_COOKBOOK_LIVE=1``), imports
    ``typesafe_sdk`` and builds ``TypeSafeClient(api_key=..., retry=RetryPolicy(max_retries=0))``
    so that this class owns retries and every attempt is counted. An injected client reads
    nothing from the environment; if it retries internally those retries are not visible to the
    budget, so build it with retries off. ``request_kwargs`` are passed to every
    ``system_one`` call (the seam for the System One Adapter's ``provider=``); only
    ``provider`` and ``timeout`` are accepted, because anything else (``retry``, ``extra_body``,
    ...) could change what is sent or how many times. The backend always passes its own no-retry
    policy per call when the client's ``system_one`` takes ``retry=``.

    Request options are deep-copied at construction and must support copying. One logical
    call snapshots its questions/state and constructs stable transport kwargs once, lazily in
    its first counted attempt. Every attempt gets an independent deep copy and fresh headers,
    so caller or transport mutations cannot rewrite a retry or response-validation snapshot.

    The budget: at most ``max_requests`` attempts (each retry counts; a timeout counts as
    spent). A request over the budget raises ``BudgetExceeded`` before anything is sent.
    ``max_retries`` retries (default 2) apply to HTTP 408/429/5xx, connection errors and
    timeouts, with exponential backoff (``sleep`` is injectable).

    Latency: every HTTP attempt is timed with ``clock`` (default ``time.perf_counter``, a
    monotonic clock returning float seconds; injectable for tests). Integer readings, including
    ``time.perf_counter_ns``, are refused as measurements. The clock is read once immediately before
    ``client.system_one`` is called and once immediately after it returns or raises, so the
    window holds what the client does inside that one call. It starts after the budget check
    and the request has been built, and it ends before the cookbook validates the response,
    before the backoff sleep and before any ledger write. The answering attempt's seconds are on
    its ``CallRecord`` and in ``last_latency_seconds``; each failed attempt that was retried
    carries its own in ``last_retried``. Seconds are rounded to a nanosecond. Non-float or
    non-finite readings, negative or non-finite differences, and a clock that raises leave the
    attempt's latency as ``None`` without losing the response.
    Latency is never part of a stored response or a replay key.

    ``last_retried``, ``last_request_id`` and ``last_latency_seconds`` are shared convenience
    views, meaningful only with serialized use of this backend. Finish a call and read its
    views before starting another. The recorder also requires exclusive use of its backend
    during recording; its attempt counts and retry list use backend-wide state.
    """

    mode = "live"

    def __init__(
        self,
        model: str,
        *,
        client: Any = None,
        max_requests: int = DEFAULT_MAX_REQUESTS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        request_kwargs: Mapping[str, Any] | None = None,
        images: bool = False,
        long_context: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        today: Callable[[], str] = _today_utc,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        validate_live_options(
            model,
            max_requests=max_requests,
            max_retries=max_retries,
            images=images,
            long_context=long_context,
        )
        if not callable(clock):
            raise TypeError("clock must be a callable returning float seconds")
        self.images = images
        self.long_context = long_context
        self.requested_model: str = model
        self.model: str = model
        self.max_requests: int = max_requests
        self.max_retries: int = max_retries
        bad = sorted(set(request_kwargs or {}) - ALLOWED_REQUEST_KWARGS)
        if bad:
            raise ValueError(
                f"request_kwargs {bad} are not allowed: they could change what is sent or how "
                "many requests are made, which the budget cannot see. Allowed: "
                f"{sorted(ALLOWED_REQUEST_KWARGS)}."
            )
        self._request_kwargs = deepcopy(dict(request_kwargs or {}))
        self._sleep = sleep
        self._today = today
        self._clock = clock
        self._last_latency: float | None = None
        self._lock = threading.Lock()
        self._made = 0
        self._failed = 0
        self._input_tokens: int | None = None
        self._output_tokens: int | None = None
        self._calls_without_usage = 0
        self._records: list[CallRecord] = []
        self._retried: list[dict[str, Any]] = []
        self._owns_client = client is None
        # Only used to scrub messages; an injected client's key came from somewhere we cannot
        # see, and the usual place is this variable.
        self._secrets = _secret_variants(os.environ.get(API_KEY_ENV))
        self._call_extra: dict[str, Any] = {}
        self._log_variants: tuple[str, ...] = ()
        if client is None:
            client = self._build_client()
            self._call_extra["retry"] = _import_sdk().RetryPolicy(max_retries=0)
        elif _takes_retry(client):
            self._call_extra["retry"] = _import_sdk().RetryPolicy(max_retries=0)
        self._client = client

    def _build_client(self) -> Any:
        key = _read_key()
        _check_base_url()
        self._secrets = _secret_variants(os.environ.get(API_KEY_ENV), key)
        sdk = _import_sdk()
        # The SDK logs response bodies unredacted at DEBUG. Redact the key from that logger for
        # as long as this backend's own client lives (an injected client is the caller's job).
        self._log_variants = _wire_variants(os.environ.get(API_KEY_ENV), key)
        _protect_sdk_logger(self._log_variants)
        failure = None
        try:
            return sdk.TypeSafeClient(
                api_key=key, base_url=OFFICIAL_BASE_URL, retry=sdk.RetryPolicy(max_retries=0)
            )
        except Exception as exc:
            failure = (type(exc).__name__, _scrub(str(exc), self._secrets))
        _release_sdk_logger(self._log_variants)
        self._log_variants = ()
        raise LiveConfigError(
            f"the TypeSafe SDK rejected {API_KEY_ENV} ({failure[0]}): {failure[1]}"
        )

    def __repr__(self) -> str:
        return (
            f"LiveBackend(model={self.model!r}, requests={self._made}/{self.max_requests}, "
            f"client={type(self._client).__name__})"
        )

    __str__ = __repr__

    # -- budget and ledger -------------------------------------------------------------

    @property
    def requests_made(self) -> int:
        """Attempts sent so far, including retries and requests whose outcome is unknown."""
        return self._made

    @property
    def requests_remaining(self) -> int:
        return self.max_requests - self._made

    @property
    def usage_total(self) -> Usage:
        """Sum of the token counts the API reported (``None`` until one call reports it)."""
        return Usage(self._input_tokens, self._output_tokens)

    @property
    def records(self) -> tuple[CallRecord, ...]:
        """One ``CallRecord`` per successful call, in order."""
        return tuple(self._records)

    @property
    def request_ids(self) -> tuple[str | None, ...]:
        return tuple(r.request_id for r in self._records)

    @property
    def last_retried(self) -> tuple[dict[str, Any], ...]:
        """The failed attempts the latest ``decide`` call retried past, oldest first.

        Each holds ``error_type``, ``http_status``, ``request_id``, ``latency_seconds`` and
        ``experimental_headers`` (scrubbed; seconds are that attempt's wall-clock time, or
        ``None``). Reset at the start of
        every call, so it describes that call whether it then succeeded or raised.
        Meaningful only with serialized backend use; another call can reset or overwrite it.
        """
        return tuple(
            {**r, "experimental_headers": dict(r["experimental_headers"])} for r in self._retried
        )

    @property
    def last_request_id(self) -> str | None:
        """Latest successful request's ID; meaningful only with serialized backend use."""
        return self._records[-1].request_id if self._records else None

    @property
    def last_latency_seconds(self) -> float | None:
        """Wall-clock seconds of the latest HTTP attempt of the latest ``decide`` call.

        That is the answering attempt when the call succeeded, and otherwise the attempt that
        ended it. ``None`` when that call sent nothing (it was refused, or the budget was spent),
        when the clock gave no usable reading, and when the budget ran out before a retry: the
        value is reset at the start of every ``decide`` call and again before each attempt, so a
        call stopped by the budget after earlier attempts reports ``None``, as its ledger line
        does; those earlier attempts keep their seconds in ``last_retried``.
        Meaningful only with serialized backend use; another call can reset or overwrite it.
        """
        return self._last_latency

    def ledger(self) -> dict[str, Any]:
        """Plain-data summary for an orchestrator's ledger (no key, state or answers)."""
        out: dict[str, Any] = {
            "requested_model": self.requested_model,
            "model": self.model,
            "max_requests": self.max_requests,
            "requests_made": self._made,
            "successful_calls": len(self._records),
            "failed_attempts": self._failed,
            "input_tokens": self._input_tokens,
            "output_tokens": self._output_tokens,
            "calls_without_usage": self._calls_without_usage,
            "request_ids": [r.request_id for r in self._records],
        }
        # Image counts are added only when a request carried images, so a text-only ledger is
        # byte-for-byte what it was. Counts come from the request; the tokens they cost appear
        # only inside ``input_tokens`` (the API reports no separate image figure).
        images = sum(r.images for r in self._records)
        if images:
            out["images"] = images
            out["distinct_images"] = sum(r.distinct_images for r in self._records)
        return out

    def _read_clock(self) -> Any:
        """One reading of the clock, or ``None`` if it raises: a paid response must not be lost."""
        try:
            return self._clock()
        except Exception:
            return None

    def _spend(self) -> None:
        with self._lock:
            if self._made >= self.max_requests:
                raise BudgetExceeded(
                    f"request budget spent: {self._made} of {self.max_requests} requests made "
                    f"(retries and timed-out requests count). Nothing was sent. Raise "
                    "max_requests for this backend only if you mean to spend more."
                )
            self._made += 1

    def _note_success(self, rec: CallRecord) -> None:
        with self._lock:
            self._records.append(rec)
            self.model = rec.model
            for attr, v in (
                ("_input_tokens", rec.usage.input_tokens),
                ("_output_tokens", rec.usage.output_tokens),
            ):
                if v is not None:
                    setattr(self, attr, (getattr(self, attr) or 0) + v)
            if rec.usage.input_tokens is None or rec.usage.output_tokens is None:
                self._calls_without_usage += 1

    # -- decide --------------------------------------------------------------------------

    def decide(
        self, state: Any, questions: Mapping[str, Question], *, assets: Assets | None = None
    ) -> DecisionResult:
        # First of all, so nothing below that raises can leave the previous call's retried
        # attempts on a refused request's ledger line (see ``last_retried``).
        with self._lock:
            self._retried = []
            self._last_latency = None
        plain_state, checked = _check_request(state, questions)
        decoded_assets: dict[str, bytes] = {}
        key, checked_assets = _request_key(plain_state, checked, assets, decoded=decoded_assets)
        # Questions contain mutable JSON even though their dataclasses are frozen. Keep the
        # retry payload and response validation on a snapshot after replay_key's iterative
        # depth check, so a mutated deep/cyclic question fails before recursive copying.
        checked = deepcopy(checked)
        has_box = any(isinstance(q, Box) for q in checked.values())
        needs_images = bool(checked_assets) or has_box
        if needs_images and not self.images:
            raise LiveConfigError("image assets and Box questions require LiveBackend(images=True)")
        if has_box and self.requested_model not in BOX_MODELS:
            raise LiveConfigError(
                "Box requires the pinned model='jev-1.14.0'; the moving aliases 'jev-latest' "
                "and 'jev-preview' are refused even though TypeSafe's SDK examples use "
                "'jev-preview', because the cookbook pins the verified version instead; "
                f"got {self.requested_model!r}"
            )
        asset_kwargs = {}
        images = distinct_images = 0
        if checked_assets:
            from .vision import image_request_profile, preflight_image_request

            # Before the SDK is imported and before anything is spent: an over-cap request is
            # otherwise found out only as a paid 413.
            profile = image_request_profile(plain_state, checked, checked_assets)
            preflight_image_request(profile)
            images, distinct_images = profile.copies, profile.distinct_assets
            sdk = _import_sdk()
            if not hasattr(sdk, "Image"):
                raise LiveConfigError("image assets require typesafe-sdk>=0.7.5,<0.8")
            # The public API keeps official JSON assets for deterministic offline replay.
            # SDK 0.7.5 expects Image values and emits multipart uploads for these bytes.
            asset_kwargs["assets"] = {ref: sdk.Image(data) for ref, data in decoded_assets.items()}
        headers = {}
        if needs_images:
            headers["TypeSafe-Danger-Zone-Images"] = "true"
        if self.long_context:
            headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
        call_extra = self._call_extra.copy()
        payload = {name: _question_payload(q) for name, q in checked.items()}
        call_kwargs: dict[str, Any] | None = None
        attempt = 0
        # Errors are raised after their `except` block has ended, so neither `__cause__` nor
        # `__context__` carries the SDK exception (its message may echo the key).
        while True:
            with self._lock:
                self._last_latency = None
            self._spend()
            failure: Exception | None = None
            delay = 0.0
            started: Any = None
            experimental_headers: dict[str, str] = {}
            try:
                # ``dict(...)`` keyword form, not a ``{**a, **b}`` literal: a keyword given twice
                # still raises ``TypeError`` instead of one value silently replacing the other.
                # Build lazily inside the counted attempt so a construction error keeps the
                # same wrapped failure/accounting contract. Normalize the state only once.
                if call_kwargs is None:
                    call_kwargs = deepcopy(
                        dict(
                            state=plain_json(plain_state, "state"),
                            questions=payload,
                            model=self.requested_model,
                            **asset_kwargs,
                            **self._request_kwargs,
                            **call_extra,
                        )
                    )
                # The transport gets its own mutable copy, so it cannot alter the snapshot
                # used by a retry or the caller's questions/options. Headers are per attempt.
                attempt_kwargs = deepcopy(call_kwargs)
                if headers:
                    attempt_kwargs["extra_headers"] = headers.copy()
                experimental_headers = headers.copy()
                started = self._read_clock()
                response = self._client.system_one(**attempt_kwargs)
            except Exception as exc:
                latency = None
                if started is not None:
                    latency = _elapsed_seconds(started, self._read_clock())
                with self._lock:
                    self._failed += 1
                    self._last_latency = latency
                if _is_retryable(exc) and attempt < self.max_retries:
                    attempt += 1
                    delay = self._delay(exc, attempt)
                    note = _describe_failure(exc, self._secrets)
                    with self._lock:
                        self._retried.append(
                            {
                                "error_type": note.error_type,
                                "http_status": note.status,
                                "request_id": note.request_id,
                                "latency_seconds": latency,
                                "experimental_headers": experimental_headers,
                            }
                        )
                elif _is_validation_error(exc):
                    failure = _response_validation_error(exc, self._secrets)
                else:
                    failure = _describe_failure(exc, self._secrets)
            else:
                latency = None if started is None else _elapsed_seconds(started, self._read_clock())
                with self._lock:
                    self._last_latency = latency
                break
            if failure is not None:
                failure.experimental_headers = dict(experimental_headers)
                failure.latency_seconds = latency
                raise failure
            self._sleep(delay)
        date = self._today()
        problem: tuple[str, Any, str | None] | None = None
        try:
            result, rid = _parse_response(response, checked, date)
            if self._secrets and any(
                s in json.dumps([result.to_dict(), rid]) for s in _wire_variants(*self._secrets)
            ):
                # Never keep a response that carries the key (it would be written to a fixture).
                raise LiveResponseError(
                    "the response contains the API key, so it was refused and not recorded",
                    request_id=rid,
                )
        except LiveResponseError as exc:
            with self._lock:
                self._failed += 1
            problem = (str(exc), exc.response, exc.request_id)
        if problem is not None:
            rid = problem[2]
            raise LiveResponseError(
                _redact(problem[0], self._secrets),
                response=_redact_data(problem[1], self._secrets),
                request_id=_redact(rid, self._secrets) if rid else None,
                experimental_headers=experimental_headers,
                latency_seconds=latency,
            )
        self._note_success(
            CallRecord(
                key,
                result.model,
                rid,
                result.usage,
                date,
                images,
                distinct_images,
                latency,
                experimental_headers,
            )
        )
        return result

    @staticmethod
    def _delay(exc: BaseException, attempt: int) -> float:
        hinted = getattr(exc, "retry_after_ms", None)
        if type(hinted) in (int, float) and hinted >= 0:
            return min(hinted / 1000.0, RETRY_AFTER_MAX)
        return min(BACKOFF_INITIAL * 2 ** (attempt - 1), BACKOFF_MAX)

    def close(self) -> None:
        """Close the client when this backend built it (an injected client stays yours)."""
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()
        variants, self._log_variants = self._log_variants, ()
        if variants:
            _release_sdk_logger(variants)

    def __enter__(self) -> LiveBackend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# -- recorder ----------------------------------------------------------------------------


def _no_duplicates(path: Path) -> Callable[[list[tuple[str, Any]]], dict[str, Any]]:
    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise FixtureError(f"{path}: duplicate key {k!r}")
            out[k] = v
        return out

    return hook


def _load_responses(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as fh:
        data = json.load(fh, object_pairs_hook=_no_duplicates(path))
    if not isinstance(data, dict):
        raise FixtureError(f"{path}: expected a JSON object of replay_key -> response")
    return data


def dump_responses(data: Mapping[str, Any]) -> str:
    """Return the exact text a ``responses.json`` is stored as, for a replay-key -> response map.

    This is the one serialization the recorder (:func:`record`, :func:`merge_responses`) writes
    with, so a recipe's ``build_fixtures.py`` output can be compared byte for byte against it.
    Only the top-level keys are sorted; each response keeps the field order
    ``DecisionResult.to_dict()`` emits (``json.dumps(..., sort_keys=True)`` would also sort every
    nested dict and so disagree). Indent is 2 spaces, non-ASCII stays UTF-8, and the text ends
    with one LF. Write it with LF line endings (``newline="\\n"``) so Windows adds no carriage returns.

    It returns text and writes nothing. Recipes use it in ``tests/test_build_fixtures.py`` to
    assert the committed file is what the recorder would write.
    """
    return json.dumps(dict(sorted(data.items())), indent=2, ensure_ascii=False) + "\n"


# Transitional alias for the old private name, for code outside recipes/ (tests/test_live.py
# pins it as the same object). No recipe may use it: tests/test_no_private_shared_names.py
# fails one that does. Remove it once nothing outside this file's own tests imports it.
_dump = dump_responses


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".responses-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def merge_responses(
    path: str | os.PathLike[str],
    additions: Mapping[str, Mapping[str, Any]],
    *,
    overwrite: bool = False,
) -> tuple[list[str], list[str]]:
    """Merge stored responses into a ``{replay_key: stored_response}`` file.

    Returns ``(written, unchanged)`` key lists. A key already present with a different
    response raises ``RecordConflict`` unless ``overwrite`` is true; an identical one is left
    as is. The merged set must still load as a ``ReplayBackend`` (one source, one model),
    otherwise ``RecordConflict`` explains why and nothing is written. The write is atomic.
    """
    target = Path(path)
    merged = _load_responses(target)
    written: list[str] = []
    unchanged: list[str] = []
    for key, stored in additions.items():
        stored = json.loads(json.dumps(stored))
        if key in merged and merged[key] != stored:
            if not overwrite:
                raise RecordConflict(
                    f"{target} already holds a different response for replay key {key}. "
                    "Pass overwrite=True to replace it, or record to a new file."
                )
        if key in merged and merged[key] == stored:
            unchanged.append(key)
            continue
        merged[key] = stored
        written.append(key)
    try:
        ReplayBackend(merged)
    except FixtureError as exc:
        raise RecordConflict(f"the merged responses would not load for replay: {exc}") from None
    if written:
        _write_atomic(target, dump_responses(merged))
    return written, unchanged


@dataclass(frozen=True)
class RecordReport:
    """What ``record`` did. ``requests`` is the number of live attempts the backend made."""

    path: Path
    written: tuple[str, ...]
    skipped: tuple[str, ...]
    unchanged: tuple[str, ...]
    requests: int
    model: str | None
    ledger_path: Path | None = None


def _keep_paid_response(
    exc: RecordConflict, target: Path, key: str, result: DecisionResult
) -> RecordConflict:
    """Save a response that could not be merged (alias moved, answer differs) beside the file.

    The name ``<stem>.drift-<returned model><suffix>`` is deliberately not a fixture name: the
    fixture validator flags it as a stray file, which is the signal for the author to deal with it.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", result.model)
    side = target.with_name(f"{target.stem}.drift-{safe}{target.suffix}")
    saved: Path | None = None
    try:
        merge_responses(side, {key: result.to_dict()}, overwrite=False)
        saved = side
        note = f" The response was paid for, so it was kept in {side} (nothing else changed)."
    except Exception as inner:
        note = f" Keeping it in {side} also failed ({type(inner).__name__}); it is on .result."
    err = RecordConflict(f"{exc}{note}")
    err.result = result
    err.saved_to = saved
    return err


def record(
    backend: LiveBackend,
    requests: Iterable[
        tuple[Any, Mapping[str, Question]] | tuple[Any, Mapping[str, Question], Assets]
    ],
    responses_path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    ledger_path: str | os.PathLike[str] | None = None,
) -> RecordReport:
    """Run request pairs or ``(state, questions, assets)`` triples and record the responses.

    ``responses_path`` is the recipe's responses file in the ``ReplayBackend.from_json``
    format ``{replay_key: stored_response}`` (the caller decides the name and folder). Each
    response is merged and written as soon as it arrives, so a failure later in the run keeps
    what was already paid for. A key already in the file is skipped without a call unless
    ``overwrite=True``, in which case the new response replaces it. A response that fails
    answer validation raises ``LiveResponseError`` naming the question and field; nothing
    is loosened.

    ``ledger_path`` optionally writes a sidecar with one line per call made to ``decide`` here:
    a call that produced a response, and a call that raised, including one refused before
    anything was sent, which spends nothing (``request_id`` is not part of the stored-response
    format, so it lives there). A request that fails validation never becomes a ``decide`` call:
    ``record`` raises before any call and writes no line for it. A success is
    ``{replay_key: {status: "recorded", request_id, model, date, input_tokens, output_tokens,
    latency_seconds, experimental_headers, attempts, retried}}``, plus ``images`` and
    ``distinct_images`` (counts only) when the call carried image assets. A call that produced nothing to record
    (``invalid_response``, ``error``, ``timeout``, ``budget_stopped``) is
    ``{replay_key + "!failed-N": {status, error_type, http_status, request_id, model, date,
    latency_seconds, experimental_headers, attempts, retried}}`` with no image counts, written
    before the error is re-raised. A ``decide`` call refused before anything was sent
    (``ImageRequestTooLarge``, ``LiveConfigError``) is ``status: "error"`` with ``error_type``
    the exception's class name and ``attempts`` 0.
    ``attempts`` is the HTTP attempts that call spent (0 when nothing was sent) and ``retried``
    lists ``{error_type, http_status, request_id, latency_seconds, experimental_headers}`` for each
    failed attempt it retried past, on both kinds of line. ``latency_seconds`` is the wall-clock time of one HTTP
    attempt (see ``LiveBackend``): on a ``recorded`` line the attempt that produced the response,
    on a failed line the attempt that ended the call (null when that call sent nothing), and
    null wherever the clock gave no usable reading. It lives only in this ledger, never in the
    responses file or a replay key. Re-recording a key with ``overwrite=True`` keeps the earlier
    ``recorded`` entry under ``superseded``. A ``ledger_path`` inside a ``fixtures/`` directory,
    or the same file as ``responses_path``, is refused with ``ValueError`` before any call.
    """
    target = Path(responses_path)
    out_ledger = Path(ledger_path) if ledger_path is not None else None
    if out_ledger is not None:
        _refuse_fixtures_dir(out_ledger)
        _refuse_same_file(out_ledger, target)
    before = backend.requests_made
    existing = set(_load_responses(target))
    written: list[str] = []
    skipped: list[str] = []
    unchanged: list[str] = []
    wrote_ledger = False
    seen: set[str] = set()
    for request in requests:
        if len(request) == 2:
            state, questions = request
            assets = None
        elif len(request) == 3:
            state, questions, assets = request
        else:
            raise ValueError(
                "record requests must be (state, questions) or (state, questions, assets)"
            )
        key = replay_key(state, questions, assets=assets)
        if key in seen:
            continue
        seen.add(key)
        if key in existing and not overwrite:
            skipped.append(key)
            continue
        attempts_before = backend.requests_made
        try:
            result = (
                backend.decide(state, questions)
                if assets is None
                else backend.decide(state, questions, assets=assets)
            )
        except Exception as exc:
            # Any Exception from decide gets a ledger line (when ledger_path is set), even when it
            # produced nothing to record and even when nothing was sent.
            if out_ledger is not None:
                _ledger_failure(
                    out_ledger, key, exc, backend, backend.requests_made - attempts_before
                )
                wrote_ledger = True
            raise
        rec = backend.records[-1]
        # The call is paid for: record its request id first, then the response.
        if out_ledger is not None:
            old = _load_responses(out_ledger)
            line: dict[str, Any] = {
                "status": "recorded",
                "request_id": rec.request_id,
                "model": rec.model,
                "date": rec.date,
                "input_tokens": rec.usage.input_tokens,
                "output_tokens": rec.usage.output_tokens,
                "latency_seconds": rec.latency_seconds,
                "experimental_headers": (
                    None if rec.experimental_headers is None else dict(rec.experimental_headers)
                ),
                "attempts": backend.requests_made - attempts_before,
                "retried": list(backend.last_retried),
            }
            if rec.images:
                # Beside the token fields; omitted for a text-only call so its line is unchanged.
                line["images"] = rec.images
                line["distinct_images"] = rec.distinct_images
            previous = old.get(key)
            if isinstance(previous, dict):
                # A paid call is never forgotten: an earlier entry for this key moves to history.
                history = list(previous.get("superseded") or [])
                history.append({k: v for k, v in previous.items() if k != "superseded"})
                line["superseded"] = history
            old[key] = line
            _write_atomic(out_ledger, dump_responses(old))
            wrote_ledger = True
        try:
            w, u = merge_responses(target, {key: result.to_dict()}, overwrite=overwrite)
        except RecordConflict as exc:
            raise _keep_paid_response(exc, target, key, result) from None
        written += w
        unchanged += u
        existing.add(key)
    return RecordReport(
        target,
        tuple(written),
        tuple(skipped),
        tuple(unchanged),
        backend.requests_made - before,
        backend.model if backend.records else None,
        out_ledger if wrote_ledger else None,
    )


def _refuse_fixtures_dir(path: Path) -> None:
    """The sidecar is not a fixture: the fixture validator rejects stray files in ``fixtures/``."""
    if any(part.lower() == "fixtures" for part in path.resolve().parent.parts):
        raise ValueError(
            f"ledger_path {str(path)!r} is inside a fixtures/ directory. The sidecar holds request "
            "ids and failed attempts, not fixtures, and the fixture validator rejects stray files "
            "there. Put it elsewhere (for example next to the recipe, outside fixtures/)."
        )


def _refuse_same_file(ledger: Path, responses: Path) -> None:
    """The sidecar must not be the responses file (it would write lines into the fixture)."""
    same = ledger.resolve() == responses.resolve()
    if not same and ledger.exists() and responses.exists():
        same = os.path.samefile(ledger, responses)
    if same:
        raise ValueError(
            f"ledger_path {str(ledger)!r} is the same file as responses_path. The sidecar holds "
            "request ids and failed attempts, not responses; use a separate file."
        )


def _ledger_failure(
    ledger: Path, key: str, exc: Exception, backend: LiveBackend, attempts: int
) -> None:
    """Add a sidecar line for a ``decide`` call that produced no response to record.

    The line is stored under ``<replay key>!failed-<n>`` so it never replaces the entry of an
    earlier successful call for the same key.
    """
    if isinstance(exc, BudgetExceeded):
        kind = "budget_stopped"
    elif isinstance(exc, LiveResponseError):
        kind = "invalid_response"
    elif isinstance(exc, LiveCallError):
        kind = "timeout" if exc.error_type.endswith("TimeoutError") else "error"
    else:
        kind = "error"
    old = _load_responses(ledger)
    n = 1
    while f"{key}!failed-{n}" in old:
        n += 1
    old[f"{key}!failed-{n}"] = {
        "status": kind,
        "error_type": getattr(exc, "error_type", "") or type(exc).__name__,
        "http_status": getattr(exc, "status", None),
        "request_id": getattr(exc, "request_id", None),
        "model": backend.requested_model,
        "date": backend._today(),
        "latency_seconds": getattr(exc, "latency_seconds", None),
        "experimental_headers": dict(getattr(exc, "experimental_headers", {})),
        "attempts": attempts,
        "retried": list(backend.last_retried),
    }
    _write_atomic(ledger, dump_responses(old))


@dataclass(frozen=True)
class LedgerLatency:
    """The measured latency a ``record`` ledger holds for one replay key.

    ``latency_seconds`` is the wall-clock time of the HTTP attempt that produced the recorded
    response, ``date`` is the UTC date of that call (the capture date) and ``model`` is the
    model string the API returned. ``latency_seconds`` is ``None`` when the line holds no
    latency (a ledger written before latency was captured, or an unusable clock reading), so the
    capture date and model are still available.
    """

    latency_seconds: float | None
    date: str
    model: str


def load_ledger_latency(
    ledger_path: str | os.PathLike[str], replay_key: str, *, result: Any = None
) -> LedgerLatency | None:
    """Read the measured latency of one recorded call from a ``record`` sidecar ledger.

    Returns ``None`` when the ledger holds the key but has no ``recorded`` line under it (only
    ``!failed-N`` lines). Otherwise returns the line's ``LedgerLatency``, whose
    ``latency_seconds`` is ``None``, meaning "not measured", when the line has no latency (null,
    or missing as in a ledger written before latency was captured). Only the line stored under
    the key itself is read: a ``!failed-N`` line, a ``superseded`` entry and the elapsed time of
    a replay are never used.

    Raises ``FileNotFoundError`` when ``ledger_path`` does not exist; ``KeyError`` when the ledger
    has no line at all for ``replay_key`` (neither the key nor a ``!failed-N`` line for it), which
    is a wrong ledger file or a stale key rather than a call that was not measured; and
    ``ValueError`` when a ``recorded`` line lacks a ``YYYY-MM-DD`` ``date`` or a text ``model``, or
    holds a latency that is not a finite, non-negative number.

    Pass the ``DecisionResult`` replayed for the key as ``result`` to check that the ledger line
    describes that response: the result must contain at least one recorded answer, the line's
    ``model`` must equal ``result.model`` and its ``date`` the date of the result's recorded
    answers, otherwise ``ValueError`` (an old ledger kept after the response was recorded again).
    An answer missing provenance raises ``TypeError``. The check runs whether or not the line
    holds a latency. Two recordings of one request with the same model on the same day share a
    replay key and cannot be
    told apart, so keep one ledger per arm. Pass
    the latency to ``vision.run_record`` as ``measured_latency_seconds`` with ``capture_date=``
    the returned ``date``.
    """
    if type(replay_key) is not str:
        raise TypeError("replay_key must be a str")
    return load_ledger_latencies(ledger_path, (replay_key,), results={replay_key: result})[
        replay_key
    ]


def load_ledger_latencies(
    ledger_path: str | os.PathLike[str],
    replay_keys: Iterable[str],
    *,
    results: Mapping[str, Any] | None = None,
) -> dict[str, LedgerLatency | None]:
    """Read selected keys from one parsed ledger snapshot, in caller order.

    ``replay_keys`` is an iterable of unique strings, not a single string. Duplicate requested
    keys raise ``ValueError``. ``results`` is an optional mapping from selected keys to the
    results to cross-check, with the same model/date/provenance rules as
    :func:`load_ledger_latency`. Missing results or explicit ``None`` skip that cross-check;
    a results key outside the selection raises ``ValueError``.

    The whole file is parsed exactly once per invocation, even for an empty selection. JSON
    decoding errors, duplicate keys anywhere in the file, and a non-object top level are
    refused. Python's decoder accepts non-standard NaN/Infinity constants; numeric validation
    rejects them only in selected current entries, not in unselected or historical values.
    Semantic validation applies only to selected current entries: an unknown key raises
    ``KeyError``; failed-only/non-recorded entries return ``None``; a malformed recorded entry
    raises rather than supplying a partial return value. Null/missing latency retains the
    recorded date/model. Superseded and retried timings never substitute for the current line.
    No parsed data is cached between invocations; call again to read a newer snapshot.
    """
    if isinstance(replay_keys, (str, bytes)):
        raise TypeError("replay_keys must be an iterable of strings, not a single string")
    keys = tuple(replay_keys)
    if any(type(key) is not str for key in keys):
        raise TypeError("each replay key must be a str")
    if len(set(keys)) != len(keys):
        raise ValueError("replay_keys must not contain duplicate keys")
    if results is not None and not isinstance(results, Mapping):
        raise TypeError("results must be a mapping of selected replay keys to results")
    checked_results = dict(results) if results is not None else {}
    if any(type(key) is not str for key in checked_results):
        raise TypeError("each results key must be a str")
    if checked_results.keys() - set(keys):
        raise ValueError("results keys must be selected replay keys")
    path = Path(ledger_path)
    if not path.exists():
        raise FileNotFoundError(f"no ledger file at {path}")
    ledger = _load_responses(path)
    return {key: _ledger_latency(path, ledger, key, checked_results.get(key)) for key in keys}


def _ledger_latency(
    path: Path, ledger: Mapping[str, Any], replay_key: str, result: Any
) -> LedgerLatency | None:
    """Apply the single-key contract to an already parsed snapshot."""
    line = ledger.get(replay_key)
    if line is None and not any(key.startswith(replay_key + "!failed-") for key in ledger):
        raise KeyError(f"{path} has no line for replay key {replay_key}")
    if not isinstance(line, dict) or line.get("status") != "recorded":
        return None
    date, model = line.get("date"), line.get("model")
    if not (is_iso_date(date) and isinstance(model, str) and model):
        raise ValueError(
            f"{path}: the recorded line for {replay_key} needs a YYYY-MM-DD date and a text model"
        )
    if result is not None:
        if getattr(result, "model", None) != model:
            raise ValueError(
                f"{path}: the ledger line for {replay_key} was recorded with {model!r}, but the "
                f"result is from {getattr(result, 'model', None)!r}; the ledger does not describe "
                "this response"
            )
        if type(result) is DecisionResult:
            recorded_date = result.recorded_date
            if recorded_date is None:
                raise ValueError("result must contain at least one recorded answer with provenance")
            dates = {recorded_date}
        else:
            dates = recorded_answer_dates(result)
        if dates != {date}:
            raise ValueError(
                f"{path}: the ledger line for {replay_key} is dated {date}, but the result's "
                f"recorded answers are dated {sorted(dates)}; the ledger does not describe this "
                "response"
            )
    seconds = line.get("latency_seconds")
    if seconds is None:
        return LedgerLatency(None, date, model)
    try:
        if type(seconds) not in (int, float):
            raise ValueError("not a JSON number")
        seconds = finite_number(seconds, "latency_seconds")
    except ValueError:
        raise ValueError(
            f"{path}: latency_seconds for {replay_key} must be a finite, non-negative number"
        ) from None
    return LedgerLatency(seconds, date, model)


def live_backend_from_env(
    *, model: str | None = None, images: bool = False, long_context: bool = False, **_ignored: Any
) -> LiveBackend:
    """Build the backend ``get_backend`` returns under ``JEV_COOKBOOK_LIVE=1``.

    An explicit ``model`` takes precedence over ``JEV_COOKBOOK_LIVE_MODEL``; one must be set.
    ``JEV_COOKBOOK_LIVE_MAX_REQUESTS``
    optionally sets the budget (default 25). ``fixtures``/``script`` arguments are ignored in
    live mode: the same notebook code runs, and the backend is the only thing that changes.
    """
    if model is None:
        model = os.environ.get(MODEL_ENV, "").strip()
    if not model:
        raise LiveConfigError(
            f"{MODEL_ENV} is not set. The model is chosen explicitly for every live run: set it "
            "to a versioned ID such as jev-1.13.0 (pinned) or an alias such as jev-latest "
            "(moves when a new release ships), or construct LiveBackend(model=...) yourself."
        )
    raw = os.environ.get(MAX_REQUESTS_ENV, "").strip()
    try:
        budget = int(raw) if raw else DEFAULT_MAX_REQUESTS
    except ValueError:
        raise LiveConfigError(f"{MAX_REQUESTS_ENV} must be a whole number, got {raw!r}") from None
    if budget < 1:
        raise LiveConfigError(f"{MAX_REQUESTS_ENV} must be at least 1, got {budget}")
    return LiveBackend(model, max_requests=budget, images=images, long_context=long_context)
