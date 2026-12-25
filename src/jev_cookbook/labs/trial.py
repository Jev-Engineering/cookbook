"""Small, inspectable request traces shared by the decision labs."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from typing import Any

from PIL import Image

from jev_cookbook import Backend, DecisionResult, Question, ScriptedBackend
from jev_cookbook.backends import Assets, ScriptFn
from jev_cookbook.synthetic_images import encode_png
from jev_cookbook.vision import image_reference, validate_image_asset


def picture(image: Image.Image) -> dict[str, str]:
    """Encode a generated RGB image as a validated, in-memory Jev asset."""
    asset = {
        "type": "image",
        "format": "png",
        "data_base64": b64encode(encode_png(image)).decode("ascii"),
    }
    validate_image_asset(asset)
    return asset


Observer = Callable[[Any, Mapping[str, Question], Assets | None, Mapping[str, str]], None]
# Per context, so concurrent previews (threads or tasks) never see each other's observers.
_OBSERVERS: ContextVar[tuple[Observer, ...]] = ContextVar("lab_observers", default=())


@contextmanager
def observe_requests(observer: Observer) -> Iterator[None]:
    """Show each request to ``observer`` before it is answered, while the block runs.

    The lab preview uses this to read the raw state, questions and images of a scripted run.
    Nothing is added to the trace or the returned evidence, so scripted outputs are unchanged.
    """
    token = _OBSERVERS.set((*_OBSERVERS.get(), observer))
    try:
        yield
    finally:
        _OBSERVERS.reset(token)


class Trial:
    """Run a script by default. Keep the decisions separate from the lab's actions."""

    def __init__(self, backend: Backend | None, script: ScriptFn) -> None:
        self.backend = ScriptedBackend(script) if backend is None else backend
        self.trace: list[dict[str, Any]] = []

    @property
    def calls(self) -> int:
        """Count successful decisions, including those with several questions."""
        return len(self.trace)

    def decide(
        self,
        state: Any,
        questions: Mapping[str, Question],
        *,
        assets: Assets | None = None,
        describe: Mapping[str, str] | None = None,
    ) -> DecisionResult:
        """Record a snapshot so later edits to a cart or queue cannot change its history.

        ``describe`` maps an image reference to a plain-text description of what it shows and
        where it sits in the full image. Only the preview reads it; it is never sent or traced.
        """
        request = {
            "state": deepcopy(state),
            "questions": deepcopy({name: q.to_dict() for name, q in questions.items()}),
            "assets": {name: image_reference(asset) for name, asset in (assets or {}).items()},
        }
        for observer in _OBSERVERS.get():
            observer(deepcopy(state), questions, assets, dict(describe or {}))
        result = self.backend.decide(state, questions, assets=assets)
        self.trace.append({**request, "result": result.to_dict()})
        return result

    def finish(self, outcome: str, **details: Any) -> dict[str, Any]:
        """Return the action and its supporting evidence, without embedding image bytes."""
        return {
            "mode": self.backend.mode,
            "calls": self.calls,
            "trace": self.trace.copy(),
            "outcome": outcome,
            "details": details,
        }
