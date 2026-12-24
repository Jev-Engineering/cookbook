"""Live selection through the recipes' own code, with the HTTP layer mocked (#913).

No test here reaches the TypeSafe API, reads a real key or imports the SDK: the SDK import is
replaced by a fake module, every client is a ``FakeClient``, and the recipes that must stay
offline are run cell by cell with the live switch on and a spy on the live constructor.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from jev_cookbook import (
    Box,
    BudgetExceeded,
    Choice,
    LiveBackend,
    LiveConfigError,
    Noul,
    ReplayBackend,
    Score,
    ScriptedBackend,
    backends,
    get_backend,
)
from jev_cookbook import live as live_module
from tests import test_live as tl
from tests import test_multimodal_backends as tmb

BOX_IMAGE = tmb.REF  # the asset key; a Box question must reference it in its text

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "recipes"
LIVE_ENV = (
    "JEV_COOKBOOK_LIVE",
    "TYPESAFE_API_KEY",
    "JEV_COOKBOOK_LIVE_MODEL",
    "JEV_COOKBOOK_LIVE_MAX_REQUESTS",
)
DUMMY_KEY = "-".join(["dummy", "not", "a", "key", "y" * 10])  # never a real credential


@pytest.fixture
def env(monkeypatch):
    for name in LIVE_ENV + ("TYPESAFE_BASE_URL",):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def fake_sdk(monkeypatch):
    """The SDK module the live path imports, replaced by a stand-in: the test's own FakeClient is
    the only client, so CI shards without the optional extra run these tests too."""
    box = {"client": tl.FakeClient()}
    module = types.SimpleNamespace(
        TypeSafeClient=lambda **kwargs: box["client"],
        RetryPolicy=lambda **kwargs: kwargs,
        Image=lambda data: data,
    )
    monkeypatch.setattr(live_module, "_import_sdk", lambda: module)
    return box


def live_env(monkeypatch, model="jev-1.14.0", cap=None):
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY_KEY)
    monkeypatch.setenv("JEV_COOKBOOK_LIVE_MODEL", model)
    if cap is not None:
        monkeypatch.setenv("JEV_COOKBOOK_LIVE_MAX_REQUESTS", str(cap))


def no_sdk(monkeypatch):
    """Any attempt to build the real SDK client fails the test."""

    def refuse():
        raise AssertionError("the SDK was imported; a test must not reach the live client")

    monkeypatch.setattr(live_module, "_import_sdk", refuse)


def recipe_fixture(slug):
    return RECIPES / slug / "fixtures" / "responses.json"


# -- defaults: fixtures and scripts, with or without a key -----------------------------------


def test_fixture_default_is_offline_even_with_a_key_present(env):
    env.setenv("TYPESAFE_API_KEY", DUMMY_KEY)
    no_sdk(env)
    backend = get_backend(fixtures=recipe_fixture("01-sentiment-classification"))
    assert isinstance(backend, ReplayBackend)
    assert not isinstance(backend, LiveBackend)


def test_script_default_is_offline_even_with_a_key_present(env):
    env.setenv("TYPESAFE_API_KEY", DUMMY_KEY)
    no_sdk(env)
    backend = get_backend(script=lambda state, questions, rng: {})
    assert isinstance(backend, ScriptedBackend)


def test_a_key_alone_never_starts_inference(env):
    env.setenv("TYPESAFE_API_KEY", DUMMY_KEY)
    env.setenv("JEV_COOKBOOK_LIVE_MODEL", "jev-1.14.0")
    no_sdk(env)
    assert not isinstance(
        get_backend(fixtures=recipe_fixture("01-sentiment-classification")), LiveBackend
    )


# -- live selection: what get_backend builds, and what it refuses ---------------------------


def test_text_selection_builds_a_live_backend_on_the_env_model(env, fake_sdk):
    live_env(env, model="jev-1.13.0")
    backend = get_backend(fixtures=recipe_fixture("01-sentiment-classification"))
    assert isinstance(backend, LiveBackend)
    assert backend.requested_model == "jev-1.13.0"
    assert backend.requests_remaining == 25


def test_an_explicit_model_wins_over_the_environment(env, fake_sdk):
    live_env(env, model="jev-1.13.0")
    backend = get_backend(
        fixtures=recipe_fixture("01-sentiment-classification"), model="jev-1.14.0"
    )
    assert backend.requested_model == "jev-1.14.0"


@pytest.mark.parametrize("raw", ["", "   "])
def test_a_blank_model_is_refused_before_any_call(env, raw):
    live_env(env, model=raw)
    with pytest.raises(LiveConfigError, match="JEV_COOKBOOK_LIVE_MODEL"):
        get_backend(fixtures=recipe_fixture("01-sentiment-classification"))


@pytest.mark.parametrize("raw", ["abc", "0", "-3"])
def test_an_invalid_cap_is_refused(env, raw):
    live_env(env, cap=raw)
    with pytest.raises(LiveConfigError):
        get_backend(fixtures=recipe_fixture("01-sentiment-classification"))


def test_missing_sdk_is_named_through_get_backend(env, monkeypatch):
    live_env(env)
    monkeypatch.setitem(sys.modules, "typesafe_sdk", None)  # import raises ImportError
    with pytest.raises(LiveConfigError, match=r"\[live\]"):
        get_backend(fixtures=recipe_fixture("01-sentiment-classification")).decide(
            {"document": "x"}, {"tone": Choice(criteria={"a": None, "b": None})}
        )


def test_a_box_question_refuses_every_model_but_the_pinned_one(fake_sdk):
    client = tl.FakeClient()
    questions = {
        "where": Box(instructions=f"Where is {BOX_IMAGE}?"),
        "tone": Choice(criteria={"a": None, "b": None}),
    }
    for model in ("jev-latest", "jev-preview", "jev-1.13.0"):
        backend = LiveBackend(model, client=client, images=True)
        with pytest.raises(LiveConfigError, match="jev-1.14.0"):
            backend.decide({"document": "x"}, questions, assets=tmb.image_assets())
    assert client.calls == [], "a refused Box question must send nothing"


def test_a_box_question_needs_the_images_flag_before_anything_is_sent(fake_sdk):
    client = tl.FakeClient()
    questions = {"where": Box(instructions=f"Where is {BOX_IMAGE}?")}
    with pytest.raises(LiveConfigError, match="images"):
        LiveBackend("jev-1.14.0", client=client).decide(
            {"document": "x"}, questions, assets=tmb.image_assets()
        )
    assert client.calls == []


def test_a_box_question_with_images_and_the_pin_sends_the_images_header(fake_sdk):
    client = tl.FakeClient(tl.ApiError(400, "stop after the header is seen"))
    backend = LiveBackend("jev-1.14.0", client=client, images=True, max_retries=0)
    with pytest.raises(tl.LiveCallError):
        backend.decide(
            {"document": "x"},
            {"where": Box(instructions=f"Where is {BOX_IMAGE}?")},
            assets=tmb.image_assets(),
        )
    assert len(client.calls) == 1
    assert client.calls[0]["extra_headers"] == {"TypeSafe-Danger-Zone-Images": "true"}


def test_long_context_sends_its_header_on_every_request():
    client = tl.FakeClient(tl.Resp(tl.api_body()))
    backend = LiveBackend("jev-1.13.0", client=client, long_context=True)
    backend.decide(tl.STATE, tl.QUESTIONS)
    assert client.calls[0]["extra_headers"] == {"TypeSafe-Danger-Zone-Long-Context": "true"}
    assert backend.records[-1].experimental_headers == {"TypeSafe-Danger-Zone-Long-Context": "true"}


def test_text_only_requests_send_no_experimental_header():
    client = tl.FakeClient(tl.Resp(tl.api_body()))
    backend = LiveBackend("jev-1.13.0", client=client)
    backend.decide(tl.STATE, tl.QUESTIONS)
    assert "extra_headers" not in client.calls[0] or client.calls[0]["extra_headers"] == {}
    assert backend.records[-1].experimental_headers == {}


def test_alternate_answers_come_from_the_client_not_from_a_fixture():
    other = tl.api_body(
        model="jev-1.14.0",
        noul=0.02,
        tone=tl.ChoiceAnswer.from_probabilities({"calm": 0.9, "angry": 0.1}, tl.SYN),
    )
    backend = LiveBackend("jev-latest", client=tl.FakeClient(tl.Resp(other)), today=lambda: tl.DAY)
    result = backend.decide(tl.STATE, tl.QUESTIONS)
    assert result.model == "jev-1.14.0"
    assert backend.model == "jev-1.14.0"
    assert result.answers["billing"].noul < 0.5


def test_a_low_budget_stops_before_a_retry_is_sent():
    client = tl.FakeClient(tl.ApiError(503, "busy"), tl.Resp(tl.api_body()))
    backend = LiveBackend(
        "jev-1.13.0", client=client, max_requests=1, max_retries=2, sleep=lambda s: None
    )
    with pytest.raises(BudgetExceeded):
        backend.decide(tl.STATE, tl.QUESTIONS)
    assert len(client.calls) == 1, "the cap must stop the run before the second attempt"
    assert backend.requests_remaining == 0


# -- the saved comparison lanes stay offline with the live switch on -------------------------

SAVED_CASES = {
    # slug: (the model the live arm is built with, or None for the environment; saved-lane labels)
    "50-model-comparison-and-calibration": (
        None,
        {"atlas-compact", "northstar-7b"},
    ),  # no pin: the env model applies
    "96-multilingual-visual-instruction-verification": ("jev-1.14.0", {"jev-1-13-saved"}),
    "98-long-context-versus-focused-context-evaluation": ("jev-1.14.0", {"saved"}),
}


def run_notebook(recipe: Path, monkeypatch):
    """Run the notebook's code cells in this process, from its own folder, as the kernel would."""
    nb = json.loads((recipe / "notebook.ipynb").read_text("utf-8"))
    monkeypatch.chdir(recipe)
    monkeypatch.syspath_prepend(str(recipe))
    monkeypatch.delitem(sys.modules, "helpers", raising=False)
    namespace = {"__name__": "__main__"}
    try:
        for cell in nb["cells"]:
            if cell.get("cell_type") == "code":
                source = "".join(cell["source"])
                exec(compile(source, f"{recipe.name}:cell", "exec"), namespace)
    finally:
        sys.modules.pop("helpers", None)
    return namespace


@pytest.mark.parametrize("slug", sorted(SAVED_CASES))
def test_saved_lanes_stay_offline_with_live_mode_enabled(slug, env, capsys):
    expected_model, saved_labels = SAVED_CASES[slug]
    recipe = RECIPES / slug
    live_env(env, model="jev-1.13.0")
    no_sdk(env)
    built = []

    def spy_live(**kwargs):
        # The live-capable arm only. It answers from the recipe's own fixtures here, because no
        # test may reach the service; what matters is which arm reaches this constructor.
        built.append(kwargs)
        fixtures = kwargs["fixtures"]
        if isinstance(fixtures, (str, Path)):
            return ReplayBackend.from_json(Path(fixtures))
        return ReplayBackend(fixtures)

    env.setattr(backends, "_make_live_backend", spy_live)
    run_notebook(recipe, env)
    assert len(built) == 1, f"{slug}: exactly one live-capable get_backend call, saw {len(built)}"
    assert built[0].get("model") == expected_model
    out = capsys.readouterr()
    audits = [
        json.loads(line.split(" ", 1)[1])
        for line in out.out.splitlines()
        if line.startswith("JEV_REQUEST_AUDIT ")
    ]
    assert audits, f"{slug}: the notebook printed no request audit"
    lanes = {b["label"]: b for b in audits[-1]["backends"]}
    replay_only = {label for label, b in lanes.items() if b.get("replay_only")}
    assert replay_only == saved_labels, (
        f"{slug}: declared replay-only lanes in the run are {sorted(replay_only)}"
    )
    assert "Traceback" not in out.err


# -- the executor removes live configuration from the kernel's environment -------------------


def load_executor():
    spec = importlib.util.spec_from_file_location(
        "execute_notebook_for_tests", ROOT / "tools" / "execute_notebook.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_executor_strips_every_live_setting_from_the_kernel_environment():
    executor = load_executor()
    shell = {
        "PATH": "/usr/bin",
        "JEV_COOKBOOK_LIVE": "1",
        "JEV_COOKBOOK_LIVE_MODEL": "jev-1.14.0",
        "JEV_COOKBOOK_LIVE_MAX_REQUESTS": "400",
        "TYPESAFE_API_KEY": DUMMY_KEY,
        "TYPESAFE_BASE_URL": "https://example.invalid",
        "jev_cookbook_live": "1",  # lower-case spelling is still a live switch
    }
    kernel = executor.offline_environment(shell)
    assert kernel == {"PATH": "/usr/bin"}
    assert not [k for k in kernel if k.upper().startswith(executor.SCRUBBED_PREFIXES)]
    assert shell["JEV_COOKBOOK_LIVE"] == "1", "the caller's own environment must not change"


# -- the options reach the live backend through get_backend, not only LiveBackend (#913) -----

IMAGE_REF = tmb.REF


def image_questions():
    return {
        "billing": Noul(instructions=f"Does {IMAGE_REF} show a charge?"),
        "tone": Choice(
            criteria={"calm": None, "angry": None}, instructions=f"Tone of {IMAGE_REF}?"
        ),
        "urgency": Score(
            criteria=["can wait", "today"], instructions=f"How urgent is {IMAGE_REF}?"
        ),
    }


def test_get_backend_images_sends_the_images_header_only(env, fake_sdk):
    live_env(env, model="jev-1.13.0")
    client = tl.FakeClient(tl.Resp(tl.api_body(model="jev-1.13.0")))
    fake_sdk["client"] = client
    backend = get_backend(fixtures=recipe_fixture("01-sentiment-classification"), images=True)
    backend.decide({"document": "x"}, image_questions(), assets=tmb.image_assets())
    assert len(client.calls) == 1
    assert client.calls[0]["extra_headers"] == {"TypeSafe-Danger-Zone-Images": "true"}


def test_get_backend_images_and_long_context_send_both_headers(env, fake_sdk):
    live_env(env, model="jev-1.13.0")
    client = tl.FakeClient(tl.Resp(tl.api_body(model="jev-1.13.0")))
    fake_sdk["client"] = client
    backend = get_backend(
        fixtures=recipe_fixture("01-sentiment-classification"), images=True, long_context=True
    )
    backend.decide({"document": "x"}, image_questions(), assets=tmb.image_assets())
    assert len(client.calls) == 1
    assert client.calls[0]["extra_headers"] == {
        "TypeSafe-Danger-Zone-Images": "true",
        "TypeSafe-Danger-Zone-Long-Context": "true",
    }


def test_get_backend_box_with_an_image_sends_the_images_header(env, fake_sdk):
    live_env(env, model="jev-1.14.0")
    client = tl.FakeClient(tl.ApiError(400, "stop once the request has been seen"))
    fake_sdk["client"] = client
    backend = get_backend(fixtures=recipe_fixture("80-game-hud-perception"), images=True)
    with pytest.raises(tl.LiveCallError):
        backend.decide(
            {"document": "x"},
            {"where": Box(instructions=f"Where is {IMAGE_REF}?")},
            assets=tmb.image_assets(),
        )
    assert len(client.calls) == 1
    assert client.calls[0]["extra_headers"] == {"TypeSafe-Danger-Zone-Images": "true"}


def test_get_backend_long_context_alone_sends_only_its_header(env, fake_sdk):
    live_env(env, model="jev-1.13.0")
    client = tl.FakeClient(tl.Resp(tl.api_body(model="jev-1.13.0")))
    fake_sdk["client"] = client
    backend = get_backend(fixtures=recipe_fixture("01-sentiment-classification"), long_context=True)
    backend.decide(tl.STATE, tl.QUESTIONS)
    assert len(client.calls) == 1
    assert client.calls[0]["extra_headers"] == {"TypeSafe-Danger-Zone-Long-Context": "true"}
