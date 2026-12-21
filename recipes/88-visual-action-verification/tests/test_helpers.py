"""Policy, sampling, composition, pixel baseline and replay identity tests."""

import ast
import copy
import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import (
    AuditedBackend,
    DecisionResult,
    NoulAnswer,
    Provenance,
    ReplayBackend,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    select_confidence_threshold,
    transition_metrics,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.frames import frame_intervals
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import resolve_asset_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
# The notebook's code cells in order, by the semantic ids the recipe contract names.
CODE_CELLS = (
    "setup",
    "state",
    "questions",
    "answer",
    "python-rule",
    "gate-effect",
    "python-routing",
    "evaluation-test",
    "evaluation-matrix",
    "evaluation-error",
    "measured",
    "audit",
)


@pytest.fixture(autouse=True)
def _in_recipe_dir(monkeypatch):
    # verify, log_outcome, log_demos and baseline without recipe_dir resolve asset paths from
    # the working directory, as the notebook does when it runs beside its fixtures.
    monkeypatch.chdir(RECIPE)


def examples():
    return load_inputs(RECIPE)


def example(ident):
    return next(e for e in examples() if e.id == ident)


def fields(ident="t01"):
    return copy.deepcopy(dict(example(ident).fields))


def result(intended_after, intended_before, other_change, area_hidden):
    values = (intended_after, intended_before, other_change, area_hidden)
    return DecisionResult(
        {
            name: NoulAnswer(p, Provenance.synthetic())
            for name, p in zip(helpers.QUESTION_NAMES, values, strict=True)
        },
        "synthetic",
    )


def raw_result(**overrides):
    """A plain mapping of answer-like objects, so malformed values can reach the helpers."""
    values = dict(intended_after=0.9, intended_before=0.1, other_change=0.1, area_hidden=0.1)
    values.update(overrides)
    return {name: SimpleNamespace(noul=value) for name, value in values.items()}


def spy_backend():
    return SimpleNamespace(decide=lambda *a, **k: pytest.fail("must not call inference"))


def fixture_session(**kwargs):
    return helpers.Session(get_backend(fixtures=responses_path(RECIPE)), RECIPE, **kwargs)


def frozen_threshold(session):
    """The notebook's python-rule cell: freeze on validation only, target_accuracy=1.0."""
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    results = {e.id: session.decide(e) for e in validation}
    named = [e for e in validation if helpers.verify(e.fields, results[e.id], 0.0).accepted]
    return select_confidence_threshold(
        [helpers.compose(results[e.id]) == helpers.expected_outcome(labels[e.id]) for e in named],
        [helpers.certainty(results[e.id]) for e in named],
        target_accuracy=1.0,
    )


def notebook_cell(name):
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    for cell in notebook["cells"]:
        if cell.get("id") == name:
            return "".join(cell["source"])
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(code) == len(CODE_CELLS)
    return "".join(code[CODE_CELLS.index(name)]["source"])


def model_text(state, questions):
    parts = [json.dumps(state, sort_keys=True)]
    for question in questions.values():
        parts.append(question.instructions)
        parts.extend(question.criteria)
        parts.extend(question.criteria.values())
    return "\n".join(parts)


# --- Model input -----------------------------------------------------------------------------


def test_action_intent_id_private_fields_and_gold_never_reach_the_model_input():
    labels = load_labels(RECIPE)
    for item in examples():
        if helpers.preflight_reason(item.fields, RECIPE):
            continue
        original = copy.deepcopy(dict(item.fields))
        contaminated = {
            **copy.deepcopy(original),
            "label": "other_change",
            "gold": labels.get(item.id),
            "split": "test",
            "screens": ["base", "dialog"],
        }
        contaminated["action"]["id"] = "secret-action-id-12345"
        state, questions, assets = helpers.build_request(contaminated, RECIPE)
        baseline_state, baseline_questions, baseline_assets = helpers.build_request(
            original, RECIPE
        )
        assert state == baseline_state
        assert replay_key(state, questions, assets=assets) == replay_key(
            baseline_state, baseline_questions, assets=baseline_assets
        )
        assert set(state) == {"action", "frames", "task"}
        intent = original["action"]["intent"]
        assert state["action"] == helpers.INTENTS[intent]["action"]
        assert list(questions) == list(helpers.QUESTION_NAMES)
        for frame in state["frames"]:
            assert set(frame) == {"timestamp_seconds", "image", "frame_index", "phase"}
            assert frame["image"].startswith("image:sha256:")
        assert set(assets) == {f["image"] for f in state["frames"]}
        text = model_text(state, questions)
        forbidden = [
            "secret-action-id",
            original["action"]["id"],
            item.id,
            *helpers.INTENTS,
            *helpers.VERDICTS,
            helpers.INDETERMINATE,
            "assets/",
            "split",
            "label",
            "gold",
        ]
        for word in forbidden:
            assert word not in text, word
        assert str(original["action"]["timestamp_seconds"]) not in json.dumps(state)


def test_each_question_is_an_independent_true_false_statement_about_python_text_only():
    for intent, spec in helpers.INTENTS.items():
        questions = helpers.build_questions(intent)
        assert list(questions) == list(helpers.QUESTION_NAMES)
        for question in questions.values():
            assert set(question.criteria) == {"true", "false"}
        assert spec["postcondition"] in questions["intended_after"].instructions
        assert spec["postcondition"] in questions["intended_before"].instructions
        assert spec["postcondition"] in questions["other_change"].instructions
        assert spec["area"] in questions["area_hidden"].instructions


def test_the_intended_after_question_uses_a_middle_frame_as_context_only():
    for intent in helpers.INTENTS:
        questions = helpers.build_questions(intent)
        text = questions["intended_after"].instructions
        # The endpoint is unchanged: the statement is still about the last screenshot.
        assert text.startswith("In the last screenshot, taken after the action, ")
        assert (
            "A screenshot between the first and the last, when there is one, is context only"
            in text
        )
        assert "passing state" in text and "settled state in the last screenshot" in text
        assert questions["intended_after"].criteria == {
            "true": "The last screenshot visibly shows exactly this state.",
            "false": (
                "The last screenshot shows a different state; a loading message, another "
                "change or a report of clicking is not this state."
            ),
        }
        for name in ("intended_before", "area_hidden"):
            assert "between the first and the last" not in questions[name].instructions
            assert "context" not in questions[name].instructions
        assert list(questions) == list(helpers.QUESTION_NAMES)


# --- Python preflight ------------------------------------------------------------------------


def _mutate(path, value):
    def apply(item):
        target = item
        for key in path[:-1]:
            target = target[key]
        if value is KeyError:
            del target[path[-1]]
        else:
            target[path[-1]] = value
        return item

    return apply


BAD_INPUTS = [
    ("reversed times", _mutate(("frames", 0, "timestamp_seconds"), 2.0)),
    ("duplicate times", _mutate(("frames", 1, "timestamp_seconds"), 0.0)),
    ("nan frame time", _mutate(("frames", 1, "timestamp_seconds"), float("nan"))),
    ("inf frame time", _mutate(("frames", 1, "timestamp_seconds"), float("inf"))),
    ("negative frame time", _mutate(("frames", 0, "timestamp_seconds"), -1.0)),
    ("bool frame time", _mutate(("frames", 0, "timestamp_seconds"), False)),
    ("nan action time", _mutate(("action", "timestamp_seconds"), float("nan"))),
    ("inf action time", _mutate(("action", "timestamp_seconds"), float("inf"))),
    ("negative action time", _mutate(("action", "timestamp_seconds"), -0.4)),
    ("bool action time", _mutate(("action", "timestamp_seconds"), True)),
    ("string action time", _mutate(("action", "timestamp_seconds"), "0.4")),
    ("action at the first frame", _mutate(("action", "timestamp_seconds"), 0.0)),
    ("action at the after frame", _mutate(("action", "timestamp_seconds"), 1.0)),
    ("action after every frame", _mutate(("action", "timestamp_seconds"), 1.5)),
    ("unknown intent", _mutate(("action", "intent"), "delete_account")),
    ("empty id", _mutate(("action", "id"), "")),
    ("integer id", _mutate(("action", "id"), 7)),
    ("missing id", _mutate(("action", "id"), KeyError)),
    ("missing intent", _mutate(("action", "intent"), KeyError)),
    ("extra action key", _mutate(("action", "label"), "intended_change")),
    ("no action", _mutate(("action",), KeyError)),
    ("action not a mapping", _mutate(("action",), ["open_export"])),
    ("one frame", lambda item: {**item, "frames": item["frames"][:1]}),
    ("frames not a list", _mutate(("frames",), {"0": "assets/t01-0.png"})),
    ("frame without time", _mutate(("frames", 1, "timestamp_seconds"), KeyError)),
    ("not a mapping", lambda item: ["not", "a", "mapping"]),
]


@pytest.mark.parametrize("mutate", [m for _, m in BAD_INPUTS], ids=[n for n, _ in BAD_INPUTS])
def test_invalid_times_and_bad_action_records_go_to_review_before_any_backend_call(
    mutate, monkeypatch
):
    item = mutate(fields("t01"))
    assert helpers.preflight_reason(item, RECIPE)
    session = helpers.Session(spy_backend(), RECIPE)
    assert session.decide(SimpleNamespace(fields=item)) is None
    assert session.requests == 0 and session.cache == {}
    monkeypatch.setattr(helpers, "load_frames", lambda *a, **k: pytest.fail("decoded"))
    with pytest.raises((ValueError, TypeError)):
        helpers.build_request(item, RECIPE)
    outcome = helpers.verify(item, result(0.99, 0.01, 0.01, 0.01), 0.0)
    assert not outcome.accepted
    assert outcome.prediction == helpers.REVIEW
    assert outcome.interval is None
    assert outcome.reason == helpers.preflight_reason(item, RECIPE)
    try:
        json.dumps(item, allow_nan=False)
    except ValueError:
        return  # log_outcome copies non-finite source times verbatim; the queue refuses them
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("bad", outcome, None, actions, reviews, fields=item)
    assert len(actions) == 0
    (row,) = reviews.to_dicts()
    assert row["item"]["sampled_frames"] == []
    assert row["item"]["unsampled_source_frames"] is None
    assert row["reason"] == outcome.reason


def test_unequal_screenshot_sizes_go_to_review_before_any_backend_call(tmp_path):
    (tmp_path / "assets").mkdir()
    Image.new("RGB", (512, 384), "white").save(tmp_path / "assets" / "a.png")
    Image.new("RGB", (510, 384), "white").save(tmp_path / "assets" / "b.png")
    item = {
        "action": {"id": "x", "intent": "open_export", "timestamp_seconds": 0.4},
        "frames": [
            {"timestamp_seconds": 0.0, "path": "assets/a.png"},
            {"timestamp_seconds": 1.0, "path": "assets/b.png"},
        ],
    }
    assert helpers.preflight_reason(item, tmp_path) == "screenshot sizes differ"
    session = helpers.Session(spy_backend(), tmp_path)
    assert session.decide(SimpleNamespace(fields=item)) is None
    assert session.requests == 0
    with pytest.raises(ValueError, match="sizes differ"):
        helpers.build_request(item, tmp_path)


def test_exactly_one_screenshot_comes_before_the_action():
    item = fields("d01")  # frames at 0.0, 1.0, 1.6, 2.2; action at 0.4
    assert helpers.preflight_reason(item, RECIPE) is None
    item["action"]["timestamp_seconds"] = 1.2  # two screenshots before the action
    assert helpers.preflight_reason(item, RECIPE) == (
        "exactly one screenshot must come before the action"
    )
    item["action"]["timestamp_seconds"] = 1.0  # an after frame taken at the action itself
    assert "exactly one screenshot" in helpers.preflight_reason(item, RECIPE)
    item["action"]["timestamp_seconds"] = 0.9999
    assert helpers.preflight_reason(item, RECIPE) is None


@pytest.mark.parametrize("last,ok", [(2.5, True), (2.4, True), (2.5001, False), (3.0, False)])
def test_the_last_screenshot_is_at_most_two_seconds_after_the_action(last, ok):
    item = fields("t01")
    item["action"]["timestamp_seconds"] = 0.5
    item["frames"][1]["timestamp_seconds"] = last
    reason = helpers.preflight_reason(item, RECIPE)
    if ok:
        assert reason is None
    else:
        assert reason == "the last screenshot is too long after the action"
        assert not helpers.verify(item, result(0.99, 0.01, 0.01, 0.01), 0.0).accepted


def test_the_settle_window_applies_to_the_last_source_frame_not_only_the_sampled_ones():
    item = fields("d01")
    item["frames"][-1]["timestamp_seconds"] = 2.6  # 2.2 s after the action
    assert "too long after" in helpers.preflight_reason(item, RECIPE)


# --- Sampling --------------------------------------------------------------------------------


def test_sampling_keeps_both_endpoints_and_the_original_frame_index():
    demo = example("d01")
    source = demo.fields["frames"]
    assert len(source) == 4
    sampled = helpers.sample_frames(demo.fields)
    assert len(sampled) == helpers.MAX_FRAMES
    assert sampled[0] == source[0] and sampled[-1] == source[-1]
    assert sampled == [source[i] for i in (0, 1, 3)]
    state, _, assets = helpers.build_request(demo.fields, RECIPE)
    assert [f["frame_index"] for f in state["frames"]] == [0, 1, 3]
    assert [f["timestamp_seconds"] for f in state["frames"]] == [0.0, 1.0, 2.2]
    assert [f["phase"] for f in state["frames"]] == ["before", "after", "after"]
    assert len(assets) == 3
    for item in examples():
        if helpers.preflight_reason(item.fields, RECIPE):
            continue
        frames = helpers.sample_frames(item.fields)
        assert len(frames) == min(helpers.MAX_FRAMES, len(item.fields["frames"]))
        assert frames[0] is item.fields["frames"][0]
        assert frames[-1] is item.fields["frames"][-1]


def test_phases_come_from_python_comparing_times_with_the_action():
    item = fields("v09")  # three frames: one before, two after
    state, _, _ = helpers.build_request(item, RECIPE)
    assert [f["phase"] for f in state["frames"]] == ["before", "after", "after"]
    assert sum(f["phase"] == "before" for f in state["frames"]) == 1


# --- Composition -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "nouls,outcome",
    [
        ((0.9, 0.1, 0.1, 0.1), "intended_change"),
        ((0.9, 0.1, 0.9, 0.1), "intended_change"),  # the intended change outranks a side change
        ((0.9, 0.5, 0.1, 0.1), "intended_change"),  # intended_before must exceed one half
        ((0.9, 0.9, 0.1, 0.1), "no_change"),  # the intended state was already visible before
        ((0.9, 0.9, 0.9, 0.1), "other_change"),  # already there, but something else changed
        ((0.1, 0.1, 0.9, 0.1), "other_change"),
        ((0.1, 0.1, 0.1, 0.1), "no_change"),
        ((0.5, 0.1, 0.1, 0.1), "no_change"),  # strict: one half is not shown
        ((0.1, 0.1, 0.5, 0.1), "no_change"),
        ((0.9, 0.1, 0.1, 0.9), helpers.UNCERTAIN),  # a hidden area always defers
        ((0.1, 0.9, 0.9, 0.51), helpers.UNCERTAIN),
        ((0.9, 0.1, 0.1, 0.5), "intended_change"),
        # A reversal (visible before, gone after) is an unintended change, with the separate
        # statement about changes elsewhere either false or true.
        ((0.05, 0.95, 0.05, 0.05), "other_change"),
        ((0.05, 0.95, 0.95, 0.05), "other_change"),
        ((0.5, 0.95, 0.05, 0.05), "other_change"),  # one half is not shown after the action
        ((0.05, 0.5, 0.05, 0.05), "no_change"),  # one half is not visible before: no reversal
        ((0.05, 0.95, 0.05, 0.9), helpers.UNCERTAIN),  # a hidden area still defers
        ((0.05, 0.95, 0.05, 0.5), "other_change"),  # exactly one half hides nothing
    ],
)
def test_python_composes_the_four_answers(nouls, outcome):
    assert helpers.compose(result(*nouls)) == outcome
    assert (
        helpers.compose(raw_result(**dict(zip(helpers.QUESTION_NAMES, nouls, strict=True))))
        == outcome
    )


@pytest.mark.parametrize("other_change", [0.05, 0.95])
def test_a_visible_reversal_is_other_change_whatever_the_separate_question_says(other_change):
    answer = result(0.05, 0.95, other_change, 0.05)
    assert helpers.compose(answer) == "other_change"  # and never passes as no_change
    threshold = helpers.certainty(answer)
    assert threshold == pytest.approx(0.9)  # every answer is 0.05 or 0.95
    accepted = helpers.verify(fields(), answer, threshold)
    assert accepted.accepted and accepted.prediction == "other_change"
    stricter = helpers.verify(fields(), answer, threshold + 1e-9)
    assert not stricter.accepted and stricter.reason == helpers.LOW_CONFIDENCE
    hidden = helpers.verify(fields(), result(0.05, 0.95, other_change, 0.9), 0.0)
    assert hidden.reason == "the changed area is hidden" and not hidden.accepted
    undecided = helpers.verify(fields(), result(0.5, 0.95, other_change, 0.05), 0.0)
    assert not undecided.accepted and undecided.reason == "a statement is exactly undecided"


def test_visible_on_both_sides_stays_no_change_and_the_intended_change_wins():
    assert helpers.compose(result(0.95, 0.95, 0.05, 0.05)) == "no_change"
    assert helpers.compose(result(0.95, 0.05, 0.05, 0.05)) == "intended_change"
    assert helpers.compose(result(0.95, 0.05, 0.95, 0.05)) == "intended_change"


def test_the_fixture_whose_intended_state_was_already_visible_composes_no_change():
    session = fixture_session()
    labels = load_labels(RECIPE)
    for ident in ("v07", "t08"):
        answer = session.decide(example(ident))
        assert answer["intended_after"].noul > 0.5 and answer["intended_before"].noul > 0.5
        assert helpers.compose(answer) == "no_change"
        assert helpers.expected_outcome(labels[ident]) == "no_change"


# --- Gate ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "nouls,verdict",
    [
        ((0.9, 0.05, 0.1, 0.05), "intended_change"),
        ((0.1, 0.05, 0.85, 0.05), "other_change"),
        ((0.15, 0.05, 0.1, 0.05), "no_change"),
    ],
)
def test_gate_is_inclusive_at_the_frozen_threshold(nouls, verdict):
    answer = result(*nouls)
    threshold = helpers.certainty(answer)
    accepted = helpers.verify(fields(), answer, threshold)
    assert accepted.accepted and accepted.prediction == verdict
    assert accepted.reason == "accepted verdict"
    below = helpers.verify(fields(), answer, threshold + 1e-9)
    assert not below.accepted
    assert below.prediction == helpers.REVIEW
    assert below.reason == "confidence below the threshold" == helpers.LOW_CONFIDENCE
    assert below.interval is None
    assert helpers.predicted(below) == helpers.UNCERTAIN
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("sample", below, answer, actions, reviews, fields=fields())
    assert len(actions) == 0 and len(reviews) == 1


def test_certainty_is_the_weakest_gated_answer():
    answer = result(0.9, 0.2, 0.05, 0.3)
    assert helpers.certainty(answer) == pytest.approx(0.4)
    assert helpers.certainty(answer, exempt=("area_hidden",)) == pytest.approx(0.6)
    assert helpers.certainty(answer, exempt=("area_hidden", "intended_before")) == pytest.approx(
        0.8
    )


@pytest.mark.parametrize(
    "bad", [None, float("nan"), float("inf"), -0.1, 1.1, True, False, "0.9", [0.9]]
)
@pytest.mark.parametrize("name", helpers.QUESTION_NAMES)
def test_malformed_nouls_never_authorize_a_verdict(name, bad):
    answer = raw_result(**{name: bad})
    assert helpers.compose(answer) is None
    assert helpers.certainty(answer) is None
    outcome = helpers.verify(fields(), answer, 0.0, exempt=(name,))
    assert not outcome.accepted
    assert outcome.reason == "no usable answer"


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {},
        "intended_change",
        {name: SimpleNamespace(noul=0.9) for name in helpers.QUESTION_NAMES[:3]},
        {name: 0.9 for name in helpers.QUESTION_NAMES},
        {name: SimpleNamespace(choice="yes") for name in helpers.QUESTION_NAMES},
    ],
    ids=["none", "empty", "string", "missing", "bare floats", "no noul"],
)
def test_missing_answers_never_authorize_a_verdict(answer):
    assert helpers.compose(answer) is None
    outcome = helpers.verify(fields(), answer, 0.0)
    assert not outcome.accepted and outcome.reason == "no usable answer"


@pytest.mark.parametrize("name", helpers.QUESTION_NAMES)
def test_a_noul_of_exactly_one_half_is_never_accepted(name):
    answer = raw_result(**{name: 0.5})
    assert helpers.compose(answer) is not None
    for exempt in ((), (name,)):
        outcome = helpers.verify(fields(), answer, 0.0, exempt=exempt)
        assert not outcome.accepted
        assert outcome.reason == "a statement is exactly undecided"


@pytest.mark.parametrize("hidden", [0.51, 0.9, 1.0])
def test_uncertain_always_reviews_even_with_no_gate(hidden):
    answer = result(0.99, 0.01, 0.01, hidden)
    assert helpers.compose(answer) == helpers.UNCERTAIN
    for exempt in ((), ("area_hidden",), ("intended_after", "intended_before", "other_change")):
        outcome = helpers.verify(fields(), answer, 0.0, exempt=exempt)
        assert not outcome.accepted
        assert outcome.prediction == helpers.REVIEW
        assert outcome.reason == "the changed area is hidden"
        assert helpers.predicted(outcome) == helpers.UNCERTAIN


def test_exempt_changes_only_the_gate_never_the_composition():
    answer = result(0.9, 0.1, 0.1, 0.4)  # area_hidden is the weak answer
    gated = helpers.verify(fields(), answer, 0.7)
    assert not gated.accepted and gated.reason == helpers.LOW_CONFIDENCE
    ungated = helpers.verify(fields(), answer, 0.7, exempt=("area_hidden",))
    assert ungated.accepted
    assert ungated.prediction == helpers.compose(answer) == "intended_change"
    for name in helpers.QUESTION_NAMES:
        for nouls in [(0.9, 0.1, 0.1, 0.4), (0.9, 0.9, 0.3, 0.1), (0.2, 0.1, 0.7, 0.2)]:
            answer = result(*nouls)
            outcome = helpers.verify(fields(), answer, 0.0, exempt=(name,))
            assert outcome.accepted
            assert outcome.prediction == helpers.compose(answer)
            # Exempting a question can only lower the gate, so it can only add acceptances.
            assert helpers.certainty(answer, exempt=(name,)) >= helpers.certainty(answer)


@pytest.mark.parametrize("threshold", [None, -0.01, 1.01, float("nan"), float("inf"), True, "0.5"])
def test_invalid_threshold_raises(threshold):
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.verify(fields(), result(0.9, 0.1, 0.1, 0.1), threshold)


# --- Simulated records -----------------------------------------------------------------------


def test_accepted_records_are_simulated_and_keep_the_action_source_and_sampled_frames():
    item = fields("t01")
    answer = result(0.95, 0.04, 0.07, 0.03)
    outcome = helpers.verify(item, answer, 0.5)
    assert outcome.accepted and outcome.interval == (0.0, 1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        outcome.accepted = False
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("t01", outcome, answer, actions, reviews, fields=item)
    assert len(reviews) == 0
    (entry,) = actions.to_dicts()
    assert entry["executed"] is False
    assert entry["kind"] == "record_verification"
    assert entry["rule"] == "accepted verdict"
    assert set(entry["answer"]["answers"]) == set(helpers.QUESTION_NAMES)
    payload = entry["payload"]
    assert payload["example"] == "t01"
    assert payload["verdict"] == "intended_change"
    assert payload["interval"] == [0.0, 1.0]
    assert payload["action"] == item["action"]
    assert payload["source_frames"] == item["frames"]
    assert payload["sampled_frames"] == helpers.sample_frames(item)
    assert payload["unsampled_source_frames"] == 0


def test_an_accepted_demo_records_how_many_source_frames_went_unsampled():
    demo = example("d01")
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(demo, result(0.93, 0.04, 0.07, 0.04), 0.7, actions, reviews)
    assert len(reviews) == 0
    (entry,) = actions.to_dicts()
    assert entry["executed"] is False
    assert entry["payload"]["unsampled_source_frames"] == 1  # four screenshots, three sampled
    assert entry["payload"]["interval"] == [0.0, 2.2]
    assert entry["payload"]["action"] == demo.fields["action"]


@pytest.mark.parametrize(
    "nouls",
    [(0.9, 0.1, 0.1, 0.95), (0.6, 0.1, 0.1, 0.1), (0.5, 0.1, 0.1, 0.1)],
    ids=["hidden", "weak", "undecided"],
)
def test_the_demo_helper_sends_a_deferred_live_answer_to_review(nouls):
    demo = example("d01")
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_demos(demo, result(*nouls), 0.7, actions, reviews)
    assert len(actions) == 0
    (row,) = reviews.to_dicts()
    assert row["item"]["example"] == "d01"
    assert row["item"]["action"] == demo.fields["action"]
    assert row["item"]["sampled_frames"] == helpers.sample_frames(demo.fields)
    assert row["answer"] is not None


def test_fields_that_are_not_a_mapping_can_be_logged_for_review():
    outcome = helpers.verify(["not", "a", "mapping"], None, 0.7)
    assert not outcome.accepted and outcome.prediction == helpers.REVIEW
    actions, reviews = ActionLog(), ReviewQueue()
    helpers.log_outcome("bad", outcome, None, actions, reviews, fields=["not", "a", "mapping"])
    (row,) = reviews.to_dicts()
    assert row["item"]["source_frames"] is None
    assert row["item"]["action"] is None


# --- Fixtures and replay ---------------------------------------------------------------------


def test_every_replay_key_in_the_fixtures_matches_the_current_questions_and_state():
    computed = set()
    for item in examples():
        if helpers.preflight_reason(item.fields, RECIPE):
            assert item.replay_keys == ()
            continue
        state, questions, assets = helpers.build_request(item.fields, RECIPE)
        key = replay_key(state, questions, assets=assets)
        assert item.replay_keys == (key,)
        computed.add(key)
    stored = json.loads(responses_path(RECIPE).read_text("utf-8"))
    assert set(stored) == computed
    for answer in stored.values():
        assert set(answer["answers"]) == set(helpers.QUESTION_NAMES)


def test_changed_action_sentence_time_or_pixels_change_replay_identity(tmp_path):
    item = fields("t01")
    state, questions, assets = helpers.build_request(item, RECIPE)
    original = replay_key(state, questions, assets=assets)
    other_intent = copy.deepcopy(item)
    other_intent["action"]["intent"] = "tick_task"
    s, q, a = helpers.build_request(other_intent, RECIPE)
    assert replay_key(s, q, assets=a) != original
    shifted = copy.deepcopy(item)
    shifted["frames"][1]["timestamp_seconds"] = 1.1
    s, q, a = helpers.build_request(shifted, RECIPE)
    assert replay_key(s, q, assets=a) != original
    (tmp_path / "assets").mkdir()
    for frame in item["frames"]:
        (tmp_path / frame["path"]).write_bytes(
            resolve_asset_path(frame["path"], root=RECIPE).read_bytes()
        )
    s, q, a = helpers.build_request(item, tmp_path)
    assert replay_key(s, q, assets=a) == original  # same bytes elsewhere: same request
    with Image.open(tmp_path / item["frames"][1]["path"]) as image:
        image = image.convert("RGB")
        image.putpixel((0, 0), (1, 2, 3))
        image.save(tmp_path / item["frames"][1]["path"])
    s, q, a = helpers.build_request(item, tmp_path)
    assert replay_key(s, q, assets=a) != original


def test_no_decoded_image_content_is_shared_between_validation_and_test():
    hashes = {"validation": set(), "test": set()}
    for item in examples():
        if item.split in hashes:
            for frame in item.fields["frames"]:
                with Image.open(resolve_asset_path(frame["path"], root=RECIPE)) as image:
                    assert image.size == (512, 384)
                    hashes[item.split].add(
                        hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
                    )
    assert hashes["validation"] and hashes["test"]
    assert not hashes["validation"] & hashes["test"]


def test_demo_has_no_label_and_every_labelled_example_is_scored():
    labels = load_labels(RECIPE)
    splits = {e.id: e.split for e in examples()}
    assert [ident for ident, split in splits.items() if split == "demo"] == ["d01"]
    assert "d01" not in labels
    assert set(labels) == {i for i, s in splits.items() if s in ("validation", "test")}
    assert set(splits.values()) == {"validation", "test", "demo"}


def test_every_gold_label_uses_the_resolved_classification_transition_schema():
    labels = load_labels(RECIPE)
    for label in labels.values():
        name, seconds = helpers.decode_gold(label)
        assert seconds is None
        assert name in helpers.GOLD_TO_EXPECTED and name != helpers.UNCERTAIN
        assert helpers.expected_outcome(label) in helpers.OUTCOMES
    assert helpers.expected_outcome(labels["t09"]) == helpers.UNCERTAIN
    assert helpers.expected_outcome(labels["t07"]) == "other_change"
    assert sorted(i for i, lab in labels.items() if lab["transition"] == "indeterminate") == [
        "t09",
        "t12",
        "v08",
        "v12",
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "intended_change",
        None,
        {},
        {"transition": ""},
        {"transition": 3},
        {"transition": None},
        {"transition": "uncertain"},  # the review label is never gold
        {"transition": "review"},
        {"transition": "opened"},
        {"transition": "intended_change", "seconds": None},
        {"transition": "intended_change", "extra": True},
        {"label": "intended_change"},
    ],
)
def test_unknown_or_malformed_gold_is_not_silently_normalized(bad):
    with pytest.raises(ValueError):
        helpers.decode_gold(bad)
    with pytest.raises(ValueError):
        helpers.expected_outcome(bad)


# --- Budget and cache ------------------------------------------------------------------------


def test_budget_cache_and_failed_attempts_are_enforced():
    session = fixture_session(max_requests=1)
    first, second = examples()[:2]
    assert session.decide(first) is session.decide(first)
    assert session.requests == 1 and len(session.profiles) == 1
    with pytest.raises(RuntimeError, match="budget"):
        session.decide(second)
    assert session.requests == 1

    def fail(*args, **kwargs):
        raise ConnectionError("synthetic failure")

    failed = helpers.Session(SimpleNamespace(decide=fail), RECIPE, max_requests=1)
    with pytest.raises(ConnectionError):
        failed.decide(first)
    with pytest.raises(RuntimeError, match="budget"):
        failed.decide(first)
    assert failed.requests == 1 and failed.cache == {}


@pytest.mark.parametrize("cap", [-1, 1.0, True, "5"])
def test_invalid_request_budgets_are_refused(cap):
    with pytest.raises(ValueError, match="request budget"):
        helpers.Session(None, RECIPE, max_requests=cap)


def test_full_run_makes_exactly_the_requests_declared_in_the_budget_file():
    declared = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    assert helpers.request_cap() == declared["requests"]
    with pytest.raises(ValueError, match="request budget"):
        helpers.Session(None, RECIPE, max_requests=declared["requests"] + 1)
    backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)), label="main")
    session = helpers.Session(backend, RECIPE)
    assert session.max_requests == declared["requests"]
    for item in examples():
        session.decide(item)
        session.decide(item)
    assert session.requests == declared["requests"] == len(examples())
    assert len(session.cache) == len(session.profiles) == declared["requests"]
    audit = json.loads(backend.audit_json().removeprefix("JEV_REQUEST_AUDIT "))["backends"][0]
    assert audit["decide_calls"] == declared["requests"]
    assert audit["distinct_requests"] == declared["requests"]
    assert audit["profile_totals"] == declared["profile"]


def test_session_writes_nothing_beyond_its_counter_cache_and_profiles():
    session = fixture_session()
    before = set(vars(session))
    session.decide(example("t01"))
    assert set(vars(session)) == before
    assert before == {"backend", "recipe_dir", "max_requests", "requests", "cache", "profiles"}


# --- Pixel baseline --------------------------------------------------------------------------


def _screens(root, ident, *patches, size=(512, 384)):
    (root / "assets").mkdir(exist_ok=True)
    frames = []
    for index, patch in enumerate(patches):
        image = Image.new("RGB", size, "white")
        if patch is not None:
            image.paste((0, 0, 0), patch)
        path = f"assets/{ident}-{index}.png"
        image.save(root / path)
        frames.append({"timestamp_seconds": [0.0, 1.0, 1.6][index], "path": path})
    return frames


def test_baseline_reads_pixels_and_uses_the_intent_only_to_pick_its_region(tmp_path):
    parameters = (0.01, 0.0002)
    inside_dialog = (100, 100, 140, 140)  # inside the open_export region, outside tick_task's
    cases = {
        "same": _screens(tmp_path, "same", None, None),
        "inside": _screens(tmp_path, "inside", None, inside_dialog),
        "outside": _screens(tmp_path, "outside", None, (470, 340, 510, 380)),
    }

    def fields_for(frames, intent="open_export", **extra):
        action = {"id": "x", "intent": intent, "timestamp_seconds": 0.4}
        return {"action": action, "frames": copy.deepcopy(frames), **extra}

    assert helpers.baseline(fields_for(cases["same"]), parameters, tmp_path) == "no_change"
    assert helpers.baseline(fields_for(cases["inside"]), parameters, tmp_path) == "intended_change"
    assert helpers.baseline(fields_for(cases["outside"]), parameters, tmp_path) == "other_change"
    # The same pixels under another intent are judged against that intent's region only.
    assert (
        helpers.baseline(fields_for(cases["inside"], "tick_task"), parameters, tmp_path)
        == "other_change"
    )
    # Labels, ids, file names and unrelated fields never move the answer.
    contaminated = fields_for(
        cases["same"], label="intended_change", gold={"transition": "intended_change"}
    )
    contaminated["action"]["id"] = "intended_change"
    assert helpers.baseline(contaminated, parameters, tmp_path) == "no_change"
    inside, outside = helpers.baseline_features(fields_for(cases["inside"]), tmp_path)
    assert inside == pytest.approx(1600 / (384 * 227))
    assert outside == 0.0


def test_baseline_gives_the_same_verdict_for_fixture_pixels_under_neutral_names(tmp_path):
    parameters = helpers.BASELINE_CANDIDATES[0]
    (tmp_path / "assets").mkdir()
    for item in examples():
        if item.split == "demo":
            continue
        original = helpers.baseline(item.fields, parameters, RECIPE)
        renamed = copy.deepcopy(dict(item.fields))
        renamed["action"]["id"] = "neutral"
        for index, frame in enumerate(renamed["frames"]):
            target = f"assets/{hashlib.sha256(frame['path'].encode()).hexdigest()[:8]}-{index}.png"
            (tmp_path / target).write_bytes(
                resolve_asset_path(frame["path"], root=RECIPE).read_bytes()
            )
            frame["path"] = target
        renamed.update(label="no_change", split="unknown")
        assert helpers.baseline(renamed, parameters, tmp_path) == original


def test_baseline_reviews_what_preflight_refuses_and_selects_on_validation_only(tmp_path):
    item = fields("t01")
    item["action"]["timestamp_seconds"] = 5.0
    assert helpers.baseline(item, (0.01, 0.0002), RECIPE) == helpers.UNCERTAIN
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    best, scores = helpers.choose_baseline(validation, labels, RECIPE)
    assert [row[0] for row in scores] == list(helpers.BASELINE_CANDIDATES)
    assert all(row[2] == len(validation) for row in scores)
    top = max(row[1] for row in scores)
    assert best == next(row[0] for row in scores if row[1] == top)  # ties keep candidate order
    test_only = {e.id: labels[e.id] for e in examples() if e.split == "test"}
    with pytest.raises(KeyError):
        helpers.choose_baseline(validation, test_only, RECIPE)


# --- Stored answers and the frozen policy ----------------------------------------------------


def test_stored_answers_are_not_all_right():
    session = fixture_session()
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    results = {e.id: session.decide(e) for e in validation}
    named = [e for e in validation if helpers.verify(e.fields, results[e.id], 0.0).accepted]
    threshold = select_confidence_threshold(
        [helpers.compose(results[e.id]) == helpers.expected_outcome(labels[e.id]) for e in named],
        [helpers.certainty(results[e.id]) for e in named],
        target_accuracy=1.0,
    )
    assert threshold == frozen_threshold(session)
    test = [e for e in examples() if e.split == "test"]
    test_results = {e.id: session.decide(e) for e in test}
    wrong_and_confident = [
        e.id
        for e in test
        if helpers.compose(test_results[e.id]) != helpers.expected_outcome(labels[e.id])
        and helpers.certainty(test_results[e.id]) >= threshold
        and helpers.verify(e.fields, test_results[e.id], threshold).accepted
    ]
    assert wrong_and_confident == ["t07"]
    t07 = session.decide(example("t07"))
    assert helpers.compose(t07) == "intended_change"  # a Saving... screen read as saved
    assert helpers.certainty(t07) >= threshold
    validation = [e for e in examples() if e.split == "validation"]
    assert any(
        helpers.compose(session.decide(e)) != helpers.expected_outcome(labels[e.id])
        for e in validation
    )


def test_transition_metrics_resolved_subset_excludes_indeterminate_gold():
    labels = load_labels(RECIPE)
    session = fixture_session()
    threshold = frozen_threshold(session)
    assert threshold == pytest.approx(helpers.certainty(session.decide(example("v03"))))
    test = [e for e in examples() if e.split == "test"]
    answers = [session.decide(e) for e in test]
    outcomes = [helpers.verify(e.fields, a, threshold) for e, a in zip(test, answers, strict=True)]
    expected = [helpers.expected_outcome(labels[e.id]) for e in test]
    all_sequences = evaluate_outcomes(
        [o.accepted for o in outcomes],
        [helpers.predicted(o) == want for o, want in zip(outcomes, expected, strict=True)],
    )
    assert all_sequences.n_total == 12
    assert all_sequences.n_answered == 9
    assert all_sequences.risk == pytest.approx(1 / 9)
    resolved = [
        i for i, e in enumerate(test) if labels[e.id]["transition"] != helpers.INDETERMINATE
    ]
    assert [test[i].id for i in range(len(test)) if i not in resolved] == ["t09", "t12"]
    metrics = transition_metrics(
        [helpers.decode_gold(labels[test[i].id]) for i in resolved],
        [(helpers.predicted(outcomes[i]), None) for i in resolved],
        tolerance_seconds=1.2,
        max_sampling_interval_seconds=1.2,
    )
    assert metrics.n_examples == 10
    assert metrics.n_resolved == 9
    assert metrics.n_uncertain == 1
    assert metrics.exact_correct == 8
    assert metrics.exact_accuracy_all == pytest.approx(8 / 10)
    assert metrics.n_timed == 0
    reviewed = [(e.id, o.reason) for e, o in zip(test, outcomes, strict=True) if not o.accepted]
    assert reviewed == [
        ("t03", helpers.LOW_CONFIDENCE),
        ("t09", "the changed area is hidden"),
        ("t12", helpers.LOW_CONFIDENCE),
    ]


def test_the_threshold_is_frozen_on_validation_and_accepts_its_boundary_example():
    session = fixture_session()
    threshold = frozen_threshold(session)
    v03 = session.decide(example("v03"))
    assert helpers.verify(example("v03").fields, v03, threshold).accepted  # inclusive
    v10 = session.decide(example("v10"))  # the wrong validation answer stays below the gate
    assert helpers.compose(v10) == "intended_change"
    assert not helpers.verify(example("v10").fields, v10, threshold).accepted


# --- The gate removed as a whole --------------------------------------------------------------


def gate_removal_rows():
    """The notebook's gate-effect pool, answers and expected outcomes, from real replay."""
    session = fixture_session()
    labels = load_labels(RECIPE)
    threshold = frozen_threshold(session)
    pool = [e for e in examples() if e.split in ("validation", "test")]
    results = {e.id: session.decide(e) for e in pool}
    expected = {e.id: helpers.expected_outcome(labels[e.id]) for e in pool}
    rows = helpers.gate_removal_effect(pool, results, threshold, expected)
    return {row.id: row for row in rows}, results, threshold


def test_one_statement_exemptions_credit_only_the_uniquely_decisive_gate():
    rows, results, threshold = gate_removal_rows()
    assert len(rows) == 24
    by_statement = {
        name: sorted(i for i, row in rows.items() if name in row.single)
        for name in helpers.QUESTION_NAMES
    }
    assert by_statement == {
        "intended_after": ["t03", "v10"],
        "intended_before": [],
        "other_change": [],
        "area_hidden": [],
    }
    for ident in by_statement["intended_after"]:
        assert results[ident]["intended_after"].noul > 0.5  # a weak yes on the high side


def test_removing_the_whole_gate_changes_more_than_the_one_statement_exemptions_show():
    rows, results, threshold = gate_removal_rows()
    changed = sorted(i for i, row in rows.items() if row.changed)
    assert changed == ["t03", "t12", "v10"]
    assert sorted(i for i, row in rows.items() if row.joint) == ["t12"]
    assert {i for i, row in rows.items() if row.single} == {"t03", "v10"}
    assert sorted(i for i, row in rows.items() if row.changed and row.split == "validation") == [
        "v10"
    ]
    assert sorted(i for i, row in rows.items() if row.changed and row.split == "test") == [
        "t03",
        "t12",
    ]
    # Every change is a low-confidence review that threshold zero turns into an accepted verdict.
    for ident in changed:
        row = rows[ident]
        assert not row.gated.accepted and row.gated.reason == helpers.LOW_CONFIDENCE
        assert row.ungated.accepted and row.ungated.reason == "accepted verdict"
        assert row.members, ident
    # An unchanged sequence that answers at threshold zero has no statement under the cutoff.
    for ident, row in rows.items():
        if not row.changed and row.ungated.accepted:
            assert row.gated.accepted and not row.members, ident
        # Threshold zero is verify itself, not a re-implementation of it.
        item = example(ident)
        assert row.ungated == helpers.verify(item.fields, results[ident], 0.0)
        assert row.gated == helpers.verify(item.fields, results[ident], threshold)


def test_t12_is_held_by_three_statements_so_no_single_exemption_releases_it():
    rows, results, threshold = gate_removal_rows()
    row = rows["t12"]
    assert row.joint and row.split == "test" and row.single == ()
    assert list(row.members) == ["intended_after", "other_change", "area_hidden"]
    assert all(value < threshold for value in row.members.values())
    assert row.members["intended_after"] == pytest.approx(0.3)
    assert row.members["other_change"] == pytest.approx(0.1)
    assert row.members["area_hidden"] == pytest.approx(0.2)
    # Real outcomes: the gate keeps the expected review, and no gate accepts a wrong verdict.
    assert row.expected == helpers.UNCERTAIN
    assert helpers.predicted(row.gated) == helpers.UNCERTAIN == row.expected
    assert row.ungated.prediction == "other_change" and row.ungated.accepted
    assert helpers.predicted(row.ungated) != row.expected
    fields_t12 = example("t12").fields
    for name in helpers.QUESTION_NAMES:
        one = helpers.verify(fields_t12, results["t12"], threshold, exempt=(name,))
        assert not one.accepted and one.reason == helpers.LOW_CONFIDENCE
    all_but_before = ("intended_after", "other_change", "area_hidden")
    assert helpers.certainty(results["t12"], exempt=all_but_before) >= threshold
    released = helpers.verify(fields_t12, results["t12"], threshold, exempt=all_but_before)
    assert released.accepted and released.prediction == "other_change"


def test_threshold_zero_keeps_every_hard_refusal():
    rows, results, threshold = gate_removal_rows()
    refused = {i: row.ungated.reason for i, row in rows.items() if not row.ungated.accepted}
    assert refused == {
        "t09": "the changed area is hidden",
        "v08": "the changed area is hidden",
        "v12": "the changed area is hidden",
    }
    assert all(not rows[i].changed for i in refused)
    assert len(rows) - len(refused) == 21
    assert sum(row.changed for row in rows.values()) == 3
    # Hard refusals do not depend on the gate: a refused record or a half stays in review.
    pool = [
        SimpleNamespace(id="late", split="test", fields=_late_fields()),
        SimpleNamespace(id="half", split="test", fields=fields()),
        SimpleNamespace(id="none", split="test", fields=fields()),
    ]
    answers = {
        "late": result(0.99, 0.01, 0.01, 0.01),
        "half": result(0.5, 0.01, 0.01, 0.01),
        "none": None,
    }
    expected = dict.fromkeys(answers, "intended_change")
    rows = {r.id: r for r in helpers.gate_removal_effect(pool, answers, 0.9, expected, RECIPE)}
    assert rows["late"].ungated.reason == "the last screenshot is too long after the action"
    assert rows["half"].ungated.reason == "a statement is exactly undecided"
    assert rows["none"].ungated.reason == "no usable answer"
    assert not any(row.changed for row in rows.values())
    assert rows["none"].members == {}


def _late_fields():
    item = fields("t01")
    item["frames"][-1]["timestamp_seconds"] = 3.5
    return item


def test_two_weak_statements_are_joint_and_one_weak_statement_is_single():
    pool = [
        SimpleNamespace(id="two", split="validation", fields=fields()),
        SimpleNamespace(id="one", split="validation", fields=fields()),
    ]
    answers = {
        "two": result(0.6, 0.1, 0.65, 0.1),  # intended_after and other_change under 0.7
        "one": result(0.6, 0.1, 0.05, 0.1),  # only intended_after under 0.7
    }
    expected = dict.fromkeys(answers, "intended_change")
    rows = {r.id: r for r in helpers.gate_removal_effect(pool, answers, 0.7, expected, RECIPE)}
    assert rows["two"].changed and rows["two"].joint and rows["two"].single == ()
    assert list(rows["two"].members) == ["intended_after", "other_change"]
    assert rows["one"].changed and not rows["one"].joint
    assert rows["one"].single == ("intended_after",)
    assert list(rows["one"].members) == ["intended_after"]
    assert rows["two"].ungated.prediction == rows["one"].ungated.prediction == "intended_change"
    assert helpers.gate_members(None, 0.7) == {}
    assert helpers.gate_members(raw_result(area_hidden=float("nan")), 0.7) == {}


# --- Notebook --------------------------------------------------------------------------------


def _calls(source, name):
    tree = ast.parse(source)
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == name
    ]


def test_notebook_objective_is_target_accuracy():
    source = notebook_cell("python-rule")
    (call,) = _calls(source, "select_confidence_threshold")
    assert {k.arg: ast.unparse(k.value) for k in call.keywords} == {"target_accuracy": "1.0"}
    assert "target_accuracy=1.0" in source
    assert "min_coverage" not in source


def test_notebook_routes_the_demo_through_the_tested_helper():
    calls = _calls(notebook_cell("python-routing"), "helpers.log_demos")
    assert [[ast.unparse(arg) for arg in call.args] for call in calls] == [
        ["demo", "demo_result", "threshold", "actions", "reviews"]
    ]


def test_notebook_gate_effect_cell_compares_the_whole_gate_through_the_named_helper():
    source = notebook_cell("gate-effect")
    (call,) = _calls(source, "helpers.gate_removal_effect")
    assert [ast.unparse(arg) for arg in call.args] == [
        "gate_pool",
        "gate_results",
        "threshold",
        "expected",
    ]
    assert not call.keywords
    # The cell never calls verify at a literal threshold itself, so the frozen gate is the only
    # threshold it passes to verify directly. The zero-threshold run lives in the helper.
    for verify_call in _calls(source, "helpers.verify"):
        assert ast.unparse(verify_call.args[2]) == "threshold"
    assert "row.joint" in source and "row.members" in source
    assert "0.0" not in source


def test_notebook_gate_effect_cell_compares_verify_with_and_without_exempt():
    calls = _calls(notebook_cell("gate-effect"), "helpers.verify")
    keywords = [{k.arg: ast.unparse(k.value) for k in call.keywords} for call in calls]
    assert {} in keywords
    assert {"exempt": "(name,)"} in keywords
    for call in calls:
        assert ast.unparse(call.args[2]) == "threshold"


@pytest.mark.parametrize("case", ["conflict", "empty", "below", "replay"])
def test_validation_gate_keeps_test_reviews_separate_and_finishes_audit(case, monkeypatch, capsys):
    """Tied, fully confident mistakes defeat every cutoff. Hard refusals leave no candidates."""
    monkeypatch.chdir(RECIPE)
    items = examples()
    labels = load_labels(RECIPE)
    probability = {"empty": 0.5, "below": 0.55}.get(case, 1.0)
    reply = result(probability, 0, 0, 0)
    replay = ReplayBackend.from_json(responses_path(RECIPE))
    validation = {key for e in items if e.split == "validation" for key in e.replay_keys}

    def decide(state, questions, *, assets):
        # A valid gate can also refuse every test answer.
        if case == "replay" or (
            case == "below" and replay_key(state, questions, assets=assets) in validation
        ):
            return replay.decide(state, questions, assets=assets)
        return reply

    backend = AuditedBackend(SimpleNamespace(decide=decide, mode="synthetic"), label="main")
    session = helpers.Session(backend, RECIPE)
    demo = next(e for e in items if e.split == "demo")
    scope = {
        "examples": items,
        "labels": labels,
        "expected": {k: helpers.expected_outcome(v) for k, v in labels.items()},
        "backend": backend,
        "session": session,
        "demo": demo,
        "demo_result": session.decide(demo),
        "check": "",
        "selection": "",
        "policy": "",
        "helpers": helpers,
        "select_confidence_threshold": select_confidence_threshold,
        "evaluate_outcomes": evaluate_outcomes,
        "transition_metrics": transition_metrics,
        "frame_intervals": frame_intervals,
        "ActionLog": ActionLog,
        "ReviewQueue": ReviewQueue,
    }
    cells = {
        c["id"]: "".join(c["source"])
        for c in json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    }
    for name in ("python-rule", "gate-effect", "python-routing", "evaluation-test", "audit"):
        exec(cells[name], scope)
    output = capsys.readouterr().out
    assert backend.audit_json() in output
    assert session.requests == backend.audit()["distinct_requests"] == helpers.request_cap()
    queued = scope["reviews"].to_dicts()
    if case in ("replay", "below"):
        assert scope["threshold"] == pytest.approx(0.56, abs=1e-4)
        if case == "replay":
            assert scope["model_metrics"].n_answered == 9
            assert all(row["item"].get("example") != demo.id for row in queued)
            return
        reason = "confidence below the threshold"
    else:
        assert scope["threshold"] is helpers.REVIEW_ALL
        assert len(scope["named"]) == (0 if case == "empty" else 12)
        assert scope["val_metrics"].n_answered == 0
        assert "frozen threshold=none" in output
        assert "Validation accepted accuracy=1 is forced" not in output
        assert "Gate effects are undefined" in output
        reason = (
            "no validated threshold" if case == "conflict" else "a statement is exactly undecided"
        )
    assert scope["model_metrics"].n_answered == 0
    assert scope["actions"].to_dicts() == []
    assert [row["item"]["example"] for row in queued] == [e.id for e in items if e.split == "test"]
    assert all(row["reason"] == reason and row["answer"] == reply.to_dict() for row in queued)
    assert "accepted accuracy=undefined (denominator 0), risk=undefined (denominator 0)" in output
    assert "label-only accuracy/answered=undefined (denominator 0)" in output

    if case == "conflict":

        def invalid(*args, **kwargs):
            raise ValueError("invalid confidence")

        scope["select_confidence_threshold"] = invalid
        with pytest.raises(ValueError, match="invalid confidence"):
            exec(cells["python-rule"], scope)
