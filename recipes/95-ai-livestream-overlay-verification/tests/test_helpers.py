"""Python-owned checks for recipe 95 that hold for any model answer."""

import ast
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import DecisionResult, Noul, NoulAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import evaluate_outcomes, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ActionLog, ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
QUESTIONS = ("shown_last", "shown_earlier", "area_hidden")


def load_builder():
    spec = importlib.util.spec_from_file_location("recipe95_builder", RECIPE / "build_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load_builder()


def fields(claim=("phase", "battle"), state_value=None, times=(0.0, 1.0), recorded=None):
    kind, value = claim
    agent = {"strategy": "mill", "phase": "battle", "action": "strike"}
    agent[kind] = value if state_value is None else state_value
    return {
        "claim": {"kind": kind, "value": value},
        "agent_state": {
            "recorded_seconds": times[-1] - 0.5 if recorded is None else recorded,
            **agent,
        },
        "frames": [
            {"timestamp_seconds": t, "path": f"assets/v01-{min(i, 1)}.png"}
            for i, t in enumerate(times)
        ],
    }


def answers(shown_last=0.95, shown_earlier=0.05, area_hidden=0.05):
    values = dict(shown_last=shown_last, shown_earlier=shown_earlier, area_hidden=area_hidden)
    return DecisionResult(
        {name: NoulAnswer(noul=p, provenance=Provenance.synthetic()) for name, p in values.items()},
        "synthetic",
    )


def verify(item, result, threshold=0.5, **kwargs):
    return helpers.verify(item, result, threshold, recipe_dir=RECIPE, **kwargs)


@pytest.mark.parametrize(
    ("kind", "value"),
    [(kind, value) for kind, values in helpers.CLAIMS.items() for value in values],
)
def test_three_independent_true_false_statements_for_every_claim(kind, value):
    questions = helpers.build_questions({"kind": kind, "value": value})
    assert tuple(questions) == QUESTIONS == helpers.QUESTION_NAMES
    for question in questions.values():
        assert isinstance(question, Noul)
        assert set(question.criteria) == {"true", "false"}
        assert "overlay band" in question.instructions and "not evidence" in question.instructions
    sign = helpers.CLAIMS[kind][value]["sign"]
    assert sign in questions["shown_last"].instructions
    assert sign in questions["shown_earlier"].instructions
    assert helpers.AREAS[kind] in questions["area_hidden"].instructions


@pytest.mark.parametrize(
    ("values", "outcome"),
    [
        ((0.95, 0.95, 0.05), "supported"),
        ((0.95, 0.05, 0.05), "supported"),
        ((0.05, 0.95, 0.05), "stale"),
        ((0.05, 0.05, 0.05), "unsupported"),
        ((0.05, 0.95, 0.95), "uncertain"),
        ((0.05, 0.05, 0.95), "uncertain"),
        ((0.95, 0.95, 0.95), "uncertain"),
    ],
)
def test_composition_truth_table(values, outcome):
    assert helpers.compose(answers(*values)) == outcome


@pytest.mark.parametrize(
    "missing",
    [
        None,
        {},
        {"shown_last": SimpleNamespace(noul=0.9)},
        {name: SimpleNamespace(noul=True) for name in QUESTIONS},
        {name: SimpleNamespace(noul=float("nan")) for name in QUESTIONS},
        {name: SimpleNamespace(noul=1.5) for name in QUESTIONS},
    ],
)
def test_missing_or_malformed_answers_go_to_review(missing):
    assert helpers.compose(missing) is None
    outcome = verify(fields(), missing)
    assert (outcome.prediction, outcome.accepted) == (helpers.REVIEW, False)
    assert outcome.reason == "no usable answer"


def test_the_state_check_decides_a_contradicted_claim_before_any_answer():
    item = fields(claim=("action", "strike"), state_value="block")
    assert helpers.state_agrees(item) is False
    for result in (None, answers(), answers(shown_last=0.99, shown_earlier=0.99)):
        outcome = verify(item, result, threshold=1.0)
        assert (outcome.prediction, outcome.accepted) == ("contradicted", True)
        assert outcome.reason == helpers.STATE_CONTRADICTS
        assert outcome.interval == (0.0, 1.0)


def test_session_never_asks_about_a_contradicted_or_invalid_claim():
    calls = []

    class Backend:
        def decide(self, *args, **kwargs):
            calls.append(args)
            return answers()

    session = helpers.Session(Backend(), recipe_dir=RECIPE)
    contradicted = SimpleNamespace(fields=fields(claim=("phase", "rest"), state_value="scout"))
    invalid = SimpleNamespace(fields=fields(times=(1.0, 0.0), recorded=0.0))
    assert session.decide(contradicted) is None
    assert session.decide(invalid) is None
    assert calls == [] and session.requests == 0
    agreeing = SimpleNamespace(fields=fields())
    session.decide(agreeing)
    session.decide(agreeing)
    assert len(calls) == 1 and session.requests == 1


def test_a_hidden_area_always_defers_whatever_the_confidence():
    outcome = verify(fields(), answers(0.01, 0.01, 0.99), threshold=0.0)
    assert (outcome.prediction, outcome.accepted) == (helpers.REVIEW, False)
    assert outcome.reason == "the claim's area is hidden"
    assert helpers.predicted(outcome) == helpers.UNCERTAIN


def test_the_gate_and_its_exemption():
    result = answers(shown_last=0.8)  # weakest certainty |2 * 0.8 - 1| = 0.6
    accepted = verify(fields(), result, threshold=0.6)
    assert (accepted.prediction, accepted.accepted) == ("supported", True)
    gated = verify(fields(), result, threshold=0.7)
    assert (gated.accepted, gated.reason) == (False, helpers.LOW_CONFIDENCE)
    exempt = verify(fields(), result, threshold=0.7, exempt=("shown_last",))
    assert (exempt.prediction, exempt.accepted) == ("supported", True)
    with pytest.raises(ValueError, match="at least one question"):
        helpers.certainty(result, exempt=QUESTIONS)


def test_an_exactly_undecided_statement_goes_to_review():
    outcome = verify(fields(), answers(shown_earlier=0.5), threshold=0.0)
    assert (outcome.accepted, outcome.reason) == (False, "a statement is exactly undecided")


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True, "0.5"])
def test_threshold_must_be_a_number_from_zero_to_one(threshold):
    with pytest.raises(ValueError, match="threshold"):
        helpers.verify(fields(), answers(), threshold, recipe_dir=RECIPE)


@pytest.mark.parametrize(
    ("item", "reason"),
    [
        (fields(times=(1.0, 0.0), recorded=0.0), "strictly increasing"),
        (fields(times=(0.0, 0.0), recorded=0.0), "strictly increasing"),
        (fields(times=(0.0,), recorded=0.0), "at least two frames"),
        (fields(recorded=1.5), "recorded after the last frame"),
        (fields(times=(0.0, 5.0), recorded=1.0), "too old"),
        (fields(recorded=float("nan")), "finite number"),
        (fields(recorded=-1.0), "must not be negative"),
    ],
)
def test_records_and_times_are_checked_before_any_answer(item, reason):
    assert reason in helpers.preflight_reason(item, RECIPE)
    outcome = verify(item, answers(), threshold=0.0)
    assert (outcome.prediction, outcome.accepted) == (helpers.REVIEW, False)
    assert reason in outcome.reason
    assert helpers.baseline(item, RECIPE) == helpers.UNCERTAIN


@pytest.mark.parametrize(
    "mutate",
    [
        lambda f: f["claim"].update(kind="mood"),
        lambda f: f["claim"].update(value="dance"),
        lambda f: f["claim"].update(extra=1),
        lambda f: f["agent_state"].update(phase="dance"),
        lambda f: f["agent_state"].pop("strategy"),
        lambda f: f["agent_state"].update(extra=1),
        lambda f: f.pop("claim"),
    ],
)
def test_malformed_claims_and_agent_states_are_refused(mutate):
    item = fields()
    mutate(item)
    assert helpers.preflight_reason(item, RECIPE) is not None
    assert verify(item, answers(), threshold=0.0).accepted is False


def test_the_request_hides_python_only_records_and_marks_positions():
    item = fields(claim=("strategy", "tower"), times=(0.0, 1.0, 2.0, 3.0))
    item["frames"] = [
        {"timestamp_seconds": t, "path": f"assets/d01-{i}.png"} for i, t in enumerate((0, 1, 2, 3))
    ]
    state, questions, assets = helpers.build_request(item, RECIPE)
    assert [f["position"] for f in state["frames"]] == ["earlier", "earlier", "last"]
    assert [f["frame_index"] for f in state["frames"]] == [0, 1, 3]
    assert state["overlay_claim"] == "Strategy: head to the tower"
    text = json.dumps(state)
    for hidden in ("agent_state", "recorded_seconds", "assets/", "d01", "split", "gold"):
        assert hidden not in text
    assert tuple(questions) == QUESTIONS
    assert len(assets) <= 3


def test_routing_keeps_flags_and_reviews_with_the_records():
    actions, reviews = ActionLog(), ReviewQueue()
    supported = fields()
    stale = fields()
    contradicted = fields(claim=("phase", "rest"), state_value="scout")
    helpers.log_outcome(
        "a", verify(supported, answers()), answers(), actions, reviews, fields=supported
    )
    helpers.log_outcome(
        "b", verify(stale, answers(0.05, 0.95)), answers(0.05, 0.95), actions, reviews, fields=stale
    )
    helpers.log_outcome(
        "c", verify(contradicted, None), None, actions, reviews, fields=contradicted
    )
    weak = answers(shown_last=0.6)
    helpers.log_outcome(
        "d", verify(supported, weak, threshold=0.9), weak, actions, reviews, fields=supported
    )
    logged = actions.to_dicts()
    assert [(row["kind"], row["payload"]["verdict"]) for row in logged] == [
        ("keep_overlay_claim", "supported"),
        ("flag_overlay_claim", "stale"),
        ("flag_overlay_claim", "contradicted"),
    ]
    assert all(row["executed"] is False for row in logged)
    assert logged[2]["payload"]["agent_state"]["phase"] == "scout"
    queued = reviews.to_dicts()
    assert len(queued) == 1 and queued[0]["reason"] == helpers.LOW_CONFIDENCE
    assert queued[0]["item"]["claim"] == {"kind": "phase", "value": "battle"}


def test_log_outcome_records_an_invalid_example_without_crashing():
    actions, reviews = ActionLog(), ReviewQueue()
    item = fields(recorded=float("inf"))
    outcome = verify(item, answers())
    helpers.log_outcome("x", outcome, answers(), actions, reviews, fields=item)
    queued = reviews.to_dicts()
    assert queued[0]["item"]["agent_state"]["recorded_seconds"] == "inf"
    assert queued[0]["item"]["sampled_frames"] == []


def test_records_are_detached_from_the_caller():
    item = fields()
    before = copy.deepcopy(item)
    helpers.build_request(item, RECIPE)
    helpers.verify(item, answers(), 0.5, recipe_dir=RECIPE)
    assert item == before


@pytest.mark.parametrize(
    ("times", "recorded"),
    [
        ((0.0, 1.0), 1.0),  # equal to the last frame: age 0
        ((0.0, 1.0), 1.0 - 1e-10),  # positive age below TIME_EPSILON (1e-9)
        ((0.0, 1.0), 1.0 - 1e-12),
        ((0.0, 5.0), 2.0),  # exactly MAX_STATE_AGE_SECONDS
        ((0.0, 1.0, 2.0), 2.0),
        ((0.0, 1.0), 0.0),  # age 1, at the first frame
    ],
)
def test_state_age_range_is_inclusive_from_zero_to_three_seconds(times, recorded):
    item = fields(times=times, recorded=recorded)
    assert helpers.MAX_STATE_AGE_SECONDS == 3.0
    assert helpers.preflight_reason(item, RECIPE) is None
    kept = helpers.sample_frames(item)
    assert kept[0] is item["frames"][0] and kept[-1] is item["frames"][-1]
    outcome = verify(item, answers())
    assert (outcome.prediction, outcome.accepted) == ("supported", True)
    assert helpers.baseline(item, RECIPE) == "supported"


@pytest.mark.parametrize(
    ("times", "recorded", "reason"),
    [
        ((0.0, 5.0), 2.0 - 1e-9, "too old"),  # just over three seconds
        ((0.0, 5.0), 1.0, "too old"),
        ((0.0, 1.0), 1.0 + 1e-12, "recorded after the last frame"),  # a tiny future time
        ((0.0, 1.0), 1.0 + 1e-9, "recorded after the last frame"),
        ((0.0, 1.0), 1.5, "recorded after the last frame"),
    ],
)
def test_stale_and_future_state_records_are_rejected(times, recorded, reason):
    item = fields(times=times, recorded=recorded)
    assert reason in helpers.preflight_reason(item, RECIPE)
    with pytest.raises(ValueError, match=reason):
        helpers.sample_frames(item)
    outcome = verify(item, answers(), threshold=0.0)
    assert (outcome.prediction, outcome.accepted) == (helpers.REVIEW, False)
    assert reason in outcome.reason
    assert helpers.baseline(item, RECIPE) == helpers.UNCERTAIN


def test_the_state_record_is_not_a_frame_but_real_frames_keep_their_minimum_spacing():
    # A record at the last frame's time is not a duplicate frame ...
    assert helpers.preflight_reason(fields(times=(0.0, 2e-9), recorded=2e-9), RECIPE) is None
    # ... but two real frames at or inside TIME_EPSILON of each other still are.
    for times in ((0.0, 1e-9), (0.0, 5e-10), (1.0, 1.0), (1.0, 0.5)):
        item = fields(times=times, recorded=min(times))
        assert "strictly increasing" in helpers.preflight_reason(item, RECIPE)
        with pytest.raises(ValueError, match="strictly increasing"):
            helpers.sample_frames(item)
        assert verify(item, answers(), threshold=0.0).accepted is False
    # Three frames: spacing is checked between neighbouring frames only.
    spaced = fields(times=(0.0, 1.0, 1.0 + 5e-10), recorded=1.0)
    assert "strictly increasing" in helpers.preflight_reason(spaced, RECIPE)


def test_age_arithmetic_keeps_float_semantics():
    item = fields(times=(0.0, 0.3), recorded=0.1 + 0.2)  # 0.30000000000000004 is after 0.3
    assert "recorded after the last frame" in helpers.preflight_reason(item, RECIPE)
    before = fields(times=(0.0, 0.1 + 0.2), recorded=0.3)  # a hair before the last frame
    assert helpers.preflight_reason(before, RECIPE) is None


def test_state_only_baseline_decides_from_the_claim_and_state_alone(tmp_path):
    assert helpers.baseline(fields(), RECIPE) == "supported"
    assert helpers.baseline(fields(state_value="rest"), RECIPE) == "contradicted"
    # The frame content never changes the verdict: two valid same-size frames of any colour.
    (tmp_path / "assets").mkdir()
    for name, colour in (("a", "red"), ("b", "blue"), ("c", "white")):
        Image.new("RGB", (8, 8), colour).save(tmp_path / "assets" / f"{name}.png")
    item = fields()
    item["frames"] = [
        {"timestamp_seconds": 0.0, "path": "assets/a.png"},
        {"timestamp_seconds": 1.0, "path": "assets/b.png"},
    ]
    assert helpers.baseline(item, tmp_path) == "supported"
    item["frames"][1]["path"] = "assets/c.png"
    assert helpers.baseline(item, tmp_path) == "supported"
    item["agent_state"]["phase"] = "rest"
    assert helpers.baseline(item, tmp_path) == "contradicted"


def test_state_only_baseline_defers_on_invalid_frame_data_even_when_state_agrees(tmp_path):
    """The decision uses the claim and state only, but preflight reads the frame files."""
    (tmp_path / "assets").mkdir()
    Image.new("RGB", (8, 8), "red").save(tmp_path / "assets" / "small.png")
    Image.new("RGB", (9, 9), "red").save(tmp_path / "assets" / "large.png")
    (tmp_path / "assets" / "broken.png").write_bytes(b"not an image")

    def item(first, second):
        value = fields()
        value["frames"] = [
            {"timestamp_seconds": 0.0, "path": first},
            {"timestamp_seconds": 1.0, "path": second},
        ]
        return value

    valid = item("assets/small.png", "assets/small.png")
    assert helpers.state_agrees(valid) is True
    assert helpers.baseline(valid, tmp_path) == "supported"
    invalid = {
        "frame sizes differ": item("assets/small.png", "assets/large.png"),
        "missing file": item("assets/small.png", "assets/missing.png"),
        "undecodable file": item("assets/small.png", "assets/broken.png"),
        "path outside the folder": item("assets/small.png", "../outside.png"),
    }
    for name, bad in invalid.items():
        assert helpers.state_agrees(bad) is True, name  # the state check alone would agree
        assert helpers.preflight_reason(bad, tmp_path) is not None, name
        assert helpers.baseline(bad, tmp_path) == helpers.UNCERTAIN, name
    assert "frame sizes differ" == helpers.preflight_reason(invalid["frame sizes differ"], tmp_path)


@pytest.mark.parametrize(
    "label",
    [
        "stale",
        {},
        {"transition": "uncertain"},
        {"transition": "opened"},
        {"transition": "stale", "seconds": 1.0},
        {"transition": 3},
    ],
)
def test_gold_is_strict_and_label_only(label):
    with pytest.raises(ValueError):
        helpers.decode_gold(label)


def test_indeterminate_gold_expects_uncertain():
    assert helpers.expected_outcome({"transition": "indeterminate"}) == helpers.UNCERTAIN
    assert helpers.decode_gold({"transition": "stale"}) == ("stale", None)


def test_committed_gold_matches_the_generator_and_names_every_hard_case():
    labels = load_labels(RECIPE)
    rows = {row[0]: row for row in builder.ROWS}
    assert labels == {
        ident: {"transition": builder.gold_for(row)}
        for ident, row in rows.items()
        if row[1] != "demo"
    }
    for split in ("validation", "test"):
        golds = {builder.gold_for(row) for row in builder.ROWS if row[1] == split}
        # contradicted by the state, supported by the state but not visible, stale overlay
        assert {"contradicted", "unsupported", "stale"} <= golds
        assert golds == set(helpers.GOLD_TO_EXPECTED)


def test_every_statement_has_gold_true_and_false_rows_and_decides_an_outcome():
    """docs/recipe-template.md: the Noul propositions rule, per scored split."""
    asked = [row for row in builder.ROWS if row[3] == row[4] and row[1] != "demo"]
    for split in ("validation", "test"):
        truths = [builder.proposition_gold(row) for row in asked if row[1] == split]
        for name in QUESTIONS:
            assert {t[name] for t in truths} == {True, False}, (split, name)
        combos = {tuple(t[name] for name in QUESTIONS) for t in truths}
        assert combos >= {
            (True, True, False),
            (True, False, False),
            (False, True, False),
            (False, False, False),
            (False, True, True),
            (False, False, True),
        }
    all_truths = [builder.proposition_gold(row) for row in asked]
    combos = {tuple(t[name] for name in QUESTIONS) for t in all_truths}
    for index, name in enumerate(QUESTIONS):
        decisive = False
        for combo in combos:
            flipped = list(combo)
            flipped[index] = not flipped[index]
            if tuple(flipped) in combos:
                before = helpers.compose(answers(*(0.9 if v else 0.1 for v in combo)))
                after = helpers.compose(answers(*(0.9 if v else 0.1 for v in flipped)))
                decisive = decisive or before != after
        assert decisive, name


def test_proposition_gold_composes_to_the_gold_outcome():
    for row in builder.ROWS:
        if row[3] != row[4]:
            continue
        truth = builder.proposition_gold(row)
        perfect = answers(*(0.9 if truth[name] else 0.1 for name in QUESTIONS))
        if row[1] != "demo":
            assert helpers.compose(perfect) == helpers.expected_outcome(
                {"transition": builder.gold_for(row)}
            )


def test_requests_and_images_match_the_one_declaration():
    budget = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    asked = [e for e in load_inputs(RECIPE) if e.replay_keys]
    assert budget["requests"] == len(asked) == 21
    assert all(len(e.replay_keys) == 1 for e in asked)
    for example in load_inputs(RECIPE):
        assert bool(example.replay_keys) == helpers.state_agrees(example.fields)
    assert budget["requests"] <= helpers.request_cap()


def test_side_effect_sites_are_declared():
    declared = json.loads((RECIPE / "side_effects.json").read_text("utf-8"))
    assert set(declared["sites"]) == {"helpers.log_demos", "helpers.log_outcome"}


# --- Stored answers and the frozen policy ----------------------------------------------------


def examples():
    return load_inputs(RECIPE)


def example(ident):
    return next(e for e in examples() if e.id == ident)


def fixture_session():
    return helpers.Session(get_backend(fixtures=responses_path(RECIPE)), recipe_dir=RECIPE)


def frozen_threshold(session):
    """The notebook's python-rule cell: freeze on validation only, target_accuracy=1.0."""
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    results = {e.id: session.decide(e) for e in validation}
    named = [
        e
        for e in validation
        if results[e.id] is not None and verify(e.fields, results[e.id], 0.0).accepted
    ]
    return select_confidence_threshold(
        [helpers.compose(results[e.id]) == helpers.expected_outcome(labels[e.id]) for e in named],
        [helpers.certainty(results[e.id]) for e in named],
        target_accuracy=1.0,
    )


def notebook_cell(name):
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    (cell,) = [c for c in notebook["cells"] if c.get("id") == name]
    return "".join(cell["source"])


@pytest.mark.parametrize(
    "result, eligible",
    [
        (answers(area_hidden=0.95), 0),
        (answers(shown_last=0.5), 0),
        (answers(), 10),  # equal confidence on both right and wrong verdicts
    ],
)
def test_no_usable_cutoff_defers_visual_claims_but_keeps_state_checks(
    result, eligible, monkeypatch, capsys
):
    monkeypatch.chdir(RECIPE)
    labels = load_labels(RECIPE)
    scope = {
        "examples": examples(),
        "labels": labels,
        "expected": {key: helpers.expected_outcome(value) for key, value in labels.items()},
        "helpers": helpers,
        "session": SimpleNamespace(
            decide=lambda e: result if helpers.state_agrees(e.fields) else None
        ),
        "select_confidence_threshold": select_confidence_threshold,
        "evaluate_outcomes": evaluate_outcomes,
        "policy": "",
        "selection": "",
        "check": "",
    }
    exec(notebook_cell("python-rule"), scope)
    assert len(scope["named"]) == eligible
    assert scope["threshold"] is None
    assert [o.prediction for o in scope["val_outcomes"] if o.accepted] == ["contradicted"] * 2
    assert verify(fields(), answers(), threshold=None).reason == "no validated threshold"
    exec(notebook_cell("gate-effect"), scope)
    output = capsys.readouterr().out
    assert "No validated threshold" in output
    assert "Validation accepted accuracy=1 is forced" not in output
    assert "Gate effect over scored N=24, frozen threshold=none" in output


def test_stored_answers_are_not_all_right():
    session = fixture_session()
    labels = load_labels(RECIPE)
    validation = [e for e in examples() if e.split == "validation"]
    results = {e.id: session.decide(e) for e in validation}
    named = [
        e
        for e in validation
        if results[e.id] is not None and verify(e.fields, results[e.id], 0.0).accepted
    ]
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
        if test_results[e.id] is not None  # the state check answered it; nothing was asked
        and helpers.compose(test_results[e.id]) != helpers.expected_outcome(labels[e.id])
        and helpers.certainty(test_results[e.id]) >= threshold
        and helpers.verify(e.fields, test_results[e.id], threshold, recipe_dir=RECIPE).accepted
    ]
    assert wrong_and_confident == ["t10"]
    t10 = test_results["t10"]
    assert helpers.compose(t10) == "supported"  # a strike overlay over a shield read as shown
    assert helpers.certainty(t10) >= threshold
    assert any(
        helpers.compose(results[e.id]) != helpers.expected_outcome(labels[e.id]) for e in named
    )


def test_the_threshold_is_frozen_on_validation_and_accepts_its_boundary_example():
    session = fixture_session()
    threshold = frozen_threshold(session)
    v12 = session.decide(example("v12"))
    assert threshold == pytest.approx(helpers.certainty(v12))
    assert helpers.verify(example("v12").fields, v12, threshold, recipe_dir=RECIPE).accepted
    v11 = session.decide(example("v11"))  # the wrong validation answer stays below the gate
    assert helpers.compose(v11) == "supported"
    assert not helpers.verify(example("v11").fields, v11, threshold, recipe_dir=RECIPE).accepted


def test_test_split_routing_and_reasons():
    session = fixture_session()
    labels = load_labels(RECIPE)
    threshold = frozen_threshold(session)
    test = [e for e in examples() if e.split == "test"]
    outcomes = [
        helpers.verify(e.fields, session.decide(e), threshold, recipe_dir=RECIPE) for e in test
    ]
    metrics = evaluate_outcomes(
        [o.accepted for o in outcomes],
        [
            helpers.predicted(o) == helpers.expected_outcome(labels[e.id])
            for e, o in zip(test, outcomes, strict=True)
        ],
    )
    assert (metrics.n_total, metrics.n_answered) == (12, 9)
    assert metrics.risk == pytest.approx(1 / 9)
    reviewed = [(e.id, o.reason) for e, o in zip(test, outcomes, strict=True) if not o.accepted]
    assert reviewed == [
        ("t08", "the claim's area is hidden"),
        ("t09", "the claim's area is hidden"),
        ("t12", helpers.LOW_CONFIDENCE),
    ]
    contradicted = [
        e.id for e, o in zip(test, outcomes, strict=True) if o.prediction == "contradicted"
    ]
    assert contradicted == ["t06", "t07"]


def _calls(source, name):
    return [
        node
        for node in ast.walk(ast.parse(source))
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
