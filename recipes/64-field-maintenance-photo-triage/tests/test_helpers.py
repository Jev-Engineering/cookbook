"""Tests for recipe 64's helpers. They load the helpers by file path."""

import ast
import importlib.util
import inspect
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import pytest

from jev_cookbook import ChoiceAnswer, NoulAnswer, Provenance, get_backend, load_helpers, replay_key
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

OPTIONS = ("running", "alarm", "powered_off", "unknown")
FLAGS = ("corrosion", "leak", "disconnected_cable")


def noul(probability):
    return NoulAnswer(probability, Provenance.synthetic())


def choice(top, top_weight=40, second="alarm", second_weight=3):
    weights = dict.fromkeys(OPTIONS, 1)
    weights[top], weights[second] = top_weight, second_weight
    total = sum(weights.values())
    return ChoiceAnswer.from_probabilities(
        {o: w / total for o, w in weights.items()}, Provenance.synthetic()
    )


SURE_RUNNING = choice("running")  # confidence about 0.85
UNSURE_RUNNING = choice("running", 6, "alarm", 5)  # confidence about 0.15


def answers(condition=SURE_RUNNING, **flags):
    """Four answers: the condition, every flag a clear no, then ``flags``."""
    result = {"condition": condition, **{flag: noul(0.05) for flag in FLAGS}}
    result.update({flag: noul(value) for flag, value in flags.items()})
    return result


POLICY = helpers.Policy(dict.fromkeys(FLAGS, 0.5), 0.6)


def all_results(split):
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    chosen = [e for e in load_inputs(RECIPE) if e.split == split]
    results = []
    for example in chosen:
        state, assets = helpers.build_request(example.fields)
        results.append(backend.decide(state, questions, assets=assets))
    return chosen, results, [labels[e.id] for e in chosen]


def frozen_policy(target_accuracy=1.0):
    _examples, results, golds = all_results("validation")
    thresholds = helpers.choose_flag_thresholds(results, golds)
    gate, _candidates = helpers.choose_condition_gate(
        [r["condition"] for r in results],
        [g["condition"] for g in golds],
        target_accuracy=target_accuracy,
    )
    return helpers.Policy(thresholds, gate)


def fixture_rows():
    spec = importlib.util.spec_from_file_location(
        "recipe64_build_fixtures_for_test_helpers", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ROWS


def test_questions_are_built_by_python():
    questions = helpers.build_questions()
    assert list(questions) == ["condition", *FLAGS]
    kinds = [question.to_dict()["type"] for question in questions.values()]
    assert kinds == ["choice", "noul", "noul", "noul"]
    assert helpers.OPTIONS == OPTIONS
    assert helpers.FLAGS == FLAGS
    assert list(questions["condition"].criteria) == list(OPTIONS)
    assert questions["condition"].instructions.endswith(
        "Judge only the panel's lamps and display, not the cabinet's surfaces, pipes or cables."
    )
    assert questions["condition"].criteria["unknown"] == (
        "The status panel cannot be read: it is covered, outside the picture, or the photograph "
        "is too dark to tell which lamps are lit."
    )
    context = (
        "The `photo` image is a photograph of one outdoor equipment cabinet, taken by a field "
        "technician during a routine maintenance visit. "
    )
    assert questions["corrosion"].instructions == context + (
        "The cabinet shows visible corrosion: rust-coloured, flaking patches on its metal. A "
        "printed or painted label is not corrosion, whatever its colour."
    )
    assert "A dry stain with no fluid" in questions["leak"].instructions
    assert "still plugged into its port is not disconnected" in (
        questions["disconnected_cable"].instructions
    )


def test_no_proposition_is_worded_negatively():
    # A high noul must mean the concern is there: no "free of", "no", "not" proposition.
    for flag in FLAGS:
        statement = helpers.STATEMENTS[flag]
        assert "free of" not in statement
        assert not statement.startswith(("No ", "Nothing", "Not "))


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # One request per photograph: the four questions are independent, so they share it. The key
    # covers the image's bytes, so a changed picture fails here.
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_every_scene_can_be_redrawn_from_its_manifest_entry():
    # A shared scene is rebuilt from the generator and parameters its entry records and compared
    # with the committed file. A function in build_fixtures.py is covered by the emitted test
    # that reruns that script and compares every fixture, manifest and image byte. A different
    # script requires extending that regeneration test and this coverage assertion together.
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert manifest["assets"], "the image recipe must have manifest entries"
    for entry in manifest["assets"]:
        module, separator, function = entry["generator"].partition(":")
        assert separator and function, "each entry must name a generator function"
        if module == "jev_cookbook.synthetic_images":
            assert si.check_reproducible(RECIPE, entry) in ("unchanged", "kept-committed-bytes")
        else:
            assert module == "build_fixtures.py", "extend the regeneration test for this script"
            script = RECIPE / module
            assert script.is_file(), "the declared generator script must exist"
            definitions = ast.parse(script.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef) and node.name == function for node in definitions
            )
            coverage = RECIPE / "tests" / "test_build_fixtures.py"
            assert coverage.is_file(), "custom scenes need the fixture/image regeneration test"
            checks = ast.parse(coverage.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef)
                and node.name == "test_the_generator_reproduces_the_committed_fixtures_and_images"
                for node in checks
            )


def test_a_request_carries_one_photograph_once():
    state, assets = helpers.build_request({"visit": "V-1", "image": "assets/photo-v01.png"})
    assert list(state) == ["photo"]
    assert list(assets) == [state["photo"]]


def test_the_gold_label_is_read_from_the_panel_and_marks_drawn():
    assert helpers.gold_label("panel_alarm", ["rust_patches", "cable_unplugged"]) == {
        "condition": "alarm",
        "corrosion": True,
        "leak": False,
        "disconnected_cable": True,
    }
    look_alikes = ["warning_label", "dry_stain", "door_glare", "cable_loop"]
    assert helpers.gold_label("panel_running", look_alikes) == {
        "condition": "running",
        **dict.fromkeys(FLAGS, False),
    }
    assert helpers.gold_label("photo_dark", [])["condition"] == "unknown"
    assert helpers.gold_label("panel_covered", ["drip_puddle"])["condition"] == "unknown"
    with pytest.raises(ValueError, match="mystery"):
        helpers.gold_label("mystery", [])
    with pytest.raises(ValueError, match="smudge"):
        helpers.gold_label("panel_running", ["smudge"])
    with pytest.raises(ValueError, match="twice"):
        helpers.gold_label("panel_running", ["rust_patches", "rust_patches"])
    with pytest.raises(ValueError, match="too dark"):
        helpers.gold_label("photo_dark", ["drip_puddle"])


def test_the_gold_outcome_dispatches_on_any_concern_and_reviews_an_unreadable_panel():
    def gold(condition, *flags):
        return helpers.gold_outcome({"condition": condition, **{f: f in flags for f in FLAGS}})

    assert gold("running") == "clear"
    assert gold("alarm") == "dispatch"
    assert gold("powered_off") == "dispatch"
    assert gold("unknown") == "review"
    for flag in FLAGS:
        for condition in OPTIONS:
            assert gold(condition, flag) == "dispatch"


def test_a_tag_is_decisive_only_when_it_alone_changes_the_outcome():
    def label(condition, *flags):
        return {"condition": condition, **{f: f in flags for f in FLAGS}}

    assert helpers.decisive_flags(label("running", "leak")) == ["leak"]
    assert helpers.decisive_flags(label("unknown", "corrosion")) == ["corrosion"]
    assert helpers.decisive_flags(label("alarm", "leak")) == []  # the alarm dispatches anyway
    assert helpers.decisive_flags(label("running", "leak", "corrosion")) == []


def test_a_raised_flag_dispatches_whatever_the_condition():
    for condition in (SURE_RUNNING, UNSURE_RUNNING, choice("unknown", second="powered_off")):
        outcome = helpers.decide("V-1", answers(condition, leak=0.9), POLICY)
        assert (outcome.kind, outcome.flags) == ("dispatch", ("leak",))
        assert outcome.reason == "flag raised: leak"


def test_with_no_flag_the_settled_condition_decides():
    assert helpers.decide("V-1", answers(), POLICY).kind == "clear"
    for option in ("alarm", "powered_off"):
        outcome = helpers.decide("V-1", answers(choice(option, second="running")), POLICY)
        assert (outcome.kind, outcome.condition) == ("dispatch", option)


def test_an_unsettled_condition_is_a_review_never_a_clear():
    unknown = helpers.decide("V-1", answers(choice("unknown", second="running")), POLICY)
    assert (unknown.kind, unknown.reason) == ("review", "the condition answer is unknown")
    unsure = helpers.decide("V-1", answers(UNSURE_RUNNING), POLICY)
    assert (unsure.kind, unsure.reason) == ("review", "confidence below the threshold")
    assert unsure.condition is None and unsure.model_condition == "running"
    no_gate = helpers.decide("V-1", answers(), helpers.Policy(dict.fromkeys(FLAGS, 0.5), None))
    assert (no_gate.kind, no_gate.reason) == ("review", "no validated threshold")


def test_a_flag_exactly_at_its_threshold_is_raised():
    assert helpers.decide("V-1", answers(corrosion=0.5), POLICY).flags == ("corrosion",)
    assert helpers.decide("V-1", answers(corrosion=0.4999), POLICY).flags == ()


def test_a_nan_confidence_is_never_delivered():
    class Answer:
        choice = "running"
        confidence = math.nan

    assert helpers.settle_condition(Answer(), 0.0) == (None, "confidence below the threshold")


def test_an_option_outside_the_list_or_a_setting_outside_zero_to_one_is_an_error():
    class Answer:
        choice = "exploded"
        confidence = 0.99

    with pytest.raises(ValueError, match="exploded"):
        helpers.settle_condition(Answer(), 0.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.settle_condition(SURE_RUNNING, 1.5)
    with pytest.raises(ValueError, match="leak threshold"):
        helpers.decide("V-1", answers(), helpers.Policy({**POLICY.thresholds, "leak": -0.1}, 0.5))


def test_the_rule_holds_over_a_grid_of_answers():
    # Whatever the answers: a raised flag always dispatches, a clear needs a delivered running
    # condition and no flag, and a review never carries a raised flag.
    conditions = [
        SURE_RUNNING,
        UNSURE_RUNNING,
        choice("alarm", second="running"),
        choice("powered_off", second="unknown"),
        choice("unknown", second="powered_off"),
    ]
    values = (0.1, 0.5, 0.9)
    for condition, gate, combo in itertools.product(
        conditions, (None, 0.0, 0.6, 1.0), itertools.product(values, repeat=3)
    ):
        policy = helpers.Policy(dict.fromkeys(FLAGS, 0.5), gate)
        outcome = helpers.decide(
            "V-1", answers(condition, **dict(zip(FLAGS, combo, strict=True))), policy
        )
        raised = any(value >= 0.5 for value in combo)
        assert outcome.kind in helpers.OUTCOMES
        if raised:
            assert outcome.kind == "dispatch"
        if outcome.kind == "clear":
            assert outcome.condition == "running" and not raised
        if outcome.kind == "review":
            assert outcome.condition is None and outcome.flags == ()


def test_the_gate_leaves_out_unknown_answers_and_is_none_when_nothing_reaches_the_target():
    unknown = choice("unknown", second="running")
    assert helpers.choose_condition_gate([unknown], ["running"], target_accuracy=1.0) == (None, 0)
    wrong = choice("alarm", second="running")
    assert helpers.choose_condition_gate([wrong], ["running"], target_accuracy=1.0) == (None, 1)
    gate, n = helpers.choose_condition_gate(
        [SURE_RUNNING, UNSURE_RUNNING, unknown],
        ["running", "running", "alarm"],
        target_accuracy=1.0,
    )
    assert n == 2 and gate == pytest.approx(UNSURE_RUNNING.confidence)


def test_the_frozen_settings_on_validation():
    policy = frozen_policy()
    assert policy.thresholds == pytest.approx(
        {"corrosion": 0.71, "leak": 0.69, "disconnected_cable": 0.66}
    )
    # The gate sits on v21's confidence (alarm weighted 16 of 21), just above v22, a running
    # cabinet answered alarm.
    assert policy.gate == pytest.approx((16 / 21 - 0.25) / 0.75)


def test_queue_work_writes_every_dispatch_and_review_of_the_test_split():
    policy = frozen_policy()
    examples, results, _golds = all_results("test")
    outcomes = [
        helpers.decide(e.fields["visit"], r, policy) for e, r in zip(examples, results, strict=True)
    ]
    queue = ReviewQueue()
    helpers.queue_work(queue, outcomes)
    pending = queue.pending()
    assert len(pending) == sum(o.kind != "clear" for o in outcomes) == 17
    assert Counter(item.item["route"] for item in pending) == {"dispatch": 14, "review": 3}
    expected = {
        example.fields["visit"]: result.to_dict()
        for example, result, outcome in zip(examples, results, outcomes, strict=True)
        if outcome.kind != "clear"
    }
    assert {item.item["visit"]: item.answer for item in pending} == expected
    reviews = [(item.item, item.reason) for item in pending if item.item["route"] == "review"]
    assert reviews == [
        (
            {
                "visit": "V-2007",
                "route": "review",
                "condition": "not settled",
                "model_condition": "unknown",
                "flags": [],
            },
            "the condition answer is unknown",
        ),
        (
            {
                "visit": "V-2012",
                "route": "review",
                "condition": "not settled",
                "model_condition": "alarm",
                "flags": [],
            },
            "confidence below the threshold",
        ),
        (
            {
                "visit": "V-2021",
                "route": "review",
                "condition": "not settled",
                "model_condition": "alarm",
                "flags": [],
            },
            "confidence below the threshold",
        ),
    ]


def test_the_fixture_set_covers_every_combination_and_every_decisive_tag():
    labels = load_labels(RECIPE)
    for split in ("validation", "test"):
        rows = [labels[e.id] for e in load_inputs(RECIPE) if e.split == split]
        combinations = Counter(helpers.truth_combination(r) for r in rows)
        assert len(combinations) == 8, split  # every truth combination of the three flags
        for flag in FLAGS:
            assert any(r[flag] for r in rows) and not all(r[flag] for r in rows)
            assert any(flag in helpers.decisive_flags(r) for r in rows), (split, flag)
        assert {r["condition"] for r in rows} == set(OPTIONS), split


def test_the_named_hard_cases_are_in_both_scored_splits():
    rows = fixture_rows()
    for split in ("validation", "test"):
        chosen = [r for r in rows if r[1] == split]
        panels = Counter(r[3] for r in chosen)
        assert panels["panel_covered"] and panels["photo_dark"], split
        marks = Counter(m for r in chosen for m in r[4])
        for look_alike in ("warning_label", "dry_stain", "door_glare", "cable_loop"):
            assert marks[look_alike], (split, look_alike)
        assert any(r[3] == "panel_running" and not r[4] for r in chosen), split  # clean cabinet


def test_the_outcomes_delivered_wrong_on_test_are_the_named_ones():
    # The errors the notebook's prose names, under the frozen settings: a missed cable (t04),
    # a dark photograph delivered as powered_off (t08), and a dry stain read as a leak (t10).
    policy = frozen_policy()
    examples, results, golds = all_results("test")
    wrong = []
    for e, r, g in zip(examples, results, golds, strict=True):
        kind = helpers.decide(e.fields["visit"], r, policy).kind
        if kind != "review" and kind != helpers.gold_outcome(g):
            wrong.append(e.id)
    assert wrong == ["t04", "t08", "t10"]


def test_stored_answers_are_not_all_right_above_the_frozen_settings():
    # Re-derive the settings on validation with the gate's selection written out, then require
    # test answers on the wrong side of them: a condition answered wrongly at a confidence at or
    # above the gate, and a concern raised at or above its threshold that the drawing does not
    # have. These are mistakes the frozen settings let through, which test exists to catch.
    _examples, val_results, val_golds = all_results("validation")
    thresholds = helpers.choose_flag_thresholds(val_results, val_golds)
    right, confidence = [], []
    for result, gold in zip(val_results, val_golds, strict=True):
        answer = result["condition"]
        if answer.choice != "unknown":
            right.append(answer.choice == gold["condition"])
            confidence.append(answer.confidence)
    gate = select_confidence_threshold(right, confidence, target_accuracy=1.0)
    assert gate == pytest.approx(frozen_policy().gate)

    examples, test_results, test_golds = all_results("test")
    wrong_and_confident = [
        e.id
        for e, result, gold in zip(examples, test_results, test_golds, strict=True)
        if result["condition"].choice not in ("unknown", gold["condition"])
        and result["condition"].confidence >= gate
    ]
    assert wrong_and_confident == ["t08"]
    raised_wrongly = [
        (e.id, flag)
        for e, result, gold in zip(examples, test_results, test_golds, strict=True)
        for flag in FLAGS
        if result[flag].noul >= thresholds[flag] and not gold[flag]
    ]
    assert raised_wrongly == [("t10", "leak")]


def test_the_selections_use_the_f1_objective_and_the_target_accuracy():
    # The value a test re-derives pins an objective only if no other objective reaches the same
    # value on this pool, so the committed sources are what pin it.
    flag_source = inspect.getsource(helpers.choose_flag_thresholds)
    assert 'objective="f1"' in flag_source
    gate_source = inspect.getsource(helpers.choose_condition_gate)
    assert "target_accuracy=target_accuracy" in gate_source
    assert "min_coverage" not in gate_source
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert "target_accuracy=1.0" in source
    assert "min_coverage" not in source


def test_the_next_steps_exercise_delivers_t21_and_keeps_t12_in_review():
    # Next steps: target_accuracy 1.0 -> 0.9 lowers the gate, t21 (an alarm read right) is
    # dispatched, coverage rises and the risk among delivered outcomes falls a little.
    examples, results, golds = all_results("test")

    def run(target):
        policy = frozen_policy(target)
        kinds = {
            e.id: helpers.decide(e.fields["visit"], r, policy).kind
            for e, r in zip(examples, results, strict=True)
        }
        gold = {e.id: helpers.gold_outcome(g) for e, g in zip(examples, golds, strict=True)}
        delivered = [i for i, kind in kinds.items() if kind != "review"]
        wrong = sum(kinds[i] != gold[i] for i in delivered)
        return policy.gate, kinds, len(delivered), wrong

    gate_1, kinds_1, delivered_1, wrong_1 = run(1.0)
    gate_9, kinds_9, delivered_9, wrong_9 = run(0.9)
    assert gate_9 < gate_1
    assert [i for i, kind in kinds_1.items() if kind == "review"] == ["t07", "t12", "t21"]
    assert [i for i, kind in kinds_9.items() if kind == "review"] == ["t07", "t12"]
    assert kinds_9["t21"] == "dispatch"
    assert delivered_9 > delivered_1
    assert wrong_9 / delivered_9 < wrong_1 / delivered_1


def test_the_contact_sheet_refuses_an_empty_list():
    with pytest.raises(ValueError, match="at least one"):
        helpers.contact_sheet([])
    assert helpers.contact_sheet([("demo", "assets/photo-d01.png")]).startswith(b"\x89PNG")
