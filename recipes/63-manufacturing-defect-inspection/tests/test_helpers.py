"""Tests for recipe 63's helpers. They load the helpers by file path."""

import ast
import importlib.util
import inspect
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import pytest

from jev_cookbook import (
    DecisionResult,
    NoulAnswer,
    Provenance,
    ScoreAnswer,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import evaluate_outcomes, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

KINDS = ("scratch", "dent", "missing_component", "incorrect_assembly")


def noul(probability):
    return NoulAnswer(probability, Provenance.synthetic())


def score(*weights):
    total = 0
    for weight in weights:
        total += weight
    return ScoreAnswer.from_probabilities(
        [weight / total for weight in weights], list(helpers.LEVELS), Provenance.synthetic()
    )


LOW = score(80, 10, 5, 5)  # most probable level 0
MAJOR_SURE = score(4, 6, 80, 10)  # most probable level 2
MAJOR_UNSURE = score(4, 40, 44, 12)  # most probable level 2
# Most probable level 0. Where each answer's position and confidence sit against the cutoff and
# the gate of POLICY is asserted in the tests, not stated here.
LOW_UNSURE = score(44, 40, 12, 4)

# The two kinds whose every gold level is major or above, and the two surface kinds.
FAULTS = ("missing_component", "incorrect_assembly")
SURFACE = ("scratch", "dent")
NO_GATE = "no validated threshold"
LOW_CONFIDENCE = "confidence below the threshold"
ABOVE = "a confident severity at or above the cutoff"
BELOW = "a confident severity below the cutoff"


def answers(**overrides):
    """Five answers: every Noul a clear no and the severity low, then ``overrides``."""
    result = {kind: noul(0.05) for kind in KINDS}
    result["severity"] = LOW
    result.update(overrides)
    return result


POLICY = helpers.Policy(dict.fromkeys(KINDS, 0.5), 0.5, 0.6)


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
    thresholds = helpers.choose_noul_thresholds(results, golds)
    cutoff = helpers.choose_severity_cutoff(results, golds)
    gate, _candidates = helpers.choose_gate(
        results, golds, thresholds, cutoff, target_accuracy=target_accuracy
    )
    return helpers.Policy(thresholds, cutoff, gate)


def dispositions_of(split, policy):
    """``{id: (disposition, gold disposition)}`` for every unit of ``split`` under ``policy``."""
    examples, results, golds = all_results(split)
    return {
        e.id: (helpers.decide(e.fields["unit"], r, policy), helpers.gold_disposition(g))
        for e, r, g in zip(examples, results, golds, strict=True)
    }


def coverage_and_risk(rows):
    """``(delivered ids, wrong ids, coverage, risk)`` counted by hand, then checked against
    ``evaluate_outcomes``, so the direction of a change is not read from one calculation alone."""
    delivered = [i for i, (d, _gold) in rows.items() if d.kind != "review"]
    wrong = [i for i in delivered if rows[i][0].kind != rows[i][1]]
    coverage, risk = len(delivered) / len(rows), len(wrong) / len(delivered)
    report = evaluate_outcomes(
        [d.kind != "review" for d, _gold in rows.values()],
        [d.kind == gold for d, gold in rows.values()],
    )
    assert (report.n_total, report.n_answered) == (len(rows), len(delivered))
    assert math.isclose(report.coverage, coverage) and math.isclose(report.risk, risk)
    return delivered, wrong, coverage, risk


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "recipe63_build_fixtures_for_helpers_test", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_questions_are_built_by_python():
    questions = helpers.build_questions()
    assert list(questions) == [*KINDS, "severity"]
    kinds = [question.to_dict()["type"] for question in questions.values()]
    assert kinds == ["noul"] * 4 + ["score"]
    for kind in KINDS:
        assert questions[kind].instructions.startswith(helpers.CONTEXT)
        assert questions[kind].instructions.endswith(helpers.STATEMENTS[kind])
    assert "is not a defect" in helpers.CONTEXT
    assert questions["severity"].instructions.endswith(
        "Measure every scratch or dent by its longest side against the width of one screw head. "
        "How severe is the most severe defect on this unit?"
    )
    assert questions["severity"].criteria == list(helpers.LEVELS)
    assert helpers.LEVEL_NAMES == ("cosmetic", "minor", "major", "critical")
    assert helpers.MAJOR == 2


def test_every_rubric_level_stands_alone():
    # TypeSafe judges each level on its own, so no level may lean on its neighbours.
    for level in helpers.LEVELS:
        for word in ("previous", "above", "below", "worse", "better", "level"):
            assert word not in level.lower(), (word, level)


def test_no_proposition_is_worded_negatively():
    # A high noul must mean the defect is there: no "free of", "no", "not damaged" proposition.
    for kind in KINDS:
        statement = helpers.STATEMENTS[kind]
        assert "free of" not in statement
        assert not statement.startswith(("No ", "Nothing", "Not "))


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # One request per unit: the five questions are independent, so they share it. The key
    # covers the image's bytes, so a changed picture fails here.
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_every_photo_can_be_redrawn_from_its_manifest_entry():
    # A shared scene is rebuilt from the generator and parameters its entry records and compared
    # with the committed file. A function in build_fixtures.py is covered by the test that reruns
    # that script and compares every fixture, manifest and image byte. A different script
    # requires extending that regeneration test and this coverage assertion together.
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


def test_a_request_carries_the_photo_once_and_no_gold_field():
    fields = {"unit": "U-1", "photo": "assets/unit-v01.png"}
    state, assets = helpers.build_request(fields)
    assert list(state) == ["photo"]
    assert list(assets) == [state["photo"]]
    assert "U-1" not in json.dumps(state)


def test_the_gold_label_is_read_from_the_defects_drawn():
    assert helpers.gold_label(["scratch_medium", "connector_reversed"]) == {
        "scratch": True,
        "dent": False,
        "missing_component": False,
        "incorrect_assembly": True,
        "severity": {"scratch": 1, "incorrect_assembly": 3},
    }
    # A benign look-alike alters pixels but is none of the kinds.
    assert helpers.gold_label(["glare_streak", "corner_shadow"]) == {
        "scratch": False,
        "dent": False,
        "missing_component": False,
        "incorrect_assembly": False,
        "severity": {},
    }
    with pytest.raises(ValueError, match="is not one of"):
        helpers.gold_label(["rust_spot"])
    with pytest.raises(ValueError, match="two scratch defects"):
        helpers.gold_label(["scratch_fine", "scratch_long"])


def test_an_absent_connector_cannot_also_be_reversed():
    pair = ("connector_missing", "connector_reversed")
    for order in (pair, pair[::-1]):
        with pytest.raises(ValueError, match="cannot both be on one unit"):
            helpers.gold_label(order)
        with pytest.raises(ValueError, match="cannot both be on one unit"):
            helpers.gold_label(iter(["scratch_fine", *order]))  # a one-shot iterable
    # The other pairs are legal, and each keeps its own severity.
    missing_cover = helpers.gold_label(["connector_missing", "cover_reversed"])
    assert missing_cover["severity"] == {"missing_component": 3, "incorrect_assembly": 2}
    screw_reversed = helpers.gold_label(iter(["screw_missing", "connector_reversed"]))
    assert screw_reversed["severity"] == {"missing_component": 2, "incorrect_assembly": 3}
    assert helpers.gold_label(["connector_missing"])["severity"] == {"missing_component": 3}
    assert helpers.gold_label(["connector_reversed"])["severity"] == {"incorrect_assembly": 3}


def test_the_marks_measure_what_the_catalogue_says_against_one_screw_head():
    # The sizes the notebook's hard-case prose states, from the generator's own geometry: the
    # boundary scratch is 68 pixels, just under three screw heads (72), and labelled minor; the
    # long one is over three and labelled major.
    generator = load_generator()
    lengths = {
        name: round(math.dist(start, end)) for name, (start, end) in generator.SCRATCHES.items()
    }
    assert lengths == {
        "scratch_fine": 16,
        "scratch_medium": 50,
        "scratch_boundary": 68,
        "scratch_long": 111,
    }
    head = helpers.SCREW_HEAD
    for name, length in lengths.items():
        level = helpers.DEFECTS[name][1]
        expected = 0 if length <= head else 1 if length <= 3 * head else 2
        assert level == expected, name
    for name, ((left, top, right, bottom), _size) in generator.DENTS.items():
        longest = max(right - left, bottom - top)
        level = helpers.DEFECTS[name][1]
        if name == "dent_shallow":
            # Drawn at 50 percent of its 40-pixel box: 20 pixels, under one screw head.
            assert longest // 2 <= head and level == 0
        else:
            assert level == (1 if longest <= 3 * head else 2), name


def test_the_gold_disposition_rejects_at_major_and_above():
    assert helpers.gold_disposition({"severity": {}}) == "accept"
    assert helpers.gold_disposition({"severity": {"scratch": 1, "dent": 0}}) == "accept"
    assert helpers.gold_disposition({"severity": {"missing_component": 2}}) == "reject"
    assert helpers.gold_disposition({"severity": {"incorrect_assembly": 3, "dent": 1}}) == "reject"


def test_a_tag_is_decisive_only_when_no_other_defect_rejects_the_unit():
    assert helpers.decisive_kinds(helpers.gold_label(["screw_missing"])) == ["missing_component"]
    assert helpers.decisive_kinds(helpers.gold_label(["scratch_medium"])) == []
    both = helpers.gold_label(["screw_missing", "cover_reversed"])
    assert helpers.decisive_kinds(both) == []
    mixed = helpers.gold_label(["dent_wide", "connector_reversed"])
    assert helpers.decisive_kinds(mixed) == ["incorrect_assembly"]


def test_nothing_detected_is_an_accept_and_the_severity_is_not_read():
    disposition = helpers.decide("U-1", answers(severity=score(2, 2, 6, 90)), POLICY)
    assert (disposition.kind, disposition.reason, disposition.found) == (
        "accept",
        "no defect detected",
        (),
    )
    assert disposition.level is None and disposition.confidence is None


def test_a_confident_severity_at_or_above_the_cutoff_rejects():
    result = answers(missing_component=noul(0.9), severity=MAJOR_SURE)
    disposition = helpers.decide("U-1", result, POLICY)
    assert (disposition.kind, disposition.reason) == (
        "reject",
        "a confident severity at or above the cutoff",
    )
    assert disposition.found == ("missing_component",) and disposition.level == 2


def test_an_unsure_severity_is_a_review_never_an_accept_or_a_reject():
    result = answers(scratch=noul(0.9), dent=noul(0.8), severity=MAJOR_UNSURE)
    disposition = helpers.decide("U-1", result, POLICY)
    assert (disposition.kind, disposition.reason) == ("review", "confidence below the threshold")
    assert disposition.found == ("scratch", "dent")


def test_a_confident_severity_below_the_cutoff_accepts():
    disposition = helpers.decide("U-1", answers(scratch=noul(0.7)), POLICY)
    assert (disposition.kind, disposition.reason) == (
        "accept",
        "a confident severity below the cutoff",
    )


def test_the_test_answers_are_as_the_next_tests_assume():
    # The facts the tests below rely on, stated once so a change to them fails here by name.
    assert LOW_UNSURE.confidence < POLICY.gate <= LOW.confidence
    assert MAJOR_UNSURE.confidence < POLICY.gate <= MAJOR_SURE.confidence
    assert helpers.severity_position(LOW) < POLICY.cutoff
    assert helpers.severity_position(LOW_UNSURE) < POLICY.cutoff
    assert helpers.severity_position(MAJOR_SURE) >= POLICY.cutoff
    assert helpers.severity_position(MAJOR_UNSURE) >= POLICY.cutoff
    assert "confidence" not in helpers.CONFLICT_REASON
    assert helpers.CONFLICT_REASON not in (NO_GATE, LOW_CONFIDENCE, ABOVE, BELOW)


def test_the_conflict_kinds_are_the_kinds_the_catalogue_rates_major_or_above():
    # The rule sends a detected missing or wrongly fitted part with a low severity to review
    # because the gold table never rates such a defect below major. A surface kind has levels
    # below it, so the same contradiction cannot arise there.
    assert set(helpers.CONFLICT_KINDS) == set(FAULTS)
    for name, (kind, level) in helpers.DEFECTS.items():
        if kind in FAULTS:
            assert level >= helpers.MAJOR, name
    for kind in SURFACE:
        assert any(level < helpers.MAJOR for k, level in helpers.DEFECTS.values() if k == kind), (
            kind
        )


@pytest.mark.parametrize("surface", SURFACE)
def test_an_ordinary_surface_mark_with_a_trusted_low_severity_still_accepts(surface):
    disposition = helpers.decide("U-1", answers(**{surface: noul(0.9)}), POLICY)
    assert (disposition.kind, disposition.reason) == ("accept", BELOW)
    assert disposition.found == (surface,)


@pytest.mark.parametrize("fault", FAULTS)
def test_a_detected_fault_with_a_trusted_severity_below_the_cutoff_goes_to_review(fault):
    # The accept this replaces is the defect: a reversed or missing part is at least major, so
    # a trusted severity below the cutoff contradicts it and Python does not choose between them.
    disposition = helpers.decide("U-1", answers(**{fault: noul(0.9)}), POLICY)
    assert (disposition.kind, disposition.reason) == ("review", helpers.CONFLICT_REASON)
    assert disposition.found == (fault,)
    assert disposition.level == 0 and disposition.confidence == LOW.confidence
    assert disposition.position == helpers.severity_position(LOW) < POLICY.cutoff


@pytest.mark.parametrize("fault", FAULTS)
def test_the_conflict_boundaries_are_at_or_above_for_every_setting(fault):
    thresholds = dict.fromkeys(KINDS, 0.5)
    position, confidence = helpers.severity_position(LOW), LOW.confidence

    def run(*, cutoff=0.5, gate=0.6, probability=0.9):
        answered = answers(**{fault: noul(probability)})
        return helpers.decide("U-1", answered, helpers.Policy(thresholds, cutoff, gate))

    # The cutoff: a position exactly at it rejects, one step above it is a conflict.
    assert run(cutoff=position).kind == "reject"
    assert run(cutoff=math.nextafter(position, 1.0)).reason == helpers.CONFLICT_REASON
    # The gate: a confidence exactly at it is trusted, one step above it is not.
    assert run(gate=confidence).reason == helpers.CONFLICT_REASON
    assert run(gate=math.nextafter(confidence, 1.0)).reason == LOW_CONFIDENCE
    # The business threshold: a probability exactly at it detects the fault, one step below
    # does not, and nothing detected is an accept whose severity is never read.
    assert run(probability=0.5).reason == helpers.CONFLICT_REASON
    below = run(probability=math.nextafter(0.5, 0.0))
    assert (below.kind, below.reason, below.level) == ("accept", "no defect detected", None)


@pytest.mark.parametrize("fault", FAULTS)
def test_the_priorities_hold_with_a_detected_fault(fault):
    thresholds = dict.fromkeys(KINDS, 0.5)
    for severity, gate, expected in (
        # No validated gate comes first, whatever the severity says.
        (LOW, None, ("review", NO_GATE)),
        (MAJOR_SURE, None, ("review", NO_GATE)),
        # An untrusted severity is a confidence review, never the conflict.
        (LOW_UNSURE, 0.6, ("review", LOW_CONFIDENCE)),
        (MAJOR_UNSURE, 0.6, ("review", LOW_CONFIDENCE)),
        # A trusted severity at or above the cutoff rejects, with the fault detected.
        (MAJOR_SURE, 0.6, ("reject", ABOVE)),
        # A trusted severity below the cutoff is the conflict.
        (LOW, 0.6, ("review", helpers.CONFLICT_REASON)),
    ):
        result = answers(**{fault: noul(0.9)}, severity=severity)
        disposition = helpers.decide("U-1", result, helpers.Policy(thresholds, 0.5, gate))
        assert (disposition.kind, disposition.reason) == expected, (severity, gate)
    # With nothing detected the severity is not read, so an unsure one changes nothing.
    nothing = helpers.decide("U-1", answers(severity=LOW_UNSURE), POLICY)
    assert (nothing.kind, nothing.reason) == ("accept", "no defect detected")


@pytest.mark.parametrize("fault", FAULTS)
def test_mixed_signals_with_a_detected_fault(fault):
    # A surface mark beside the fault does not hide the conflict, and both are listed.
    both = answers(scratch=noul(0.7), dent=noul(0.7), **{fault: noul(0.9)})
    disposition = helpers.decide("U-1", both, POLICY)
    assert (disposition.kind, disposition.reason) == ("review", helpers.CONFLICT_REASON)
    assert disposition.found == ("scratch", "dent", fault)
    # Both faults together are one conflict review that names both.
    twin = answers(missing_component=noul(0.9), incorrect_assembly=noul(0.9))
    assert helpers.decide("U-1", twin, POLICY).found == FAULTS
    assert helpers.decide("U-1", twin, POLICY).reason == helpers.CONFLICT_REASON
    # A fault that stays under its threshold beside a surface mark is only a surface mark.
    quiet = answers(scratch=noul(0.7), **{fault: noul(0.4)})
    disposition = helpers.decide("U-1", quiet, POLICY)
    assert (disposition.kind, disposition.reason, disposition.found) == (
        "accept",
        BELOW,
        ("scratch",),
    )
    # The same mixed answers with a severity at or above the cutoff reject.
    sure = answers(scratch=noul(0.7), **{fault: noul(0.9)}, severity=MAJOR_SURE)
    assert helpers.decide("U-1", sure, POLICY).kind == "reject"


@pytest.mark.parametrize("fault", FAULTS)
def test_a_zero_gate_removes_only_the_confidence_reviews(fault):
    zero = helpers.Policy(dict.fromkeys(KINDS, 0.5), 0.5, 0.0)
    unsure = answers(**{fault: noul(0.9)}, severity=LOW_UNSURE)
    disposition = helpers.decide("U-1", unsure, zero)
    assert (disposition.kind, disposition.reason) == ("review", helpers.CONFLICT_REASON)
    sure_enough = answers(**{fault: noul(0.9)}, severity=MAJOR_UNSURE)
    assert helpers.decide("U-1", sure_enough, zero).kind == "reject"
    surface = helpers.decide("U-1", answers(scratch=noul(0.9), severity=LOW_UNSURE), zero)
    assert (surface.kind, surface.reason) == ("accept", BELOW)


@pytest.mark.parametrize("fault", FAULTS)
def test_the_queue_keeps_each_reviews_own_reason_and_the_answers_behind_it(fault):
    policy = POLICY
    cases = {
        "conflict": answers(**{fault: noul(0.9)}),
        "unsure": answers(**{fault: noul(0.9)}, severity=LOW_UNSURE),
        "reject": answers(**{fault: noul(0.9)}, severity=MAJOR_SURE),
        "surface": answers(scratch=noul(0.9)),
    }
    results = {unit: DecisionResult(result, "synthetic") for unit, result in cases.items()}
    dispositions = [helpers.decide(unit, result, policy) for unit, result in results.items()]
    queue = ReviewQueue()
    helpers.queue_reviews(queue, dispositions)
    pending = {entry.item["unit"]: entry for entry in queue.pending()}
    assert list(pending) == ["conflict", "unsure"]
    assert pending["conflict"].reason == helpers.CONFLICT_REASON
    assert pending["unsure"].reason == LOW_CONFIDENCE
    for unit in pending:
        assert pending[unit].item == {"unit": unit, "found": [fault], "severity": "cosmetic"}
        assert pending[unit].answer == results[unit].to_dict()
    # The stored answer is the whole result, so a reviewer sees the detection and the severity.
    stored = pending["conflict"].answer["answers"]
    assert stored[fault]["noul"] == 0.9 and stored["severity"]["type"] == "score"


def test_the_assembly_proposition_is_read_clause_by_clause():
    # An independent reading of the statement: the cover's arrow pointing down is true whether or
    # not the connector is there, and the key tab counts only on a connector that is there. The
    # reading uses what the generator draws, not the gold table, and must agree with every label.
    statement = helpers.STATEMENTS["incorrect_assembly"]
    assert "the connector is there and its key tab is not at its top-left corner" in statement
    assert "A missing connector alone does not make this true" in statement
    assert "whether or not the connector is there" in statement
    assert "or the connector's key tab is not" not in statement

    def literal(drawn):
        arrow_down = "cover_reversed" in drawn
        connector_there = "connector_missing" not in drawn
        return arrow_down or (connector_there and "connector_reversed" in drawn)

    generator = load_generator()
    labels = load_labels(RECIPE)
    missing_alone, missing_with_cover = [], []
    for ident, _split, _unit, _base, drawn, _answers in generator.ROWS:
        if ident == "d01":
            continue  # the demo unit carries no label
        assert labels[ident]["incorrect_assembly"] == literal(drawn), ident
        assert labels[ident]["missing_component"] == (
            "connector_missing" in drawn or "screw_missing" in drawn
        ), ident
        assert not {"connector_missing", "connector_reversed"} <= set(drawn), ident
        if "connector_missing" in drawn:
            (missing_with_cover if "cover_reversed" in drawn else missing_alone).append(ident)
    # Both readings are exercised in the fixtures: an absent connector alone, and an absent
    # connector beside a reversed cover.
    assert missing_alone and missing_with_cover


def test_with_no_validated_gate_every_detected_defect_is_a_review():
    policy = helpers.Policy(dict.fromkeys(KINDS, 0.5), 0.5, None)
    result = answers(incorrect_assembly=noul(0.9), severity=MAJOR_SURE)
    disposition = helpers.decide("U-1", result, policy)
    assert (disposition.kind, disposition.reason) == ("review", "no validated threshold")


def test_a_setting_outside_zero_to_one_is_an_error():
    with pytest.raises(ValueError, match="gate"):
        helpers.decide("U-1", answers(), helpers.Policy(dict.fromkeys(KINDS, 0.5), 0.5, 1.5))
    with pytest.raises(ValueError, match="cutoff"):
        helpers.decide("U-1", answers(), helpers.Policy(dict.fromkeys(KINDS, 0.5), -0.1, 0.5))


def test_the_rule_holds_over_a_grid_of_answers():
    # Every combination of three probabilities of yes for each of two kinds (the other two held
    # at a clear no) and three severities: the disposition follows the rule whatever the
    # answers are. A detected missing component under a trusted low severity is a conflict.
    for p_scratch, p_missing, severity in itertools.product(
        (0.1, 0.5, 0.9), (0.1, 0.5, 0.9), (LOW, MAJOR_SURE, MAJOR_UNSURE)
    ):
        result = answers(scratch=noul(p_scratch), missing_component=noul(p_missing))
        result["severity"] = severity
        disposition = helpers.decide("grid", result, POLICY)
        if p_scratch < 0.5 and p_missing < 0.5:
            assert disposition.kind == "accept"
        elif severity is MAJOR_SURE:
            assert disposition.kind == "reject"
        elif severity is MAJOR_UNSURE:
            assert disposition.kind == "review"
            assert disposition.reason == LOW_CONFIDENCE
        elif p_missing >= 0.5:
            assert (disposition.kind, disposition.reason) == ("review", helpers.CONFLICT_REASON)
        else:
            assert disposition.kind == "accept"


def expected_disposition(result, policy):
    """The rule written out again from its description, without calling ``decide``."""
    found = [kind for kind in KINDS if result[kind].noul >= policy.thresholds[kind]]
    if not found:
        return "accept", "no defect detected"
    if policy.gate is None:
        return "review", NO_GATE
    severity = result["severity"]
    if severity.confidence < policy.gate:
        return "review", LOW_CONFIDENCE
    if severity.score / (len(helpers.LEVELS) - 1) >= policy.cutoff:
        return "reject", ABOVE
    if "missing_component" in found or "incorrect_assembly" in found:
        return "review", helpers.CONFLICT_REASON
    return "accept", BELOW


def test_the_rule_holds_over_every_combination_of_the_four_kinds_and_the_gate_settings():
    # Three probabilities of yes for each of the four kinds, four severities and three gates
    # (none, zero and the usual one): the reason and the disposition follow the written rule,
    # a zero gate never gives a confidence reason, and every reason of the rule is reached.
    reached = set()
    for ps, pd, pm, pa, severity, gate in itertools.product(
        *[(0.1, 0.5, 0.9)] * 4, (LOW, LOW_UNSURE, MAJOR_SURE, MAJOR_UNSURE), (None, 0.0, 0.6)
    ):
        result = answers(
            scratch=noul(ps),
            dent=noul(pd),
            missing_component=noul(pm),
            incorrect_assembly=noul(pa),
            severity=severity,
        )
        policy = helpers.Policy(dict.fromkeys(KINDS, 0.5), 0.5, gate)
        disposition = helpers.decide("grid", result, policy)
        expected = expected_disposition(result, policy)
        assert (disposition.kind, disposition.reason) == expected
        if gate == 0.0:
            assert disposition.reason != LOW_CONFIDENCE
        reached.add(expected)
    assert {reason for _kind, reason in reached} == {
        "no defect detected",
        NO_GATE,
        LOW_CONFIDENCE,
        ABOVE,
        helpers.CONFLICT_REASON,
        BELOW,
    }


def test_the_gate_is_none_when_no_cutoff_reaches_the_target():
    result = answers(scratch=noul(0.9), severity=MAJOR_SURE)
    gold = helpers.gold_label(["scratch_medium"])  # minor, so rejecting it is wrong
    thresholds = dict.fromkeys(KINDS, 0.5)
    assert helpers.choose_gate([result], [gold], thresholds, 0.5, target_accuracy=1.0) == (None, 1)
    assert helpers.choose_gate([answers()], [gold], thresholds, 0.5, target_accuracy=1.0) == (
        None,
        0,
    )


def test_queue_reviews_writes_only_the_reviews_of_the_test_split():
    policy = frozen_policy()
    examples, results, _golds = all_results("test")
    dispositions = [
        helpers.decide(e.fields["unit"], r, policy) for e, r in zip(examples, results, strict=True)
    ]
    queue = ReviewQueue()
    helpers.queue_reviews(queue, dispositions)
    by_unit = {e.fields["unit"]: r for e, r in zip(examples, results, strict=True)}
    for item in queue.pending():
        assert item.answer == by_unit[item.item["unit"]].to_dict()
    pending = [(item.item, item.reason) for item in queue.pending()]
    assert pending == [
        (
            {"unit": "U-4213", "found": ["scratch", "incorrect_assembly"], "severity": "major"},
            "confidence below the threshold",
        ),
        (
            {
                "unit": "U-4218",
                "found": ["scratch", "dent", "incorrect_assembly"],
                "severity": "minor",
            },
            "confidence below the threshold",
        ),
    ]


def test_the_fixture_set_covers_every_combination_and_every_decisive_tag():
    labels = load_labels(RECIPE)
    for split in ("validation", "test"):
        rows = [labels[e.id] for e in load_inputs(RECIPE) if e.split == split]
        combinations = Counter(helpers.truth_combination(r) for r in rows)
        assert len(combinations) == 16, split  # every truth combination of the four kinds
        for kind in KINDS:
            assert any(r[kind] for r in rows) and not all(r[kind] for r in rows)
            assert any(kind in helpers.decisive_kinds(r) for r in rows), (split, kind)


def test_the_named_hard_cases_are_in_both_scored_splits():
    generator = load_generator()
    drawn = {row[0]: row[4] for row in generator.ROWS}
    labels = load_labels(RECIPE)
    for split in ("validation", "test"):
        ids = [e.id for e in load_inputs(RECIPE) if e.split == split]
        clean = [i for i in ids if helpers.truth_combination(labels[i]) == (False,) * 4]
        assert any(not drawn[i] for i in clean), split  # a unit with nothing on it
        assert any("glare_streak" in drawn[i] for i in clean), split  # light that looks like a mark
        assert any("corner_shadow" in drawn[i] for i in clean), (
            split
        )  # shadow that looks like a dent
        assert any("scratch_boundary" in drawn[i] for i in ids), split  # just under the line
        mixed = [
            i
            for i in ids
            if len(set(labels[i]["severity"].values())) >= 2
            and helpers.gold_disposition(labels[i]) == "reject"
        ]
        assert mixed, split  # several defects of different severity on one unit


def test_stored_answers_are_not_all_right_above_the_frozen_gate():
    # Re-derive the gate on validation with the selection written out, then require a test unit
    # with a detected defect whose severity lands on the wrong side of the cutoff at a confidence
    # at or above the gate: a mistake the gate lets through, which is what evaluating on test
    # exists to catch.
    _examples, val_results, val_golds = all_results("validation")
    thresholds = helpers.choose_noul_thresholds(val_results, val_golds)
    cutoff = helpers.choose_severity_cutoff(val_results, val_golds)
    right, confidence = [], []
    for result, gold in zip(val_results, val_golds, strict=True):
        if any(result[kind].noul >= thresholds[kind] for kind in KINDS):
            right.append(helpers.severity_is_right(result, gold, cutoff))
            confidence.append(result["severity"].confidence)
    gate = select_confidence_threshold(right, confidence, target_accuracy=1.0)

    examples, test_results, test_golds = all_results("test")
    wrong_and_confident = [
        e.id
        for e, result, gold in zip(examples, test_results, test_golds, strict=True)
        if any(result[kind].noul >= thresholds[kind] for kind in KINDS)
        and not helpers.severity_is_right(result, gold, cutoff)
        and result["severity"].confidence >= gate
    ]
    assert wrong_and_confident == ["t06"]


def test_a_missed_defect_is_accepted_without_reading_the_severity():
    # t10's reversed connector is critical, but its Noul stays under the threshold, so nothing
    # is detected and the gate never sees the unit: the error the gate cannot catch.
    policy = frozen_policy()
    examples, results, golds = all_results("test")
    by_id = {
        e.id: (helpers.decide(e.fields["unit"], r, policy), g)
        for e, r, g in zip(examples, results, golds, strict=True)
    }
    disposition, gold = by_id["t10"]
    assert (disposition.kind, disposition.reason) == ("accept", "no defect detected")
    assert helpers.gold_disposition(gold) == "reject"


def test_the_selections_use_the_f1_objective_and_the_target_accuracy():
    # The value a test re-derives pins an objective only if no other objective reaches the same
    # value on this pool, so the committed sources are what pin it.
    noul_source = inspect.getsource(helpers.choose_noul_thresholds)
    assert 'objective="f1"' in noul_source
    cutoff_source = inspect.getsource(helpers.choose_severity_cutoff)
    assert 'objective="f1"' in cutoff_source
    gate_source = inspect.getsource(helpers.choose_gate)
    assert "target_accuracy=target_accuracy" in gate_source
    assert "min_coverage" not in gate_source
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert "target_accuracy=1.0" in source
    assert "min_coverage" not in source


def test_the_next_steps_exercise_at_a_target_accuracy_of_0_95():
    # Next steps: target_accuracy 1.0 -> 0.95 lowers the gate and nothing else is retuned.
    strict, relaxed = frozen_policy(1.0), frozen_policy(0.95)
    assert relaxed.gate < strict.gate
    assert (relaxed.thresholds, relaxed.cutoff) == (strict.thresholds, strict.cutoff)

    # validation: the lower gate lets v06 through and the boundary scratch is rejected against a
    # gold accept, the one wrong delivery. v18 passes the gate with it and is rejected rightly.
    val_1, val_95 = dispositions_of("validation", strict), dispositions_of("validation", relaxed)
    assert (val_1["v06"][0].kind, val_1["v06"][0].reason) == ("review", LOW_CONFIDENCE)
    assert (val_95["v06"][0].kind, val_95["v06"][1]) == ("reject", "accept")
    assert (val_95["v18"][0].kind, val_95["v18"][1]) == ("reject", "reject")
    delivered_1, wrong_1, coverage_1, risk_1 = coverage_and_risk(val_1)
    delivered_95, wrong_95, coverage_95, risk_95 = coverage_and_risk(val_95)
    assert wrong_1 == [] and wrong_95 == ["v06"]
    assert set(delivered_95) - set(delivered_1) == {"v06", "v18"}
    assert set(delivered_1) <= set(delivered_95)
    # Both measures rise: two more units are delivered and one of them is wrong. The values come
    # from the hand count in coverage_and_risk, which also agrees with evaluate_outcomes.
    assert coverage_95 > coverage_1 and risk_95 > risk_1 == 0.0
    assert coverage_95 == len(delivered_95) / len(val_95)
    assert risk_95 == 1 / len(delivered_95)

    # test: t13 stays a confidence review, and t18 passes the lower gate. Its severity sits just
    # under the cutoff while a reversed cover is detected, so the earlier rule accepted it against
    # a gold reject. It is now reviewed at both targets, with a different reason.
    test_1, test_95 = dispositions_of("test", strict), dispositions_of("test", relaxed)
    for ident in ("t13", "t18"):
        assert test_1[ident][1] == test_95[ident][1] == "reject"
        assert test_1[ident][0].kind == test_95[ident][0].kind == "review"
    assert test_1["t13"][0].reason == test_95["t13"][0].reason == LOW_CONFIDENCE
    assert test_1["t18"][0].reason == LOW_CONFIDENCE
    assert test_95["t18"][0].reason == helpers.CONFLICT_REASON
    t18 = test_95["t18"][0]
    assert "incorrect_assembly" in t18.found
    assert strict.gate > t18.confidence >= relaxed.gate
    assert t18.position < relaxed.cutoff
    assert [i for i, (d, _gold) in test_1.items() if d.kind == "review"] == ["t13", "t18"]
    assert [i for i, (d, _gold) in test_95.items() if d.kind == "review"] == ["t13", "t18"]
    # Every test disposition is the same at both targets, so coverage and risk do not move.
    assert [d.kind for d, _gold in test_1.values()] == [d.kind for d, _gold in test_95.values()]
    assert coverage_and_risk(test_1) == coverage_and_risk(test_95)


def test_a_zero_gate_on_test_reviews_only_the_conflict_and_changes_one_outcome():
    # The no-gate comparison: t18 is a conflict review with no gate and a confidence review with
    # the frozen gate, a changed reason with an unchanged outcome. t13 is the one changed outcome.
    frozen = frozen_policy()
    gated = dispositions_of("test", frozen)
    ungated = dispositions_of("test", helpers.Policy(frozen.thresholds, frozen.cutoff, 0.0))
    reviews = {i: d.reason for i, (d, _gold) in ungated.items() if d.kind == "review"}
    assert reviews == {"t18": helpers.CONFLICT_REASON}
    outcome_changes = [i for i in gated if gated[i][0].kind != ungated[i][0].kind]
    reason_changes = [
        i
        for i in gated
        if gated[i][0].kind == ungated[i][0].kind and gated[i][0].reason != ungated[i][0].reason
    ]
    assert outcome_changes == ["t13"] and reason_changes == ["t18"]
    assert (ungated["t13"][0].kind, ungated["t13"][1]) == ("reject", "reject")
    assert gated["t18"][0].reason == LOW_CONFIDENCE
    # A gate of 0 trusts every severity, but a conflict still reviews, so coverage is below 1.
    assert coverage_and_risk(ungated)[2] < 1.0
