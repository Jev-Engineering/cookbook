"""Tests for recipe 98's helpers. They load the helpers by file path."""

import ast
import importlib.util
import json
from pathlib import Path

import pytest

from jev_cookbook import (
    BoxAnswer,
    ChoiceAnswer,
    NoulAnswer,
    Provenance,
    ScoreAnswer,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import noul_confidence
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

BOX = {"top": 0.25, "bottom": 0.5, "left": 0.125, "right": 0.5}
OBLIQUE = ("belt-overload", "sensor-signal", "conveyor-bearing", "sensor-bracket")


def noul(probability):
    return NoulAnswer(probability, Provenance.synthetic())


def box(confidence):
    return BoxAnswer(BOX, confidence, Provenance.synthetic())


def fields(**changes):
    base = {
        "seed": 7,
        "target_characters": 6000,
        "sections": 4,
        "evidence_section": 2,
        "summary_points": True,
        "incident": "pump-winding",
        "panel": "assets/panel-v01.png",
    }
    return {**base, **changes}


def replay_backend():
    return get_backend(
        fixtures=responses_path(RECIPE), images=True, long_context=True, model=helpers.MODEL
    )


def test_questions_are_built_by_python():
    questions = helpers.decision_questions()
    assert list(questions) == ["cause", "isolated", "severity", "panel_shows", "component"]
    kinds = [question.to_dict()["type"] for question in questions.values()]
    assert kinds == ["choice", "noul", "score", "noul", "box"]
    assert list(questions["cause"].to_dict()["criteria"]) == [
        "electrical",
        "mechanical",
        "process",
        "not_stated",
    ]
    assert len(questions["severity"].to_dict()["criteria"]) == 4
    assert "`maintenance_record`" in questions["isolated"].to_dict()["instructions"]
    assert "`control_panel`" in questions["component"].to_dict()["instructions"]


def test_the_section_question_offers_the_summary_and_every_real_section():
    record = helpers.build_record(fields(sections=5))
    criteria = helpers.section_question(record).to_dict()["criteria"]
    assert list(criteria) == ["summary", "s01", "s02", "s03", "s04"]
    assert criteria["s03"].endswith(", day 3")


def test_every_replay_key_in_the_fixtures_matches_the_current_requests():
    # The fixture validator cannot see question drift; this test can. Each example lists its
    # keys in the order the notebook sends them: full, retrieved, the staged first request and,
    # when that answer names a section, the staged second request for that section. The key
    # covers the image's bytes and the whole record, so a changed picture or text fails here.
    backend = replay_backend()
    for example in load_inputs(RECIPE):
        f = example.fields
        first = helpers.staged_first_request(f)
        requests = [helpers.full_request(f), helpers.retrieved_request(f), first]
        result = backend.decide(first.state, first.questions, assets=first.assets)
        picked = result.answers["section"].choice
        if picked != helpers.SUMMARY:
            requests.append(helpers.staged_second_request(f, picked))
        expected = tuple(replay_key(r.state, r.questions, assets=r.assets) for r in requests)
        assert example.replay_keys == expected, example.id


def test_the_same_fields_always_give_the_same_record():
    one, two = helpers.build_record(fields()), helpers.build_record(fields())
    assert one.text == two.text
    assert helpers.build_record(fields(seed=8)).text != one.text


def test_the_entry_goes_where_the_fields_say():
    record = helpers.build_record(fields(sections=6, evidence_section=4))
    section, paragraph = record.evidence
    assert section == 4
    assert record.sections[4].paragraphs[paragraph] == record.evidence_text
    assert "logged on day 4" in record.sections[0].paragraphs[0]
    in_summary = helpers.build_record(fields(evidence_section=0))
    assert in_summary.evidence == (0, 1)
    quiet = helpers.build_record(fields(summary_points=False))
    assert "day 2" not in quiet.sections[0].paragraphs[0]


def test_a_record_out_of_range_is_an_error():
    with pytest.raises(ValueError, match="2 to 12 sections"):
        helpers.build_record(fields(sections=13))
    with pytest.raises(ValueError, match="2 to 12 sections"):
        helpers.build_record(fields(sections=4, evidence_section=4))


def test_the_record_is_about_the_size_asked_for():
    for size in (6000, 60000):
        length = len(helpers.build_record(fields(target_characters=size)).text)
        assert 0.9 * size <= length <= 1.2 * size, (size, length)


def test_keyword_retrieval_finds_plain_entries_and_misses_the_oblique_ones():
    for incident in helpers.INCIDENTS:
        f = fields(incident=incident, target_characters=20000, sections=6, evidence_section=3)
        sent = helpers.evidence_sent(f, helpers.retrieved_request(f))
        assert sent == (incident not in OBLIQUE), incident


def test_retrieval_never_returns_a_paragraph_that_scores_zero():
    record = helpers.build_record(fields(incident="belt-overload"))
    picked = helpers.retrieve(record)
    assert len(picked) <= helpers.TOP_K
    assert all(helpers.keyword_score(text) > 0 for _s, _p, text in picked)
    assert helpers.keyword_score("The pump TRIPPED, a fault; it failed.") == 3


def test_the_full_request_sends_the_whole_record():
    f = fields()
    request = helpers.full_request(f)
    assert request.state["maintenance_record"] == helpers.build_record(f).text
    assert helpers.evidence_sent(f, request)


def test_the_staged_arm_sends_a_second_request_only_for_a_named_section():
    f = fields()
    assert len(helpers.requests_for(f, "staged", helpers.SUMMARY)) == 1
    first, second = helpers.requests_for(f, "staged", "s02")
    assert "section" in first.questions and "section" not in second.questions
    assert not helpers.evidence_sent(f, first)
    assert helpers.evidence_sent(f, second)
    assert not helpers.evidence_sent(f, helpers.staged_second_request(f, "s01"))
    with pytest.raises(ValueError, match="summary"):
        helpers.staged_second_request(f, helpers.SUMMARY)
    with pytest.raises(ValueError, match="unknown arm"):
        helpers.requests_for(f, "everything")


def test_a_summary_entry_reaches_the_staged_first_request():
    f = fields(evidence_section=0)
    assert helpers.evidence_sent(f, helpers.staged_first_request(f))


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


def test_a_confident_yes_with_a_confident_rectangle_is_located():
    found = helpers.locate(noul(0.9), box(0.9), 0.3, 0.8)
    assert (found.kind, found.reason) == ("located", "confident rectangle")
    assert found.box == BOX and found.outcome == ("located", BOX)


def test_a_confident_no_is_absent_and_ignores_the_rectangle():
    found = helpers.locate(noul(0.1), box(0.99), 0.3, 0.8)
    assert found.outcome == ("absent", None)


def test_an_unconfident_presence_answer_is_a_review_never_an_absence():
    # confidence 2 * max(p, 1 - p) - 1: 0.6 for p = 0.8, 0.2 for p = 0.4
    assert helpers.locate(noul(0.4), box(0.99), 0.3, 0.8).outcome == ("review", None)
    assert helpers.locate(noul(0.8), box(0.99), 0.7, 0.8).outcome == ("review", None)
    assert helpers.locate(noul(0.8), box(0.99), 0.6, 0.8).kind == "located"


def test_a_probability_of_exactly_one_half_is_not_a_yes():
    assert helpers.locate(noul(0.5), box(0.99), 0.0, 0.8).outcome == ("absent", None)


def test_a_review_is_never_an_absence_over_a_grid_of_probabilities_and_thresholds():
    # 101 probabilities (0.00 to 1.00) by 5 thresholds: below the threshold the outcome is a
    # review; at or above it, an absence is the answer "no" and nothing else.
    for step in range(101):
        probability = step / 100
        confidence = noul_confidence([probability])[0]
        for threshold in (0.0, 0.25, 0.5, 0.75, 1.0):
            found = helpers.locate(noul(probability), box(0.99), threshold, 0.0)
            if confidence < threshold:
                assert found.kind == "review", (probability, threshold)
            elif probability <= 0.5:
                assert found.kind == "absent", (probability, threshold)
            else:
                assert found.kind == "located", (probability, threshold)


def test_a_rectangle_without_enough_confidence_is_a_review():
    missing = helpers.locate(noul(0.9), box(None), 0.3, 0.0)
    assert (missing.kind, missing.reason) == ("review", "the rectangle has no confidence")
    low = helpers.locate(noul(0.9), box(0.5), 0.3, 0.8)
    assert (low.kind, low.reason) == ("review", "confidence below the threshold")
    assert helpers.locate(noul(0.9), box(0.8), 0.3, 0.8).kind == "located"


def test_a_locate_threshold_outside_zero_to_one_is_an_error():
    with pytest.raises(ValueError, match="presence_threshold"):
        helpers.locate(noul(0.9), box(0.9), 1.1, 0.8)
    with pytest.raises(ValueError, match="box_threshold"):
        helpers.locate(noul(0.9), box(0.9), 0.3, -0.1)


def test_the_isolation_gate_is_a_band_around_one_half():
    assert helpers.isolated_outcome(noul(0.9), 0.5) is True
    assert helpers.isolated_outcome(noul(0.1), 0.5) is False
    assert helpers.isolated_outcome(noul(0.6), 0.5) == "review"
    assert helpers.isolated_outcome(noul(0.4), 0.5) == "review"
    with pytest.raises(ValueError, match="threshold"):
        helpers.isolated_outcome(noul(0.9), 1.5)


def test_a_gated_decision_is_a_review_with_the_documented_reason():
    provenance = Provenance.synthetic()
    answers = {
        "cause": ChoiceAnswer.from_probabilities(
            {"electrical": 0.55, "mechanical": 0.15, "process": 0.15, "not_stated": 0.15},
            provenance,
        ),
        "isolated": noul(0.95),
        "severity": ScoreAnswer.from_probabilities(
            [0.1, 0.7, 0.1, 0.1], helpers.SEVERITY, provenance
        ),
        "panel_shows": noul(0.95),
        "component": box(0.9),
    }
    open_gates = helpers.decide_task(answers, helpers.Policy(0.0, 0.0, 0.0, 0.0, 0.0))
    assert (open_gates.cause, open_gates.isolated, open_gates.severity) == ("electrical", True, 1)
    assert open_gates.location.kind == "located" and open_gates.reasons == {}
    shut = helpers.decide_task(answers, helpers.Policy(1.0, 1.0, 1.0, 1.0, 1.0))
    assert (shut.cause, shut.isolated, shut.severity, shut.location.kind) == ("review",) * 4
    assert set(shut.reasons.values()) == {"confidence below the threshold"}
    assert helpers.GATED == "confidence below the threshold" and helpers.REVIEW == "review"
    with pytest.raises(ValueError, match="box threshold"):
        helpers.Policy(0.0, 0.0, 0.0, 0.0, 1.5)


def test_policies_are_chosen_on_validation_only():
    test_tasks = [e for e in load_inputs(RECIPE) if e.split == "test"]
    with pytest.raises(ValueError, match="validation"):
        helpers.select_policy(test_tasks, {}, {})


def test_select_policy_pins_a_minimum_coverage_of_one_half():
    # The objective is pinned by the committed source, not by the thresholds it happens to give.
    source = (RECIPE / "helpers.py").read_text("utf-8")
    assert "select_confidence_threshold(correct, confidence, min_coverage=min_coverage)" in source
    assert "def select_policy(tasks, runs, labels, min_coverage: float = 0.5)" in source
    assert "target_accuracy" not in source


def test_the_notebook_freezes_each_arm_through_select_policy():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert "helpers.select_policy(validation, runs[arm], labels)" in source
    assert "select_confidence_threshold(" not in source


def test_stored_answers_are_not_all_right():
    # A wrong answer anywhere is a weak guard: it would pass even if a gate caught every mistake.
    # This re-derives the full arm's frozen isolation gate the notebook's way, through
    # helpers.select_policy on validation, and requires a wrong `test` answer at or above it: a
    # mistake the gate still lets through, which is what evaluating on `test` exists to catch.
    backend = replay_backend()
    labels = load_labels(RECIPE)
    examples = [e for e in load_inputs(RECIPE) if e.id in labels]
    runs = {e.id: helpers.run_arm(backend, e.fields, "full") for e in examples}
    validation = [e for e in examples if e.split == "validation"]
    policy = helpers.select_policy(validation, runs, labels)

    def right(example):
        return (runs[example.id].answers["isolated"].noul > 0.5) == labels[example.id]["isolated"]

    wrong_and_confident = [
        e.id
        for e in examples
        if e.split == "test"
        and not right(e)
        and noul_confidence([runs[e.id].answers["isolated"].noul])[0] >= policy.isolated
    ]
    assert wrong_and_confident, "expected at least one confidently wrong test answer"


def test_a_synthetic_accounting_row_reports_no_tokens_or_cost():
    backend = replay_backend()
    labels = load_labels(RECIPE)
    tasks = [e for e in load_inputs(RECIPE) if e.id in labels and e.split == "test"][:2]
    runs = {e.id: helpers.run_arm(backend, e.fields, "retrieved") for e in tasks}
    row = helpers.accounting_row("retrieved", tasks, runs, "synthetic")
    assert row["characters"] == helpers.resources(tasks, runs)["characters"] > 0
    assert row["input_tokens"] is None and row["cost_usd"] is None


def _capture():
    spec = importlib.util.spec_from_file_location("recipe98_capture", RECIPE / "capture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_capture_refuses_without_the_live_opt_in(monkeypatch, tmp_path):
    capture = _capture()
    monkeypatch.delenv("JEV_COOKBOOK_LIVE", raising=False)
    monkeypatch.setattr("sys.argv", ["capture.py", "--output", str(tmp_path / "new")])
    with pytest.raises(SystemExit, match="JEV_COOKBOOK_LIVE=1"):
        capture.main()
    assert not (tmp_path / "new").exists()


def test_capture_never_writes_into_the_recipe_or_an_existing_folder(tmp_path):
    capture = _capture()
    with pytest.raises(SystemExit, match="outside this recipe"):
        capture.check_output(RECIPE / "recorded")
    with pytest.raises(SystemExit, match="must be new"):
        capture.check_output(tmp_path)
    assert capture.check_output(tmp_path / "new") == (tmp_path / "new").resolve()
