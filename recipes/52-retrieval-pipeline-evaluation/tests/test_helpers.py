"""Tests for recipe 52's helpers. They load the helpers by file path."""

import importlib.util
import json
import random
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from jev_cookbook import (
    AuditedBackend,
    ChoiceAnswer,
    Provenance,
    ScoreAnswer,
    ScriptedBackend,
    get_backend,
    load_helpers,
)
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, load_responses, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _builder():
    spec = importlib.util.spec_from_file_location(
        "recipe52_helpers_builder", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BUILDER = _builder()
SPECS = {row[0]: row[4] for row in BUILDER.ROWS}


def spec_backend(example):
    """A backend that answers any request about ``example`` from the fixture author's spec, the
    same answers the stored fixtures hold. The notebook shares stage one between the
    configurations, so a request a configuration sends only when it runs alone (the filter
    question without the rerank question, say) has no stored answer to replay."""
    return BUILDER.SpecBackend(example.fields, SPECS[example.id])


def run_all(example, configs=None):
    """Run each configuration alone on one fixture example through its own audited backend,
    returning ``{config: (PipelineRun, audit entry)}``."""
    out = {}
    for config in configs or helpers.CONFIGS:
        backend = AuditedBackend(spec_backend(example))
        run = helpers.run_pipeline(backend, example.id, example.fields, config)
        out[config] = (run, backend.audit())
    return out


# --------------------------------------------------------------------------------------------
# The strong-form stored-answers check, above every parametrized test in this file so the recipe
# guard's body extraction never swallows a decorator that belongs to a later function.
# --------------------------------------------------------------------------------------------


def test_stored_answers_are_not_all_right():
    # Mirror the notebook's threshold selection: the full pipeline's verdict answers on
    # validation (a run that kept no evidence made no request, so it has no confidence to rank),
    # target_accuracy=1.0. Then require a wrong `test` verdict at or above the frozen threshold:
    # a mistake the gate would still let through.
    backend = get_backend(fixtures=responses_path(RECIPE))
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)

    def verdict(example):
        run = helpers.run_pipeline(backend, example.id, example.fields, "full")
        return run.verdict

    validation = [e for e in examples if e.split == "validation" and e.id in labels]
    val_answers = {e.id: verdict(e) for e in validation}
    asked = [e for e in validation if val_answers[e.id] is not None]
    correct = [val_answers[e.id].choice == labels[e.id]["verdict"] for e in asked]
    confidence = [val_answers[e.id].confidence for e in asked]
    threshold = select_confidence_threshold(correct, confidence, target_accuracy=1.0)

    test = [e for e in examples if e.split == "test" and e.id in labels]
    wrong_and_confident = []
    for e in test:
        a = verdict(e)
        if a is not None and a.choice != labels[e.id]["verdict"] and a.confidence >= threshold:
            wrong_and_confident.append(e.id)
    assert wrong_and_confident == ["t08"]


def test_the_notebook_selects_the_threshold_by_target_accuracy_not_min_coverage():
    """The committed ``gate`` cell, read from the notebook's source rather than from a printed
    label (which an edit could change without re-executing), must still select the threshold
    with ``target_accuracy=1.0`` and not with ``min_coverage``."""
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "gate")
    source = "".join(cell["source"])
    assert "target_accuracy=1.0" in source
    assert "min_coverage" not in source


@pytest.mark.parametrize("empty_validation", [False, True])
def test_unattainable_calibration_reviews_a_verdict_at_confidence_one(
    empty_validation, monkeypatch, capsys
):
    certain_wrong = _run_with(["a-p1"], _verdict([1.0, 0.0, 0.0]))
    assert certain_wrong.verdict.confidence == 1.0
    validation_run = _run_with([], None) if empty_validation else certain_wrong
    monkeypatch.setattr(
        helpers, "run_configurations", lambda *args: dict.fromkeys(args[3], validation_run)
    )
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    gate = next(cell for cell in notebook["cells"] if cell["id"] == "gate")
    scope = {
        "helpers": helpers,
        "select_confidence_threshold": select_confidence_threshold,
        "val_examples": [SimpleNamespace(id="v01", fields={})],
        "labels": {"v01": {"verdict": helpers.CONTRADICTED}},
        "backend": None,
        "calls_so_far": lambda: 0,
        "selection": "",
        "check": "",
    }
    exec("".join(gate["source"]), scope)
    assert scope["thresholds"] == dict.fromkeys(helpers.CONFIGS)
    assert scope["threshold"] is None
    assert "accepted validation verdicts" not in capsys.readouterr().out
    outcome = helpers.finalize(certain_wrong, scope["threshold"])
    assert (outcome.outcome, outcome.verdict, outcome.proposed, outcome.reason) == (
        helpers.REVIEW,
        None,
        helpers.SUPPORTED,
        helpers.REASON_UNCALIBRATED,
    )


# --------------------------------------------------------------------------------------------
# The questions, the states and the replay keys
# --------------------------------------------------------------------------------------------


def test_questions_are_built_by_python():
    questions = helpers.build_questions()
    assert list(questions) == ["keep", "relevance", "verdict"]
    assert list(questions["keep"].criteria) == ["bears_on_claim", "does_not_bear"]
    assert list(questions["verdict"].criteria) == [
        "supported",
        "contradicted",
        "not_enough_evidence",
    ]
    assert len(questions["relevance"].criteria) == 4
    assert len(set(questions["relevance"].criteria)) == 4
    # No level's text refers to another level: each is judged on its own.
    assert not any(
        re.search(r"\b(more|less|higher|lower)\b.*\bthan\b", level)
        for level in questions["relevance"].criteria
    )


def test_each_configuration_asks_exactly_the_questions_it_needs():
    names = {c: helpers.stage_one_questions(c) for c in helpers.CONFIGS}
    assert names["none"] is None
    assert list(names["filter"]) == ["keep"]
    assert list(names["rerank"]) == ["relevance"]
    assert list(names["full"]) == ["keep", "relevance"]
    assert list(helpers.verdict_questions()) == ["verdict"]


def test_the_state_carries_no_python_owned_value():
    assert helpers.stage_one_state("C", "P") == {"claim": "C", "passage": "P"}
    assert helpers.verify_state("C", ["A", "B"]) == {
        "claim": "C",
        "evidence": ["A", "B"],
    }


def test_every_replay_key_in_the_fixtures_matches_what_the_pipeline_asks():
    # Each example lists, in order, the keys of every request the notebook makes for it: the
    # shared stage one, then each distinct verdict request of the configurations its split runs.
    stored = load_responses(RECIPE)
    for example in load_inputs(RECIPE):
        backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)))
        helpers.run_configurations(
            backend, example.id, example.fields, helpers.RUN_CONFIGS[example.split]
        )
        audit = backend.audit()
        keys = [call["replay_key"] for call in audit["calls"]]
        assert audit["decide_calls"] == audit["distinct_requests"], example.id
        assert list(example.replay_keys) == keys, example.id
        assert all(key in stored for key in keys)
        assert all(len(key) == 64 for key in keys)


def test_the_fixture_sizes():
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    sizes = {s: sum(e.split == s for e in examples) for s in ("demo", "validation", "test")}
    assert sizes == {"demo": 3, "validation": 8, "test": 10}
    verdicts = {
        s: sorted(labels[e.id]["verdict"] for e in examples if e.split == s)
        for s in ("validation", "test")
    }
    assert (
        verdicts["validation"]
        == ["contradicted"] * 2 + ["not_enough_evidence"] * 2 + ["supported"] * 4
    )
    assert (
        verdicts["test"] == ["contradicted"] * 2 + ["not_enough_evidence"] * 2 + ["supported"] * 6
    )
    assert len(load_responses(RECIPE)) == 135
    assert {entry["model"] for entry in load_responses(RECIPE).values()} == {"synthetic"}


# --------------------------------------------------------------------------------------------
# Python's candidate list
# --------------------------------------------------------------------------------------------


def test_only_the_two_mirrored_passages_are_removed_as_repeats():
    examples = {e.id: e for e in load_inputs(RECIPE)}
    removed = {}
    for ident, example in examples.items():
        kept = {c.passage_id for c in helpers.candidates(example.fields)}
        listed = [p["passage_id"] for p in example.fields["passages"]]
        removed[ident] = [p for p in listed if p not in kept]
    assert {k: v for k, v in removed.items() if v} == {"v05": ["v05-p3"], "t05": ["t05-p3"]}
    assert helpers.DUPLICATE_JACCARD == 0.8
    # Whatever it removed, no gold evidence passage was lost, and no two kept passages overlap
    # at or above the cutoff.
    labels = load_labels(RECIPE)
    for ident, example in examples.items():
        cands = helpers.candidates(example.fields)
        ids = {c.passage_id for c in cands}
        if ident in labels:
            assert set(labels[ident]["evidence"]) <= ids, ident
        for i, a in enumerate(cands):
            for b in cands[i + 1 :]:
                assert helpers.word_overlap(a.text, b.text) < helpers.DUPLICATE_JACCARD


def test_positions_are_the_retrieval_order_after_removal():
    example = next(e for e in load_inputs(RECIPE) if e.id == "t05")
    assert [(c.passage_id, c.position) for c in helpers.candidates(example.fields)] == [
        ("t05-p1", 0),
        ("t05-p2", 1),
        ("t05-p4", 2),
        ("t05-p5", 3),
    ]


# --------------------------------------------------------------------------------------------
# The top-k cut holds whatever the model answers
# --------------------------------------------------------------------------------------------


def _keep_answer(rng):
    p = rng.choice([rng.uniform(0.01, 0.49), rng.uniform(0.51, 0.99)])
    return ChoiceAnswer.from_probabilities(
        {helpers.KEEP: p, helpers.DROP: 1 - p}, Provenance.synthetic()
    )


def _relevance_answer(rng):
    raw = [rng.random() + 0.01 for _ in range(4)]
    total = sum(raw)
    return ScoreAnswer.from_probabilities(
        [r / total for r in raw], helpers.RELEVANCE_LEVELS, Provenance.synthetic()
    )


@pytest.mark.parametrize("config", helpers.CONFIGS)
def test_the_evidence_is_a_short_repeat_free_sublist_whatever_the_answers(config):
    rng = random.Random(52)
    examples = load_inputs(RECIPE)
    for _ in range(40):
        for example in examples:
            cands = helpers.candidates(example.fields)
            keep = {c.passage_id: _keep_answer(rng) for c in cands}
            relevance = {c.passage_id: _relevance_answer(rng) for c in cands}
            evidence = helpers.select_evidence(cands, config, keep, relevance)
            ids = [c.passage_id for c in evidence]
            assert len(ids) <= helpers.TOP_K
            assert len(ids) == len(set(ids))
            assert set(ids) <= {c.passage_id for c in cands}
            assert all(c in cands for c in evidence)
            if "filter" in helpers.CONFIG_STAGES[config]:
                assert all(keep[i].choice == helpers.KEEP for i in ids)
                kept = [c for c in cands if keep[c.passage_id].choice == helpers.KEEP]
                assert len(ids) == min(helpers.TOP_K, len(kept))
            else:
                assert len(ids) == min(helpers.TOP_K, len(cands))
            if "rerank" in helpers.CONFIG_STAGES[config]:
                scores = [
                    (-relevance[i].score, next(c.position for c in cands if c.passage_id == i))
                    for i in ids
                ]
                assert scores == sorted(scores)
            else:
                positions = [c.position for c in evidence]
                assert positions == sorted(positions)


def test_a_filter_that_drops_everything_leaves_no_evidence_and_no_verdict_request():
    example = next(e for e in load_inputs(RECIPE) if e.id == "t04")
    cands = helpers.candidates(example.fields)
    drop_all = {
        c.passage_id: ChoiceAnswer.from_probabilities(
            {helpers.KEEP: 0.1, helpers.DROP: 0.9}, Provenance.synthetic()
        )
        for c in cands
    }
    assert helpers.select_evidence(cands, "filter", drop_all, {}) == ()

    class Refuses:
        def decide(self, state, questions):
            raise AssertionError("no request may be made without evidence")

    assert helpers.ask_verdict(Refuses(), example.fields["claim"], ()) is None


def test_notebook_hard_case_shows_review_when_every_passage_is_dropped(capsys):
    def drop_passage(state, questions, rng):
        assert set(questions) == {"keep", "relevance"}
        return {"keep": helpers.DROP, "relevance": [1, 0, 0, 0]}

    def unexpected_answer(answer):
        pytest.fail("there is no verdict answer to display")

    hard = next(e for e in load_inputs(RECIPE) if e.id == "d01")
    backend = AuditedBackend(ScriptedBackend(drop_passage))
    cands, keep, relevance = helpers.ask_stage_one(backend, hard.fields, "full")

    def calls_so_far():
        return backend.audit()["decide_calls"]

    before = calls_so_far()
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    boundary = next(cell for cell in notebook["cells"] if cell["id"] == "boundary")
    scope = {
        "helpers": helpers,
        "hard": hard,
        "backend": backend,
        "cands": cands,
        "keep": keep,
        "relevance": relevance,
        "calls_so_far": calls_so_far,
        "show_answer": unexpected_answer,
    }
    exec("".join(boundary["source"]), scope)
    assert calls_so_far() == before
    assert scope["run_d01_full"].verdict is None
    assert scope["run_d01_full"].evidence == ()
    assert (
        "request B: 0 requests. Outcome is review (no passage was kept as evidence)."
        in capsys.readouterr().out
    )


def test_the_ties_in_expected_relevance_go_to_the_earlier_retrieval_position():
    rng = random.Random(7)
    example = next(e for e in load_inputs(RECIPE) if e.id == "t01")
    cands = helpers.candidates(example.fields)
    same = _relevance_answer(rng)
    relevance = {c.passage_id: same for c in cands}
    evidence = helpers.select_evidence(cands, "rerank", {}, relevance)
    assert [c.passage_id for c in evidence] == ["t01-p1", "t01-p2"]


# --------------------------------------------------------------------------------------------
# The gate rule holds whatever the model answers
# --------------------------------------------------------------------------------------------


def _run_with(evidence_ids, answer):
    cands = tuple(helpers.Candidate(i, f"text {i}", n) for n, i in enumerate(evidence_ids))
    return helpers.PipelineRun("x", "full", cands, cands, {}, {}, answer)


def _verdict(probabilities):
    return ChoiceAnswer.from_probabilities(
        dict(zip(helpers.VERDICTS, probabilities, strict=True)), Provenance.synthetic()
    )


def test_finalize_answers_only_at_or_above_the_threshold_and_cites_the_evidence():
    rng = random.Random(3)
    for _ in range(300):
        raw = [rng.random() + 0.01 for _ in range(3)]
        probabilities = [r / sum(raw) for r in raw]
        answer = _verdict(probabilities)
        gate = rng.random()
        outcome = helpers.finalize(_run_with(["a-p1", "a-p2"], answer), gate)
        assert outcome.evidence_ids == ("a-p1", "a-p2")
        assert outcome.proposed == answer.choice
        if answer.confidence >= gate:
            assert outcome.outcome == helpers.ANSWERED
            assert outcome.verdict == answer.choice in helpers.VERDICTS
            assert outcome.reason == "confidence reaches the threshold"
        else:
            assert outcome.outcome == helpers.REVIEW
            assert outcome.verdict is None
            assert outcome.reason == "confidence below the threshold"


def test_not_enough_evidence_is_gated_like_every_other_verdict():
    low = _verdict([0.30, 0.25, 0.45])
    high = _verdict([0.05, 0.05, 0.90])
    assert helpers.finalize(_run_with(["a-p1"], low), 0.5).outcome == helpers.REVIEW
    assert helpers.finalize(_run_with(["a-p1"], high), 0.5).verdict == helpers.NOT_ENOUGH


def test_no_evidence_is_a_review_at_any_threshold_and_never_a_verdict():
    for gate in (0.0, 0.5, 1.0):
        outcome = helpers.finalize(_run_with([], None), gate)
        assert (outcome.outcome, outcome.verdict, outcome.reason) == (
            "review",
            None,
            "no passage was kept as evidence",
        )


def test_a_threshold_outside_the_unit_interval_is_refused():
    run = _run_with(["a-p1"], _verdict([0.8, 0.1, 0.1]))
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            helpers.finalize(run, bad)


def test_an_outcome_cannot_state_a_verdict_without_evidence_or_a_review_with_one():
    with pytest.raises(ValueError):
        helpers.Outcome("x", "answered", "supported", (), helpers.REASON_CONFIDENT, "supported")
    with pytest.raises(ValueError):
        helpers.Outcome("x", "answered", "made_up", ("a",), helpers.REASON_CONFIDENT, "made_up")
    with pytest.raises(ValueError):
        helpers.Outcome("x", "review", "supported", ("a",), helpers.REASON_CONFIDENCE, "supported")


def test_answer_supported_needs_an_answered_outcome_with_the_gold_verdict():
    ok = helpers.Outcome(
        "x", "answered", "supported", ("a",), helpers.REASON_CONFIDENT, "supported"
    )
    wrong = helpers.Outcome(
        "x", "answered", "contradicted", ("a",), helpers.REASON_CONFIDENT, "contradicted"
    )
    held = helpers.Outcome("x", "review", None, ("a",), helpers.REASON_CONFIDENCE, "supported")
    assert helpers.answer_supported(ok, "supported")
    assert not helpers.answer_supported(wrong, "supported")
    assert not helpers.answer_supported(held, "supported")


def test_evidence_complete_needs_every_gold_passage_and_is_undefined_without_any():
    assert helpers.evidence_complete(("a", "b"), ["a", "b"]) is True
    assert helpers.evidence_complete(("a",), ["a", "b"]) is False
    assert helpers.evidence_complete(("a",), []) is None


# --------------------------------------------------------------------------------------------
# The composition: which questions share a request, and which wait for an answer
# --------------------------------------------------------------------------------------------


def test_request_counts_per_configuration_on_one_example():
    # t01 has 4 candidate passages. Stage one sends one request per passage (the filter and the
    # reranking question share it in the full pipeline); the verdict is one more request.
    example = next(e for e in load_inputs(RECIPE) if e.id == "t01")
    runs = run_all(example)
    assert {c: r[1]["decide_calls"] for c, r in runs.items()} == {
        "none": 1,
        "filter": 5,
        "rerank": 5,
        "full": 5,
    }
    assert {c: r[1]["distinct_requests"] for c, r in runs.items()} == {
        "none": 1,
        "filter": 5,
        "rerank": 5,
        "full": 5,
    }


def test_a_run_that_keeps_no_evidence_makes_only_the_stage_one_requests():
    example = next(e for e in load_inputs(RECIPE) if e.id == "t04")
    runs = run_all(example, ("filter", "full"))
    assert runs["filter"][1]["decide_calls"] == 4
    assert runs["filter"][0].verdict is None
    assert runs["full"][1]["decide_calls"] == 4
    assert runs["full"][0].evidence == ()


def test_the_evidence_each_configuration_reads_for_the_demo_hard_case():
    example = next(e for e in load_inputs(RECIPE) if e.id == "d01")
    runs = run_all(example, helpers.RUN_CONFIGS["demo"])
    evidence = {c: [x.passage_id for x in r[0].evidence] for c, r in runs.items()}
    assert evidence == {"none": ["d01-p1", "d01-p2"], "full": ["d01-p2"]}
    # The filter's stored answer for the second fact is a (mildly confident) drop.
    full = runs["full"][0]
    assert full.keep["d01-p4"].choice == helpers.DROP
    assert full.keep["d01-p4"].probabilities[helpers.KEEP] == 0.3


def test_the_audit_names_the_verdict_request_last_and_after_every_stage_one_request():
    example = next(e for e in load_inputs(RECIPE) if e.id == "t10")
    backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)))
    helpers.run_pipeline(backend, example.id, example.fields, "full")
    audit = backend.audit()
    assert audit["decide_calls"] == 5
    stage_one_keys = [c["replay_key"] for c in audit["calls"][:4]]
    assert len(set(stage_one_keys)) == 4
    assert audit["calls"][4]["replay_key"] not in stage_one_keys


def test_verifier_ablation_reuses_the_evidence_and_stops_before_the_verdict_request():
    example = next(e for e in load_inputs(RECIPE) if e.id == "t10")
    gold = load_labels(RECIPE)[example.id]["verdict"]
    backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)))
    prepared = helpers.prepare_pipeline(backend, example.id, example.fields, "full")
    outcome = helpers.finalize(prepared, 0.0)
    assert outcome.evidence_ids
    assert (outcome.outcome, outcome.verdict, outcome.reason) == (
        helpers.REVIEW,
        None,
        helpers.REASON_UNVERIFIED,
    )
    assert not helpers.answer_supported(outcome, gold)
    stage_one = backend.audit()
    assert stage_one["decide_calls"] == len(prepared.candidates) == 4

    verified = helpers.verify_run(backend, example.fields["claim"], prepared)
    assert prepared.verdict is None
    assert verified.evidence == prepared.evidence
    assert verified.verdict is not None
    with_verification = backend.audit()
    assert with_verification["decide_calls"] == stage_one["decide_calls"] + 1
    assert with_verification["calls"][:-1] == stage_one["calls"]


# --------------------------------------------------------------------------------------------
# What the stored answers hold, typed from the fixtures
# --------------------------------------------------------------------------------------------


def test_the_stored_answers_include_confident_mistakes_and_gated_reviews_on_test():
    backend = get_backend(fixtures=responses_path(RECIPE))
    labels = load_labels(RECIPE)
    outcomes = {}
    for example in load_inputs(RECIPE):
        if example.split != "test":
            continue
        run = helpers.run_pipeline(backend, example.id, example.fields, "full")
        outcomes[example.id] = run
    # t08: a decoy that reads as relevant makes the verifier confidently say "supported".
    assert outcomes["t08"].verdict.choice == "supported"
    assert labels["t08"]["verdict"] == "not_enough_evidence"
    # t09: the right verdict with low confidence.
    assert outcomes["t09"].verdict.choice == "supported"
    assert outcomes["t09"].verdict.confidence < 0.25
    # t04: every passage dropped, so no verdict was asked for.
    assert outcomes["t04"].verdict is None


def test_raising_the_repeat_cutoff_lets_the_near_copy_crowd_out_the_second_fact(monkeypatch):
    # The notebook's first exercise: at 0.9 the near-copy on t05 is no longer removed, and a
    # filter that keeps every passage with a fact in it hands the verifier the copy, not the
    # second fact. Re-derived here through the shared helpers, with the answers written out.
    example = next(e for e in load_inputs(RECIPE) if e.id == "t05")
    keep_ids = {"t05-p2", "t05-p3", "t05-p5"}

    def keeps(cands):
        out = {}
        for c in cands:
            p = 0.9 if c.passage_id in keep_ids else 0.1
            out[c.passage_id] = ChoiceAnswer.from_probabilities(
                {helpers.KEEP: p, helpers.DROP: round(1 - p, 4)}, Provenance.synthetic()
            )
        return out

    committed = helpers.candidates(example.fields)
    assert len(committed) == 4
    assert [
        c.passage_id for c in helpers.select_evidence(committed, "filter", keeps(committed), {})
    ] == [
        "t05-p2",
        "t05-p5",
    ]
    monkeypatch.setattr(helpers, "DUPLICATE_JACCARD", 0.9)
    raised = helpers.candidates(example.fields)
    assert len(raised) == 5
    assert [c.passage_id for c in helpers.select_evidence(raised, "filter", keeps(raised), {})] == [
        "t05-p2",
        "t05-p3",
    ]


def test_word_overlap_of_two_passages_with_no_words_is_zero():
    assert helpers.word_overlap("", "") == 0.0
    assert helpers.word_overlap("...", "!!") == 0.0
    assert helpers.word_overlap("a b", "") == 0.0
    assert helpers.word_overlap("a b", "b c") == pytest.approx(1 / 3)


# --------------------------------------------------------------------------------------------
# The shared run, the evidence-backed rate and each configuration's own gate
# --------------------------------------------------------------------------------------------


def test_the_shared_run_selects_and_verifies_what_each_configuration_alone_would():
    # Every configuration read off the shared run gets the evidence and the verdict it gets when
    # it runs alone, and standalone_requests counts the requests that lone run sends.
    for example in load_inputs(RECIPE):
        configs = helpers.RUN_CONFIGS[example.split]
        shared = helpers.run_configurations(
            spec_backend(example), example.id, example.fields, configs
        )
        alone = run_all(example, configs)
        for config in configs:
            run, audit = alone[config]
            assert shared[config].evidence == run.evidence, (example.id, config)
            assert (shared[config].verdict is None) == (run.verdict is None)
            if run.verdict is not None:
                assert shared[config].verdict.probabilities == run.verdict.probabilities
            assert helpers.standalone_requests(shared[config]) == audit["decide_calls"]
        backend = AuditedBackend(spec_backend(example))
        prepared = helpers.prepare_pipeline(backend, example.id, example.fields, "full")
        assert (
            helpers.standalone_requests(prepared, verify=False) == backend.audit()["decide_calls"]
        )


def test_the_shared_run_asks_stage_one_once_and_each_verdict_once():
    # t01 has 4 candidate passages. Alone, the four configurations send 1 + 5 + 5 + 5 = 16
    # requests; together they send the 4 stage-one requests once and 3 distinct verdicts
    # (filter and full select the same evidence, so they share one).
    example = next(e for e in load_inputs(RECIPE) if e.id == "t01")
    backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)))
    runs = helpers.run_configurations(backend, example.id, example.fields, helpers.CONFIGS)
    audit = backend.audit()
    assert audit["decide_calls"] == audit["distinct_requests"] == 7
    assert runs["filter"].evidence == runs["full"].evidence
    assert sum(helpers.standalone_requests(run) for run in runs.values()) == 16
    # Each configuration reads only the answers to its own stage-one questions.
    assert (runs["none"].keep, runs["none"].relevance) == ({}, {})
    assert runs["filter"].relevance == {} and len(runs["filter"].keep) == 4
    assert runs["rerank"].keep == {} and len(runs["rerank"].relevance) == 4


def test_the_whole_notebook_sends_no_request_twice_and_the_bound_counts_every_path():
    budget = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    backend = AuditedBackend(get_backend(fixtures=responses_path(RECIPE)))
    for example in load_inputs(RECIPE):
        helpers.run_configurations(
            backend, example.id, example.fields, helpers.RUN_CONFIGS[example.split]
        )
    audit = backend.audit()
    assert audit["decide_calls"] == audit["distinct_requests"] == budget["requests"] == 135
    assert "distinct" not in budget
    # Stage one depends on no answer: one request per candidate passage. At most one verdict per
    # configuration per example, whatever the answers select.
    bound = sum(
        len(helpers.candidates(e.fields)) + len(helpers.RUN_CONFIGS[e.split])
        for e in load_inputs(RECIPE)
    )
    assert budget["at_most"] == bound == 162


def test_evidence_backed_needs_a_supported_answer_and_every_gold_passage():
    answered = helpers.Outcome(
        "x", helpers.ANSWERED, "supported", ("a",), helpers.REASON_CONFIDENT, "supported"
    )
    both = helpers.Outcome(
        "x", helpers.ANSWERED, "supported", ("a", "b"), helpers.REASON_CONFIDENT, "supported"
    )
    review = helpers.Outcome(
        "x", helpers.REVIEW, None, ("a", "b"), helpers.REASON_CONFIDENCE, "supported"
    )
    assert helpers.answer_supported(answered, "supported")
    assert not helpers.evidence_backed(answered, "supported", ["a", "b"])
    assert helpers.evidence_backed(both, "supported", ["a", "b"])
    assert not helpers.evidence_backed(review, "supported", ["a", "b"])
    assert not helpers.evidence_backed(both, "contradicted", ["a", "b"])
    nee = helpers.Outcome(
        "x",
        helpers.ANSWERED,
        "not_enough_evidence",
        ("a",),
        helpers.REASON_CONFIDENT,
        "not_enough_evidence",
    )
    assert helpers.evidence_backed(nee, "not_enough_evidence", [])


def _validation_thresholds():
    backend = get_backend(fixtures=responses_path(RECIPE))
    labels = load_labels(RECIPE)
    validation = [e for e in load_inputs(RECIPE) if e.split == "validation"]
    runs = {
        e.id: helpers.run_configurations(backend, e.id, e.fields, helpers.CONFIGS)
        for e in validation
    }
    thresholds = {}
    for config in helpers.CONFIGS:
        asked = [e for e in validation if runs[e.id][config].verdict is not None]
        correct = [runs[e.id][config].verdict.choice == labels[e.id]["verdict"] for e in asked]
        confidence = [runs[e.id][config].verdict.confidence for e in asked]
        thresholds[config] = select_confidence_threshold(correct, confidence, target_accuracy=1.0)
    return thresholds


def test_each_configuration_fits_its_own_threshold_and_only_none_differs():
    thresholds = _validation_thresholds()
    assert thresholds == pytest.approx({"none": 0.73, "filter": 0.55, "rerank": 0.55, "full": 0.55})


def test_t02_is_right_without_its_second_fact_so_only_answer_support_counts_it():
    example = next(e for e in load_inputs(RECIPE) if e.id == "t02")
    gold = load_labels(RECIPE)["t02"]
    assert gold == {"verdict": "supported", "evidence": ["t02-p2", "t02-p4"]}
    thresholds = _validation_thresholds()
    backend = get_backend(fixtures=responses_path(RECIPE))
    runs = helpers.run_configurations(backend, example.id, example.fields, helpers.CONFIGS)
    flags = {}
    for config, run in runs.items():
        outcome = helpers.finalize(run, thresholds[config])
        flags[config] = (
            [c.passage_id for c in run.evidence],
            helpers.answer_supported(outcome, gold["verdict"]),
            helpers.evidence_backed(outcome, gold["verdict"], gold["evidence"]),
        )
    assert flags == {
        "none": (["t02-p1", "t02-p2"], False, False),
        "filter": (["t02-p2"], True, False),
        "rerank": (["t02-p2", "t02-p4"], True, True),
        "full": (["t02-p2"], True, False),
    }
    assert runs["full"].verdict.confidence == pytest.approx(0.7)


@pytest.mark.parametrize("same_evidence", [True, False])
def test_the_demo_cells_reuse_the_full_verdict_when_none_reads_the_same_passages(same_evidence):
    # The notebook's d01 cells ask the full pipeline's verdict first, then run `none` through
    # verify_configurations with that run. Live, the full cut could pick the first TOP_K passages
    # in retrieval order, which is what `none` reads; that verdict request is then identical and
    # must not be sent twice. Offline the cuts differ, and `none` sends its own one request.
    hard = next(e for e in load_inputs(RECIPE) if e.id == "d01")
    backend = AuditedBackend(spec_backend(hard))
    cands, keep, relevance = helpers.ask_stage_one(backend, hard.fields, "full")
    if same_evidence:
        evidence = tuple(cands[: helpers.TOP_K])
    else:
        evidence = helpers.select_evidence(cands, "full", keep, relevance)
    verdict_full = helpers.ask_verdict(backend, hard.fields["claim"], evidence)
    run_full = helpers.PipelineRun(
        hard.id, "full", tuple(cands), evidence, keep, relevance, verdict_full
    )
    before = backend.audit()["decide_calls"]
    prepared = helpers.prepare_configurations(backend, hard.id, hard.fields, ("none",))
    runs = helpers.verify_configurations(
        backend, hard.fields["claim"], {"full": run_full, **prepared}
    )
    sent = backend.audit()["decide_calls"] - before
    assert runs["full"].verdict is verdict_full
    if same_evidence:
        assert runs["none"].evidence == evidence
        assert sent == 0
        assert runs["none"].verdict is verdict_full
    else:
        assert runs["none"].evidence != evidence
        assert sent == 1
    audit = backend.audit()
    assert audit["decide_calls"] == audit["distinct_requests"]
