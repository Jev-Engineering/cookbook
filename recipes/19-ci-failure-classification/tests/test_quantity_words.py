"""Quantities the notebook and README state in words, each re-derived from the committed fixtures
and helpers and pinned to its literal value, together with the sentence that states it."""

import json
from collections import Counter
from pathlib import Path

import pytest

from jev_cookbook import ChoiceAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold, selective_curve
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split
from jev_cookbook.simulation import ActionLog, ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

# The four answers "One answer up close" shows, in the order the notebook shows them.
SHOWN_IDS = ("demo-01-dep-surfaces", "v-dep-04-fartrim", "demo-02-unknown-flaky", "v-tr-01")


def _flat(text):
    return " ".join(text.split())


def _notebook():
    return json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))


def _markdown():
    cells = _notebook()["cells"]
    return _flat(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def _readme():
    return _flat((RECIPE / "README.md").read_text(encoding="utf-8"))


def _examples():
    return {e.id: e for e in load_inputs(RECIPE)}


def _answers():
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    return {
        e.id: backend.decide(helpers.build_state(e.fields), questions)["outcome"]
        for e in load_inputs(RECIPE)
    }


def _validation_sweep_inputs():
    labels = load_labels(RECIPE)
    answers = _answers()
    val = select_split(load_inputs(RECIPE), "validation")
    correct = [answers[e.id].choice == labels[e.id] for e in val]
    confidence = [answers[e.id].confidence for e in val]
    return correct, confidence


def _threshold():
    correct, confidence = _validation_sweep_inputs()
    return select_confidence_threshold(correct, confidence, target_accuracy=1.0)


def _classify_split(split, threshold):
    answers = _answers()
    actions, queue = ActionLog(), ReviewQueue()
    for e in select_split(load_inputs(RECIPE), split):
        helpers.classify(
            e.fields["build_id"], answers[e.id], threshold, actions=actions, queue=queue
        )
    return actions, queue


def _keyword_baseline(full_log):
    if helpers.DEPENDENCY_RE.search(full_log):
        return helpers.DEPENDENCY_PROBLEM
    if helpers.INFRASTRUCTURE_RE.search(full_log):
        return helpers.INFRASTRUCTURE_FAILURE
    if helpers.FAILURE_RE.search(full_log):
        return helpers.TEST_REGRESSION
    return helpers.UNKNOWN


def test_the_threshold_these_pins_use_is_the_frozen_one():
    assert _threshold() == pytest.approx(0.44)


def test_there_are_four_outcomes():
    """The notebook and README say Jev picks one of four outcomes, and the notebook speaks of the
    four outcomes, the quarter-share of the four and the confusion matrix over all four."""
    assert len(helpers.build_questions()["outcome"].criteria) == 4
    assert len(helpers.OUTCOMES) == 4
    markdown = _markdown()
    for phrase in (
        "picks exactly one of four outcomes",
        "Every one of the four goes through the same",
        "because the four outcomes are exclusive",
        "fixed to the four outcomes the use case names",
        "even quarter-share of the four",
        "an even split across the four",
        "for every one of the four outcomes alike",
        "over all four outcomes",
    ):
        assert phrase in markdown, phrase
    readme = _readme()
    assert "picks exactly one of four outcomes" in readme
    assert "every one of the four goes through the same" in readme


def test_three_of_the_four_workflows_name_an_automated_remedy():
    """Three of the four workflows log an automated remedy; the notebook calls those three
    outcomes substantive."""
    assert len(helpers.WORKFLOWS) == 4
    automated = []
    for outcome in helpers.OUTCOMES:
        actions, queue = ActionLog(), ReviewQueue()
        confident = ChoiceAnswer.from_probabilities(
            {name: (0.97 if name == outcome else 0.01) for name in helpers.OUTCOMES},
            Provenance.synthetic(),
        )
        helpers.classify("build-1", confident, 0.5, actions=actions, queue=queue)
        if len(actions) == 1:
            automated.append(outcome)
    assert len(automated) == 3
    markdown = _markdown()
    assert "Three of those four workflows name an automated remedy" in markdown
    assert "one of the three substantive outcomes" in markdown
    assert "Three of the four workflows name an automated remedy" in _readme()


def test_the_decisive_line_sits_more_than_twenty_lines_past_the_first_failure():
    lines = _examples()["v-dep-04-fartrim"].fields["full_log"].splitlines()
    first_failure = next(i for i, line in enumerate(lines) if helpers.FAILURE_RE.search(line))
    decisive = next(i for i, line in enumerate(lines) if "ModuleNotFoundError" in line)
    gap = decisive - first_failure
    assert gap == 28
    assert gap > 20
    assert "sits more than twenty lines past the first failure" in _markdown()


def test_the_decisive_line_is_buried_past_22_passing_test_lines():
    lines = _examples()["v-dep-04-fartrim"].fields["full_log"].splitlines()
    passing = [line for line in lines if line.startswith("tests/test_module_")]
    assert len(passing) == 22
    assert "buried past 22 lines of unrelated passing tests" in _markdown()


def test_the_far_trim_excerpt_keeps_two_windows():
    excerpt = helpers.build_state(_examples()["v-dep-04-fartrim"].fields)["log_excerpt"]
    windows = [w for w in excerpt.split("\n...\n") if w.strip()]
    assert len(windows) == 2
    markdown = _markdown()
    assert "The gap between the two kept windows" in markdown
    assert "carries two decisive-looking windows" in markdown


def test_the_notebook_shows_four_typed_answers_up_close():
    code = ["".join(c["source"]) for c in _notebook()["cells"] if c["cell_type"] == "code"]
    assert sum(source.count("show_answer(") for source in code) == 4
    assert all(shown in _examples() for shown in SHOWN_IDS)
    assert len(SHOWN_IDS) == 4
    markdown = _markdown()
    assert "look at four typed answers" in markdown
    assert "Applying that frozen threshold to the four answers shown above" in markdown


def test_the_far_trim_answer_leaves_weight_on_the_other_three_outcomes():
    answer = _answers()["v-dep-04-fartrim"]
    others = [name for name in answer.probabilities if name != answer.choice]
    assert len(others) == 3
    assert "more weight left on the other three outcomes" in _markdown()


def test_the_four_shown_answers_produce_three_workflows_two_of_them_automated():
    answers = _answers()
    actions, queue = ActionLog(), ReviewQueue()
    workflows = []
    for shown in SHOWN_IDS:
        diagnosis = helpers.classify(
            shown, answers[shown], _threshold(), actions=actions, queue=queue
        )
        workflows.append(diagnosis.workflow)
    assert len(set(workflows)) == 3
    assert len(Counter(entry["kind"] for entry in actions.to_dicts())) == 2
    markdown = _markdown()
    assert "produces three different workflows: two automated remedies" in markdown


def test_accepted_and_correct_builds_two_arrays():
    built = helpers.accepted_and_correct([], {})
    assert len(built) == 2
    assert "builds the two arrays" in _markdown()


def test_both_splits_log_all_three_substantive_workflows_and_all_four_rows():
    for split in ("validation", "test"):
        actions, queue = _classify_split(split, _threshold())
        kinds = set(Counter(entry["kind"] for entry in actions.to_dicts()))
        assert len(kinds) == 3, split
        fired = kinds | {
            entry["item"]["workflow"]
            for entry in queue.to_dicts()
            if entry["reason"] == "no option fits"
        }
        assert len(fired) == 4, split
    markdown = _markdown()
    assert "4 of each of the three substantive workflows" in markdown
    assert "logged across all three substantive workflows" in markdown
    assert "both split the same four workflows" in markdown


def test_14_validation_builds_clear_the_gate_two_of_them_confident_unknown():
    """The validation paragraph says 14 of the 19 builds clear the gate, and the gate sweep
    points back to it as the paragraph about the two confident `unknown` builds."""
    threshold = _threshold()
    answers = _answers()
    val = select_split(load_inputs(RECIPE), "validation")
    cleared = [e.id for e in val if answers[e.id].confidence >= threshold]
    assert len(cleared) == 14
    confident_unknown = [e for e in cleared if answers[e].choice == helpers.UNKNOWN]
    assert len(confident_unknown) == 2
    markdown = _markdown()
    assert "14 of the 19 validation builds clear the confidence gate" in markdown
    assert "not all 14" in markdown
    assert "the other 2 are confident `unknown` builds" in markdown
    assert "the paragraph above about the two confident `unknown` validation builds" in markdown


def test_15_test_builds_clear_the_gate():
    threshold = _threshold()
    answers = _answers()
    cleared = [
        e.id
        for e in select_split(load_inputs(RECIPE), "test")
        if answers[e.id].confidence >= threshold
    ]
    assert len(cleared) == 15
    assert "15 of the 19 test builds clear the confidence gate" in _markdown()


def test_the_scattered_regression_build_has_two_failures():
    log = _examples()["t-tr-05-wrong"].fields["full_log"]
    assert len([line for line in log.splitlines() if line.startswith("FAILED ")]) == 2
    markdown = _markdown()
    assert "a build whose two failures are both genuine regressions" in markdown
    assert "two scattered assertions" in markdown


def test_the_sweep_has_fourteen_risk_free_thresholds_thirteen_above_the_frozen_one():
    correct, confidence = _validation_sweep_inputs()
    curve = selective_curve(correct, confidence)
    risk_free = [t for t, r in zip(curve.thresholds, curve.risk, strict=True) if r == 0.0]
    assert len(risk_free) == 14
    threshold = _threshold()
    assert len([t for t in risk_free if t > threshold]) == 13
    markdown = _markdown()
    assert "is the lowest of fourteen distinct thresholds on this sweep with zero risk" in markdown
    assert "every one of the thirteen higher than it" in markdown


def test_the_notebook_compares_two_baselines():
    outputs = []
    for cell in _notebook()["cells"]:
        for output in cell.get("outputs", []):
            outputs.extend("".join(output.get("text", "")).splitlines())
    assert len([line for line in outputs if " baseline " in line]) == 2
    assert "Two baselines without any typed answer at all" in _markdown()


def test_the_keyword_comparison_counts():
    """Three of the four test `unknown` builds carry a failure line (the two flaky builds and
    the conflicting-evidence build); the keyword rule reads those three as a regression and the
    stored answers get them right; three gained against two lost."""
    labels = load_labels(RECIPE)
    answers = _answers()
    test = select_split(load_inputs(RECIPE), "test")
    unknown = [e for e in test if labels[e.id] == helpers.UNKNOWN]
    assert len(unknown) == 4
    with_failure = [e for e in unknown if helpers.FAILURE_RE.search(e.fields["full_log"])]
    assert len(with_failure) == 3
    flaky = [
        e
        for e in with_failure
        if "flaky" in e.fields["full_log"] and "WARNING:" not in e.fields["full_log"]
    ]
    assert len(flaky) == 2
    misread = [
        e
        for e in with_failure
        if _keyword_baseline(e.fields["full_log"]) == helpers.TEST_REGRESSION
    ]
    assert len(misread) == 3
    assert len([e for e in with_failure if answers[e.id].choice == labels[e.id]]) == 3

    gained = [
        e
        for e in test
        if answers[e.id].choice == labels[e.id]
        and _keyword_baseline(e.fields["full_log"]) != labels[e.id]
    ]
    lost = [
        e
        for e in test
        if answers[e.id].choice != labels[e.id]
        and _keyword_baseline(e.fields["full_log"]) == labels[e.id]
    ]
    assert (len(gained), len(lost)) == (3, 2)
    markdown = _markdown()
    for phrase in (
        "three of this split's four `unknown` builds carry",
        "the two flaky builds, and the conflicting-evidence build",
        "reads every one of those three as",
        "get all three of the flaky-shaped builds right",
        "Three gained against two lost",
    ):
        assert phrase in markdown, phrase


def test_two_test_answers_are_wrong_and_confident():
    labels = load_labels(RECIPE)
    answers = _answers()
    threshold = _threshold()
    wrong_and_confident = [
        e.id
        for e in select_split(load_inputs(RECIPE), "test")
        if answers[e.id].choice != labels[e.id] and answers[e.id].confidence >= threshold
    ]
    assert len(wrong_and_confident) == 2
    assert "including two wrong *and* confident on `test`" in _markdown()
    assert "two on `test` are both wrong and confident enough to clear the gate" in _readme()
