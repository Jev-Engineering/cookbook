"""Pins for what recipe 99's prose states about its committed runs and about the order in which
``helpers.locate`` stops. Expected values are typed from the fixtures, and each prose check reads a
short fragment of the committed text, never a whole sentence."""

import copy
import dataclasses
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from jev_cookbook import ChoiceAnswer, get_backend, load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ActionLog, ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


@pytest.fixture(scope="module")
def run():
    examples = {e.id: e for e in load_inputs(RECIPE)}
    backend = get_backend(fixtures=responses_path(RECIPE), images=True, long_context=True)
    requests = {name: helpers.build_request(e.fields, RECIPE) for name, e in examples.items()}
    results = {
        name: backend.decide(state, questions, assets=assets)
        for name, (state, questions, assets) in requests.items()
    }
    validation = [e for e in examples.values() if e.split == "validation"]
    return SimpleNamespace(
        examples=examples,
        labels=load_labels(RECIPE),
        requests=requests,
        results=results,
        threshold=helpers.select_policy(validation, results),
    )


def test_the_counts_the_prose_states(run):
    assert dict(Counter(e.split for e in run.examples.values())) == {
        "validation": 10,
        "test": 10,
        "demo": 1,
    }
    assert len(helpers.QUESTION_NAMES) == 6 and len(helpers.KINDS) == 2
    sent = 0
    for name, example in run.examples.items():
        planned = helpers.plan(example.fields)
        assert len(planned.frames) == 12 and len(planned.sampled) == 6
        assert len(planned.candidates) == 3
        _state, questions, assets = run.requests[name]
        assert len(questions) == 6 and len(assets) == 6
        sent += len(assets)
    # Six sent images in each of the 21 requests. Whether the 126 are all different from one
    # another is the audit's business (request_budget.json), not this count's.
    assert sent == 126
    for split in ("validation", "test"):
        rows = [e for e in run.examples.values() if e.split == split]
        assert sum(helpers.truth_combinations(rows).values()) == 30
        assert sum(len(helpers.gold_tags(e.fields)) for e in rows) == 60
    assert run.threshold == pytest.approx(0.22)


def test_log_targets_run_from_24000_to_118000_characters_and_a_request_is_longer(run):
    targets = [e.fields["log"]["target_characters"] for e in run.examples.values()]
    assert (min(targets), max(targets)) == (24000, 118000)
    for name, example in run.examples.items():
        text = helpers.plan(example.fields).log.text
        target = example.fields["log"]["target_characters"]
        assert target <= len(text) < target + 200
        state, questions, _assets = run.requests[name]
        assert helpers.request_size(state, questions)["characters"] > len(text)


def test_a_bad_threshold_raises_before_the_run_is_checked_and_the_run_before_the_answers(run):
    t09 = run.examples["t09"]
    unbracketable = copy.deepcopy(t09.fields)
    unbracketable["log"]["events"].clear()
    with pytest.raises(ValueError, match="threshold"):
        helpers.locate("x", unbracketable, {}, 1.5)
    cannot = helpers.locate("x", unbracketable, {}, run.threshold)
    assert cannot.outcome == "review" and cannot.flags == {}
    assert cannot.reason.startswith("cannot bracket the run")
    # The answers are not read once the run cannot be bracketed.
    assert helpers.locate("x", unbracketable, run.results["t09"].answers, run.threshold) == cannot
    missing = helpers.locate("x", t09.fields, {}, run.threshold)
    assert missing.outcome == "review" and missing.flags == {}
    assert missing.reason == "invalid or missing answer"


@pytest.mark.parametrize("threshold", [0.0, 0.22])
def test_a_confident_no_beats_one_half_and_one_half_is_never_confident(threshold):
    assert helpers.candidate_flag(0.5, 0.05, threshold) is False
    assert helpers.candidate_flag(0.05, 0.5, threshold) is False
    assert helpers.candidate_flag(0.5, 0.95, threshold) is None
    assert helpers.candidate_flag(0.5, 0.5, threshold) is None


@pytest.mark.parametrize(
    "name, flags, pair",
    [
        # The first candidate is undetermined and none is supported after it.
        ("t09", [None, False, False], ("review", None)),
        # An undetermined candidate in the middle, with every other one ruled out.
        ("v05", [False, None, False], ("review", None)),
        # A supported candidate before an undetermined one decides, and the later one is ignored.
        ("v03", [False, True, None], ("checkout->payment_error", 10.0)),
        ("v07", [False, True, None], ("catalog->cart_empty", 10.0)),
        # Every candidate ruled out, though the gold label names a supported one.
        ("t10", [False, False, False], ("no_supported_transition", None)),
    ],
)
def test_the_first_candidate_not_ruled_out_decides(run, name, flags, pair):
    example = run.examples[name]
    decided = helpers.locate(name, example.fields, run.results[name].answers, run.threshold)
    assert list(decided.flags.values()) == flags
    assert decided.pair == pair
    gold = helpers.gold_pair(run.labels[name])
    assert (decided.pair == gold) is (name in ("v03", "v07"))


def test_a_confident_no_rules_out_one_candidate_but_the_gate_still_changes_the_run(run):
    v05 = run.examples["v05"]
    stored = run.results["v05"].answers
    # The five answers held fixed beside each swept one.
    values = [stored[name].noul for name in helpers.QUESTION_NAMES]
    assert values == [0.93, 0.08, 0.57, 0.91, 0.96, 0.06]
    for name, candidate in (("c1_visible", "c1"), ("c3_visible", "c3")):
        for value in (0.0, 0.25, 0.5, 0.75, 1.0):
            swept = dict(stored)
            swept[name] = SimpleNamespace(noul=value)
            gated = helpers.locate("v05", v05.fields, swept, run.threshold)
            ungated = helpers.locate("v05", v05.fields, swept, 0.0)
            assert gated.flags[candidate] is False and ungated.flags[candidate] is False
            assert gated.pair == ("review", None)
            assert ungated.pair == ("catalog->loading", 10.0)
    swept_rows = helpers.gate_effect(v05.fields, stored, run.threshold)
    rows = {row["proposition"]: row for row in swept_rows}
    for name in ("c1_visible", "c3_visible"):
        row = rows[name]
        assert (row["N_grid"], row["below_half"], row["at_or_above_half"]) == (101, 50, 51)


def test_t10_evidence_is_the_line_numbers_the_notebook_states(run):
    t10 = run.examples["t10"]
    c2 = helpers.evidence(t10.fields)[1]
    assert (c2["candidate"], c2["transition"]) == ("c2", "catalog->loading")
    assert c2["action"] == "tap Orders"
    assert c2["logged_seconds"] == 9.6 and c2["log_line"] == 878
    assert c2["log"]["lines"] == 2100 and c2["log"]["characters"] == 118000
    assert c2["notes_naming_the_tap"] == [1726]
    log = helpers.build_log(t10.fields["log"])
    assert log.nav_lines[1] == 878 and log.nav_lines[2] < 1726
    note = log.lines[1725]
    assert note.startswith("[  18.90s] qa.observer") and "Orders tap" in note
    assert run.labels["t10"] == {"transition": "catalog->loading", "seconds": 10.0}
    assert helpers.gold_tags(t10.fields)["c2_defect_logged"] is True
    stored = run.results["t10"].answers
    assert (stored["c2_visible"].noul, stored["c2_defect_logged"].noul) == (0.93, 0.08)


def _markdown(cell_id):
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
    return cells[cell_id]


@pytest.mark.parametrize(
    "cell_id, present, absent",
    [
        ("setup-md", ["target sizes from 24,000 to 118,000 characters"], []),
        (
            "state-md",
            [
                "`plan` raises an error",
                "`helpers.locate` catches it and returns a review",
                "When called on its own, `helpers.locate` catches it",
                "the notebook's normal request cannot be prepared on that input",
            ],
            ["the run goes to review before anything is sent"],
        ),
        (
            "python-md",
            [
                "A threshold outside 0 to 1 raises `ValueError`",
                "a review with no flags",
                "exactly one half is never confident",
                "the first pair that is not ruled out decides",
                "Only when every candidate is ruled out",
            ],
            ["whatever the model answers"],
        ),
        (
            "gate-effect-md",
            [
                "stays ruled out",
                "`c1_defect_logged` of 0.08",
                "`c3_defect_logged` of 0.06",
                "answers 0.57 and 0.91",
                "`catalog->loading` at 10.0 seconds",
                "every one of the 101 grid points",
            ],
            ["so the gate changes nothing there"],
        ),
        (
            "failure-md",
            [
                "line 878 of 2,100 at 9.6 seconds",
                "a log of 118,000 characters",
                "a note on line 1,726, written at 18.9 seconds",
                "no later supported candidate is needed",
            ],
            ["comes before any supported one"],
        ),
    ],
)
def test_the_notebook_prose_states_the_early_exits_and_the_t10_facts(cell_id, present, absent):
    text = _markdown(cell_id)
    for fragment in present:
        assert fragment in text
    for fragment in absent:
        assert fragment not in text


def test_the_readme_states_the_early_exits_and_the_target_sizes():
    text = (RECIPE / "README.md").read_text("utf-8")
    assert "stops early in a fixed order" in text
    assert "target sizes from 24,000 to 118,000 characters" in text


def _locate_and_dispatch(run, name, fields, answers, result):
    """Locate, then dispatch into fresh simulated sinks the way the notebook does."""
    decided = helpers.locate(name, fields, answers, run.threshold)
    queue, log = ReviewQueue(), ActionLog()
    helpers.dispatch(decided, result, fields, queue, log)
    return decided, queue, log


def test_dispatch_queues_the_early_review_for_a_missing_answer_though_it_has_no_flags(run):
    t09 = run.examples["t09"]
    whole = run.results["t09"]
    # Locating the whole run finds the answers valid, so the early review below is the only
    # difference: one answer is deleted in memory.
    assert helpers.locate("t09", t09.fields, whole.answers, run.threshold).flags
    kept = {name: answer for name, answer in whole.answers.items() if name != "c2_visible"}
    assert len(kept) == len(helpers.QUESTION_NAMES) - 1
    result = dataclasses.replace(whole, answers=kept)
    decided, queue, log = _locate_and_dispatch(run, "t09", t09.fields, result.answers, result)
    assert decided.outcome == "review" and decided.flags == {}
    assert decided.reason == "invalid or missing answer"
    assert len(queue) == 1 and len(log) == 0
    (item,) = queue.to_dicts()
    assert item["reason"] == "invalid or missing answer"
    assert item["item"]["example"] == "t09" and item["item"]["outcome"] == "review"
    assert item["item"]["flags"] == {} and item["item"]["candidate"] is None
    assert item["status"] == "pending"
    # The queue holds the result as supplied, with the answer still missing, and the payload's
    # probabilities cover only the five answers that were supplied.
    assert item["answer"] == result.to_dict()
    assert "c2_visible" not in item["answer"]["answers"]
    assert len(item["answer"]["answers"]) == len(helpers.QUESTION_NAMES) - 1
    assert "c2_visible" not in item["item"]["answers"]
    assert len(item["item"]["answers"]) == len(helpers.QUESTION_NAMES) - 1


def test_dispatch_queues_the_early_review_for_an_invalid_probability(run):
    t09 = run.examples["t09"]
    whole = run.results["t09"]
    # Two different inputs: `invalid` is a malformed answer mapping handed only to locate (a typed
    # NoulAnswer cannot hold 1.5), while dispatch receives `whole`, the valid stored result.
    invalid = dict(whole.answers)
    invalid["c2_visible"] = SimpleNamespace(noul=1.5)
    decided, queue, log = _locate_and_dispatch(run, "t09", t09.fields, invalid, whole)
    assert decided.outcome == "review" and decided.flags == {}
    assert decided.reason == "invalid or missing answer"
    assert len(queue) == 1 and len(log) == 0
    assert queue.to_dicts()[0]["reason"] == "invalid or missing answer"
    assert queue.to_dicts()[0]["item"]["flags"] == {}
    # What is recorded comes from the valid result given to dispatch, not from `invalid`: the
    # serialized answer is the whole result, and the six payload probabilities are its six values.
    (item,) = queue.to_dicts()
    assert item["answer"] == whole.to_dict()
    valid_probabilities = {name: whole.answers[name].noul for name in helpers.QUESTION_NAMES}
    assert len(valid_probabilities) == 6
    assert item["item"]["answers"] == valid_probabilities
    assert whole.answers["c2_visible"].noul != 1.5
    assert item["item"]["answers"]["c2_visible"] == whole.answers["c2_visible"].noul
    assert item["answer"]["answers"]["c2_visible"]["noul"] == whole.answers["c2_visible"].noul


def test_dispatch_queues_the_same_result_whose_answer_has_the_wrong_type(run):
    t09 = run.examples["t09"]
    whole = run.results["t09"]
    # A synthetic result whose c2_visible is a Choice answer in place of a Noul answer. The replay
    # backend would refuse a stored result like this with a FixtureError, so it only exists when
    # code builds it directly. The same result goes to locate (through its answers) and dispatch.
    wrong = ChoiceAnswer.from_probabilities(
        {"yes": 0.7, "no": 0.3}, whole.answers["c2_visible"].provenance
    )
    result = dataclasses.replace(whole, answers={**whole.answers, "c2_visible": wrong})
    assert result.answers["c2_visible"].type == "choice"
    assert helpers.locate("t09", t09.fields, whole.answers, run.threshold).flags
    decided, queue, log = _locate_and_dispatch(run, "t09", t09.fields, result.answers, result)
    assert decided.outcome == "review" and decided.flags == {}
    assert decided.reason == "invalid or missing answer"
    assert len(queue) == 1 and len(log) == 0
    (item,) = queue.to_dicts()
    assert item["reason"] == "invalid or missing answer"
    assert item["item"]["example"] == "t09" and item["item"]["outcome"] == "review"
    assert item["item"]["flags"] == {} and item["item"]["candidate"] is None
    assert item["item"]["answers"] is None
    assert item["status"] == "pending"
    # The serialized result is kept as supplied, wrong-typed answer included.
    assert item["answer"] == result.to_dict()
    assert item["answer"]["answers"]["c2_visible"]["type"] == "choice"


def test_a_run_that_cannot_be_bracketed_records_nothing_because_dispatch_raises(run):
    unbracketable = copy.deepcopy(run.examples["t09"].fields)
    unbracketable["log"]["events"].clear()
    whole = run.results["t09"]
    decided = helpers.locate("t09", unbracketable, whole.answers, run.threshold)
    assert decided.outcome == "review" and decided.flags == {}
    assert decided.reason.startswith("cannot bracket the run")
    queue, log = ReviewQueue(), ActionLog()
    with pytest.raises((KeyError, TypeError, ValueError)):
        helpers.dispatch(decided, whole, unbracketable, queue, log)
    assert len(queue) == 0 and len(log) == 0


@pytest.mark.parametrize("cell_id", ["python-md", None])
def test_no_text_says_that_an_early_review_writes_to_no_queue(cell_id):
    if cell_id is None:
        text = (RECIPE / "README.md").read_text("utf-8")
    else:
        text = _markdown(cell_id)
    assert "no queue" not in text
    assert "returns directly" not in text and "returned directly" not in text
    assert "`helpers.locate` itself writes nothing" in text
    assert "`helpers.dispatch` still submits the early review" in text
    # A missing or wrong-typed answer is not reachable by normal replay of a damaged fixture.
    assert "raises a `FixtureError`" in text
    assert "calls the helpers directly with a result it supplies" in text
    # A typed result can lack an answer or hold the wrong type, but NoulAnswer rejects 1.5 itself.
    assert "If code calls the helpers directly with a result it supplies" in text
    assert "If an example calls the helpers directly" not in text
    assert "a probability outside 0 to 1 or an answer of the wrong type" not in text
    assert "A normal `NoulAnswer` rejects a probability outside 0 to 1 at construction" in text
    assert "a separate malformed answer mapping passed straight to `helpers.locate`" in text


def test_a_noul_answer_rejects_a_probability_above_one_at_construction():
    from jev_cookbook import NoulAnswer, Provenance

    with pytest.raises(ValueError, match="noul must be a number from 0 to 1"):
        NoulAnswer(1.5, Provenance.synthetic())
    assert NoulAnswer(1.0, Provenance.synthetic()).noul == 1.0
