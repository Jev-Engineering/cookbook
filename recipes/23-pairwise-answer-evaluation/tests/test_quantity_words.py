"""Quantities the notebook and README state in words, each re-derived from the committed fixtures
and helpers and pinned to its literal value, together with the sentence that states it."""

import json
from collections import Counter
from pathlib import Path

from jev_cookbook import get_backend, load_helpers, replay_key
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _flat(text):
    return " ".join(text.split())


def _notebook():
    return json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))


def _markdown():
    cells = _notebook()["cells"]
    return _flat(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def _code():
    return ["".join(c["source"]) for c in _notebook()["cells"] if c["cell_type"] == "code"]


def _readme():
    return _flat((RECIPE / "README.md").read_text(encoding="utf-8"))


def _examples():
    return {e.id: e for e in load_inputs(RECIPE)}


def _pairs():
    """Both requests' relabelled answers for every comparison, the way the notebook reads them."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    pairs = {}
    for e in load_inputs(RECIPE):
        first = backend.decide(helpers.build_state(e.fields, False), questions)["verdict"]
        second = backend.decide(helpers.build_state(e.fields, True), questions)["verdict"]
        label1, conf1 = helpers.read_verdict_answer(first, e.fields, False)
        label2, conf2 = helpers.read_verdict_answer(second, e.fields, True)
        pairs[e.id] = (label1, conf1, label2, conf2)
    return pairs


def _threshold(pairs):
    labels = load_labels(RECIPE)
    eligible = [
        (pairs[e.id][0] == labels[e.id], min(pairs[e.id][1], pairs[e.id][3]))
        for e in select_split(load_inputs(RECIPE), "validation")
        if pairs[e.id][0] == pairs[e.id][2] and pairs[e.id][0] != helpers.INSUFFICIENT
    ]
    return select_confidence_threshold(
        [ok for ok, _ in eligible], [c for _, c in eligible], target_accuracy=1.0
    )


def test_every_comparison_has_two_candidates():
    """Every comparison holds two candidate answers, and every state Jev sees shows exactly two
    answer fields, one per position."""
    for e in load_inputs(RECIPE):
        assert len([k for k in e.fields if k.startswith("candidate_")]) == 2
        for swap in (False, True):
            state = helpers.build_state(e.fields, swap)
            assert len([k for k in state if k.endswith("_answer")]) == 2
    markdown = _markdown()
    for phrase in (
        "Compare two candidate answers against one explicit rubric criterion",
        "A judge that compares two candidate answers to the same question",
        "does the second, do the two come out equal",
        "with the two candidates' order swapped",
        "the two candidate answers (`candidate_a`, `candidate_b`)",
        "the two candidates in position order",
        "with the same two candidates in the other order",
        "the *second* does, the two come out equal",
        "are always exactly the two fields",
        "the question and the two candidates never contain",
        "then the same two candidates with that order swapped",
        "a comparison between two",
    ):
        assert phrase in markdown, phrase
    readme = _readme()
    for phrase in (
        "Compare two candidate answers against one explicit rubric criterion",
        "rubric criterion and two candidate answers to a question",
        "then the same two swapped",
        "the two candidates in one order, then the same two",
    ):
        assert phrase in readme, phrase


def test_every_comparison_makes_two_requests():
    """Each comparison makes two requests, one per candidate order, describing two different
    states, each listed as a replay key; the 41 comparisons store 82 answers."""
    questions = helpers.build_questions()
    examples = load_inputs(RECIPE)
    for e in examples:
        assert len(e.replay_keys) == 2
        states = [helpers.build_state(e.fields, swap) for swap in (False, True)]
        assert states[0] != states[1]
        assert len({replay_key(s, questions) for s in states}) == 2
    assert len(examples) == 41
    stored = json.loads((RECIPE / "fixtures" / "responses.json").read_text(encoding="utf-8"))
    assert len(stored) == 82
    assert len(_pairs()["d01"]) == 4  # two labels and two confidences, one of each per request
    markdown = _markdown()
    for phrase in (
        "swapped between the two requests",
        "the lower of their two confidences",
        "a comparison the two orders agree on and one they do not",
        "(two requests for each of the 41 comparisons)",
        "across the two requests",
        "Each comparison makes **two** requests",
        "These are two separate, independent requests",
        "But the two requests still describe two *different* states",
        "lists two replay keys, in the order the two requests are made",
        "makes the two requests relabel to different candidates",
        "one where the two orders agree",
        "this comparison's two orders agree once relabelled",
        "Here the two requests disagree once relabelled",
        "Jev supplies two positional judgments",
        "whether the two requests agree with each other",
        "a comparison's own two orders",
        "Among comparisons where the two orders agree",
        "the lower of the two requests' confidences to clear",
        "Only comparisons where the two orders already agree",
        "because the two requests agree with *each other*",
        "where the two requests, once relabelled, name the same answer",
        "(the lower of the two requests' confidences)",
        "comparisons whose two requests disagree",
        "a comparison whose two requests agree",
    ):
        assert phrase in markdown, phrase
    readme = _readme()
    for phrase in (
        "the lower of their two confidences",
        "Python builds the two requests",
        "A disagreement between the two orders",
        "the two orders agree on and one they do not",
        "Every comparison needs two requests",
        "82 stored answers (two per comparison) for 41",
        "inconsistent between the two orders",
    ):
        assert phrase in readme, phrase


def test_there_are_four_options():
    assert len(helpers.build_questions()["verdict"].criteria) == 4
    assert len(helpers.OPTIONS) == 4
    markdown = _markdown()
    assert "the number of options — here four" in markdown
    assert "an even split among the four" in markdown


def test_three_of_the_four_gold_labels_show_a_first_more_often():
    labels = load_labels(RECIPE)
    scored = [e for e in load_inputs(RECIPE) if e.id in labels]
    table = Counter((labels[e.id], e.fields["a_shown_first"]) for e in scored)
    gold_labels = {labels[e.id] for e in scored}
    assert len(gold_labels) == 4
    leaning_a = [g for g in gold_labels if table[(g, True)] > table[(g, False)]]
    assert len(leaning_a) == 3
    assert "three of the four gold labels land candidate `a` first" in _markdown()


def test_two_demo_comparisons_are_shown():
    demo = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    assert len(demo) == 2
    markdown = _markdown()
    assert "look at two comparisons" in markdown
    assert "Applying that frozen threshold to the two comparisons shown above" in markdown
    assert "it excludes the two `demo` comparisons shown earlier" in markdown


def test_two_accepted_test_verdicts_are_wrong_for_two_different_reasons():
    labels = load_labels(RECIPE)
    pairs = _pairs()
    threshold = _threshold(pairs)
    wrong = []
    for e in select_split(load_inputs(RECIPE), "test"):
        verdict = helpers.judge_pair(e.id, *pairs[e.id], threshold)
        if verdict.outcome == helpers.ACCEPTED and verdict.label != labels[e.id]:
            wrong.append(verdict)
    assert len(wrong) == 2
    assert len({v.label == helpers.INSUFFICIENT for v in wrong}) == 2
    assert "`test`'s is not, for two different reasons" in _markdown()


def test_the_two_views_disagree_in_two_groups():
    pairs = _pairs()
    threshold = _threshold(pairs)
    gate_only_extra, rule_only_extra = [], []
    for e in select_split(load_inputs(RECIPE), "test"):
        verdict = helpers.judge_pair(e.id, *pairs[e.id], threshold)
        gate = min(pairs[e.id][1], pairs[e.id][3]) >= threshold
        rule = verdict.outcome == helpers.ACCEPTED
        if gate and not rule:
            gate_only_extra.append(e.id)
        if rule and not gate:
            rule_only_extra.append(e.id)
    groups = [g for g in (gate_only_extra, rule_only_extra) if g]
    assert len(groups) == 2
    assert "The two views disagree for two different reasons" in _markdown()
