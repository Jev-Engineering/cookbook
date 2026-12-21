"""Offline regression tests for the comparison and leak claims in recipe 49's notebook.

The tests run the real `baseline-sweep-code` and `leak-code` cell sources against small
synthetic fixtures (real helpers, real subtask ids, invented agents and labels). Nothing here
is a model result. They check that each printed verdict follows from the counts beside it,
that mode and split labels stay on every line, and that the prose has no hard-coded winner.
"""

import contextlib
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import score_level, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import Budget

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

CHECK = " (a pipeline check, not a Jev result)"
SELECTION = " (a selection step, not a reported result)"


def _cell(cell_id):
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    return next(c for c in notebook["cells"] if c.get("id") == cell_id)


def _source(cell_id):
    return "".join(_cell(cell_id)["source"])


def _agent(agent_id, profile, skills=("code", "docs")):
    return helpers.Agent(agent_id, frozenset(skills), 6, profile)


def _fixture(agents, level_of):
    """Examples and labels for every (agent, subtask) pair on both splits."""
    examples, labels = [], {}
    for split, subtasks in (
        ("validation", helpers.VALIDATION_SUBTASKS),
        ("test", helpers.TEST_SUBTASKS),
    ):
        for a in agents:
            for s in subtasks:
                ex = SimpleNamespace(
                    id=f"{split}-{a.id}-{s.id}",
                    split=split,
                    fields={"agent_id": a.id, "subtask_id": s.id},
                )
                examples.append(ex)
                labels[ex.id] = level_of(a)
    return examples, labels


def _run(cell_id, agents, level_of, **extra):
    examples, labels = _fixture(agents, level_of)
    ns = {
        "helpers": helpers,
        "Budget": Budget,
        "examples": examples,
        "labels": labels,
        "val_agents": tuple(agents),
        "val_subtasks": helpers.VALIDATION_SUBTASKS,
        "test_agents": tuple(agents),
        "test_subtasks": helpers.TEST_SUBTASKS,
        "selection": SELECTION,
        "check": CHECK,
    }
    ns.update(extra)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(_source(cell_id), cell_id, "exec"), ns)
    return ns, out.getvalue()


def _comparison_output(mechanism, n=6):
    # Two agents with the lower id always gold-best, so every swept word reaches n/n.
    agents = [_agent("a1", "alpha beta"), _agent("a2", "alpha gamma")]
    results = {
        split: {"n": n, "mechanism": mechanism[split], "alphabetical": 1, "cue": 2}
        for split in ("validation", "test")
    }
    ns, out = _run(
        "baseline-sweep-code",
        agents,
        lambda a: 4 if a.id == "a1" else 0,
        baseline_results=results,
    )
    return ns, [line for line in out.splitlines() if "mechanism" in line and " is " in line]


def _line(lines, split, label):
    (match,) = [ln for ln in lines if ln.startswith(f"  {split} comparison:") and label in ln]
    return match


def test_a_validation_tie_with_the_swept_word_is_reported_as_a_tie():
    _, lines = _comparison_output({"validation": 6, "test": 6})
    line = _line(lines, "validation", "swept word")
    assert "is tied with swept word" in line
    assert "6/6 is tied with" in line and "picked on validation 6/6" in line


def test_a_loss_is_reported_as_behind_and_never_as_a_win():
    _, lines = _comparison_output({"validation": 2, "test": 2})
    for split in ("validation", "test"):
        assert "is behind swept word" in _line(lines, split, "swept word")
    assert not any("ahead of swept word" in ln for ln in lines)


def test_different_baselines_on_one_split_get_different_verdicts():
    _, lines = _comparison_output({"validation": 3, "test": 3})
    assert "is ahead of alphabetical baseline 1/6" in _line(lines, "validation", "alphabetical")
    assert "is ahead of cue baseline 2/6" in _line(lines, "validation", "cue baseline")
    assert "is behind swept word" in _line(lines, "validation", "swept word")


def test_a_test_best_word_that_beats_the_mechanism_is_reported():
    _, lines = _comparison_output({"validation": 6, "test": 5})
    assert "is behind best test word, picked after seeing test 6/6" in _line(
        lines, "test", "best test word"
    )
    # The best-word reference exists on test only.
    assert not any(
        ln.startswith("  validation comparison:") and "best test word" in ln for ln in lines
    )


def test_every_comparison_line_keeps_its_mode_and_split_label():
    _, lines = _comparison_output({"validation": 4, "test": 4})
    assert lines
    for line in lines:
        assert line.endswith(CHECK)
        if line.startswith("  validation comparison: mechanism "):
            assert line.endswith(SELECTION + CHECK)
        else:
            assert line.startswith("  test comparison: mechanism ")
            assert "selection step" not in line
    # Both full distinct prefixes are present, and none is the split headline's prefix.
    assert any(ln.startswith("  validation comparison: mechanism ") for ln in lines)
    assert any(ln.startswith("  test comparison: mechanism ") for ln in lines)
    assert not any(ln.startswith(("  validation: ", "  test:")) for ln in lines)


def test_the_test_count_comes_before_the_validation_provenance():
    _, lines = _comparison_output({"validation": 4, "test": 4})
    line = _line(lines, "test", "swept word")
    assert line == (
        "  test comparison: mechanism 4/6 is behind swept word 'alpha' 6/6 "
        "(word picked on validation)" + CHECK
    )
    assert line.index("6/6") < line.index("(word picked on validation)") < line.index(CHECK)
    # No count sits after the word "validation" on a test line.
    assert not re.search(r"validation\b.*\d", line)
    assert "picked on validation 6/6" not in line
    assert line.endswith("(word picked on validation)" + CHECK)
    assert "selection step" not in line


def test_no_test_line_reads_a_test_count_as_a_validation_count():
    _, lines = _comparison_output({"validation": 6, "test": 6})
    for line in lines:
        if line.startswith("  test comparison: mechanism "):
            assert not re.search(r"on validation\b.*\d", line)
    # The validation line keeps its exact label and its own count.
    assert "swept word 'alpha', picked on validation 6/6" + SELECTION + CHECK in _line(
        lines, "validation", "swept word"
    )
    # The best test word keeps its own disclaimer.
    assert "best test word, picked after seeing test 6/6" + CHECK in _line(
        lines, "test", "best test word"
    )


def test_compare_counts_covers_the_three_verdicts():
    ns, _ = _comparison_output({"validation": 6, "test": 6})
    assert ns["compare_counts"](4, 3) == "ahead of"
    assert ns["compare_counts"](3, 3) == "tied with"
    assert ns["compare_counts"](2, 3) == "behind"


def _leak_run(agents, level_of):
    ns, out = _run("leak-code", agents, level_of)
    return ns, out, out.strip().splitlines()[-1]


def test_a_planted_cue_leak_prints_leak_and_a_positive_conclusion():
    # The cue feature separates capable from incapable pairs with no errors.
    agents = [
        _agent("strong", "years of years of work"),
        _agent("plain", "", skills=()),
    ]
    ns, out, last = _leak_run(agents, lambda a: 4 if a.id == "strong" else 0)
    assert ("cue", "is_capable") in ns["leaks"]
    assert ns["any_leak"] is True
    assert " -- LEAK" in out
    assert last.startswith("leak found:")
    assert "cue on is_capable" in last
    assert "no leak found" not in out
    assert last.endswith(SELECTION + CHECK)


def test_identical_profiles_print_no_leak_and_limit_the_claim_to_validation():
    agents = [_agent("a1", "same words here"), _agent("a2", "same words here")]
    ns, out, last = _leak_run(agents, lambda a: 2)
    assert ns["leaks"] == []
    assert ns["any_leak"] is False
    assert " -- LEAK" not in out
    assert last.startswith("no leak found")
    assert "validation" in last and "does not account for the test result" in last
    assert "margin over both baselines" not in out
    assert last.endswith(SELECTION + CHECK)


def test_the_leak_conclusion_follows_the_flag_in_both_directions():
    agents = [_agent("a1", "same"), _agent("a2", "same")]
    ns, _, _ = _leak_run(agents, lambda a: 2)
    conclusion = ns["leak_conclusion"]
    assert conclusion([("overlap", "level 4")]).startswith("leak found: overlap on level 4")
    assert conclusion([]).startswith("no leak found")


def test_every_leak_sweep_line_keeps_its_mode_and_split_label():
    agents = [_agent("a1", "same"), _agent("a2", "same")]
    _, out, _ = _leak_run(agents, lambda a: 2)
    for line in out.splitlines():
        assert line.endswith(SELECTION + CHECK) or line.endswith(SELECTION + CHECK + ":")


def test_the_comparison_prose_has_no_hard_coded_counts_or_winner():
    text = _source("rule19-md")
    assert not re.search(r"\b\d+/\d+\b", text)
    for stale in ("uncorrelated", "wins outright", "**wins**", "**ties**", "own convention"):
        assert stale not in text
    assert "honest ceiling" not in _source("baseline-sweep-md")


def test_validation_sweep_counts_every_candidate_and_keeps_the_tied_minimum():
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    rows = [e for e in load_inputs(RECIPE) if e.split == "validation"]
    answers = [
        backend.decide(helpers.build_state(e.fields), questions)["suitability"] for e in rows
    ]
    correct = [score_level(a) == labels[e.id] for a, e in zip(answers, rows, strict=True)]
    confidence = [a.confidence for a in answers]
    thresholds = sorted(set(confidence))
    assert len(thresholds) == 6
    assert [e.id for e, c in zip(rows, confidence, strict=True) if c == thresholds[-1]] == [
        "v-wren-s2-api-implementation"
    ]
    counts = []
    for gate in thresholds:
        above = [ok for ok, c in zip(correct, confidence, strict=True) if c >= gate]
        counts.append((sum(above), len(above)))
    assert counts == [(34, 36), (32, 34), (30, 32), (25, 27), (8, 9), (0, 1)]
    assert all(34 / 36 > hits / n for hits, n in counts[1:])

    prose = _source("sweep-md")
    assert "six distinct confidence values" in prose
    assert "Both pairs tied at the minimum are correct" in prose
    assert "two confidence tiers" not in prose and "one low-confidence validation pair" not in prose

    lines = "".join(_cell("sweep-code")["outputs"][0]["text"]).splitlines()
    expected = [
        f"validation gate {t:.4f}: {hits}/{n} correct among accepted, "
        f"accuracy {hits / n:.4f}{SELECTION}{CHECK}"
        for t, (hits, n) in zip(thresholds, counts, strict=True)
    ]
    for floor in (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0):
        chosen = select_confidence_threshold(correct, confidence, min_coverage=floor)
        assert chosen == thresholds[0]
        expected.append(f"  min_coverage {floor:.2f} -> threshold {chosen:.4f}{SELECTION}{CHECK}")
    assert lines == expected
