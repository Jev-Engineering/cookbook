"""Pins the quantities recipe 46's prose writes as words.

Each test re-derives one quantity from the committed fixtures or helpers, compares it with a
literal written by hand, and checks that the notebook prose still states it, so a fixture or
helper edit that changes the count fails here instead of leaving the prose wrong.
"""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import score_level, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _squash(text: str) -> str:
    return " ".join(text.split())


def notebook_prose() -> str:
    """Every markdown cell of the notebook, joined, with runs of whitespace collapsed."""
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"]
    return _squash("\n".join(cells))


def _answers() -> dict:
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    return {
        e.id: backend.decide(helpers.build_state(e.fields), questions)["relevance"]
        for e in load_inputs(RECIPE)
    }


def _wrong_scored_rows(answers: dict) -> list:
    labels = load_labels(RECIPE)
    return [
        e
        for e in load_inputs(RECIPE)
        if e.id in labels and score_level(answers[e.id]) != labels[e.id]
    ]


def _gate(answers: dict) -> float:
    """The confidence gate, chosen on validation exactly as the notebook chooses it."""
    labels = load_labels(RECIPE)
    validation = [e for e in load_inputs(RECIPE) if e.split == "validation"]
    return select_confidence_threshold(
        [score_level(answers[e.id]) == labels[e.id] for e in validation],
        [answers[e.id].confidence for e in validation],
        min_coverage=0.85,
    )


def _session(answers: dict) -> list:
    """The three-turn session, run through helpers.run_session as the notebook runs it."""
    examples = load_inputs(RECIPE)
    turn_ids = sorted(
        {e.fields["task_id"] for e in examples if e.fields["task_id"].startswith("s-t")}
    )
    turns = [
        [
            (
                e.fields["chunk_id"],
                {"content": e.fields["chunk"], "source": e.fields["source"]},
                answers[e.id],
            )
            for e in examples
            if e.fields["task_id"] == task_id
        ]
        for task_id in turn_ids
    ]
    _store, per_turn = helpers.run_session(turns, confidence_gate=_gate(answers))
    return turns, per_turn


def test_jev_sees_exactly_two_things_and_three_fields_stay_in_python():
    """The notebook says Jev sees exactly two things, and none of the three bookkeeping fields
    it names (chunk_id, source, recency_rank) reaches the model."""
    named = {"chunk_id", "source", "recency_rank"}
    assert len(named) == 3
    for e in load_inputs(RECIPE):
        state = helpers.build_state(e.fields)
        assert len(state) == 2
        hidden = set(e.fields) - set(state)
        assert len(named & hidden) == 3
    prose = notebook_prose()
    assert "Jev sees exactly two things" in prose
    assert "None of the three reaches the model" in prose
    assert "all three are reattached to the outcome" in prose


def test_the_four_demo_chunks_share_one_task():
    """The notebook says all four demo chunks are rated against the same task."""
    demo = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    assert len(demo) == 4
    assert len({e.fields["task"] for e in demo}) == 1
    assert "All four chunks below are rated against the same task" in notebook_prose()


def _printed_lines(cell_id):
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c["id"] == cell_id)
    return "".join("".join(o["text"]) for o in cell["outputs"]).splitlines()


def test_the_rule_shows_three_of_the_four_demo_chunks():
    names = [line.split(":")[0] for line in _printed_lines("python-rule") if ": level " in line]
    assert names == ["not-relevant", "supporting", "needed"]
    demo = {e.fields["chunk_id"] for e in load_inputs(RECIPE) if e.split == "demo"}
    assert demo == {*names, "adversarial"}
    assert (
        "The rule below illustrates three of the earlier demo chunks, "
        "`not-relevant`, `supporting` and `needed`."
    ) in notebook_prose()


def test_the_recall_table_counts_session_turns_among_the_test_rows():
    examples = load_inputs(RECIPE)
    validation = {e.fields["task_id"] for e in examples if e.split == "validation"}
    test = {e.fields["task_id"] for e in examples if e.split == "test"}
    turns = {line.split(":")[0] for line in _printed_lines("session") if line.startswith("s-t")}
    assert validation == {f"v{i}" for i in range(1, 7)}
    assert turns == {"s-t1", "s-t2", "s-t3"}
    assert test == {"t1", "t2", "t3", "t4", *turns}
    table = [
        line.split()[0] for line in _printed_lines("evaluation-rule") if "policy recall" in line
    ]
    assert sorted(table) == sorted(validation | test)
    assert (
        "six validation tasks (`v1` through `v6`). The seven test rows comprise "
        "four independent tasks (`t1` through `t4`) and three turns over order ORD-8800 "
        "(`s-t1` through `s-t3`)"
    ) in notebook_prose()


def test_the_supporting_demo_chunk_is_a_deploy_three_days_ago():
    """The notebook says the supporting demo chunk is a clean deploy history three days ago."""
    chunk = next(e for e in load_inputs(RECIPE) if e.id == "d1-supporting").fields["chunk"]
    assert "three days ago" in chunk
    assert "A clean deploy history three days ago" in notebook_prose()


def test_the_rubric_has_four_levels():
    """The notebook says a spread-out distribution over four levels is not solid ground."""
    assert len(helpers.RELEVANCE_LEVELS) == 4
    assert len(helpers.build_questions()["relevance"].criteria) == 4
    assert "a spread-out distribution over four levels" in notebook_prose()


def test_the_wrong_ratings_as_the_notebook_counts_them():
    """The notebook says three validation chunks are rated wrong, two scored chunks carry the
    confidently wrong lexical trap, the wrong ratings fall in four tasks, and two of them tie
    their task's NEEDED chunk's score exactly."""
    answers = _answers()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    wrong = _wrong_scored_rows(answers)
    assert len([e for e in wrong if e.split == "validation"]) == 3
    confidently_wrong = [e for e in wrong if answers[e.id].confidence >= 0.85]
    assert len(confidently_wrong) == 2
    assert len({e.fields["task_id"] for e in wrong}) == 4
    ties = []
    for e in wrong:
        needed = next(
            x
            for x in examples
            if x.fields["task_id"] == e.fields["task_id"] and labels.get(x.id) == 3
        )
        if answers[e.id].score == answers[needed.id].score:
            ties.append(e.id)
    assert len(ties) == 2
    prose = notebook_prose()
    assert "Three validation chunks are rated wrong" in prose
    assert "but two scored chunks elsewhere in the fixtures carry exactly this trap" in prose
    assert "in every one of the four tasks they occur in" in prose
    assert "(the two errors that tie their task's" in prose


def test_the_session_has_three_turns_and_its_first_turn_four_chunks():
    """The notebook says the session is three turns, and turn 1's NEEDED chunk is the oldest of
    four."""
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    turn_ids = {e.fields["task_id"] for e in examples if e.fields["task_id"].startswith("s-t")}
    assert len(turn_ids) == 3
    first = [e for e in examples if e.fields["task_id"] == "s-t1"]
    assert len(first) == 4
    needed = next(e for e in first if labels[e.id] == 3)
    assert needed.fields["recency_rank"] == max(e.fields["recency_rank"] for e in first)
    prose = notebook_prose()
    assert "three turns over order ORD-8800" in prose
    assert "is the *oldest* of four" in prose


def test_the_session_candidates_and_retained_chunks_per_turn():
    """The notebook says turn 1 has only two candidates, both still retained on turn 2, and
    turn 2 has three chunks clearing the retention cutoff."""
    _turns, per_turn = _session(_answers())
    candidates = [
        [d.chunk_id for d in decisions if d.classification.outcome == helpers.CANDIDATE]
        for decisions, _budget in per_turn
    ]
    assert len(candidates[0]) == 2
    assert len(candidates[1]) == 3
    retained = [
        {d.chunk_id for d in decisions if d.status == helpers.RETAINED}
        for decisions, _budget in per_turn
    ]
    assert len(retained[0]) == 2
    assert len(retained[0] & retained[1]) == 2
    prose = notebook_prose()
    assert "the two previously-" in prose
    assert "it only ever has two candidates" in prose
    assert "because three chunks clear the retention cutoff there" in prose
    assert "decides which of the three goes" in prose
