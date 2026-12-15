"""Pins the quantities recipe 48's prose writes as words.

Each test re-derives one quantity from the committed fixtures or helpers, compares it with a
literal written by hand, and checks that the notebook or README prose still states it, so a
fixture or helper edit that changes the count fails here instead of leaving the prose wrong.
"""

import json
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _squash(text: str) -> str:
    return " ".join(text.split())


def notebook_prose() -> str:
    """Every markdown cell of the notebook, joined, with runs of whitespace collapsed."""
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"]
    return _squash("\n".join(cells))


def readme_prose() -> str:
    return _squash((RECIPE / "README.md").read_text(encoding="utf-8"))


def _assert_phrases(prose: str, phrases: list[str]) -> None:
    missing = [phrase for phrase in phrases if phrase not in prose]
    assert not missing, f"no longer stated: {missing}"


def test_every_slot_carries_three_candidates_beside_the_fallback():
    """The notebook says each slot carries three candidate rewrites, stage one chooses among
    them plus keep_original, and stage two never sees the other two."""
    assert len(helpers.CANDIDATES) == 3
    assert len(helpers.REVISION_OPTIONS) == 4
    others = [o for o in helpers.REVISION_OPTIONS if o != helpers.KEEP_ORIGINAL]
    assert len(others) == 3
    for e in load_inputs(RECIPE):
        assert len(e.fields["candidates"]) == 3
        state = helpers.build_choice_state(e.fields)
        assert len([key for key in state if key in helpers.CANDIDATES]) == 3
        proposed = e.fields["candidates"][helpers.CANDIDATES[0]]
        unseen = [
            text
            for text in e.fields["candidates"].values()
            if text not in helpers.build_consistency_state(e.fields, proposed).values()
        ]
        assert len(unseen) == 2
    _assert_phrases(
        notebook_prose(),
        [
            "carries three externally supplied candidate rewrites",
            "over the three candidates plus the named fallback",
            "and the three candidates under their own fixed identifiers",
            "never the other two candidates",
            "exactly like the other three",
        ],
    )


def test_python_renders_two_states_one_per_stage():
    """The notebook says Python renders two different things Jev sees."""
    builders = [
        name for name in dir(helpers) if name.startswith("build_") and name.endswith("_state")
    ]
    assert len(builders) == 2
    assert "Python renders two different things Jev sees" in notebook_prose()


def test_the_walkthrough_revises_one_slot_over_two_rounds():
    """The prose says the demo walkthrough revises one slot over two rounds, the second reading
    back the first round's text."""
    demo = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    assert len(demo) == 2
    assert len({(e.fields["doc_id"], e.fields["slot_id"]) for e in demo}) == 1
    first, second = sorted(demo, key=lambda e: e.id)
    assert second.fields["original_sentence"] in first.fields["candidates"].values()
    _assert_phrases(
        notebook_prose(),
        ["one slot revised over two rounds", "the same slot is revised over two rounds"],
    )
    assert "one slot revised over two rounds" in readme_prose()


def test_the_task_level_outcome_is_one_of_three():
    """The notebook says the composed task-level outcome is one of three per row."""
    labels = load_labels(RECIPE)
    outcomes = {
        helpers.gold_outcome(
            gold["revision"], gold["introduces_new_fact"] or gold["breaks_reference"]
        )
        for gold in labels.values()
    }
    assert outcomes == {helpers.APPLIED, helpers.KEPT_ORIGINAL, helpers.REVIEW}
    assert len(outcomes) == 3
    assert "into one of three outcomes per row" in notebook_prose()


def test_stage_two_costs_a_second_request_and_two_of_its_six_test_items_are_inconsistent():
    """The notebook says the mechanism spends two requests on an item stage two checks, and that
    two of the six test items stage two was asked about are gold-inconsistent."""
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    assert max(len(e.replay_keys) for e in examples) == 2
    checked = [e for e in examples if e.split == "test" and len(e.replay_keys) == 2]
    assert len(checked) == 6
    inconsistent = [
        e
        for e in checked
        if labels[e.id]["introduces_new_fact"] or labels[e.id]["breaks_reference"]
    ]
    assert len(inconsistent) == 2
    prose = notebook_prose()
    assert "would earn its two requests" in prose
    assert "Six items, two of them gold-" in prose
