"""Quantities the notebook and README state in words, each re-derived from the committed fixtures
and helpers and pinned to its literal value, together with the sentence that states it."""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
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


def test_there_are_three_options():
    """The notebook and README say Jev picks one of three options; the notebook also speaks of
    an even share of the three, the three labels and the three classes."""
    assert len(helpers.OPTIONS) == 3
    assert len(helpers.build_questions()["relation"].criteria) == 3
    markdown = _markdown()
    for phrase in (
        "picks exactly one of three options",
        "a fixed, Python-built set of three options",
        "an even share of the three",
        "every one of the three labels",
        "distinguish the three classes",
        "the lower recall of the three classes",
        "the lower precision of the three",
    ):
        assert phrase in markdown, phrase
    assert "a typed `Choice` over three fixed options Python builds" in _readme()


def test_each_option_leaves_two_others():
    backend = get_backend(fixtures=responses_path(RECIPE))
    answer = backend.decide(
        helpers.build_state(_examples()["d01-supports"].fields), helpers.build_questions()
    )["relation"]
    assert len([name for name in answer.probabilities if name != answer.choice]) == 2
    assert len([name for name in helpers.OPTIONS if name != helpers.UNRESOLVED]) == 2
    markdown = _markdown()
    assert "little left over for the other two options" in markdown
    assert "apart from the other two in general" in markdown


def test_the_notebook_shows_three_typed_answers_up_close():
    assert sum(source.count("show_answer(") for source in _code()) == 3
    markdown = _markdown()
    assert "look at three typed answers" in markdown
    assert "Applying that frozen threshold to the three answers shown above" in markdown


def test_the_confidently_wrong_passage_names_one_state_against_three():
    fields = _examples()["t16-confident-wrong"].fields
    assert "three states" in fields["claim"]
    assert "named only a single state" in fields["passage"]
    assert load_labels(RECIPE)["t16-confident-wrong"] == "contradicts"
    assert "the recall notice names only one state, not three" in _markdown()


def test_the_split_sizes_the_prose_names():
    examples = load_inputs(RECIPE)
    assert len(select_split(examples, "validation")) == 19
    assert len(select_split(examples, "test")) == 19
    markdown = _markdown()
    assert "seven of the nineteen" in markdown
    assert "all nineteen `test` passages" in markdown
