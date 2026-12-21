"""#217 (template part): the template's confusion-matrix print block lines its columns up even
when a count is wider than every class label.

``recipes/_template/notebook.ipynb``'s ``evaluation-matrix`` cell sizes its columns from the
labels. A format spec never truncates, so a count with more digits than the widest label made its
row shift right of the header. The cell now sizes every column as the larger of the widest label
and the widest rendered count.

This test runs the template's own cell source (not a copy of its formula) against the real
``jev_cookbook.evaluation.confusion_matrix`` and checks the printed text: every row's last
column ends at the same character as the header's, and every column's right edge is shared.
It proves itself the one way that matters, by mutation: with the cell's width fixed back to the
label width, the same harness reports the misalignment on the case that exercises it.

This harness exercises the template cell with synthetic counts. The per-recipe stdout guard
in ``test_recipe_matrix_alignment.py`` checks the tables published in committed notebooks.

Recipe 23 still carries an older formulation (the ``ljust(len(...`` form) until #585 merges;
converging the published recipes on one formula is the rest of #217 and is not done here.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import pytest

from jev_cookbook.evaluation import ConfusionMatrix, confusion_matrix

REPO = Path(__file__).resolve().parent.parent
TEMPLATE_NOTEBOOK = REPO / "recipes" / "_template" / "notebook.ipynb"


def matrix_cell_source() -> str:
    cells = json.loads(TEMPLATE_NOTEBOOK.read_text("utf-8"))["cells"]
    cell = next(c for c in cells if c.get("id") == "evaluation-matrix")
    return "".join(cell["source"])


class _Helpers:
    def __init__(self, labels):
        self.QUEUES = tuple(labels[:-1])
        self.NONE = labels[-1]


LARGE_COUNT = 100_000


def run_cell(source: str, labels: list[str], per_cell: int, capsys, plots=None) -> list[str]:
    """Run the template cell with ``per_cell`` examples of each gold label predicted correctly,
    and return the printed lines (the matrix block only).

    A count above ``LARGE_COUNT`` is not built as lists. One example per label goes through the
    real ``confusion_matrix`` and its integer result is scaled with ``dataclasses.replace``, so
    the matrix keeps its type, labels and shape. Pass a list as ``plots`` to receive the
    arguments of each plot call."""
    sample = 1 if per_cell > LARGE_COUNT else per_cell
    gold = [label for label in labels for _ in range(sample)]

    def scaled_confusion_matrix(gold, predicted, labels=None):
        real = confusion_matrix(gold, predicted, labels=labels)
        return dataclasses.replace(real, matrix=real.matrix * (per_cell // sample))

    plots = [] if plots is None else plots
    namespace = {
        "confusion_matrix": confusion_matrix if sample == per_cell else scaled_confusion_matrix,
        "plot_confusion_matrix": lambda *args, **kwargs: plots.append((args, kwargs)),
        "helpers": _Helpers(labels),
        "test_gold": gold,
        "test_answers": list(gold),
        # Only the large count needs a range, which keeps the example count at constant space.
        "test_examples": range(per_cell * len(labels)) if sample != per_cell else gold,
        "check": "",
    }
    exec(compile(source, "<template evaluation-matrix>", "exec"), namespace)
    return capsys.readouterr().out.splitlines()


def right_edges(line: str) -> list[int]:
    """Character offset one past the end of each whitespace-separated token after the leader."""
    return [m.end() for m in re.finditer(r"\S+", line)]


def misalignments(lines: list[str], n_labels: int) -> list[str]:
    """Rows whose last ``n_labels`` token right edges differ from the header's."""
    table = lines[1:]  # the first line is the title
    header = right_edges(table[0])[-n_labels:]
    return [row for row in table[1:] if right_edges(row)[-n_labels:] != header]


CASES = {
    "count wider than every label": (["a", "b", "none"], 12345),
    "count three digits, one-character labels": (["x", "y", "z"], 120),
    "labels wider than 'predicted ->' and counts": (["insufficient_evidence", "ok", "none"], 7),
    "count wider than the longest of longer labels": (
        ["billing", "bug", "account", "none"],
        10000000,
    ),
    "single digit counts, short labels": (["a", "b", "none"], 3),
}


@pytest.mark.parametrize("case", CASES)
def test_the_template_matrix_aligns(case, capsys):
    labels, per_cell = CASES[case]
    plots = []
    lines = run_cell(matrix_cell_source(), labels, per_cell, capsys, plots)
    assert len(lines) == 2 + len(labels)
    assert misalignments(lines, len(labels)) == []
    assert lines[0] == "Test confusion matrix, gold rows by predicted columns:"
    assert lines[1].split() == ["predicted", "->", *labels]
    # Every count is present in full: nothing was truncated to fit.
    assert all(str(per_cell) in row for row in lines[2:])
    # The printed cells are the real ones: every label's examples sit on the diagonal.
    for index, row in enumerate(lines[2:]):
        assert row.split()[:2] == ["gold", labels[index]]
        counts = [int(token) for token in row.split()[2:]]
        assert counts == [per_cell if column == index else 0 for column in range(len(labels))]
    [(args, kwargs)] = plots
    assert type(args[0]) is ConfusionMatrix
    assert args[0].labels == labels
    assert kwargs["title"] == f"Test split, {per_cell * len(labels)} examples"


def test_the_harness_reports_the_old_label_width_only_sizing(capsys):
    """Mutation proof: size the columns by label width alone, as the template did before, and the
    case with a count wider than every label must be reported as misaligned. Without this the
    passing test above could be a harness that cannot fail."""
    source = matrix_cell_source()
    mutated = source.replace("column = max(width, len(str(matrix.matrix.max())))", "column = width")
    assert mutated != source
    labels, per_cell = CASES["count wider than every label"]
    lines = run_cell(mutated, labels, per_cell, capsys)
    assert misalignments(lines, len(labels)), "\n".join(lines)
    # ... and the mutation is harmless where the old formula was correct.
    labels, per_cell = CASES["single digit counts, short labels"]
    assert misalignments(run_cell(mutated, labels, per_cell, capsys), len(labels)) == []
    # The original width bug must still show up on the scaled eight-digit count.
    labels, per_cell = CASES["count wider than the longest of longer labels"]
    widths = [len(label) for label in labels]
    assert max(widths) == 7 and widths.count(7) == 2 and len(str(per_cell)) == 8
    assert misalignments(run_cell(source, labels, per_cell, capsys), len(labels)) == []
    lines = run_cell(mutated, labels, per_cell, capsys)
    assert misalignments(lines, len(labels)), "\n".join(lines)
    assert all(str(per_cell) in row for row in lines[2:])
