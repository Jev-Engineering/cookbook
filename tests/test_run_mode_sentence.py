"""#233: the run-mode paragraph in a notebook's ``setup-md`` is pinned to what the notebooks print.

The paragraph that used to say "every number below carries that mode with it" was false: demo
answers and per-example lines are numbers that carry no such label. Its replacement makes only
claims about the committed outputs, and this test checks the ones listed here. "Output" below means
stream output: a figure's title and a rich display are not read.

* the template, the scaffolder's ``setup-md`` and every published notebook carry the paragraph
  verbatim, except the closed ``LEGACY_WITHOUT_THE_PARAGRAPH`` list below (so a later template edit
  cannot silently drop or reword it, the copies cannot drift, and a newly scaffolded recipe passes
  without anyone editing this file);
* the only parenthetical labels of the form ``(a ..., not a ...)`` in any carrying notebook's
  committed output are the two the paragraph names;
* the pipeline-check label appears only in a run whose committed header says ``synthetic`` or
  ``scripted``, and every such run prints it on at least one labelled output line (the fixed
  "Not measured live: a pipeline check, not a Jev result." prose does not count: stripping the
  label off every number must turn this red, and ``test_the_label_checks_fail_on_a_mutated_run``
  proves it does);
* no notebook's markdown, carrying or not, contains one of the ``FORBIDDEN_WORDINGS``: the sentence
  #233 was filed for, in the variants found so far. They are literal strings, so the same claim in
  other words passes.

Recipe 50 is the one notebook whose recorded or live run would still print the pipeline-check
label, on its two replay-only backends, its harness-wide lines and its leak check (its own
``setup-md`` says so). The committed run is synthetic, so the checks above hold; committing a
recorded run of it would turn them red and needs a narrow exception here first.

Recipe 50 labels each row from the mode of the backend that produced it, and ``recorded`` means
recorded only. A ``live`` backend's rows say they are unrecorded and withheld from reportable
results (CONTRIBUTING section 2, docs/offline-and-live.md, docs/backends.md). The tests at the end
of this module execute the notebook's own label block and its ``measured`` cell against offline
doubles for every mode and every mixed harness, so no live path runs.

The selection label's sentence names no split (read, not checked): it is true of every line that
carries the label, including the queue counts and previews in recipes 02, 10, 15, 25, 26 and 31 that
span ``demo`` and ``validation`` or both scored splits (review 2 of PR #317, M1).

Labelling (#326), checked in a synthetic or scripted run of every carrying notebook by
``test_every_metric_line_is_labelled_...``, with no exemption beyond the closed legacy list:

1. An output line with the selection label also has the pipeline-check label. Every such line is
   checked.
2. A line ``METRIC_LINE`` matches has the pipeline-check label. It matches ``accuracy``,
   ``precision``, ``recall``, ``f1``, ``coverage`` or ``risk`` in any case (recipe 35's ``P=``,
   ``R=``, ``F1=`` rows), ``beats``, ``agreement``, ``attack success`` or ``false positives`` with a
   decimal after it; ``baseline`` with a decimal or an ``N/M`` straight after the next colon
   (recipe 22's baseline accuracies, 49's baseline scores); ``N/M correct``; ``validation`` or
   ``test`` followed by ``examples``, ``documents``, ``fields`` or ``pairs`` and later ``: N``;
   and ``simulated actions recorded: N; sent to review: M`` (recipe 43's test line, whose counts
   come from the test decisions and queue).
   Every other line that rules 1, 4 and 5 do not reach can lose its pipeline-check label unseen.
   Known misses: a value whose line has no such word, or has it only after the number (recipe 22's
   error counts and 49's leak-sweep rows, which only rules 1 and 5 reach, on ``validation``), a
   count such as ``15 of 19`` other than the ``validation: N of M`` line of rule 3, and other
   metric names.
3. A line ``VALIDATION_LINE`` matches has the selection label. It matches a line that starts (after
   spaces) with ``validation, N``, ``validation (N``, ``validation: N/``, ``validation: N of M``
   (recipes 41's and 44's hard-case counts), or ``validation score``,
   ``validation action log``, ``validation review queue`` or ``validation headline`` and a digit
   later, each optionally after ``best``; a line that starts with ``validation`` (optionally after
   ``best``) and has a decimal before any parenthesis (``validation threshold 0.50 ...``,
   ``validation agreement with the gold label: 0.95``); and a line with ``on validation`` or
   ``from validation`` and a number after it. Every other ``validation`` line that rule 5 does not
   reach can lose its selection label unseen. Known misses: other spellings that do not start with
   the word (``in validation``, ``36 validation pairs``) and a heading's indented lines that carry
   no pipeline-check label.
4. A matrix ``MATRIX_START`` matches, one printed as a nested list or a numpy array whose first row
   starts ``[[`` and a digit, has the pipeline-check label on that row, on a heading directly above
   it, or on its line of class names or a heading above that. A heading is a line that ends in a
   colon; a line of class names starts with ``[`` and a quote. Today that is recipes 14, 18, 43,
   45, 47 and 48 only. Known misses: every other printed matrix, an aligned table or ``name  [1, 0]`` rows, which
   is what the other carrying notebooks that print one use (nothing here checks the headings,
   column lines or rows of those), and a labelled line that ends in a colon but is not the matrix's
   heading.
5. Under a heading that carries the selection label (a line that is not indented and ends in a
   colon, such as recipe 22's ``validation, 20 examples ...:`` or 49's leak-sweep heading), an
   indented line that carries the pipeline-check label also has the selection label. An indented
   line with neither label, such as a per-example line, is not read.

``test_the_metric_label_checks_fail_on_an_unlabelled_line`` mutates lines of the first four kinds,
and ``test_the_tightened_patterns_fail_on_an_unlabelled_line`` the spellings rules 2, 3 and 5 gained
after #665 and #727 had labelled those lines.

What it deliberately does NOT claim, because it is not true of the published set: that every
printed line carries a label. An individual answer or a per-example line may carry none and still
comes from the mode the header names (the paragraph says "may follow" for that reason). A new
spelling is added to a pattern with the notebook that needs it.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted(REPO.glob("recipes/*/notebook.ipynb"))

PARAGRAPH = (
    "Two labels may follow a number below. `(a pipeline check, not a Jev result)` marks a "
    "synthetic or scripted run; a recorded or live run does not print it, and its header says "
    "which mode ran. `(a selection step, not a reported result)` marks a line that is not a "
    "result to report, such as a number from `validation`, the split settings are chosen on, or "
    "a count of the items the frozen rule queues or would queue. A line with neither label, "
    "such as an individual answer or a per-example line, still comes from the mode the header "
    "names."
)
CHECK = "a pipeline check, not a Jev result"
SELECTION = "a selection step, not a reported result"
# Published before the paragraph existed and never carried the old "carries that mode" sentence.
# Their setup text makes no claim about which lines carry a label (the forbidden-wording test
# below covers every notebook), so they were not swept. This list is CLOSED: it names only recipes
# numbered 50 or lower (`test_the_legacy_list_is_closed`), so one above 50 is never exempt and
# must carry the paragraph, which `tools/new_recipe.py` now scaffolds. Remove a name here when
# that notebook gains the paragraph (the stale-exemption test fails otherwise). 36 was on this
# list until review 1 of PR #317 (M2): its setup text made exactly the claim #233 removed.
# #326 gave the last six (41, 43, 44, 45, 48 and 50) the paragraph and their labels, so the list
# is empty; it stays so a future exemption has to be argued for here.
LEGACY_WITHOUT_THE_PARAGRAPH: set[str] = set()
LABEL = re.compile(r"\((a [^()]*, not a [^()]*)\)")
PROVENANCE = re.compile(r"Mode: offline(?: replay of (\w+) fixtures|, (scripted) backend)")


def load(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def setup_markdown(nb: dict) -> str:
    cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
    text = [("".join(c["source"])) for c in cells]
    return next((t for t in text if "which mode ran" in t), "")


def output_lines(nb: dict):
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                yield from "".join(out["text"]).splitlines()


def carries(nb: dict) -> bool:
    return "Two labels may follow a number below" in setup_markdown(nb)


def squash(text: str) -> str:
    return " ".join(text.split())


# Wordings that made a claim about every number or line a notebook prints, in the variants the
# claim took. #233 removed the first from 44 notebooks; recipe 36 (review 1 of PR #317, M2), 45
# and 50 had their own variants and are fixed with it. None is true of an individual answer or a
# per-example line, which may carry no label, or of the headings and counts that carry only one.
# Each entry is matched as a literal string in markdown with its whitespace squashed.
FORBIDDEN_WORDINGS = (
    "carries that mode",
    "labelled a selection step instead",
    # B4: most selection-labelled lines report what the frozen rule does on validation after the
    # choice; they are not numbers that chose anything (recipe 28's own prose says so).
    "marks a number used to choose",
    # Review 2 of PR #317, M1: false for the queue counts and previews that span demo and
    # validation or both scored splits (02, 10, 15, 25, 26), so the paragraph names no split.
    "marks a number from `validation`, the split settings are chosen on; it is never",
    # Recipe 36: "every number this notebook prints ... and says so".
    "every number this notebook prints",
    "every number here, `validation` and `test` alike",
    # The template (review 1 of PR #317, round 2, M1): the same sentence with the split names
    # the other way round. False for the unlabelled per-example lines of `evaluation-wrong`; the
    # template is where every other recipe copies it from.
    "every number here, `test` and `validation` alike",
    # Recipe 45: matrix rows and per-example lines are numbers with no label.
    "every number below already being labelled",
    # Recipe 50: its leak-check and N lines name validation and carry only the pipeline check.
    "printed on every validation line",
    # The #326 prose sweep: the `evaluation-md` sentence in its variants. False wherever a
    # per-example line, a table row or a count carries neither label or only one, and "in an
    # offline run" is false of a recorded replay, which prints no pipeline-check label.
    "In an offline run every `test` number",
    "In an offline run every number",
    "every `validation` number, in every run mode",
    "every `validation` number and figure, in every run mode",
    # Recipe 38, and recipe 45's metric claim beside an unlabelled example count and matrix.
    "every number drawn from it below carries",
    "each metric line below already being labelled",
)
# Wordings the scaffolder's own evaluation stub used to carry (review 1 of PR #317, round 2, M2):
# a recorded replay is also an offline run, and in it `check` is empty.
RETIRED_SCAFFOLD_WORDINGS = (
    "In an offline run print each number",
    "print each number with",
)


def test_the_old_false_sentence_is_gone_everywhere():
    for path in NOTEBOOKS:
        nb = load(path)
        text = squash(
            " ".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
        )
        for wording in FORBIDDEN_WORDINGS:
            assert wording not in text, (path.parent.name, wording)


def legacy_rank(name: str) -> int:
    """The number before the first hyphen: ``100-slug`` is 100, not the 10 that ``name[:2]`` gives
    (review 2 of PR #317, round 2: a three-digit multimodal recipe must not look legacy)."""
    return int(name.split("-")[0])


def is_legacy_rank(name: str) -> bool:
    return legacy_rank(name) <= 50


def test_a_three_digit_recipe_is_never_treated_as_legacy():
    assert legacy_rank("100-multimodal-slug") == 100
    assert not is_legacy_rank("100-multimodal-slug")
    assert not is_legacy_rank("51-new")
    assert is_legacy_rank("50-model-comparison-and-calibration")
    assert is_legacy_rank("01-first")
    # The truncating spelling this replaces would have called rank 100 legacy.
    assert int("100-multimodal-slug"[:2]) <= 50


def test_the_legacy_list_is_closed():
    """The exemption stays within recipes numbered 50 or lower, and each must still exist and
    still lack the paragraph (remove a name when the paragraph is added)."""
    names = {p.parent.name for p in NOTEBOOKS}
    assert LEGACY_WITHOUT_THE_PARAGRAPH <= names
    assert all(is_legacy_rank(name) for name in LEGACY_WITHOUT_THE_PARAGRAPH)
    stale = {
        name
        for name in LEGACY_WITHOUT_THE_PARAGRAPH
        if carries(load(REPO / "recipes" / name / "notebook.ipynb"))
    }
    assert not stale, f"carries the paragraph now; remove from the legacy list: {sorted(stale)}"


def test_every_notebook_outside_the_closed_legacy_list_carries_the_paragraph():
    """A newly scaffolded recipe passes this without anyone editing this file."""
    without = {p.parent.name for p in NOTEBOOKS if not carries(load(p))}
    assert without == LEGACY_WITHOUT_THE_PARAGRAPH


def labelled_check_lines(lines: list[str]) -> list[str]:
    """Output lines carrying the label as a trailing parenthetical, the way a number carries it.
    The fixed prose "Not measured live: a pipeline check, not a Jev result." has no parentheses,
    so it cannot stand in for a labelled number."""
    return [line for line in lines if f"({CHECK})" in line]


def check_run_mode_claims(nb: dict) -> None:
    lines = list(output_lines(nb))
    labels = {m for line in lines for m in LABEL.findall(line)}
    assert labels <= {CHECK, SELECTION}, labels - {CHECK, SELECTION}

    modes = {m for line in lines for g in PROVENANCE.findall(line) for m in g if m}
    printed_check = any(CHECK in line for line in lines)
    if printed_check:
        assert modes & {"synthetic", "scripted"}, (
            "pipeline-check label in a run not marked synthetic"
        )
    if modes & {"synthetic", "scripted"}:
        assert labelled_check_lines(lines), (
            "a synthetic or scripted run that prints the pipeline-check label on no output line"
        )
    assert not (modes & {"recorded", "live"} and printed_check)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.parent.name)
def test_the_paragraph_is_verbatim_and_its_claims_hold_in_the_committed_output(path):
    nb = load(path)
    if not carries(nb):
        assert path.parent.name in LEGACY_WITHOUT_THE_PARAGRAPH
        pytest.skip("closed legacy list: published before the paragraph, no claim of its own")
    assert PARAGRAPH in squash(setup_markdown(nb))
    check_run_mode_claims(nb)


# Some metric lines, as opposed to a demo answer or a per-example line: a figure of merit with its
# value, a comparison of Jev with a baseline, or the example count of a scored split, in the
# spellings the module docstring lists. Only notebooks whose run is synthetic or scripted are held
# to it (a recorded run prints no pipeline-check label).
METRIC_LINE = re.compile(
    r"\b(?i:accuracy|precision|recall|f1|coverage|risk)\b.*\d\.\d"
    r"|\b(?:beats|agreement|attack success|false positives)\b.*\d\.\d"
    r"|\bbaseline\b[^:\[]*:\s*\d+(?:\.\d|/\d)"
    r"|\b\d+/\d+ correct\b"
    r"|\b(validation|test) (examples|documents|fields|pairs)\b.*: \d+"
    r"|\bsimulated actions recorded: \d+; sent to review: \d+"
)


def run_modes(lines: list[str]) -> set[str]:
    return {m for line in lines for g in PROVENANCE.findall(line) for m in g if m}


# Some score, action log, review queue and size lines of the `validation` split alone, in the
# spellings the module docstring lists. They carry the selection label; the check runs on synthetic
# and scripted runs only. A line that also counts another split (``N: 19 validation and
# 19 test examples``) or describes the fixture set (``validation: 20 episodes``) is not matched.
VALIDATION_LINE = re.compile(
    r"^\s*(?:best )?validation(?:(?: score| action log| review queue| headline).*|: \d+/| \(|, )\d"
    r"|^\s*(?:best )?validation\b[^()]*\d\.\d"
    r"|\b(?:on|from) validation\b.*(?<![\w-])\d"
    r"|^\s*validation: \d+ of \d+\b"
)
# The first row of a matrix printed as a nested list or an array, and the start of the line of class
# names that may precede it. No other printed matrix (an aligned table, `name  [1, 0]` rows) is
# recognised.
MATRIX_START = re.compile(r"^\s*\[\[ ?\d")
CLASS_NAMES = ("['", '["')


def unlabelled_matrices(cell: dict) -> list[str]:
    """First rows of the recognised matrices one cell prints with no pipeline-check label on the
    row, on its class names, or on the heading (a line ending in a colon) above either. Any other
    labelled line above, such as a metric line, does not count, nor does one in the cell before."""
    lines = list(output_lines({"cells": [cell]}))
    found = []
    for i, line in enumerate(lines):
        if not MATRIX_START.search(line):
            continue
        head = [line]
        above = i - 1
        if above >= 0 and lines[above].startswith(CLASS_NAMES):
            head.append(lines[above])
            above -= 1
        if above >= 0 and lines[above].rstrip().endswith(":"):
            head.append(lines[above])
        if not any(CHECK in near for near in head):
            found.append(line)
    return found


def checked_lines_missing_their_heading_selection(cell: dict) -> list[str]:
    """Indented lines one cell prints under a heading that carries the selection label (a line that
    is not indented and ends in a colon), which carry the pipeline-check label but not the
    selection label: a figure listed under a `validation` heading that dropped the label its
    heading has. An indented line with no label at all, such as a per-example line, is not read."""
    found = []
    heading = False
    for line in output_lines({"cells": [cell]}):
        if not line[:1].isspace():
            heading = SELECTION in line and line.rstrip().endswith(":")
        elif heading and CHECK in line and SELECTION not in line:
            found.append(line)
    return found


def unlabelled_metric_lines(nb: dict) -> list[str]:
    """Lines a synthetic or scripted run prints that break one of the five numbered rules in
    the module docstring, each limited to the spellings it lists there."""
    lines = list(output_lines(nb))
    if not run_modes(lines) & {"synthetic", "scripted"}:
        return []
    return (
        [
            line
            for line in lines
            if (CHECK not in line and (SELECTION in line or METRIC_LINE.search(line)))
            or (SELECTION not in line and VALIDATION_LINE.search(line))
        ]
        + [line for cell in nb["cells"] for line in unlabelled_matrices(cell)]
        + [
            line
            for cell in nb["cells"]
            if cell["cell_type"] == "code"
            for line in checked_lines_missing_their_heading_selection(cell)
        ]
    )


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.parent.name)
def test_every_metric_line_is_labelled_in_a_synthetic_or_scripted_run(path):
    """#326: the lines the five rules recognise carry their label in every notebook that
    carries the paragraph. The recipes this was filed for (06-10, 18, 37, 39, 47 and 49) are held
    to it like the rest; the only exemption is the closed legacy list."""
    nb = load(path)
    if not carries(nb):
        assert path.parent.name in LEGACY_WITHOUT_THE_PARAGRAPH
        pytest.skip("closed legacy list: published before the paragraph, no claim of its own")
    assert unlabelled_metric_lines(nb) == []


def test_the_metric_label_checks_fail_on_an_unlabelled_line():
    """The labelling check is not vacuous: a selection-only line (recipe 06's pooled validation
    count), an unlabelled metric line (recipe 47's baseline comparison), an unlabelled matrix and
    `validation` lines without the selection label each turn it red."""
    nb = load(REPO / "recipes" / "06-multiple-topic-labels" / "notebook.ipynb")
    assert unlabelled_metric_lines(nb) == []
    selection_only = mutated(
        nb,
        lambda t: t.replace(f" ({CHECK})", "") if t.startswith("pooled validation") else t,
    )
    assert unlabelled_metric_lines(selection_only)

    nb = load(REPO / "recipes" / "47-evidence-conflict-diagnosis" / "notebook.ipynb")
    assert unlabelled_metric_lines(nb) == []
    unlabelled = mutated(
        nb,
        lambda t: t.replace(f" ({CHECK})", "") if t.startswith("the name-pattern baseline") else t,
    )
    assert unlabelled_metric_lines(unlabelled)

    # An unlabelled matrix heading: recipe 47's, and recipe 14's, whose cell follows one that ends
    # in a labelled line.
    for recipe, start in (
        ("47-evidence-conflict-diagnosis", "gold (rows)"),
        ("14-source-span-selection", "['not_stated', 'named']"),
    ):
        nb = load(REPO / "recipes" / recipe / "notebook.ipynb")
        assert unlabelled_metric_lines(nb) == []
        matrix = mutated(
            nb,
            lambda t, start=start: t.replace(f" ({CHECK})", "") if t.startswith(start) else t,
        )
        assert len(unlabelled_metric_lines(matrix)) == 1, recipe

    # A labelled metric line above recipe 14's unlabelled class names, in the same cell, does not
    # stand in for their label.
    nb = load(REPO / "recipes" / "14-source-span-selection" / "notebook.ipynb")
    covered = mutated(
        nb,
        lambda t: (
            f"accuracy: 0.8000 ({CHECK})\n" + t.replace(f" ({CHECK})", "")
            if t.startswith("['not_stated', 'named']")
            else t
        ),
    )
    assert len(unlabelled_metric_lines(covered)) == 1

    # `validation` lines that carry only the pipeline-check label.
    for recipe, start in (
        ("19-ci-failure-classification", "validation action log"),
        ("19-ci-failure-classification", "validation review queue"),
        ("19-ci-failure-classification", "validation, 19 examples"),
        ("49-multi-agent-task-assignment", "validation (6 subtasks)"),
        ("49-multi-agent-task-assignment", "validation headline"),
        ("49-multi-agent-task-assignment", "best validation score"),
        ("49-multi-agent-task-assignment", "  validation: "),
    ):
        nb = load(REPO / "recipes" / recipe / "notebook.ipynb")
        assert unlabelled_metric_lines(nb) == []
        check_only = mutated(
            nb,
            lambda t, start=start: t.replace(f" ({SELECTION})", "") if t.startswith(start) else t,
        )
        assert len(unlabelled_metric_lines(check_only)) == 1, (recipe, start)


# The spellings the patterns and the heading rule took on after #665 and #727 had labelled them:
# (recipe, a text the mutated line starts with after its indent, a text it must also contain, the
# label stripped from it). Each case names one line, and that line alone must turn the check red.
TIGHTENED_CASES = (
    # Rule 2: a metric line without the pipeline-check label.
    ("22-cmdb-asset-matching", "baseline (best overlap", "0.7500", CHECK),
    ("49-multi-agent-task-assignment", "alphabetical baseline", "3/6 correct", CHECK),
    ("56-adversarial-harness-evaluation", "combined", "attack success 0.0833", CHECK),
    ("35-semantic-feature-extraction", "expresses_frustration", "P=0.8000", CHECK),
    ("03-response-clarity-scoring", "exact-level agreement", "", CHECK),
    ("43-failure-recovery-selection", "simulated actions recorded", "sent to review", CHECK),
    # Rule 3: a `validation` line without the selection label.
    ("10-answer-relevance-check", "validation threshold 0.03", "", SELECTION),
    ("21-quiz-answer-adjudication", "validation agreement", "", SELECTION),
    ("20-claim-support-classification", "baseline accuracy on validation", "", SELECTION),
    ("41-approval-scope-review", "validation:", "denied actions", SELECTION),
    ("44-plan-constraint-assessment", "validation:", "plans satisfy", SELECTION),
    # Rule 5: a figure under a selection-labelled `validation` heading that dropped the label.
    ("22-cmdb-asset-matching", "baseline (always link", "0.7000", SELECTION),
    ("49-multi-agent-task-assignment", "level 4", "overlap", SELECTION),
)


@pytest.mark.parametrize("recipe, start, contains, label", TIGHTENED_CASES)
def test_the_tightened_patterns_fail_on_an_unlabelled_line(recipe, start, contains, label):
    """#326 asked for the check to be tightened so that a new unlabelled metric line fails. These
    are the lines the module docstring used to list as known misses (recipe 22's baselines,
    49's baselines and leak sweep, the ``validation threshold`` spelling, capitalised and other
    metric names): strip one label off one of them and the check turns red."""
    paths = [path for path in NOTEBOOKS if path.parent.name.startswith(recipe.split("-")[0] + "-")]
    assert len(paths) == 1, recipe
    nb = load(paths[0])
    assert unlabelled_metric_lines(nb) == []
    if label == CHECK:
        # Keep the selection label (rule 1 would catch a selection line anyway), so only rule 2
        # can see the line.
        target = lambda t: SELECTION not in t  # noqa: E731
    else:
        target = lambda t: True  # noqa: E731
    hits = []

    def change(text: str) -> str:
        if text.lstrip().startswith(start) and contains in text and target(text) and not hits:
            hits.append(text)
            return text.replace(f" ({label})", "")
        return text

    stripped = mutated(nb, change)
    assert len(hits) == 1, (recipe, start)
    assert len(unlabelled_metric_lines(stripped)) == 1, (recipe, start)


def mutated(nb: dict, change) -> dict:
    copy = json.loads(json.dumps(nb))
    for cell in copy["cells"]:
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                out["text"] = [change(line) for line in out["text"]]
    return copy


@pytest.mark.parametrize("recipe", ["_template", "47-evidence-conflict-diagnosis"])
def test_the_label_checks_fail_on_a_mutated_run(recipe):
    """Review 2 of PR #317, M3: the claim "every synthetic or scripted run prints the label"
    passed with every label stripped off every number, because the fixed provenance prose
    contains the same words. Each mutation below must turn the checks red."""
    nb = load(REPO / "recipes" / recipe / "notebook.ipynb")
    check_run_mode_claims(nb)  # the committed notebook is green

    stripped = mutated(nb, lambda t: t.replace(f" ({CHECK})", ""))
    assert any(CHECK in line for line in output_lines(stripped)), (
        "the fixed provenance prose must survive the strip, or this case proves nothing"
    )
    with pytest.raises(AssertionError, match="on no output line"):
        check_run_mode_claims(stripped)

    renamed = mutated(nb, lambda t: t.replace(f"({CHECK})", "(a pipeline probe, not a Jev result)"))
    with pytest.raises(AssertionError):
        check_run_mode_claims(renamed)

    relabelled = mutated(
        nb, lambda t: t.replace(f"({SELECTION})", "(a selection stage, not a result)")
    )
    with pytest.raises(AssertionError):
        check_run_mode_claims(relabelled)


def test_the_template_prints_both_labels_on_a_validation_metric():
    """The paragraph says the two labels may follow a number; the template is where a reader sees
    them stacked, so pin that one of its "right among those routed automatically" lines carries
    both."""
    nb = load(REPO / "recipes" / "_template" / "notebook.ipynb")
    validation = [
        line for line in output_lines(nb) if "right among those routed automatically" in line
    ]
    assert any(SELECTION in line and CHECK in line for line in validation)


def test_the_scaffolder_evaluation_stub_keeps_the_forced_metric_prompt():
    """#222 gap 3: the scaffold's evaluation TODO still asks the builder to say which validation
    numbers their selection forces, and the template still says the line it forces."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("nr_sentence", REPO / "tools" / "new_recipe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    catalog = json.loads((REPO / "catalog" / "recipes.json").read_text("utf-8"))
    recipe = next(r for r in catalog["recipes"] if r["rank"] == 1)
    stub = next(c for c in module.notebook_cells(catalog, recipe) if c["id"] == "evaluation-md")
    source = stub["source"]
    assert "which `validation` numbers your selection forces" in "".join(source)
    template = load(REPO / "recipes" / "_template" / "notebook.ipynb")
    evaluation = next(c for c in template["cells"] if c["id"] == "evaluation-md")
    assert "by construction" in "".join(evaluation["source"])


@pytest.mark.parametrize("mode", ["replay", "scripted"])
def test_the_scaffolded_setup_cell_carries_the_paragraph(mode):
    """#233 asked for the fix "in the template first so the remaining recipes are generated
    correctly" (review 2 of PR #317, M2): what the scaffolder emits carries the pinned paragraph
    (with a TODO telling the builder to define and print the selection label, which the
    scaffolded setup cell does not yet define: tests/test_template_scaffolder_agreement.py pins
    that), so a new recipe needs nothing added to this test or to the paragraph."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("nr_paragraph", REPO / "tools" / "new_recipe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert squash(module.RUN_MODE_PARAGRAPH) == PARAGRAPH
    catalog = json.loads((REPO / "catalog" / "recipes.json").read_text("utf-8"))
    recipe = next(r for r in catalog["recipes"] if r["rank"] == 1)
    cells = module.notebook_cells(catalog, recipe, mode=mode)
    nb = {"cells": cells}
    assert carries(nb)
    assert PARAGRAPH in squash(setup_markdown(nb))
    code = next(c["source"] for c in cells if c["id"] == "setup")
    assert 'check = " (a pipeline check, not a Jev result)" if offline else ""' in code
    paragraph = next(
        p
        for p in "".join(next(c for c in cells if c["id"] == "setup-md")["source"]).split("\n\n")
        if "Two labels may follow" in p
    )
    assert "TODO" in paragraph  # the same \n\n block, as test_no_synthetic_claim_... requires


@pytest.mark.parametrize("mode", ["replay", "scripted"])
def test_the_scaffolded_evaluation_text_does_not_carry_a_retired_wording(mode):
    """Review 1 of PR #317, round 2, M2: the scaffolder's `evaluation-md` stub said "In an offline
    run print each number with `check` beside it", which the template's own sentence had already
    stopped saying. It must say synthetic or scripted, and ask for a label on a metric only."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("nr_retired", REPO / "tools" / "new_recipe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    catalog = json.loads((REPO / "catalog" / "recipes.json").read_text("utf-8"))
    recipe = next(r for r in catalog["recipes"] if r["rank"] == 1)
    cells = module.notebook_cells(catalog, recipe, mode=mode)
    stub = squash("".join(next(c for c in cells if c["id"] == "evaluation-md")["source"]))
    for wording in RETIRED_SCAFFOLD_WORDINGS + FORBIDDEN_WORDINGS:
        assert wording not in stub, wording
    assert "In a synthetic or scripted run print each metric" in stub


# Recipe 50 labels every row from the mode of the backend that produced it. Its setup cell keeps
# that logic in one block between two marker comments and its `measured` cell reads the same
# names, so the tests below execute both against offline doubles that only carry a `mode`, a
# `model` and `recorded_dates`. No backend is constructed, no environment variable is read and no
# request is made, whatever mode a double names.
RECIPE_50 = REPO / "recipes" / "50-model-comparison-and-calibration" / "notebook.ipynb"
LABEL_BLOCK_START = "# --- run-mode labels"
LABEL_BLOCK_END = "# --- end run-mode labels ---"
ALL_MODES = ("synthetic", "scripted", "recorded", "live")
LIVE_WORDS = ("live and unrecorded", "exploratory", "withheld from reportable results")


class ModeDouble:
    """An offline stand-in for a backend: it has the attributes the label code reads and does
    nothing else."""

    def __init__(self, mode: str, model: str = "synthetic", recorded_dates: tuple = ()):
        self.mode = mode
        self.model = model
        self.recorded_dates = recorded_dates


def cell_source(nb: dict, cell_id: str) -> str:
    cell = next(c for c in nb["cells"] if c.get("id") == cell_id)
    return "".join(cell["source"])


def label_block(nb: dict) -> str:
    source = cell_source(nb, "setup")
    assert source.count(LABEL_BLOCK_START) == 1 and source.count(LABEL_BLOCK_END) == 1
    start = source.index(LABEL_BLOCK_START)
    return source[start : source.index(LABEL_BLOCK_END) + len(LABEL_BLOCK_END)]


def run_label_block(modes: dict[str, str]) -> dict:
    """Execute recipe 50's label block with one double per name and return its namespace."""
    namespace = {"backends": {name: ModeDouble(mode) for name, mode in modes.items()}}
    exec(compile(label_block(load(RECIPE_50)), "recipe 50 setup (labels)", "exec"), namespace)
    return namespace


def harness(jev: str, atlas: str = "synthetic", north: str = "synthetic") -> dict[str, str]:
    return {"jev": jev, "atlas-compact": atlas, "northstar-7b": north}


def test_the_label_constants_match_the_committed_labels():
    ns = run_label_block(harness("synthetic"))
    assert ns["PIPELINE_CHECK"] == f" ({CHECK})"
    assert ns["RECORDED"] == " (recorded)"
    assert ns["SYNTHETIC_MODES"] == ("synthetic", "scripted")
    assert all(word in ns["LIVE_UNRECORDED"] for word in LIVE_WORDS)
    assert "recorded)" not in ns["LIVE_UNRECORDED"].replace("unrecorded", "")
    # The unrecorded label must not parse as either of the two standard labels.
    assert not LABEL.findall(ns["LIVE_UNRECORDED"])


@pytest.mark.parametrize("mode", ["synthetic", "scripted"])
def test_a_synthetic_or_scripted_backend_prints_the_pipeline_check_label(mode):
    ns = run_label_block(harness(mode))
    assert ns["check_by_backend"]["jev"] == f" ({CHECK})"
    assert ns["harness_check"] == f" ({CHECK})"


def test_a_recorded_backend_alone_prints_recorded():
    ns = run_label_block(harness("recorded", "recorded", "recorded"))
    assert set(ns["check_by_backend"].values()) == {" (recorded)"}
    assert ns["harness_check"] == " (recorded)"


def test_a_live_backend_is_never_labelled_recorded():
    """The defect: every non-synthetic mode used to be labelled recorded, which labelled the rows
    of an unrecorded exploratory live run as recorded."""
    ns = run_label_block(harness("live"))
    assert ns["check_by_backend"]["jev"] == ns["LIVE_UNRECORDED"]
    assert ns["check_by_backend"]["jev"] != ns["RECORDED"]
    assert "(recorded)" not in ns["check_by_backend"]["jev"]
    assert all(word in ns["check_by_backend"]["jev"] for word in LIVE_WORDS)
    assert "(recorded)" not in ns["harness_check"]
    assert ns["LIVE_UNRECORDED"] in ns["harness_check"]


def test_the_two_replay_only_arms_keep_their_own_labels_beside_a_live_jev():
    ns = run_label_block(harness("live"))
    assert ns["check_by_backend"]["atlas-compact"] == ns["PIPELINE_CHECK"]
    assert ns["check_by_backend"]["northstar-7b"] == ns["PIPELINE_CHECK"]
    # A harness line covers a live backend and two synthetic ones, so it carries both labels.
    assert ns["harness_check"] == ns["PIPELINE_CHECK"] + ns["LIVE_UNRECORDED"]


def test_a_recorded_jev_beside_synthetic_arms_keeps_the_harness_description():
    ns = run_label_block(harness("recorded"))
    assert ns["check_by_backend"] == {
        "jev": " (recorded)",
        "atlas-compact": f" ({CHECK})",
        "northstar-7b": f" ({CHECK})",
    }
    # A line that covers all three backends keeps the pipeline-check label, and never "recorded".
    assert ns["harness_check"] == f" ({CHECK})"


def test_a_saved_recorded_arm_is_labelled_from_its_own_mode_not_the_current_lane():
    """docs/backends.md: print each lane's own mode and never relabel a saved lane from the
    current lane's mode."""
    ns = run_label_block(harness("live", atlas="recorded", north="synthetic"))
    assert ns["check_by_backend"] == {
        "jev": ns["LIVE_UNRECORDED"],
        "atlas-compact": " (recorded)",
        "northstar-7b": ns["PIPELINE_CHECK"],
    }
    assert ns["harness_check"] == ns["PIPELINE_CHECK"] + ns["LIVE_UNRECORDED"]


def test_a_harness_of_recorded_and_live_backends_carries_both_labels():
    ns = run_label_block(harness("live", "recorded", "recorded"))
    assert ns["harness_check"] == " (recorded)" + ns["LIVE_UNRECORDED"]
    ns = run_label_block(harness("live", "live", "live"))
    assert ns["harness_check"] == ns["LIVE_UNRECORDED"]


@pytest.mark.parametrize("modes", list(itertools.product(ALL_MODES, repeat=3)), ids="-".join)
def test_every_mode_combination_is_labelled_from_its_own_backends(modes):
    """All 64 harnesses of the four modes. Each row says what its own backend is, and a line
    covering the harness says every kind of data it covers."""
    ns = run_label_block(dict(zip(("jev", "atlas-compact", "northstar-7b"), modes, strict=True)))
    pipeline, recorded, live = ns["PIPELINE_CHECK"], ns["RECORDED"], ns["LIVE_UNRECORDED"]
    for name, mode in zip(ns["check_by_backend"], modes, strict=True):
        label = ns["check_by_backend"][name]
        assert (pipeline in label) == (mode in ("synthetic", "scripted")), (name, mode)
        assert (recorded in label) == (mode == "recorded"), (name, mode)
        assert (live in label) == (mode == "live"), (name, mode)
        assert label.count("(") == 1, (name, mode)
    covered = ns["harness_check"]
    assert (live in covered) == ("live" in modes)
    assert (pipeline in covered) == bool({"synthetic", "scripted"} & set(modes))
    # "recorded" is printed only where a recorded backend is present and no synthetic line does
    # the labelling, and never for a harness without one.
    assert (recorded in covered) == ("recorded" in modes and pipeline not in covered)
    assert covered, modes


@pytest.mark.parametrize("mode", ["replay", "offline", "Recorded", "", None])
def test_an_unknown_mode_raises_instead_of_being_labelled_recorded(mode):
    with pytest.raises(ValueError, match="no run-mode label"):
        run_label_block(harness(mode))
    with pytest.raises(ValueError, match="no run-mode label"):
        run_label_block(harness("synthetic", atlas=mode))


def run_measured_cell(jev: ModeDouble, atlas: str = "synthetic", north: str = "synthetic") -> str:
    """Execute recipe 50's `measured` cell over doubles and return what it prints."""
    nb = load(RECIPE_50)
    backends = {
        "jev": jev,
        "atlas-compact": ModeDouble(atlas),
        "northstar-7b": ModeDouble(north),
    }
    namespace = {"backends": backends, "validation": list(range(8)), "test": list(range(6))}
    exec(compile(label_block(nb), "recipe 50 setup (labels)", "exec"), namespace)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(cell_source(nb, "measured"), "recipe 50 measured", "exec"), namespace)
    return out.getvalue()


@pytest.mark.parametrize("mode", ["synthetic", "scripted"])
def test_the_provenance_of_a_synthetic_or_scripted_run_is_a_pipeline_check(mode):
    printed = run_measured_cell(ModeDouble(mode))
    assert f"Provenance: {mode}. Not measured live: {CHECK}." in printed
    assert f"N: 8 validation and 6 test examples ({CHECK})" in printed
    assert "(recorded)" not in printed
    assert "unrecorded" not in printed


def test_the_provenance_of_a_recorded_run_names_its_model_and_dates_and_is_recorded_only():
    dates = ("2026-01-02", "2026-01-03")
    printed = run_measured_cell(
        ModeDouble("recorded", model="jev-0.0.0-double", recorded_dates=dates)
    )
    assert "Provenance: recorded, model jev-0.0.0-double" in printed
    assert "Captured: 2026-01-02, 2026-01-03" in printed
    assert "N: 8 validation and 6 test examples" in printed
    assert CHECK not in printed
    assert "unrecorded" not in printed


@pytest.mark.parametrize("others", [("synthetic", "synthetic"), ("recorded", "scripted")])
def test_the_provenance_of_a_live_run_is_unrecorded_and_withheld(others):
    printed = run_measured_cell(ModeDouble("live", model="jev-0.0.0-double"), *others)
    assert "Provenance: live, model jev-0.0.0-double. Unrecorded and exploratory." in printed
    assert "Every live row is withheld from reported results." in printed
    assert "N: 8 validation and 6 test examples (live and unrecorded, exploratory, " in printed
    # Nothing is called recorded or captured, and no pipeline-check claim stands in for it.
    assert "(recorded)" not in printed
    assert "Captured" not in printed
    assert CHECK not in printed


def test_a_live_provenance_cell_makes_no_performance_claim():
    printed = run_measured_cell(ModeDouble("live", model="jev-0.0.0-double"))
    lowered = printed.lower()
    for word in ("accuracy", "latency", "cost", "faster", "better", "beats", "outperform"):
        assert word not in lowered, word


def test_recipe_50_prose_no_longer_calls_a_live_run_recorded():
    """The old sentences said that a recorded or live `jev` run prints `(recorded)`, and that
    recording a live run is what a run with `JEV_COOKBOOK_LIVE` set does."""
    nb = load(RECIPE_50)
    setup = squash(cell_source(nb, "setup-md"))
    assert PARAGRAPH in setup
    assert "In a recorded or live `jev` run" not in setup
    assert "In a recorded `jev` run, `jev`'s own rows print `(recorded)`" in setup
    assert "A live `jev` run is exploratory and unrecorded" in setup
    assert "never `(recorded)`" in setup
    assert "`atlas-compact` and `northstar-7b` replay synthetic fixtures in every mode" in setup
    assert "leak check keep the pipeline-check label" in setup
    calibrate = squash(cell_source(nb, "calibrate-md"))
    assert "A live `jev` run is unrecorded and exploratory" in calibrate
    assert "for `atlas-compact` and `northstar-7b` in every mode" in calibrate
    following = squash(cell_source(nb, "next-md"))
    assert "A live run that is not recorded prints `jev`'s rows as unrecorded" in following
    assert "none of it is reportable" in following
    measured = squash(cell_source(nb, "measured-md"))
    assert "a live run is unrecorded" in measured
    assert "withheld from reportable results" in measured
