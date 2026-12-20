"""A review queue entry records the answer that sent the item to review (#222, gap 1).

``ReviewQueue.submit(item, reason, answer=...)`` stores the ``answer`` beside the ``reason`` a
reviewer reads as "why this item needs review". On a multi-label recipe (several propositions
answered for one item) an answer fixed to one named proposition, such as
``decide(example)["redirect"]``, is the wrong answer on every row another proposition tripped
the gate.

What this checks. It reads each published recipe's committed ``notebook.ipynb`` and
``helpers.py`` source (no execution) and walks the whole ``answer=`` expression of every
``.submit(...)`` call. It fails when that expression indexes by, or calls ``.get`` with, one of
the recipe's own labels written as a fixed value, by index, ``.get``, ``.pop`` or
``.__getitem__``: the label's string (``["redirect"]``), its module constant (``[REDIRECT]``,
``[helpers.REDIRECT]``) or a constant position in the vocabulary (``[helpers.LABELS[0]]``). A
label chosen per item (the ``gating`` name from a recipe's ``helpers.gating_label``, or a loop
variable over the labels) passes.

Which false positives are avoided. The check is scoped to recipes that declare a vocabulary of
more than one name, and to the recipe's own names. A vocabulary comes from two sources, tried in
this order. First, ``DECLARED_VOCABULARY`` lists the names of a recipe that defines no constant
(recipe 57). Second, the first module-level constant present in the recipe's ``helpers.py`` among
``LABELS``, ``DOMAINS``, ``RULES``, ``CONSTRAINTS``, ``FEATURES``, ``FIELDS``,
``CONSISTENCY_LABELS``, ``ATTRIBUTES`` and ``NOUL_NAMES`` is read as a tuple, a list or the keys
of a dict. Only an index or ``.get`` argument equal to one of those names (string value or
constant name) counts. An index by any other literal, such as ``row["answer"]`` or an id string,
is not flagged, and a one-entry vocabulary is out of scope because it has no other proposition
to confuse.

The detector is deliberately conservative. It reads a vocabulary by its name and size alone and
does not decide how many questions a recipe asks, so a detected vocabulary never proves that a
recipe makes several decisions. For example, #760 proposes recipe 72 with a single ``Choice``
for the piece, and its ``ATTRIBUTES = ("form", "colour", "mark")`` are supporting visual
features. That recipe has not landed yet. Its attributes would still be detected, so a fixed
attribute index in its ``answer=`` would be rejected, while recording the one answer, for
example ``answer=answers``, is not a hit.

Each coverage declaration must match detection exactly. ``COVERED`` pins the published recipes
unconditionally, so each must be published and detected. ``PENDING`` declares catalog recipes
not published yet. Each needs a positive integer ``issue`` in the catalog and must be detected
as soon as it is published. Promotion from ``PENDING`` to ``COVERED`` is a follow-up foundation
step tracked in #840.

A ``PENDING`` entry whose recipe directory exists must have ``notebook.ipynb`` as a file there.
A missing, renamed or directory-shaped notebook in an existing folder fails, even though the
recipe is then neither published nor detected and the coverage comparison alone would pass. A
completely absent folder is normal pre-publication and passes. What this snapshot cannot do is
tell a completely absent folder (the whole recipe deleted) from a recipe not published yet, so
the next foundation promotion from ``PENDING`` to ``COVERED`` must happen immediately after
publication (#840); only ``COVERED`` pins the recipe permanently.

In a notebook cell only, a whole line that starts with ``%`` or ``!``, is a lone
``name?`` help line, or assigns from ``= !`` / ``= %`` is replaced by ``pass`` at the same
indentation before parsing, so a cell with magics is still read, except that a line magic
followed by a statement that parses (``%time queue.submit(...)``) is read as that statement; ``helpers.py`` is never
touched. A source that still does not parse fails the test (``SyntaxError``).

Documented limits, forms this does NOT catch:

* recipe 24, out of scope on purpose: it queues a literal two-key record of both Score answers
  and reads them by position (``[0]``, ``[1]``), so no label picks the answer (``OUT_OF_SCOPE``
  pins the reason). A recipe with a vocabulary under yet another name is missing from both
  sides of the coverage test; the vocabulary of recipe 57, which has no constant, is declared in
  ``DECLARED_VOCABULARY``;
* ``submit`` called inside a wrapper function that receives the answer as an argument, and a
  line magic whose statement does not parse alone (an option value with a space, a multi-line
  call), which stays ``pass``;
* a fixed label passed through a local variable (``label = "budget"; answers[label]``, or
  ``a = answers["budget"]; submit(..., answer=a)``), which needs data-flow analysis;
* attribute access or ``getattr`` instead of an index (``result.redirect``,
  ``getattr(result, "redirect")``);
* a label built indirectly other than by a constant position into the vocabulary
  (``LABELS[0]`` and ``LABELS[-1]`` are caught; an f-string, ``LABELS[i]``, ``sorted(LABELS)[0]``
  and a computed key are not);
* a ``submit`` reached through an alias (``submit = queue.submit``) or a ``**{"answer": ...}``
  keyword expansion;
* a fixed label inside a helper function that a ``submit`` call's ``answer=`` merely calls.
* an answer from a different question than the one that gated: a two-stage recipe that records
  its confident first-stage answer when a second-stage proposition sent the item to review.
  Recipe 48 did this until #222's fix; its own ``tests/test_helpers.py`` pins the recorded
  answers, because which question gated is decided at run time, not in the source.

Two theoretical false positives (neither occurs in a published recipe): an explicit all-labels
record written with label keys (``answer={REDIRECT: a[REDIRECT], DISCUSSES: a[DISCUSSES]}``),
and a label-keyed lookup that is not the answer itself inside ``answer=`` (``thresholds[REDIRECT]``).
"""

import ast
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
RECIPES_DIR = REPO / "recipes"
CATALOG = json.loads((REPO / "catalog" / "recipes.json").read_text("utf-8"))
PUBLISHED = [
    recipe["slug"]
    for recipe in CATALOG["recipes"]
    if (RECIPES_DIR / recipe["slug"] / "notebook.ipynb").is_file()
]
# The module-level names the published recipes use for their several labels, in the order tried.
VOCABULARY_NAMES = (
    "LABELS",
    "DOMAINS",
    "RULES",
    "CONSTRAINTS",
    "FEATURES",  # 35
    "FIELDS",  # 39
    "CONSISTENCY_LABELS",  # 48
    "ATTRIBUTES",  # 69
    "NOUL_NAMES",  # 77
)
# A recipe with no module-level vocabulary declares its labels here. Recipe 57 asks three Noul
# questions (``build_first_questions`` and ``build_second_questions``) and defines no constant
# for them; a test pins that each declared name is still a string in its ``helpers.py``.
DECLARED_VOCABULARY = {"57-evidence-graph-updates": ("conflict", "supported", "ended")}
# Recipes that stay out of scope, with the reason. A test pins that none of them is covered.
OUT_OF_SCOPE = {
    "24-incident-priority-composition": (
        "its submit records both Score answers, ``business_impact`` and ``urgency``, as a "
        "literal two-key record, so no answer is chosen by a label; the answers are read by "
        "position (``[0]``, ``[1]``), which is not a label of any vocabulary"
    ),
}
# Published recipes whose vocabulary is detected, pinned exactly and mandatory. Declare a new
# recipe in PENDING before it publishes and move it here right after publication (#840). A recipe
# whose vocabulary name is not detected is missing from both sides of the coverage test, so add
# the name to VOCABULARY_NAMES or DECLARED_VOCABULARY.
COVERED = {
    "06-multiple-topic-labels",
    "23-pairwise-answer-evaluation",
    "25-change-evidence-review",
    "26-prompt-injection-screening",
    "31-patch-risk-triage",
    "35-semantic-feature-extraction",
    "37-research-domain-tagging",
    "39-document-extraction-cascade",
    "41-approval-scope-review",
    "42-outbound-disclosure-screening",
    "44-plan-constraint-assessment",
    "48-document-revision-consistency",
    "57-evidence-graph-updates",
    "69-visual-sku-recognition",
    "77-visual-browser-element-locator",
    "78-signature-and-stamp-localization",
    "82-reference-guided-object-search",
}
# Catalog slugs with a positive integer issue whose notebook may not be published yet. Once
# published, each must be detected. Move an entry to COVERED right after its recipe publishes
# (#840).
PENDING: set[str] = {
    "72-board-game-piece-recognition",
    "79-engineering-diagram-component-locator",
    "81-defect-localization",
}


def _label_vocabulary(helpers_source: str) -> tuple[set[str], set[str]]:
    """``(constant names, string values)`` of a helpers module's ``LABELS``, or two empty sets
    when it has no module-level ``LABELS`` naming more than one label."""
    consts: dict[str, ast.expr] = {}
    for node in ast.parse(helpers_source).body:
        target = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target = node.target
        if isinstance(target, ast.Name):
            consts[target.id] = node.value
    labels = None
    for vocabulary_name in VOCABULARY_NAMES:
        if vocabulary_name in consts:
            labels = consts[vocabulary_name]
            break
    while isinstance(labels, ast.Name):  # LABELS = CONSTRAINTS
        labels = consts.get(labels.id)
    if isinstance(labels, ast.Dict):  # {label: description}: the keys are the labels
        elements = [key for key in labels.keys if key is not None]
    elif isinstance(labels, ast.Tuple | ast.List):
        elements = list(labels.elts)
    else:
        return set(), set()
    if len(elements) < 2:
        return set(), set()
    names, values = set(), set()
    for element in elements:
        if isinstance(element, ast.Name):
            names.add(element.id)
            value = consts.get(element.id)
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                values.add(value.value)
        elif isinstance(element, ast.Constant) and isinstance(element.value, str):
            values.add(element.value)
    return names, values


# Methods that fetch an entry by its key: ``.get(label)``, ``.pop(label)``, ``.__getitem__(label)``.
FETCH_METHODS = ("get", "pop", "__getitem__")
MAGIC_LINE = re.compile(r"^\s*[%!]")
# ``%name`` (or ``%%name``), optional ``-x`` / ``-x value`` options, then a statement.
LINE_MAGIC_STATEMENT = re.compile(r"^(\s*)%{1,2}\w+(?:\s+-\w+(?:\s+[\w.]+(?=\s+\S))?)*\s+(\S.*)$")
HELP_LINE = re.compile(r"^\s*[\w.]+\?{1,2}\s*$")
SHELL_ASSIGN = re.compile(r"^\s*[\w, ]+=\s*[!%]")


def _neutralise_magic(line: str) -> str:
    """Replace a notebook magic, help or shell-assignment line with ``pass`` at the same
    indentation, so the rest of its cell still parses. A line magic followed by a statement that
    parses (``%time queue.submit(...)``) becomes that statement. Only a whole-line pattern counts (``%``
    or ``!`` first, ``name?`` alone, ``names = !cmd`` or ``names = %cmd``), so a ``?`` in a
    comment or docstring, or ``= !`` inside a string, is left alone. Applied to notebook cells
    only, never to ``helpers.py``."""
    wrapped = LINE_MAGIC_STATEMENT.match(line)
    if wrapped:  # ``%time queue.submit(...)``: the statement after the magic is still code
        try:
            ast.parse(wrapped.group(2))
            return wrapped.group(1) + wrapped.group(2)
        except SyntaxError:
            pass  # ``%pip install x``: not a statement
    if MAGIC_LINE.match(line) or HELP_LINE.match(line) or SHELL_ASSIGN.match(line):
        indent = line[: len(line) - len(line.lstrip())]
        return indent + "pass"
    return line


def _is_fixed_label(node: ast.AST, names: set[str], values: set[str]) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value in values
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Attribute):
        return node.attr in names
    if isinstance(node, ast.Subscript):  # LABELS[0], helpers.LABELS[-1]: indexes the vocabulary
        container = node.value
        vocabulary = (
            container.id
            if isinstance(container, ast.Name)
            else container.attr
            if isinstance(container, ast.Attribute)
            else None
        )
        position = node.slice
        if isinstance(position, ast.UnaryOp) and isinstance(position.op, ast.USub):
            position = position.operand
        return (
            vocabulary in VOCABULARY_NAMES
            and isinstance(position, ast.Constant)
            and isinstance(position.value, int)
        )
    return False


def _fixed_label_answers(
    source: str, names: set[str], values: set[str], magics: bool = False
) -> list[str]:
    """Source text of every ``.submit(..., answer=<expr>)`` whose expression indexes by, or
    ``.get``s, one of the recipe's labels as a fixed value. ``magics`` is true for a notebook
    cell. A source that does not parse raises ``SyntaxError``, so it fails the test and is
    never skipped."""
    lines = [_neutralise_magic(line) if magics else line for line in source.splitlines()]
    tree = ast.parse("\n".join(lines))
    found = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "submit"
        ):
            continue
        for keyword in node.keywords:
            if keyword.arg != "answer":
                continue
            for inner in ast.walk(keyword.value):
                indexed = isinstance(inner, ast.Subscript) and _is_fixed_label(
                    inner.slice, names, values
                )
                fetched = (
                    isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute)
                    and inner.func.attr in FETCH_METHODS
                    and bool(inner.args)
                    and _is_fixed_label(inner.args[0], names, values)
                )
                if indexed or fetched:
                    found.append(ast.unparse(keyword.value))
                    break
    return found


def _recipe_vocabulary(slug: str) -> tuple[set[str], set[str]]:
    """The label vocabulary of a published recipe: its declared labels, else the module-level
    constant read from ``helpers.py``."""
    if slug in DECLARED_VOCABULARY:
        return set(), set(DECLARED_VOCABULARY[slug])
    return _label_vocabulary((RECIPES_DIR / slug / "helpers.py").read_text("utf-8"))


def _recipe_hits(slug: str) -> list[str]:
    recipe = RECIPES_DIR / slug
    helpers_source = (recipe / "helpers.py").read_text("utf-8")
    names, values = _recipe_vocabulary(slug)
    if not names and not values:
        return []
    found = _fixed_label_answers(helpers_source, names, values)
    notebook = json.loads((recipe / "notebook.ipynb").read_text("utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            found += _fixed_label_answers("".join(cell["source"]), names, values, magics=True)
    return found


@pytest.mark.parametrize("slug", PUBLISHED)
def test_no_queue_records_an_answer_fixed_to_one_label(slug):
    found = _recipe_hits(slug)
    assert not found, (
        f"recipe {slug} queues items with an answer fixed to one label ({found}); on a "
        "multi-label recipe that is the wrong answer whenever another label sent the item to "
        "review. Record the answer of the label that gated it (see recipe 25's "
        "helpers.gating_label) or do not call it the cause."
    )


def _coverage_problems(detected, published, covered, pending):
    """Why ``detected`` (the published recipes with a vocabulary) is not what is expected: every
    COVERED recipe must be published and detected, unconditionally; a pending recipe must be
    detected once published; nothing else may be detected."""
    expected = covered | (pending & published)
    problems = []
    lost_notebook = covered - published
    if lost_notebook:
        problems.append(
            f"lost notebook: COVERED recipes {sorted(lost_notebook)} are not published (no "
            "notebook.ipynb file). Restore the notebook; COVERED stays mandatory."
        )
    lost_detection = expected - detected - lost_notebook
    if lost_detection:
        problems.append(
            f"lost detection: published recipes {sorted(lost_detection)} are required in "
            "COVERED or PENDING but no vocabulary is detected. Restore the module-level "
            "vocabulary in helpers.py, or fix its name in VOCABULARY_NAMES or "
            "DECLARED_VOCABULARY."
        )
    undeclared = detected - expected
    if undeclared:
        problems.append(
            f"newly detected, undeclared: {sorted(undeclared)}. Declare the recipe in PENDING "
            "(a catalog slug with a positive issue) before it is published, or in COVERED once "
            "it is published and detected."
        )
    return problems


def _pending_notebook_problems(pending, recipes_dir):
    """A pending recipe whose directory exists must have ``notebook.ipynb`` as a file there. An
    absent directory is normal pre-publication and passes. A directory without the notebook (lost
    or renamed) is neither published nor detected, so the coverage comparison cannot see it."""
    problems = []
    for slug in sorted(pending):
        folder = Path(recipes_dir) / slug
        if folder.exists() and not (folder / "notebook.ipynb").is_file():
            problems.append(
                f"lost notebook: PENDING recipe {slug} has a folder but no notebook.ipynb file. "
                "Restore or rename it back to notebook.ipynb; remove the whole folder only if "
                "the recipe is withdrawn, and then remove it from PENDING."
            )
    return problems


def _catalog_issues(recipes):
    """``{slug: issue}``; a recipe without an ``issue`` key maps to ``None``."""
    return {recipe["slug"]: recipe.get("issue") for recipe in recipes}


def _pending_problems(pending, covered, issues, out_of_scope):
    """Pending slugs must be catalog slugs with a positive, non-bool integer issue, and not
    already covered or out of scope."""
    problems = []
    if pending - set(issues):
        problems.append(f"not a catalog recipe: {sorted(pending - set(issues))}")
    unassigned = sorted(
        slug for slug in pending & set(issues) if type(issues[slug]) is not int or issues[slug] <= 0
    )
    if unassigned:
        problems.append(f"no positive integer issue: {unassigned}")
    if pending & covered:
        problems.append(f"also in COVERED: {sorted(pending & covered)}")
    if pending & set(out_of_scope):
        problems.append(f"also out of scope: {sorted(pending & set(out_of_scope))}")
    return problems


def test_the_sweep_covers_the_multi_label_recipes():
    detected = {slug for slug in PUBLISHED if any(_recipe_vocabulary(slug))}
    problems = _coverage_problems(detected, set(PUBLISHED), COVERED, PENDING)
    assert not problems, "\n".join(problems)


def test_the_pending_recipes_are_assigned_catalog_slugs():
    issues = _catalog_issues(CATALOG["recipes"])
    problems = _pending_problems(PENDING, COVERED, issues, OUT_OF_SCOPE)
    assert not problems, "\n".join(problems)


def test_a_pending_recipe_folder_keeps_its_notebook():
    problems = _pending_notebook_problems(PENDING, RECIPES_DIR)
    assert not problems, "\n".join(problems)


def test_a_pending_folder_must_hold_a_notebook_from_absent_to_valid_to_renamed_or_deleted(
    tmp_path,
):
    slug = "99-scratch"
    folder = tmp_path / slug
    notebook = folder / "notebook.ipynb"
    # absent: normal pre-publication, not required and not published
    assert not _pending_notebook_problems({slug}, tmp_path)
    assert not _coverage_problems(set(), set(), set(), {slug})
    # an existing folder with no notebook yet is rejected
    folder.mkdir()
    assert _pending_notebook_problems({slug}, tmp_path)
    # a valid notebook: accepted, and once published it must be detected
    notebook.write_text('{"cells": []}', "utf-8")
    assert not _pending_notebook_problems({slug}, tmp_path)
    assert not _coverage_problems({slug}, {slug}, set(), {slug})
    lost_detection = _coverage_problems(set(), {slug}, set(), {slug})
    assert lost_detection
    assert "lost detection" in lost_detection[0]
    # renamed: neither published nor detected, so only the folder check can catch it
    renamed = folder / "notebook-old.ipynb"
    notebook.rename(renamed)
    assert not _coverage_problems(set(), set(), set(), {slug})
    lost = _pending_notebook_problems({slug}, tmp_path)
    assert len(lost) == 1
    assert "lost notebook" in lost[0] and slug in lost[0]
    # restored, then deleted outright
    renamed.rename(notebook)
    assert not _pending_notebook_problems({slug}, tmp_path)
    notebook.unlink()
    assert _pending_notebook_problems({slug}, tmp_path)
    # a directory named notebook.ipynb is not a file
    notebook.mkdir()
    assert _pending_notebook_problems({slug}, tmp_path)


def test_the_coverage_hints_tell_the_three_failures_apart():
    lost_notebook = _coverage_problems(set(), set(), {"a"}, set())
    assert len(lost_notebook) == 1 and lost_notebook[0].startswith("lost notebook")
    lost_detection = _coverage_problems(set(), {"a"}, {"a"}, set())
    assert len(lost_detection) == 1 and lost_detection[0].startswith("lost detection")
    undeclared = _coverage_problems({"a"}, {"a"}, set(), set())
    assert len(undeclared) == 1 and undeclared[0].startswith("newly detected, undeclared")
    assert not any("this set" in text for text in lost_notebook + lost_detection + undeclared)


def test_a_covered_recipe_can_never_disappear_silently():
    covered = {"a", "b"}
    assert not _coverage_problems({"a", "b"}, {"a", "b", "c"}, covered, set())
    # b is no longer detected, b is unpublished, or an unlisted recipe appears: all fail
    assert _coverage_problems({"a"}, {"a", "b"}, covered, set())
    assert _coverage_problems({"a"}, {"a"}, covered, set())
    assert _coverage_problems({"a", "b", "c"}, {"a", "b", "c"}, covered, set())


def test_a_pending_recipe_is_required_once_published_and_may_wait_before():
    assert not _coverage_problems({"a"}, {"a"}, {"a"}, {"p"})  # unpublished: not required
    assert not _coverage_problems({"a", "p"}, {"a", "p"}, {"a"}, {"p"})  # published, detected
    assert _coverage_problems({"a"}, {"a", "p"}, {"a"}, {"p"})  # published, not detected
    assert _coverage_problems({"a", "p"}, {"a", "p"}, {"a"}, set())  # not declared at all


def test_pending_slugs_need_a_catalog_entry_with_a_positive_integer_issue():
    recipes = [{"slug": "a", "issue": 1}, {"slug": "p", "issue": 7}, {"slug": "q", "issue": 8}]
    issues = _catalog_issues(recipes)
    assert not _pending_problems({"p", "q"}, {"a"}, issues, {})
    assert _pending_problems({"typo"}, {"a"}, issues, {})
    assert _pending_problems({"a"}, {"a"}, issues, {})
    assert _pending_problems({"q"}, {"a"}, issues, {"q": "reason"})
    for bad in (None, 0, -3, True, False, 1.0, "7"):
        assert _pending_problems({"p"}, set(), _catalog_issues([{"slug": "p", "issue": bad}]), {})
    assert _pending_problems({"p"}, set(), _catalog_issues([{"slug": "p"}]), {})  # key missing


def test_a_declared_vocabulary_names_strings_the_recipe_still_uses():
    for slug, labels in DECLARED_VOCABULARY.items():
        source = (RECIPES_DIR / slug / "helpers.py").read_text("utf-8")
        strings = {
            node.value
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        assert set(labels) <= strings, f"{slug}: {sorted(set(labels) - strings)} not in helpers.py"
        assert len(labels) > 1


def test_the_recipes_left_out_of_scope_stay_out_with_a_reason():
    assert not set(OUT_OF_SCOPE) & COVERED
    assert set(OUT_OF_SCOPE) <= set(PUBLISHED)
    assert all(OUT_OF_SCOPE.values())


# --------------------------------------------------------------------------------------------
# the check itself: it must fail on the defect and pass on the corrections
# --------------------------------------------------------------------------------------------

NAMES = {"REDIRECT", "DISCUSSES", "BUDGET", "TIMELINE"}
VALUES = {"redirect", "discusses", "budget", "timeline"}


@pytest.mark.parametrize(
    "source",
    [
        'queue.submit(item, result.reason, answer=decide(example)["redirect"])',
        "queue.submit(item, result.reason, answer=decide(example)[helpers.REDIRECT])",
        "queue.submit(item, result.reason, answer=source_answers[example_id][helpers.BUDGET])",
        "review_queue.submit(item, reason, answer=answers['discusses'])",
        'queue.submit(item, reason, answer=decide(example)["redirect"].to_dict())',
        "queue.submit(item, reason, answer=decide(example)[REDIRECT])",
        'queue.submit(item, reason, answer=answers.get("redirect"))',
        "queue.submit(item, reason, answer=answers.get(helpers.BUDGET))",
        "queue.submit(item, reason, answer=answers[helpers.BUDGET][example_id])",
        '%matplotlib inline\nqueue.submit(item, reason, answer=answers["budget"])',
        '!pip list\nqueue.submit(item, reason, answer=answers["budget"])',
        'for e in xs:\n    %time f()\n    queue.submit(item, reason, answer=answers["budget"])',
        'files = !ls\nqueue.submit(item, reason, answer=answers["budget"])',
        'helpers.decide?\nqueue.submit(item, reason, answer=answers["budget"])',
        'queue.submit(item, reason, answer=answers["budget"])  # really?',
        'queue.submit(item, reason, note="a = !b", answer=answers["budget"])',
        'x = "= !"\nqueue.submit(item, reason, answer=answers["budget"], note="= !x")',
        # a line magic wrapped around the submit call itself
        '%time queue.submit(item, reason, answer=answers["budget"])',
        'for e in xs:\n    %time queue.submit(item, reason, answer=answers["budget"])',
        '%timeit -n 3 queue.submit(item, reason, answer=answers["budget"])',
        "%%time queue.submit(item, reason, answer=answers[helpers.BUDGET])",
        # .pop and .__getitem__ by a label
        'queue.submit(item, reason, answer=answers.pop("budget"))',
        "queue.submit(item, reason, answer=answers.pop(helpers.BUDGET))",
        'queue.submit(item, reason, answer=answers.__getitem__("budget"))',
        "queue.submit(item, reason, answer=answers.__getitem__(BUDGET))",
        # an index into the vocabulary constant
        "queue.submit(item, reason, answer=answers[helpers.LABELS[0]])",
        "queue.submit(item, reason, answer=answers[LABELS[-1]])",
        "queue.submit(item, reason, answer=answers.get(ATTRIBUTES[1]))",
        "queue.submit(item, reason, answer=answers[helpers.NOUL_NAMES[0]])",
    ],
)
def test_the_check_rejects_an_answer_fixed_to_one_label(source):
    assert _fixed_label_answers(source, NAMES, VALUES, magics=True)


@pytest.mark.parametrize(
    "source",
    [
        "queue.submit(item, result.reason, answer=decide(example)[gating])",
        "queue.submit(item, result.reason, answer=source_answers[example_id][gating])",
        "review_queue.submit(item, reason, answer=decide(e)[label])",
        "queue.submit(item, result.reason, answer=answer_)",
        "queue.submit(item, result.reason)",
        "queue.submit(item, result.reason, answer=decide(example)[gating_label(result)])",
        'queue.submit(item, result.reason, answer=row["answer"])',
        'queue.submit(item, result.reason, answer=answers_by_id["ex-01"])',
        "queue.submit(item, reason, answer=answers.get(gating))",
        "%matplotlib inline\nqueue.submit(item, reason, answer=decide(e)[gating])",
        "%time queue.submit(item, reason, answer=decide(e)[gating])",
        "%timeit -n 3 queue.submit(item, reason, answer=answers)",
        "%pip install x\nqueue.submit(item, reason, answer=decide(e)[gating])",
        "queue.submit(item, reason, answer=answers.pop(gating))",
        "queue.submit(item, reason, answer=answers.__getitem__(gating))",
        "queue.submit(item, reason, answer=answers[helpers.LABELS[i]])",
        "queue.submit(item, reason, answer=answers[OTHER[0]])",
        "queue.submit(item, reason, answer=[a[label] for label in helpers.LABELS])",
        "queue.submit(item, reason, answer=answers[sorted(helpers.LABELS)[0]])",
    ],
)
def test_the_check_accepts_a_label_chosen_per_item(source):
    assert not _fixed_label_answers(source, NAMES, VALUES, magics=True)


def test_a_single_label_vocabulary_is_out_of_scope_and_aliases_resolve():
    single = 'QUESTION = "is_spam"\nLABELS = (QUESTION,)\n'
    assert _label_vocabulary(single) == (set(), set())
    two = 'A = "a"\nB = "b"\nLABELS = (A, B)\n'
    assert _label_vocabulary(two) == ({"A", "B"}, {"a", "b"})
    alias = 'A = "a"\nB = "b"\nCS = (A, B)\nLABELS = CS\n'
    assert _label_vocabulary(alias) == ({"A", "B"}, {"a", "b"})


def test_a_module_level_attributes_tuple_is_detected_and_recording_the_one_answer_is_not():
    # recipe 72 shape: one Choice over visual attributes, still a detected vocabulary
    helpers = 'ATTRIBUTES = ("form", "colour", "mark")\n'
    names, values = _label_vocabulary(helpers)
    assert (names, values) == (set(), {"form", "colour", "mark"})
    assert _fixed_label_answers(
        'queue.submit(item, reason, answer=answers["colour"])', names, values
    )
    assert not _fixed_label_answers("queue.submit(item, reason, answer=answers)", names, values)


def test_a_dict_vocabulary_is_read_by_its_keys_and_other_names_are_accepted():
    dict_labels = 'LABELS = {"pricing": "p", "support": "s"}\n'
    assert _label_vocabulary(dict_labels) == (set(), {"pricing", "support"})
    domains = 'DOMAINS: dict[str, str] = {"bio": "b", "cs": "c"}\n'
    assert _label_vocabulary(domains) == (set(), {"bio", "cs"})
    rules = 'PRICING = "pricing"\nCONTACT = "contact"\nRULES = (PRICING, CONTACT)\n'
    assert _label_vocabulary(rules) == ({"PRICING", "CONTACT"}, {"pricing", "contact"})
    assert _label_vocabulary('LABELS = {"only": "x"}\n') == (set(), set())
    assert _label_vocabulary('OTHER = ("a", "b")\n') == (set(), set())


def test_a_docstring_ending_in_a_question_mark_does_not_hide_a_fixed_label_in_helpers():
    # seat A's recipe 44 mutant: helpers.py is read as plain Python, never as a notebook cell
    source = (
        '"""Is this a docstring?\n'
        'More."""\n'
        "def enqueue(queue, item, answers):\n"
        '    queue.submit(item, "r", answer=answers[BUDGET])\n'
    )
    assert _fixed_label_answers(source, NAMES, VALUES)


def test_a_source_that_does_not_parse_fails_instead_of_being_skipped():
    with pytest.raises(SyntaxError):
        _fixed_label_answers("def broken(:\n", NAMES, VALUES)


def test_the_magic_patterns_are_whole_line_only():
    assert _neutralise_magic("    %time f()") == "    f()"
    assert _neutralise_magic("    %time") == "    pass"
    assert _neutralise_magic("files = !ls") == "pass"
    assert _neutralise_magic("helpers.decide?") == "pass"
    assert _neutralise_magic("helpers.decide??") == "pass"
    assert _neutralise_magic("x = 'what?'") == "x = 'what?'"
    assert _neutralise_magic("y = 1  # why?") == "y = 1  # why?"
    assert _neutralise_magic('s = "= !x"') == 's = "= !x"'
    assert _neutralise_magic("%time f(1)") == "f(1)"
    assert _neutralise_magic("    %timeit -n 3 f(1)") == "    f(1)"
    assert _neutralise_magic("%pip install x") == "pass"
