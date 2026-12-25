"""Match the published decision-lab notebooks to the lab registry, and list them for CI (#904).

    python tools/lab_ci.py check [--root DIR]
    python tools/lab_ci.py matrix [--root DIR] [--github-output FILE]

``check`` reads ``src/jev_cookbook/labs/catalog.py`` (the ``LABS`` registry) and ``labs/``, and
prints one line per problem, exiting 1 if there is any. It rejects:

- a registry entry that appears twice (a slug can have only one notebook, so this is the duplicate);
- a notebook folder whose name is not a registry slug (an unknown slug);
- a notebook anywhere under ``labs/`` other than ``labs/notebook.ipynb`` and ``labs/<slug>/notebook.ipynb``
  (a misnamed file would otherwise never be executed);
- a notebook that a guide or ``labs/README.md`` links to but that does not exist (a broken link);
- a published notebook that its own guide (``labs/<slug>.md``) or the index does not link to;
- a missing ``labs/notebook.ipynb`` (the guided workbook, which is discovered separately).

Rollout is incremental: a registry slug without a notebook is fine and is not reported. A notebook
is published once it is in ``labs/<slug>/notebook.ipynb``.

With ``complete=True`` (the ``--complete`` flag, which the labs workflow passes now that the collection
is whole) the collection itself is also checked, against ``LAB_COUNT`` and ``LABS_PER_LEVEL``. It rejects:

- a registry that does not hold exactly 25 distinct labs, or does not hold five labs per level;
- a registry entry whose level is not one of the five levels (misclassified);
- a registry lab with no published notebook (missing), or no guide ``labs/<slug>.md``;
- a guide for a slug the registry does not list (orphaned);
- a lab that ``labs/README.md`` does not list, or lists under another level's heading, or whose
  guide's level line says another level (misclassified).

The 100 recipe notebooks are not labs and are not counted here; ``recipe_count`` reports them.

``matrix`` runs the same checks, then prints the notebooks to execute as JSON in the shape GitHub
Actions needs for ``strategy.matrix``: ``{"include": [{"name": ..., "notebook": ...}, ...]}``. The
workbook is always included as ``workbook``. With ``--github-output`` it also writes ``matrix=``
and ``count=`` lines (count is the number of notebooks).

Standard library only, so the discovery job needs no install. The registry is read with ``ast``,
not imported, which keeps it free of the package's runtime dependencies.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = "labs/notebook.ipynb"
# Inline links, with an optional <angle-bracketed> target and an optional "title", and reference
# definitions such as "[nb]: labs/x/notebook.ipynb". Both kinds name a file a reader may open.
LINK = re.compile(r'\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)')
REFERENCE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?([^\s>]+)>?", re.MULTILINE)
LAB_COUNT = 25
LEVELS = ("Beginner", "Easy", "Intermediate", "Advanced", "Expert")
LABS_PER_LEVEL = 5
RECIPE_COUNT = 100


def registry_entries(root: Path) -> tuple[list[tuple[str, str]], list[str]]:
    """Return ``(slug, level)`` for each ``Lab(...)`` in ``LABS``, in order, and any registry problems."""
    tree = ast.parse((root / "src/jev_cookbook/labs/catalog.py").read_text("utf-8"))
    entries: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "LABS" for t in node.targets
        ):
            for entry in node.value.elts:
                if (
                    isinstance(entry, ast.Call)
                    and isinstance(entry.func, ast.Name)
                    and entry.func.id == "Lab"
                    and entry.args
                    and isinstance(entry.args[0], ast.Constant)
                ):
                    level = entry.args[2] if len(entry.args) > 2 else None
                    if level is None:
                        level_value = next(
                            (k.value for k in entry.keywords if k.arg == "level"), None
                        )
                        level = level_value
                    level_text = (
                        level.value
                        if isinstance(level, ast.Constant) and isinstance(level.value, str)
                        else ""
                    )
                    entries.append((entry.args[0].value, level_text))
    slugs = [slug for slug, _ in entries]
    problems = [
        f"registry: duplicate entry '{s}'" for s in sorted({s for s in slugs if slugs.count(s) > 1})
    ]
    return entries, problems


def registry_slugs(root: Path) -> tuple[list[str], list[str]]:
    """Return the slugs in ``LABS`` in order, and any problems with the registry itself."""
    entries, problems = registry_entries(root)
    return [slug for slug, _ in entries], problems


HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)


def without_comments(text: str) -> str:
    """Markdown with its HTML comments removed: a link inside a comment is not shown, so not a link."""
    return HTML_COMMENT.sub("", text)


def linked_notebooks(markdown: Path, root: Path) -> tuple[set[str], list[str]]:
    """Repository paths of every notebook a markdown file links to, resolved from its own folder.

    The second value names links that leave the repository, which are reported as problems.
    """
    targets: set[str] = set()
    outside: list[str] = []
    text = without_comments(markdown.read_text("utf-8"))
    for target in [*LINK.findall(text), *REFERENCE.findall(text)]:
        path = target.split("#", 1)[0]
        if path.endswith(".ipynb") and "://" not in path:
            resolved = (markdown.parent / path).resolve()
            try:
                targets.add(resolved.relative_to(root.resolve()).as_posix())
            except ValueError:
                outside.append(path)
    return targets, outside


# Names that start a live run or reach the backend. A published notebook uses live_section only.
LOWER_LEVEL_LIVE = frozenset({"open_run", "LiveRun", "LiveBackend", "run_selection", "get_run"})
# Names that reach a backend, the SDK or the command line, or run code from a string. A published
# notebook has no use for them, so a copy that brings one in by accident is refused.
REFUSED_NAMES = frozenset(
    {
        "get_backend",
        "TypeSafeClient",
        "main",
        "subprocess",
        "exec",
        "eval",
        "globals",
        "locals",
        "vars",
        "setattr",
        "popen",
        "runpy",
    }
)


def _names_live_section(node: ast.AST) -> bool:
    """A bare ``live_section`` name or a ``something.live_section`` attribute."""
    if isinstance(node, ast.Name):
        return node.id == "live_section"
    return isinstance(node, ast.Attribute) and node.attr == "live_section"


def _is_name(node: ast.AST | None, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def live_switch_problems(path: Path, rel: str) -> list[str]:
    """Keep a published notebook from going live except through its own visible switches.

    Exactly one top-level ``LIVE = False`` and one ``SEND = False``, in the same code cell as the one
    ``live_section(..., live=LIVE, send=SEND, ...)`` call. No other assignment to either name, no
    ``**`` unpacking or ``live``/``send`` keyword other than those two names, no literal ``True`` for
    them, no dictionary key ``"live"`` or ``"send"``, no direct use of the lower-level live names, and
    no code cell that does not parse (a magic or shell line would hide code from this check), no
    alias of ``live_section`` (an ``as`` name, a variable, ``partial``), no alias of a switch name,
    no match pattern that binds a switch name, and none of the names in ``REFUSED_NAMES``.

    Left to human review, deliberately: ``getattr``, ``__import__``, ``importlib``, the SDK
    imported under its own name, and an alias of a module such as ``import os as o; o.system()``,
    which this check does not follow. They need a deliberate author, and the reader's key and
    switch still decide whether anything is sent.
    """
    notebook = json.loads(path.read_text("utf-8"))
    problems: list[str] = []
    trees: list[tuple[int, ast.Module]] = []
    for number, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        try:
            trees.append((number, ast.parse(source)))
        except SyntaxError:
            problems.append(
                f"{rel}: code cell {number} does not parse; magics and shell lines are refused"
            )
    switch_cells: dict[str, list[int]] = {"LIVE": [], "SEND": []}
    call_cells: list[int] = []
    for number, tree in trees:
        allowed: set[int] = set()
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in switch_cells
            ):
                name = node.targets[0].id
                switch_cells[name].append(number)
                allowed.add(id(node.targets[0]))
                if ast.unparse(node.value) != "False":
                    problems.append(f"{rel}: {name} must be False in the committed notebook")
        live_section_funcs = {
            id(node.func)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and _names_live_section(node.func)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Name)
                and node.id in switch_cells
                and isinstance(node.ctx, ast.Store)
            ):
                if id(node) not in allowed:
                    problems.append(
                        f"{rel}: {node.id} is assigned other than as a top-level switch"
                    )
            if isinstance(node, ast.Name) and node.id in LOWER_LEVEL_LIVE:
                problems.append(f"{rel}: {node.id} is a lower-level live name; use live_section")
            if isinstance(node, ast.Attribute) and node.attr in LOWER_LEVEL_LIVE:
                problems.append(f"{rel}: {node.attr} is a lower-level live name; use live_section")
            if isinstance(node, ast.alias) and node.name in LOWER_LEVEL_LIVE:
                problems.append(f"{rel}: {node.name} is a lower-level live name; use live_section")
            if isinstance(node, ast.alias):
                if node.asname in switch_cells or (
                    node.asname is None and node.name in switch_cells
                ):
                    problems.append(f"{rel}: a switch name may not be an import alias")
                if node.name == "live_section" and node.asname is not None:
                    problems.append(f"{rel}: live_section is imported under another name")
                if node.name in REFUSED_NAMES or node.name in ("subprocess", "__main__"):
                    problems.append(f"{rel}: {node.name} is not used in a published notebook")
                if node.name == "*":
                    problems.append(f"{rel}: a star import is not used in a published notebook")
            if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name in switch_cells:
                problems.append(f"{rel}: a match pattern may not bind {node.name}")
            if isinstance(node, ast.Name) and node.id in REFUSED_NAMES:
                problems.append(f"{rel}: {node.id} is not used in a published notebook")
            if isinstance(node, ast.Attribute) and node.attr in REFUSED_NAMES:
                problems.append(f"{rel}: {node.attr} is not used in a published notebook")
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "system"
                and _is_name(node.value, "os")
            ):
                problems.append(f"{rel}: os.system is not used in a published notebook")
            if isinstance(node, ast.ImportFrom) and node.module == "os":
                if any(alias.name == "system" for alias in node.names):
                    problems.append(f"{rel}: os.system is not used in a published notebook")
            if _names_live_section(node) and id(node) not in live_section_funcs:
                problems.append(
                    f"{rel}: live_section may only be called directly, not used as a value"
                )
            if isinstance(node, ast.Dict) and any(
                isinstance(key, ast.Constant) and key.value in ("live", "send") for key in node.keys
            ):
                problems.append(f"{rel}: a dictionary with a 'live' or 'send' key is refused")
            if isinstance(node, ast.keyword) and node.arg in ("live", "send"):
                if isinstance(node.value, ast.Constant):
                    problems.append(f"{rel}: a literal {node.arg}= turns a live run on or off")
            if isinstance(node, ast.Call):
                func = node.func
                called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if called == "live_section":
                    call_cells.append(number)
                    keywords = {kw.arg: kw.value for kw in node.keywords}
                    if None in keywords:
                        problems.append(f"{rel}: live_section may not take **arguments")
                    if not (
                        _is_name(keywords.get("live"), "LIVE")
                        and _is_name(keywords.get("send"), "SEND")
                    ):
                        problems.append(
                            f"{rel}: live_section must be called with live=LIVE, send=SEND"
                        )
    if not any(switch_cells.values()) and not call_cells:
        return problems
    if len(call_cells) != 1:
        problems.append(f"{rel}: needs exactly one live_section call (found {len(call_cells)})")
    for name, cells in switch_cells.items():
        if len(cells) != 1 or (call_cells and cells[0] != call_cells[0]):
            problems.append(
                f"{rel}: needs exactly one top-level '{name} = False', in the cell of the live_section call"
            )
    return problems


def check(root: Path = ROOT, *, complete: bool = False) -> tuple[list[str], list[str]]:
    """Return (problems, published slugs). Problems is empty when the labs are consistent.

    ``complete`` adds the collection checks (25 labs, five per level, placed under the right level).
    """
    entries, problems = registry_entries(root)
    slugs = [slug for slug, _ in entries]
    labs = root / "labs"
    registered = set(slugs)
    published: dict[str, str] = {}
    for path in sorted(labs.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.relative_to(labs).parts:  # match inside labs/, not above it
            # Jupyter's autosave copies are local state, not published notebooks (git ignores them).
            continue
        rel = path.relative_to(root).as_posix()
        if path.relative_to(labs).parts not in (
            ("notebook.ipynb",),
            (path.parent.name, "notebook.ipynb"),
        ):
            problems.append(
                f"{rel}: misplaced notebook; only labs/notebook.ipynb and labs/<slug>/notebook.ipynb are allowed"
            )
            continue
        if path == labs / "notebook.ipynb":
            problems.extend(live_switch_problems(path, rel))
            continue
        folder = path.parent.name
        if folder not in registered:
            problems.append(f"{rel}: unknown slug '{folder}' (not in the lab registry)")
            continue
        published[folder] = rel
        problems.extend(live_switch_problems(path, rel))
    if not (root / WORKBOOK).is_file():
        problems.append(f"{WORKBOOK}: the guided workbook is missing")

    index = labs / "README.md"
    advertised_index = linked_notebooks(index, root)[0] if index.is_file() else set()
    for slug in sorted(published):
        rel = published[slug]
        guide = labs / f"{slug}.md"
        if not guide.is_file():
            problems.append(f"{rel}: has no guide labs/{slug}.md")
        elif rel not in linked_notebooks(guide, root)[0]:
            problems.append(f"{rel}: not linked from its guide labs/{slug}.md")
        if rel not in advertised_index:
            problems.append(f"{rel}: not linked from labs/README.md")

    for markdown in [index, *sorted(labs.glob("*.md"))]:
        if not markdown.is_file():
            continue
        where = markdown.relative_to(root).as_posix()
        targets, outside = linked_notebooks(markdown, root)
        for path in outside:
            problems.append(f"{where}: links to {path}, which leaves the repository")
        for rel in sorted(targets):
            if not (root / rel).is_file():
                problems.append(f"{where}: links to {rel}, which does not exist")
    if complete:
        problems.extend(collection_problems(root, entries, set(published)))
    return problems, sorted(published)


TABLE_GUIDE = re.compile(r"\[([^\]]*)\]\((?:\.{1,2}/)?([a-z_]+)\.md\)")


def registry_titles(root: Path) -> dict[str, str]:
    """The title of each lab in ``LABS``, as the registry gives it."""
    tree = ast.parse((root / "src/jev_cookbook/labs/catalog.py").read_text("utf-8"))
    titles: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "LABS" for t in node.targets
        ):
            for entry in node.value.elts:
                if (
                    isinstance(entry, ast.Call)
                    and isinstance(entry.func, ast.Name)
                    and entry.func.id == "Lab"
                    and len(entry.args) > 1
                    and isinstance(entry.args[0], ast.Constant)
                    and isinstance(entry.args[1], ast.Constant)
                ):
                    titles[entry.args[0].value] = entry.args[1].value
    return titles


def index_rows(root: Path) -> dict[str, list[tuple[str, str]]]:
    """Each table row of labs/README.md that links a lab guide, as slug -> [(level heading, row)]."""
    rows: dict[str, list[tuple[str, str]]] = {}
    heading = ""
    index = root / "labs" / "README.md"
    if not index.is_file():
        return rows
    for line in without_comments(index.read_text("utf-8")).splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            continue
        if not line.lstrip().startswith("|"):
            continue  # only table rows place a lab; a prose link does not
        # A row counts for every guide it links, so a second lab's row that names another lab's
        # guide is a second row for that lab. A bold title or a "./" link is still a link.
        for _title, guide in TABLE_GUIDE.findall(line):
            rows.setdefault(guide, []).append((heading, line))
    return rows


def guide_level(root: Path, slug: str) -> str | None:
    """The level word on a lab guide's line under its title, such as ``Beginner · [All labs]``."""
    guide = root / "labs" / f"{slug}.md"
    if not guide.is_file():
        return None
    for line in guide.read_text("utf-8").splitlines()[1:4]:
        match = re.match(r"^([A-Za-z]+) · ", line)
        if match:
            return match.group(1)
    return None


def collection_problems(
    root: Path, entries: list[tuple[str, str]], published: set[str]
) -> list[str]:
    """The whole-collection checks: count, levels, notebooks, guides, index and orphans."""
    problems: list[str] = []
    slugs = [slug for slug, _ in entries]
    distinct = set(slugs)
    if len(distinct) != LAB_COUNT:
        problems.append(f"registry: expected {LAB_COUNT} distinct labs, found {len(distinct)}")
    for level in LEVELS:
        count = sum(1 for _, lv in entries if lv == level)
        if count != LABS_PER_LEVEL:
            problems.append(f"registry: {level} has {count} lab(s); expected {LABS_PER_LEVEL}")
    rows = index_rows(root)
    for slug, level in entries:
        if level not in LEVELS:
            problems.append(f"registry: lab '{slug}' has unknown level '{level}' (misclassified)")
        if slug not in published:
            problems.append(
                f"registry: lab '{slug}' has no published notebook labs/{slug}/notebook.ipynb"
            )
        guide = root / "labs" / f"{slug}.md"
        if not guide.is_file():
            problems.append(f"registry: lab '{slug}' has no guide labs/{slug}.md")
        elif guide_level(root, slug) != level:
            problems.append(
                f"labs/{slug}.md: level line says '{guide_level(root, slug)}', registry says '{level}' (misclassified)"
            )
        found = rows.get(slug, [])
        if not found:
            problems.append(f"labs/README.md: does not list lab '{slug}' (missing from the index)")
            continue
        if len(found) > 1:
            problems.append(f"labs/README.md: lists '{slug}' in {len(found)} rows; one row per lab")
        heading, line = found[0]
        title = registry_titles(root).get(slug)
        for text, guide in TABLE_GUIDE.findall(line):
            if guide == slug and text != title:
                problems.append(
                    f"labs/README.md: the row for '{slug}' is titled {text!r}; the registry says {title!r}"
                )
        if heading != level:
            problems.append(
                f"labs/README.md: lists '{slug}' under {heading}, registry says {level} (misclassified)"
            )
        notebooks = set(re.findall(r"\]\(([a-z_]+)/notebook\.ipynb\)", line))
        if notebooks != {slug}:
            problems.append(
                f"labs/README.md: the row for '{slug}' links the notebook of "
                f"{', '.join(sorted(notebooks)) or 'nothing'}; it must link only {slug}'s"
            )
    for slug in sorted(distinct & published):
        # The link runs both ways: the guide names its notebook (above), and the notebook names its guide.
        notebook = root / "labs" / slug / "notebook.ipynb"
        cells = json.loads(notebook.read_text("utf-8")).get("cells", [])
        text = without_comments(
            "\n".join(
                "".join(cell.get("source", []))
                for cell in cells
                if cell.get("cell_type") == "markdown"
            )
        )
        if not re.search(rf"\]\((?:\.\./)?(?:labs/)?{re.escape(slug)}\.md\)", text):
            problems.append(
                f"labs/{slug}/notebook.ipynb: has no link back to its guide labs/{slug}.md"
            )
    labs = root / "labs"
    for guide in sorted(labs.rglob("*.md")):
        if guide.parent != labs:
            problems.append(
                f"{guide.relative_to(root).as_posix()}: a guide must sit directly in labs/"
            )
    for folder in sorted(p for p in labs.iterdir() if p.is_dir()):
        if folder.name.startswith((".", "__")):
            continue
        if folder.name not in distinct:
            problems.append(f"labs/{folder.name}/: unknown folder (not a registry slug)")
    for guide in sorted(labs.glob("*.md")):
        if guide.name != "README.md" and guide.stem not in distinct:
            problems.append(
                f"labs/{guide.name}: orphaned guide; no registry entry for '{guide.stem}'"
            )
    return problems


def recipe_count(root: Path = ROOT) -> int:
    """The recipe notebooks, counted apart from the labs: ``recipes/<number>-slug/notebook.ipynb``."""
    return len(
        [
            p
            for p in (root / "recipes").glob("*/notebook.ipynb")
            if re.match(r"^\d+-", p.parent.name)
        ]
    )


def matrix(root: Path = ROOT, *, complete: bool = False) -> list[dict[str, str]]:
    """The notebooks to execute: every published lab, then the workbook."""
    _, published = check(root, complete=complete)
    items = [{"name": slug, "notebook": f"labs/{slug}/notebook.ipynb"} for slug in published]
    return [*items, {"name": "workbook", "notebook": WORKBOOK}]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check and list the decision-lab notebooks.")
    parser.add_argument("command", choices=["check", "matrix"])
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="repository root (default: this one)"
    )
    parser.add_argument("--github-output", help="file that receives matrix= and count= lines")
    parser.add_argument(
        "--complete",
        action="store_true",
        help="also require the whole collection: 25 labs, five per level, all placed correctly",
    )
    args = parser.parse_args(argv)
    problems, published = check(args.root, complete=args.complete)
    if problems:
        for problem in problems:
            print(f"lab check: {problem}")
        print(f"lab check failed: {len(problems)} problem(s)")
        return 1
    if args.command == "check":
        print(
            f"labs: {len(published)} published lab notebook(s) match the registry; workbook found"
        )
        return 0
    items = matrix(args.root, complete=args.complete)
    text = json.dumps({"include": items}, separators=(",", ":"))
    print(text)
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"matrix={text}\ncount={len(items)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
