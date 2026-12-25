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
LINK = re.compile(r"\]\(([^)\s]+)\)")


def registry_slugs(root: Path) -> tuple[list[str], list[str]]:
    """Return the slugs in ``LABS`` in order, and any problems with the registry itself."""
    tree = ast.parse((root / "src/jev_cookbook/labs/catalog.py").read_text("utf-8"))
    slugs: list[str] = []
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
                    slugs.append(entry.args[0].value)
    problems = [
        f"registry: duplicate entry '{s}'" for s in sorted({s for s in slugs if slugs.count(s) > 1})
    ]
    return slugs, problems


def linked_notebooks(markdown: Path, root: Path) -> tuple[set[str], list[str]]:
    """Repository paths of every notebook a markdown file links to, resolved from its own folder.

    The second value names links that leave the repository, which are reported as problems.
    """
    targets: set[str] = set()
    outside: list[str] = []
    for target in LINK.findall(markdown.read_text("utf-8")):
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
        "system",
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

    Left to human review, deliberately: ``getattr``, ``__import__``, ``importlib`` and the SDK
    imported under its own name. They need a deliberate author, and the reader's key and switch
    still decide whether anything is sent.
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


def check(root: Path = ROOT) -> tuple[list[str], list[str]]:
    """Return (problems, published slugs). Problems is empty when the labs are consistent."""
    slugs, problems = registry_slugs(root)
    labs = root / "labs"
    registered = set(slugs)
    published: dict[str, str] = {}
    for path in sorted(labs.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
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
    return problems, sorted(published)


def matrix(root: Path = ROOT) -> list[dict[str, str]]:
    """The notebooks to execute: every published lab, then the workbook."""
    _, published = check(root)
    items = [{"name": slug, "notebook": f"labs/{slug}/notebook.ipynb"} for slug in published]
    return [*items, {"name": "workbook", "notebook": WORKBOOK}]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check and list the decision-lab notebooks.")
    parser.add_argument("command", choices=["check", "matrix"])
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="repository root (default: this one)"
    )
    parser.add_argument("--github-output", help="file that receives matrix= and count= lines")
    args = parser.parse_args(argv)
    problems, published = check(args.root)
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
    items = matrix(args.root)
    text = json.dumps({"include": items}, separators=(",", ":"))
    print(text)
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"matrix={text}\ncount={len(items)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
