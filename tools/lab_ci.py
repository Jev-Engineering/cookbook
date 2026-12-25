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


def live_switch_problems(path: Path, rel: str) -> list[str]:
    """The live switches of a committed notebook: exactly one top-level ``LIVE = False`` and one
    ``SEND = False``, no other assignment to either name, and no literal ``live=True`` or
    ``send=True`` keyword. A saved notebook with either on sends again on Restart and Run All."""
    notebook = json.loads(path.read_text("utf-8"))
    trees = []
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", []))
            try:
                trees.append(ast.parse(source))
            except SyntaxError:
                continue
    problems: list[str] = []
    top = {"LIVE": [], "SEND": []}
    allowed: set[int] = set()
    for tree in trees:
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in top
            ):
                top[node.targets[0].id].append(node)
                allowed.add(id(node.targets[0]))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in top and isinstance(node.ctx, ast.Store):
                if id(node) not in allowed:
                    problems.append(
                        f"{rel}: {node.id} is assigned other than as a top-level switch"
                    )
            if isinstance(node, ast.keyword) and node.arg in ("live", "send"):
                if isinstance(node.value, ast.Constant) and node.value.value is True:
                    problems.append(f"{rel}: a literal {node.arg}=True turns a live run on")
    if not any(top.values()):
        return problems
    for name in ("LIVE", "SEND"):
        values = [ast.unparse(node.value) for node in top[name]]
        if values != ["False"]:
            problems.append(
                f"{rel}: needs exactly one top-level '{name} = False' (found {values or 'none'})"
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
