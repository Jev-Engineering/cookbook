"""The one syntactic private-name scanner behind the #209 recipe guard and the #532 package guard.

A leading underscore marks a name as internal to the module that defines it. This helper reports
every place a piece of source reaches a private name of *another* ``jev_cookbook`` module. Two
policies share one scanner:

- **Recipe policy** (the default, ``package=None``): recipes and the scaffolder's output are what
  readers copy, so private *modules* count too (``jev_cookbook._canonical``,
  ``jev_cookbook.fixtures._scan``). Relative imports are the recipe's own and are ignored.
- **Package policy** (``package="jev_cookbook"`` or a subpackage): the scanned source is a module
  inside the package. Its relative imports are resolved against ``package``, and underscore
  *modules* (``_canonical``, ``_paths``) are shared private homes, so importing them is allowed;
  a private *member* of any module, underscore modules included, is still reported.

What counts as a use: an imported private name (``from .backends import _check_request``), a
private attribute reached through a local name bound to the package or one of its modules, at any
depth and also after public non-module parts (``frames._x``, ``jc.frames.frame_at._x``), and a
literal ``getattr(frames, "_x")``. A local name that is imported more than once keeps every module
it was bound to, so a later import cannot hide an earlier one. Dunders are public. Findings are
canonical: every spelling of one edge reports the same dotted target.

Known limits, on purpose, because this is a lint and not an interpreter: bindings are not
scoped (a local variable named like an imported module is treated as that module, which can only
over-report), assignments are not followed (``f = frames; f._x`` is not seen), a name imported
as an object is not followed (``from .frames import frame_at; frame_at._x``), and ``importlib``
strings, a computed ``getattr`` name and ``vars()`` or ``__dict__`` lookups are not detected.

This is a plain helper, not a test module: tests load it by path (pytest runs with
``--import-mode=importlib``), and it imports neither the package nor any test module.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
PACKAGE = REPO / "src" / "jev_cookbook"
ROOT = "jev_cookbook"


def _module_name(path: Path) -> str:
    return ".".join((ROOT, *path.relative_to(PACKAGE).with_suffix("").parts)).removesuffix(
        ".__init__"
    )


# Every real dotted module path in the package, at any depth, computed once.
MODULES = frozenset({ROOT} | {_module_name(path) for path in PACKAGE.rglob("*.py")})
# Every module or subpackage a recipe could bind a local name to with ``from jev_cookbook import``.
SUBMODULES = frozenset(name.split(".")[1] for name in MODULES if name.count(".") >= 1)


def is_private(name: str) -> bool:
    """A leading underscore that is not a dunder: ``_dump`` and ``_canonical`` are private,
    ``__version__`` is public."""
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def has_private_part(module: str) -> bool:
    return any(is_private(part) for part in module.split("."))


class Hit(NamedTuple):
    """One private use: ``target`` is the dotted module reached, ``member`` the private name of it
    (empty when the private part is the module path itself), ``text`` how it reads."""

    target: str
    member: str
    text: str


def package_of(module: str) -> str:
    """The package a module's relative imports resolve against (a package is its own)."""
    return (
        module
        if (PACKAGE / Path(*module.split(".")[1:]) / "__init__.py").exists()
        else (module.rpartition(".")[0])
    )


def _resolve(node: ast.ImportFrom, package: str | None) -> str | None:
    if not node.level:
        return node.module or ""
    if package is None:
        return None  # a recipe's own relative import
    parts = package.split(".")
    if node.level > len(parts):
        raise ValueError(f"relative import beyond the top of {ROOT} (level {node.level})")
    base = parts[: len(parts) - node.level + 1]
    return ".".join([*base, *([node.module] if node.module else [])])


def private_hits(source: str, *, package: str | None = None) -> list[Hit]:
    """Every private use in ``source`` under the recipe policy (``package=None``) or under the
    package policy for a module inside ``package``; see the module docstring."""
    allow_private_modules = package is not None
    tree = ast.parse(source)
    bound: dict[str, set[str]] = {}  # local name -> every jev_cookbook module it was bound to
    hits: list[Hit] = []

    def shared(module: str) -> bool:
        return module == ROOT or module.startswith(ROOT + ".")

    def module_path(module: str, text: str) -> None:
        if not allow_private_modules and has_private_part(module):
            hits.append(Hit(module, "", text))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not shared(alias.name):
                    continue
                module_path(alias.name, f"import {alias.name}")
                local, target = (alias.asname, alias.name) if alias.asname else (ROOT, ROOT)
                bound.setdefault(local, set()).add(target)
        elif isinstance(node, ast.ImportFrom):
            module = _resolve(node, package)
            if module is None or not shared(module):
                continue
            module_path(module, f"from {module} import ...")
            for alias in node.names:
                target = f"{module}.{alias.name}"
                if target in MODULES:  # `from . import frames` binds a module
                    module_path(target, f"from {module} import {alias.name}")
                    bound.setdefault(alias.asname or alias.name, set()).add(target)
                elif is_private(alias.name):
                    hits.append(Hit(module, alias.name, f"from {module} import {alias.name}"))

    def walk_chain(start: str, attrs: list[str]) -> None:
        current, rest = start, list(attrs)
        while rest and f"{current}.{rest[0]}" in MODULES:  # follow real submodules first
            current = f"{current}.{rest.pop(0)}"
            if not allow_private_modules and is_private(current.rpartition(".")[2]):
                hits.append(Hit(current, "", current))
                return
        for position, attr in enumerate(rest):  # then the first private part of an object
            if is_private(attr):
                member = ".".join(rest[: position + 1])
                hits.append(Hit(current, member, f"{current}.{member}"))
                return

    inner = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and id(node) not in inner:
            attrs: list[str] = []
            base: ast.expr = node
            while isinstance(base, ast.Attribute):
                attrs.insert(0, base.attr)
                base = base.value
            if isinstance(base, ast.Name) and base.id in bound:
                for start in sorted(bound[base.id]):
                    walk_chain(start, attrs)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            receiver: ast.expr = node.args[0]
            attrs = [node.args[1].value]
            while isinstance(receiver, ast.Attribute):
                attrs.insert(0, receiver.attr)
                receiver = receiver.value
            if isinstance(receiver, ast.Name) and receiver.id in bound:
                for start in sorted(bound[receiver.id]):
                    walk_chain(start, attrs)
    return hits


def private_shared_uses(source: str, *, package: str | None = None) -> list[str]:
    """``private_hits`` as readable strings, in the order found."""
    return [hit.text for hit in private_hits(source, package=package)]


def package_sources():
    """``(module name, source)`` for every module of the package, at any depth, in path order."""
    for path in sorted(PACKAGE.rglob("*.py")):
        yield _module_name(path), path.read_text("utf-8")


def python_sources(folder: Path):
    for path in sorted(folder.rglob("*.py")):
        yield path, path.read_text("utf-8")
    for path in sorted(folder.rglob("*.ipynb")):
        for cell in json.loads(path.read_text("utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                yield path, "".join(cell["source"])
