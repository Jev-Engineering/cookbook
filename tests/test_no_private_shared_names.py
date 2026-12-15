"""#209: no recipe, and nothing the scaffolder emits, reaches into a private (underscore-prefixed)
name of the shared ``jev_cookbook`` package.

A leading underscore tells a reader the name is internal and may change without notice. Recipes
are what readers copy, so a recipe that imports ``jev_cookbook.live._dump`` teaches that reaching
into another module's privates is normal, and ties every recipe to a name the package is free to
change. The shared package exposes ``jev_cookbook.dump_responses`` instead. ``live._dump`` itself
stays only as a transitional alias for code outside ``recipes/``, to be removed once nothing
outside ``live.py``'s own tests imports it (see its comment in ``live.py``); this test is about
who may *use* a private name, not about whether it still exists.

The scan is syntactic on purpose and says so: it parses every ``.py`` under ``recipes/`` and each
notebook's code cells with ``ast`` and flags (a) any import whose dotted path has a private segment
(``jev_cookbook._canonical``, ``jev_cookbook.fixtures._scan``), (b) an imported underscore name
(``from jev_cookbook.live import _dump``), and (c) a private attribute reached through a local name
bound to the package or one of its modules or subpackages (``live._dump``). Dunders such as
``__version__`` are public. It follows a literal ``getattr(live, "_dump")``, not ``importlib``
strings or a computed name (``tests/private_names.py`` lists every limit). The scaffold
half scaffolds a real recipe and scans the result, so the scaffolder is checked on what it emits,
not on what its source text looks like.

#532 runs the same scanner over every module of the package itself, under the package policy:
underscore modules (``_canonical``) are shared private homes and may be imported, but a private
*member* of another module may not, except for the exact edges in ``PACKAGE_EXCEPTIONS``, each with
its reason. The scanner lives in ``tests/private_names.py``, a plain helper, so no test module loads
another test module by path.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

from .module_loader import load_module_at

REPO = Path(__file__).resolve().parent.parent
RECIPES = REPO / "recipes"

detector = load_module_at(Path(__file__).with_name("private_names.py"), "private_names_for_guard")
PACKAGE = detector.PACKAGE
SUBMODULES = detector.SUBMODULES
is_private = detector.is_private
private_shared_uses = detector.private_shared_uses
python_sources = detector.python_sources


@pytest.mark.parametrize(
    "source",
    [
        "from jev_cookbook.live import _dump",
        "import jev_cookbook\njev_cookbook.live._dump({})",
        "import jev_cookbook.live as live\nlive._dump({})",
        "from jev_cookbook import live as L\nL._dump({})",
        "from jev_cookbook import _canonical",
        "from jev_cookbook.vision import _MAX_IMAGE_BYTES",
        # private modules, by every spelling
        "from jev_cookbook._canonical import plain_json",
        "import jev_cookbook._canonical",
        "import jev_cookbook._canonical as c",
        "from jev_cookbook.fixtures._scan import scan_text",
        "import jev_cookbook.fixtures._schema as s",
        "from jev_cookbook import fixtures\nfixtures._scan",
    ],
)
def test_the_detector_flags_every_private_spelling(source):
    """Mutation proof: each way of reaching a private name or module is reported."""
    assert private_shared_uses(source), source


@pytest.mark.parametrize(
    "source",
    [
        "from jev_cookbook import dump_responses, get_backend",
        "from jev_cookbook.fixtures import load_inputs, responses_path",
        "import jev_cookbook\nprint(jev_cookbook.__version__)",
        "from jev_cookbook import __version__",
        "x._private; self._dump; from pathlib import _x",
        "import os._exit_hooks_are_not_ours",
    ],
)
def test_the_detector_does_not_flag_public_or_foreign_names(source):
    """Dunders are public, and a private name from another package is not this guard's concern."""
    assert private_shared_uses(source) == [], source


def test_submodules_include_the_fixtures_package_and_the_flat_modules():
    assert {"live", "vision", "fixtures", "_canonical"} <= SUBMODULES


def test_no_published_recipe_or_the_template_uses_a_private_shared_name():
    offenders = {}
    for path, source in python_sources(RECIPES):
        hits = private_shared_uses(source)
        if hits:
            offenders[path.relative_to(REPO).as_posix()] = hits
    assert not offenders, offenders


@pytest.mark.parametrize("mode", ["replay", "scripted"])
def test_the_scaffolder_emits_no_private_shared_name(tmp_path, mode):
    spec = importlib.util.spec_from_file_location(
        "new_recipe_private_names", REPO / "tools" / "new_recipe.py"
    )
    new_recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(new_recipe)
    catalog = tmp_path / "recipes.json"
    shutil.copy(REPO / "catalog" / "recipes.json", catalog)
    out = tmp_path / "recipes"
    argv = ["4", "--catalog", str(catalog), "--recipes-dir", str(out)]
    if mode == "scripted":
        argv += ["--mode", "scripted"]
    assert new_recipe.main(argv) == 0
    emitted = list(python_sources(out))
    assert any(p.name == "notebook.ipynb" for p, _ in emitted)
    assert any(p.name == "test_build_fixtures.py" for p, _ in emitted) == (mode == "replay")
    for path, source in emitted:
        assert private_shared_uses(source) == [], path


# ------------------------------------------------------------------ #532: every package module

# The cross-module private edges that remain, each with its reason. The test below fails on an edge
# missing from this list (a new private import), on an entry no module uses any more (stale), and
# on an entry without a reason, so the list is always exactly the current set.
PACKAGE_EXCEPTIONS = {
    ("jev_cookbook.live", "jev_cookbook.backends", "_check_request"): (
        "The live backend validates a request with exactly the replay backend's check, so the two "
        "backends refuse the same states and questions with the same errors."
    ),
    ("jev_cookbook.live", "jev_cookbook.backends", "_request_key"): (
        "A live call records its fixture under the replay key, so a recorded run replays; the key "
        "must be computed by the one function that replay looks it up with."
    ),
    ("jev_cookbook.live", "jev_cookbook.backends", "_check_result"): (
        "A live result is checked against its questions by the same rule a stored fixture is, so "
        "a recording cannot hold an answer replay would refuse."
    ),
    ("jev_cookbook.vision", "jev_cookbook.backends", "_check_request"): (
        "Vision's request summaries take the request exactly as a backend would check it, so a "
        "count or a text it reports matches what the backend sends."
    ),
}


def package_edges() -> set[tuple[str, str, str]]:
    return {
        (module, hit.target, hit.member)
        for module, source in detector.package_sources()
        for hit in detector.private_hits(source, package=detector.package_of(module))
    }


def exception_errors(edges, exceptions) -> dict[str, set]:
    errors = {
        "new private edge, fix it or list it with a reason": edges - exceptions.keys(),
        "stale exception, delete it": exceptions.keys() - edges,
        "exception without a reason": {
            edge for edge, why in exceptions.items() if not (isinstance(why, str) and why.strip())
        },
    }
    return {kind: found for kind, found in errors.items() if found}


def test_every_package_module_is_scanned():
    modules = {module for module, _ in detector.package_sources()}
    assert {
        "jev_cookbook",
        "jev_cookbook._canonical",
        "jev_cookbook.evaluation",
        "jev_cookbook.frames",
        "jev_cookbook.live",
        "jev_cookbook.vision",
        "jev_cookbook.fixtures",
        "jev_cookbook.fixtures._scan",
        "jev_cookbook.fixtures.__main__",
    } <= modules
    assert len(modules) == len(list(PACKAGE.rglob("*.py")))


def test_no_package_module_reaches_a_private_name_of_another_except_the_listed_ones():
    errors = exception_errors(package_edges(), PACKAGE_EXCEPTIONS)
    assert not errors, errors


def test_the_package_guard_reports_a_planted_edge_and_a_stale_exception():
    # mutation proof for the test above: the comparison cannot pass vacuously
    edges = package_edges()
    planted = edges | {("jev_cookbook.evaluation", "jev_cookbook.frames", "_ordered")}
    assert set(exception_errors(planted, PACKAGE_EXCEPTIONS)) == {
        "new private edge, fix it or list it with a reason"
    }
    stale = dict(PACKAGE_EXCEPTIONS)
    stale[("jev_cookbook.vision", "jev_cookbook.backends", "_string_values")] = "moved"
    assert set(exception_errors(edges, stale)) == {"stale exception, delete it"}
    unreasoned = dict.fromkeys(PACKAGE_EXCEPTIONS, " ")
    assert set(exception_errors(edges, unreasoned)) == {"exception without a reason"}


@pytest.mark.parametrize(
    "source",
    [
        "from .frames import _ordered",
        "from .frames import _ordered as ordered",
        "from jev_cookbook.frames import _ordered",
        "from . import frames\nframes._ordered([1])",
        "from . import frames as F\nF._ordered([1])",
        "from jev_cookbook import frames as F\nF._ordered([1])",
        "import jev_cookbook.frames as F\nF._ordered([1])",
        "import jev_cookbook.frames\njev_cookbook.frames._ordered([1])",
        "import jev_cookbook as J\nJ.frames._ordered([1])",
        'from . import frames\ngetattr(frames, "_ordered")',
    ],
)
def test_every_spelling_of_one_package_edge_reports_the_same_target(source):
    hits = detector.private_hits(source, package="jev_cookbook")
    assert {(hit.target, hit.member) for hit in hits} == {("jev_cookbook.frames", "_ordered")}


@pytest.mark.parametrize(
    "source",
    [
        "from ._canonical import plain_json",
        "from . import _canonical\n_canonical.plain_json(1)",
        "from .fixtures import _scan",
        "import jev_cookbook._canonical",
        "from .frames import TIME_EPSILON",
        "from . import frames\nframes.frame_at",
        "import jev_cookbook\njev_cookbook.__version__",
        "from pathlib import _x",
        "import os\nos._exit",
    ],
)
def test_the_package_policy_allows_underscore_modules_and_public_names(source):
    assert detector.private_hits(source, package="jev_cookbook") == []


@pytest.mark.parametrize(
    ("source", "package", "expected"),
    [
        # a private member of an underscore module is still private
        ("from ._canonical import _plain", "jev_cookbook", ("jev_cookbook._canonical", "_plain")),
        (
            "from . import _canonical\n_canonical._plain(1)",
            "jev_cookbook",
            ("jev_cookbook._canonical", "_plain"),
        ),
        # a private attribute after a public, non-module part
        (
            "from . import frames\nframes.frame_at._x",
            "jev_cookbook",
            ("jev_cookbook.frames", "frame_at._x"),
        ),
        # a reused alias keeps every module it was bound to
        (
            "from . import frames as m\nfrom . import vision as m\nm._ordered",
            "jev_cookbook",
            ("jev_cookbook.frames", "_ordered"),
        ),
        # relative imports resolve against the importer's own package
        (
            "from .. import frames\nframes._ordered",
            "jev_cookbook.fixtures",
            ("jev_cookbook.frames", "_ordered"),
        ),
        ("from ._scan import _x", "jev_cookbook.fixtures", ("jev_cookbook.fixtures._scan", "_x")),
    ],
)
def test_the_package_policy_reports_private_members(source, package, expected):
    hits = detector.private_hits(source, package=package)
    assert expected in {(hit.target, hit.member) for hit in hits}


def test_a_relative_import_above_the_package_root_fails_loudly():
    with pytest.raises(ValueError, match="beyond the top"):
        detector.private_hits("from .. import x", package="jev_cookbook")


def test_package_of_is_the_package_itself_for_an_init_and_the_parent_otherwise():
    assert detector.package_of("jev_cookbook") == "jev_cookbook"
    assert detector.package_of("jev_cookbook.frames") == "jev_cookbook"
    assert detector.package_of("jev_cookbook.fixtures") == "jev_cookbook.fixtures"
    assert detector.package_of("jev_cookbook.fixtures._scan") == "jev_cookbook.fixtures"
