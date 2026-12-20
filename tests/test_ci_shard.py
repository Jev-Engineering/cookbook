"""The CI test shards (#816): the partition plugin in tools/pytest_plugins and the ci.yml wiring.

The plugin is checked three ways: its pure functions, its hooks with a stand-in config, and real
runs of the active interpreter's ``pytest`` launcher on a tiny project (serial, and with
pytest-xdist when it is installed). Those runs also show that the controller, the workers and a
test's own subprocess cannot import the project root or ``tools``. The workflow cannot run
locally, so its text is pinned the way tests/test_notebook_ci_workflows.py pins the others, and the
aggregate job's script is run with each possible shard result.
"""

from __future__ import annotations

import builtins
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace

import pytest

from .module_loader import load_module_at

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"
PLUGIN_DIR = TOOLS / "pytest_plugins"
PLUGIN_FILE = PLUGIN_DIR / "cookbook_ci_shard.py"
CI = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
DEVELOPMENT = (REPO / "docs" / "development.md").read_text(encoding="utf-8")
ci_shard = load_module_at(PLUGIN_FILE, "ci_shard_for_tests")

IDS = [
    f"tests/test_m{module}.py::test_t{test}[{param}]"
    for module in range(20)
    for test in range(5)
    for param in range(6)
]


def stand_ins(ids):
    return [SimpleNamespace(nodeid=nodeid) for nodeid in ids]


def nodeids(items):
    return [item.nodeid for item in items]


# -- the partition ----------------------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 3, 4, 7, 64])
def test_the_partition_is_exhaustive_disjoint_and_deterministic(count):
    items = stand_ins(IDS)
    owned = []
    for index in range(1, count + 1):
        kept, dropped = ci_shard.partition(items, index, count)
        assert sorted(nodeids(kept) + nodeids(dropped)) == sorted(IDS)
        assert nodeids(kept) == [n for n in IDS if ci_shard.shard_of(n, count) == index]
        assert ci_shard.partition(items, index, count) == (kept, dropped)
        # the shard does not depend on the order the tests were collected in
        shuffled, _ = ci_shard.partition(list(reversed(items)), index, count)
        assert sorted(nodeids(shuffled)) == sorted(nodeids(kept))
        owned += nodeids(kept)
    assert sorted(owned) == sorted(IDS)  # every test in exactly one shard


def test_a_test_belongs_to_the_same_shard_whatever_else_is_selected():
    few = IDS[::7]
    for index in (1, 2, 3, 4):
        kept, _ = ci_shard.partition(stand_ins(few), index, 4)
        assert nodeids(kept) == [n for n in few if ci_shard.shard_of(n, 4) == index]
    assert {ci_shard.shard_of(n, 4) for n in IDS} == {1, 2, 3, 4}


def test_four_shards_of_the_sample_are_all_in_use_and_roughly_even():
    sizes = [len(ci_shard.partition(stand_ins(IDS), i, 4)[0]) for i in (1, 2, 3, 4)]
    assert sum(sizes) == len(IDS)
    assert min(sizes) > 100 and max(sizes) < 200, sizes  # 600 tests: 150 each if perfectly even


def test_three_shards_of_the_sample_are_all_in_use_and_roughly_even():
    sizes = [len(ci_shard.partition(stand_ins(IDS), i, 3)[0]) for i in (1, 2, 3)]
    assert sum(sizes) == len(IDS)
    assert {ci_shard.shard_of(n, 3) for n in IDS} == {1, 2, 3}
    assert min(sizes) > 140 and max(sizes) < 260, sizes  # 600 tests: 200 each if perfectly even
    few = IDS[::7]
    for index in (1, 2, 3):
        kept, _ = ci_shard.partition(stand_ins(few), index, 3)
        assert nodeids(kept) == [n for n in few if ci_shard.shard_of(n, 3) == index]


TOP = (1 << 64) - 1  # the largest unsigned 64-bit value


def first_eight_bytes(nodeid):
    """The unsigned integer the shard is chosen from, worked out here without the plugin."""
    return int.from_bytes(hashlib.sha256(nodeid.encode("utf-8")).digest()[:8], "big")


def test_the_value_mapping_has_the_right_ends_for_every_count():
    for count in range(1, 65):
        assert ci_shard.shard_of_value(0, count) == 1, count
        assert ci_shard.shard_of_value(TOP, count) == count, count
    assert ci_shard.shard_of_value(TOP, 1) == 1
    assert ci_shard.shard_of_value(0, 1) == 1


def test_the_value_mapping_changes_shard_exactly_at_each_equal_width_boundary():
    for count in range(1, 65):
        for shard in range(1, count):
            # the smallest value that reaches shard + 1 is ceil(shard * 2**64 / count)
            first = -(-(shard << 64) // count)
            assert ci_shard.shard_of_value(first - 1, count) == shard, (count, shard)
            assert ci_shard.shard_of_value(first, count) == shard + 1, (count, shard)


def test_two_shards_are_the_two_halves_of_the_value_range():
    half = 1 << 63
    assert ci_shard.shard_of_value(half - 1, 2) == 1
    assert ci_shard.shard_of_value(half, 2) == 2
    assert ci_shard.shard_of_value(TOP, 2) == 2
    # a remainder would send neighbouring values to different shards, a range does not
    assert ci_shard.shard_of_value(2, 2) == ci_shard.shard_of_value(3, 2) == 1


def test_the_value_mapping_is_integer_only_and_never_leaves_one_to_count():
    for count in (1, 2, 3, 4, 7, 63, 64):
        for value in (0, 1, TOP // 3, TOP // 2, TOP - 1, TOP):
            shard = ci_shard.shard_of_value(value, count)
            assert type(shard) is int and 1 <= shard <= count, (value, count)


def test_a_node_id_maps_through_the_first_eight_bytes_of_its_sha256_by_range():
    for nodeid in IDS[::11]:
        value = first_eight_bytes(nodeid)
        assert 0 <= value < 1 << 64
        for count in (1, 2, 3, 4, 7, 64):
            assert ci_shard.shard_of(nodeid, count) == 1 + value * count // (1 << 64), nodeid
    # the mapping is the range one, so it is not the remainder of the same integer
    assert any(ci_shard.shard_of(n, 2) != first_eight_bytes(n) % 2 + 1 for n in IDS)
    assert any(ci_shard.shard_of(n, 3) != first_eight_bytes(n) % 3 + 1 for n in IDS)


def test_two_shards_of_the_sample_are_both_in_use_and_roughly_even():
    first, second = (ci_shard.partition(stand_ins(IDS), i, 2)[0] for i in (1, 2))
    assert len(first) + len(second) == len(IDS)
    assert {ci_shard.shard_of(n, 2) for n in IDS} == {1, 2}
    assert min(len(first), len(second)) > 230, (len(first), len(second))  # 300 each if even
    assert max(len(first), len(second)) < 370, (len(first), len(second))
    assert not set(nodeids(first)) & set(nodeids(second))
    assert sorted(nodeids(first) + nodeids(second)) == sorted(IDS)  # disjoint and complete
    # a test keeps its shard whatever else is selected, in any order
    few = IDS[::7]
    for index in (1, 2):
        kept, _ = ci_shard.partition(stand_ins(reversed(few)), index, 2)
        assert sorted(nodeids(kept)) == sorted(n for n in few if ci_shard.shard_of(n, 2) == index)


@pytest.mark.parametrize(
    "index, count, expected",
    [
        ("1", "2", (1, 2)),
        ("2", "2", (2, 2)),
        ("1", "4", (1, 4)),
        ("4", "4", (4, 4)),
        ("1", "3", (1, 3)),
        ("3", "3", (3, 3)),
        ("1", "1", (1, 1)),
        ("64", "64", (64, 64)),
    ],
)
def test_valid_shard_options_are_parsed(index, count, expected):
    assert ci_shard.parse_shard(index, count) == expected


@pytest.mark.parametrize(
    "index, count",
    [
        (None, None),
        (None, "4"),
        ("1", None),
        ("", "4"),
        ("1", ""),
        ("0", "4"),
        ("1", "0"),
        ("5", "4"),
        ("4", "3"),
        ("1", "65"),
        ("-1", "4"),
        ("+1", "4"),
        ("01", "4"),
        (" 1", "4"),
        ("1 ", "4"),
        ("1\n", "4"),
        ("1.0", "4"),
        ("one", "4"),
        ("\uff11", "4"),  # a full-width digit one is not an ASCII digit
        ("1", "9" * 5000),
        (1, 4),
    ],
)
def test_invalid_shard_options_are_refused(index, count):
    with pytest.raises(ValueError):
        ci_shard.parse_shard(index, count)


# -- the hooks, with a stand-in config ---------------------------------------------------------


def stand_in_config(index, count, deselected):
    options = {"ci_shard_index": index, "ci_shard_count": count}
    hook = SimpleNamespace(pytest_deselected=lambda items: deselected.append(list(items)))
    return SimpleNamespace(getoption=options.__getitem__, hook=hook)


def test_the_hook_keeps_one_shard_in_place_and_reports_the_rest_as_deselected():
    deselected = []
    items = stand_ins(IDS)
    ci_shard.pytest_collection_modifyitems(stand_in_config("2", "4", deselected), items)
    kept, dropped = ci_shard.partition(stand_ins(IDS), 2, 4)
    assert nodeids(items) == nodeids(kept)
    assert [nodeids(group) for group in deselected] == [nodeids(dropped)]


def test_the_hook_keeps_one_of_three_shards_and_reports_the_other_two_as_deselected():
    deselected = []
    items = stand_ins(IDS)
    ci_shard.pytest_collection_modifyitems(stand_in_config("3", "3", deselected), items)
    kept, dropped = ci_shard.partition(stand_ins(IDS), 3, 3)
    assert nodeids(items) == nodeids(kept)
    assert [nodeids(group) for group in deselected] == [nodeids(dropped)]


@pytest.mark.parametrize("index", ["1", "2"])
def test_the_hook_keeps_one_of_two_shards_and_reports_the_other_as_deselected(index):
    deselected = []
    items = stand_ins(IDS)
    ci_shard.pytest_collection_modifyitems(stand_in_config(index, "2", deselected), items)
    kept, dropped = ci_shard.partition(stand_ins(IDS), int(index), 2)
    assert nodeids(items) == nodeids(kept)
    assert [nodeids(group) for group in deselected] == [nodeids(dropped)]
    assert sorted(nodeids(items) + nodeids(dropped)) == sorted(IDS)


def test_one_shard_of_one_keeps_everything_and_deselects_nothing():
    deselected = []
    items = stand_ins(IDS)
    ci_shard.pytest_collection_modifyitems(stand_in_config("1", "1", deselected), items)
    assert nodeids(items) == IDS
    assert deselected == []


def test_no_selected_tests_and_an_empty_shard_are_usage_errors():
    deselected = []
    with pytest.raises(pytest.UsageError, match="no tests were selected"):
        ci_shard.pytest_collection_modifyitems(stand_in_config("1", "4", deselected), [])
    items = stand_ins(IDS[:1])
    other = "2" if ci_shard.shard_of(IDS[0], 2) == 1 else "1"
    with pytest.raises(pytest.UsageError, match="selected no tests"):
        ci_shard.pytest_collection_modifyitems(stand_in_config(other, "2", deselected), items)
    assert nodeids(items) == IDS[:1] and deselected == []


@pytest.mark.parametrize("index, count", [(None, None), ("1", None), ("0", "4"), ("5", "4")])
def test_configuring_the_plugin_with_a_bad_configuration_is_a_usage_error(index, count):
    with pytest.raises(pytest.UsageError, match="ci_shard"):
        ci_shard.pytest_configure(stand_in_config(index, count, []))
    with pytest.raises(pytest.UsageError, match="ci_shard"):
        ci_shard.pytest_collection_modifyitems(stand_in_config(index, count, []), stand_ins(IDS))


# -- real pytest runs on a tiny project --------------------------------------------------------

# The project mirrors the repository's layout. Its root holds a canary module and its `tools`
# directory holds another, next to the one directory the plugin is loaded from. The canary names are
# unique, so no installed package can share them. The conftest records, for the controller and for
# each pytest-xdist worker, whether the resolved project root and its `tools` directory are on
# sys.path, whether a canary imports, where the plugin was loaded from and what was inherited. A
# test also starts a child interpreter and records the same for it. Nothing here depends on whether
# some other package named `tools` happens to be installed.
ROOT_CANARY = "cookbook_816_root_canary_a4c1e7"
TOOLS_CANARY = "cookbook_816_tools_canary_a4c1e7"
CONFTEST = '''\
import contextlib
import io
import os
import subprocess
import sys

import pytest

PROBE = """
import importlib.util, json, os, sys


def resolved(path):
    return os.path.normcase(os.path.realpath(path or os.getcwd()))


def importable(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


root = resolved(os.environ["PROBE_ROOT"])
paths = [resolved(entry) for entry in sys.path]
origin = getattr(sys.modules.get("cookbook_ci_shard"), "__file__", None)
print(json.dumps({
    "root_on_path": root in paths,
    "tools_on_path": resolved(os.path.join(root, "tools")) in paths,
    "plugin_dir_on_path": resolved(os.path.join(root, "tools", "pytest_plugins")) in paths,
    "canaries": [n for n in ("@ROOT@", "@TOOLS@") if importable(n)],
    "plugin_origin": resolved(origin) if origin else None,
    "pythonpath": os.environ.get("PYTHONPATH"),
    "executable": sys.executable,
}))
"""


def write(role, text):
    with open(os.environ["PROBE_LOG"], "a", encoding="utf-8") as log:
        log.write(role + "\\t" + text + "\\n")


def pytest_configure(config):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(PROBE, {})
    write("worker" if hasattr(config, "workerinput") else "controller", out.getvalue().strip())


@pytest.fixture
def child():
    # -I leaves out the working directory and PYTHON* variables, so only a real change to what the
    # child can import, and the PYTHONPATH it inherited, show up in what it prints.
    done = subprocess.run([sys.executable, "-I", "-c", PROBE], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    write("child", done.stdout.strip())
'''
PROJECT = """\
import os

import pytest


def record(request):
    with open(os.environ["SHARD_LOG"], "a", encoding="utf-8") as log:
        log.write(request.node.nodeid + "\\n")


@pytest.mark.parametrize("n", range(30))
def test_case(n, request):
    record(request)


def test_other(request):
    record(request)


def test_child(request, child):
    record(request)
"""
CASES = {f"test_project.py::test_case[{n}]" for n in range(30)}
CHILD_TEST = "test_project.py::test_child"
EVERYTHING = CASES | {"test_project.py::test_other", CHILD_TEST}
XDIST = ("-n", "2", "--dist=worksteal")
WORKERS = 2


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "a project"  # a space, as in a checkout path that is not tidy
    (root / "tools" / "pytest_plugins").mkdir(parents=True)
    root = root.resolve()  # the explicit reference every process compares against
    shutil.copy2(PLUGIN_FILE, root / "tools" / "pytest_plugins" / PLUGIN_FILE.name)
    (root / "tools" / f"{TOOLS_CANARY}.py").write_text("", encoding="utf-8")
    (root / f"{ROOT_CANARY}.py").write_text("", encoding="utf-8")
    (root / "pytest.ini").write_text("[pytest]\naddopts = --import-mode=importlib\n", "utf-8")
    conftest = CONFTEST.replace("@ROOT@", ROOT_CANARY).replace("@TOOLS@", TOOLS_CANARY)
    (root / "conftest.py").write_text(conftest, encoding="utf-8")
    (root / "test_project.py").write_text(PROJECT, encoding="utf-8")
    return root


def launcher():
    """The `pytest` console script that belongs to the running interpreter, never one on PATH."""
    # An explicit file, since an older Windows shutil.which can prepend the working directory.
    path = Path(sysconfig.get_path("scripts")) / ("pytest.exe" if os.name == "nt" else "pytest")
    assert path.is_file(), f"the active interpreter has no pytest launcher at {path}"
    return str(path)


def clean_environment(**extra):
    """The environment without PYTEST_* and PYTHONPATH, so nothing injects a plugin or a path."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHONPATH"))}
    return {**env, **extra}


def run(project, name, *args):
    """Run pytest on the project; return the process and the node ids the tests recorded."""
    log = project / f"{name}.log"
    env = clean_environment(
        SHARD_LOG=str(log), PROBE_LOG=str(project / f"{name}.probe"), PROBE_ROOT=str(project)
    )
    command = [launcher(), "-p", "no:cacheprovider", "-q", *args]
    done = subprocess.run(
        command, cwd=project, env=env, capture_output=True, text=True, timeout=300
    )
    ran = log.read_text(encoding="utf-8").split() if log.exists() else []
    return done, ran


PLUGIN = "cookbook_ci_shard"  # the module the workflow and the guide load the plugin by
PLUGIN_PATH = "tools/pytest_plugins"  # the one directory they add to the import path
LOAD = ["-o", f"pythonpath={PLUGIN_PATH}", "-p", PLUGIN]


def shard_args(index, count):
    return [*LOAD, f"--ci-shard-index={index}", f"--ci-shard-count={count}"]


def output(done):
    return done.stdout + done.stderr


def check_isolation(project, name, ran, plugin_loaded, workers):
    """The controller, the workers and the test's child saw no canary and no PYTHONPATH."""
    records = [
        (role, json.loads(text))
        for role, text in (
            line.split("\t", 1)
            for line in (project / f"{name}.probe").read_text(encoding="utf-8").splitlines()
        )
    ]
    roles = [role for role, _ in records]
    assert roles.count("controller") == 1, (name, roles)
    assert roles.count("worker") == workers, (name, roles)
    assert roles.count("child") == (CHILD_TEST in ran), (name, roles)
    copy = project / "tools" / "pytest_plugins" / PLUGIN_FILE.name
    plugin = os.path.normcase(os.path.realpath(copy))
    for role, seen in records:
        # Only the plugin's directory is on the path of pytest itself, and only when it is loaded.
        # Neither the project root nor `tools` is, no canary imports, and a child interpreter has
        # nothing added. The plugin that loads is this project's own copy, from exactly that path.
        loaded = plugin_loaded and role != "child"
        assert seen["root_on_path"] is False, (name, role, seen)
        assert seen["tools_on_path"] is False, (name, role, seen)
        assert seen["canaries"] == [], (name, role, seen)
        assert seen["plugin_dir_on_path"] is loaded, (name, role, seen)
        assert seen["plugin_origin"] == (plugin if loaded else None), (name, role, seen)
        assert seen["pythonpath"] is None, (name, role, seen)
        # the launcher belongs to the interpreter running this test, not another installation
        assert os.path.samefile(seen["executable"], sys.executable), (name, role, seen)


@pytest.mark.parametrize("count", [2, 3], ids=["two-way", "three-way"])
@pytest.mark.parametrize("extra", [(), XDIST], ids=["serial", "xdist"])
def test_real_runs_cover_every_test_exactly_once(project, extra, count):
    if extra:
        pytest.importorskip("xdist")
    workers = WORKERS if extra else 0
    done, plain = run(project, "plain", *extra)
    assert done.returncode == 0, output(done)
    assert sorted(plain) == sorted(EVERYTHING)  # no plugin: nothing is removed
    check_isolation(project, "plain", plain, False, workers)
    owned = []
    for index in range(1, count + 1):
        done, ran = run(project, f"shard{index}", *shard_args(index, count), *extra)
        assert done.returncode == 0, output(done)
        assert ran, index
        check_isolation(project, f"shard{index}", ran, True, workers)
        # the same answer in another process (a different PYTHONHASHSEED) and on every worker
        assert all(ci_shard.shard_of(n, count) == index for n in ran), index
        assert len(ran) == len(set(ran)), index  # no test ran twice in one shard
        owned += ran
    assert sorted(owned) == sorted(EVERYTHING)  # disjoint and complete


def test_sharding_is_applied_after_pytest_has_selected(project):
    owned = []
    for index in (1, 2):
        done, ran = run(project, f"k{index}", "-k", "test_case", *shard_args(index, 2))
        assert done.returncode == 0, output(done)
        assert "deselected" in done.stdout
        owned += ran
    assert sorted(owned) == sorted(CASES)  # test_other was never selected, so no shard has it


def test_the_options_exist_only_when_the_plugin_is_loaded(project):
    done, ran = run(project, "plain", "--ci-shard-index=1")
    assert done.returncode != 0 and ran == []
    assert "ci-shard-index" in output(done)


def test_the_plugin_directory_holds_only_the_plugin_and_nothing_else_importable():
    names = sorted(path.name for path in PLUGIN_DIR.iterdir() if path.name != "__pycache__")
    assert names == [PLUGIN_FILE.name]  # no __init__.py, no second module, no data to import
    assert PLUGIN_FILE.stem == PLUGIN
    assert not (TOOLS / "__init__.py").exists()
    assert not (TOOLS / "ci_shard.py").exists()  # the plugin was moved, not copied


def test_the_plugin_loads_from_its_directory_and_prints_its_help_without_pythonpath():
    env = clean_environment()
    assert "PYTHONPATH" not in env
    # The plugin fails closed without its parameters, even for --help, so supply valid ones.
    command = [launcher(), "-p", "no:cacheprovider", *shard_args(1, 2), "--help"]
    done = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, output(done)
    assert "--ci-shard-index" in done.stdout and "--ci-shard-count" in done.stdout
    assert f"CI sharding (loaded only with -p {PLUGIN})" in done.stdout


def test_a_missing_invalid_or_empty_configuration_fails_the_run(project):
    used = {ci_shard.shard_of(n, 64) for n in EVERYTHING}
    empty = next(i for i in range(1, 65) if i not in used)
    cases = {
        "no_options": LOAD,
        "no_count": [*LOAD, "--ci-shard-index=1"],
        "index_zero": shard_args(0, 4),
        "index_above_count": shard_args(5, 4),
        "not_a_number": shard_args("a", 4),
        "empty_shard": shard_args(empty, 64),
        "nothing_selected": [*shard_args(1, 2), "-k", "no_such_test"],
    }
    for label, args in cases.items():
        done, ran = run(project, label, *args)
        assert done.returncode == 4, (label, output(done))
        assert ran == [], label
        assert "ci_shard" in output(done), label


# -- the workflow ------------------------------------------------------------------------------


def code(text):
    """The file without comment lines, so a comment cannot satisfy or break a check."""
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def jobs(text=CI):
    body = code(text).split("\njobs:\n", 1)[1]
    found = re.findall(r"^  ([\w-]+):\n(.*?)(?=^  [\w-]+:\n|\Z)", body, re.DOTALL | re.MULTILINE)
    return dict(found)


def matrix_list(block, key):
    found = re.search(rf"^        {re.escape(key)}: (\[[^\]\n]*\])$", block, re.MULTILINE)
    assert found, key
    return json.loads(found.group(1))


def check_names(block):
    """The check names a job's ``name`` template makes, one per matrix combination."""
    template = re.search(r"^    name: (.*)$", block, re.MULTILINE).group(1)
    names = []
    for version in matrix_list(block, "python-version"):
        name = template.replace("${{ matrix.python-version }}", version)
        if "${{ matrix.shard }}" not in name:
            names.append(name)
            continue
        for shard in matrix_list(block, "shard"):
            names.append(name.replace("${{ matrix.shard }}", str(shard)))
    return names


INSTALL = (
    "        run: pip install --no-compile pytest-xdist -e "
    "\".[dev,ml${{ matrix.python-version == '3.14' && ',live' || '' }}]\"\n"
)


def test_the_test_job_keeps_its_id_and_its_contract_and_runs_two_shards_per_python():
    assert list(jobs()) == ["lint", "catalog", "test", "tests-complete"]
    block = jobs()["test"]
    for line in (
        "    runs-on: ubuntu-latest\n",
        "    timeout-minutes: 80\n",
        "    strategy:\n      fail-fast: false\n      matrix:\n",
        "      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1\n",
        "      - uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v7.1.0\n",
        "          python-version: ${{ matrix.python-version }}\n          cache: pip\n",
        "          cache-dependency-path: pyproject.toml\n",
        INSTALL,
    ):
        assert line in block, line
    assert block.count("persist-credentials: false") == 1
    assert matrix_list(block, "python-version") == ["3.10", "3.14"]
    assert matrix_list(block, "shard") == [1, 2]
    for forbidden in ("exclude", "include", "if:", "paths", "continue-on-error", "secrets."):
        assert forbidden not in block, forbidden
    assert "    name: Tests shard ${{ matrix.shard }} (py${{ matrix.python-version }})\n" in block


def test_the_job_has_one_install_step_and_no_separate_or_extra_install():
    block = jobs()["test"]
    assert block.count("pip") == 2  # the cache setting and the one install command
    assert block.count("run: pip install") == 1
    assert block.count("      - name: Install\n" + INSTALL) == 1
    assert block.count("pytest-xdist") == 1
    assert block.count("--no-compile") == 1
    assert block.count("-e ") == 1
    assert block.count("      - name:") == 3  # Install, the environment check and pytest only


PROBE_NAME = "Verify the interpreter, the encoder and the SDK"
PROBE_HEAD = (
    f"      - name: {PROBE_NAME}\n"
    "        env:\n          EXPECTED_PYTHON: ${{ matrix.python-version }}\n"
    "        shell: python\n        run: |\n"
)
SDK_MODULES = ("typesafe_sdk", "httpx2")


def probe_script():
    """The environment check's script as the python shell runs it (the step's ``run`` body)."""
    lines = jobs()["test"].splitlines()
    start = lines.index("        run: |")
    script = []
    for line in lines[start + 1 :]:
        if line.strip() and not line.startswith(" " * 10):
            break
        script.append(line[10:])
    return "\n".join(script) + "\n"


def test_the_steps_are_exactly_checkout_setup_install_the_environment_check_and_pytest_in_order():
    block = jobs()["test"]
    steps = re.findall(r"^      - (name|uses): (.*)$", block, re.MULTILINE)
    assert [kind for kind, _ in steps] == ["uses", "uses", "name", "name", "name"]
    assert [text for kind, text in steps if kind == "name"] == ["Install", PROBE_NAME, "pytest"]
    # directly after the one install, directly before the one pytest command
    assert "      - name: Install\n" + INSTALL + PROBE_HEAD in block
    assert block.index(PROBE_HEAD) < block.index("      - name: pytest\n")
    assert probe_script().splitlines()[0] == "import importlib.util"
    assert block.split(probe_script().splitlines()[-1], 1)[1].lstrip().startswith("- name: pytest")
    assert block.count("run: |") == 1 and block.count("shell:") == 1


def test_the_environment_check_stays_offline_and_never_imports_the_sdk():
    script = probe_script()
    assert "find_spec" in script
    assert not re.search(r"(?m)^\s*(import|from)\s+(typesafe_sdk|httpx2)\b", script)
    assert "__import__" not in script and "import_module" not in script
    for word in ("subprocess", "socket", "urllib", "requests", "os.system", "getenv", "TOKEN"):
        assert word not in script, word
    assert "secrets" not in jobs()["test"] and "github.token" not in CI
    assert script.count("os.environ") == 1  # the one variable the step's env block sets


SAMPLED_MODULES = ("importlib.util", "os", "sys", "jev_cookbook.synthetic_images", *SDK_MODULES)


def process_state():
    """What a leaked stand-in would change. Named modules are sampled, never all of sys.modules,
    since other threads may add modules while a test runs. The lookup function is read from the
    real ``importlib.util`` entry in ``sys.modules``, never through this module's own ``importlib``
    name, so a facade bound to that name cannot hide or fake the interpreter's real function."""
    return {
        "version": sys.version_info,
        "find_spec": sys.modules["importlib.util"].find_spec,
        "import": builtins.__import__,
        "environment": os.environ.get("EXPECTED_PYTHON"),
        "modules": {name: sys.modules.get(name) for name in SAMPLED_MODULES},
    }


def changes_since(before):
    """The names in ``process_state`` that differ from ``before``, by identity or value."""
    now = process_state()
    changed = [k for k in ("version", "find_spec", "import") if now[k] is not before[k]]
    if now["environment"] != before["environment"]:
        changed.append("environment")
    changed += [f"module {n}" for n, m in now["modules"].items() if m is not before["modules"][n]]
    return changed


def unsupported_matrix_version():
    """A version no supported run uses, different from the inherited EXPECTED_PYTHON by design."""
    inherited = os.environ.get("EXPECTED_PYTHON")
    for minor in (9, 8, 7):  # at most two are excluded below, so one always remains
        if f"3.{minor}" != inherited and (3, minor) != tuple(sys.version_info[:2]):
            return f"3.{minor}", (3, minor, 18)
    raise AssertionError("unreachable")


def run_probe(capsys, expected, actual, found, canonical, trace=None):
    """Run the workflow's environment check offline with everything it reads under control.

    The script runs under ``exec`` with its own builtins, whose ``__import__`` is a hook that
    answers exactly the script's four imports with stand-ins (``sys``, ``os``, ``importlib.util``
    and ``jev_cookbook.synthetic_images``) and refuses any other import. Nothing process-wide is
    patched, so ``sys``, ``os.environ``, ``importlib`` and ``sys.modules`` stay real, and the real
    interpreter keeps its own version.

    ``found`` maps each SDK module to True, False or an exception its lookup raises. ``canonical``
    is what ``bytes_are_canonical`` returns, an exception it raises, or ``MISSING`` for a module that
    cannot be imported. Returns the exit status, the printed text and the calls to the encoder. A
    ``trace`` list receives each import the script made and what the real process looked like at
    each lookup."""
    trace = [] if trace is None else trace
    calls = []

    def find_spec(name):
        state = found[name]
        # no real lookup of the SDK here: a loaded stub with __spec__ = None can raise ValueError
        trace.append({"lookup": name, "changed": changes_since(before)})
        if isinstance(state, Exception):
            raise state
        return object() if state else None

    def bytes_are_canonical():
        calls.append(1)
        if isinstance(canonical, Exception):
            raise canonical
        return canonical

    def stop(code=None):
        raise SystemExit(code)

    environ = {} if expected is None else {"EXPECTED_PYTHON": expected}
    stand_ins = {
        "importlib.util": SimpleNamespace(util=SimpleNamespace(find_spec=find_spec)),
        "os": SimpleNamespace(environ=environ),
        "sys": SimpleNamespace(version_info=actual, exit=stop),
        "jev_cookbook.synthetic_images": SimpleNamespace(bytes_are_canonical=bytes_are_canonical),
    }

    def hook(name, globals=None, locals=None, fromlist=(), level=0):
        trace.append({"import": name, "fromlist": tuple(fromlist or ())})
        if level == 0 and name in ("importlib.util", "os", "sys") and not fromlist:
            return stand_ins[name]
        if name == "jev_cookbook.synthetic_images" and tuple(fromlist or ()) == (
            "bytes_are_canonical",
        ):
            if canonical is MISSING:
                raise ModuleNotFoundError(f"No module named {name!r}")
            return stand_ins[name]
        raise ImportError(f"the environment check imported {name!r}, which has no stand-in")

    namespace = {"__name__": "probe", "__builtins__": {**vars(builtins), "__import__": hook}}
    program = compile(probe_script(), "<environment check>", "exec")
    status = 0
    before = process_state()  # the real identities and values, taken before the script runs
    try:
        exec(program, namespace)
    except SystemExit as exit_:
        status = exit_.code
    trace.append({"finished": True, "changed": changes_since(before)})
    return status, capsys.readouterr().out, calls


MISSING = object()
BOTH = dict.fromkeys(SDK_MODULES, True)
NEITHER = dict.fromkeys(SDK_MODULES, False)
ONLY_SDK = {"typesafe_sdk": True, "httpx2": False}
ONLY_HTTP = {"typesafe_sdk": False, "httpx2": True}
UNKNOWN = {"typesafe_sdk": ValueError("no spec"), "httpx2": False}
UNKNOWN_BESIDE_PRESENT = {"typesafe_sdk": True, "httpx2": ImportError("broken")}


@pytest.mark.parametrize(
    "expected, actual, found, canonical",
    [
        ("3.10", (3, 10, 19), NEITHER, True),
        ("3.14", (3, 14, 1), BOTH, False),  # the newest interpreter's encoder is not pinned
        ("3.14", (3, 14, 1), BOTH, True),
    ],
    ids=["floor", "newest-with-another-encoder", "newest-with-the-canonical-encoder"],
)
def test_the_environment_check_passes_a_matching_environment(
    capsys, expected, actual, found, canonical
):
    status, out, _ = run_probe(capsys, expected, actual, found, canonical)
    assert status == 0, out
    assert "FAIL" not in out
    assert out.rstrip().endswith("The environment matches the matrix")


def test_the_encoder_is_asked_about_on_the_floor_only(capsys):
    _, _, calls = run_probe(capsys, "3.14", (3, 14, 1), BOTH, False)
    assert calls == []
    _, _, calls = run_probe(capsys, "3.10", (3, 10, 19), NEITHER, True)
    assert calls == [1]


def test_the_environment_check_imports_only_what_it_has_stand_ins_for(capsys):
    trace = []
    run_probe(capsys, "3.10", (3, 10, 19), NEITHER, True, trace)
    imports = [(step["import"], step["fromlist"]) for step in trace if "import" in step]
    assert imports == [
        ("importlib.util", ()),
        ("os", ()),
        ("sys", ()),
        ("jev_cookbook.synthetic_images", ("bytes_are_canonical",)),
    ]
    trace.clear()
    run_probe(capsys, "3.14", (3, 14, 1), BOTH, False, trace)
    assert [step["import"] for step in trace if "import" in step] == ["importlib.util", "os", "sys"]


def test_the_stand_ins_never_leave_the_script_and_no_real_sdk_lookup_happens(capsys, monkeypatch):
    real_find_spec = importlib.util.find_spec
    looked_up = []

    def spy(name, *args, **kwargs):
        looked_up.append(name)
        return real_find_spec(name, *args, **kwargs)

    # A facade bound to this test module's own ``importlib`` name only. The real ``importlib`` and
    # ``importlib.util`` modules are never touched, so only a lookup made through this module's
    # name (by the helper) is seen, and ``process_state`` still samples the real function.
    facade = SimpleNamespace(util=SimpleNamespace(find_spec=spy))
    monkeypatch.setitem(globals(), "importlib", facade)
    before = process_state()
    assert before["find_spec"] is real_find_spec  # the real function, not the facade's spy
    assert importlib.util.find_spec is spy  # the facade is what this module's name resolves to
    version, actual = unsupported_matrix_version()
    assert version != os.environ.get("EXPECTED_PYTHON")  # so a leaked environ would show
    assert actual[:2] != tuple(sys.version_info[:2])  # and so would a leaked version
    trace = []
    status, out, _ = run_probe(capsys, version, actual, BOTH, True, trace)
    assert status == 1  # the script ran, and judged the stand-in version, not the real one
    assert f"Interpreter {actual[0]}.{actual[1]}.{actual[2]}, the matrix expects {version!r}" in out
    lookups = [step for step in trace if "lookup" in step]
    assert [step["lookup"] for step in lookups] == list(SDK_MODULES)
    # while the script ran and after it, the real version, lookup, import hook, environment and the
    # sampled module entries were the pre-call ones
    assert [step["changed"] for step in trace if "changed" in step] == [[]] * (len(lookups) + 1)
    assert looked_up == []  # the script's lookups went to the stand-in, never to the real one
    assert changes_since(before) == []


def test_the_isolation_check_notices_each_kind_of_leak():
    # Nothing process-wide is changed here. Each control is a synthetic earlier observation of the
    # process, an independent snapshot with one value different. The real, unchanged state is then
    # compared with it, so the check must name exactly that field as having changed.
    other_environment = f"{os.environ.get('EXPECTED_PYTHON', '')}-other"

    def with_modules(name):
        def change(previous):
            previous["modules"][name] = object()  # no real entry can be this very object

        return change

    def with_value(key, value):
        def change(previous):
            previous[key] = value

        return change

    controls = {
        "version": with_value("version", (3, 9, 18)),
        "find_spec": with_value("find_spec", lambda name: None),
        "import": with_value("import", lambda *args, **kwargs: None),
        "environment": with_value("environment", other_environment),
        "module typesafe_sdk": with_modules("typesafe_sdk"),
        "module httpx2": with_modules("httpx2"),
        "module jev_cookbook.synthetic_images": with_modules("jev_cookbook.synthetic_images"),
    }
    real = process_state()
    assert changes_since(real) == []  # the unchanged control
    for expected, change in controls.items():
        previous = process_state()  # a fresh snapshot, with its own copy of the module map
        assert previous["modules"] is not real["modules"] and previous["modules"] is not sys.modules
        change(previous)
        assert changes_since(previous) == [expected], expected
        assert changes_since(real) == [], expected  # the real process was never altered


FAILURES = [
    # the interpreter is not the matrix's
    ("3.10", (3, 14, 0), NEITHER, True, "the interpreter is 3.14 but the matrix expects '3.10'"),
    ("3.14", (3, 10, 19), BOTH, True, "the interpreter is 3.10 but the matrix expects '3.14'"),
    ("3.1", (3, 10, 0), NEITHER, True, "the interpreter is 3.10 but the matrix expects '3.1'"),
    ("3.10", (3, 9, 18), NEITHER, True, "the interpreter is 3.9 but the matrix expects '3.10'"),
    (None, (3, 10, 19), NEITHER, True, "the interpreter is 3.10 but the matrix expects ''"),
    ("", (3, 10, 19), NEITHER, True, "the interpreter is 3.10 but the matrix expects ''"),
    ("3.12", (3, 12, 0), NEITHER, True, "no environment check exists for the matrix version"),
    # the floor's encoder is not the canonical one
    ("3.10", (3, 10, 19), NEITHER, False, "bytes_are_canonical() is not True"),
    ("3.10", (3, 10, 19), NEITHER, None, "bytes_are_canonical() is not True"),
    ("3.10", (3, 10, 19), NEITHER, RuntimeError("boom"), "bytes_are_canonical could not run"),
    ("3.10", (3, 10, 19), NEITHER, MISSING, "bytes_are_canonical could not run"),
    # the floor has some of the SDK
    ("3.10", (3, 10, 19), BOTH, True, "the SDK must be absent on 3.10"),
    ("3.10", (3, 10, 19), ONLY_SDK, True, "the SDK must be absent on 3.10"),
    ("3.10", (3, 10, 19), ONLY_HTTP, True, "the SDK must be absent on 3.10"),
    ("3.10", (3, 10, 19), UNKNOWN, True, "the SDK must be absent on 3.10"),
    # the newest interpreter lacks some of the SDK
    ("3.14", (3, 14, 1), NEITHER, False, "the SDK must be found on 3.14"),
    ("3.14", (3, 14, 1), ONLY_SDK, False, "the SDK must be found on 3.14"),
    ("3.14", (3, 14, 1), ONLY_HTTP, True, "the SDK must be found on 3.14"),
    ("3.14", (3, 14, 1), UNKNOWN, True, "the SDK must be found on 3.14"),
    ("3.14", (3, 14, 1), UNKNOWN_BESIDE_PRESENT, True, "the SDK must be found on 3.14"),
]


@pytest.mark.parametrize("expected, actual, found, canonical, message", FAILURES)
def test_the_environment_check_fails_closed_and_says_why(
    capsys, expected, actual, found, canonical, message
):
    status, out, _ = run_probe(capsys, expected, actual, found, canonical)
    assert status == 1, out
    assert f"FAIL: {message}" in out
    assert "matches the matrix" not in out


def test_the_environment_check_reports_every_problem_it_finds(capsys):
    status, out, _ = run_probe(capsys, "3.10", (3, 14, 0), BOTH, False)
    assert status == 1
    assert out.count("FAIL: ") == 3, out
    assert "the interpreter is 3.14" in out
    assert "the SDK must be absent on 3.10" in out
    assert "bytes_are_canonical() is not True" in out
    assert "SDK modules found:" in out  # what the probe saw is printed for the log


SHARDS = [1, 2]  # the two shards of each interpreter, and the count in the command
PYTEST_STEP = (
    "      - name: pytest\n"
    "        run: pytest -n logical --maxprocesses=4 --dist=worksteal"
    f" -o pythonpath={PLUGIN_PATH} -p {PLUGIN}"
    f" --ci-shard-index=${{{{ matrix.shard }}}} --ci-shard-count={len(SHARDS)}\n"
)


def test_every_shard_runs_the_pytest_command_with_its_own_index_and_the_matrix_count():
    block = jobs()["test"]
    assert block.count("run: pytest") == 1  # the bare console launcher, once
    assert block.count("pytest -") == 1
    assert PYTEST_STEP in block
    assert block.rstrip("\n").endswith(PYTEST_STEP.rstrip("\n"))  # the last step of the job
    assert matrix_list(block, "shard") == SHARDS
    assert re.findall(r"--ci-shard-count=(\S+)", block) == ["2"]  # one count, the matrix's size
    assert block.count("ci-shard-count") == 1
    assert block.count("-n logical") == 1 and block.count("--maxprocesses=4") == 1
    assert block.count("--dist=worksteal") == 1
    for stale in ("-n auto", "-p ci_shard", "tools.ci_shard", "python -m pytest", "-m pytest"):
        assert stale not in block, stale


def test_the_pytest_step_exposes_only_the_plugin_directory_and_never_sets_pythonpath():
    # With no env block, nothing in this step can put the root or `tools` on the path of the test
    # processes or of their subprocesses. The one path option names the dedicated plugin directory.
    block = jobs()["test"]
    step = block.split("      - name: pytest\n", 1)[1]
    assert step.startswith("        run: pytest ")
    assert "env:" not in step and "PYTHONPATH" not in step
    assert re.findall(r"\bpythonpath=(\S+)", step) == [PLUGIN_PATH]
    assert re.findall(r"\bpythonpath\b", step) == ["pythonpath"]  # no second path option
    assert "PYTHONPATH" not in code(CI)
    assert "working-directory" not in code(CI)  # so the step runs from the repository root


def test_the_check_names_are_unique_and_the_old_names_come_from_the_aggregate():
    shards = check_names(jobs()["test"])
    aggregate = check_names(jobs()["tests-complete"])
    expected = [f"Tests shard {n} (py{v})" for v in ("3.10", "3.14") for n in SHARDS]
    assert shards == expected
    assert len(set(shards)) == 4
    assert aggregate == ["Tests (py3.10)", "Tests (py3.14)"]
    assert not set(shards) & set(aggregate)
    assert "    name: Tests (py${{ matrix.python-version }})\n" in CI


def test_the_aggregate_runs_always_needs_the_shards_and_has_nothing_to_bypass_with():
    block = jobs()["tests-complete"]
    assert "    needs: test\n" in block
    assert "    if: ${{ always() }}\n" in block
    assert "          RESULT: ${{ needs.test.result }}\n" in block
    assert "    strategy:\n      fail-fast: false\n      matrix:\n" in block
    assert matrix_list(block, "python-version") == matrix_list(jobs()["test"], "python-version")
    assert block.count("      - ") == 1  # one step; no checkout, no install, nothing to skip
    for forbidden in ("continue-on-error", "uses:", "exclude", "include", "paths"):
        assert forbidden not in block, forbidden
    assert code(CI).count("permissions:") == 1
    assert "permissions:\n  contents: read\n" in code(CI)


def aggregate_script():
    lines = jobs()["tests-complete"].splitlines()
    start = lines.index("        run: |")
    script = []
    for line in lines[start + 1 :]:
        if line.strip() and not line.startswith(" " * 10):
            break
        script.append(line[10:])
    return "\n".join(script) + "\n"


def test_the_aggregate_step_uses_the_python_shell():
    block = jobs()["tests-complete"]
    assert "        shell: python\n        run: |\n" in block
    assert block.count("shell:") == 1
    assert "bash" not in block


@pytest.mark.parametrize(
    "result, passes",
    [("success", True), ("failure", False), ("cancelled", False), ("skipped", False), ("", False)],
)
def test_the_aggregate_script_passes_only_when_the_shards_succeeded(result, passes, tmp_path):
    script = tmp_path / "aggregate.py"  # the python shell runs the step as a file
    script.write_text(aggregate_script(), encoding="utf-8")
    env = {**os.environ, "VERSION": "3.10", "RESULT": result}
    command = [sys.executable, str(script)]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert (done.returncode == 0) is passes, (result, done.stdout, done.stderr)
    assert f"Shards (py3.10): {result}" in done.stdout


SHARD_NAME_LINE = "    name: Tests shard ${{ matrix.shard }} (py${{ matrix.python-version }})\n"
PASS_ONLY_ON_SUCCESS = 'sys.exit(0 if result == "success" else 1)'


def wiring_problems(text):
    """What is wrong with the shard wiring of a ci.yml text, judged on the real job structure.

    The matrix, the one count in the command, the index, the job names and the aggregate's
    dependency on every shard must agree, so a shard cannot be left out, run twice or skipped, and
    the aggregate cannot pass without all of them."""
    try:
        found = jobs(text)
        block, aggregate = found["test"], found["tests-complete"]
        shards = matrix_list(block, "shard")
        versions = matrix_list(block, "python-version")
    except (IndexError, KeyError, AssertionError, AttributeError, ValueError):
        return ["the test job, the aggregate job or the matrix could not be read"]
    problems = []
    if shards != SHARDS:
        problems.append(f"the shard list is {shards}, not {SHARDS}")
    if re.findall(r"--ci-shard-count=(\S+)", block) != [str(len(shards))]:
        problems.append("the count in the command is not the size of the shard list")
    if PYTEST_STEP not in block:
        problems.append("the pytest command")
    if "-m pytest" in block:
        problems.append("the module launcher, which puts the working directory on sys.path")
    if re.findall(r"\bpythonpath=(\S+)", block) != [PLUGIN_PATH]:
        problems.append("the import path is not exactly the plugin directory")
    if "PYTHONPATH" in block:
        problems.append("PYTHONPATH in the shard job")
    if "--ci-shard-index=${{ matrix.shard }}" not in block:
        problems.append("the index is not the matrix shard")
    if versions != ["3.10", "3.14"]:
        problems.append("the interpreters")
    if SHARD_NAME_LINE not in block:
        problems.append("the shard name")
    for forbidden in ("exclude", "include", "if:", "paths", "continue-on-error"):
        if forbidden in block:
            problems.append(f"{forbidden} in the shard job")
    for needed in (
        "    name: Tests (py${{ matrix.python-version }})\n",
        "    needs: test\n",
        "    if: ${{ always() }}\n",
        "          RESULT: ${{ needs.test.result }}\n",
        PASS_ONLY_ON_SUCCESS,
    ):
        if needed not in aggregate:
            problems.append(f"the aggregate lacks {needed.strip()}")
    for forbidden in ("continue-on-error", "uses:", "exclude", "include", "paths"):
        if forbidden in aggregate:
            problems.append(f"{forbidden} in the aggregate")
    return problems


AFTER_RUNS_ON = "    runs-on: ubuntu-latest\n    # Room"
BEFORE_MATRIX = "      fail-fast: false\n      matrix:\n        # The package"
WIRING_MUTATIONS = {
    "silent omission of shard 2": ("shard: [1, 2]", "shard: [1]"),
    "an extra shard the count lacks": ("shard: [1, 2]", "shard: [1, 2, 3]"),
    "a shard the matrix lacks": ("--ci-shard-count=2", "--ci-shard-count=3"),
    "a count of one": ("--ci-shard-count=2", "--ci-shard-count=1"),
    "a fixed index": ("--ci-shard-index=${{ matrix.shard }}", "--ci-shard-index=1"),
    "a mismatched plugin": ("-p cookbook_ci_shard", "-p ci_shard"),
    "the module launcher": ("run: pytest -n logical", "run: python -m pytest -n logical"),
    "the root on the import path": ("-o pythonpath=tools/pytest_plugins", "-o pythonpath=."),
    "tools on the import path": ("-o pythonpath=tools/pytest_plugins", "-o pythonpath=tools"),
    "a second import path": (
        "-o pythonpath=tools/pytest_plugins",
        "-o pythonpath=tools/pytest_plugins -o pythonpath=tools",
    ),
    "the old module path": (
        "-o pythonpath=tools/pytest_plugins -p cookbook_ci_shard",
        "-p tools.ci_shard",
    ),
    "a PYTHONPATH variable": (
        "      - name: pytest\n",
        "      - name: pytest\n        env:\n          PYTHONPATH: tools\n",
    ),
    "uncapped workers": ("--maxprocesses=4 ", ""),
    "physical-core workers": ("-n logical", "-n auto"),
    "another distribution": ("--dist=worksteal", "--dist=load"),
    "a renamed shard": (
        "name: Tests shard ${{ matrix.shard }}",
        "name: Tests part ${{ matrix.shard }}",
    ),
    "a skipped job": (AFTER_RUNS_ON, "    if: false\n" + AFTER_RUNS_ON),
    "a tolerated failure": (
        BEFORE_MATRIX,
        BEFORE_MATRIX.replace("      matrix:", "      continue-on-error: true\n      matrix:"),
    ),
    "a lost interpreter": (
        'python-version: ["3.10", "3.14"]\n        # tools',
        'python-version: ["3.14"]\n        # tools',
    ),
    "an aggregate without the shards": ("    needs: test\n", "    needs: []\n"),
    "an aggregate that can be skipped": (
        "    if: ${{ always() }}\n",
        "    if: ${{ success() }}\n",
    ),
    "an aggregate that reads another result": ("needs.test.result", "needs.lint.result"),
    "an aggregate that passes anything": (PASS_ONLY_ON_SUCCESS, "sys.exit(0)"),
    "a renamed aggregate": (
        "    name: Tests (py${{ matrix.python-version }})",
        "    name: Tests done",
    ),
}


def test_the_real_workflow_pins_exactly_two_shards_with_a_matching_count_and_aggregate():
    assert wiring_problems(CI) == []
    assert SHARDS == [1, 2]


@pytest.mark.parametrize("change", sorted(WIRING_MUTATIONS))
def test_every_wiring_mistake_is_found(change):
    old, new = WIRING_MUTATIONS[change]
    assert CI.count(old) == 1, change  # the mutation must really apply, once
    assert wiring_problems(CI.replace(old, new)) != [], change


def test_the_wiring_check_reads_the_job_structure_not_comments():
    commented = CI.replace("    needs: test\n", "    # needs: test\n")
    assert wiring_problems(commented) != []
    decoy = "# shard: [1, 2]\n# --ci-shard-count=2\n"
    assert wiring_problems(CI.replace("shard: [1, 2]", "shard: [1]") + decoy) != []


def test_the_development_docs_explain_the_shards():
    flat = " ".join(DEVELOPMENT.split())
    for text in (
        "`Tests shard N (pyX.Y)`",
        "`Tests shard 1 (py3.10)` to `Tests shard 2 (py3.10)`",
        "`Tests shard 1 (py3.14)` to `Tests shard 2 (py3.14)`",
        "runs as two shards in parallel",
        "a count of 2",
        "The matrix and the count in the command change together",
        "both 3.10 shards keep the floor coverage",
        "An incompatible encoder on 3.10 therefore fails both 3.10 shards",
        "`1 + value * count // 2**64`",
        "first eight bytes of the node ID's SHA-256 read as an unsigned integer",
        "pytest -o pythonpath=tools/pytest_plugins -p cookbook_ci_shard --ci-shard-index=1 "
        "--ci-shard-count=2",
        "`tests-complete`",
        "`Tests (py3.10)` and `Tests (py3.14)`",
        "`tools/pytest_plugins/cookbook_ci_shard.py`",
        "`pytest -n logical --maxprocesses=4 --dist=worksteal`",
        "up to four logical CPU workers, and the actual count may vary",
        "sits alone in `tools/pytest_plugins/`, a directory with no `__init__.py` and no other module",
        "adds only that directory to the import path with `-o pythonpath=tools/pytest_plugins`",
        "loads the plugin from it with `-p cookbook_ci_shard`",
        "plain `pytest` launcher, which does not put the repository root or `tools` on `sys.path`",
        "Neither the controller nor the pytest-xdist workers can import a root-level module",
        "The command sets no `PYTHONPATH`, and it writes nothing to the Python installation",
        "`-p cookbook_ci_shard` is given",
        "real runs of the active interpreter's `pytest` launcher",
        "canary modules",
        "one `pip install --no-compile` command",
        "defer bytecode compilation at install time",
        "Python still writes bytecode in the normal way when it imports a module",
        "*Aggregate runner time* is the sum of every job's whole duration, setup included",
        "*Elapsed time* runs from the first job's start to the last job's finish",
        f"one small Python step named `{PROBE_NAME}`",
        "`jev_cookbook.synthetic_images.bytes_are_canonical()` to be true",
        "The Python 3.14 encoder is not pinned",
        "`typesafe_sdk` and `httpx2` are both found on 3.14 and both absent on 3.10",
        "and it imports neither",
    ):
        assert text in flat, text
    for stale in (
        *("four shards", "a count of 4", "--ci-shard-count=4", "shard 4", "One of four"),
        *("three shards", "a count of 3", "--ci-shard-count=3", "shard 3", "One of three"),
        *("no measured hosted result", "Job time", "speedup"),
        *("PYTHONPATH=tools", "-p ci_shard", "-n auto"),
        *("tools.ci_shard", "python -m pytest", "namespace package", "regular package named"),
        "tools/ci_shard.py",
    ):
        assert stale not in flat, stale


def test_the_shard_module_example_uses_two_shards_and_explains_the_isolated_path():
    example = PLUGIN_FILE.read_text(encoding="utf-8").split('"""', 2)[1]
    flat = " ".join(example.split())
    command = "pytest -o pythonpath=tools/pytest_plugins -p cookbook_ci_shard"
    assert f"{command} --ci-shard-index=2 --ci-shard-count=2" in flat
    assert "--ci-shard-count=3" not in flat and "--ci-shard-count=4" not in flat
    assert "``1 + value * count // 2**64``" in flat
    assert "only module in its directory, which has no ``__init__.py``" in flat
    assert "does not put the repository root or ``tools`` on ``sys.path``" in flat
    assert "pytest-xdist workers or in test subprocesses" in flat
    assert "No ``PYTHONPATH`` is set, and nothing is installed or registered globally" in flat
    assert "``-p cookbook_ci_shard`` is given, so a plain ``pytest`` is unchanged" in flat
    for stale in ("python -m pytest", "tools.ci_shard", "namespace", "PYTHONPATH=", "-p ci_shard"):
        assert stale not in flat, stale
