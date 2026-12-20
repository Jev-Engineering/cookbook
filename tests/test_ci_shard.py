"""The CI test shards (#816): the partition plugin in tools/ci_shard.py and the ci.yml wiring.

The plugin is checked three ways: its pure functions, its hooks with a stand-in config, and real
``pytest`` subprocesses on a tiny project (serial, and with pytest-xdist when it is installed).
The workflow cannot run locally, so its text is pinned the way tests/test_notebook_ci_workflows.py
pins the others, and the aggregate job's script is run with each possible shard result.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from .module_loader import load_module_at

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"
CI = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
DEVELOPMENT = (REPO / "docs" / "development.md").read_text(encoding="utf-8")
ci_shard = load_module_at(TOOLS / "ci_shard.py", "ci_shard_for_tests")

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
"""
CASES = {f"test_project.py::test_case[{n}]" for n in range(30)}
EVERYTHING = CASES | {"test_project.py::test_other"}
XDIST = ("-n", "2", "--dist=worksteal")


@pytest.fixture
def project(tmp_path):
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_project.py").write_text(PROJECT, encoding="utf-8")
    return tmp_path


def run(project, name, *args):
    """Run pytest on the project; return the process and the node ids the tests recorded."""
    log = project / f"{name}.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHONPATH"))}
    # The project is a temporary directory, so unlike CI (which runs from the repository root) the
    # root must be put on sys.path for the plugin's module path to resolve.
    env.update(PYTHONPATH=str(REPO), SHARD_LOG=str(log))
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *args]
    done = subprocess.run(
        command, cwd=project, env=env, capture_output=True, text=True, timeout=300
    )
    ran = log.read_text(encoding="utf-8").split() if log.exists() else []
    return done, ran


PLUGIN = "tools.ci_shard"  # the name the workflow and the guide load the plugin by


def shard_args(index, count):
    return ["-p", PLUGIN, f"--ci-shard-index={index}", f"--ci-shard-count={count}"]


def output(done):
    return done.stdout + done.stderr


@pytest.mark.parametrize("count", [2, 3], ids=["two-way", "three-way"])
@pytest.mark.parametrize("extra", [(), XDIST], ids=["serial", "xdist"])
def test_real_runs_cover_every_test_exactly_once(project, extra, count):
    if extra:
        pytest.importorskip("xdist")
    done, plain = run(project, "plain", *extra)
    assert done.returncode == 0, output(done)
    assert sorted(plain) == sorted(EVERYTHING)  # no plugin: nothing is removed
    owned = []
    for index in range(1, count + 1):
        done, ran = run(project, f"shard{index}", *shard_args(index, count), *extra)
        assert done.returncode == 0, output(done)
        assert ran, index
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


def test_the_plugin_loads_by_module_path_from_the_repository_root_without_pythonpath():
    # `tools` has no __init__.py, so from the repository root it is a namespace package.
    assert not (TOOLS / "__init__.py").exists()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHONPATH"))}
    assert "PYTHONPATH" not in env
    # The plugin fails closed without its parameters, even for --help, so supply valid ones.
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"]
    command += [*shard_args(1, 2), "--help"]
    done = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, output(done)
    assert "--ci-shard-index" in done.stdout and "--ci-shard-count" in done.stdout


def test_a_missing_invalid_or_empty_configuration_fails_the_run(project):
    used = {ci_shard.shard_of(n, 64) for n in EVERYTHING}
    empty = next(i for i in range(1, 65) if i not in used)
    cases = {
        "no_options": ["-p", PLUGIN],
        "no_count": ["-p", PLUGIN, "--ci-shard-index=1"],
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


def run_probe(monkeypatch, capsys, expected, actual, found, canonical):
    """Run the workflow's environment check offline with everything it reads under control.

    ``found`` maps each SDK module to True, False or an exception its lookup raises. ``canonical``
    is what ``bytes_are_canonical`` returns, an exception it raises, or ``MISSING`` for a module that
    cannot be imported. Returns the exit status, the printed text and the calls to the encoder."""
    calls = []

    def find_spec(name):
        state = found[name]
        if isinstance(state, Exception):
            raise state
        return object() if state else None

    def bytes_are_canonical():
        calls.append(1)
        if isinstance(canonical, Exception):
            raise canonical
        return canonical

    if expected is None:
        monkeypatch.delenv("EXPECTED_PYTHON", raising=False)
    else:
        monkeypatch.setenv("EXPECTED_PYTHON", expected)
    stand_in = SimpleNamespace(bytes_are_canonical=bytes_are_canonical)
    if canonical is MISSING:
        stand_in = None  # an entry of None makes the import itself fail
    monkeypatch.setitem(sys.modules, "jev_cookbook.synthetic_images", stand_in)
    for name in SDK_MODULES:
        monkeypatch.setitem(sys.modules, name, None)  # importing either one would raise
    program = compile(probe_script(), "<environment check>", "exec")
    real_version, real_find_spec = sys.version_info, importlib.util.find_spec
    status = 0
    sys.version_info, importlib.util.find_spec = actual, find_spec  # only while the script runs
    try:
        exec(program, {"__name__": "probe"})
    except SystemExit as stop:
        status = stop.code
    finally:
        sys.version_info, importlib.util.find_spec = real_version, real_find_spec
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
    monkeypatch, capsys, expected, actual, found, canonical
):
    status, out, _ = run_probe(monkeypatch, capsys, expected, actual, found, canonical)
    assert status == 0, out
    assert "FAIL" not in out
    assert out.rstrip().endswith("The environment matches the matrix")


def test_the_encoder_is_asked_about_on_the_floor_only(monkeypatch, capsys):
    _, _, calls = run_probe(monkeypatch, capsys, "3.14", (3, 14, 1), BOTH, False)
    assert calls == []
    _, _, calls = run_probe(monkeypatch, capsys, "3.10", (3, 10, 19), NEITHER, True)
    assert calls == [1]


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
    monkeypatch, capsys, expected, actual, found, canonical, message
):
    status, out, _ = run_probe(monkeypatch, capsys, expected, actual, found, canonical)
    assert status == 1, out
    assert f"FAIL: {message}" in out
    assert "matches the matrix" not in out


def test_the_environment_check_reports_every_problem_it_finds(monkeypatch, capsys):
    status, out, _ = run_probe(monkeypatch, capsys, "3.10", (3, 14, 0), BOTH, False)
    assert status == 1
    assert out.count("FAIL: ") == 3, out
    assert "the interpreter is 3.14" in out
    assert "the SDK must be absent on 3.10" in out
    assert "bytes_are_canonical() is not True" in out
    assert "SDK modules found:" in out  # what the probe saw is printed for the log


SHARDS = [1, 2]  # the two shards of each interpreter, and the count in the command
PYTEST_STEP = (
    "      - name: pytest\n"
    "        run: python -m pytest -n logical --maxprocesses=4 --dist=worksteal"
    f" -p {PLUGIN} --ci-shard-index=${{{{ matrix.shard }}}} --ci-shard-count={len(SHARDS)}\n"
)


def test_every_shard_runs_the_pytest_command_with_its_own_index_and_the_matrix_count():
    block = jobs()["test"]
    assert block.count("run: python -m pytest") == 1
    assert block.count("pytest -") == 1
    assert PYTEST_STEP in block
    assert block.rstrip("\n").endswith(PYTEST_STEP.rstrip("\n"))  # the last step of the job
    assert matrix_list(block, "shard") == SHARDS
    assert re.findall(r"--ci-shard-count=(\S+)", block) == ["2"]  # one count, the matrix's size
    assert block.count("ci-shard-count") == 1
    assert block.count("--maxprocesses=4") == 1 and block.count("--dist=worksteal") == 1
    for stale in ("-n auto", "-p ci_shard", "run: pytest"):
        assert stale not in block, stale


def test_the_pytest_step_has_no_environment_and_the_workflow_never_sets_pythonpath():
    # With no env block, nothing in this step can put `tools` on the path of the test processes
    # or of their subprocesses; the plugin is found as `tools.ci_shard` from the root alone.
    block = jobs()["test"]
    step = block.split("      - name: pytest\n", 1)[1]
    assert step.startswith("        run: python -m pytest ")
    assert "env:" not in step and "PYTHONPATH" not in step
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
    "a mismatched plugin": (
        "--dist=worksteal -p tools.ci_shard",
        "--dist=worksteal -p ci_shard",
    ),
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
        "regular package named `tools` installed in the environment would take precedence",
        "`1 + value * count // 2**64`",
        "first eight bytes of the node ID's SHA-256 read as an unsigned integer",
        "python -m pytest -p tools.ci_shard --ci-shard-index=1 --ci-shard-count=2",
        "`tests-complete`",
        "`Tests (py3.10)` and `Tests (py3.14)`",
        "`tools/ci_shard.py`",
        "`python -m pytest -n logical --maxprocesses=4 --dist=worksteal`",
        "up to four logical CPU workers, and the actual count may vary",
        "namespace package there, so the module path `tools.ci_shard` needs no `PYTHONPATH`",
        "`-p tools.ci_shard` is given",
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
    ):
        assert stale not in flat, stale


def test_the_shard_module_example_uses_two_shards_and_names_the_namespace_risk():
    example = (TOOLS / "ci_shard.py").read_text(encoding="utf-8").split('"""', 2)[1]
    assert "python -m pytest -p tools.ci_shard --ci-shard-index=2 --ci-shard-count=2" in example
    assert "--ci-shard-count=3" not in example and "--ci-shard-count=4" not in example
    assert "``1 + value * count // 2**64``" in example
    assert "regular top-level package named ``tools``" in " ".join(example.split())
    assert "PYTHONPATH=" not in example and "-p ci_shard" not in example
