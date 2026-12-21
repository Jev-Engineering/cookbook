"""Issue #501: the real scaffolded force guard must reject changed synthetic bytes.

Run emitted and committed test functions against disposable recipe copies. Mutations
run only after a successful builder CLI invocation with --force; build_responses and
ordinary/refused runs retain their original behavior. No notebook or service runs.
The #489 support module supplies source discovery and author-TODO completion only.

Each published copy's successful run is its native test_build_fixtures_separates_inputs_labels_from_responses.
Here the usage and whitespace mutations each run on a disposable copy and prove on their own
that the real guard rejects the fault at its byte restoration assertion.
Each one also checks that the original ordinary bytes equal the restored bytes before the fault.
Run both together from the repository root with

    pytest tests/test_fixture_force_byte_contract.py recipes/[0-9]*/tests/test_build_fixtures.py -k "test_fixture_force_byte_contract or test_build_fixtures_separates_inputs_labels_from_responses"
"""

import importlib.util
import json
import runpy
import shutil
import traceback
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SUPPORT_PATH = Path(__file__).with_name("test_fixture_overwrite_contract.py")
SPEC = importlib.util.spec_from_file_location("fixture_force_source_support", SUPPORT_PATH)
SUPPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUPPORT)
MUTATIONS = ("usage", "whitespace")
GUARD_NAME = "test_build_fixtures_separates_inputs_labels_from_responses"
GUARD_FILE = "test_build_fixtures.py"
MARKER = "force-501-before-mutation.bin"
ORIGINAL = "force-501-original-bytes.bin"
GUARD_ASSERTION = "assert responses.read_bytes() == synthetic_bytes"
ADJUNCT_NAME = "test_force_restores_the_exact_synthetic_bytes"
ADJUNCT_ASSERTION = (
    "assert responses.read_bytes() == dump_responses(module.build_responses(module.ROWS)).encode()"
)
FIXTURE_FILES = ("inputs.jsonl", "labels.jsonl", "responses.json")


@pytest.fixture(autouse=True)
def offline_environment(monkeypatch):
    """Nested builder processes resolve this checkout and cannot opt into live use."""
    monkeypatch.setenv("PYTHONPATH", str(REPO / "src"))
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "0")
    for name in ("TYPESAFE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _copy_source(source, target, test_file=GUARD_FILE):
    target.mkdir()
    (target / "tests").mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        shutil.copyfile(source / name, target / name)
    shutil.copyfile(source / "tests" / test_file, target / "tests" / test_file)
    if (source / "assets").is_dir():
        shutil.copytree(source / "assets", target / "assets")
    return target


def _plant_force_only_mutation(source, mutation):
    """Append a separate CLI-only mutation; leave every builder function untouched."""
    assert mutation in MUTATIONS
    script = source / "build_fixtures.py"
    payload = (
        "\n# Synthetic --force-only fault injected by the #501 regression.\n"
        "if __name__ == '__main__':\n"
        "    import sys as _force_501_sys\n"
        "    _force_501_path = HERE / 'fixtures' / 'responses.json'\n"
        "    if '--force' not in _force_501_sys.argv[1:]:\n"
        # A repeated ordinary success keeps the first original bytes. Only FileExistsError is
        # tolerated, so the injector cannot change the CLI result or fake an expected refusal.
        "        try:\n"
        f"            _force_501_sidecar = open(HERE / {ORIGINAL!r}, 'xb')\n"
        "        except FileExistsError:\n"
        "            pass\n"
        "        else:\n"
        "            with _force_501_sidecar:\n"
        "                _force_501_sidecar.write(_force_501_path.read_bytes())\n"
        "    else:\n"
        "        from jev_cookbook import dump_responses as _force_501_dump\n"
        "        _force_501_raw = _force_501_path.read_bytes()\n"
        f"        (HERE / {MARKER!r}).write_bytes(_force_501_raw)\n"
    )
    if mutation == "usage":
        # Real response metadata changes, with the model and every provenance left synthetic.
        # Token counts are optional non-negative integers, so this is not a malformed-store test.
        payload += (
            "        _force_501_data = json.loads(_force_501_raw)\n"
            "        assert _force_501_data\n"
            "        next(iter(_force_501_data.values()))['usage']['input_tokens'] = 501\n"
            "        _force_501_path.write_text(\n"
            "            _force_501_dump(_force_501_data), encoding='utf-8', newline='\\n'\n"
            "        )\n"
        )
    else:
        # A trailing JSON whitespace change preserves every parsed value and provenance.
        payload += "        _force_501_path.write_bytes(_force_501_raw + b' \\n')\n"
    script.write_text(script.read_text("utf-8") + payload, encoding="utf-8", newline="\n")


def _call_real_test(source, work, test_file=GUARD_FILE, test_name=GUARD_NAME):
    work.mkdir()
    spec = importlib.util.spec_from_file_location(
        "force_byte_guard_under_test", source / "tests" / test_file
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, test_name)(work)


def _assert_force_mutation_happened(work, mutation):
    """Prove rejection was reached after successful --force, not a setup/import error."""
    markers = list(work.glob(f"*/{MARKER}"))
    assert len(markers) == 1, "the real fixture test did not complete its forced builder call"
    marker = markers[0]
    before = marker.read_bytes()
    sidecar = marker.parent / ORIGINAL
    assert sidecar.is_file(), "the ordinary run did not capture the original response bytes"
    assert sidecar.read_bytes() == before, "the forced run did not restore the original bytes"
    after = (marker.parent / "fixtures" / "responses.json").read_bytes()
    assert after != before, "negative control did not change the forced output bytes"
    original, changed = json.loads(before), json.loads(after)
    assert original and changed
    assert all(value["model"] == "synthetic" for value in changed.values())
    assert all(
        answer["provenance"]["source"] == "synthetic"
        for value in changed.values()
        for answer in value["answers"].values()
    )
    if mutation == "whitespace":
        assert changed == original, "format-only fault changed a parsed response value"
    else:
        assert changed != original, "content fault changed no parsed response value"
        assert next(iter(changed.values()))["usage"]["input_tokens"] == 501


def _assert_rejected_at_restoration(failure, source, test_file, test_name, assertion):
    """A bare AssertionError has no message, so compare its innermost frame: file, function, text."""
    frame = traceback.extract_tb(failure.__traceback__)[-1]
    assert Path(frame.filename) == source / "tests" / test_file, (
        f"rejected outside the copied guard file: {frame.filename}"
    )
    assert frame.name == test_name, f"rejected in {frame.name}, not {test_name}"
    assert (frame.line or "").strip() == assertion, (
        f"rejected at {frame.line!r}, not the byte restoration assertion"
    )


def _assert_real_test_rejects_mutation(
    source, work, mutation, test_file=GUARD_FILE, test_name=GUARD_NAME, assertion=GUARD_ASSERTION
):
    failure = None
    try:
        _call_real_test(source, work, test_file, test_name)
    except AssertionError as error:
        failure = error
    _assert_force_mutation_happened(work, mutation)
    assert failure is not None, (
        f"{source.name}: real fixture guard accepted changed --force {mutation} bytes "
        "although every model/provenance stayed synthetic"
    )
    _assert_rejected_at_restoration(failure, source, test_file, test_name, assertion)


@pytest.fixture(scope="module", params=("template", "replay", "replay-images"))
def scaffold_source(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"force-byte-source-{request.param}")
    source = SUPPORT._make_generated_source(request.param, root)
    if request.param == "template":
        (source / "tests").mkdir()
        shutil.copyfile(
            REPO / "recipes" / "_template" / "tests" / GUARD_FILE,
            source / "tests" / GUARD_FILE,
        )
    return source


def test_unchanged_template_and_generated_force_guards_pass(scaffold_source, tmp_path):
    source = _copy_source(scaffold_source, tmp_path / scaffold_source.name)
    _call_real_test(source, tmp_path / "guard-work")


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_template_and_generated_force_guards_reject_changed_synthetic_bytes(
    scaffold_source, tmp_path, mutation
):
    source = _copy_source(scaffold_source, tmp_path / scaffold_source.name)
    _plant_force_only_mutation(source, mutation)
    _assert_real_test_rejects_mutation(source, tmp_path / "guard-work", mutation)


@pytest.mark.parametrize("published", SUPPORT.PUBLISHED_REPLAY_BUILDERS, ids=lambda path: path.name)
@pytest.mark.parametrize("mutation", MUTATIONS)
def test_every_published_force_guard_checks_its_own_bytes(published, tmp_path, mutation):
    """Discovery pins all 50 baseline replay recipes and includes new published copies.

    The unchanged run is each copy's native test, so only the two faults run here."""
    source = _copy_source(published, tmp_path / published.name)
    _plant_force_only_mutation(source, mutation)
    _assert_real_test_rejects_mutation(source, tmp_path / "guard-work", mutation)


@pytest.mark.parametrize("flags", ([], ["--force"]), ids=("default", "force"))
@pytest.mark.parametrize(
    "slug", ("85-door-state-transition-detection", "90-assembly-progression-recognition")
)
def test_generators_write_lf_bytes_when_the_platform_default_is_crlf(
    slug, flags, tmp_path, monkeypatch
):
    """#850: a CRLF default for unspecified newlines must not reach any generated text file."""
    original = Path.write_text

    def crlf_unless_explicit(self, data, encoding=None, errors=None, newline=None):
        return original(self, data, encoding, errors, "\r\n" if newline is None else newline)

    monkeypatch.setattr(Path, "write_text", crlf_unless_explicit)
    control = tmp_path / "control.txt"
    control.write_text("a\n", encoding="utf-8")
    assert control.read_bytes() == b"a\r\n", "control: the unspecified default is emulated CRLF"
    control.write_text("a\n", encoding="utf-8", newline="\n")
    assert control.read_bytes() == b"a\n", "control: an explicit LF is kept"

    published = REPO / "recipes" / slug
    source = _copy_source(published, tmp_path / slug)
    monkeypatch.setattr("sys.argv", [str(source / "build_fixtures.py"), *flags])
    runpy.run_path(str(source / "build_fixtures.py"), run_name="__main__")

    folder = "fixtures/"
    names = ("assets-manifest.json", *(folder + n for n in FIXTURE_FILES))
    for name in names:
        assert b"\r" not in (source / name).read_bytes(), f"{slug}: CR in regenerated {name}"
        assert (source / name).read_bytes() == (published / name).read_bytes(), (
            f"{slug} {flags}: regenerated {name} differs from the checked-in bytes"
        )
    for image in sorted((published / "assets").glob("*.png")):
        assert (source / "assets" / image.name).read_bytes() == image.read_bytes()


@pytest.mark.parametrize("mutation", (None, *MUTATIONS), ids=("unchanged", *MUTATIONS))
def test_recipe51_existing_adjunct_still_discriminates(tmp_path, mutation):
    """Keep exercising the actual adjunct, which already detects both faults before #501."""
    adjunct = "test_build_fixtures_exact.py"
    source = _copy_source(
        REPO / "recipes" / "51-stalled-loop-detection",
        tmp_path / "51-stalled-loop-detection",
        adjunct,
    )
    if mutation is None:
        _call_real_test(source, tmp_path / "guard-work", adjunct, ADJUNCT_NAME)
    else:
        _plant_force_only_mutation(source, mutation)
        _assert_real_test_rejects_mutation(
            source, tmp_path / "guard-work", mutation, adjunct, ADJUNCT_NAME, ADJUNCT_ASSERTION
        )
