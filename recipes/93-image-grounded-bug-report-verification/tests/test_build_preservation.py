"""build_fixtures.py follows the recipes/_template/build_fixtures.py pattern: inputs and
labels generation is separate from responses generation, a recorded responses.json is never
silently overwritten, and the committed file matches jev_cookbook.live's writer exactly."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from jev_cookbook import dump_responses

RECIPE = Path(__file__).resolve().parent.parent
SCRIPT = RECIPE / "build_fixtures.py"


def load_module_at(path, name):
    """Import build_fixtures.py by file path so its functions and module-level values (ROWS,
    build_responses) are plain Python objects, not subprocess output or a re-dump of the file
    it wrote."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jsonl(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def test_the_committed_responses_are_byte_identical_to_the_recorders_writer():
    """the public dump_responses writer sorts only the top-level keys; json.dumps(..., sort_keys=True)
    sorts every nested dict too and so disagrees with it on every response's field order. The
    committed file must match dump_responses exactly, not just agree with it on top-level order.

    Comparing against dump_responses(json.loads(raw)) (re-dumping the file's own parsed content) cannot
    catch a sort_keys=True regression: json.loads preserves whatever nested order the file
    already has, and _dump only re-sorts the top level, so that round trip would pass no matter
    which writer produced the file. Instead, import build_fixtures.py and compare against _dump
    of what build_responses computes directly from ROWS, independent of what main() actually
    wrote to disk."""
    raw = (RECIPE / "fixtures" / "responses.json").read_text("utf-8")
    module = load_module_at(SCRIPT, "recipe93_build_fixtures_for_test")
    assert len(module.ROWS) > 1
    assert raw == dump_responses(module.build_responses(module.ROWS))


def test_build_fixtures_separates_inputs_labels_from_responses(tmp_path):
    """Mutation check: regenerating must never silently overwrite a recorded responses.json,
    and --force must restore the exact synthetic bytes. inputs.jsonl and labels.jsonl are
    rewritten from ROWS on every run, refused or not: only responses.json is guarded, and this
    also proves it by corrupting both files before the refused run and checking that they come
    back exactly as build_inputs_and_labels(ROWS) computes them, not merely "changed"."""
    copy = tmp_path / "93-image-grounded-bug-report-verification"
    copy.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (copy / name).write_bytes((RECIPE / name).read_bytes())
    script = copy / "build_fixtures.py"
    first = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert first.returncode == 0, first.stderr

    responses = copy / "fixtures" / "responses.json"
    data = json.loads(responses.read_text("utf-8"))
    for value in data.values():
        value["model"] = "jev-1.13.0"
    responses.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    before = responses.read_bytes()

    inputs_path = copy / "fixtures" / "inputs.jsonl"
    labels_path = copy / "fixtures" / "labels.jsonl"
    inputs_path.write_bytes(b"corrupted")
    labels_path.write_bytes(b"corrupted")

    refused = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert refused.returncode != 0
    assert "recorded" in refused.stderr and "--force" in refused.stderr
    assert responses.read_bytes() == before
    module = load_module_at(script, "recipe93_build_fixtures_for_test_refused")
    expected_inputs, expected_labels = module.build_inputs_and_labels(module.ROWS)
    assert inputs_path.read_text("utf-8") == _jsonl(expected_inputs)
    assert labels_path.read_text("utf-8") == _jsonl(expected_labels)

    forced = subprocess.run(
        [sys.executable, str(script), "--force"], capture_output=True, text=True
    )
    assert forced.returncode == 0, forced.stderr
    after = json.loads(responses.read_text("utf-8"))
    assert all(v["model"] == "synthetic" for v in after.values())


def test_the_generator_reproduces_the_committed_fixtures(tmp_path):
    copy = tmp_path / "93-image-grounded-bug-report-verification"
    copy.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (copy / name).write_bytes((RECIPE / name).read_bytes())
    done = subprocess.run(
        [sys.executable, str(copy / "build_fixtures.py")], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    for name in ("inputs.jsonl", "labels.jsonl", "responses.json"):
        assert (copy / "fixtures" / name).read_bytes() == (RECIPE / "fixtures" / name).read_bytes()


def test_generator_manifest_and_images_reproduce_in_a_disposable_copy(tmp_path):
    copy = tmp_path / "recipe93"
    copy.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (copy / name).write_bytes((RECIPE / name).read_bytes())
    done = subprocess.run(
        [sys.executable, str(copy / "build_fixtures.py")], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert (copy / "assets-manifest.json").read_bytes() == (
        RECIPE / "assets-manifest.json"
    ).read_bytes()
    for image in (RECIPE / "assets").glob("*.png"):
        assert (copy / "assets" / image.name).read_bytes() == image.read_bytes()
    changed = next((copy / "assets").glob("*.png"))
    changed.write_bytes(b"changed image bytes")
    previous_responses = (copy / "fixtures" / "responses.json").read_bytes()
    refused = subprocess.run(
        [sys.executable, str(copy / "build_fixtures.py")], capture_output=True, text=True
    )
    assert refused.returncode != 0 and "--overwrite-assets" in refused.stderr
    assert changed.read_bytes() == b"changed image bytes"
    assert (copy / "fixtures" / "responses.json").read_bytes() == previous_responses


def test_raw_response_guard_refuses_unknown_malformed_and_mixed_evidence(tmp_path):
    module = load_module_at(SCRIPT, "recipe93_raw_guard")
    raw = json.loads((RECIPE / "fixtures" / "responses.json").read_text())
    target = tmp_path / "responses.json"
    target.write_text(json.dumps(raw))
    assert not module._is_recorded(target)
    key = next(iter(raw))
    import copy

    bad_objects = [[], {}, {key: []}]
    for location, field, value in (
        ("result", "unknown", 1),
        ("result", "model", "recorded"),
        ("answer", "noul", "0.97"),
        ("answer", "noul", True),
        ("answer", "noul", float("nan")),
        ("answer", "noul", float("inf")),
        ("answer", "noul", 1.1),
        ("answer", "unknown", 1),
        ("provenance", "source", "recorded"),
        ("provenance", "source", "unknown"),
        ("provenance", "unknown", True),
        ("provenance", "date", "2026-11-19"),
    ):
        data = copy.deepcopy(raw)
        response = data[key]
        answer = response["answers"]["error_visible"]
        container = {"result": response, "answer": answer, "provenance": answer["provenance"]}[
            location
        ]
        container[field] = value
        bad_objects.append(data)
    for data in bad_objects:
        target.write_text(json.dumps(data))
        before = target.read_bytes()
        assert module._is_recorded(target), data
        assert target.read_bytes() == before
    for text in ("{broken", '{"same": 1, "same": 2}'):
        target.write_text(text)
        assert module._is_recorded(target)


def test_overwrite_assets_with_untrusted_responses_needs_force_before_writing(tmp_path):
    copy = tmp_path / "recipe93"
    copy.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (copy / name).write_bytes((RECIPE / name).read_bytes())
    folder = copy / "fixtures"
    folder.mkdir()
    response = folder / "responses.json"
    response.write_text('{"unknown": "evidence"}')
    refused = subprocess.run(
        [sys.executable, str(copy / "build_fixtures.py"), "--overwrite-assets"],
        capture_output=True,
        text=True,
    )
    assert refused.returncode != 0 and "--force" in refused.stderr
    assert not (copy / "assets").exists()
    assert not (copy / "assets-manifest.json").exists()
    assert response.read_text() == '{"unknown": "evidence"}'
    forced = subprocess.run(
        [sys.executable, str(copy / "build_fixtures.py"), "--overwrite-assets", "--force"],
        capture_output=True,
        text=True,
    )
    assert forced.returncode == 0, forced.stderr
    assert all(row["model"] == "synthetic" for row in json.loads(response.read_text()).values())
