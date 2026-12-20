"""The explicit --preserve-all-on-refusal mode protects unknown response evidence.

The historical writer assertions are retained through dump_responses, the public API.
This explicit mode validates response evidence and all image bytes before any writes.
It is a preflight guarantee, not a filesystem transaction. Default CLI behavior remains
covered by the exact canonical scaffold tests. Negative controls use disposable copies only.
"""

import copy
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path, PureWindowsPath

import pytest
from PIL import Image

from jev_cookbook import dump_responses
from jev_cookbook.vision import resolve_asset_path

RECIPE = Path(__file__).resolve().parent.parent
SCRIPT = RECIPE / "build_fixtures.py"


def load_module_at(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jsonl(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def copy_generator(tmp_path):
    folder = tmp_path / "85-door-state-transition-detection"
    folder.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (folder / name).write_bytes((RECIPE / name).read_bytes())
    return folder


def run_generator(folder, *args):
    return subprocess.run(
        [sys.executable, str(folder / "build_fixtures.py"), "--preserve-all-on-refusal", *args],
        capture_output=True,
        text=True,
    )


def snapshot(folder):
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


def test_build_fixtures_protects_recorded_evidence_before_writing_any_file(tmp_path):
    folder = copy_generator(tmp_path)
    first = run_generator(folder)
    assert first.returncode == 0, first.stderr
    responses = folder / "fixtures" / "responses.json"
    data = json.loads(responses.read_text("utf-8"))
    for value in data.values():
        value["model"] = "jev-1.13.0"
    responses.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (folder / "fixtures" / "inputs.jsonl").write_bytes(b"corrupted")
    (folder / "fixtures" / "labels.jsonl").write_bytes(b"corrupted")
    before = snapshot(folder)
    refused = run_generator(folder)
    assert refused.returncode != 0
    assert "recorded" in refused.stderr and "--force" in refused.stderr
    assert "nothing was written" in refused.stderr
    assert snapshot(folder) == before

    forced = run_generator(folder, "--force")
    assert forced.returncode == 0, forced.stderr
    module = load_module_at(folder / "build_fixtures.py", "door_generator_forced")
    expected_inputs, expected_labels = module.build_inputs_and_labels(module.ROWS)
    assert (folder / "fixtures" / "inputs.jsonl").read_text("utf-8") == _jsonl(expected_inputs)
    assert (folder / "fixtures" / "labels.jsonl").read_text("utf-8") == _jsonl(expected_labels)
    assert responses.read_text("utf-8") == dump_responses(module.build_responses(module.ROWS))
    assert all(v["model"] == "synthetic" for v in json.loads(responses.read_text()).values())


def portable_relative(path, root):
    """A path under root as the manifest writes it, with forward slashes on every platform."""
    return path.relative_to(root).as_posix()


def test_portable_relative_paths_use_forward_slashes_for_windows_paths():
    root = PureWindowsPath("C:/work/85-door-state-transition-detection")
    path = root / "assets" / "d01-0.png"
    assert str(path.relative_to(root)) == "assets\\d01-0.png"
    assert portable_relative(path, root) == "assets/d01-0.png"


def test_every_manifest_entry_redraws_the_original_pixels():
    module = load_module_at(SCRIPT, "door_generator_manifest")
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert len(manifest["assets"]) == 77
    assert {e["path"] for e in manifest["assets"]} == {
        portable_relative(p, RECIPE) for p in (RECIPE / "assets").iterdir()
    }
    for entry in manifest["assets"]:
        assert entry["generator"] == "build_fixtures.py:draw_frame"
        assert entry["licence"] == "CC0-1.0"
        assert entry["attestations"] == {
            "synthetic": True,
            "real_photo": False,
            "real_brand": False,
            "real_person": False,
            "third_party_content": False,
        }
        image = module.draw_frame(**entry["parameters"])
        path = resolve_asset_path(entry["path"], root=RECIPE)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        with Image.open(path) as stored:
            assert stored.size == image.size == (400, 320)
            assert stored.tobytes() == image.tobytes()


@pytest.mark.parametrize("raw", ["not-json", "[]", "null", "{}", '{"x": 1, "x": 2}', '{"x": NaN}'])
def test_malformed_response_file_is_preserved_and_never_normalized(tmp_path, raw):
    module = load_module_at(SCRIPT, "door_generator_malformed")
    path = tmp_path / "responses.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="--force"):
        module.preserve_responses(path)
    assert path.read_text("utf-8") == raw


@pytest.mark.parametrize(
    "mutation",
    [
        "extra_result",
        "missing_usage",
        "usage_scalar",
        "usage_extra",
        "usage_tokens",
        "answers_list",
        "foreign_question",
        "answer_scalar",
        "extra_answer",
        "probability_bool",
        "probability_string",
        "confidence_bool",
        "confidence_string",
        "unknown_option",
        "provenance_string",
        "provenance_extra",
        "provenance_missing",
        "recorded_provenance",
        "recorded_model",
        "nonfinite_probability",
    ],
)
def test_raw_response_shapes_are_guarded_before_typed_normalization(tmp_path, mutation):
    module = load_module_at(SCRIPT, "door_generator_shape")
    data = copy.deepcopy(json.loads((RECIPE / "fixtures" / "responses.json").read_text()))
    result = next(iter(data.values()))
    answer = result["answers"]["transition"]
    if mutation == "extra_result":
        result["unknown"] = None
    elif mutation == "missing_usage":
        del result["usage"]
    elif mutation == "usage_scalar":
        result["usage"] = []
    elif mutation == "usage_extra":
        result["usage"]["unknown"] = None
    elif mutation == "usage_tokens":
        result["usage"]["input_tokens"] = 1
    elif mutation == "answers_list":
        result["answers"] = []
    elif mutation == "foreign_question":
        result["answers"]["other"] = answer
    elif mutation == "answer_scalar":
        result["answers"]["transition"] = []
    elif mutation == "extra_answer":
        answer["unknown"] = None
    elif mutation == "probability_bool":
        answer["probabilities"]["opened"] = True
    elif mutation == "probability_string":
        answer["probabilities"]["opened"] = "0.94"
    elif mutation == "confidence_bool":
        answer["confidence"] = True
    elif mutation == "confidence_string":
        answer["confidence"] = "1"
    elif mutation == "unknown_option":
        answer["probabilities"]["other"] = answer["probabilities"].pop("opened")
    elif mutation == "provenance_string":
        answer["provenance"] = "synthetic"
    elif mutation == "provenance_extra":
        answer["provenance"]["unknown"] = None
    elif mutation == "provenance_missing":
        del answer["provenance"]["model"]
    elif mutation == "recorded_provenance":
        answer["provenance"] = {"source": "recorded", "model": "jev-1.14.0", "date": "2026-11-19"}
    elif mutation == "recorded_model":
        result["model"] = "jev-1.14.0"
    elif mutation == "nonfinite_probability":
        answer["probabilities"]["opened"] = float("inf")
    path = tmp_path / "responses.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="--force"):
        module.preserve_responses(path)
    assert path.read_bytes() == before


def test_changed_image_refuses_before_any_generated_file_changes(tmp_path):
    module = load_module_at(SCRIPT, "door_generator_image_drift")
    module.HERE = tmp_path
    module.build_assets(module.ROWS)
    before = snapshot(tmp_path)
    changed = list(module.ROWS)
    changed[-1] = (*changed[-1][:2], (1, 0, 1), *changed[-1][3:])
    with pytest.raises(ValueError, match="--overwrite-assets"):
        module.build_assets(changed)
    assert snapshot(tmp_path) == before


def test_default_mode_protects_unknown_responses_and_rebuilds_inputs_and_labels(tmp_path):
    folder = copy_generator(tmp_path)
    first = run_generator(folder)
    assert first.returncode == 0, first.stderr
    responses = folder / "fixtures" / "responses.json"
    responses.write_bytes(b"unknown response evidence")
    (folder / "fixtures" / "inputs.jsonl").write_bytes(b"corrupted inputs")
    (folder / "fixtures" / "labels.jsonl").write_bytes(b"corrupted labels")
    refused = subprocess.run(
        [sys.executable, str(folder / "build_fixtures.py")], capture_output=True, text=True
    )
    assert refused.returncode != 0
    assert "responses.json was protected" in refused.stderr
    assert responses.read_bytes() == b"unknown response evidence"
    module = load_module_at(folder / "build_fixtures.py", "door_default_refusal")
    inputs, labels = module.build_inputs_and_labels(module.ROWS)
    assert (folder / "fixtures" / "inputs.jsonl").read_text("utf-8") == _jsonl(inputs)
    assert (folder / "fixtures" / "labels.jsonl").read_text("utf-8") == _jsonl(labels)


def test_default_overwrite_assets_cannot_orphan_unknown_response_evidence(tmp_path):
    folder = copy_generator(tmp_path)
    assert run_generator(folder).returncode == 0
    (folder / "fixtures" / "responses.json").write_bytes(b"unknown response evidence")
    picture = folder / "assets" / "t09-2.png"
    Image.new("RGB", (400, 320), "white").save(picture)
    before = snapshot(folder)
    refused = subprocess.run(
        [sys.executable, str(folder / "build_fixtures.py"), "--overwrite-assets"],
        capture_output=True,
        text=True,
    )
    assert refused.returncode != 0
    assert "nothing was written" in refused.stderr
    assert snapshot(folder) == before


def test_explicit_mode_preserves_malformed_evidence_before_any_write(tmp_path):
    folder = copy_generator(tmp_path)
    assert run_generator(folder).returncode == 0
    (folder / "fixtures" / "responses.json").write_bytes(b"unknown response evidence")
    (folder / "fixtures" / "inputs.jsonl").write_bytes(b"corrupted inputs")
    (folder / "fixtures" / "labels.jsonl").write_bytes(b"corrupted labels")
    before = snapshot(folder)
    refused = run_generator(folder)
    assert refused.returncode != 0
    assert "nothing was written" in refused.stderr
    assert snapshot(folder) == before


def test_equal_pixels_keep_committed_bytes_only_where_the_encoder_is_not_canonical(
    tmp_path, monkeypatch
):
    module = load_module_at(SCRIPT, "door_generator_bytes")
    original = (RECIPE / "assets" / "t09-2.png").read_bytes()
    buffer = io.BytesIO()
    Image.open(io.BytesIO(original)).save(buffer, "PNG", compress_level=1)
    reencoded = buffer.getvalue()
    assert reencoded != original
    target = tmp_path / "t09-2.png"
    target.write_bytes(reencoded)
    monkeypatch.setattr(module, "bytes_are_canonical", lambda: False)
    assert module.select_bytes(target, original, False) == reencoded
    changed = io.BytesIO()
    Image.new("RGB", Image.open(io.BytesIO(original)).size, "white").save(changed, "PNG")
    with pytest.raises(ValueError, match="refusing changed image"):
        module.select_bytes(target, changed.getvalue(), False)
    monkeypatch.setattr(module, "bytes_are_canonical", lambda: True)
    with pytest.raises(ValueError, match="refusing changed image"):
        module.select_bytes(target, original, False)
    assert module.select_bytes(target, original, True) == original
    assert target.read_bytes() == reencoded
