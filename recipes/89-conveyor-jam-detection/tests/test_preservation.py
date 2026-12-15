"""The explicit --preserve-all-on-refusal mode protects unknown response evidence.

The writer assertions go through dump_responses, the public API. This explicit mode validates
response evidence and all image bytes before any writes. It is a preflight guarantee, not a
filesystem transaction. Default CLI behavior remains covered by the exact canonical scaffold
tests. Negative controls use disposable copies only.
"""

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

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
    folder = tmp_path / "89-conveyor-jam-detection"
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
        value["model"] = "jev-1.14.0"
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
    module = load_module_at(folder / "build_fixtures.py", "conveyor_generator_forced")
    expected_inputs, expected_labels = module.build_inputs_and_labels(module.ROWS)
    assert (folder / "fixtures" / "inputs.jsonl").read_text("utf-8") == _jsonl(expected_inputs)
    assert (folder / "fixtures" / "labels.jsonl").read_text("utf-8") == _jsonl(expected_labels)
    assert responses.read_text("utf-8") == dump_responses(module.build_responses(module.ROWS))
    assert all(v["model"] == "synthetic" for v in json.loads(responses.read_text()).values())


def test_every_manifest_entry_redraws_the_original_pixels():
    module = load_module_at(SCRIPT, "conveyor_generator_manifest")
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert len(manifest["assets"]) == 130  # 26 sequences of five frames
    assert {e["path"] for e in manifest["assets"]} == {
        str(p.relative_to(RECIPE)) for p in (RECIPE / "assets").iterdir()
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
    module = load_module_at(SCRIPT, "conveyor_generator_malformed")
    path = tmp_path / "responses.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="--force"):
        module.preserve_responses(path)
    assert path.read_text("utf-8") == raw


def test_the_committed_responses_pass_the_raw_guard():
    module = load_module_at(SCRIPT, "conveyor_generator_committed")
    module.preserve_responses(RECIPE / "fixtures" / "responses.json")


def _mutate(result, mutation):
    answers = result["answers"]
    noul = answers["blocked"]
    score = answers["evidence"]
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
        answers["other"] = noul
    elif mutation == "missing_question":
        del answers["halted"]
    elif mutation == "recorded_model":
        result["model"] = "jev-1.14.0"
    elif mutation == "noul_scalar":
        answers["blocked"] = []
    elif mutation == "noul_extra":
        noul["unknown"] = None
    elif mutation == "noul_as_choice":
        noul["type"] = "choice"
    elif mutation == "noul_bool":
        noul["noul"] = True
    elif mutation == "noul_string":
        noul["noul"] = "0.9"
    elif mutation == "noul_out_of_range":
        noul["noul"] = 1.5
    elif mutation == "noul_nonfinite":
        noul["noul"] = float("inf")
    elif mutation == "noul_provenance_string":
        noul["provenance"] = "synthetic"
    elif mutation == "noul_provenance_extra":
        noul["provenance"]["unknown"] = None
    elif mutation == "noul_provenance_missing":
        del noul["provenance"]["model"]
    elif mutation == "noul_recorded_provenance":
        noul["provenance"] = {"source": "recorded", "model": "jev-1.14.0", "date": "2026-11-19"}
    elif mutation == "score_scalar":
        answers["evidence"] = []
    elif mutation == "score_extra":
        score["unknown"] = None
    elif mutation == "score_missing_legend":
        del score["legend"]
    elif mutation == "score_as_noul":
        answers["evidence"] = copy.deepcopy(noul)
    elif mutation == "score_string":
        score["score"] = "2"
    elif mutation == "score_off_formula":
        score["score"] = 0.0
    elif mutation == "probability_bool":
        score["probabilities"]["0"] = True
    elif mutation == "probability_string":
        score["probabilities"]["0"] = "0.1"
    elif mutation == "probability_nonfinite":
        score["probabilities"]["0"] = float("inf")
    elif mutation == "unknown_level":
        score["probabilities"]["4"] = score["probabilities"].pop("3")
    elif mutation == "missing_level":
        del score["probabilities"]["3"]
    elif mutation == "confidence_bool":
        score["confidence"] = True
    elif mutation == "confidence_string":
        score["confidence"] = "1"
    elif mutation == "legend_changed":
        score["legend"]["3"] = "Anything goes."
    elif mutation == "score_recorded_provenance":
        score["provenance"] = {"source": "recorded", "model": "jev-1.14.0", "date": "2026-11-19"}
    else:
        raise AssertionError(mutation)


MUTATIONS = [
    "extra_result",
    "missing_usage",
    "usage_scalar",
    "usage_extra",
    "usage_tokens",
    "answers_list",
    "foreign_question",
    "missing_question",
    "recorded_model",
    "noul_scalar",
    "noul_extra",
    "noul_as_choice",
    "noul_bool",
    "noul_string",
    "noul_out_of_range",
    "noul_nonfinite",
    "noul_provenance_string",
    "noul_provenance_extra",
    "noul_provenance_missing",
    "noul_recorded_provenance",
    "score_scalar",
    "score_extra",
    "score_missing_legend",
    "score_as_noul",
    "score_string",
    "score_off_formula",
    "probability_bool",
    "probability_string",
    "probability_nonfinite",
    "unknown_level",
    "missing_level",
    "confidence_bool",
    "confidence_string",
    "legend_changed",
    "score_recorded_provenance",
]


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_raw_response_shapes_are_guarded_before_typed_normalization(tmp_path, mutation):
    module = load_module_at(SCRIPT, "conveyor_generator_shape")
    data = copy.deepcopy(json.loads((RECIPE / "fixtures" / "responses.json").read_text()))
    _mutate(next(iter(data.values())), mutation)
    path = tmp_path / "responses.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="--force"):
        module.preserve_responses(path)
    assert path.read_bytes() == before


def test_changed_image_refuses_before_any_generated_file_changes(tmp_path):
    module = load_module_at(SCRIPT, "conveyor_generator_image_drift")
    module.HERE = tmp_path
    module.build_assets(module.ROWS)
    before = snapshot(tmp_path)
    changed = list(module.ROWS)
    changed[-1] = (*changed[-1][:2], "jam", *changed[-1][3:])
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
    module = load_module_at(folder / "build_fixtures.py", "conveyor_default_refusal")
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
