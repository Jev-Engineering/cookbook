"""Disposable response-evidence preservation checks; no real recordings or permissions."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parent.parent


def load_module_at(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _disposable_generator(tmp_path):
    copy = tmp_path / RECIPE.name
    copy.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (copy / name).write_bytes((RECIPE / name).read_bytes())
    script = copy / "build_fixtures.py"
    first = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    return copy, script


def _evidence_bytes(case, synthetic):
    data = json.loads(synthetic)
    key = next(iter(data))
    entry = data[key]
    answer_name = next(iter(entry["answers"]))
    recorded = json.loads(json.dumps(entry))
    recorded["model"] = "jev-1.13.0"
    for answer in recorded["answers"].values():
        answer["provenance"] = {"source": "recorded", "model": "jev-1.13.0", "date": "2026-01-01"}
    if case == "truncated-recording":
        return json.dumps({key: recorded}).encode()[:-1]
    if case == "nonobject-recording":
        return json.dumps([recorded]).encode()
    if case == "recorded":
        return json.dumps({key: recorded}).encode()
    if case == "invalid-utf8":
        return b'{"recorded": "\xff"}'
    if case == "duplicate-model":
        payload = json.dumps(entry).replace(
            '"model": "synthetic"', '"model": "jev-1.13.0", "model": "synthetic"', 1
        )
        return ("{" + json.dumps(key) + ":" + payload + "}").encode()
    if case == "duplicate-source":
        payload = json.dumps(entry).replace(
            '"source": "synthetic"', '"source": "recorded", "source": "synthetic"', 1
        )
        return ("{" + json.dumps(key) + ":" + payload + "}").encode()
    if case == "duplicate-replay-key":
        return (
            "{"
            + json.dumps(key)
            + ":"
            + json.dumps(recorded)
            + ","
            + json.dumps(key)
            + ":"
            + json.dumps(entry)
            + "}"
        ).encode()
    if case == "contradictory-provenance":
        recorded["model"] = "synthetic"
        return json.dumps({key: recorded}).encode()
    if case in {"answer-pairs-recorded-first", "answer-pairs-recorded-last"}:
        answer = entry["answers"][answer_name]
        pairs = [[name, value] for name, value in answer.items() if name != "provenance"]
        provenance_pairs = [
            ["provenance", recorded["answers"][answer_name]["provenance"]],
            ["provenance", answer["provenance"]],
        ]
        if case == "answer-pairs-recorded-last":
            provenance_pairs.reverse()
        entry["answers"][answer_name] = pairs + provenance_pairs
        return json.dumps({key: entry}).encode()
    if case == "synthetic-answer-pairs":
        entry["answers"][answer_name] = list(entry["answers"][answer_name].items())
        return json.dumps({key: entry}).encode()
    if case == "provenance-pairs":
        answer = entry["answers"][answer_name]
        answer["provenance"] = list(answer["provenance"].items())
        return json.dumps({key: entry}).encode()
    if case == "invalid-answer":
        entry["answers"] = {}
        return json.dumps({key: entry}).encode()
    if case == "invalid-replay-key":
        return json.dumps({"unknown": entry}).encode()
    if case == "nonfinite-metadata":
        entry["usage"] = {"input_tokens": float("nan")}
        return json.dumps({key: entry}).encode()
    raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "truncated-recording",
        "nonobject-recording",
        "recorded",
        "invalid-utf8",
        "duplicate-model",
        "duplicate-source",
        "duplicate-replay-key",
        "contradictory-provenance",
        "answer-pairs-recorded-first",
        "answer-pairs-recorded-last",
        "synthetic-answer-pairs",
        "provenance-pairs",
        "invalid-answer",
        "invalid-replay-key",
        "nonfinite-metadata",
    ],
)
def test_unverified_response_evidence_requires_explicit_force(tmp_path, case):
    copy, script = _disposable_generator(tmp_path)
    responses = copy / "fixtures" / "responses.json"
    canonical = responses.read_bytes()
    before = _evidence_bytes(case, canonical)
    responses.write_bytes(before)
    inputs = copy / "fixtures" / "inputs.jsonl"
    labels = copy / "fixtures" / "labels.jsonl"
    expected_inputs, expected_labels = inputs.read_bytes(), labels.read_bytes()
    inputs.write_bytes(b"corrupted")
    labels.write_bytes(b"corrupted")

    refused = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert refused.returncode != 0
    assert "recorded or unverified" in refused.stderr and "--force" in refused.stderr
    assert responses.read_bytes() == before
    assert inputs.read_bytes() == expected_inputs
    assert labels.read_bytes() == expected_labels

    forced = subprocess.run(
        [sys.executable, str(script), "--force"], capture_output=True, text=True
    )
    assert forced.returncode == 0, forced.stderr
    assert responses.read_bytes() == canonical


def test_valid_synthetic_responses_regenerate_without_force(tmp_path):
    copy, script = _disposable_generator(tmp_path)
    responses = copy / "fixtures" / "responses.json"
    canonical = responses.read_bytes()
    # A harmless whitespace change proves ordinary regeneration actually replaces the file.
    responses.write_bytes(b"\n" + canonical)
    regenerated = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert regenerated.returncode == 0, regenerated.stderr
    assert responses.read_bytes() == canonical


@pytest.mark.parametrize("error", [PermissionError, FileNotFoundError])
def test_response_read_failure_is_preserved_until_force(tmp_path, monkeypatch, error):
    copy, script = _disposable_generator(tmp_path)
    responses = copy / "fixtures" / "responses.json"
    canonical = responses.read_bytes()
    before = _evidence_bytes("recorded", canonical)
    responses.write_bytes(before)
    module = load_module_at(script, "response_read_failure_generator")
    read_text = Path.read_text

    def failed_read(path, *args, **kwargs):
        if path == responses:
            raise error("mocked response evidence read failure")
        return read_text(path, *args, **kwargs)

    # Mock the failure; filesystem permission behavior varies with the test account.
    monkeypatch.setattr(Path, "read_text", failed_read)
    monkeypatch.setattr(sys, "argv", [str(script)])
    with pytest.raises(SystemExit, match="recorded or unverified.*--force"):
        module.main()
    assert responses.read_bytes() == before
    monkeypatch.setattr(sys, "argv", [str(script), "--force"])
    module.main()
    assert responses.read_bytes() == canonical
