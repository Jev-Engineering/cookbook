"""Disposable evidence-integrity regressions; no real recording or permission changes."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jev_cookbook import dump_responses

RECIPE = Path(__file__).resolve().parent.parent


def prepare(tmp_path):
    copy = tmp_path / "55-adaptive-model-routing"
    copy.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (copy / name).write_bytes((RECIPE / name).read_bytes())
    script = copy / "build_fixtures.py"
    spec = importlib.util.spec_from_file_location("recipe55_preservation_builder", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    folder = copy / "fixtures"
    folder.mkdir()
    canonical = dump_responses(module.build_responses(module.ROWS)).encode("utf-8")
    inputs, labels = module.build_inputs_and_labels(module.ROWS)
    expected = {
        "inputs.jsonl": "".join(json.dumps(row) + "\n" for row in inputs).encode(),
        "labels.jsonl": "".join(json.dumps(row) + "\n" for row in labels).encode(),
    }
    for name in expected:
        (folder / name).write_bytes(b"deliberately stale synthetic metadata")
    return script, module, folder / "responses.json", canonical, expected


def suspect_bytes(kind, canonical):
    synthetic = json.loads(canonical)
    key, entry = next(iter(synthetic.items()))
    recorded = json.loads(json.dumps(entry))
    recorded["model"] = "example-recorded-model"
    for answer in recorded["answers"].values():
        answer["provenance"] = {
            "source": "recorded",
            "model": "example-recorded-model",
            "date": "2026-01-01",
        }
    recorded_object = json.dumps({key: recorded}).encode()
    if kind == "recorded":
        return recorded_object
    if kind == "truncated-recorded":
        return recorded_object[:-1]
    if kind == "recorded-list":
        return json.dumps([recorded]).encode()
    if kind == "recorded-string":
        return json.dumps("recoverable recorded material: " + recorded_object.decode()).encode()
    if kind == "empty":
        return b""
    if kind == "undecodable":
        return b"\xff" + recorded_object
    if kind == "duplicate-result-model":
        raw = json.dumps({key: entry})
        return raw.replace(
            '"model": "synthetic"', '"model": "example-recorded-model", "model": "synthetic"', 1
        ).encode()
    if kind == "duplicate-provenance-source":
        raw = json.dumps({key: entry})
        return raw.replace(
            '"source": "synthetic"', '"source": "recorded", "source": "synthetic"', 1
        ).encode()
    if kind == "duplicate-identical-source":
        raw = json.dumps({key: entry})
        return raw.replace(
            '"source": "synthetic"', '"source": "synthetic", "source": "synthetic"', 1
        ).encode()
    if kind == "duplicate-replay-key":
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
    if kind == "contradictory-provenance":
        recorded["model"] = "synthetic"
        return json.dumps({key: recorded}).encode()
    if kind == "synthetic-with-recorded-metadata":
        entry["answers"]["tier"]["provenance"]["model"] = "example-recorded-model"
        return json.dumps({key: entry}).encode()
    if kind == "unknown-provenance":
        entry["answers"]["tier"]["provenance"]["source"] = "unverified"
        return json.dumps({key: entry}).encode()
    if kind in {"answer-pairs-recorded-first", "answer-pairs-recorded-last"}:
        answer = entry["answers"]["tier"]
        pairs = [[name, value] for name, value in answer.items() if name != "provenance"]
        provenance_pairs = [
            ["provenance", recorded["answers"]["tier"]["provenance"]],
            ["provenance", answer["provenance"]],
        ]
        if kind == "answer-pairs-recorded-last":
            provenance_pairs.reverse()
        entry["answers"]["tier"] = pairs + provenance_pairs
        return json.dumps({key: entry}).encode()
    if kind == "synthetic-answer-pairs":
        entry["answers"]["tier"] = list(entry["answers"]["tier"].items())
        return json.dumps({key: entry}).encode()
    if kind == "provenance-pairs":
        answer = entry["answers"]["tier"]
        answer["provenance"] = list(answer["provenance"].items())
        return json.dumps({key: entry}).encode()
    if kind == "invalid-result":
        return json.dumps({key: [recorded]}).encode()
    if kind == "invalid-replay-key":
        return json.dumps({"not-a-replay-key": entry}).encode()
    if kind == "non-json-number":
        return ("{" + json.dumps(key) + ": NaN}").encode()
    if kind == "excessive-nesting":
        return b"[" * 3000 + recorded_object + b"]" * 3000
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind",
    [
        "recorded",
        "truncated-recorded",
        "recorded-list",
        "recorded-string",
        "empty",
        "undecodable",
        "duplicate-result-model",
        "duplicate-provenance-source",
        "duplicate-identical-source",
        "duplicate-replay-key",
        "contradictory-provenance",
        "synthetic-with-recorded-metadata",
        "unknown-provenance",
        "answer-pairs-recorded-first",
        "answer-pairs-recorded-last",
        "synthetic-answer-pairs",
        "provenance-pairs",
        "invalid-result",
        "invalid-replay-key",
        "non-json-number",
        "excessive-nesting",
    ],
)
def test_unknown_or_recorded_response_bytes_are_preserved_until_explicit_force(tmp_path, kind):
    script, _, responses, canonical, expected = prepare(tmp_path)
    before = suspect_bytes(kind, canonical)
    responses.write_bytes(before)
    refused = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert refused.returncode != 0
    assert "recorded or unverified" in refused.stderr and "--force" in refused.stderr
    assert responses.read_bytes() == before
    # Existing contract: inputs/labels rewrite first; this is not directory atomicity.
    for name, data in expected.items():
        assert (responses.parent / name).read_bytes() == data
    forced = subprocess.run(
        [sys.executable, str(script), "--force"], capture_output=True, text=True
    )
    assert forced.returncode == 0, forced.stderr
    assert responses.read_bytes() == canonical


@pytest.mark.parametrize("existing", [False, True])
def test_absent_or_valid_synthetic_responses_regenerate_without_force(tmp_path, existing):
    script, _, responses, canonical, _ = prepare(tmp_path)
    if existing:
        # Valid synthetic evidence with different whitespace still permits replacement.
        responses.write_text(json.dumps(json.loads(canonical)), encoding="utf-8")
        assert responses.read_bytes() != canonical
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert responses.read_bytes() == canonical


@pytest.mark.parametrize("read_error", [PermissionError, FileNotFoundError])
def test_mocked_read_failure_preserves_bytes_and_force_does_not_need_to_read_them(
    tmp_path, monkeypatch, read_error
):
    script, module, responses, canonical, expected = prepare(tmp_path)
    before = suspect_bytes("recorded", canonical)
    responses.write_bytes(before)
    original = Path.read_text

    def unreadable(path, *args, **kwargs):
        if path == responses:
            raise read_error("offline mock read failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable)
    monkeypatch.setattr(sys, "argv", [str(script)])
    with pytest.raises(SystemExit, match="--force"):
        module.main()
    assert responses.read_bytes() == before
    for name, data in expected.items():
        assert (responses.parent / name).read_bytes() == data
    monkeypatch.setattr(sys, "argv", [str(script), "--force"])
    module.main()
    assert responses.read_bytes() == canonical
