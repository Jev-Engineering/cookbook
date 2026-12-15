"""Disposable negative controls for the recipe-local evidence preservation gate."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jev_cookbook import dump_responses

RECIPE = Path(__file__).resolve().parent.parent


def module_at(path):
    spec = importlib.util.spec_from_file_location("recipe53_preservation_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bad_inventory(kind, canonical):
    if kind == "invalid_utf8":
        return b"\xff\xfe\x80"
    if kind == "truncated":
        return canonical[:80]
    if kind == "nonobject":
        return b"[]\n"
    if kind == "empty":
        return b"{}\n"
    if kind == "nesteddepth":
        return b"[" * 3000 + canonical + b"]" * 3000
    if kind == "recorded_string":
        return b'"unverified recorded response material"'
    data = json.loads(canonical)
    key = next(iter(data))
    name = next(iter(data[key]["answers"]))
    if kind in ("answer-pairs-recorded-first", "answer-pairs-recorded-last"):
        answer = data[key]["answers"][name]
        pairs = [[field, value] for field, value in answer.items() if field != "provenance"]
        provenances = [
            ["provenance", {"source": "recorded", "model": "jev-1.13.0", "date": "2026-01-01"}],
            ["provenance", answer["provenance"]],
        ]
        if kind == "answer-pairs-recorded-last":
            provenances.reverse()
        data[key]["answers"][name] = pairs + provenances
        return json.dumps(data).encode()
    if kind == "synthetic-answer-pairs":
        data[key]["answers"][name] = list(data[key]["answers"][name].items())
        return json.dumps(data).encode()
    if kind == "provenance-pairs":
        answer = data[key]["answers"][name]
        answer["provenance"] = list(answer["provenance"].items())
        return json.dumps(data).encode()
    if kind == "duplicate_top":
        entry = json.dumps(data[key])
        return ('{"' + key + '":' + entry + ',"' + key + '":' + entry + "}").encode()
    if kind == "duplicate_nested":
        return canonical.replace(
            b'"model": "synthetic"', b'"model": "jev-1.13.0", "model": "synthetic"', 1
        )
    if kind == "duplicate_source":
        return canonical.replace(
            b'"source": "synthetic"', b'"source": "synthetic", "source": "synthetic"', 1
        )
    if kind == "nonfinite":
        return canonical.replace(b'"noul": 0.02', b'"noul": NaN', 1)
    if kind == "conflicting_provenance":
        answer = next(iter(data[key]["answers"].values()))
        answer["provenance"] = {"source": "recorded", "model": "jev-1.13.0", "date": "2026-01-01"}
    if kind == "bad_replay_key":
        data["unverified"] = data.pop(key)
    if kind == "unknown_source":
        next(iter(data[key]["answers"].values()))["provenance"]["source"] = "unverified"
    if kind == "synthetic_recorded_metadata":
        next(iter(data[key]["answers"].values()))["provenance"]["model"] = "jev-1.13.0"
    if kind == "invalid_result":
        data[key] = []
    return (json.dumps(data) + "\n").encode()


@pytest.mark.parametrize(
    "kind",
    (
        "invalid_utf8",
        "truncated",
        "nonobject",
        "empty",
        "duplicate_top",
        "duplicate_nested",
        "duplicate_source",
        "nonfinite",
        "conflicting_provenance",
        "bad_replay_key",
        "unknown_source",
        "synthetic_recorded_metadata",
        "invalid_result",
        "nesteddepth",
        "recorded_string",
        "answer-pairs-recorded-first",
        "answer-pairs-recorded-last",
        "synthetic-answer-pairs",
        "provenance-pairs",
    ),
)
def test_unverified_inventory_is_preserved_until_force(tmp_path, kind):
    copy = tmp_path / "53-semantic-feature-discovery"
    copy.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (copy / name).write_bytes((RECIPE / name).read_bytes())
    script = copy / "build_fixtures.py"
    command = [sys.executable, str(script)]
    first = subprocess.run(command, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    response = copy / "fixtures/responses.json"
    canonical = response.read_bytes()
    corrupted = bad_inventory(kind, canonical)
    assert corrupted != canonical
    response.write_bytes(corrupted)
    expected_inputs = (copy / "fixtures/inputs.jsonl").read_bytes()
    expected_labels = (copy / "fixtures/labels.jsonl").read_bytes()
    (copy / "fixtures/inputs.jsonl").write_bytes(b"broken")
    (copy / "fixtures/labels.jsonl").write_bytes(b"broken")
    refused = subprocess.run(command, capture_output=True, text=True)
    assert refused.returncode != 0 and "--force" in refused.stderr
    assert response.read_bytes() == corrupted
    assert (copy / "fixtures/inputs.jsonl").read_bytes() == expected_inputs
    assert (copy / "fixtures/labels.jsonl").read_bytes() == expected_labels
    forced = subprocess.run([*command, "--force"], capture_output=True, text=True)
    assert forced.returncode == 0, forced.stderr
    assert response.read_bytes() == canonical


@pytest.mark.parametrize("read_error", (PermissionError, FileNotFoundError))
def test_unreadable_inventory_is_unverified_and_absence_is_distinct(
    tmp_path, monkeypatch, read_error
):
    copy = tmp_path / "53-semantic-feature-discovery"
    copy.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (copy / name).write_bytes((RECIPE / name).read_bytes())
    module = module_at(copy / "build_fixtures.py")
    (copy / "fixtures").mkdir()
    inventory = copy / "fixtures/responses.json"
    assert module._requires_force(inventory) is False
    canonical = dump_responses(module.build_responses(module.ROWS)).encode()
    inventory.write_bytes(canonical)
    assert module._requires_force(inventory) is False
    inventory.write_bytes(b"preserved evidence")
    original = Path.read_text

    def failed_read(path, *args, **kwargs):
        if path == inventory:
            raise read_error("injected read refusal")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", failed_read)
    assert module._requires_force(inventory) is True
    monkeypatch.setattr(sys, "argv", [str(copy / "build_fixtures.py")])
    with pytest.raises(SystemExit, match="--force"):
        module.main()
    assert inventory.read_bytes() == b"preserved evidence"
    inputs, labels = module.build_inputs_and_labels(module.ROWS)
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        assert (copy / "fixtures" / name).read_bytes() == "".join(
            json.dumps(r) + "\n" for r in rows
        ).encode()
    monkeypatch.setattr(sys, "argv", [str(copy / "build_fixtures.py"), "--force"])
    module.main()
    assert inventory.read_bytes() == canonical
