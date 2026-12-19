"""The authoring script reproduces assets and never silently replaces recorded answers."""

import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import ImageDraw

from jev_cookbook import dump_responses

RECIPE = Path(__file__).resolve().parent.parent


def generator(path):
    spec = importlib.util.spec_from_file_location("recipe78_generator_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def copy_generator(tmp_path):
    target = tmp_path / "recipe"
    target.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (target / name).write_bytes((RECIPE / name).read_bytes())
    shutil.copytree(RECIPE / "assets", target / "assets")
    return target


def run_generator(target, *args):
    return subprocess.run(
        [sys.executable, str(target / "build_fixtures.py"), *args], capture_output=True, text=True
    )


def test_generator_reproduces_every_fixture_and_scan(tmp_path):
    target = copy_generator(tmp_path)
    result = run_generator(target)
    assert result.returncode == 0, result.stderr
    for folder in ("fixtures", "assets"):
        actual = {p.name: p.read_bytes() for p in (target / folder).iterdir()}
        expected = {p.name: p.read_bytes() for p in (RECIPE / folder).iterdir()}
        assert actual == expected
    assert (target / "assets-manifest.json").read_bytes() == (
        RECIPE / "assets-manifest.json"
    ).read_bytes()


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX umask")
def test_generated_text_uses_process_umask(tmp_path):
    target = copy_generator(tmp_path)
    manifest = target / "assets-manifest.json"
    manifest.write_text("stale manifest", encoding="utf-8")
    manifest.chmod(0o640)
    result = subprocess.run(
        [sys.executable, str(target / "build_fixtures.py")],
        capture_output=True,
        text=True,
        umask=0o007,
    )
    assert result.returncode == 0, result.stderr
    assert stat.S_IMODE(manifest.stat().st_mode) == 0o640
    for name in ("inputs.jsonl", "labels.jsonl", "responses.json"):
        assert stat.S_IMODE((target / "fixtures" / name).stat().st_mode) == 0o660


def test_regenerating_text_outputs_preserves_other_links(tmp_path):
    target = copy_generator(tmp_path)
    paths = ("assets-manifest.json", "fixtures/inputs.jsonl", "fixtures/labels.jsonl")
    (target / "fixtures").mkdir()
    prior = tmp_path / "previous.txt"
    prior.write_bytes(b"previous synthetic text")
    for name in paths:
        try:
            (target / name).hardlink_to(prior)
        except (OSError, NotImplementedError):
            pytest.skip("creating hard links is unavailable")

    result = run_generator(target)
    assert result.returncode == 0, result.stderr
    assert prior.read_bytes() == b"previous synthetic text"
    for name in paths:
        assert (target / name).read_bytes() == (RECIPE / name).read_bytes()


def test_responses_use_exact_recorder_serialization(tmp_path):
    target = copy_generator(tmp_path)
    module = generator(target / "build_fixtures.py")
    responses = module.build_responses(module.ROWS, target)
    assert (RECIPE / "fixtures" / "responses.json").read_text("utf-8") == dump_responses(responses)


def test_identical_synthetic_responses_are_left_in_place(tmp_path):
    target = copy_generator(tmp_path)
    first = run_generator(target)
    assert first.returncode == 0, first.stderr
    path = target / "fixtures" / "responses.json"
    before = path.stat()
    again = run_generator(target)
    assert again.returncode == 0, again.stderr
    after = path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_recorded_guard_preserves_answers_but_regenerates_inputs_and_labels(tmp_path):
    target = copy_generator(tmp_path)
    first = run_generator(target)
    assert first.returncode == 0, first.stderr
    path = target / "fixtures" / "responses.json"
    data = json.loads(path.read_text("utf-8"))
    next(iter(data.values()))["model"] = "jev-1.14.0"
    path.write_text(json.dumps(data), encoding="utf-8")
    protected_bytes = path.read_bytes()
    for name in ("inputs.jsonl", "labels.jsonl"):
        (target / "fixtures" / name).write_text("broken", encoding="utf-8")
    refused = run_generator(target)
    assert refused.returncode != 0 and "--force" in refused.stderr and "recorded" in refused.stderr
    assert path.read_bytes() == protected_bytes
    for name in ("inputs.jsonl", "labels.jsonl"):
        assert (target / "fixtures" / name).read_bytes() == (
            RECIPE / "fixtures" / name
        ).read_bytes()
    forced = run_generator(target, "--force")
    assert forced.returncode == 0, forced.stderr
    assert path.read_bytes() == (RECIPE / "fixtures" / "responses.json").read_bytes()


def test_response_guard_rechecks_after_rendering(tmp_path, monkeypatch):
    target = copy_generator(tmp_path)
    first = run_generator(target)
    assert first.returncode == 0, first.stderr
    module = generator(target / "build_fixtures.py")
    path = target / "fixtures" / "responses.json"
    data = json.loads(path.read_text("utf-8"))
    next(iter(data.values()))["model"] = "jev-1.14.0"
    recorded = json.dumps(data).encode("utf-8")
    original_dump = module.dump_responses

    def finish_recording(responses):
        text = original_dump(responses)
        path.write_bytes(recorded)
        return text

    monkeypatch.setattr(sys, "argv", [str(target / "build_fixtures.py")])
    monkeypatch.setattr(module, "dump_responses", finish_recording)
    with pytest.raises(SystemExit, match="recorded or malformed responses"):
        module.main()
    assert path.read_bytes() == recorded
    assert {file.name for file in path.parent.iterdir()} == {
        "inputs.jsonl",
        "labels.jsonl",
        "responses.json",
    }


def test_malformed_response_file_is_also_protected(tmp_path):
    target = copy_generator(tmp_path)
    assert run_generator(target).returncode == 0
    path = target / "fixtures" / "responses.json"
    path.write_text("{broken", encoding="utf-8")
    refused = run_generator(target)
    assert refused.returncode != 0 and path.read_text("utf-8") == "{broken"


@pytest.mark.parametrize(
    "data", [{"key": {"model": "synthetic"}}, {"key": {"model": "synthetic", "answers": {}}}]
)
def test_structurally_malformed_response_is_protected(tmp_path, data):
    target = copy_generator(tmp_path)
    module = generator(target / "build_fixtures.py")
    path = target / "fixtures" / "responses.json"
    path.parent.mkdir()
    path.write_text(json.dumps(data), encoding="utf-8")
    assert module.protected(target)


def test_duplicate_response_keys_are_protected(tmp_path):
    target = copy_generator(tmp_path)
    module = generator(target / "build_fixtures.py")
    path = target / "fixtures" / "responses.json"
    path.parent.mkdir()
    source = RECIPE / "fixtures" / path.name
    key, response = next(iter(json.loads(source.read_text(encoding="utf-8")).items()))
    entry = json.dumps({key: response})[1:-1]
    path.write_text("{" + entry + "," + entry + "}", encoding="utf-8")
    assert module.protected(target)


@pytest.mark.parametrize("link_folder", [False, True])
def test_force_preserves_symlink_targets(tmp_path, link_folder):
    target = copy_generator(tmp_path)
    backup = tmp_path / "backup"
    backup.mkdir()
    response = backup / "responses.json"
    response.write_bytes(b"fixture backup")
    folder = target / "fixtures"
    try:
        if link_folder:
            folder.symlink_to(backup, target_is_directory=True)
        else:
            folder.mkdir()
            (folder / response.name).symlink_to(response)
    except (OSError, NotImplementedError):
        pytest.skip("creating symlinks is unavailable")
    refused = run_generator(target, "--force")
    assert refused.returncode != 0
    assert "refusing to write" in refused.stderr
    assert response.read_bytes() == b"fixture backup"


def test_rendered_text_contains_application_content_without_fixture_metadata(monkeypatch):
    module = generator(RECIPE / "build_fixtures.py")
    text_drawn = []
    original_text = ImageDraw.ImageDraw.text

    def capture_text(draw, xy, text, *args, **kwargs):
        text_drawn.append(text)
        return original_text(draw, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture_text)
    for ident, _split, kind, layout, situation, *_ in module.ROWS:
        module.render(kind, layout, situation, module.DOCUMENTS[ident])
    visible_text = "\n".join(text_drawn)
    for row in module.ROWS:
        assert not re.search(rf"\b{re.escape(row[0])}\b", visible_text)
    assert not re.search(
        r"\b(?:validation|test|demo|sample|demonstration|fixture|split|"
        r"standard|shifted|clipped|normal|faint|decoy|absent|duplicate|gold|label)\b",
        visible_text,
        re.IGNORECASE,
    )
    assert {f"Form {number}" for number, *_ in module.DOCUMENTS.values()} <= set(text_drawn)
    assert {"PURCHASE APPROVAL", "Approver", "Witness", "APPROVED"} <= set(text_drawn)


@pytest.mark.parametrize(("new_id", "new_split"), [("t73", "test"), ("d73", "demo")])
def test_changing_id_and_split_preserves_pixels_when_visual_content_is_fixed(
    tmp_path, monkeypatch, new_id, new_split
):
    module = generator(RECIPE / "build_fixtures.py")
    row = module.ROWS[0]
    monkeypatch.setitem(module.DOCUMENTS, new_id, module.DOCUMENTS[row[0]])
    before, gold_before, _ = module.fixture_parts(row, tmp_path)
    renamed = (new_id, new_split, *row[2:])
    after, gold_after, _ = module.fixture_parts(renamed, tmp_path)
    assert before == after
    assert gold_before == gold_after
    assert len(list((tmp_path / "assets").iterdir())) == 1
