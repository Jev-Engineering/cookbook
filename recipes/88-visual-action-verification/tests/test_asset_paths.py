"""Fixture paths stay in the recipe for request, baseline and display preparation.

All outside-root targets here are generated test images in pytest's disposable directory.
Spies stop any escaping open before file bytes are read, including in negative controls.
"""

import ast
import copy
import json
import os
from pathlib import Path

import pytest
from PIL import Image

from jev_cookbook import load_helpers
from jev_cookbook.vision import AssetPathError

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


@pytest.fixture
def scene(tmp_path):
    root = tmp_path / "recipe"
    (root / "assets").mkdir(parents=True)
    Image.new("RGB", (512, 384), (200, 200, 200)).save(root / "assets" / "plain.png")
    outside = tmp_path / "outside.png"
    Image.new("RGB", (512, 384), (100, 100, 100)).save(outside)
    (root / "assets" / "escape.png").symlink_to(outside)
    (root / "assets" / "internal.png").symlink_to("plain.png")
    return root, outside


ACTION = {"id": "act-paths", "intent": "tick_task", "timestamp_seconds": 0.4}


def fields(path):
    return {
        "action": dict(ACTION),
        "frames": [{"timestamp_seconds": t, "path": path} for t in (0.0, 1.0, 2.0)],
    }


def call_reader(reader, item, root):
    if reader == "request":
        return helpers.build_request(item, root)
    if reader == "baseline":
        return helpers.baseline_features(item, root)
    return helpers.prepare_display_frames(item, root)


def deny_escaping_opens(monkeypatch, root):
    """Detect an attempted escaping read without opening its synthetic target."""
    opened = []
    path_open = Path.open
    image_open = Image.open

    def guard(path):
        if isinstance(path, (str, os.PathLike)):
            resolved = Path(path).resolve()
            assert resolved.is_relative_to(root.resolve()), "attempted out-of-root synthetic read"
            opened.append(resolved)

    def guarded_path_open(path, *args, **kwargs):
        guard(path)
        return path_open(path, *args, **kwargs)

    def guarded_image_open(path, *args, **kwargs):
        guard(path)
        return image_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(Image, "open", guarded_image_open)
    return opened


@pytest.mark.parametrize("reader", ["request", "baseline", "display"])
@pytest.mark.parametrize("escape", ["absolute", "parent", "symlink"])
def test_rejects_escaping_paths_before_an_external_open(scene, monkeypatch, reader, escape):
    root, outside = scene
    path = {"absolute": str(outside), "parent": "../outside.png", "symlink": "assets/escape.png"}[
        escape
    ]
    item = fields(path)
    before = copy.deepcopy(item)
    opened = deny_escaping_opens(monkeypatch, root)
    with pytest.raises(AssetPathError):
        call_reader(reader, item, root)
    assert item == before
    assert opened == []


@pytest.mark.parametrize("reader", ["request", "baseline", "display"])
def test_rejects_absolute_paths_even_when_the_target_is_inside(scene, monkeypatch, reader):
    root, _outside = scene
    opened = deny_escaping_opens(monkeypatch, root)
    with pytest.raises(AssetPathError):
        call_reader(reader, fields(str(root / "assets" / "plain.png")), root)
    assert opened == []


@pytest.mark.parametrize("reader", ["request", "baseline", "display"])
@pytest.mark.parametrize(
    "path", ["assets/plain.png", "assets/../assets/plain.png", "assets/internal.png"]
)
def test_legitimate_in_recipe_paths_succeed(scene, monkeypatch, reader, path):
    root, _outside = scene
    item = fields(path)
    before = copy.deepcopy(item)
    opened = deny_escaping_opens(monkeypatch, root)
    result = call_reader(reader, item, root)
    assert item == before
    assert opened
    if reader == "request":
        assert len(result[0]["frames"]) == 3
        assert len(result[2]) == 1
    elif reader == "baseline":
        assert result == (0.0, 0.0)
    else:
        assert [row["timestamp_seconds"] for row in result] == [0.0, 1.0, 2.0]
        assert all(row["image"].size == (512, 384) for row in result)


@pytest.mark.parametrize("reader", ["request", "baseline", "display"])
def test_escaping_unsampled_path_is_validated_with_the_full_source(scene, monkeypatch, reader):
    root, _outside = scene
    item = fields("assets/plain.png")
    item["frames"] = [{"timestamp_seconds": t, "path": "assets/plain.png"} for t in (0, 1, 1.5, 2)]
    item["frames"][2]["path"] = "assets/escape.png"
    deny_escaping_opens(monkeypatch, root)
    with pytest.raises(AssetPathError):
        call_reader(reader, item, root)


def test_notebook_display_calls_the_tested_preparation_helper():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    state = next(cell for cell in notebook["cells"] if cell["id"] == "state")
    tree = ast.parse("".join(state["source"]))
    show = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "show_frames"
    )
    calls = [node for node in ast.walk(show) if isinstance(node, ast.Call)]
    assert any(ast.unparse(node.func) == "helpers.prepare_display_frames" for node in calls)
    assert all(ast.unparse(node.func) != "Image.open" for node in calls)


def test_display_preparation_returns_detached_copies_of_full_and_sampled_frames(scene):
    root, _outside = scene
    item = fields("assets/plain.png")
    item["frames"] = [
        {"timestamp_seconds": t, "path": "assets/plain.png"} for t in (0.0, 1.0, 1.5, 2.0)
    ]
    full = helpers.prepare_display_frames(item, root, sampled=False)
    sampled = helpers.prepare_display_frames(item, root)
    assert [row["timestamp_seconds"] for row in full] == [0.0, 1.0, 1.5, 2.0]
    assert [row["timestamp_seconds"] for row in sampled] == [0.0, 1.0, 2.0]
    assert all(row["image"].getpixel((0, 0)) == (200, 200, 200) for row in full)
    full[0]["image"].putpixel((0, 0), (1, 2, 3))
    assert sampled[0]["image"].getpixel((0, 0)) == (200, 200, 200)
