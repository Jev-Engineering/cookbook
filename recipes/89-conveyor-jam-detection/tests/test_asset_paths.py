"""Fixture paths stay in the recipe for request and display preparation.

All outside-root targets here are generated test images in pytest's disposable directory.
Spies stop any escaping open before file bytes are read, including in negative controls.
"""

import copy
import os
from pathlib import Path

import pytest
from PIL import Image

from jev_cookbook import load_helpers
from jev_cookbook.vision import AssetPathError

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
READERS = ["request", "display"]


@pytest.fixture
def scene(tmp_path):
    root = tmp_path / "recipe"
    (root / "assets").mkdir(parents=True)
    Image.new("RGB", (400, 320), (200, 200, 200)).save(root / "assets" / "plain.png")
    outside = tmp_path / "outside.png"
    Image.new("RGB", (400, 320), (100, 100, 100)).save(outside)
    (root / "assets" / "escape.png").symlink_to(outside)
    (root / "assets" / "internal.png").symlink_to("plain.png")
    return root, outside


def fields(path):
    return {"frames": [{"timestamp_seconds": t, "path": path} for t in (0.0, 1.0, 2.0)]}


def call_reader(reader, item, root):
    if reader == "request":
        return helpers.build_request(item, root)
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


@pytest.mark.parametrize("reader", READERS)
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


@pytest.mark.parametrize("reader", READERS)
def test_rejects_absolute_paths_even_when_the_target_is_inside(scene, monkeypatch, reader):
    root, _outside = scene
    opened = deny_escaping_opens(monkeypatch, root)
    with pytest.raises(AssetPathError):
        call_reader(reader, fields(str(root / "assets" / "plain.png")), root)
    assert opened == []


@pytest.mark.parametrize("reader", READERS)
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
        assert set(result[1]) == {"blocked", "halted", "evidence"}
        assert len(result[2]) == 1
    else:
        assert [row["timestamp_seconds"] for row in result] == [0.0, 1.0, 2.0]
        assert all(row["image"].size == (400, 320) for row in result)


@pytest.mark.parametrize("reader", READERS)
def test_escaping_unsampled_path_is_validated_with_the_full_source(scene, monkeypatch, reader):
    root, _outside = scene
    item = {"frames": [{"timestamp_seconds": i / 2, "path": "assets/plain.png"} for i in range(5)]}
    item["frames"][1]["path"] = "assets/escape.png"
    deny_escaping_opens(monkeypatch, root)
    with pytest.raises(AssetPathError):
        call_reader(reader, item, root)


@pytest.mark.parametrize("reader", READERS)
def test_invalid_times_stop_a_reader_before_any_path_is_opened(scene, monkeypatch, reader):
    root, _outside = scene
    item = fields("assets/plain.png")
    item["frames"][2]["timestamp_seconds"] = 0.5
    opened = deny_escaping_opens(monkeypatch, root)
    with pytest.raises(ValueError, match="strictly increasing"):
        call_reader(reader, item, root)
    assert opened == []


def test_display_preparation_returns_detached_copies_of_full_and_sampled_frames(scene):
    root, _outside = scene
    item = {"frames": [{"timestamp_seconds": i / 2, "path": "assets/plain.png"} for i in range(5)]}
    full = helpers.prepare_display_frames(item, root, sampled=False)
    sampled = helpers.prepare_display_frames(item, root)
    assert [row["timestamp_seconds"] for row in full] == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert [row["timestamp_seconds"] for row in sampled] == [0.0, 1.0, 2.0]
    assert all(row["image"].getpixel((0, 0)) == (200, 200, 200) for row in full)
    full[0]["image"].putpixel((0, 0), (1, 2, 3))
    assert sampled[0]["image"].getpixel((0, 0)) == (200, 200, 200)


def test_display_preparation_of_a_committed_example_matches_its_sampled_frames():
    demo = {
        "frames": [
            {"timestamp_seconds": 8.0 + i * 0.35, "path": f"assets/d01-{i}.png"} for i in range(5)
        ]
    }
    shown = helpers.prepare_display_frames(demo, RECIPE)
    assert [row["timestamp_seconds"] for row in shown] == [
        frame["timestamp_seconds"] for frame in helpers.sample_frames(demo)
    ]
    assert all(row["image"].mode == "RGB" and row["image"].size == (400, 320) for row in shown)
