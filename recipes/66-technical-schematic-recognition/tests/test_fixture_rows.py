"""The fixture builder checks its own rows: a bad answer row, an unknown shape and a crop that does
not show what its row says all fail naming the row, the gold labels follow from what was drawn
and what the crop shows, and ``build_responses`` reuses the keys it is given."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

from jev_cookbook import Provenance, dump_responses
from jev_cookbook.fixtures import load_inputs, load_responses
from jev_cookbook.synthetic_images import bytes_are_canonical, pixels_sha256

RECIPE = Path(__file__).resolve().parent.parent
SCRIPT = RECIPE / "build_fixtures.py"


def load_module_at(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_bad_answer_row_raises_naming_the_row():
    module = load_module_at(SCRIPT, "recipe66_build_fixtures_for_test_answers")
    good = ("x1", "test", "S-9", "resistor", None, "clean", 0, 9, ("resistor", 60, "capacitor", 20))
    assert module.answers_for(good, module.Provenance.synthetic())
    for bad in (
        ("resistor", 60, "nope", 20),  # runner-up not an option
        ("nope", 60, "capacitor", 20),  # top not an option
        ("resistor", 60, "resistor", 20),  # the same option twice
        ("resistor", 20, "capacitor", 60),  # weights out of order
        ("resistor", 40, "capacitor", 40),  # a tie
        ("capacitor", 1, "unknown", 0),  # below the implicit weight of other options
        ("resistor", 60, "capacitor", 1.5),  # a fractional weight
    ):
        with pytest.raises(ValueError, match="x1"):
            module.answers_for(good[:-1] + (bad,), module.Provenance.synthetic())


def test_an_unknown_shape_raises_naming_it():
    module = load_module_at(SCRIPT, "recipe66_build_fixtures_for_test_shape")
    bad = ("x2", "test", "S-9", "zzzzz", None, "clean", 0, 9, ("resistor", 60, "capacitor", 20))
    with pytest.raises(ValueError, match="zzzzz"):
        module.parameters_of(bad)
    with pytest.raises(ValueError, match="zzzzz"):
        module.shape_geometry("zzzzz")


def test_every_legend_shape_draws_the_parts_its_symbol_names():
    module = load_module_at(SCRIPT, "recipe66_build_fixtures_for_test_parts")
    for symbol in module.helpers.LEGEND:
        assert module.SHAPES[symbol.name] == (symbol.layout, symbol.body)
    unlisted = set(module.SHAPES) - {symbol.name for symbol in module.helpers.LEGEND}
    assert unlisted == {"battery", "inductor", "diode"}
    for shape in unlisted:
        layout, body = module.SHAPES[shape]
        assert module.helpers.gold_label({"layout": layout, "body": body}) == "unknown"


def test_gold_labels_follow_the_shape_and_the_cut():
    module = load_module_at(SCRIPT, "recipe66_build_fixtures_for_test_gold")
    legend = {symbol.name for symbol in module.helpers.LEGEND}
    labels = {
        row["id"]: row["label"]
        for row in map(json.loads, (RECIPE / "fixtures" / "labels.jsonl").open(encoding="utf-8"))
    }
    for row in module.ROWS:
        if row[1] == "demo":
            continue
        ident, shape, cut = row[0], row[3], row[4]
        if shape not in legend or (cut == "body" and shape != "ground"):
            expected = "unknown"
        else:
            expected = shape
        assert labels[ident] == expected, ident
    cuts = {(row[3], row[4]) for row in module.ROWS}
    assert {("ground", "body"), ("resistor", "lead"), ("junction", "body")} <= cuts


def test_a_crop_that_does_not_show_what_its_row_says_raises():
    module = load_module_at(SCRIPT, "recipe66_build_fixtures_for_test_visible")
    row = next(r for r in module.ROWS if r[4] == "body" and r[3] == "resistor")
    whole = (*row[:4], None, *row[5:])
    assert module.visible_of(whole) == {"layout": "inline", "body": "zigzag"}
    lead = (*row[:4], "lead", *row[5:])
    assert module.visible_of(lead)["body"] == "zigzag"
    original = module.proposed_window
    module.proposed_window = lambda shape, cut: original(shape, None)
    try:
        with pytest.raises(ValueError, match=row[0]):
            module.visible_of(row)
    finally:
        module.proposed_window = original


def test_every_crop_redraws_from_its_manifest_parameters():
    module = load_module_at(SCRIPT, "recipe66_build_fixtures_for_test_manifest")
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["assets"]) == len(module.ROWS)
    for entry in manifest["assets"]:
        assert entry["generator"] == "build_fixtures.py:draw_crop"
        parameters = entry["parameters"]
        canvas = module.draw_crop(**parameters)
        committed = (RECIPE / entry["path"]).read_bytes()
        if bytes_are_canonical():
            assert canvas.png() == committed, entry["path"]
        else:
            # Outside the pinned encoder the PNG bytes may differ; the decoded pixels decide
            # (docs/synthetic-images.md).
            assert pixels_sha256(canvas.png()) == pixels_sha256(committed), entry["path"]


def test_build_responses_uses_the_keys_it_is_given():
    module = load_module_at(SCRIPT, "recipe66_build_fixtures_for_test_keys")
    keys = [f"k{index}" for index in range(len(module.ROWS))]
    assert list(module.build_responses(module.ROWS, keys)) == keys


def test_main_draws_each_picture_once_for_the_check_and_the_writer(tmp_path, monkeypatch):
    module = load_module_at(SCRIPT, "recipe66_build_fixtures_for_test_draw_once")
    (tmp_path / "build_fixtures.py").write_text(
        SCRIPT.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr("sys.argv", ["build_fixtures.py"])
    drawn = []
    real_draw = module.draw_crop
    monkeypatch.setattr(
        module, "draw_crop", lambda **kwargs: drawn.append(kwargs["seed"]) or real_draw(**kwargs)
    )
    monkeypatch.setattr(module, "build_inputs_and_labels", lambda rows: ([], []))
    monkeypatch.setattr(module, "build_responses", lambda rows, keys=None: {})
    module.main()
    assert len(drawn) == len(module.ROWS)
    assert len(set(drawn)) == len(drawn)


def _module(name, tmp_path, monkeypatch):
    module = load_module_at(SCRIPT, name)
    monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr("sys.argv", ["build_fixtures.py"])
    return module


def test_invalid_answer_aborts_before_fixture_generation(tmp_path, monkeypatch):
    module = _module("recipe66_build_fixtures_for_test_invalid_answer", tmp_path, monkeypatch)
    first, *rest = module.ROWS
    invalid = (*first[:-1], ("capacitor", 1, "unknown", 0))
    monkeypatch.setattr(module, "ROWS", [invalid, *rest])
    monkeypatch.setattr("sys.argv", ["build_fixtures.py", "--overwrite-assets"])
    monkeypatch.setattr(
        module,
        "render_images",
        lambda rows: pytest.fail("images rendered before answer validation"),
    )
    with pytest.raises(ValueError, match="answer weights must be positive integers"):
        module.main()
    assert list(tmp_path.rglob("*")) == []


def test_a_duplicate_ident_raises_naming_both_rows_before_any_file_is_written(
    tmp_path, monkeypatch
):
    module = _module("recipe66_build_fixtures_for_test_dup_ident", tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ROWS", [*module.ROWS, module.ROWS[0]])
    with pytest.raises(ValueError, match=r"rows 0 and \d+ share the ident"):
        module.main()
    assert list(tmp_path.rglob("*")) == []


def test_two_rows_with_one_replay_key_raise_naming_both_rows(tmp_path, monkeypatch):
    module = _module("recipe66_build_fixtures_for_test_dup_key", tmp_path, monkeypatch)
    first = module.ROWS[0]
    twin = (first[0] + "-twin", *first[1:])  # a new ident that draws the very same picture
    monkeypatch.setattr(module, "ROWS", [first, twin])
    with pytest.raises(ValueError, match="draw the same picture") as caught:
        module.main()
    assert first[0] in str(caught.value) and twin[0] in str(caught.value)
    assert list(tmp_path.rglob("*")) == []
    # The key checks themselves, for callers that never go through main.
    with pytest.raises(ValueError, match="same replay key"):
        module.build_responses([first, twin], ["k", "k"])
    with pytest.raises(ValueError, match="same replay key"):
        module._check_distinct_keys([first, twin], ["k", "k"])


def test_a_mismatching_crop_leaves_a_missing_crop_unwritten(tmp_path, monkeypatch):
    module = _module("recipe66_build_fixtures_for_test_preflight", tmp_path, monkeypatch)
    (tmp_path / "build_fixtures.py").write_text(
        SCRIPT.read_text(encoding="utf-8"), encoding="utf-8"
    )
    rows = module.ROWS[:2]
    monkeypatch.setattr(module, "ROWS", rows)
    # Every file present and right except: one crop missing, one crop holding other pixels.
    module.write_images(rows, False)
    missing = tmp_path / module.crop_path(rows[0][0])
    missing.unlink()
    bad = tmp_path / module.crop_path(rows[1][0])
    other = module.draw_crop(**module.parameters_of(module.ROWS[0]))
    other.write(tmp_path, module.crop_path(rows[1][0]), overwrite=True)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.png")}
    with pytest.raises(SystemExit, match="nothing else was written"):
        module.main()
    assert not missing.exists()
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.png")} == before
    assert bad.exists()


@pytest.mark.parametrize(
    "contents",
    [None, b"{", b"[]", b"{}", b"\xff", b'{"' + b"a" * 64 + b'":{"model":"synthetic"}}'],
    ids=[
        "unreadable",
        "invalid-json",
        "non-object",
        "empty",
        "invalid-utf8",
        "invalid-synthetic-result",
    ],
)
def test_default_regeneration_preserves_invalid_existing_responses(tmp_path, monkeypatch, contents):
    module = _module("recipe66_build_fixtures_for_test_response_protection", tmp_path, monkeypatch)
    (tmp_path / "build_fixtures.py").write_bytes(SCRIPT.read_bytes())
    monkeypatch.setattr(module, "ROWS", module.ROWS[:1])
    monkeypatch.setattr(module.helpers, "ROOT", tmp_path)

    responses = tmp_path / "fixtures" / "responses.json"
    responses.parent.mkdir()
    unreadable = contents is None
    if unreadable:
        contents = (RECIPE / "fixtures" / "responses.json").read_bytes()
    responses.write_bytes(contents)
    read_bytes = Path.read_bytes

    def simulate_unreadable(path):
        if unreadable and path == responses:
            raise PermissionError("simulated unreadable fixture")
        return read_bytes(path)

    with monkeypatch.context() as attempt:
        attempt.setattr(Path, "read_bytes", simulate_unreadable)
        with pytest.raises(SystemExit, match="cannot be validated as synthetic.*--force"):
            module.main()
        assert read_bytes(responses) == contents

        attempt.setattr("sys.argv", ["build_fixtures.py", "--overwrite-assets"])
        with pytest.raises(SystemExit, match=r"refusing --overwrite-assets.*cannot be validated"):
            module.main()
        assert read_bytes(responses) == contents


def test_regeneration_protects_valid_recorded_provenance_until_forced(tmp_path, monkeypatch):
    module = _module("recipe66_build_fixtures_for_test_recorded", tmp_path, monkeypatch)
    (tmp_path / "build_fixtures.py").write_bytes(SCRIPT.read_bytes())
    monkeypatch.setattr(module, "ROWS", [next(row for row in module.ROWS if row[1] == "test")])
    monkeypatch.setattr(module.helpers, "ROOT", tmp_path)
    module.main()

    responses = tmp_path / "fixtures" / "responses.json"
    synthetic = responses.read_bytes()
    data = json.loads(synthetic)
    (sample,) = load_inputs(tmp_path)
    key = sample.replay_keys[0]
    provenance = Provenance.recorded("test-model", "2026-01-01").to_dict()
    data[key]["model"] = provenance["model"]
    for answer in data[key]["answers"].values():
        answer["provenance"] = provenance
    responses.write_text(dump_responses(data), encoding="utf-8", newline="\n")
    assert load_responses(tmp_path)[key] == data[key]
    recorded = responses.read_bytes()

    with pytest.raises(SystemExit, match="it holds a recorded response.*--force"):
        module.main()
    assert responses.read_bytes() == recorded

    monkeypatch.setattr("sys.argv", ["build_fixtures.py", "--force"])
    module.main()
    assert responses.read_bytes() == synthetic


@pytest.mark.parametrize(
    "path_kind",
    ["symlink", "dangling", "directory", "fifo", "uninspectable", "linked-parent", "file-parent"],
)
def test_force_refuses_unsafe_response_destinations(tmp_path, monkeypatch, path_kind):
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    module = _module("recipe66_build_fixtures_unsafe_destination", recipe, monkeypatch)
    monkeypatch.setattr("sys.argv", ["build_fixtures.py", "--force", "--overwrite-assets"])
    responses = recipe / "fixtures" / "responses.json"
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    target = outside / responses.name
    if path_kind != "dangling":
        target.write_bytes(b"synthetic sentinel outside the recipe")

    if path_kind in {"linked-parent", "file-parent"}:
        if path_kind == "linked-parent":
            responses.parent.symlink_to(outside, target_is_directory=True)
        else:
            responses.parent.write_bytes(b"synthetic parent sentinel")
        error = "its parent must be a real directory"
    else:
        responses.parent.mkdir()
        error = "not a regular file"
        if path_kind in {"symlink", "dangling"}:
            responses.symlink_to(target)
        elif path_kind == "directory":
            responses.mkdir()
        elif path_kind == "fifo":
            if not hasattr(os, "mkfifo"):
                pytest.skip("named pipes are unavailable on this platform")
            os.mkfifo(responses)
        else:
            responses.write_bytes(b"synthetic file whose metadata cannot be inspected")
            lstat = Path.lstat

            def simulate_uninspectable(path):
                if path == responses:
                    raise PermissionError("simulated lstat failure")
                return lstat(path)

            monkeypatch.setattr(Path, "lstat", simulate_uninspectable)
            error = "the path cannot be inspected"

    with pytest.raises(SystemExit, match=error):
        module.main()
    assert not (recipe / "assets").exists()
    if path_kind == "dangling":
        assert not target.exists()
    else:
        assert target.read_bytes() == b"synthetic sentinel outside the recipe"
    if path_kind == "uninspectable":
        assert responses.read_bytes() == b"synthetic file whose metadata cannot be inspected"
    if path_kind == "file-parent":
        assert responses.parent.read_bytes() == b"synthetic parent sentinel"


@pytest.mark.parametrize("flags", [[], ["--force"]], ids=["default", "force"])
@pytest.mark.parametrize(
    "output", ["assets-manifest.json", "fixtures/inputs.jsonl", "fixtures/labels.jsonl"]
)
def test_text_output_symlinks_are_refused(tmp_path, monkeypatch, flags, output):
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    module = _module("recipe66_build_fixtures_unsafe_text_output", recipe, monkeypatch)
    monkeypatch.setattr("sys.argv", ["build_fixtures.py", *flags])
    target = tmp_path / "sentinel"
    target.write_bytes(b"synthetic sentinel outside the recipe")
    path = recipe / output
    path.parent.mkdir(exist_ok=True)
    path.symlink_to(target)

    with pytest.raises(SystemExit, match="not a regular file"):
        module.main()
    assert target.read_bytes() == b"synthetic sentinel outside the recipe"
    assert path.is_symlink()
    assert not (recipe / "assets").exists()


def test_a_body_cut_leaves_none_of_an_inline_or_cross_body_in_the_crop():
    """A crop that kept part of a body (half a junction's dot) could still show what tells two
    symbols apart, so an inline or cross body cut removes the whole body; a ground symbol keeps
    the top of its bars, because its stem already names it."""
    module = load_module_at(SCRIPT, "recipe66_build_fixtures_for_test_body_cut")
    for row in module.ROWS:
        if row[4] != "body":
            continue
        _canvas, transform, body, _whole = module.crop_parts(**module.parameters_of(row))
        shown = module.helpers.visible_fraction(transform, body, module.SHEET)
        if module.SHAPES[row[3]][0] == "stem":
            assert 0.0 < shown < 1.0, row[0]
        else:
            assert shown == 0.0, row[0]
