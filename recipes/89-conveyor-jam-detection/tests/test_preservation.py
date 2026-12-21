"""The explicit --preserve-all-on-refusal mode protects unknown response evidence.

The writer assertions go through dump_responses, the public API. This explicit mode validates
response evidence and all image bytes before any writes. It is a preflight guarantee, not a
filesystem transaction. Default CLI behavior remains covered by the exact canonical scaffold
tests. Negative controls use disposable copies only.
"""

import copy
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from jev_cookbook import dump_responses, synthetic_images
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
        p.relative_to(RECIPE).as_posix() for p in (RECIPE / "assets").iterdir()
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


def first_sequence(module):
    """The first row's asset file names, so no test hardcodes a row."""
    return [f"{module.ROWS[0][0]}-{i}.png" for i in range(module.N_FRAMES)]


def copy_assets(folder, *names):
    (folder / "assets").mkdir(exist_ok=True)
    for name in names:
        shutil.copyfile(RECIPE / "assets" / name, folder / "assets" / name)


def recompressed(picture):
    """Save the picture again at compression level 1: the same RGB pixels in other PNG bytes."""
    with Image.open(io.BytesIO(picture.read_bytes())) as original:
        buffer = io.BytesIO()
        original.save(buffer, format="PNG", compress_level=1)
    picture.write_bytes(buffer.getvalue())
    return buffer.getvalue()


def test_equal_pixels_in_other_bytes_keep_the_file_and_hash_the_selected_bytes(
    tmp_path, monkeypatch
):
    """A scratch copy of one actual row, with a noncanonical environment forced so the result
    does not depend on the Pillow running the test. The retained bytes are the bytes in the
    folder, the manifest hash describes them, nothing is rewritten and each file is read once."""
    folder = copy_generator(tmp_path)
    module = load_module_at(folder / "build_fixtures.py", "conveyor_generator_equal_pixels")
    names = first_sequence(module)
    copy_assets(folder, *names)
    picture = folder / "assets" / names[0]
    committed = picture.read_bytes()
    planted = recompressed(picture)
    assert planted != committed
    assert synthetic_images.png_pixels_equal(planted, committed)
    manifest = {
        e["path"]: e
        for e in json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))["assets"]
    }
    monkeypatch.setattr(synthetic_images, "bytes_are_canonical", lambda: False)
    reads = []
    real_read_bytes = Path.read_bytes

    def counting_read_bytes(self):
        if self.parent.name == "assets":
            reads.append(self.name)
        return real_read_bytes(self)

    def refused_write_bytes(self, data):
        raise AssertionError(f"unexpected write of {self}")

    with monkeypatch.context() as guard:
        guard.setattr(Path, "read_bytes", counting_read_bytes)
        guard.setattr(Path, "write_bytes", refused_write_bytes)
        entries = {e["path"]: e for e in module.build_assets(module.ROWS[:1])}
    assert sorted(reads) == names
    assert picture.read_bytes() == planted
    first = f"assets/{names[0]}"
    assert entries[first]["sha256"] == hashlib.sha256(planted).hexdigest()
    assert entries[first]["sha256"] != manifest[first]["sha256"]
    assert {**entries[first], "sha256": manifest[first]["sha256"]} == manifest[first]
    for name in names[1:]:
        assert entries[f"assets/{name}"] == manifest[f"assets/{name}"]

    # Explicit replacement still writes the script's own serialization and hashes it.
    replaced = {e["path"]: e for e in module.build_assets(module.ROWS[:1], overwrite=True)}
    buffer = io.BytesIO()
    module.draw_frame(**manifest[first]["parameters"]).save(buffer, format="PNG")
    assert picture.read_bytes() == buffer.getvalue()
    assert replaced[first]["sha256"] == hashlib.sha256(buffer.getvalue()).hexdigest()


@pytest.mark.parametrize(
    ("case", "canonical", "reason"),
    [
        ("same pixels, other bytes", True, "canonical encoder"),
        ("different picture", False, "pixels differ"),
        ("unreadable committed bytes", False, "cannot be read as an image"),
    ],
)
def test_a_refused_picture_leaves_the_earlier_files_unwritten(
    tmp_path, monkeypatch, case, canonical, reason
):
    """Refusal comes after the first frame was prepared and before any write, so that frame,
    absent from the folder, is not created and every existing file keeps its bytes."""
    folder = copy_generator(tmp_path)
    module = load_module_at(folder / "build_fixtures.py", "conveyor_generator_late_refusal")
    names = first_sequence(module)
    copy_assets(folder, *names[1:])
    later = folder / "assets" / names[-1]
    if case == "different picture":
        Image.new("RGB", (module.WIDTH, module.HEIGHT), "white").save(later)
    elif case == "unreadable committed bytes":
        later.write_bytes(b"not a png")
    else:
        recompressed(later)
    monkeypatch.setattr(synthetic_images, "bytes_are_canonical", lambda: canonical)
    before = snapshot(folder)
    with pytest.raises(ValueError, match="--overwrite-assets") as refused:
        module.build_assets(module.ROWS[:1])
    assert reason in str(refused.value)
    assert not (folder / "assets" / names[0]).exists()
    assert snapshot(folder) == before


def test_an_unreadable_committed_path_is_a_clear_refusal(tmp_path):
    folder = copy_generator(tmp_path)
    module = load_module_at(folder / "build_fixtures.py", "conveyor_generator_unreadable")
    (folder / "assets" / first_sequence(module)[0]).mkdir(parents=True)
    before = snapshot(folder)
    with pytest.raises(ValueError, match="cannot read assets/"):
        module.build_assets(module.ROWS[:1])
    assert snapshot(folder) == before


def test_main_writes_lf_text_where_the_default_newline_is_crlf_on_windows(tmp_path, monkeypatch):
    """Windows writes CRLF for a text file unless the call sets newline="\\n". Simulate that
    default, then run main(): every generated text file must still be the committed bytes."""
    folder = copy_generator(tmp_path)
    shutil.copytree(RECIPE / "assets", folder / "assets")
    module = load_module_at(folder / "build_fixtures.py", "conveyor_generator_crlf")
    real_write_text = Path.write_text

    def windows_write_text(self, data, encoding=None, errors=None, newline=None):
        if newline is None:
            data, newline = data.replace("\n", "\r\n"), "\n"
        return real_write_text(self, data, encoding=encoding, errors=errors, newline=newline)

    monkeypatch.setattr(Path, "write_text", windows_write_text)
    probe = tmp_path / "probe.txt"
    probe.write_text("a\n", encoding="utf-8")
    assert probe.read_bytes() == b"a\r\n"
    probe.write_text("a\n", encoding="utf-8", newline="\n")
    assert probe.read_bytes() == b"a\n"
    monkeypatch.setattr(sys, "argv", [str(folder / "build_fixtures.py")])
    module.main()
    for name in ("inputs.jsonl", "labels.jsonl", "responses.json"):
        generated, committed = (root / "fixtures" / name for root in (folder, RECIPE))
        assert generated.read_bytes() == committed.read_bytes()
    assert (folder / "assets-manifest.json").read_bytes() == (
        RECIPE / "assets-manifest.json"
    ).read_bytes()
