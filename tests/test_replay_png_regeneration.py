"""Recipes 93 and 100 keep their replay pictures across PNG encoders (docs/synthetic-images.md).

Both builders serialise pictures with Pillow's default encoder and choose the bytes to keep with
``synthetic_images.select_png_bytes``, which keeps only 8-bit RGB PNGs. The builder tests and the
write guard tests use temporary files. The direct selector and format checks work on bytes in
memory. A second encoding of a picture is made by ``_other_encoding``, which checks that its bytes
differ, so the cases also hold when the generator already compresses at the level a test asks for.
The paired manifest checks run each recipe's real manifest test from
``tests/test_contracts.py`` on private copies of its assets, inputs and manifest, and change one
picture in the copy.
"""

import builtins
import contextlib
import hashlib
import io
import json
import shutil
import zlib
from pathlib import Path

import pytest
from PIL import Image

from jev_cookbook import synthetic_images as si

from .module_loader import load_module_at

RECIPES = Path(__file__).resolve().parent.parent / "recipes"
BUILDERS = {
    "93": RECIPES / "93-image-grounded-bug-report-verification" / "build_fixtures.py",
    "100": RECIPES / "100-multimodal-agent-handoff-verification" / "build_fixtures.py",
}
SIGNATURE = b"\x89PNG\r\n\x1a\n"
JUNK = b"changed image bytes"


def _decoded(data):
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


def _save(image, form="PNG", **options):
    buffer = io.BytesIO()
    image.save(buffer, form, **options)
    return buffer.getvalue()


def _chunks(data):
    position, found = 8, []
    while position < len(data):
        size = int.from_bytes(data[position : position + 4], "big")
        found.append((data[position + 4 : position + 8], data[position + 8 : position + 8 + size]))
        position += 12 + size
    return found


def _join(chunks):
    return SIGNATURE + b"".join(
        len(body).to_bytes(4, "big") + name + body + zlib.crc32(name + body).to_bytes(4, "big")
        for name, body in chunks
    )


def _with_chunk(name, body):
    def edit(data):
        chunks = _chunks(data)
        chunks.insert(1, (name, body))
        return _join(chunks)

    return edit


def _idat_with_trailing_bytes(data):
    """Extra bytes after the zlib stream, inside the last IDAT, with a correct checksum."""
    chunks = _chunks(data)
    last = max(i for i, (name, _body) in enumerate(chunks) if name == b"IDAT")
    chunks[last] = (b"IDAT", chunks[last][1] + b"junk")
    return _join(chunks)


def _flip(data, index):
    return data[:index] + bytes([data[index] ^ 0xFF]) + data[index + 1 :]


def _one_pixel(data):
    image = _decoded(data)
    image.putpixel((0, 0), (1, 2, 3))
    return _save(image)


def _cropped(data):
    image = _decoded(data)
    return _save(image.crop((0, 0, image.width - 1, image.height)))


def _other_encoding(data, level=None):
    """Valid 8-bit RGB bytes for the pixels of ``data`` that differ from ``data``.

    The requested level comes first. A generator that already compresses at that level (or
    whatever the encoder was patched to) writes the same bytes, so the next setting is tried,
    and the result is checked rather than assumed.
    """
    image = _decoded(data)
    settings = [{"compress_level": level}] if level is not None else []
    settings += [{"compress_level": n} for n in (0, 1, 6, 9)]
    settings.append({"compress_level": 9, "optimize": True})
    for options in settings:
        other = _save(image, **options)
        if other != data:
            assert si.png_pixels_equal(other, data)
            return other
    raise AssertionError("no setting encodes these pixels differently from the drawn bytes")


def _transparent_rgba(data):
    """A valid 8-bit RGBA PNG, alpha zero everywhere, whose RGB conversion is the same pixels."""
    image = _decoded(data)
    alpha = Image.new("L", image.size, 0)
    return _save(Image.merge("RGBA", (*image.split(), alpha)))


def _rgb16(data):
    """A valid 16-bit RGB PNG whose high bytes are the 8-bit samples and whose low bytes differ.

    Pillow reads each 16-bit sample through its high byte, so the RGB conversion is unchanged.
    """
    image = _decoded(data)
    width, height = image.size
    raw, stride, rows = image.tobytes(), image.width * 3, []
    for y in range(height):
        row = raw[y * stride : (y + 1) * stride]
        wide = bytearray(2 * len(row))
        wide[0::2], wide[1::2] = row, b"\x5a" * len(row)
        rows.append(b"\x00" + bytes(wide))
    header = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([16, 2, 0, 0, 0])
    return _join([(b"IHDR", header), (b"IDAT", zlib.compress(b"".join(rows))), (b"IEND", b"")])


# Each edit turns the drawn bytes into a file that must never be kept. The first four keep the
# decoded pixels, so only the shared PNG contract can refuse them. The next two are valid PNGs
# that convert to the same RGB pixels, so only the 8-bit RGB rule of select_png_bytes can.
SAME_PIXELS = {
    "text_chunk": _with_chunk(b"tEXt", b"note\x00hidden"),
    "resolution_chunk": _with_chunk(b"pHYs", bytes(9)),
    "private_chunk": _with_chunk(b"ruSt", b"hidden"),
    "bytes_after_iend": lambda data: data + b"trailing bytes",
}
OTHER_FORMATS = {"transparent_rgba": _transparent_rgba, "rgb16_low_bytes": _rgb16}
SAME_PIXELS.update(OTHER_FORMATS)
REFUSED = {
    **SAME_PIXELS,
    "idat_trailing_bytes": _idat_with_trailing_bytes,
    "empty": lambda data: b"",
    "not_a_png": lambda data: JUNK,
    "jpeg": lambda data: _save(_decoded(data), "JPEG"),
    "truncated": lambda data: data[: len(data) // 2],
    "no_iend": lambda data: data[:-12],
    "bad_iend_checksum": lambda data: _flip(data, len(data) - 1),
    "corrupt_data": lambda data: _flip(data, len(data) // 2),
    "one_pixel": _one_pixel,
    "other_picture": lambda data: _save(Image.new("RGB", _decoded(data).size, "white")),
    "other_size": _cropped,
}


def _refuse_writing_opens(real):
    """``real`` open function that raises before opening for a write-capable mode.

    The file and mode are found the way ``open`` accepts them, positionally or by keyword.
    """

    def guarded(*args, **kwargs):
        file = kwargs.get("file", args[0] if args else None)
        mode = kwargs.get("mode", args[1] if len(args) > 1 else "r")
        if set(mode) & set("wax+"):
            raise AssertionError(f"unexpected write to {file}")
        return real(*args, **kwargs)

    return guarded


@contextlib.contextmanager
def no_writes(monkeypatch):
    """Reject write modes on ``builtins.open``, ``io.open`` and ``Path.open``, plus ``Path.write_bytes``.

    The guard also catches ``Path.write_text`` through ``Path.open``. Low-level calls such as
    ``os.open`` and ``os.write``, renames and file replacement fall outside its scope.
    """

    def refuse(self, *args, **kwargs):
        raise AssertionError(f"unexpected write to {self}")

    with monkeypatch.context() as patch:
        # Path.write_bytes always opens through Path.open, so it has its own trap too.
        patch.setattr(Path, "write_bytes", refuse)
        # All three openers need the same guard. builtins.open and io.open are one function under
        # two names, and patching one name leaves the other. Path.open does not look up io.open on
        # every Python. Python 3.14 calls io.open, but 3.10 calls an accessor function that
        # pathlib saved at import, so patching io.open never reaches it. Path.write_text opens
        # through Path.open, so this covers it on both.
        for owner in (builtins, io, Path):
            patch.setattr(owner, "open", _refuse_writing_opens(owner.open))
        yield


WRITE_MODES = ["w", "wb", "x", "a", "ab", "r+", "rb+", "w+", "a+"]


@pytest.mark.parametrize("mode", WRITE_MODES)
def test_no_writes_refuses_a_write_mode_before_opening(tmp_path, monkeypatch, mode):
    kept, absent = tmp_path / "kept.bin", tmp_path / "absent.bin"
    kept.write_bytes(b"kept")
    with no_writes(monkeypatch):
        # Looked up inside the patch. The unbound Path.open takes the path as its first argument.
        for opener in (open, io.open, Path.open):
            for path in (kept, absent):
                for args, kwargs in (((mode,), {}), ((), {"mode": mode})):
                    with pytest.raises(AssertionError, match="unexpected write"):
                        opener(path, *args, **kwargs)
    # Nothing was truncated, appended to or created, so each call failed before it opened.
    assert kept.read_bytes() == b"kept"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept.bin"]


@pytest.mark.parametrize("write", ["write_bytes", "write_text"])
def test_no_writes_refuses_path_write_helpers(tmp_path, monkeypatch, write):
    kept, absent = tmp_path / "kept.bin", tmp_path / "absent.bin"
    kept.write_bytes(b"kept")
    with no_writes(monkeypatch):
        for path in (kept, absent):
            with pytest.raises(AssertionError, match="unexpected write"):
                getattr(path, write)(b"new" if write == "write_bytes" else "new")
    assert kept.read_bytes() == b"kept"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept.bin"]


def test_no_writes_allows_reads_and_restores_writing_afterwards(tmp_path, monkeypatch):
    data, picture = tmp_path / "data.txt", tmp_path / "picture.png"
    data.write_bytes(b"data")
    picture.write_bytes(_save(Image.new("RGB", (2, 2), "white")))
    with no_writes(monkeypatch):
        for opener in (open, io.open, Path.open):
            with opener(data, "rb") as handle:
                assert handle.read() == b"data"
            with opener(data, mode="r") as handle:
                assert handle.read() == "data"
            with opener(data) as handle:
                assert handle.read() == "data"
        for opener in (open, io.open):
            with opener(file=data, mode="rb") as handle:
                assert handle.read() == b"data"
        assert data.read_bytes() == b"data" and data.read_text() == "data"
        with Image.open(picture) as image:
            assert image.size == (2, 2)
    data.write_bytes(b"later")
    for opener in (open, io.open, Path.open):
        with opener(data, "ab") as handle:
            handle.write(b"!")
    data.write_text("text")
    assert data.read_bytes() == b"text"


def _canonical(monkeypatch, value):
    monkeypatch.setattr(si, "bytes_are_canonical", lambda: value)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class Scratch:
    """A loaded builder aimed at an empty folder, with its first picture drawn but not saved."""

    def __init__(self, module, folder):
        module.HERE = folder
        self.module, self.folder, self.row = module, folder, module.ROWS[0]
        self.path = folder / module.fields_for(self.row)["screenshot"]
        self.good = module.image_bytes(self.row[0])

    def alternate(self, level):
        return _other_encoding(self.good, level)

    def commit(self, data):
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_bytes(data)

    def build(self, **options):
        return self.module.build_assets([self.row], **options)


@pytest.fixture(params=sorted(BUILDERS))
def scratch(request, tmp_path):
    return Scratch(load_module_at(BUILDERS[request.param], f"replay_png_{request.param}"), tmp_path)


def test_a_missing_picture_is_created_and_a_second_run_writes_nothing(scratch, monkeypatch):
    entries = scratch.build()
    assert scratch.path.read_bytes() == scratch.good
    assert entries[0]["sha256"] == _sha(scratch.good)
    with no_writes(monkeypatch):
        assert scratch.build() == entries


@pytest.mark.parametrize("canonical", [True, False])
def test_identical_bytes_are_kept_without_a_write(scratch, monkeypatch, canonical):
    _canonical(monkeypatch, canonical)
    scratch.commit(scratch.good)
    with no_writes(monkeypatch):
        assert scratch.build()[0]["sha256"] == _sha(scratch.good)


@pytest.mark.parametrize("canonical", [True, False])
@pytest.mark.parametrize("level", [0, 1])
def test_another_encoding_of_identical_rgb_follows_the_encoder_policy(
    scratch, monkeypatch, level, canonical
):
    alternate = scratch.alternate(level)
    assert alternate != scratch.good
    assert si.png_pixels_equal(alternate, scratch.good)
    _canonical(monkeypatch, canonical)
    scratch.commit(alternate)
    with no_writes(monkeypatch):
        if canonical:
            with pytest.raises(ValueError, match="--overwrite-assets"):
                scratch.build()
        else:
            assert scratch.build()[0]["sha256"] == _sha(alternate)
    assert scratch.path.read_bytes() == alternate


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_each_negative_control_is_refused_before_any_write(scratch, monkeypatch, name):
    _canonical(monkeypatch, False)  # the policy that keeps equal pixels, so the control must bite
    bad = REFUSED[name](scratch.good)
    assert bad != scratch.good
    if name in SAME_PIXELS:
        assert si.png_pixels_equal(bad, scratch.good)
    scratch.commit(bad)
    with no_writes(monkeypatch), pytest.raises(ValueError, match="--overwrite-assets"):
        scratch.build()
    assert scratch.path.read_bytes() == bad


def test_a_refused_picture_stops_the_batch_before_a_missing_one_is_created(scratch):
    module = scratch.module
    changed = scratch.folder / module.fields_for(module.ROWS[-1])["screenshot"]
    assert changed != scratch.path
    changed.parent.mkdir(exist_ok=True)
    changed.write_bytes(JUNK)
    with pytest.raises(ValueError, match="--overwrite-assets"):
        module.build_assets([scratch.row, module.ROWS[-1]])
    assert not scratch.path.exists()
    assert changed.read_bytes() == JUNK


@pytest.mark.parametrize("existing", ["unreadable", "other_encoding"])
def test_explicit_overwrite_writes_the_drawn_bytes_and_the_manifest_hashes_them(scratch, existing):
    old = JUNK if existing == "unreadable" else scratch.alternate(1)
    scratch.commit(old)
    entries = scratch.build(overwrite=True)
    assert old != scratch.good
    assert scratch.path.read_bytes() == scratch.good
    assert entries[0]["sha256"] == _sha(scratch.good)


def test_recipe_93_render_follows_the_same_policy(tmp_path, monkeypatch):
    module = load_module_at(BUILDERS["93"], "replay_png_93_render")
    row = module.ROWS[0]
    fields = module.fields_for(row)
    target = tmp_path / "assets" / "one.png"
    good = module.image_bytes(row[0])
    module.render(row, fields, target)
    assert target.read_bytes() == good

    alternate = _other_encoding(good, 1)
    assert alternate != good
    target.write_bytes(alternate)
    _canonical(monkeypatch, False)
    with no_writes(monkeypatch):
        module.render(row, fields, target)
    assert target.read_bytes() == alternate

    target.write_bytes(JUNK)
    with no_writes(monkeypatch), pytest.raises(ValueError, match="--overwrite-assets"):
        module.render(row, fields, target)
    module.render(row, fields, target, overwrite=True)
    assert target.read_bytes() == good
    with pytest.raises(ValueError, match="do not match"):
        module.render(row, {**fields, "description": "other"}, target)


def test_select_png_bytes_is_public_and_checks_the_regenerated_bytes_first():
    assert "select_png_bytes" in si.__all__
    tiny = _save(Image.new("RGB", (10, 10), "white"))
    with pytest.raises(ValueError) as caught:
        si.select_png_bytes(tiny, None, overwrite=True)
    assert not isinstance(caught.value, si.RegenerationMismatch)


def test_select_png_bytes_selects_without_writing(monkeypatch):
    good = si.login_screen(state="normal", seed=3).png()
    alternate = _other_encoding(good, 1)
    assert alternate != good
    assert si.select_png_bytes(good) == good
    assert si.select_png_bytes(good, good) == good
    assert si.select_png_bytes(good, JUNK, overwrite=True) == good
    _canonical(monkeypatch, False)
    assert si.select_png_bytes(good, alternate) == alternate
    _canonical(monkeypatch, True)
    with pytest.raises(si.RegenerationMismatch, match="canonical encoder"):
        si.select_png_bytes(good, alternate)
    with pytest.raises(si.RegenerationMismatch, match="recipe PNG contract"):
        si.select_png_bytes(good, JUNK)


# The selection API keeps only 8-bit RGB PNGs. These files are valid under the shared contract
# and decode to the very same RGB bytes, so equal pixels alone would have kept them.
FORMATS = {"transparent_rgba": (8, 6), "rgb16_low_bytes": (16, 2)}


@pytest.mark.parametrize("name", sorted(OTHER_FORMATS))
def test_other_formats_are_valid_pngs_that_convert_to_the_same_rgb_bytes(name):
    good = si.login_screen(state="normal", seed=3).png()
    other = OTHER_FORMATS[name](good)
    assert other != good
    assert tuple(other[24:26]) == FORMATS[name]
    assert tuple(good[24:26]) == (8, 2)
    si._validate_png_bytes(other)  # the shared structure, chunk, inflation and image checks
    assert si.png_pixels_equal(other, good)
    assert _decoded(other).tobytes() == _decoded(good).tobytes()


@pytest.mark.parametrize("canonical", [True, False])
@pytest.mark.parametrize("name", sorted(OTHER_FORMATS))
def test_select_png_bytes_refuses_a_retained_file_that_is_not_8_bit_rgb(
    monkeypatch, name, canonical
):
    good = si.login_screen(state="normal", seed=3).png()
    other = OTHER_FORMATS[name](good)
    _canonical(monkeypatch, canonical)
    with pytest.raises(si.RegenerationMismatch, match="8-bit RGB"):
        si.select_png_bytes(good, other)
    assert si.select_png_bytes(good, other, overwrite=True) == good


@pytest.mark.parametrize("canonical", [True, False])
@pytest.mark.parametrize("name", sorted(OTHER_FORMATS))
def test_select_png_bytes_refuses_regenerated_bytes_that_are_not_8_bit_rgb(
    monkeypatch, name, canonical
):
    good = si.login_screen(state="normal", seed=3).png()
    other = OTHER_FORMATS[name](good)
    _canonical(monkeypatch, canonical)
    for existing, overwrite in ((None, False), (None, True), (good, False), (good, True)):
        with pytest.raises(ValueError, match="8-bit RGB") as caught:
            si.select_png_bytes(other, existing, overwrite=overwrite)
        assert not isinstance(caught.value, si.RegenerationMismatch)
    with pytest.raises(ValueError, match="8-bit RGB"):
        si.select_png_bytes(other, other)


@pytest.mark.parametrize("canonical", [True, False])
@pytest.mark.parametrize("name", sorted(OTHER_FORMATS))
def test_a_retained_file_that_is_not_8_bit_rgb_is_refused_by_both_builders(
    scratch, monkeypatch, name, canonical
):
    other = OTHER_FORMATS[name](scratch.good)
    assert si.png_pixels_equal(other, scratch.good)
    _canonical(monkeypatch, canonical)
    scratch.commit(other)
    with no_writes(monkeypatch), pytest.raises(ValueError, match="--overwrite-assets") as caught:
        scratch.build()
    assert "8-bit RGB" in str(caught.value)
    assert scratch.path.read_bytes() == other


@pytest.mark.parametrize("name", sorted(OTHER_FORMATS))
def test_explicit_overwrite_replaces_a_file_that_is_not_8_bit_rgb(scratch, name):
    other = OTHER_FORMATS[name](scratch.good)
    scratch.commit(other)
    entries = scratch.build(overwrite=True)
    assert scratch.path.read_bytes() == scratch.good
    assert entries[0]["sha256"] == _sha(scratch.good)


@pytest.mark.parametrize("canonical", [True, False])
@pytest.mark.parametrize("committed", ["missing", "drawn", "same_pixels_other_encoding"])
@pytest.mark.parametrize("name", sorted(OTHER_FORMATS))
def test_drawn_bytes_that_are_not_8_bit_rgb_are_refused_by_both_builders(
    scratch, monkeypatch, name, committed, canonical
):
    other = OTHER_FORMATS[name](scratch.good)
    assert si.png_pixels_equal(other, scratch.good)
    monkeypatch.setattr(scratch.module, "image_bytes", lambda ident: other)
    _canonical(monkeypatch, canonical)
    kept = {"missing": None, "drawn": scratch.good}.get(committed)
    if committed == "same_pixels_other_encoding":
        kept = scratch.alternate(1)
    if kept is not None:
        scratch.commit(kept)
    for overwrite in (False, True):
        with no_writes(monkeypatch), pytest.raises(ValueError, match="8-bit RGB"):
            scratch.build(overwrite=overwrite)
        assert scratch.path.exists() == (kept is not None)
        if kept is not None:
            assert scratch.path.read_bytes() == kept


@pytest.mark.parametrize("key", sorted(BUILDERS))
def test_declared_manifest_check_rejects_only_the_16_bit_substitution(key, tmp_path, monkeypatch):
    """Run each recipe's real manifest test on a small private copy under a noncanonical encoder.

    The original and a valid second encoding pass. The 16-bit file has the same decoded pixels
    and its own digest, so only the header assertion can refuse it, and its message is matched.
    """
    recipe = BUILDERS[key].parent
    # Keep imported dependencies loaded. Removing NumPy after the first recipe would
    # make the second import fail when these two cases run on their own.
    check = load_module_at(recipe / "tests" / "test_contracts.py", f"manifest_{key}")
    (run_check,) = [v for k, v in vars(check).items() if k.startswith("test_declared_manifest")]
    assert callable(run_check)
    copy = tmp_path / "r"
    shutil.copytree(recipe / "assets", copy / "assets")
    (copy / "fixtures").mkdir()
    for name in ("assets-manifest.json", "fixtures/inputs.jsonl"):
        shutil.copy(recipe / name, copy / name)
    builder = check.builder()
    monkeypatch.setattr(check, "RECIPE", copy)
    monkeypatch.setattr(check, "builder", lambda: builder)
    monkeypatch.setattr(check, "bytes_are_canonical", lambda: False)

    manifest_file = copy / "assets-manifest.json"
    manifest = json.loads(manifest_file.read_text())
    entry = manifest["assets"][0]
    path = copy / entry["path"]
    original = path.read_bytes()

    def commit(data):
        path.write_bytes(data)
        entry["sha256"] = _sha(data)
        manifest_file.write_text(json.dumps(manifest))

    def run():
        with no_writes(monkeypatch):
            run_check()

    run()
    commit(_other_encoding(original))
    run()
    wide = _rgb16(original)
    assert tuple(wide[24:26]) == FORMATS["rgb16_low_bytes"]
    assert si.png_pixels_equal(wide, original)
    commit(wide)
    with pytest.raises(AssertionError, match="committed PNG is not 8-bit RGB"):
        run()
