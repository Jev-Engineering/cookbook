"""Tests for the opt-in capture of one recipe 83 search (record_search.py).

Every answer here is a synthetic DecisionResult written for the test and nothing is measured. The
backend is a local fake, so no network, key or live service is involved. Captures go to pytest
temporary folders and the tests check that the recipe folder is left as it was.
"""

import base64
import contextlib
import copy
import hashlib
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import stat
import types
from pathlib import Path

import pytest
from PIL import Image

from jev_cookbook import (
    Box,
    BoxAnswer,
    ChoiceAnswer,
    DecisionResult,
    Provenance,
    ReplayBackend,
    load_helpers,
    question_from_dict,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.fixtures import load_inputs, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
_spec = importlib.util.spec_from_file_location(
    "recipe83_record_search_for_the_tests", RECIPE / "record_search.py"
)
record_search = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(record_search)
BundleError = record_search.BundleError

INTERIOR = (132, 192, 172, 232)  # a coarse rectangle well inside tile_4, in its 640 x 480 pixels
CENTRE = {"left": 0.3, "top": 0.3, "right": 0.7, "bottom": 0.7}  # an interior close-up location


def tile_box(left, top, right, bottom):
    """A box on one 640 x 480 tile, from pixel edges."""
    width, height = helpers.TILE_SIZE
    return {
        "left": left / width,
        "top": top / height,
        "right": right / width,
        "bottom": bottom / height,
    }


def tile_result(choice, probability=0.9):
    others = [option for option in helpers.OPTIONS if option != choice]
    probabilities = {option: (1 - probability) / len(others) for option in others}
    probabilities[choice] = probability
    answer = ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())
    return DecisionResult({"tile": answer}, "synthetic")


def box_result(name, box, confidence):
    return DecisionResult({name: BoxAnswer(box, confidence, Provenance.synthetic())}, "synthetic")


class Fake:
    """A backend the caller supplies. It answers by question name and keeps every request."""

    def __init__(self, results, fail_after=None):
        self.results, self.fail_after, self.calls = results, fail_after, []

    def decide(self, state, questions, *, assets=None):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("offline failure")
        copied = {ref: dict(asset) for ref, asset in assets.items()}
        self.calls.append((copy.deepcopy(dict(state)), copied))
        return self.results[next(iter(questions))]


class Plants(Fake):
    """A backend that, once the capture has claimed its directory, puts someone else's file at
    ``path`` and then answers, or raises when ``fail`` is set."""

    def __init__(self, results, path, fail=False):
        super().__init__(results)
        self.path, self.fail = path, fail

    def decide(self, state, questions, *, assets=None):
        if not self.path.exists():
            self.path.write_bytes(b"theirs")
        if self.fail:
            raise RuntimeError("offline failure")
        return super().decide(state, questions, assets=assets)


def novel():
    """d01, tile_4, an interior coarse rectangle, then an interior location: three requests."""
    return Fake(
        {
            "tile": tile_result("tile_4"),
            "region": box_result("region", tile_box(*INTERIOR), 0.8),
            "location": box_result("location", CENTRE, 0.9),
        }
    )


def encoded(image, level):
    """``image`` as PNG bytes at another compression level: the same pixels, other bytes."""
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=level, optimize=False)
    return buffer.getvalue()


@contextlib.contextmanager
def encoder(monkeypatch, alternate):
    """Run with this machine's encoder, or with a lower compression level and the byte policy of
    a machine that is not canonical (docs/synthetic-images.md)."""
    with monkeypatch.context() as patch:
        if alternate:
            patch.setattr(si, "encode_png", lambda image: encoded(image.convert("RGB"), 1))
            patch.setattr(si, "bytes_are_canonical", lambda: False)
        yield


def committed():
    """The committed d01 example and its committed search, from the committed answers."""
    example = next(e for e in load_inputs(RECIPE) if e.id == "d01")
    backend = ReplayBackend.from_json(responses_path(RECIPE))
    return example, helpers.search(backend, example.fields["image"], 0.0, 0.0)


def saved(directory):
    return json.loads((directory / "bundle.json").read_text("ascii"))


def seal(bundle):
    """Recompute the digest the way the contract states it: SHA-256 of the compact ASCII JSON of
    every field but ``sha256``, in file order."""
    body = {name: value for name, value in bundle.items() if name != "sha256"}
    text = json.dumps(body, separators=(",", ":"), allow_nan=False)
    bundle["sha256"] = hashlib.sha256(text.encode("ascii")).hexdigest()


def edited(tmp_path, source, change, sealed=True):
    """A copy of ``source`` in a new folder with ``change(bundle)`` applied. The digest is
    recomputed, so a test of one invariant is not stopped by the integrity check first."""
    bundle = saved(source)
    change(bundle)
    if sealed:
        seal(bundle)
    target = tmp_path / f"edited-{sum(1 for _ in tmp_path.iterdir())}"
    target.mkdir()
    (target / "bundle.json").write_text(json.dumps(bundle, separators=(",", ":")), "ascii")
    return target


def snapshot():
    """Every file of the recipe folder with its size and time, bytecode caches left out."""
    return sorted(
        (path.relative_to(RECIPE).as_posix(), path.stat().st_size, path.stat().st_mtime_ns)
        for path in RECIPE.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """One capture of the novel search, shared by the tests that only read it."""
    directory = tmp_path_factory.mktemp("capture") / "d01"
    fake = novel()
    assert record_search.capture(fake, "d01", 0.0, 0.0, directory) == directory
    return directory, fake


# -- a close-up and a stop point that no committed search has ---------------------------------


def test_a_closeup_no_committed_search_cuts_is_kept_and_replayed_exactly(bundle):
    directory, fake = bundle
    example, found = committed()
    kept = saved(directory)
    assert [step["stage"] for step in kept["steps"]] == ["tiles", "region", "closeup"]
    assert len(fake.calls) == 3
    for step, (state, assets) in zip(kept["steps"], fake.calls, strict=True):
        assert list(step["state"].items()) == list(state.items())  # field names, in order
        assert list(step["assets"].items()) == list(assets.items())  # the exact bytes
        questions = helpers.build_questions()[step["stage"]]
        assert step["replay_key"] == replay_key(state, questions, assets=assets)
        # the saved questions are the ones the key hashes, in the same order and form
        assert step["questions"] == {name: q.to_dict() for name, q in questions.items()}
        rebuilt = {name: question_from_dict(data) for name, data in step["questions"].items()}
        assert replay_key(state, rebuilt, assets=assets) == step["replay_key"]
    assert [list(step["state"]) for step in kept["steps"]] == [
        ["tile_1", "tile_2", "tile_3", "tile_4"],
        ["tile"],
        ["closeup"],
    ]
    assert re.fullmatch(r"[0-9a-f]{64}", kept["sha256"])
    for step, name in zip(kept["steps"], ("tile", "region", "location"), strict=True):
        assert step["response"] == fake.results[name].to_dict()  # unaltered, provenance included
        assert step["response"]["answers"][name]["provenance"] == {
            "source": "synthetic",
            "model": None,
            "date": None,
        }
    again = record_search.replay(directory)
    assert list(again.requests) == fake.calls
    assert again.keys == tuple(step["replay_key"] for step in kept["steps"])
    # The tiles are the committed ones, so their requests keep the committed keys. The close-up is
    # a cut no committed search makes, so its crop and its request are new.
    closeup = again.search.closeup
    assert again.keys[:2] == tuple(example.replay_keys[:2])
    assert closeup.crop != found.closeup.crop
    left, top, right, bottom = closeup.crop
    assert left < INTERIOR[0] and top < INTERIOR[1] and right > INTERIOR[2] and bottom > INTERIOR[3]
    assert kept["geometry"]["closeup_crop"] == list(closeup.crop)
    assert not (RECIPE / helpers.derived_path(closeup.image)).exists()
    assert (RECIPE / helpers.derived_path(found.closeup.image)).is_file()
    assert again.keys[2] != example.replay_keys[2]
    assert all(again.keys[2] not in e.replay_keys for e in load_inputs(RECIPE))
    assert (again.search.result.kind, again.search.requests) == ("located", 3)
    # the profiles are those of the saved bytes
    (asset,) = fake.calls[2][1].values()
    assert again.search.request_bytes[2] == len(base64.b64decode(asset["data_base64"]))
    assert [profile.copies for profile in again.search.profiles] == [4, 1, 1]


def test_other_stop_points_are_kept_and_replayed(tmp_path):
    edge = Fake(
        {
            "tile": tile_result("tile_4"),
            "region": box_result("region", tile_box(1, 200, 40, 240), 0.8),
        }
    )
    absent = Fake({"tile": tile_result("no_match")})
    for name, fake, requests, reason in (
        ("edge", edge, 2, "the rectangle touches a tile edge inside the picture"),
        ("absent", absent, 1, "no tile shows the target"),
    ):
        record_search.capture(fake, "d01", 0.0, 0.0, tmp_path / name)
        again = record_search.replay(tmp_path / name)
        assert (len(fake.calls), len(again.keys), again.search.requests) == (requests,) * 3
        assert (again.search.result.kind, again.search.result.reason) == (
            "review" if name == "edge" else "absent",
            reason,
        )
        assert len(saved(tmp_path / name)["steps"]) == requests


def test_each_capture_replays_its_own_bytes_under_the_other_encoder(monkeypatch, tmp_path):
    runs = {}
    for name, alternate in (("canonical", False), ("alternate", True)):
        with encoder(monkeypatch, alternate):
            runs[name] = novel()
            record_search.capture(runs[name], "d01", 0.0, 0.0, tmp_path / name)
    (plain,), (other,) = (
        [base64.b64decode(a["data_base64"]) for a in runs[name].calls[2][1].values()]
        for name in runs
    )
    assert plain != other and si.png_pixels_equal(plain, other)
    for name, alternate in (("canonical", True), ("alternate", False)):
        with encoder(monkeypatch, alternate):
            again = record_search.replay(tmp_path / name)
        assert list(again.requests) == runs[name].calls  # the bytes that were captured
        assert again.keys == tuple(s["replay_key"] for s in saved(tmp_path / name)["steps"])
    plain_keys = record_search.replay(tmp_path / "canonical").keys
    other_keys = record_search.replay(tmp_path / "alternate").keys
    # only the close-up, which no saved file covers, depends on the encoder
    assert plain_keys[:2] == other_keys[:2] and plain_keys[2] != other_keys[2]


# -- evidence that is changed, missing or inconsistent is refused ------------------------------


def replace_png(bundle, data):
    """Put ``data`` in the close-up step, with its state field and reference made to agree."""
    step = bundle["steps"][2]
    (field,) = step["state"]
    asset = {"type": "image", "format": "png", "data_base64": base64.b64encode(data).decode()}
    reference = "image:sha256:" + hashlib.sha256(data).hexdigest()  # also for invalid bytes
    step["state"], step["assets"] = {field: reference}, {reference: asset}


def closeup_image(bundle):
    (asset,) = bundle["steps"][2]["assets"].values()
    return Image.open(io.BytesIO(base64.b64decode(asset["data_base64"])))


def swap_steps(bundle):
    bundle["steps"][0], bundle["steps"][1] = bundle["steps"][1], bundle["steps"][0]


def drop_image(bundle):
    bundle["steps"][2]["assets"].clear()


def change_key(bundle):
    step = bundle["steps"][2]
    step["replay_key"] = ("1" if step["replay_key"][0] == "0" else "0") + step["replay_key"][1:]


def malformed_answer(bundle):
    bundle["steps"][1]["response"]["answers"]["region"]["box"]["left"] = 2


def moved_answer(bundle):
    box = bundle["steps"][1]["response"]["answers"]["region"]["box"]
    box["left"] -= 0.05  # a valid answer that now leads to another close-up


def other_image(bundle):
    reference, asset = next(iter(bundle["steps"][0]["assets"].items()))
    bundle["steps"][2]["state"] = {"closeup": reference}
    bundle["steps"][2]["assets"] = {reference: asset}


def alpha_image(bundle):
    replace_png(bundle, encoded(closeup_image(bundle).convert("RGBA"), 9))


def truncated_image(bundle):
    (asset,) = bundle["steps"][2]["assets"].values()
    replace_png(bundle, base64.b64decode(asset["data_base64"])[:-20])


def recompressed_image(bundle):
    replace_png(bundle, encoded(closeup_image(bundle), 1))  # same pixels, key left as it was


def change(path, value):
    def apply(bundle):
        *parents, last = path
        for name in parents:
            bundle = bundle[name]
        bundle[last] = value(bundle[last]) if callable(value) else value

    return apply


def remove(name):
    return lambda bundle: bundle.pop(name)


CASES = {
    "steps in another order": (swap_steps, "must be stage"),
    "no steps": (change(("steps",), []), "from 1 to 3 steps"),
    "a missing image": (drop_image, "exactly the referenced images"),
    "a changed replay key": (change_key, "replay key"),
    "a malformed answer": (malformed_answer, "saved answer is invalid"),
    "an answer that leads to another cut": (moved_answer, "pixels of the cut"),
    "another image of the right kind": (other_image, "pixels of the cut"),
    "an image with an alpha channel": (alpha_image, "not a bounded RGB8 PNG"),
    "a truncated image": (truncated_image, "not a bounded RGB8 PNG"),
    "other compression under the old key": (recompressed_image, "replay key"),
    "changed geometry": (change(("geometry", "closeup_crop", 0), lambda x: x + 1), "geometry"),
    "a changed outcome": (change(("outcome", "kind"), "review"), "outcome"),
    "a changed board digest": (change(("board", "sha256"), lambda x: x[::-1]), "board path"),
    "another board": (change(("board", "path"), "assets/board-v01.png"), "board path"),
    "an unknown example": (change(("example",), "nope"), "not an example"),
    "another version": (change(("version",), 2), "unsupported bundle"),
    "an extra field": (change(("note",), "x"), "must hold exactly"),
    "a missing field": (remove("gates"), "must hold exactly"),
    "a changed question": (
        change(("steps", 0, "questions", "tile", "instructions"), "x"),
        "saved questions",
    ),
    "options in another order": (
        change(("steps", 0, "questions", "tile", "criteria"), lambda c: dict(reversed(c.items()))),
        "saved questions",
    ),
}

# State fields that are not the stage's own, in the order the search builds them.
BAD_FIELDS = {
    "a renamed field": change(("steps", 1, "state"), lambda s: {"other": s["tile"]}),
    "tiles in another order": change(("steps", 0, "state"), lambda s: dict(reversed(s.items()))),
    "an extra tile": change(("steps", 0, "state"), lambda s: {**s, "tile_5": s["tile_1"]}),
    "a missing tile": change(("steps", 0, "state"), lambda s: dict(list(s.items())[:3])),
    "a second close-up": change(("steps", 2, "state"), lambda s: {**s, "more": s["closeup"]}),
    "no fields": change(("steps", 2, "state"), {}),
}


@pytest.mark.parametrize("change_it, pattern", list(CASES.values()), ids=list(CASES))
def test_changed_missing_or_inconsistent_evidence_is_refused(bundle, tmp_path, change_it, pattern):
    directory, _fake = bundle
    before = (directory / "bundle.json").read_bytes()
    with pytest.raises(BundleError, match=pattern):
        record_search.replay(edited(tmp_path, directory, change_it))
    assert (directory / "bundle.json").read_bytes() == before  # nothing is rewritten


def test_a_changed_stop_point_is_refused(bundle, tmp_path):
    directory, _fake = bundle
    # a gate that now stops the search after the first request
    with pytest.raises(BundleError, match="stopped after 1 requests"):
        record_search.replay(edited(tmp_path, directory, change(("gates", "tile"), 1.0)))
    # a search that now needs a request the bundle does not hold
    with pytest.raises(BundleError, match="sends request 3"):
        record_search.replay(edited(tmp_path, directory, lambda b: b["steps"].pop()))


def test_a_partial_or_unreadable_capture_is_refused(bundle, tmp_path):
    directory, _fake = bundle
    text = (directory / "bundle.json").read_bytes()
    cut, stray, twice = tmp_path / "cut", tmp_path / "stray", tmp_path / "twice"
    for folder in (cut, stray, twice):
        folder.mkdir()
    (cut / "bundle.json").write_bytes(text[: len(text) // 2])
    (stray / "bundle.json").write_bytes(text)
    (stray / "bundle.json.part").write_bytes(b"{")
    (twice / "bundle.json").write_bytes(text.replace(b'"version":1', b'"version":1,"version":1'))
    refused = {cut: "not valid JSON", stray: "must hold only", twice: "duplicate"}
    for folder, pattern in refused.items():
        with pytest.raises(BundleError, match=pattern):
            record_search.replay(folder)
    (tmp_path / "empty").mkdir()
    with pytest.raises(BundleError, match="must hold only"):
        record_search.replay(tmp_path / "empty")
    with pytest.raises(BundleError, match="cannot be read"):
        record_search.replay(tmp_path / "missing")


def test_replay_uses_the_replay_backend_and_takes_only_a_directory(bundle, monkeypatch):
    directory, _fake = bundle
    asked = []

    class Spy(ReplayBackend):
        def decide(self, state, questions, *, assets=None):
            asked.append(list(questions))
            return super().decide(state, questions, assets=assets)

    monkeypatch.setattr(record_search, "ReplayBackend", Spy)
    record_search.replay(directory)
    assert asked == [["tile"], ["region"], ["location"]]
    assert list(inspect.signature(record_search.replay).parameters) == ["directory"]


ISOLATED = {  # edits that change no decision of the search
    "a tile gate that decides the same": change(("gates", "tile"), 0.5),
    "a box gate that decides the same": change(("gates", "box"), 0.5),
    "a confidence no rule reads": change(
        ("steps", 1, "response", "answers", "region", "confidence"), 0.7
    ),
    "a usage count": change(("steps", 0, "response", "usage", "input_tokens"), 5),
}


@pytest.mark.parametrize("change_it", list(ISOLATED.values()), ids=list(ISOLATED))
def test_an_edit_that_leaves_the_search_unchanged_still_breaks_the_digest(
    bundle, tmp_path, change_it
):
    directory, _fake = bundle
    with pytest.raises(BundleError, match="does not match its sha256"):
        record_search.replay(edited(tmp_path, directory, change_it, sealed=False))
    # The limit, stated as a test: the digest is no signature. The same edit with the digest
    # recomputed is accepted, and it still replays to the same search.
    again = record_search.replay(edited(tmp_path, directory, change_it))
    assert again.keys == record_search.replay(directory).keys
    assert again.search.result.kind == "located"


def test_the_digest_must_be_present_well_formed_and_right(bundle, tmp_path):
    directory, _fake = bundle
    wrong = change(("sha256",), lambda d: ("1" if d[0] == "0" else "0") + d[1:])
    for change_it, pattern in (
        (remove("sha256"), "must hold exactly"),
        (change(("sha256",), 5), "64 lowercase hex"),
        (change(("sha256",), "ABC"), "64 lowercase hex"),
        (wrong, "does not match its sha256"),
        (recompressed_image, "does not match its sha256"),  # an image edit alone is not enough
    ):
        with pytest.raises(BundleError, match=pattern):
            record_search.replay(edited(tmp_path, directory, change_it, sealed=False))


def test_state_fields_are_checked_before_any_image_is_decoded(bundle, tmp_path, monkeypatch):
    directory, _fake = bundle
    decoded = []
    real = record_search._png
    monkeypatch.setattr(record_search, "_png", lambda *args: decoded.append(args[1]) or real(*args))
    record_search.replay(directory)
    assert len(decoded) == 6  # the four tiles, the chosen tile and the close-up
    decoded.clear()
    for change_it in BAD_FIELDS.values():
        with pytest.raises(BundleError, match="state fields must be"):
            record_search.replay(edited(tmp_path, directory, change_it))
    assert decoded == []


def test_the_saved_questions_are_compared_with_the_current_ones(bundle, monkeypatch):
    directory, _fake = bundle
    monkeypatch.setattr(
        record_search.helpers, "region_question", lambda: Box(instructions="Another question.")
    )
    with pytest.raises(BundleError, match="saved questions"):  # before any key is compared
        record_search.replay(directory)


def test_a_complete_consistent_rewrite_is_not_detected(bundle, tmp_path):
    # The limit, stated as a test: a bundle has no signature and a replay key only hashes the
    # request. Images, references and key rewritten together, with the digest recomputed, are
    # accepted as the saved evidence.
    directory, _fake = bundle

    def rewrite(bundle):
        replace_png(bundle, encoded(closeup_image(bundle), 1))
        step = bundle["steps"][2]
        questions = helpers.build_questions()["closeup"]
        step["replay_key"] = replay_key(step["state"], questions, assets=step["assets"])

    again = record_search.replay(edited(tmp_path, directory, rewrite))
    assert again.keys[2] != saved(directory)["steps"][2]["replay_key"]


# -- capture never overwrites, never writes into the recipe and leaves nothing partial --------


def test_an_existing_target_is_refused_before_any_backend_call(tmp_path):
    taken, plain = tmp_path / "taken", tmp_path / "plain"
    taken.mkdir()
    (taken / "keep.txt").write_text("keep")
    plain.write_text("keep")
    targets = [taken, plain]
    for name, aim in (("link", taken), ("dangling", tmp_path / "nowhere")):
        try:
            (tmp_path / name).symlink_to(aim, target_is_directory=True)
        except OSError:  # this platform cannot make links, so there is no link to refuse
            continue
        targets.append(tmp_path / name)
    for target in targets:
        fake = novel()
        with pytest.raises(BundleError, match="already exists"):
            record_search.capture(fake, "d01", 0.0, 0.0, target)
        assert fake.calls == []
    assert [path.name for path in taken.iterdir()] == ["keep.txt"]
    assert (taken / "keep.txt").read_text() == plain.read_text() == "keep"
    assert not (tmp_path / "nowhere").exists()


def test_nothing_is_written_in_the_recipe_and_a_path_inside_it_is_refused(tmp_path):
    before = snapshot()
    for inside in (RECIPE / "new-capture", RECIPE / "tests" / "new-capture"):
        fake = novel()
        with pytest.raises(BundleError, match="outside the recipe"):
            record_search.capture(fake, "d01", 0.0, 0.0, inside)
        assert fake.calls == [] and not inside.exists()
    with pytest.raises(BundleError, match="outside the recipe"):
        record_search.replay(RECIPE / "assets")
    record_search.capture(novel(), "d01", 0.0, 0.0, tmp_path / "ok")
    record_search.replay(tmp_path / "ok")
    assert snapshot() == before
    assert [path.name for path in (tmp_path / "ok").iterdir()] == ["bundle.json"]


def test_a_failed_capture_leaves_no_directory(tmp_path):
    fake = novel()
    fake.fail_after = 1
    with pytest.raises(RuntimeError, match="offline failure"):
        record_search.capture(fake, "d01", 0.0, 0.0, tmp_path / "down")
    assert len(fake.calls) == 1 and not (tmp_path / "down").exists()
    fake = novel()
    with pytest.raises(ValueError, match="tile_gate"):
        record_search.capture(fake, "d01", 1.5, 0.0, tmp_path / "gate")
    with pytest.raises(BundleError, match="not an example"):
        record_search.capture(fake, "nope", 0.0, 0.0, tmp_path / "unknown")
    assert fake.calls == [] and not (tmp_path / "gate").exists()
    assert not (tmp_path / "unknown").exists()


@pytest.mark.parametrize("name", ["bundle.json", "bundle.json.part", "notes.txt"])
@pytest.mark.parametrize("fail", [False, True], ids=["answers", "raises"])
def test_a_name_that_appears_after_the_claim_is_left_alone(tmp_path, name, fail):
    target = tmp_path / "late"
    fake = Plants(novel().results, target / name, fail)
    error, pattern = (RuntimeError, "offline failure") if fail else (BundleError, "did not write")
    with pytest.raises(error, match=pattern):
        record_search.capture(fake, "d01", 0.0, 0.0, target)
    assert [path.name for path in target.iterdir()] == [name]
    assert (target / name).read_bytes() == b"theirs"


def test_exclusive_creation_is_the_last_guard(tmp_path, monkeypatch):
    target = tmp_path / "race"
    fake = Plants(novel().results, target / "bundle.json")
    # Only for this test, the listing that normally refuses first is made to miss the file.
    monkeypatch.setattr(record_search.os, "listdir", lambda path: [])
    with pytest.raises(BundleError, match="appeared first"):
        record_search.capture(fake, "d01", 0.0, 0.0, target)
    assert (target / "bundle.json").read_bytes() == b"theirs"


@pytest.mark.parametrize("theirs", [True, False], ids=["with a file", "empty"])
def test_a_directory_swapped_after_the_claim_is_neither_written_nor_removed(tmp_path, theirs):
    target = tmp_path / "swap"

    class Swap(Fake):
        def decide(self, state, questions, *, assets=None):
            if not self.calls:  # swap once, on the first decision only
                os.rename(target, tmp_path / "moved")
                target.mkdir()
                if theirs:
                    (target / "theirs.txt").write_bytes(b"theirs")
            return super().decide(state, questions, assets=assets)

    fake = Swap(novel().results)
    with pytest.raises(BundleError, match="no longer the one"):
        record_search.capture(fake, "d01", 0.0, 0.0, target)
    assert len(fake.calls) == 3  # all three answers were served, so the refusal is the write's
    assert [path.name for path in target.iterdir()] == (["theirs.txt"] if theirs else [])
    if theirs:
        assert (target / "theirs.txt").read_bytes() == b"theirs"
    assert list((tmp_path / "moved").iterdir()) == []


def test_a_failed_write_removes_only_the_file_it_created(tmp_path, monkeypatch):
    target = tmp_path / "disk"

    def full(descriptor):
        assert [path.name for path in target.iterdir()] == ["bundle.json"]  # created, then failing
        raise OSError("disk full")

    monkeypatch.setattr(record_search.os, "fsync", full)
    with pytest.raises(OSError, match="disk full"):
        record_search.capture(novel(), "d01", 0.0, 0.0, target)
    assert not target.exists()


class Tracked:
    """The os module as ``record_search`` sees it, noting the descriptor of the exclusive creation
    and the order of open, close and unlink. ``fstat`` or ``fdopen`` can be made to fail, and
    ``after_close`` runs once, right after the descriptor is really closed and before any cleanup
    check, for a test that changes the directory at that moment. The directory then holds no open
    descriptor, so a real rename works on every platform."""

    def __init__(self, fstat=None, fdopen=None, after_close=None):
        self.faults = {"fstat": fstat, "fdopen": fdopen}
        self.after_close = after_close
        self.opened, self.closed, self.events = [], [], []

    def __getattr__(self, name):
        return getattr(os, name)

    def open(self, path, flags, mode=0o777):
        descriptor = os.open(path, flags, mode)
        self.opened.append(descriptor)
        self.events.append("open")
        return descriptor

    def close(self, descriptor):
        self.closed.append(descriptor)
        self.events.append("close")
        os.close(descriptor)  # a second close of the same descriptor raises here
        if self.after_close:
            callback, self.after_close = self.after_close, None
            callback()

    def unlink(self, path):
        self.events.append("unlink")
        os.unlink(path)

    def fstat(self, descriptor):
        if self.faults["fstat"]:
            raise self.faults["fstat"]
        return os.fstat(descriptor)

    def fdopen(self, descriptor, *args, **kwargs):
        if self.faults["fdopen"]:
            raise self.faults["fdopen"]
        return os.fdopen(descriptor, *args, **kwargs)


@contextlib.contextmanager
def tracked(monkeypatch, **faults):
    """Install ``Tracked`` and, whatever the test finds, close any descriptor it left open."""
    seen = Tracked(**faults)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(record_search, "os", seen)
            yield seen
    finally:
        for descriptor in seen.opened:
            if descriptor not in seen.closed:
                with contextlib.suppress(OSError):
                    os.close(descriptor)


def assert_closed_once(seen):
    assert len(seen.opened) == 1 and seen.closed == seen.opened
    with pytest.raises(OSError):  # the descriptor is not open any more
        os.fstat(seen.opened[0])


def test_a_failing_fstat_closes_the_descriptor_and_removes_nothing(tmp_path, monkeypatch):
    target = tmp_path / "unidentified"
    with tracked(monkeypatch, fstat=OSError("fstat refused")) as seen:
        with pytest.raises(OSError, match="fstat refused"):
            record_search.capture(novel(), "d01", 0.0, 0.0, target)
    assert_closed_once(seen)
    assert seen.events == ["open", "close"]
    # The file cannot be identified as this capture's, so it is not removed, and the directory
    # that holds it stays too.
    assert [path.name for path in target.iterdir()] == ["bundle.json"]
    assert (target / "bundle.json").read_bytes() == b""


@pytest.mark.parametrize("swap", [False, True], ids=["same directory", "swapped directory"])
def test_a_failing_fdopen_closes_the_descriptor_before_the_file_is_removed(
    tmp_path, monkeypatch, swap
):
    target = tmp_path / "noopen"

    def swap_directory():
        os.rename(target, tmp_path / "moved")
        target.mkdir()
        (target / "theirs.txt").write_bytes(b"theirs")

    # The swap runs after the descriptor is closed and before the cleanup checks, because a
    # directory that holds an open descriptor cannot be renamed reliably on Windows.
    after = swap_directory if swap else None
    with tracked(monkeypatch, fdopen=OSError("fdopen refused"), after_close=after) as seen:
        with pytest.raises(OSError, match="fdopen refused"):
            record_search.capture(novel(), "d01", 0.0, 0.0, target)
    assert_closed_once(seen)
    if swap:  # another directory now: neither it nor its file is touched
        assert seen.events == ["open", "close"]
        assert [path.name for path in target.iterdir()] == ["theirs.txt"]
        assert (target / "theirs.txt").read_bytes() == b"theirs"
    else:  # the file is this capture's own, so it goes, after the close
        assert seen.events == ["open", "close", "unlink"]
        assert not target.exists()


def test_a_successful_write_closes_its_descriptor_once(tmp_path, monkeypatch):
    with tracked(monkeypatch) as seen:
        record_search.capture(novel(), "d01", 0.0, 0.0, tmp_path / "ok")
    assert_closed_once(seen)
    assert seen.events == ["open", "close"]
    assert record_search.replay(tmp_path / "ok").search.result.kind == "located"


def damage_closeup(root, board, closeup, content):
    path = root / helpers.derived_path(closeup.image)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def damage_board(root, board, closeup, content):
    (root / board).write_bytes(content)


@pytest.mark.parametrize(
    "damage, content, cause",
    [
        (damage_closeup, b"not a png", si.RegenerationMismatch),
        (damage_closeup, b"0" * (si.MAX_ASSET_BYTES + 1), si.RegenerationMismatch),
        (damage_board, b"0" * (si.MAX_ASSET_BYTES + 1), si.RegenerationMismatch),
        # A small file that is no image passes the size check and reaches ``image_asset``, which
        # raises a plain ValueError, not a RegenerationMismatch.
        (damage_board, b"not a png", ValueError),
    ],
    ids=[
        "corrupt saved close-up",
        "oversized saved close-up",
        "oversized board",
        "corrupt board",
    ],
)
def test_a_damaged_current_saved_fixture_is_a_bundle_error_with_its_cause(
    bundle, tmp_path, monkeypatch, damage, content, cause
):
    directory, _fake = bundle
    closeup = record_search.replay(directory).search.closeup
    board = next(e for e in load_inputs(RECIPE) if e.id == "d01").fields["image"]
    root = tmp_path / "private-recipe"  # a copy of what the search reads, never the real files
    (root / board).parent.mkdir(parents=True)
    shutil.copyfile(RECIPE / board, root / board)
    monkeypatch.setattr(record_search.helpers, "ROOT", root)
    damage(root, board, closeup, content)
    with pytest.raises(BundleError, match="not valid") as caught:
        record_search.replay(directory)
    assert isinstance(caught.value.__cause__, cause)
    if cause is ValueError:  # the original error itself, not the recipe's own subclass of it
        assert type(caught.value.__cause__) is ValueError
    assert [path.name for path in directory.iterdir()] == ["bundle.json"]


def test_a_bundle_error_from_the_board_is_not_wrapped(bundle, tmp_path, monkeypatch):
    directory, _fake = bundle
    root = tmp_path / "no-board"  # the board file is missing, which saved_bytes reports as None
    root.mkdir()
    monkeypatch.setattr(record_search.helpers, "ROOT", root)
    with pytest.raises(BundleError, match="is missing") as caught:
        record_search.replay(directory)
    assert caught.value.__cause__ is None


def test_an_unrelated_error_at_the_board_is_not_turned_into_a_bundle_error(bundle, monkeypatch):
    directory, _fake = bundle

    def broken(path):
        raise ZeroDivisionError("a programming error")

    monkeypatch.setattr(record_search.helpers, "load_picture", broken)
    with pytest.raises(ZeroDivisionError):
        record_search.replay(directory)


def test_an_unrelated_error_in_the_search_is_not_turned_into_a_bundle_error(bundle, monkeypatch):
    directory, _fake = bundle

    def broken(*args):
        raise ZeroDivisionError("a programming error")

    monkeypatch.setattr(record_search.helpers, "search", broken)
    with pytest.raises(ZeroDivisionError):
        record_search.replay(directory)


def test_the_byte_limit_holds_for_capture_and_replay(bundle, tmp_path, monkeypatch):
    directory, _fake = bundle
    monkeypatch.setattr(record_search, "MAX_BUNDLE_BYTES", 1000)
    with pytest.raises(BundleError, match="over 1000"):
        record_search.capture(novel(), "d01", 0.0, 0.0, tmp_path / "big")
    assert not (tmp_path / "big").exists()
    with pytest.raises(BundleError, match="over 1000"):
        record_search.replay(directory)


@pytest.mark.parametrize("which", ["directory", "file"])
def test_a_reparse_point_is_refused_on_replay(bundle, monkeypatch, which):
    directory, _fake = bundle
    name = directory.name if which == "directory" else "bundle.json"

    class Windows:
        """The os module, except that ``name`` reports the Windows reparse-point attribute."""

        def __getattr__(self, attribute):
            return getattr(os, attribute)

        def lstat(self, path):
            info = os.lstat(path)
            if Path(path).name != name:
                return info
            flag = stat.FILE_ATTRIBUTE_REPARSE_POINT
            return types.SimpleNamespace(st_mode=info.st_mode, st_file_attributes=flag)

    monkeypatch.setattr(record_search, "os", Windows())
    with pytest.raises(BundleError, match=f"real {which}"):
        record_search.replay(directory)
