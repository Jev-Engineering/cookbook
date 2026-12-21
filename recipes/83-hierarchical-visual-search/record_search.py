"""Opt-in capture and replay of one recipe 83 search, with the exact request images kept.

Nothing in the notebook, the generator or ``helpers.py`` imports this file. A person who is
preparing a recording imports it on purpose and calls ``capture`` once per example. The search is
the recipe's own ``helpers.search``. A proxy around the backend the caller supplies keeps each
request as it was sent (state field names, the questions as ``to_dict`` wrote them, the exact PNG
bytes and their references, the replay key) and each answer exactly as ``DecisionResult.to_dict()``
wrote it, provenance included. They go into one versioned JSON file in a new directory that the
caller names, outside this recipe.

``replay`` rebuilds the search from the saved answers only. It runs ``helpers.search`` against the
recipe's real ReplayBackend, so every cut and every stop is recomputed. ``helpers.search`` still
encodes each cut in memory to build its request. Those bytes are only decoded and compared with
the saved PNGs by pixels. The ReplayBackend is given the saved bytes alone, never a fresh
encoding, so a different PNG encoder, in either direction, changes nothing. Each saved PNG is
first checked as a bounded 8-bit RGB file. Anything missing, invalid, reordered or inconsistent
raises ``BundleError`` and nothing is rewritten.

The last field, ``sha256``, is the SHA-256 of all the others, taken over their compact JSON in
file order, so a change that leaves the search unchanged (a gate, a confidence, a usage count) is
still noticed.

Limits. The bundle is local evidence with no signature. The digest is not a signature and a
replay key does not authenticate an answer. Whoever edits the file consistently and recomputes
the digest passes every check here, so its worth is only that of the place it was kept. Nothing
here shows that an answer came from a live backend. The bundle cannot recover images from a
recording made without it and changes nothing in the notebook, the generator or the committed
fixtures. Capture never replaces or removes a name it did not create, and it checks that the
directory is still the one it claimed before it writes or cleans up. It does not defend against
another process that swaps the directory between that check and the write. If the new file
cannot be identified because ``os.fstat`` fails, it is left in place and never removed, so an
empty ``bundle.json`` and its directory can remain.
"""

import base64
import copy
import dataclasses
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jev_cookbook import DecisionResult, FixtureError, ReplayBackend, load_helpers, replay_key
from jev_cookbook import synthetic_images as si
from jev_cookbook.fixtures import load_inputs
from jev_cookbook.vision import image_reference, image_request_profile, preflight_image_request

__all__ = ["BUNDLE_NAME", "BundleError", "Replayed", "capture", "replay"]

RECIPE = Path(__file__).resolve().parent
helpers = load_helpers(RECIPE)

FORMAT, VERSION = "recipe-83-search-capture", 1
BUNDLE_NAME = "bundle.json"
# Up to six PNGs of at most one MiB each, as base64, plus the answers.
MAX_BUNDLE_BYTES = 12 * 1024 * 1024
# (stage, question name) in request order, from the recipe's own questions.
STAGES = tuple(
    (stage, name) for stage, named in helpers.build_questions().items() for name in named
)
# The state field names of each stage, in the order the search builds them (the four tiles, then
# the chosen tile, then the close-up). Six images in all.
STATE_FIELDS = {
    "tiles": tuple(helpers.TILES),
    "region": ("tile",),
    "closeup": ("closeup",),
}
_KEY = re.compile(r"[0-9a-f]{64}")


class BundleError(ValueError):
    """The evidence is missing, invalid, changed or inconsistent, or a path was refused."""


@dataclass(frozen=True)
class Replayed:
    """A replayed search. ``search`` is the recipe's ``Search`` with the request profiles of the
    saved bytes. ``requests`` holds each ``(state, assets)`` exactly as it was sent."""

    example: str
    search: Any
    keys: tuple[str, ...]
    requests: tuple[tuple[dict[str, str], dict[str, dict[str, str]]], ...]


# -- paths -----------------------------------------------------------------------------------


def _target(directory: Any) -> Path:
    """The directory as a real path outside the recipe. A link in the parents is resolved, so the
    check sees where the files would land. The last name is never resolved."""
    path = Path(os.fspath(directory))
    if path.name in ("", ".", ".."):
        raise BundleError("name a directory, not a root or a relative step")
    try:
        target = path.parent.resolve(strict=True) / path.name
    except (OSError, RuntimeError) as error:
        raise BundleError("the parent of the directory must exist") from error
    root = RECIPE.resolve()
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise BundleError("the directory must be outside the recipe folder")
    return target


def _real(path: Path, directory: bool) -> os.stat_result:
    """``os.lstat`` of ``path``, refusing a link, a Windows reparse point (a junction, say) and
    the wrong kind of entry."""
    info = os.lstat(path)
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if stat.S_ISLNK(info.st_mode) or reparse or not kind(info.st_mode):
        what = "directory" if directory else "file"
        raise BundleError(f"{path.name!r} must be a real {what}, links are not followed")
    return info


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _claim(directory: Any) -> tuple[Path, tuple[int, int]]:
    """Create the new directory and note which one it is. An existing name, a link included,
    is refused."""
    target = _target(directory)
    try:
        os.mkdir(target, 0o700)
    except FileExistsError:
        raise BundleError(f"{target.name!r} already exists, nothing is overwritten") from None
    except OSError as error:
        raise BundleError(f"{target.name!r} cannot be created") from error
    try:
        return target, _identity(_real(target, True))
    except OSError as error:
        raise BundleError(f"{target.name!r} cannot be examined after it was created") from error


def _still(target: Path, claimed: tuple[int, int]) -> bool:
    """Is ``target`` still the real directory this capture created?"""
    try:
        return _identity(_real(target, True)) == claimed
    except (OSError, BundleError):
        return False


def _discard(target: Path, claimed: tuple[int, int]) -> None:
    """Remove the claimed directory if it is still the same one and is empty. ``rmdir`` never
    removes a file, so whatever someone else put there stays."""
    if _still(target, claimed):
        try:
            target.rmdir()
        except OSError:
            pass


def _write(target: Path, claimed: tuple[int, int], text: str) -> None:
    """Create ``bundle.json`` exclusively in the claimed directory and write the bundle.

    Nothing is replaced. A directory that is no longer the claimed one, or that holds any name
    already, is refused. If the write itself fails, the file this call created is removed, but
    only if it is still that very file. The descriptor is closed exactly once on every path,
    before any removal. If ``os.fstat`` fails the file cannot be identified, so it is left in
    place and never removed."""
    data = text.encode("ascii")
    if len(data) > MAX_BUNDLE_BYTES:
        raise BundleError(f"the bundle would be {len(data)} bytes, over {MAX_BUNDLE_BYTES}")
    if not _still(target, claimed):
        raise BundleError("the directory is no longer the one this capture created")
    if os.listdir(target):
        raise BundleError("the directory holds files this capture did not write, none is replaced")
    path = target / BUNDLE_NAME
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(path, flags, 0o644)
    except FileExistsError:
        raise BundleError(f"{BUNDLE_NAME} appeared first, nothing is replaced") from None
    made = None
    try:
        try:
            made = _identity(os.fstat(descriptor))
            # closefd=False, so the finally below is the only close, whatever fails first
            with os.fdopen(descriptor, "wb", closefd=False) as out:
                out.write(data)
                out.flush()
                os.fsync(out.fileno())
        finally:
            os.close(descriptor)
    except BaseException:
        if made is not None and _still(target, claimed):
            try:
                if _identity(_real(path, False)) == made:
                    os.unlink(path)
            except (OSError, BundleError):
                pass
        raise


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise BundleError(f"duplicate key {key!r}")
        found[key] = value
    return found


def _refuse_constant(name: str) -> Any:
    raise BundleError(f"{name} is not valid JSON")


def _parse(text: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_refuse_constant)
    except BundleError:
        raise
    except (ValueError, RecursionError) as error:
        raise BundleError(f"the bundle is not valid JSON ({error})") from error


def _read(directory: Any) -> Any:
    """The parsed bundle. The directory must hold the one regular file and nothing else."""
    target = _target(directory)
    try:
        _real(target, True)
        with os.scandir(target) as entries:
            names = sorted(entry.name for _, entry in zip(range(3), entries, strict=False))
        if names != [BUNDLE_NAME]:
            raise BundleError(f"the directory must hold only {BUNDLE_NAME}, found {names}")
        path = target / BUNDLE_NAME
        _real(path, False)
        with path.open("rb") as handle:
            data = handle.read(MAX_BUNDLE_BYTES + 1)
    except OSError as error:
        raise BundleError(f"the capture cannot be read ({error.__class__.__name__})") from error
    if len(data) > MAX_BUNDLE_BYTES:
        raise BundleError(f"{BUNDLE_NAME} is over {MAX_BUNDLE_BYTES} bytes")
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        raise BundleError(f"{BUNDLE_NAME} must be ASCII JSON") from None
    return _parse(text)


# -- what a search is tied to ----------------------------------------------------------------


def _example(example_id: str) -> Any:
    for example in load_inputs(RECIPE):
        if example.id == example_id:
            return example
    raise BundleError(f"{example_id!r} is not an example of the current fixtures")


def _board(path: str) -> dict[str, str]:
    """The board's path (from the fixture), the digest of its file and of its pixels.

    This is the one place the current board is read for the bundle. A board that is genuinely
    missing makes ``helpers.saved_bytes`` return ``None``, and this raises ``BundleError``
    directly, with no cause. Only when validation or reading actually raised a ``ValueError``
    (``si.RegenerationMismatch`` included) or an ``OSError``, for a board that is unreadable,
    oversized or not a valid image, does the ``BundleError`` keep that exception as its cause. A
    ``BundleError`` raised here passes through unwrapped. Any other error is a bug and is not
    converted."""
    try:
        data = helpers.saved_bytes(path)
        if data is None:
            raise BundleError(f"the board {path} is missing")
        pixels = si.pixels_sha256(helpers.load_picture(path))
    except BundleError:
        raise
    except (ValueError, OSError) as error:
        raise BundleError(f"the current board is not valid saved evidence ({error})") from error
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "pixels_sha256": pixels}


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def _dumps(value: Any) -> str:
    """Compact ASCII JSON in the order written, the one form the digest is taken over."""
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _digest(bundle: dict[str, Any]) -> str:
    """SHA-256 of every field but ``sha256`` itself, in file order."""
    body = {name: value for name, value in bundle.items() if name != "sha256"}
    return hashlib.sha256(_dumps(body).encode("ascii")).hexdigest()


def _questions_json(questions: Any) -> str:
    """The questions of one request as the replay key reads them, ``to_dict`` of each question
    by name, with every option and key in the order written."""
    return _dumps({name: question.to_dict() for name, question in questions.items()})


def _geometry(found: Any) -> Any:
    """The search geometry of the helpers and what this search cut."""
    return _plain(
        {
            "image_size": helpers.IMAGE_SIZE,
            "tile_size": helpers.TILE_SIZE,
            "overlap": helpers.OVERLAP,
            "max_tiles": helpers.MAX_TILES,
            "closeup_expand": helpers.CLOSEUP_EXPAND,
            "edge_margin": helpers.EDGE_MARGIN,
            "tile_bounds": {tile.name: tile.bounds for tile in found.tiles},
            "chosen": None if found.chosen is None else found.chosen.name,
            "closeup_crop": None if found.closeup is None else found.closeup.crop,
        }
    )


def _outcome(found: Any) -> Any:
    result = found.result
    return _plain({"kind": result.kind, "reason": result.reason, "box": result.box})


# -- capture ---------------------------------------------------------------------------------


class _Collector:
    """Passes each request to the caller's backend and keeps it, with the answer, in order."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.steps: list[dict[str, Any]] = []

    def decide(self, state: Any, questions: Any, *, assets: Any = None) -> DecisionResult:
        index = len(self.steps)
        if index >= len(STAGES) or list(questions) != [STAGES[index][1]]:
            raise BundleError("the search sent a request that the three stages do not expect")
        step = {
            "stage": STAGES[index][0],
            "state": copy.deepcopy(dict(state)),
            "questions": json.loads(_questions_json(questions)),
            "assets": {ref: dict(asset) for ref, asset in (assets or {}).items()},
            "replay_key": replay_key(state, questions, assets=assets),
        }
        result = self.backend.decide(state, questions, assets=assets)
        if not isinstance(result, DecisionResult):
            raise BundleError("the backend must return a DecisionResult")
        self.steps.append({**step, "response": result.to_dict()})
        return result


def capture(
    backend: Any, example_id: str, tile_gate: float | None, box_gate: float | None, directory: Any
) -> Path:
    """Search one example through ``backend`` and keep the evidence in ``directory``.

    ``backend`` is whatever the caller supplies. This function never chooses one and never
    changes a setting. ``directory`` must not exist and must lie outside the recipe. It is
    created before the first request, so an existing name fails with no call made. The search
    is the recipe's ``helpers.search`` with the gates given. The bundle is replayed in memory
    before it is written, so a bundle that could not be replayed is never kept. The file is
    created exclusively, so nothing is replaced. If the directory no longer is the one created
    here, or holds a name this call did not write, the capture is refused and that name is left
    alone. On any failure only what this call created is removed. Calls the backend already
    served cannot be undone. Returns the directory."""
    path = _example(example_id).fields["image"]
    target, claimed = _claim(directory)
    try:
        collector = _Collector(backend)
        found = helpers.search(collector, path, tile_gate, box_gate)
        bundle = {
            "format": FORMAT,
            "version": VERSION,
            "example": example_id,
            "board": _board(path),
            "geometry": _geometry(found),
            "gates": {"tile": tile_gate, "box": box_gate},
            "outcome": _outcome(found),
            "steps": collector.steps,
        }
        bundle["sha256"] = _digest(bundle)
        text = _dumps(bundle)
        _replay(_parse(text))
        _write(target, claimed, text)
    except BaseException:
        _discard(target, claimed)
        raise
    return target


# -- replay ----------------------------------------------------------------------------------


def _exact(value: Any, keys: tuple[str, ...], what: str) -> None:
    if not isinstance(value, dict) or set(value) != set(keys):
        found = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise BundleError(f"{what} must hold exactly {sorted(keys)}, found {found}")


def _gate(value: Any, name: str) -> None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1
    if value is not None and not ok:
        raise BundleError(f"the {name} gate must be null or a number from 0 to 1")


def _check_shape(bundle: Any) -> None:
    top = ("format", "version", "example", "board", "geometry", "gates", "outcome", "steps")
    _exact(bundle, (*top, "sha256"), "the bundle")
    if not isinstance(bundle["sha256"], str) or not _KEY.fullmatch(bundle["sha256"]):
        raise BundleError("the sha256 must be 64 lowercase hex characters")
    try:
        intact = _digest(bundle) == bundle["sha256"]
    except (ValueError, RecursionError):
        intact = False
    if not intact:
        raise BundleError("the capture does not match its sha256 digest")
    if (
        bundle["format"] != FORMAT
        or type(bundle["version"]) is not int
        or bundle["version"] != VERSION
    ):
        raise BundleError(f"unsupported bundle, expected {FORMAT} version {VERSION}")
    if not isinstance(bundle["example"], str):
        raise BundleError("the example must be a string")
    _exact(bundle["board"], ("path", "sha256", "pixels_sha256"), "the board")
    _exact(bundle["gates"], ("tile", "box"), "the gates")
    _gate(bundle["gates"]["tile"], "tile")
    _gate(bundle["gates"]["box"], "box")
    _exact(bundle["outcome"], ("kind", "reason", "box"), "the outcome")
    if not isinstance(bundle["geometry"], dict):
        raise BundleError("the geometry must be an object")
    steps = bundle["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= len(STAGES):
        raise BundleError(f"the bundle must hold from 1 to {len(STAGES)} steps")
    for number, step in enumerate(steps, start=1):
        keys = ("stage", "state", "questions", "assets", "replay_key", "response")
        _exact(step, keys, f"step {number}")
        stage = STAGES[number - 1][0]
        if step["stage"] != stage:
            raise BundleError(f"step {number} must be stage {stage!r}")
        state, assets = step["state"], step["assets"]
        if not isinstance(state, dict) or list(state) != list(STATE_FIELDS[stage]):
            wanted = list(STATE_FIELDS[stage])
            raise BundleError(f"step {number}: the state fields must be {wanted}")
        if not isinstance(step["questions"], dict):
            raise BundleError(f"step {number}: the questions must be an object")
        if not all(isinstance(ref, str) for ref in state.values()):
            raise BundleError(f"step {number}: every state field must hold a reference")
        if not isinstance(assets, dict) or set(assets) != set(state.values()):
            raise BundleError(f"step {number}: the assets must be exactly the referenced images")
        for asset in assets.values():
            _exact(asset, ("type", "format", "data_base64"), f"step {number} asset")
            if asset["type"] != "image" or asset["format"] != "png":
                raise BundleError(f"step {number}: every asset must be a png image")
            if not isinstance(asset["data_base64"], str):
                raise BundleError(f"step {number}: data_base64 must be a string")
        if not isinstance(step["replay_key"], str) or not _KEY.fullmatch(step["replay_key"]):
            raise BundleError(f"step {number}: the replay key must be 64 lowercase hex characters")
        if not isinstance(step["response"], dict):
            raise BundleError(f"step {number}: the response must be an object")


def _asset(data: bytes) -> dict[str, str]:
    return {"type": "image", "format": "png", "data_base64": base64.b64encode(data).decode("ascii")}


def _png(asset: dict[str, str], label: str) -> bytes:
    """The saved bytes after the strict recipe check: a bounded 8-bit RGB PNG, nothing else."""
    encoded = asset["data_base64"]
    if len(encoded) > 4 * ((si.MAX_ASSET_BYTES + 2) // 3):
        raise BundleError(f"{label}: the image is over the {si.MAX_ASSET_BYTES} byte cap")
    try:
        data = base64.b64decode(encoded, validate=True)
        if base64.b64encode(data).decode("ascii") != encoded:
            raise ValueError("the base64 is not canonical")
        return si.select_png_bytes(data, label=label)
    except ValueError as error:
        raise BundleError(f"{label}: not a bounded RGB8 PNG ({error})") from error


class _Replayer:
    """What ``helpers.search`` sees as its backend. It checks each request the search builds
    against the saved one and answers it from the saved response through ``ReplayBackend``."""

    def __init__(self, backend: Any, steps: list[Any], images: list[dict[str, bytes]]) -> None:
        self.backend, self.steps, self.images = backend, steps, images
        self.requests: list[tuple[dict[str, str], dict[str, dict[str, str]]]] = []
        self.profiles: list[Any] = []

    def decide(self, state: Any, questions: Any, *, assets: Any = None) -> DecisionResult:
        index = len(self.requests)
        if index >= len(self.steps):
            raise BundleError(
                f"the search sends request {index + 1}, the bundle holds {len(self.steps)} steps"
            )
        step, label = self.steps[index], f"step {index + 1}"
        if list(questions) != [STAGES[index][1]]:
            raise BundleError(f"{label}: the questions are not the saved stage's")
        if _questions_json(questions) != _dumps(step["questions"]):
            raise BundleError(f"{label}: the saved questions are not the current questions")
        if list(state) != list(step["state"]):
            raise BundleError(f"{label}: the state fields {list(state)} are not the saved ones")
        rebuilt_state: dict[str, str] = {}
        rebuilt_assets: dict[str, dict[str, str]] = {}
        for field in state:  # in the order the search builds them
            data = self.images[index][field]
            computed = base64.b64decode(assets[state[field]]["data_base64"])
            if si.pixels_sha256(data) != si.pixels_sha256(computed):
                raise BundleError(f"{label}: {field!r} does not have the pixels of the cut")
            asset = _asset(data)
            reference = image_reference(asset)
            rebuilt_state[field], rebuilt_assets[reference] = reference, asset
        if list(rebuilt_state.items()) != list(step["state"].items()):
            raise BundleError(f"{label}: a saved reference is not that of its saved bytes")
        if list(rebuilt_assets.items()) != list(step["assets"].items()):
            raise BundleError(f"{label}: the saved assets are not the saved bytes")
        key = replay_key(rebuilt_state, questions, assets=rebuilt_assets)
        if key != step["replay_key"]:
            raise BundleError(f"{label}: the replay key under the current questions is {key}")
        profile = image_request_profile(rebuilt_state, questions, rebuilt_assets)
        preflight_image_request(profile)
        try:
            result = self.backend.decide(rebuilt_state, questions, assets=rebuilt_assets)
        except (FixtureError, LookupError) as error:
            raise BundleError(f"{label}: the saved response is refused ({error})") from error
        if result.to_dict() != step["response"]:
            raise BundleError(f"{label}: the saved response is not replayed unaltered")
        self.requests.append((rebuilt_state, rebuilt_assets))
        self.profiles.append(profile)
        return result


def _replay(bundle: Any) -> Replayed:
    _check_shape(bundle)
    example = _example(bundle["example"])
    path = example.fields["image"]
    board = _board(path)
    if bundle["board"] != board:
        raise BundleError("the board path or digest is not the current fixture's")
    steps = bundle["steps"]
    images = [
        {
            field: _png(step["assets"][ref], f"step {number} {field}")
            for field, ref in step["state"].items()
        }
        for number, step in enumerate(steps, start=1)
    ]
    keys = tuple(step["replay_key"] for step in steps)
    if len(set(keys)) != len(keys):
        raise BundleError("a replay key is repeated")
    try:
        backend = ReplayBackend({step["replay_key"]: step["response"] for step in steps})
    except FixtureError as error:
        raise BundleError(f"a saved answer is invalid ({error})") from error
    proxy = _Replayer(backend, steps, images)
    try:
        found = helpers.search(proxy, path, bundle["gates"]["tile"], bundle["gates"]["box"])
    except si.RegenerationMismatch as error:  # a damaged current board or saved cut
        raise BundleError(f"the current saved fixtures are not valid evidence ({error})") from error
    if len(proxy.requests) != len(steps):
        raise BundleError(
            f"the search stopped after {len(proxy.requests)} requests, "
            f"the bundle holds {len(steps)}"
        )
    if _geometry(found) != bundle["geometry"]:
        raise BundleError("the recomputed geometry is not the saved geometry")
    if _outcome(found) != bundle["outcome"]:
        raise BundleError("the recomputed outcome is not the saved outcome")
    found = dataclasses.replace(found, profiles=tuple(proxy.profiles))
    return Replayed(bundle["example"], found, keys, tuple(proxy.requests))


def replay(directory: Any) -> Replayed:
    """Replay a saved capture from its answers alone, offline.

    Only the directory is taken from the caller. The file name is fixed, the example, board and
    gates come from the bundle and the current fixtures, and no backend is used but the recipe's
    ReplayBackend over the saved responses, which is given the saved bytes alone. The result
    carries each request exactly as it was sent and request profiles of the saved bytes. The
    saved sha256 is checked first, then the exact state field names of each stage, before any
    image is decoded. The search then runs, and the saved questions are compared with the
    current ones at each stage, before that request's key is checked. The digest detects an
    edit, it does not authenticate who made the file. Raises ``BundleError`` for evidence that
    is missing, changed, invalid, reordered or inconsistent. A current board that is genuinely
    missing raises it directly, with no cause. Only when validation or reading actually raised
    a ``ValueError`` or an ``OSError`` does it keep that exception as its cause. That covers a
    board that is unreadable, corrupt or oversized, and a corrupt or oversized saved cut, whose
    ``RegenerationMismatch`` is retained. Other errors are not converted. Nothing is written."""
    return _replay(_read(directory))
