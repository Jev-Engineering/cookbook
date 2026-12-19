"""Write assets/, assets-manifest.json and fixtures/ for recipe 99.

    python build_fixtures.py                     # from anywhere; it writes next to this file
    python build_fixtures.py --force             # also overwrite a responses.json holding a recorded answer
    python build_fixtures.py --overwrite-assets  # accept a picture that changed (replay keys change too)

Each row is one recorded run of an invented shop app's interface test with one defect ticket:
twelve screenshots taken every two seconds, and a long test log. The log text is not stored:
``fields["log"]`` holds the parameters that generate it with ``helpers.build_log`` (a seed, a
target size in characters, the three screen changes the app logged and the observer notes), so
inputs.jsonl stays readable. The screenshots are drawn by ``draw_frame`` from
``jev_cookbook.synthetic_images`` primitives, with no real app, brand, person or third-party
picture. Each event's ``drawn_at`` says when its new screen really appeared (late, or never, in
the hard rows), and the gold tag of each ``visible`` proposition comes from the screens that were
drawn, not typed in. The gold tag of each ``defect_logged`` proposition comes from the notes the
generator placed. The responses are synthetic and deliberately imperfect. The replay keys come
from the same ``build_request`` the notebook uses, and cover the images' bytes. See
docs/fixtures.md, docs/vision.md and docs/offline-and-live.md.

Images are saved under the byte policy of docs/synthetic-images.md. Their bytes are part of the
replay key of each request that carries them, so if a regenerated picture differs from the file
that is already there this script stops and writes nothing more, unless ``--overwrite-assets``
accepts the change.

Generating inputs and labels is kept separate from generating responses, on purpose: once
responses.json holds even one recorded answer (provenance "recorded", captured from a real Jev
call), running this script again must not silently replace it with a synthetic probability.
inputs.jsonl and labels.jsonl are always rewritten from ROWS, because neither ever holds a
model's answer; responses.json is rewritten only when it does not yet exist, holds only
synthetic answers, or --force is given. Duplicate JSON keys or missing, contradictory,
or unsupported answer provenance require --force too.
"""

import argparse
import json
from pathlib import Path

from jev_cookbook import (
    DecisionResult,
    NoulAnswer,
    Provenance,
    dump_responses,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)

# Every run is screenshotted at the same explicit times, two seconds apart.
FRAME_SECONDS = tuple(float(2 * index) for index in range(12))
DURATION_SECONDS = 23.0

# Each flow: the ticket's problem, the screen the run starts on, and the three screen changes
# the app logs, in order, as (from, to, action).
FLOWS = {
    "pay": (
        "payment",
        "catalog",
        (
            ("catalog", "cart", "tap Cart"),
            ("cart", "checkout", "tap Checkout"),
            ("checkout", "payment_error", "tap Pay"),
        ),
    ),
    "pay_late": (
        "payment",
        "cart",
        (
            ("cart", "checkout", "tap Checkout"),
            ("checkout", "payment_error", "tap Pay"),
            ("payment_error", "checkout", "tap Back"),
        ),
    ),
    "retry": (
        "payment",
        "checkout",
        (
            ("checkout", "payment_error", "tap Pay"),
            ("payment_error", "checkout", "tap Back"),
            ("checkout", "payment_error", "tap Pay"),
        ),
    ),
    "cart": (
        "empty_cart",
        "catalog",
        (
            ("catalog", "cart_empty", "tap Cart"),
            ("cart_empty", "catalog", "tap Back"),
            ("catalog", "cart_empty", "tap Cart"),
        ),
    ),
    "cart_late": (
        "empty_cart",
        "orders",
        (
            ("orders", "catalog", "tap Done"),
            ("catalog", "cart_empty", "tap Cart"),
            ("cart_empty", "catalog", "tap Back"),
        ),
    ),
    "orders": (
        "orders_spinner",
        "catalog",
        (
            ("catalog", "loading", "tap Orders"),
            ("loading", "catalog", "tap Done"),
            ("catalog", "loading", "tap Orders"),
        ),
    ),
    "orders_late": (
        "orders_spinner",
        "cart",
        (
            ("cart", "catalog", "tap Back"),
            ("catalog", "loading", "tap Orders"),
            ("loading", "catalog", "tap Done"),
        ),
    ),
}

# (id, split, flow, ticket, the three logged times in elapsed seconds, when each new screen was
# really drawn (``None``: never), the observer notes as (note id, the event it is about, when it
# was written), seed for the drawings and the log, the log's target size in characters, and the
# synthetic probabilities of yes for c1_visible, c1_defect_logged, c2_visible,
# c2_defect_logged, c3_visible and c3_defect_logged).
#
# Hard rows: a screen drawn late (v04, v05, v06, v07, v08, v10 and their test twins) or never
# (v09, v10), a note written long after its change with other screen changes logged in between
# (v01, v03, v04, v05, v10), a note about the same tap that describes another problem (v02, v04,
# v06, v09), and a run where two changes are both shown and tied to the ticket (v01, v08), where
# only the earliest is the origin.
ROWS = [
    (
        "v01",
        "validation",
        "retry",
        "SHOP-201",
        (3.2, 9.4, 15.3),
        (3.2, 9.4, 15.3),
        (("pay_failed", 0, 11.6), ("back_slow_pictures", 1, 10.1), ("pay_failed_retry", 2, 19.8)),
        101,
        31000,
        (0.94, 0.91, 0.93, 0.07, 0.95, 0.89),
    ),
    (
        "v02",
        "validation",
        "pay",
        "SHOP-202",
        (3.6, 9.1, 15.7),
        (3.6, 9.1, 15.7),
        (("cart_badge_late", 0, 4.4), ("pay_failed", 2, 21.3)),
        102,
        58000,
        (0.92, 0.05, 0.96, 0.08, 0.90, 0.93),
    ),
    (
        "v03",
        "validation",
        "pay_late",
        "SHOP-203",
        (5.3, 9.8, 15.2),
        (5.3, 9.8, 15.2),
        (("checkout_slow_address", 0, 6.7), ("pay_failed", 1, 17.4)),
        103,
        24000,
        (0.95, 0.06, 0.91, 0.88, 0.93, 0.45),
    ),
    (
        "v04",
        "validation",
        "cart",
        "SHOP-204",
        (3.3, 9.6, 15.5),
        (5.1, 9.6, 15.5),
        (("cart_said_empty", 0, 12.2), ("cart_badge_late", 2, 16.9)),
        104,
        87000,
        (0.61, 0.90, 0.94, 0.05, 0.92, 0.07),
    ),
    (
        "v05",
        "validation",
        "orders_late",
        "SHOP-205",
        (3.4, 9.2, 15.6),
        (3.4, 11.3, 15.6),
        (("orders_stuck", 1, 13.9), ("done_slow", 2, 16.8)),
        105,
        42000,
        (0.93, 0.08, 0.57, 0.91, 0.96, 0.06),
    ),
    (
        "v06",
        "validation",
        "orders",
        "SHOP-206",
        (3.7, 9.5, 15.1),
        (3.7, 9.5, 17.2),
        (("orders_dates", 0, 6.1), ("orders_stuck_again", 2, 18.5)),
        106,
        115000,
        (0.91, 0.07, 0.95, 0.09, 0.35, 0.92),
    ),
    (
        "v07",
        "validation",
        "cart_late",
        "SHOP-207",
        (3.1, 9.7, 15.4),
        (5.6, 9.7, 15.4),
        (("cart_said_empty", 1, 10.8),),
        107,
        36000,
        (0.06, 0.08, 0.92, 0.94, 0.90, 0.55),
    ),
    (
        "v08",
        "validation",
        "retry",
        "SHOP-208",
        (3.5, 9.3, 15.8),
        (5.4, 9.3, 15.8),
        (("pay_failed", 0, 6.3), ("pay_failed_retry", 2, 17.1)),
        108,
        66000,
        (0.07, 0.70, 0.93, 0.06, 0.94, 0.90),
    ),
    (
        "v09",
        "validation",
        "cart",
        "SHOP-209",
        (3.9, 9.9, 15.9),
        (3.9, 9.9, None),
        (("cart_said_empty", 0, 7.2), ("cart_badge_late", 2, 16.4)),
        109,
        28000,
        (0.96, 0.92, 0.90, 0.07, 0.59, 0.05),
    ),
    (
        "v10",
        "validation",
        "orders_late",
        "SHOP-210",
        (3.2, 9.4, 15.3),
        (5.2, 9.4, None),
        (("orders_stuck", 1, 12.5),),
        110,
        94000,
        (0.05, 0.63, 0.94, 0.90, 0.08, 0.06),
    ),
    (
        "t01",
        "test",
        "retry",
        "SHOP-301",
        (3.4, 9.2, 15.6),
        (3.4, 9.2, 15.6),
        (("pay_failed", 0, 8.1), ("back_slow_pictures", 1, 12.3), ("pay_failed_retry", 2, 16.2)),
        201,
        52000,
        (0.93, 0.90, 0.94, 0.06, 0.92, 0.91),
    ),
    (
        "t02",
        "test",
        "pay",
        "SHOP-302",
        (5.1, 9.7, 15.2),
        (5.1, 9.7, 15.2),
        (("cart_badge_late", 0, 6.4), ("pay_failed", 2, 20.6)),
        202,
        33000,
        (0.90, 0.07, 0.93, 0.05, 0.95, 0.88),
    ),
    (
        "t03",
        "test",
        "pay_late",
        "SHOP-303",
        (3.3, 9.5, 15.8),
        (3.3, 9.5, 15.8),
        (("checkout_slow_address", 0, 4.9), ("pay_failed", 1, 16.7)),
        203,
        108000,
        (0.94, 0.08, 0.90, 0.92, 0.91, 0.07),
    ),
    (
        "t04",
        "test",
        "cart",
        "SHOP-304",
        (3.8, 9.1, 15.4),
        (5.3, 9.1, 15.4),
        (("cart_said_empty", 0, 13.1), ("cart_badge_late", 2, 18.2)),
        204,
        47000,
        (0.08, 0.93, 0.91, 0.06, 0.94, 0.05),
    ),
    (
        "t05",
        "test",
        "orders_late",
        "SHOP-305",
        (3.6, 9.8, 15.3),
        (3.6, 11.5, 15.3),
        (("orders_stuck", 1, 10.2), ("done_slow", 2, 19.4)),
        205,
        26000,
        (0.92, 0.06, 0.09, 0.90, 0.93, 0.08),
    ),
    (
        "t06",
        "test",
        "orders",
        "SHOP-306",
        (3.2, 9.3, 15.7),
        (3.2, 9.3, 17.5),
        (("orders_dates", 0, 4.8), ("orders_stuck_again", 2, 21.0)),
        206,
        79000,
        (0.95, 0.05, 0.92, 0.07, 0.06, 0.89),
    ),
    (
        "t07",
        "test",
        "cart_late",
        "SHOP-307",
        (3.5, 9.6, 15.1),
        (5.5, 9.6, 15.1),
        (("cart_said_empty", 1, 14.4),),
        207,
        61000,
        (0.07, 0.06, 0.93, 0.91, 0.92, 0.09),
    ),
    (
        "t08",
        "test",
        "retry",
        "SHOP-308",
        (3.1, 9.9, 15.5),
        (5.0, 9.9, 15.5),
        (("pay_failed", 0, 12.7), ("pay_failed_retry", 2, 20.1)),
        208,
        39000,
        (0.09, 0.91, 0.95, 0.08, 0.90, 0.93),
    ),
    # The first candidate's screenshot answer sits close to one half, so the gate holds it.
    (
        "t09",
        "test",
        "cart",
        "SHOP-309",
        (3.7, 9.2, 15.2),
        (3.7, 9.2, None),
        (("cart_said_empty", 0, 5.5), ("cart_badge_late", 2, 17.8)),
        209,
        72000,
        (0.55, 0.94, 0.92, 0.06, 0.07, 0.05),
    ),
    # A confident wrong no on the second candidate's note: the rule accepts a wrong outcome.
    (
        "t10",
        "test",
        "orders_late",
        "SHOP-310",
        (3.3, 9.6, 15.9),
        (5.7, 9.6, None),
        (("orders_stuck", 1, 18.9),),
        210,
        118000,
        (0.06, 0.07, 0.93, 0.08, 0.05, 0.07),
    ),
    (
        "d01",
        "demo",
        "pay",
        "SHOP-101",
        (3.4, 9.5, 15.4),
        (3.4, 9.5, 15.4),
        (("cart_badge_late", 0, 5.0), ("pay_failed", 2, 18.0)),
        1,
        48000,
        (0.91, 0.06, 0.94, 0.07, 0.93, 0.90),
    ),
]

TITLES = {
    "catalog": "CATALOG",
    "cart": "CART",
    "cart_empty": "CART",
    "checkout": "CHECKOUT",
    "payment_error": "CHECKOUT",
    "orders": "ORDERS",
    "loading": "ORDERS",
}
TILES = (
    ("LAMP", "amber"),
    ("MUG", "teal"),
    ("DESK", "blue"),
    ("CHAIR", "green"),
    ("PEN", "purple"),
    ("BAG", "pink"),
)


def image_path(ident, index):
    """Where screenshot ``index`` of run ``ident`` is saved, relative to the recipe."""
    return f"assets/{ident}-{index:02d}.png"


def draw_frame(run, screen, seconds, index, seed):
    """One invented screenshot of the shop app: a status bar with the run's name and a clock,
    the screen's title, its body and a tab bar. ``screen`` is one of ``helpers.SCREENS``."""
    if screen not in helpers.SCREENS:
        raise ValueError(f"unknown screen {screen!r}")
    canvas = si.Canvas(480, 320, "paper", seed=seed * 100 + index)
    canvas.rect(0, 0, 480, 24, "navy", name="status_bar")
    clock = 41 * 60 + int(round(seconds))
    canvas.text(8, 6, f"RUN {run}", "white", 2, name="run")
    canvas.text(368, 6, f"09:{clock // 60:02d}:{clock % 60:02d}", "white", 2, name="clock")
    canvas.text(16, 34, TITLES[screen], "ink", 3, name="title")
    if screen == "catalog":
        for i, (label, colour) in enumerate(TILES):
            x, y = 24 + (i % 3) * 148, 70 + (i // 3) * 104
            canvas.rect(x, y, 136, 92, "white", outline="mid", name=f"tile_{i}")
            canvas.rect(x + 8, y + 8, 120, 48, colour, name=f"picture_{i}")
            canvas.text(x + 8, y + 66, label, "ink", 2, name=f"label_{i}")
    elif screen == "cart":
        canvas.rect(24, 76, 432, 40, "white", outline="ink", name="item_row")
        canvas.text(36, 89, "DESK LAMP", "ink", 2, name="item")
        canvas.text(380, 89, "24.00", "ink", 2, name="price")
        canvas.text(276, 134, "TOTAL 24.00", "ink", 2, name="total")
        canvas.button(300, 196, 156, 44, "CHECKOUT", name="checkout_button")
    elif screen == "cart_empty":
        canvas.rect(60, 100, 360, 70, "light", outline="grey", name="empty_box")
        canvas.text(132, 128, "YOUR CART IS EMPTY", "dark", 2, name="empty")
        canvas.button(150, 196, 180, 44, "SHOP NOW", style="secondary", name="shop_button")
    elif screen in ("checkout", "payment_error"):
        if screen == "payment_error":
            canvas.error_banner(24, 70, 432, 36, "PAYMENT FAILED", name="banner")
        canvas.text(24, 116, "CARD NUMBER", "dark", 2, name="card_label")
        canvas.rect(24, 134, 432, 32, "white", outline="ink", name="card_field")
        canvas.text(24, 176, "EXPIRY", "dark", 2, name="expiry_label")
        canvas.rect(24, 194, 200, 32, "white", outline="ink", name="expiry_field")
        canvas.button(300, 194, 156, 44, "PAY", name="pay_button")
    elif screen == "orders":
        for i, (number, state) in enumerate((("3107", "SHIPPED"), ("2954", "DELIVERED"))):
            y = 76 + i * 52
            canvas.rect(24, y, 432, 44, "white", outline="mid", name=f"order_{i}")
            canvas.text(36, y + 15, f"ORDER {number}", "ink", 2, name=f"order_number_{i}")
            canvas.text(300, y + 15, state, "green", 2, name=f"order_state_{i}")
    else:
        canvas.spinner(240, 150, 36, phase=index % 8, name="spinner")
        canvas.text(198, 204, "LOADING", "mid", 2, name="loading")
    canvas.rect(0, 268, 480, 52, "light", name="tab_bar")
    for i, label in enumerate(("SHOP", "CART", "ORDERS")):
        canvas.text(40 + i * 160, 288, label, "dark", 2, name=f"tab_{i}")
    canvas.lighting(95 + seed % 6, gradient_percent=6)
    return canvas.provenance(
        "build_fixtures.py:draw_frame",
        {"run": run, "screen": screen, "seconds": seconds, "index": index, "seed": seed},
    )


def _fields(row):
    ident, _split, flow, ticket, logged, drawn, notes, seed, target, _p = row
    kind, start, changes = FLOWS[flow]
    events = [
        {"seconds": at, "from": a, "to": b, "action": action, "drawn_at": shown}
        for at, shown, (a, b, action) in zip(logged, drawn, changes, strict=True)
    ]
    log = {
        "seed": seed,
        "run": ident.upper(),
        "duration_seconds": DURATION_SECONDS,
        "target_characters": target,
        "events": events,
        "notes": [{"note": n, "about": about, "seconds": at} for n, about, at in notes],
    }
    frames = [
        {"timestamp_seconds": t, "path": image_path(ident, i)} for i, t in enumerate(FRAME_SECONDS)
    ]
    return {
        "frames": frames,
        "start_screen": start,
        "defect": {"ticket": ticket, "kind": kind},
        "log": log,
    }


def draw(row):
    """The canvases of one row's screenshots, in time order, each showing the screen that was
    drawn at that moment."""
    fields = _fields(row)
    shown = helpers.drawn_screens(fields)
    return [
        draw_frame(row[0].upper(), screen, frame["timestamp_seconds"], index, row[7])
        for index, (screen, frame) in enumerate(zip(shown, fields["frames"], strict=True))
    ]


def describe(row, index, screen):
    """What one screenshot shows, in words, for the manifest."""
    seconds = FRAME_SECONDS[index]
    return (
        f"An invented screenshot of a shop app's interface test, run {row[0].upper()}, taken "
        f"{seconds:g} s into the run; it shows {helpers.SCREENS[screen]}."
    )


def write_images(rows, overwrite, *, canvases=None):
    """Validate every image and its provenance before saving; return manifest entries by path.

    ``canvases``, when given, receives one list of canvases per row, in row order. A validation
    error or ``si.RegenerationMismatch`` leaves all destination PNGs unchanged. Installation is
    atomic per file, not a rollback transaction for later I/O failures."""
    images = []
    for row in rows:
        drawn = draw(row)
        shown = helpers.drawn_screens(_fields(row))
        for index, canvas in enumerate(drawn):
            images.append((canvas, image_path(row[0], index), describe(row, index, shown[index])))
        if canvases is not None:
            canvases.append(drawn)
    written = si.write_assets(images, HERE, overwrite=overwrite)
    changed = [
        f"{status}: {path}"
        for (_canvas, path, _description), (status, _entry) in zip(images, written, strict=True)
        if status != "unchanged"
    ]
    print("\n".join(changed) if changed else f"{len(images)} images unchanged")
    return sorted((entry for _status, entry in written), key=lambda entry: entry["path"])


def build_inputs_and_labels(rows, *, canvases=None, keys=None):
    """``(inputs, labels)`` from ``rows``, with the images already saved. Neither ever holds a
    model's answer, so both are always safe to regenerate, even after ``responses.json`` has
    been recorded. ``canvases`` is accepted for the scaffold's interface; the gold labels come
    from ``helpers.gold_label``, which reads the same ``drawn_at`` values the drawings were
    made from and the notes the generator placed."""
    del canvases
    inputs, labels = [], []
    for row in rows:
        ident, split = row[0], row[1]
        fields = _fields(row)
        state, questions, assets = helpers.build_request(fields, root=HERE)
        key = replay_key(state, questions, assets=assets)
        if keys is not None:
            keys.append(key)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if split != "demo":
            labels.append({"id": ident, "label": helpers.gold_label(fields, root=HERE)})
    return inputs, labels


def answers_for(row, provenance: Provenance, *, canvas=None):
    """{question name: answer} for one row: its six synthetic probabilities of yes."""
    del canvas
    return {
        name: NoulAnswer(value, provenance)
        for name, value in zip(helpers.QUESTION_NAMES, row[9], strict=True)
    }


def build_responses(rows, *, canvases=None, keys=None):
    """``{replay_key: stored response}`` from ``rows``, with the images already saved. Always
    synthetic: this script never calls Jev, so it can never produce a recorded response."""
    responses = {}
    for index, row in enumerate(rows):
        if keys is None:
            state, questions, assets = helpers.build_request(_fields(row), root=HERE)
            key = replay_key(state, questions, assets=assets)
        else:
            key = keys[index]
        canvas = None if canvases is None else canvases[index]
        answers = answers_for(row, Provenance.synthetic(), canvas=canvas)
        responses[key] = DecisionResult(answers, "synthetic").to_dict()
    return responses


def _has_synthetic_provenance(entry) -> bool:
    """Prove the result and every answer synthetic without validating answer mathematics."""
    if not isinstance(entry, dict) or entry.get("model") != "synthetic":
        return False
    if entry.keys() - {"model", "usage", "answers"}:
        return False
    answers = entry.get("answers")
    if not isinstance(answers, dict) or not answers:
        return False
    for answer in answers.values():
        if not isinstance(answer, dict):
            return False
        try:
            provenance = Provenance.from_dict(answer.get("provenance"))
        except ValueError:
            return False
        if provenance.source != "synthetic":
            return False
    return True


def _is_recorded(path: Path) -> bool:
    """True when an existing response cannot be proved synthetic; refuse ambiguous JSON.

    An empty response map contains nothing to preserve. Every entry in a nonempty map
    must have a synthetic model and consistent synthetic provenance on every answer.
    """
    if not path.exists():
        return False

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    except (ValueError, OSError, UnicodeError, RecursionError):
        raise SystemExit(
            f"refusing to overwrite {path}: cannot read responses.json to check for recorded "
            "responses (pass --force to overwrite it anyway)"
        ) from None
    if not isinstance(data, dict):
        raise SystemExit(
            f"refusing to overwrite {path}: responses.json is not a JSON object, so its "
            "provenance cannot be checked (pass --force to overwrite it anyway)"
        )
    return any(not _has_synthetic_provenance(entry) for entry in data.values())


def _unresolved_keys(inputs, responses_file: Path) -> list[str]:
    """Replay keys the just-rewritten ``inputs`` ask for that ``responses_file`` does not have,
    used only to warn when a ROWS edit has desynchronised the two."""
    if not responses_file.exists():
        return []
    try:
        data = json.loads(responses_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(data, dict):
        return []
    return [key for row in inputs for key in row["replay_keys"] if key not in data]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write this recipe's assets/ and fixtures/.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite responses.json even if recorded or its provenance cannot be checked",
    )
    parser.add_argument(
        "--overwrite-assets",
        action="store_true",
        help="accept an image that differs from the committed file (its replay keys change)",
    )
    args = parser.parse_args()
    if not ROWS:
        raise SystemExit("ROWS in build_fixtures.py is empty: add examples first")
    responses_file = HERE / "fixtures" / "responses.json"
    if args.overwrite_assets and not args.force and _is_recorded(responses_file):
        # A redrawn picture changes the replay key of every request that carries it, which would
        # orphan the recorded answers kept in responses.json; refuse before any file is touched.
        raise SystemExit(
            f"refusing --overwrite-assets: {responses_file} holds a recorded response or ambiguous provenance, and a "
            "changed picture changes its replay keys (pass --force too to rewrite both); "
            "nothing was written"
        )
    # Retain only this run's canvases and keys; independent helper calls recompute them.
    canvases = []
    try:
        entries = write_images(ROWS, args.overwrite_assets, canvases=canvases)
    except si.RegenerationMismatch as error:
        raise SystemExit(
            f"refused: {error}\nnothing else was written; to accept the redrawn picture, run "
            "python build_fixtures.py --overwrite-assets (if fixtures/responses.json holds a "
            "recorded response, that is refused too unless you pass --force as well: "
            "python build_fixtures.py --overwrite-assets --force)"
        ) from None
    # Later steps index canvases[index] by row, so write_images must add one per row, in order.
    assert len(canvases) == len(ROWS), "write_images must add exactly one canvas per row, in order"
    manifest = {"schema": 1, "assets": entries}
    (HERE / "assets-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    keys = []
    inputs, labels = build_inputs_and_labels(ROWS, canvases=canvases, keys=keys)
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    responses_file = folder / "responses.json"
    if not args.force and _is_recorded(responses_file):
        message = (
            f"refusing to overwrite {responses_file}: it holds a recorded response or ambiguous provenance "
            "(pass --force to overwrite it anyway)"
        )
        if _unresolved_keys(inputs, responses_file):
            message += (
                "\ninputs.jsonl and labels.jsonl above were rewritten from ROWS; "
                "responses.json was not, and at least one of the keys the rewritten inputs "
                "ask for is missing from it. The three files are desynchronised until you "
                "--force a rewrite or record the missing answers."
            )
        raise SystemExit(message)
    responses = build_responses(ROWS, canvases=canvases, keys=keys)
    # dump_responses is the serialization the recorder writes with (top-level keys sorted, each
    # response keeping the field order DecisionResult.to_dict() emits), so a recording's diff
    # stays limited to the values that actually changed.
    responses_file.write_text(dump_responses(responses), encoding="utf-8", newline="\n")
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(responses)} responses")


if __name__ == "__main__":
    main()
