"""Image labs on the live route (#916): what is sent, what comes back, and how each run ends.

Offline. A counting fake service answers each request from a ``respond`` function, so no SDK
client is built and no request leaves the process. The dummy key is assembled at run time.
Each test sends through ``run_selection`` with a ``LiveRun`` (or the lab's own ``run`` with
``live.backend``), and checks what the service counted: the images it received (by their bytes),
the model it was asked for, and the typed evidence the lab returned.
"""

from __future__ import annotations

import base64
import importlib.util
import itertools
import json
import sys
import types

import pytest
from PIL import Image, ImageOps

from jev_cookbook import (
    BoxAnswer,
    ChoiceAnswer,
    LiveCallError,
    NoulAnswer,
    Provenance,
    ScoreAnswer,
)
from jev_cookbook.labs import probability_islands as islands
from jev_cookbook.labs import run as run_module
from jev_cookbook.labs import seam_shift, switchback
from jev_cookbook.labs.catalog import LABS, MAX_DECISIONS, SAME_INPUT_CHALLENGES
from jev_cookbook.labs.contact_tournament import INK, components
from jev_cookbook.labs.contact_tournament import scene as board_scene
from jev_cookbook.labs.mask_test import bounds as mask_bounds
from jev_cookbook.labs.mask_test import filled
from jev_cookbook.labs.mask_test import scene as mask_scene
from jev_cookbook.labs.run import (
    LiveRun,
    LiveSettings,
    Scenario,
    SelectionError,
    run_selection,
)
from jev_cookbook.labs.trial import picture

DUMMY = "-".join(["dummy", "not", "a", "key", "0123456789"])
MODEL = "jev-1.13.0"
BOX_MODEL = "jev-1.14.0"
SYN = Provenance.synthetic()
LAB = {lab.slug: lab for lab in LABS}
_NAMES = itertools.count()


# -- a counting fake service -------------------------------------------------------------


def _body(question: dict, spec) -> dict:
    """One API-shaped answer built with the package's own answer classes."""
    kind = question["type"]
    if kind == "noul":
        out = NoulAnswer(float(spec), SYN).to_dict()
    elif kind == "choice":
        probabilities = {name: float(spec.get(name, 0.0)) for name in question["criteria"]}
        out = ChoiceAnswer.from_probabilities(probabilities, SYN).to_dict()
    elif kind == "score":
        levels = list(question["criteria"])
        out = ScoreAnswer.from_probabilities([float(p) for p in spec], levels, SYN).to_dict()
    elif kind == "box":
        edges, confidence = spec
        out = BoxAnswer(edges, confidence, SYN).to_dict()
    else:  # pragma: no cover - a question type these tests never send
        raise TypeError(kind)
    del out["provenance"]
    return out


class Resp:
    def __init__(self, body: dict) -> None:
        self._body = body
        self.request_id = "req-image-live"

    def model_dump_json(self) -> str:
        return json.dumps(self._body)


class Service:
    """Counts every request. ``respond(request)`` gives one spec per question name."""

    def __init__(self, respond, *, error: BaseException | None = None) -> None:
        self.respond = respond
        self.error = error
        self.calls: list[dict] = []

    def system_one(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        specs = self.respond(kwargs)
        answers = {name: _body(q, specs[name]) for name, q in kwargs["questions"].items()}
        usage = {"input_tokens": 100, "output_tokens": 5}
        return Resp({"model": kwargs["model"], "usage": usage, "answers": answers})

    def close(self) -> None:
        pass


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    monkeypatch.setattr(run_module, "_RUNS", {})
    if importlib.util.find_spec("typesafe_sdk") is None:
        # The py3.10 shards do not install the optional SDK; the run never reaches the network.
        stub = types.ModuleType("typesafe_sdk")

        class RetryPolicy:
            def __init__(self, **options):
                self.options = options

        class Image:
            def __init__(self, data):
                self.data = data

        stub.RetryPolicy, stub.Image = RetryPolicy, Image
        monkeypatch.setitem(sys.modules, "typesafe_sdk", stub)
    return monkeypatch


BOX_LABS = {"probability_islands", "switchback", "ocr_check"}


def route(slug, respond, *, challenge=False, error=None, max_requests=25, **settings):
    """Run one scenario on the live route. Returns ``(report, service)``.

    Box labs default to the pinned Box model; every other lab to ``MODEL``.
    """
    service = Service(respond, error=error)
    model = BOX_MODEL if slug in BOX_LABS else MODEL
    options = dict(model=model, max_requests=max_requests, max_retries=0)
    options.update(settings)
    name = f"{slug}-{next(_NAMES)}"
    with LiveRun(name, LiveSettings(**options), client=service, sleep=lambda s: None) as live_run:
        report = run_selection([Scenario(LAB[slug], challenge)], live=live_run)
    return report, service


def sent_bytes(asset) -> bytes:
    """The PNG bytes the SDK received for one image reference."""
    return asset.data


def expected_bytes(image) -> bytes:
    """The PNG bytes a lab sends for ``image``, from the lab's own encoder."""
    return base64.b64decode(picture(image)["data_base64"])


def box_edges(window, tray_box):
    """Normalized edges, inside ``window``, for a box given in tray pixels."""
    x, y, end_x, end_y = window
    left, top, right, bottom = tray_box
    width, height = end_x - x, end_y - y
    return dict(
        left=(left - x) / width,
        top=(top - y) / height,
        right=(right - x) / width,
        bottom=(bottom - y) / height,
    )


# -- seam_shift --------------------------------------------------------------------------

SEAM_STARTS = (0, 320, 640, 160, 480)  # the fixed grid, then the two half-tile crops


def seam_respond(levels):
    """``levels`` maps a start column to its three probabilities. Other crops score no match."""

    def respond(request):
        return {
            name: levels.get(int(name.split("_")[1]), [1.0, 0.0, 0.0])
            for name in request["questions"]
        }

    return respond


def seam_crop(start):
    return seam_shift.scene().crop((start, 0, start + seam_shift.TILE, 320))


def test_seam_live_sends_each_crop_as_the_image_it_names(live):
    report, service = route("seam_shift", seam_respond({320: [0, 0, 1]}), images=True)
    assert report.complete and len(service.calls) == 2
    for request in service.calls:
        assert set(request["assets"]) == {
            f"<tile_{name.split('_')[1]}>" for name in request["questions"]
        }
        for name in request["questions"]:
            start = int(name.split("_")[1])
            assert sent_bytes(request["assets"][f"<tile_{start}>"]) == expected_bytes(
                seam_crop(start)
            )
    assert [c["model"] for c in service.calls] == [MODEL, MODEL]


def test_seam_live_whole_boat_in_the_half_tile_crop_covers_all_the_target(live):
    report, _ = route("seam_shift", seam_respond({160: [0, 0, 1]}), images=True)
    result = report.results[0]
    assert result.evidence["outcome"] == "Winning crop covers 100% of the target width"
    assert result.evidence["details"]["augmented"]["left"] == 160
    assert result.live["decisions"] == 2 and result.live["attempts"] == 2
    assert result.live["model_returned"] == [MODEL]


def test_seam_live_a_fragment_at_the_left_edge_covers_half_the_target(live):
    levels = {0: [0, 1, 0]}  # expected score 1.0, a fragment on average, and the others zero
    report, _ = route("seam_shift", seam_respond(levels), images=True)
    details = report.results[0].evidence["details"]
    assert details["augmented"]["left"] == 0
    assert details["augmented"]["coverage"] == pytest.approx(0.5)
    assert report.results[0].evidence["outcome"] == "Winning crop covers 50% of the target width"


def test_seam_live_a_tie_keeps_the_leftmost_crop(live):
    report, _ = route("seam_shift", seam_respond({s: [0, 1, 0] for s in SEAM_STARTS}), images=True)
    assert report.results[0].evidence["details"]["augmented"]["left"] == 0


@pytest.mark.parametrize(
    "levels, outcome",
    [
        # Best expected score 0.99: under the cutoff, so no crop wins.
        ({320: [0.01, 0.99, 0]}, "No winning crop: no crop reaches a matching fragment"),
        # Best expected score exactly 1.0: a winner, and the 320 crop covers half the target.
        ({320: [0, 1, 0]}, "Winning crop covers 50% of the target width"),
    ],
)
def test_seam_live_no_winner_cutoff_holds_on_both_sides(live, levels, outcome):
    all_no_match = {s: [1.0, 0.0, 0.0] for s in SEAM_STARTS}
    report, _ = route("seam_shift", seam_respond(all_no_match | levels), images=True)
    assert report.results[0].evidence["outcome"] == outcome


def test_seam_live_a_winner_covering_no_target_still_reports_zero_percent(live):
    # Documented limit (labs/seam_shift.md): the scripted challenge keeps this outcome as it is.
    report, _ = route("seam_shift", seam_respond({480: [0, 0, 1]}), images=True)
    assert report.results[0].evidence["outcome"] == "Winning crop covers 0% of the target width"


def test_seam_live_images_must_be_allowed_before_anything_is_sent(live):
    service = Service(seam_respond({}))
    with LiveRun("seam-noimg", LiveSettings(model=MODEL, max_requests=25), client=service) as run:
        with pytest.raises(SelectionError, match="images=True"):
            run_selection([Scenario(LAB["seam_shift"])], live=run)
    assert service.calls == []


def test_seam_live_budget_stops_the_second_request_without_a_third(live):
    report, service = route(
        "seam_shift", seam_respond({320: [0, 0, 1]}), images=True, max_requests=1
    )
    assert len(service.calls) == 1
    assert report.stop is not None and report.stop.reason == "budget exhausted"
    assert report.results == ()


def test_seam_live_technical_failure_is_not_an_answer(live):
    report, service = route("seam_shift", seam_respond({}), images=True, error=TimeoutError("slow"))
    assert report.results == () and report.stop.reason == "service error"
    assert len(service.calls) == 1


# -- contact_tournament ------------------------------------------------------------------

# Key ids on the board: heat 1 is 1-4, heat 2 is 5-8, heat 3 is 9-12. Key 8 is letter D in heat 2.
KEY_8_HEAT_2 = {"A": 5, "B": 6, "C": 7, "D": 8}


def tournament(*, heat1=None, heat2=None, heat3=None, final=None, matches=None):
    """Answers for each round. Probabilities are keyed by the letter the round shows."""
    heats = {
        "heat 1": heat1 or {"C": 0.61, "NONE": 0.39},
        "heat 2": heat2 or {"C": 0.3, "D": 0.7},
        "heat 3": heat3 or {"A": 0.05, "NONE": 0.95},
    }
    final_answer = final or {"A": 0.11, "B": 0.81, "NONE": 0.08}
    verdict = matches if matches is not None else 0.96

    def respond(request):
        if "matches" in request["questions"]:
            return {"matches": verdict if request["state"]["id"] == 8 else 0.09}
        round_name = request["state"]["round"]
        table = final_answer if round_name == "final" else heats[round_name]
        return {"pick": table}

    return respond


def test_tournament_default_answers_locate_key_eight_and_send_its_crop(live):
    report, service = route("contact_tournament", tournament(), images=True)
    board = board_scene()
    boxes = dict(enumerate(components(board), start=1))
    result = report.results[0]
    assert result.evidence["outcome"] == "Located key 8"
    assert result.evidence["details"]["bounds"] == list(boxes[8])
    assert result.live["decisions"] == 5 and len(service.calls) == 5
    # The last request is the isolated key, cut from the board and enlarged. Its bytes are the
    # bytes the lab built, not a copy of anything else.
    crop = ImageOps.pad(board.crop(boxes[8]), (480, 320), Image.Resampling.NEAREST, color=INK)
    last = service.calls[-1]
    assert sent_bytes(last["assets"]["<crop>"]) == expected_bytes(crop)


def test_tournament_a_different_heat_two_vote_sends_a_different_final(live):
    report, service = route(
        "contact_tournament", tournament(heat2={"C": 0.7, "D": 0.3}), images=True
    )
    result = report.results[0]
    assert result.evidence["outcome"] == "Review key 7"
    assert result.evidence["details"]["finalists"] == [3, 7]
    assert result.evidence["details"]["bounds"] is None


def test_tournament_the_scripted_control_changes_the_heat_two_vote_only(live):
    default = route("contact_tournament", tournament(), images=True)[0]
    control = route("contact_tournament", tournament(heat2={"C": 0.7, "D": 0.3}), images=True)[0]
    assert default.results[0].evidence["details"]["finalists"] == [3, 8]
    assert control.results[0].evidence["details"]["finalists"] == [3, 7]


@pytest.mark.parametrize(
    "heat1",
    [
        {"C": 0.57, "NONE": 0.43},  # lead 0.14, under the 0.15 cutoff
        {"C": 0.5, "NONE": 0.5},  # a tie
    ],
)
def test_tournament_close_calls_stop_before_advancing(live, heat1):
    report, service = route("contact_tournament", tournament(heat1=heat1), images=True)
    assert report.results[0].evidence["outcome"] == "Review a close call in heat 1"
    assert report.results[0].live["decisions"] == 1
    assert len(service.calls) == 1


def test_tournament_a_lead_just_over_the_cutoff_advances(live):
    report, service = route(
        "contact_tournament", tournament(heat1={"C": 0.58, "NONE": 0.42}), images=True
    )
    assert report.results[0].evidence["outcome"] == "Located key 8"
    assert len(service.calls) == 5


def test_tournament_a_lead_of_exactly_0_15_is_not_a_close_call(live):
    report, _ = route(
        "contact_tournament", tournament(heat1={"C": 0.575, "NONE": 0.425}), images=True
    )
    assert report.results[0].evidence["outcome"] == "Located key 8"


def test_tournament_no_qualifier_skips_the_final_and_the_verifier(live):
    report, service = route(
        "contact_tournament",
        tournament(heat1={"C": 0.05, "NONE": 0.95}, heat2={"C": 0.05, "D": 0.0, "NONE": 0.95}),
        images=True,
    )
    evidence = report.results[0].evidence
    assert evidence["outcome"] == "No qualifier"
    assert evidence["details"]["finalists"] == []
    assert len(service.calls) == 3


def test_tournament_a_final_that_answers_none_goes_to_review(live):
    report, _ = route(
        "contact_tournament", tournament(final={"NONE": 0.95, "A": 0.05}), images=True
    )
    assert report.results[0].evidence["outcome"] == "Review the final"


def test_tournament_a_close_final_goes_to_review(live):
    report, _ = route("contact_tournament", tournament(final={"A": 0.5, "B": 0.5}), images=True)
    assert report.results[0].evidence["outcome"] == "Review the final"


@pytest.mark.parametrize("confidence, located", [(0.84, False), (0.85, True)])
def test_tournament_verifier_cutoff_holds_on_both_sides(live, confidence, located):
    report, _ = route("contact_tournament", tournament(matches=confidence), images=True)
    evidence = report.results[0].evidence
    assert (evidence["outcome"] == "Located key 8") is located
    assert (evidence["details"]["bounds"] is not None) is located
    if not located:
        assert evidence["outcome"] == "Review key 8"


def test_tournament_budget_stops_before_the_verifier_without_overspending(live):
    report, service = route("contact_tournament", tournament(), images=True, max_requests=4)
    assert len(service.calls) == 4
    assert report.stop is not None and report.stop.reason == "budget exhausted"
    assert report.stop.attempts == 4 and report.results == ()


def test_tournament_five_is_the_lab_bound_and_the_default_uses_all_of_it(live):
    assert MAX_DECISIONS["contact_tournament"] == (5, 5)
    report, service = route("contact_tournament", tournament(), images=True)
    assert len(service.calls) == MAX_DECISIONS["contact_tournament"][0]
    assert report.results[0].live["model_returned"] == [MODEL]


# -- mask_test ---------------------------------------------------------------------------

MASK_DEFAULT = [
    ((0.89, 0.96), (0.06, 0.95)),
    ((0.09, 0.97), (0.09, 0.97)),
    ((0.31, 0.12), (0.03, 0.13)),
    ((0.25, 0.21), (0.05, 0.19)),
    ((0.31, 0.18), (0.02, 0.14)),
    ((0.67, 0.95), (0.10, 0.94)),
]


def mask_respond(rows):
    """Twelve requests in order: each tile as drawn, then with its hole filled."""
    readings = iter([pair for row in rows for pair in row])

    def respond(request):
        match, outline = next(readings)
        return {"match": match, "outline": outline}

    return respond


def test_mask_live_sends_each_tile_as_drawn_and_then_filled(live):
    report, service = route("mask_test", mask_respond(MASK_DEFAULT), images=True)
    assert report.complete and len(service.calls) == 12
    sheet_image = mask_scene()
    tile = sheet_image.crop(mask_bounds(0))
    assert sent_bytes(service.calls[0]["assets"]["<tile>"]) == expected_bytes(tile)
    assert sent_bytes(service.calls[1]["assets"]["<tile>"]) == expected_bytes(filled(tile))


def test_mask_live_default_readings_accept_a_after_checks(live):
    report, _ = route("mask_test", mask_respond(MASK_DEFAULT), images=True)
    evidence = report.results[0].evidence
    assert evidence["outcome"] == "Largest drop selects A. Accept A after checks."
    assert evidence["details"]["accepted"] == "A" and evidence["details"]["lead"] == 0.26


@pytest.mark.parametrize("f_before, accepted", [(0.83, True), (0.84, False)])
def test_mask_live_lead_cutoff_of_0_10_holds_on_both_sides(live, f_before, accepted):
    rows = [list(row) for row in MASK_DEFAULT]
    rows[5] = [(f_before, 0.95), (0.10, 0.94)]
    report, _ = route("mask_test", mask_respond(rows), images=True)
    details = report.results[0].evidence["details"]
    assert (details["accepted"] == "A") is accepted
    assert details["lead"] == (0.1 if accepted else 0.09)
    if not accepted:
        assert report.results[0].evidence["outcome"].endswith("Send to review.")


def test_mask_live_a_tie_for_largest_drop_names_no_unique_drop(live):
    rows = [list(row) for row in MASK_DEFAULT]
    rows[5] = [(0.89, 0.94), (0.06, 0.94)]  # F ties A on drop; its outline is still fine
    report, _ = route("mask_test", mask_respond(rows), images=True)
    evidence = report.results[0].evidence
    assert evidence["outcome"] == "No unique positive drop. Send to review."
    assert evidence["details"]["largest_drop"] is None


def test_mask_live_a_failed_outline_check_sends_the_leader_to_review(live):
    rows = [list(row) for row in MASK_DEFAULT]
    rows[0] = [(0.89, 0.70), (0.06, 0.70)]  # A's outline is below 0.80
    report, _ = route("mask_test", mask_respond(rows), images=True)
    evidence = report.results[0].evidence
    assert evidence["outcome"] == "Largest drop selects A. Send to review."
    assert evidence["details"]["leader_checks"]["diamond"] is False


def test_mask_live_no_drop_at_all_is_a_review_not_an_acceptance(live):
    rows = [[(0.5, 0.9), (0.5, 0.9)] for _ in range(6)]
    report, _ = route("mask_test", mask_respond(rows), images=True)
    assert report.results[0].evidence["outcome"] == "No unique positive drop. Send to review."


def test_mask_live_budget_stops_mid_sheet_without_overspending(live):
    report, service = route("mask_test", mask_respond(MASK_DEFAULT), images=True, max_requests=5)
    assert len(service.calls) == 5
    assert report.stop is not None and report.stop.reason == "budget exhausted"


def test_mask_live_needs_images_before_anything_is_sent(live):
    service = Service(mask_respond(MASK_DEFAULT))
    with LiveRun("mask-noimg", LiveSettings(model=MODEL, max_requests=25), client=service) as run:
        with pytest.raises(SelectionError):
            run_selection([Scenario(LAB["mask_test"])], live=run)
    assert service.calls == []


# -- probability_islands (Box) -----------------------------------------------------------

COARSE = {"A7": 0.40, "B2": 0.24, "B4": 0.22, "B3": 0.11, "NONE": 0.03}
CLOSE_UP_BOX = (200, 210, 600, 270)  # the connector, in tray pixels, as the default run marks it


def island_respond(*, coarse=COARSE, present=0.96, box=CLOSE_UP_BOX, confidence=0.95):
    def respond(request):
        if "cell" in request["questions"]:
            return {"cell": coarse}
        edges = box_edges(request["state"]["window"], box) if box is not None else None
        out = {"present": present}
        if "where" in request["questions"]:
            out["where"] = (edges or dict(left=0, top=0, right=0, bottom=0), confidence)
        return out

    return respond


def test_islands_live_default_answers_mark_the_connector_and_send_both_views(live):
    report, service = route("probability_islands", island_respond(), images=True)
    result = report.results[0]
    assert result.evidence["outcome"] == "Mark the connector"
    assert result.evidence["details"]["box"] == list(CLOSE_UP_BOX)
    assert result.live["decisions"] == 2
    tray = islands.scene()
    assert sent_bytes(service.calls[0]["assets"]["<tray>"]) == expected_bytes(tray)
    window = tuple(result.evidence["details"]["crop"])
    assert sent_bytes(service.calls[1]["assets"]["<crop>"]) == expected_bytes(
        islands.scene(marked=False).crop(window)
    )
    assert result.live["model_requested"] == BOX_MODEL
    assert result.live["model_returned"] == [BOX_MODEL]


@pytest.mark.parametrize("presence, marked", [(0.79, False), (0.80, True)])
def test_islands_presence_cutoff_holds_on_both_sides(live, presence, marked):
    report, _ = route("probability_islands", island_respond(present=presence), images=True)
    outcome = report.results[0].evidence["outcome"]
    assert (outcome == "Mark the connector") is marked
    assert outcome == ("Mark the connector" if marked else "Withhold the location")


@pytest.mark.parametrize("confidence, marked", [(0.79, False), (0.80, True), (None, False)])
def test_islands_box_confidence_is_read_and_a_missing_one_is_withheld(live, confidence, marked):
    report, _ = route("probability_islands", island_respond(confidence=confidence), images=True)
    evidence = report.results[0].evidence
    assert (evidence["outcome"] == "Mark the connector") is marked
    assert evidence["details"]["box"] == (list(CLOSE_UP_BOX) if marked else None)
    assert evidence["details"]["confidence"] == confidence


@pytest.mark.parametrize(
    "box, marked",
    [
        ((200, 210, 600, 269), False),  # 59 pixels tall: shorter than one connector ring
        ((200, 210, 600, 270), True),  # 60 pixels tall: exactly one ring
        ((300, 300, 301, 301), False),  # a single pixel
        ((200, 210, 259, 270), False),  # 59 pixels wide
        ((200, 210, 260, 270), True),  # 60 pixels wide
    ],
)
def test_islands_box_size_cutoff_holds_on_both_sides(live, box, marked):
    report, _ = route("probability_islands", island_respond(box=box), images=True)
    evidence = report.results[0].evidence
    assert (evidence["outcome"] == "Mark the connector") is marked
    if not marked:
        assert evidence["outcome"] == (
            "Withhold the location: the box is smaller than one connector ring"
        )
        assert evidence["details"]["box"] is None


def test_islands_no_region_is_an_early_exit_with_no_close_up(live):
    report, service = route(
        "probability_islands",
        island_respond(coarse={"NONE": 0.9, "A7": 0.1}),
        images=True,
    )
    assert report.results[0].evidence["outcome"] == "No clear region to inspect"
    assert report.results[0].evidence["details"]["crop"] is None
    assert len(service.calls) == 1


def test_islands_a_tie_between_two_regions_is_no_clear_region(live):
    tie = {"A7": 0.4, "B2": 0.4, "NONE": 0.2}
    report, service = route("probability_islands", island_respond(coarse=tie), images=True)
    assert report.results[0].evidence["outcome"] == "No clear region to inspect"
    assert len(service.calls) == 1


def test_islands_refuses_other_models_and_missing_images_with_zero_requests(live):
    service = Service(island_respond())
    live_run = LiveRun(
        "isl-model", LiveSettings(model=MODEL, max_requests=5, images=True), client=service
    )
    with live_run as run:
        with pytest.raises(SelectionError, match="jev-1.14.0"):
            run_selection([Scenario(LAB["probability_islands"])], live=run)
    assert service.calls == []
    service = Service(island_respond())
    with LiveRun("isl-noimg", LiveSettings(model=BOX_MODEL, max_requests=5), client=service) as run:
        with pytest.raises(SelectionError, match="images=True"):
            run_selection([Scenario(LAB["probability_islands"])], live=run)
    assert service.calls == []


def test_islands_budget_stops_before_the_close_up(live):
    report, service = route("probability_islands", island_respond(), images=True, max_requests=1)
    assert len(service.calls) == 1
    assert report.stop is not None and report.stop.reason == "budget exhausted"
    assert report.results == ()


def test_islands_saved_answers_rescore_under_a_new_cutoff_with_no_request():
    coarse = dict(COARSE)
    at_ten = islands.rank_islands(coarse, 0.10)
    at_twelve = islands.rank_islands(coarse, 0.12)
    assert any("B3" in cells for _, cells in at_ten)
    assert all("B3" not in cells for _, cells in at_twelve)


# -- switchback (Box) --------------------------------------------------------------------

SWITCH_TILE_NAMES = list(switchback.tile_bounds())
SWITCH_SCORES = {
    "t140_280": [0, 0.05, 0.95],  # expected 1.95
    "t280_280": [0.1, 0.45, 0.45],  # expected 1.35
    "t0_280": [0.1, 0.6, 0.3],  # expected 1.20
}


def switch_crops():
    return switchback.tile_crops()


def switch_respond(
    *, scores=None, vote=("t140_280", "t140_280"), design=None, seal=None, after=0.04
):
    """A respond function for the eight requests, keyed by the question each one asks."""
    crops = {name: expected_bytes(crop) for name, crop in switch_crops().items()}
    scores = {**{name: [0.9, 0.1, 0.0] for name in SWITCH_TILE_NAMES}, **(scores or SWITCH_SCORES)}
    checks = iter([0.96, after])  # the first check reads the drawn tile, the second the covered one
    design_answer = design or {"three": 0.95, "pair": 0.03, "NONE": 0.02}
    seal_answer = (
        seal
        if seal is not None
        else (dict(left=100 / 280, top=100 / 280, right=180 / 280, bottom=180 / 280), 0.95)
    )
    picks = iter(vote)

    def respond(request):
        questions = request["questions"]
        if "pick" in questions:
            wanted = next(picks)
            letter = None
            for label, asset in request["assets"].items():
                for name, data in crops.items():
                    if sent_bytes(asset) == data and name == wanted:
                        letter = label.strip("<>")
            return {"pick": {letter: 0.9, "NONE": 0.1}}
        if "design" in questions:
            return {"design": design_answer}
        if "seal" in questions:
            return {"seal": seal_answer}
        if "pattern" in questions:
            return {"pattern": next(checks), "rim": 0.97}
        return {name: scores[name] for name in questions}

    return respond


def test_switchback_default_answers_mark_the_seal_and_use_all_eight_requests(live):
    report, service = route("switchback", switch_respond(), images=True)
    result = report.results[0]
    assert result.evidence["outcome"] == "Mark the three-dot seal"
    details = result.evidence["details"]
    assert details["box"] == [240, 380, 320, 460] and details["tile"] == [140, 280, 420, 560]
    assert result.live["decisions"] == 8 and len(service.calls) == 8
    assert MAX_DECISIONS["switchback"] == (8, 8)


def test_switchback_each_asset_is_the_crop_or_altered_crop_it_names(live):
    report, service = route("switchback", switch_respond(), images=True)
    assert report.complete
    tile = (140, 280, 420, 560)
    image = switchback.scene()
    design_request = next(c for c in service.calls if "design" in c["questions"])
    assert sent_bytes(design_request["assets"]["<view>"]) == expected_bytes(image.crop(tile))
    checks = [c for c in service.calls if "pattern" in c["questions"]]
    proposal = report.results[0].evidence["details"]["proposal"]
    altered = switchback.cover_center(image, tuple(proposal))
    assert sent_bytes(checks[0]["assets"]["<view>"]) == expected_bytes(image.crop(tile))
    assert sent_bytes(checks[1]["assets"]["<view>"]) == expected_bytes(altered.crop(tile))


def test_switchback_the_control_changes_only_the_scripted_after_reading(live):
    # Live control: the same requests, with a stronger "after" reading on the second check.
    default, _ = route("switchback", switch_respond(), images=True)
    control, _ = route("switchback", switch_respond(after=0.91), images=True)
    assert default.results[0].evidence["outcome"] == "Mark the three-dot seal"
    assert control.results[0].evidence["outcome"] == "Review the proposed seal"
    assert control.results[0].evidence["details"]["box"] is None


def test_switchback_an_empty_shortlist_stops_with_every_key_present(live):
    scores = {name: [1.0, 0.0, 0.0] for name in SWITCH_TILE_NAMES}
    report, service = route("switchback", switch_respond(scores=scores), images=True)
    details = report.results[0].evidence["details"]
    assert report.results[0].evidence["outcome"] == "Review the shortlist"
    assert details["shortlist"] == [] and details["box"] is None
    assert details["tile"] is None and details["proposal"] is None and details["readings"] is None
    assert len(service.calls) == 2


def test_switchback_a_tie_at_the_cutoff_withholds_the_shortlist(live):
    scores = dict(SWITCH_SCORES) | {"t0_0": [0.1, 0.6, 0.3], "t0_140": [0.1, 0.6, 0.3]}
    report, _ = route("switchback", switch_respond(scores=scores), images=True)
    assert report.results[0].evidence["outcome"] == "Review the shortlist"


def test_switchback_votes_that_name_different_tiles_stop_before_the_design(live):
    report, service = route(
        "switchback",
        switch_respond(vote=("t140_280", "t280_280")),
        images=True,
        model=BOX_MODEL,
    )
    details = report.results[0].evidence["details"]
    assert report.results[0].evidence["outcome"] == "Review the tile votes"
    assert details["tile"] is None and details["proposal"] is None
    assert len(service.calls) == 4


@pytest.mark.parametrize("probability, reviewed", [(0.79, "Review the design"), (0.80, None)])
def test_switchback_design_cutoff_holds_on_both_sides(live, probability, reviewed):
    design = {"three": probability, "pair": 1 - probability, "NONE": 0.0}
    report, _ = route("switchback", switch_respond(design=design), images=True)
    outcome = report.results[0].evidence["outcome"]
    if reviewed:
        assert outcome == reviewed
        assert report.results[0].evidence["details"]["proposal"] is None
    else:
        assert outcome != "Review the design"


@pytest.mark.parametrize(
    "confidence, reviewed", [(None, "Review the box"), (0.79, "Review the box")]
)
def test_switchback_a_missing_or_low_box_confidence_is_reviewed(live, confidence, reviewed):
    seal = (dict(left=0.357, top=0.357, right=0.643, bottom=0.643), confidence)
    report, _ = route("switchback", switch_respond(seal=seal), images=True)
    details = report.results[0].evidence["details"]
    assert report.results[0].evidence["outcome"] == reviewed
    assert details["box"] is None and details["proposal"] is None and details["readings"] is None


def test_switchback_a_budget_stop_before_the_proposal_keeps_no_proposal(live):
    report, service = route("switchback", switch_respond(), images=True, max_requests=3)
    assert len(service.calls) == 3
    assert report.stop is not None and report.stop.reason == "budget exhausted"
    assert report.results == ()
    assert report.stop.partial_trace  # the requests it did get are kept as a partial


def test_switchback_technical_failure_is_not_a_model_disagreement(live):
    report, service = route(
        "switchback", switch_respond(), images=True, error=LiveCallError("down")
    )
    assert report.results == () and report.stop.reason == "service error"
    assert len(service.calls) == 1


def test_switchback_refuses_a_non_box_model_with_zero_requests(live):
    service = Service(switch_respond())
    with LiveRun(
        "sw-model", LiveSettings(model=MODEL, max_requests=25, images=True), client=service
    ) as run:
        with pytest.raises(SelectionError, match="jev-1.14.0"):
            run_selection([Scenario(LAB["switchback"])], live=run)
    assert service.calls == []


# -- preview: what will be sent, described, with no bytes -------------------------------


def test_preview_names_each_crop_with_where_it_sits_in_the_full_image():
    plan = run_module.preview(
        [Scenario(LAB["seam_shift"])], LiveSettings(model=MODEL, max_requests=5, images=True)
    )
    text = plan.text()
    assert "image <tile_320>: 320x320 png (bytes not shown)" in text
    assert "shows: columns 320 to 640 of the 960 x 320 scene, full height" in text
    assert "column u of this crop is column 320 + u of the scene" in text


def test_preview_maps_switchback_crops_back_to_sheet_pixels():
    plan = run_module.preview(
        [Scenario(LAB["switchback"])], LiveSettings(model=BOX_MODEL, max_requests=8, images=True)
    )
    text = plan.text()
    assert (
        "tile t140_280: (left, top, right, bottom) = (140, 280, 420, 560) of the 840 x 560" in text
    )


def test_preview_says_the_same_input_challenges_are_scripted_controls():
    selection = [
        Scenario(LAB[slug], True)
        for slug in ("seam_shift", "contact_tournament", "mask_test", "switchback")
    ]
    text = run_module.preview(
        selection, LiveSettings(model=BOX_MODEL, max_requests=40, images=True)
    ).text()
    assert (
        "Same input: seam_shift/challenge, contact_tournament/challenge, mask_test/challenge, switchback/challenge"
        in text
    )
    assert "changes only scripted answers" in text


def test_a_mixed_run_with_an_incompatible_model_sends_nothing(live):
    service = Service(island_respond())
    with LiveRun(
        "mixed", LiveSettings(model=MODEL, max_requests=25, images=True), client=service
    ) as run:
        with pytest.raises(SelectionError, match="jev-1.14.0"):
            run_selection(
                [Scenario(LAB["seam_shift"]), Scenario(LAB["probability_islands"])], live=run
            )
    assert service.calls == []


def test_no_request_or_result_carries_image_bytes_or_the_key(live):
    report, service = route("switchback", switch_respond(), images=True)
    serialised = json.dumps(
        [
            report.as_dict(),
            run_module.preview(
                [Scenario(LAB["switchback"])],
                LiveSettings(model=BOX_MODEL, max_requests=8, images=True),
            ).as_dict(full=True),
        ]
    )
    assert "data_base64" not in serialised and "iVBORw0" not in serialised
    assert DUMMY not in serialised
    assert all(
        not isinstance(v, bytes) for v in report.results[0].evidence["trace"][0]["assets"].values()
    )


def test_a_different_model_in_the_answer_is_a_model_mismatch_not_a_review(live):
    class Other(Service):
        def system_one(self, **kwargs):
            response = super().system_one(**kwargs)
            body = json.loads(response.model_dump_json())
            body["model"] = "jev-1.13.1"
            return Resp(body)

    service = Other(seam_respond({160: [0, 0, 1]}))
    with LiveRun(
        "mismatch", LiveSettings(model=MODEL, max_requests=25, images=True), client=service
    ) as run:
        report = run_selection([Scenario(LAB["seam_shift"])], live=run)
    assert report.results == () and report.stop.reason == "model mismatch"
    assert len(service.calls) == 1


# -- ocr_check (Box) and feeder_visits on the live route (#916) --------------------------

from jev_cookbook.labs import feeder_visits, ocr_check  # noqa: E402

OCR_NORMAL = dict(left=0.28125, top=0.375, right=0.71875, bottom=0.625)
OCR_CLOSE_UP = dict(left=0.17, top=0.325, right=0.83, bottom=0.675)


def ocr_respond(*, full_plate=OCR_NORMAL, full_confidence=0.91, detail_confidence=0.91):
    """Both views answer; the number is judged for the candidate the request names."""

    def respond(request):
        full = request["state"]["photo"] == "<drawer>"
        match = {"318": 0.97 if full else 0.99, "316": 0.84 if full else 0.12}
        edges = full_plate if full else OCR_CLOSE_UP
        confidence = full_confidence if full else detail_confidence
        return {
            "visible": 0.98,
            "matches": match[request["state"]["candidate"]],
            "plate": (edges, confidence),
        }

    return respond


def test_ocr_live_accepts_the_default_and_sends_both_views_it_names(live):
    report, service = route("ocr_check", ocr_respond(), images=True)
    result = report.results[0]
    assert result.evidence["outcome"] == "Accept OCR candidate"
    assert result.live["decisions"] == 2 and result.live["model_returned"] == [BOX_MODEL]
    drawer = ocr_check.draw_drawer()
    assert sent_bytes(service.calls[0]["assets"]["<drawer>"]) == expected_bytes(drawer)
    plate = BoxAnswer(OCR_NORMAL, 0.91, SYN)
    crop, _ = ocr_check.close_up(plate, drawer)
    assert sent_bytes(service.calls[1]["assets"]["<crop>"]) == expected_bytes(crop)


def test_ocr_live_the_challenge_candidate_is_a_different_input(live):
    report, _ = route("ocr_check", ocr_respond(), challenge=True, images=True)
    assert report.results[0].evidence["outcome"] == "Review OCR candidate"
    assert report.results[0].evidence["details"]["candidate"] == "316"


def test_ocr_live_a_box_over_the_whole_photo_is_a_review_of_location(live):
    whole = dict(left=0.0, top=0.0, right=1.0, bottom=1.0)
    report, service = route("ocr_check", ocr_respond(full_plate=whole), images=True)
    evidence = report.results[0].evidence
    assert evidence["outcome"] == "Review plate location"
    assert evidence["details"]["mapped_pixels"] is None
    assert len(service.calls) == 2  # both views were still sent and paid for


@pytest.mark.parametrize(
    "confidence, outcome",
    [
        (None, "Review plate location"),
        (0.0, "Review plate location"),
        (0.79, "Review plate location"),
        (0.80, "Accept OCR candidate"),
    ],
)
def test_ocr_live_the_plate_confidence_is_read_and_a_missing_one_is_not_certainty(
    live, confidence, outcome
):
    report, _ = route("ocr_check", ocr_respond(full_confidence=confidence), images=True)
    assert report.results[0].evidence["outcome"] == outcome


def test_ocr_live_budget_stops_before_the_close_up(live):
    report, service = route("ocr_check", ocr_respond(), images=True, max_requests=1)
    assert len(service.calls) == 1 and report.results == ()
    assert report.stop.reason == "budget exhausted"


def test_ocr_live_a_technical_failure_is_not_a_location_review(live):
    report, _ = route("ocr_check", ocr_respond(), images=True, error=TimeoutError("slow"))
    assert report.results == () and report.stop.reason == "service error"


def test_ocr_live_refuses_the_wrong_model_before_any_request(live):
    service = Service(ocr_respond())
    with LiveRun(
        "ocr-model", LiveSettings(model=MODEL, max_requests=5, images=True), client=service
    ) as run:
        with pytest.raises(SelectionError, match="jev-1.14.0"):
            run_selection([Scenario(LAB["ocr_check"])], live=run)
    assert service.calls == []


# feeder_visits: five photos, one request each, two Choice questions per request.

FEEDER_LEFT = [
    {"cardinal": 0.95, "jay": 0.05},
    {"blocked": 0.94, "empty": 0.06},
    {"cardinal": 0.87, "jay": 0.13},
    {"cardinal": 0.93, "jay": 0.07},
    {"empty": 0.96, "blocked": 0.04},
]
FEEDER_RIGHT = [
    {"empty": 0.95, "jay": 0.05},
    {"jay": 0.92, "cardinal": 0.08},
    {"jay": 0.92, "cardinal": 0.08},
    {"empty": 0.95, "jay": 0.05},
    {"empty": 0.95, "jay": 0.05},
]


def feeder_respond(left=FEEDER_LEFT, right=FEEDER_RIGHT):
    def respond(request):
        t = request["state"]["timestamp_seconds"]
        return {"left": left[t], "right": right[t]}

    return respond


def test_feeder_live_sends_each_frame_as_the_photo_it_names(live):
    report, service = route("feeder_visits", feeder_respond(), images=True)
    result = report.results[0]
    assert result.evidence["outcome"] == "Logged 2 feeder visits"
    assert result.live["decisions"] == 5 and len(service.calls) == 5
    frames = feeder_visits.frames()
    for t, call in enumerate(service.calls):
        assert sent_bytes(call["assets"]["<frame>"]) == expected_bytes(frames[t])


def test_feeder_live_the_challenge_sends_a_different_middle_photo(live):
    default_calls = route("feeder_visits", feeder_respond(), images=True)[1].calls
    challenge_report, challenge_calls = route(
        "feeder_visits", feeder_respond(), challenge=True, images=True
    )
    assert sent_bytes(default_calls[2]["assets"]["<frame>"]) != sent_bytes(
        challenge_calls.calls[2]["assets"]["<frame>"]
    )
    assert sent_bytes(default_calls[0]["assets"]["<frame>"]) == sent_bytes(
        challenge_calls.calls[0]["assets"]["<frame>"]
    )


@pytest.mark.parametrize("probability, reviewed", [(0.79, True), (0.80, False)])
def test_feeder_live_the_winning_probability_cutoff_holds_on_both_sides(
    live, probability, reviewed
):
    left = [dict(row) for row in FEEDER_LEFT]
    left[0] = {"cardinal": probability, "jay": round(1 - probability, 2)}
    report, _ = route("feeder_visits", feeder_respond(left=left), images=True)
    evidence = report.results[0].evidence
    assert (evidence["outcome"] == "Review uncertain sightings") is reviewed
    assert bool(evidence["details"]["review"]) is reviewed


def test_feeder_live_a_blocked_frame_does_not_end_a_visit_within_two_seconds(live):
    left = [
        {"cardinal": 0.95, "jay": 0.05},
        {"blocked": 0.94, "empty": 0.06},
        {"blocked": 0.94, "empty": 0.06},
        {"cardinal": 0.93, "jay": 0.07},
        {"empty": 0.96, "blocked": 0.04},
    ]
    report, _ = route("feeder_visits", feeder_respond(left=left), images=True)
    visits = report.results[0].evidence["details"]["visits"]["left"]
    # Sightings at t = 0 and t = 3 are three seconds apart, so the visit ends: two visits.
    assert len(visits) == 2


def test_feeder_live_budget_stops_after_three_frames(live):
    report, service = route("feeder_visits", feeder_respond(), images=True, max_requests=3)
    assert len(service.calls) == 3
    assert report.stop is not None and report.stop.reason == "budget exhausted"


def test_feeder_live_is_scripted_as_a_changed_photo_not_a_control():
    assert "feeder_visits" not in SAME_INPUT_CHALLENGES
