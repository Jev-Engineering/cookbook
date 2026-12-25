"""Image labs on the live route (#916): what is sent, what comes back, and how each run ends.

Offline. A counting fake service answers each request from a ``respond`` function, so no SDK
client is built and no request leaves the process. The dummy key is assembled at run time.
Each test sends through ``run_selection`` with a ``LiveRun`` (or the lab's own ``run`` with
``live.backend``), and checks what the service counted: the images it received (by their bytes),
the model it was asked for, and the typed evidence the lab returned.
"""

from __future__ import annotations

import base64
import itertools
import json
import sys

import numpy as np
import pytest
from PIL import Image, ImageOps

from jev_cookbook import BoxAnswer, LiveCallError
from jev_cookbook.labs import probability_islands as islands
from jev_cookbook.labs import run as run_module
from jev_cookbook.labs import seam_shift, switchback
from jev_cookbook.labs.catalog import MAX_DECISIONS, SAME_INPUT_CHALLENGES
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
from tests.lab_answers import (
    BOX_MODEL,
    DUMMY,
    LAB,
    MODEL,
    SYN,
    Resp,
    TypedService,
    enable_live,
)

BOX_LABS = {"probability_islands", "switchback", "ocr_check"}
_NAMES = itertools.count()


# -- a counting fake service -------------------------------------------------------------


class Service(TypedService):
    """The helper's counting service, with two additions this file needs.

    ``respond`` here takes the whole request (``state``, ``questions``), and ``error`` makes every
    send raise it, which the helper cannot do. Everything else is the helper's (``answer_body``,
    the request count, and the answer checks).
    """

    def __init__(self, respond, *, error: BaseException | None = None) -> None:
        super().__init__(lambda state, questions: respond({"state": state, "questions": questions}))
        self.error = error

    def system_one(self, **kwargs):
        if self.error is not None:
            self.calls.append(kwargs)
            raise self.error
        return super().system_one(**kwargs)


@pytest.fixture
def live(monkeypatch):
    enable_live(monkeypatch)
    # enable_live installs a stub when the SDK is absent (py3.10 shards). The stub has no Image,
    # which the image labs need; add one to it. With the real SDK there is no stub to change.
    stub = sys.modules.get("typesafe_sdk")
    if stub is not None and not hasattr(stub, "Image"):
        monkeypatch.setattr(stub, "Image", _StubImage, raising=False)
    return monkeypatch


class _StubImage:
    def __init__(self, data):
        self.data = data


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
        ((200, 210, 600, 259), False),  # 49 pixels tall: under the 50-pixel cutoff
        ((200, 210, 600, 260), True),  # 50 pixels tall: at the cutoff
        ((300, 300, 301, 301), False),  # a single pixel
    ],
)
def test_islands_box_size_cutoff_holds_on_both_sides(live, box, marked):
    report, _ = route("probability_islands", island_respond(box=box), images=True)
    evidence = report.results[0].evidence
    assert (evidence["outcome"] == "Mark the connector") is marked
    if not marked:
        assert evidence["outcome"] == (
            "Withhold the location: the box is under 50 pixels on a side"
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
    scores = {**{name: [0.9, 0.1, 0.0] for name in SWITCH_TILE_NAMES}, **(scores or SWITCH_SCORES)}
    checks = iter([0.96, after])  # the first check reads the drawn tile, the second the covered one
    design_answer = design or {"three": 0.95, "pair": 0.03, "NONE": 0.02}
    seal_answer = (
        seal
        if seal is not None
        else (dict(left=100 / 280, top=100 / 280, right=180 / 280, bottom=180 / 280), 0.95)
    )
    # Ballot 1 lists the shortlist as A, B, C; ballot 2 lists it reversed. Each pick names a tile.
    ballot_letters = [
        {"t140_280": "A", "t280_280": "B", "t0_280": "C"},
        {"t0_280": "A", "t280_280": "B", "t140_280": "C"},
    ]
    picks = iter(zip(vote, ballot_letters, strict=True))

    def respond(request):
        questions = request["questions"]
        if "pick" in questions:
            wanted, letters = next(picks)
            return {"pick": {letters[wanted]: 0.9, "NONE": 0.1}}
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
    assert "shows: bounds (320, 0, 640, 320) of the 960 x 320 scene: columns 320 to 640" in text
    assert "column u of this crop is column 320 + u of the scene" in text


def test_preview_maps_switchback_crops_back_to_sheet_pixels():
    plan = run_module.preview(
        [Scenario(LAB["switchback"])], LiveSettings(model=BOX_MODEL, max_requests=8, images=True)
    )
    text = plan.text()
    assert (
        "tile t140_280: bounds (140, 280, 420, 560) (left, top, right, bottom) of the 840 x 560"
        in text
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


def test_feeder_live_a_three_second_gap_after_blocked_frames_starts_a_new_visit(live):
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


# -- every previewed image: its description names the crop that was really sent (#916) -----

import io  # noqa: E402
import re  # noqa: E402

from PIL import ImageChops  # noqa: E402

from jev_cookbook import Provenance as _Provenance  # noqa: E402
from jev_cookbook.labs import contact_tournament as contact  # noqa: E402
from jev_cookbook.labs import mask_test as mask  # noqa: E402
from jev_cookbook.labs.trial import observe_requests  # noqa: E402
from jev_cookbook.vision import normalized_to_pixels, prepare_image, tile_to_image  # noqa: E402

_LABS_WITH_IMAGES = (
    "seam_shift",
    "contact_tournament",
    "mask_test",
    "probability_islands",
    "switchback",
    "feeder_visits",
    "ocr_check",
)


def _decode(asset) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(asset["data_base64"]))).convert("RGB")


def _bounds_in(text: str) -> tuple[int, int, int, int]:
    found = re.search(r"bounds \((\d+), (\d+), (\d+), (\d+)\)", text)
    assert found, f"no bounds in the description: {text!r}"
    return tuple(int(value) for value in found.groups())


def _same(image: Image.Image, expected: Image.Image) -> bool:
    return image.size == expected.size and ImageChops.difference(image, expected).getbbox() is None


def _sent_images(slug: str, challenge: bool):
    """Every image the lab sends in its scripted run, with the state and description it had."""
    seen = []

    def observer(state, questions, assets, describe):
        for ref, asset in (assets or {}).items():
            seen.append((state, ref, asset, describe.get(ref, "")))

    with observe_requests(observer):
        evidence = LAB[slug].run(challenge=challenge)
    return evidence, seen


def _named_crop(slug: str, challenge: bool, ref: str, state, text: str) -> Image.Image:
    """The image a description names, cut from the lab's own source image."""
    if slug == "seam_shift":
        return seam_shift.scene().crop(_bounds_in(text))
    if slug == "contact_tournament":
        board = contact.scene()
        if ref == "<sheet>":
            cells = re.findall(
                r"cell (\w) is key \d+, board box \((\d+), (\d+), (\d+), (\d+)\)", text
            )
            boxes = {letter: tuple(int(v) for v in rest) for letter, *rest in cells}
            return contact.sheet(board, boxes)
        return ImageOps.pad(
            board.crop(_bounds_in(text)), (480, 320), Image.Resampling.NEAREST, color=INK
        )
    if slug == "mask_test":
        tile = mask.scene().crop(_bounds_in(text))
        return mask.filled(tile) if "centre hole filled" in text else tile
    if slug == "probability_islands":
        if ref == "<tray>":
            tray = islands.scene()
            assert _bounds_in(text) == (0, 0, tray.width, tray.height), text
            return tray
        return islands.scene(marked=False).crop(_bounds_in(text))
    if slug == "switchback":
        scene = switchback.scene()
        bounds = _bounds_in(text)
        if text.endswith("with the centre covered"):
            proposal = normalized_to_pixels(
                tile_to_image(
                    BoxAnswer(dict(state["proposed"]), None, _Provenance.synthetic()),
                    bounds,
                    *scene.size,
                ),
                *scene.size,
            )
            return switchback.cover_center(scene, proposal).crop(bounds)
        return scene.crop(bounds)
    if slug == "feeder_visits":
        index = int(re.search(r"t = (\d+) s", text).group(1))
        frame = feeder_visits.frames(challenge=challenge)[index]
        assert _bounds_in(text) == (0, 0, frame.width, frame.height), text
        return frame
    if slug == "ocr_check":
        drawer = ocr_check.draw_drawer()
        if ref == "<drawer>":
            assert _bounds_in(text) == (0, 0, drawer.width, drawer.height), text
            return drawer
        return prepare_image(drawer.crop(_bounds_in(text)))[0]
    raise AssertionError(f"no expectation for {slug}")


def _source_for(slug: str, ref: str, state, text: str) -> Image.Image | None:
    """The full image the sent crop was cut from, as the lab itself draws it."""
    if slug == "seam_shift":
        return seam_shift.scene()
    if slug == "mask_test":
        sheet_image = mask.scene()
        if "centre hole filled" in text:
            box = _bounds_in(text)
            sheet_image = sheet_image.copy()
            sheet_image.paste(mask.filled(sheet_image.crop(box)), box[:2])
        return sheet_image
    if slug == "probability_islands":
        return islands.scene(marked=False) if ref == "<crop>" else islands.scene()
    if slug == "switchback":
        sheet_image = switchback.scene()
        if text.endswith("with the centre covered"):
            box = _bounds_in(text)
            proposal = normalized_to_pixels(
                tile_to_image(
                    BoxAnswer(dict(state["proposed"]), None, _Provenance.synthetic()),
                    box,
                    *sheet_image.size,
                ),
                *sheet_image.size,
            )
            return switchback.cover_center(sheet_image, proposal)
        return sheet_image
    if slug == "ocr_check":
        return ocr_check.draw_drawer()
    return None


def _mapping_holds(slug: str, text: str, sent: Image.Image, source: Image.Image) -> bool:
    """Check the description's own offset sentence against every pixel of the sent image.

    Returns False when the description states no offset. Otherwise the sent image (or, for the
    padded close-up, its non-padding part) must equal the source at the offset the sentence states,
    pixel for pixel, so a one-pixel error at any edge is caught.
    """
    if slug == "ocr_check":
        found = re.search(r"photo pixel \((\d+) \+ u - (\d+), (\d+) \+ v - (\d+)\)", text)
        if found is None:
            return False
        left, pad_x, top, pad_y = (int(value) for value in found.groups())
        box = _bounds_in(text)
        width, height = box[2] - box[0], box[3] - box[1]
        got = np.asarray(sent)[pad_y : pad_y + height, pad_x : pad_x + width]
        want = np.asarray(source)[top : top + height, left : left + width]
        assert got.shape == want.shape and np.array_equal(got, want), (
            f"{slug}: the padded crop does not map back to the photo at the stated offset"
        )
        return True
    found = re.search(r"column u (?:of this (?:crop|tile) )?is column (\d+) \+ u", text)
    if found is None:
        return False
    left = int(found.group(1))
    top = _bounds_in(text)[1]
    got = np.asarray(sent)
    want = np.asarray(source)[top : top + sent.height, left : left + sent.width]
    assert got.shape == want.shape and np.array_equal(got, want), (
        f"{slug}: the sent image does not match the source at the offset its text states"
    )
    return True


@pytest.mark.parametrize("challenge", [False, True])
@pytest.mark.parametrize("slug", _LABS_WITH_IMAGES)
def test_every_sent_image_is_described_and_its_description_names_the_crop_sent(slug, challenge):
    evidence, seen = _sent_images(slug, challenge)
    assert seen, f"{slug} sent no image"
    mapped = 0
    for state, ref, asset, text in seen:
        assert text, f"{slug} {ref} has no description in the preview"
        sent = _decode(asset)
        expected = _named_crop(slug, challenge, ref, state, text)
        assert _same(sent, expected), (
            f"{slug} {ref}: the image sent is not the one its description names"
        )
        source = _source_for(slug, ref, state, text)
        if source is not None and _mapping_holds(slug, text, sent, source):
            mapped += 1
    if slug in ("seam_shift", "probability_islands", "switchback", "mask_test", "ocr_check"):
        assert mapped > 0, f"{slug}: no description's offset sentence was checked"
    # The descriptions are for the preview only: no description text reaches the trace.
    trace = json.dumps(evidence["trace"])
    assert all(text not in trace for _, _, _, text in seen)


def test_switchback_scoring_tiles_are_the_crops_they_name_byte_for_byte():
    _, seen = _sent_images("switchback", False)
    crops = switchback.tile_crops()
    scored = [(ref.strip("<>"), asset) for _, ref, asset, _ in seen if ref.strip("<>") in crops]
    assert len(scored) == len(crops) == 15
    for name, asset in scored:
        assert _same(_decode(asset), crops[name]), f"scoring tile {name} is not its own crop"


def test_seam_live_no_winner_keeps_both_grids_as_evidence(live):
    report, _ = route(
        "seam_shift", seam_respond({s: [1.0, 0.0, 0.0] for s in SEAM_STARTS}), images=True
    )
    evidence = report.results[0].evidence
    assert evidence["outcome"] == "No winning crop: no crop reaches a matching fragment"
    assert {"fixed", "augmented"} <= set(evidence["details"])
    assert evidence["details"]["augmented"]["left"] == 0


def test_feeder_live_review_names_the_decided_visits_and_the_waiting_sightings(live):
    left = [dict(row) for row in FEEDER_LEFT]
    left[2] = {"cardinal": 0.79, "jay": 0.21}  # uncertain: waits for review and ends the visit
    report, _ = route("feeder_visits", feeder_respond(left=left), images=True)
    evidence = report.results[0].evidence
    assert evidence["outcome"] == "Review uncertain sightings"
    decided = evidence["details"]["visits"]["left"]
    assert [v["first"] for v in decided] == [0, 3]
    assert evidence["details"]["review"] == [{"perch": "left", "timestamp_seconds": 2}]
