"""Two independent perches and the difference between silence and an empty frame."""

from __future__ import annotations

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.feeder_visits import run, visit_log


def test_occlusion_changes_only_the_left_visit():
    default, challenge = run(), run(challenge=True)
    assert default["calls"] == challenge["calls"] == 5
    assert default["outcome"] == "Logged 2 feeder visits"
    assert challenge["outcome"] == "Logged 3 feeder visits"
    a, b = default["details"]["visits"], challenge["details"]["visits"]
    assert a["left"] == [{"species": "cardinal", "first": 0, "last": 3, "sightings": 3}]
    assert b["left"] == [
        {"species": "cardinal", "first": 0, "last": 0, "sightings": 1},
        {"species": "cardinal", "first": 3, "last": 3, "sightings": 1},
    ]
    assert a["right"] == b["right"] == [{"species": "jay", "first": 1, "last": 2, "sightings": 2}]
    pairs = zip(default["trace"], challenge["trace"], strict=True)
    assert [i for i, (x, y) in enumerate(pairs) if x["assets"] != y["assets"]] == [2]


def test_gap_uses_time_since_last_sighting_and_does_not_extend_endpoints():
    rows = [(0, "blocked"), (1, "jay"), (1.25, "blocked"), (3, "jay"), (3.5, "blocked")]
    assert visit_log(rows) == [{"species": "jay", "first": 1, "last": 3, "sightings": 2}]
    assert len(visit_log(rows, max_gap=1.99)) == 2
    assert len(visit_log([(0, "jay"), (6, "jay")])) == 2


def test_fractional_timestamps_keep_the_gap_cutoff_inclusive():
    start = [(2.001, "jay"), (3.001, "blocked")]
    assert visit_log([*start, (4.001, "jay")]) == [
        {"species": "jay", "first": 2.001, "last": 4.001, "sightings": 2}
    ]
    assert len(visit_log([*start, (4.001001, "jay")])) == 2


@pytest.mark.parametrize("middle", ["empty", "uncertain", "cardinal"])
def test_clear_departure_ambiguous_result_or_different_species_splits_visit(middle):
    visits = visit_log([(0, "jay"), (1, middle), (2, "jay")])
    assert [row["first"] for row in visits if row["species"] == "jay"] == [0, 2]


def test_tied_decision_never_turns_into_a_sighting():
    def script(state, questions, rng):
        tie = {"cardinal": 0.5, "empty": 0.5}
        return {"left": tie if state["timestamp_seconds"] == 2 else "empty", "right": "empty"}

    result = run(backend=ScriptedBackend(script))
    assert result["outcome"] == "Review uncertain sightings"
    assert result["details"]["visits"] == {"left": [], "right": []}
    assert result["details"]["review"] == [{"perch": "left", "timestamp_seconds": 2}]


def test_injected_backend_can_create_a_single_visit_at_the_cutoff():
    def script(state, questions, rng):
        return {"left": "empty", "right": {"cardinal": 0.8, "empty": 0.2}}

    result = run(backend=ScriptedBackend(script))
    assert result["outcome"] == "Logged 1 feeder visit"
    assert result["details"]["visits"]["right"][0]["sightings"] == 5


def test_invalid_time_order_and_nonfinite_gap_are_rejected():
    with pytest.raises(ValueError, match="strictly increasing"):
        visit_log([(1, "jay"), (1, "blocked")])
    with pytest.raises(ValueError, match="max_gap"):
        visit_log([(1, "jay")], max_gap=float("nan"))
