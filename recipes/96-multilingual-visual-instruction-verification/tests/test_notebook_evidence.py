"""Run the notebook's cells with the live-capable lane swapped for a backend that replays the
stored answers under invented recorded or live provenance, and check that each lane keeps its own
source label: the saved jev-1.13.0 lane stays a synthetic pipeline check whatever mode the other
lane ran in, every example is decided once per lane, and a live run withholds its metrics."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from jev_cookbook import DecisionResult, Provenance, ReplayBackend

RECIPE = Path(__file__).resolve().parent.parent
CHECK = "(a pipeline check, not a Jev result)"


class FixtureBackend:
    """Reuse the stored jev-1.14.0 lane choices with test-only provenance; no live call."""

    def __init__(self, mode):
        self.mode = mode
        self.model = "jev-1.14.0"
        self.recorded_dates = ("2026-01-01",)
        self.replay = ReplayBackend.from_json(RECIPE / "fixtures" / "responses.json")

    def decide(self, state, questions, *, assets=None):
        result = self.replay.decide(state, questions, assets=assets)
        stamped = replace(
            result["verdict"], provenance=Provenance.recorded("jev-1.14.0", "2026-01-01")
        )
        return DecisionResult({"verdict": stamped}, model="jev-1.14.0")


def run_notebook(monkeypatch, capsys, mode):
    monkeypatch.chdir(RECIPE)
    monkeypatch.setattr("IPython.display.display", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("jev_cookbook.get_backend", lambda **_kwargs: FixtureBackend(mode))
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    namespace, streams = {}, {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
            streams[cell["id"]] = capsys.readouterr().out
    return namespace, streams


@pytest.mark.parametrize("mode", ["live", "recorded"])
def test_each_lane_keeps_its_own_source_label(monkeypatch, capsys, mode):
    namespace, streams = run_notebook(monkeypatch, capsys, mode)

    for lane in ("jev_1_14", "jev_1_13_saved"):
        audit = namespace[lane].audit()
        assert audit["decide_calls"] == 25, lane
    assert "lane jev-1-14: requests jev-1.14.0, live-capable, mode " + mode in streams["setup"]
    assert "lane jev-1-13-saved: requests jev-1.13.0, replay-only" in streams["setup"]
    assert "mode synthetic" in streams["setup"]

    measured = streams["measured"]
    assert f"lane jev-1-13-saved: provenance synthetic, not measured live {CHECK}" in measured
    # The comparison is refused because the saved lane holds written answers, not a recording.
    assert "not a model comparison: arm 'jev-1-13-saved' is 'synthetic'" in streams["comparison"]

    audit_line = streams["audit"]
    assert audit_line.startswith("JEV_REQUEST_AUDIT ")
    ledger = json.loads(audit_line.split(" ", 1)[1])
    saved = next(b for b in ledger["backends"] if b["label"] == "jev-1-13-saved")
    assert saved["replay_only"] is True
    assert saved["source"]["mode"] == "synthetic"

    if mode == "live":
        assert "metrics withheld pending recorded evaluation" in streams["evaluation"]
        assert "provenance live. Exploratory evaluation withheld." in measured
        for cell_id in (
            "answer",
            "python-rule",
            "validation-table",
            "evaluation-rows",
            "disagree",
            "evaluation-matrix",
            "queue",
        ):
            assert streams[cell_id] == "", cell_id
    else:
        evaluation = streams["evaluation"]
        lines = evaluation.splitlines()
        recorded = [line for line in lines if "(recorded jev-1.14.0, captured 2026-01-01)" in line]
        saved_lines = [line for line in lines if line.endswith(CHECK)]
        assert len(recorded) == 3 and len(saved_lines) == 3
        assert not any(CHECK in line for line in recorded)
        assert "lane jev-1-14: provenance recorded, model jev-1.14.0" in measured
        assert "held-out test N=12: returned model(s) jev-1.14.0, captured 2026-01-01" in measured
        queue = streams["queue"]
        assert (
            "lane jev-1-14: sent to review (ReviewQueue entries) 7 of 12 "
            "(recorded jev-1.14.0, captured 2026-01-01)\n"
        ) in queue
        assert f"lane jev-1-13-saved: sent to review (ReviewQueue entries) 6 of 12 {CHECK}" in (
            queue
        )
