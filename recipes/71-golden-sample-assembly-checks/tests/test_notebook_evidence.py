"""Run the notebook's code cells with replay answers under invented provenance, in the live and
recorded modes, and check what each mode reports and withholds; then check the offline figures
the README and the notebook's markdown state."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from jev_cookbook import DecisionResult, Provenance, ReplayBackend

RECIPE = Path(__file__).resolve().parent.parent


class FixtureBackend:
    """Reuse the stored answers and attach test-only provenance without making live calls."""

    def __init__(self, mode):
        self.mode = mode
        self.model = "test-requested-alias" if mode == "live" else "test-returned-model"
        self.recorded_dates = ("2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04")
        self.replay = ReplayBackend.from_json(RECIPE / "fixtures" / "responses.json")
        self.calls = 0

    def decide(self, state, questions, *, assets=None):
        result = self.replay.decide(state, questions, assets=assets)
        self.calls += 1
        if self.calls == 1:
            date = "2026-01-01"  # demo
        elif self.calls <= 15:
            date = "2026-01-02"  # validation
        else:
            date = "2026-01-03" if self.calls % 2 == 0 else "2026-01-04"
        model = "test-returned-model"
        answer = replace(result["conformity"], provenance=Provenance.recorded(model, date))
        return DecisionResult({"conformity": answer}, model=model)


def run_notebook(monkeypatch, capsys, backend=None):
    monkeypatch.chdir(RECIPE)
    monkeypatch.setattr("IPython.display.display", lambda *_args: None)
    plots = []
    monkeypatch.setattr(
        "jev_cookbook.style.plot_confusion_matrix",
        lambda _matrix, *, title: plots.append(title),
    )
    if backend is not None:
        monkeypatch.setattr("jev_cookbook.get_backend", lambda **_kwargs: backend)
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    namespace, streams = {}, {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
            streams[cell["id"]] = capsys.readouterr().out
    return namespace, streams, plots


@pytest.mark.parametrize("mode", ["live", "recorded"])
def test_notebook_only_reports_recorded_test_evidence(monkeypatch, capsys, mode):
    namespace, streams, plots = run_notebook(monkeypatch, capsys, FixtureBackend(mode))
    assert namespace["backend"].audit()["decide_calls"] == 31
    assert len(namespace["review_queue"].pending()) == 3
    measured = streams["measured"]
    assert (
        "Held-out test N=16: returned model(s) test-returned-model, "
        "captured 2026-01-03, 2026-01-04."
    ) in measured
    assert "2026-01-01" not in measured
    assert "Validation N=14: returned model(s) test-returned-model, captured 2026-01-02" in measured

    if mode == "live":
        assert "test-requested-alias" in streams["setup"]
        assert "test-requested-alias" not in measured
        assert "metrics withheld pending recorded evaluation" in streams["evaluation"]
        for cell_id in (
            "answer",
            "python-rule",
            "validation-table",
            "evaluation-rows",
            "evaluation-matrix",
            "gate",
            "queue",
        ):
            assert streams[cell_id] == ""
        assert plots == []
    else:
        label = "(recorded test-returned-model, captured 2026-01-03, 2026-01-04)"
        for cell_id in ("evaluation", "evaluation-matrix", "gate", "queue"):
            assert label in streams[cell_id]
        assert plots == [f"Test split, 16 examples {label}"]


def test_the_offline_replay_prints_the_figures_the_text_states(monkeypatch, capsys):
    namespace, streams, plots = run_notebook(monkeypatch, capsys)
    check = "(a pipeline check, not a Jev result)"
    assert namespace["backend"].mode == "synthetic"
    assert namespace["threshold"] == pytest.approx(0.55)
    audit = namespace["backend"].audit()
    assert audit["decide_calls"] == 31
    # One query copy and four references per request: 5 copies of 5 distinct images.
    assert "All 31 requests (one per example): 155 image copies" in streams["copies"]
    assert "summed over the requests: 155" in streams["copies"]
    assert "Different image files across all requests: 35" in streams["copies"]
    assert "accuracy among decided 1.0000 (N=10), risk 0.0000 (N=10)" in streams["validation-table"]
    evaluation = streams["evaluation"]
    assert f"exact agreement (most probable level = gold): 0.8750 (14 of 16) {check}" in evaluation
    assert f"agreement within one level: 0.9375 (15 of 16) {check}" in evaluation
    assert "coverage 0.8125 (N=16)" in evaluation
    assert "accuracy among decided 0.9231 (N=13), risk 0.0769 (N=13)" in evaluation
    gate = streams["gate"]
    assert "inspection candidates: 8 of 16" in gate
    assert "11; on the inspection list 8, in review 2, passed 1" in gate
    assert "passed: A-2013, gold level 1 (incomplete), rated 3" in gate
    assert "no gate (threshold 0.0000), N=16: decided 16, coverage 1.0000" in gate
    assert [o.capture for o in namespace["candidates"]] == [
        "A-2009",
        "A-2010",
        "A-2014",
        "A-2006",
        "A-2007",
        "A-2016",
        "A-2004",
        "A-2005",
    ]
    assert [item.item["capture"] for item in namespace["review_queue"].pending()] == [
        "A-2008",
        "A-2011",
        "A-2012",
    ]
    assert plots == [f"Test split, 16 examples {check}"]
