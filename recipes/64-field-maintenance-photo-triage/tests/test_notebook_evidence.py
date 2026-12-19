"""Exercise the notebook's evidence branches with replay answers and invented provenance."""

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
        elif self.calls <= 23:
            date = "2026-01-02"  # validation
        else:
            date = "2026-01-03" if self.calls % 2 == 0 else "2026-01-04"
        model = "test-returned-model"
        answers = {
            name: replace(answer, provenance=Provenance.recorded(model, date))
            for name, answer in result.answers.items()
        }
        return DecisionResult(answers, model=model)


@pytest.mark.parametrize("mode", ["live", "recorded"])
def test_notebook_only_reports_recorded_test_evidence(monkeypatch, capsys, mode):
    monkeypatch.chdir(RECIPE)
    monkeypatch.setattr("IPython.display.display", lambda *_args, **_kwargs: None)
    plots = []
    monkeypatch.setattr(
        "jev_cookbook.style.plot_confusion_matrix",
        lambda _matrix, *, title: plots.append(title),
    )
    monkeypatch.setattr("jev_cookbook.get_backend", lambda **_kwargs: FixtureBackend(mode))
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    namespace = {}
    streams = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
            streams[cell["id"]] = capsys.readouterr().out

    assert namespace["backend"].audit()["decide_calls"] == 45
    assert len(namespace["review_queue"].pending()) == 17
    measured = streams["measured"]
    assert (
        "Held-out test N=22: returned model(s) test-returned-model, "
        "captured 2026-01-03, 2026-01-04."
    ) in measured
    assert "2026-01-01" not in measured
    assert "2026-01-02" not in measured
    assert "Validation N=22 (a selection step, not a reported result)." in measured

    if mode == "live":
        assert "test-requested-alias" in streams["setup"]
        assert "test-requested-alias" not in measured
        assert "Provenance: live. Exploratory evaluation withheld." in measured
        assert "metrics withheld pending recorded evaluation" in streams["evaluation"]
        for cell_id in (
            "answer",
            "python-rule",
            "validation-table",
            "evaluation-rows",
            "evaluation-condition",
            "evaluation-propositions",
            "gate",
            "queue",
        ):
            assert streams[cell_id] == "", cell_id
        assert plots == []
    else:
        assert "Provenance: recorded, model test-returned-model" in measured
        assert "coverage 0.8636 (N=22)" in streams["evaluation"]
        assert "accuracy among delivered 0.8421 (N=19)" in streams["evaluation"]
        assert plots == ["Test conditions, 22 photographs"]
        # The rows marked as delivered wrong and the outcomes the gate changes are the lines
        # that teach the look-alike lesson, so a flipped comparison must change them.
        rows = streams["evaluation-rows"].splitlines()
        # Each photograph takes two lines: its gold label, then what was chosen and delivered.
        marked = [
            rows[index - 1].split()[0]
            for index, line in enumerate(rows)
            if line.endswith("<- delivered wrong")
        ]
        assert marked == ["t04", "t08", "t10"]
        assert (
            "outcomes the gate changes: 2 of 22; "
            "{'wrong outcome caught': 1, 'right outcome reviewed anyway': 1}"
        ) in streams["gate"]
        assert (
            "queued (ReviewQueue entries): 17 of 22, {'dispatch': 14, 'review': 3}"
            in streams["queue"]
        )
