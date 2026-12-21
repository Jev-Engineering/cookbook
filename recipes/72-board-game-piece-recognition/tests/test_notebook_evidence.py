"""Exercise the notebook's evidence branches with replay answers and invented provenance."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from jev_cookbook import DecisionResult, Provenance, ReplayBackend

RECIPE = Path(__file__).resolve().parent.parent


class FixtureBackend:
    """Reuse the stored choices and attach test-only provenance without making live calls."""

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
        elif self.calls <= 13:
            date = "2026-01-02"  # validation
        else:
            date = "2026-01-03" if self.calls % 2 == 0 else "2026-01-04"
        model = "test-returned-model"
        choice = replace(result["piece"], provenance=Provenance.recorded(model, date))
        return DecisionResult({"piece": choice}, model=model)


@pytest.mark.parametrize("mode", ["live", "recorded"])
def test_notebook_only_reports_recorded_test_evidence(monkeypatch, capsys, mode):
    monkeypatch.chdir(RECIPE)
    monkeypatch.setattr("IPython.display.display", lambda *_args: None)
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

    assert namespace["backend"].audit()["decide_calls"] == 28
    assert len(namespace["review_queue"].pending()) == 7
    measured = streams["measured"]
    assert (
        "Held-out test N=15: returned model(s) test-returned-model, "
        "captured 2026-01-03, 2026-01-04."
    ) in measured
    assert "2026-01-01" not in measured
    assert "Validation N=12: returned model(s) test-returned-model, captured 2026-01-02" in measured

    if mode == "live":
        assert "test-requested-alias" in streams["setup"]
        assert "test-requested-alias" not in measured
        assert "metrics withheld pending recorded evaluation" in streams["evaluation"]
        for cell_id in (
            "answer",
            "python-rule",
            "validation-table",
            "evaluation-rows",
            "gate",
            "evaluation-matrix",
            "queue",
        ):
            assert streams[cell_id] == ""
        assert plots == []
    else:
        label = "(recorded test-returned-model, captured 2026-01-03, 2026-01-04)"
        assert label in streams["evaluation"]
        assert label in streams["gate"]
        assert label in streams["evaluation-matrix"]
        assert label in streams["queue"]
        assert plots == [f"Test split, 15 examples {label}"]

        # The gold-label line counts examples of the test split, not categories. The counts come
        # from the loaded labels (an id to label dict) and the loaded test examples.
        test_examples = namespace["test_examples"]
        test_gold = [namespace["labels"][e.id] for e in test_examples]
        n_unknown = test_gold.count("unknown")
        n_known = len(test_gold) - n_unknown
        assert {e.split for e in test_examples} == {"test"}
        assert (n_known, n_unknown, len(test_gold)) == (10, 5, 15)
        assert len(set(test_gold) - {"unknown"}) == 6  # six categories, ten examples
        assert (namespace["n_known"], namespace["gold_counts"]["unknown"]) == (n_known, n_unknown)
        gold_line = (
            f"gold labels: {n_known} known-category examples, {n_unknown} unknown examples "
            f"(the unseen and ambiguous pieces, the negative cases) {label}"
        )
        assert streams["evaluation"].splitlines().count(gold_line) == 1
        assert "gold labels: 10 categories" not in streams["evaluation"]
