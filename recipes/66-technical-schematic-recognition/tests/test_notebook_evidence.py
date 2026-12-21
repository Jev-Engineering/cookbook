"""Exercise the notebook's evidence branches with replay answers and invented provenance."""

import importlib.util
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from jev_cookbook import DecisionResult, Provenance, ReplayBackend, load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels, select_split
from jev_cookbook.simulation import ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
SCRIPT = RECIPE / "build_fixtures.py"
helpers = load_helpers(RECIPE)

NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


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
        elif self.calls <= 15:
            date = "2026-01-02"  # validation
        else:
            date = "2026-01-03" if self.calls % 2 == 0 else "2026-01-04"
        model = "test-returned-model"
        choice = replace(result["symbol"], provenance=Provenance.recorded(model, date))
        return DecisionResult({"symbol": choice}, model=model)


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

    assert namespace["backend"].audit()["decide_calls"] == 31
    assert len(namespace["review_queue"].pending()) == 6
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
        assert plots == [f"Test split, 16 examples {label}"]


def _build_fixtures_module(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gold_counts(split):
    labels = load_labels(RECIPE)
    return Counter(labels[e.id] for e in select_split(load_inputs(RECIPE), split))


def _cell_source(cell_id):
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    return next("".join(c["source"]) for c in cells if c["id"] == cell_id)


def _replay_answers(folder, recipe_helpers):
    """The stored answer of every example in ``folder``, found by its real replay key."""
    replay = ReplayBackend.from_json(folder / "fixtures" / "responses.json")
    questions = recipe_helpers.build_questions()
    found = {}
    for example in load_inputs(folder):
        state, assets = recipe_helpers.build_request(example.fields)
        found[example.id] = replay.decide(state, questions, assets=assets)["symbol"]
    return found


def _policy(folder, recipe_helpers, target_accuracy):
    """Freeze the threshold on ``validation`` and apply it to ``test``, as the notebook does."""
    answers = _replay_answers(folder, recipe_helpers)
    labels = load_labels(folder)
    inputs = load_inputs(folder)
    validation = select_split(inputs, "validation")
    threshold, n_candidates = recipe_helpers.choose_threshold(
        [answers[e.id] for e in validation],
        [labels[e.id] for e in validation],
        target_accuracy=target_accuracy,
    )
    n_eligible_right = sum(
        answers[e.id].choice == labels[e.id]
        for e in validation
        if answers[e.id].choice != recipe_helpers.UNKNOWN
    )
    test = select_split(inputs, "test")
    outcomes = [
        recipe_helpers.decide_symbol(e.fields["sheet"], answers[e.id], threshold) for e in test
    ]
    delivered = [
        e.id for e, o in zip(test, outcomes, strict=True) if o.kind == recipe_helpers.ANSWERED
    ]
    wrong = [
        e.id
        for e, o in zip(test, outcomes, strict=True)
        if o.kind == recipe_helpers.ANSWERED and o.label != labels[e.id]
    ]
    queue = ReviewQueue()
    recipe_helpers.queue_reviews(queue, outcomes)
    return {
        "threshold": threshold,
        "n_candidates": n_candidates,
        "n_eligible_right": n_eligible_right,
        "n_test": len(test),
        "delivered": delivered,
        "wrong": wrong,
        "queued": len(queue.pending()),
    }


def test_the_matrix_prose_states_the_true_range_of_test_examples_per_option():
    counts = _gold_counts("test")
    # Every option has an example, so the minimum is a real count and not a missing option.
    assert set(counts) == set(helpers.OPTIONS)
    low, high = min(counts.values()), max(counts.values())
    matrix = " ".join(_cell_source("matrix-md").split())
    assert f"{NUMBER_WORDS[low]} to {NUMBER_WORDS[high]} gold examples per option" in matrix


def test_body_cut_gold_follows_what_the_crop_shows_on_the_real_rows():
    module = _build_fixtures_module("recipe66_evidence_body_cuts")
    labels = load_labels(RECIPE)
    gold = {}
    for row in module.ROWS:
        if row[1] == "demo" or row[4] != "body":
            continue
        shown = module.visible_of(row)
        # No body cut keeps the whole body in view, so the body is never read as seen ...
        assert shown["body"] is None, row[0]
        # ... and the label on disk is exactly what the gold rule derives from that.
        assert labels[row[0]] == module.helpers.gold_label(shown), row[0]
        gold[row[0]] = labels[row[0]]
    # Three layouts hold several symbols, so a cut inline or cross body is unknown; only
    # ground, the one stem symbol, is still named.
    assert gold == {
        "v09": "unknown",
        "v10": "unknown",
        "v11": "ground",
        "t11": "unknown",
        "t12": "unknown",
        "t14": "ground",
    }
    for ident, symbol in (("v12", "capacitor"), ("t13", "resistor")):
        (row,) = (r for r in module.ROWS if r[0] == ident)
        assert row[4] == "lead"
        assert module.visible_of(row)["body"] == module.SHAPES[row[3]][1]
        assert labels[ident] == symbol


def test_lowering_the_target_to_point_eight_moves_the_policy_the_way_the_prose_says():
    """Replay the stored answers through the real helpers at both targets, as the exercise does."""
    strict = _policy(RECIPE, helpers, 1.0)
    relaxed = _policy(RECIPE, helpers, 0.8)
    # A lower target never raises the frozen threshold; here it falls and two more answers clear it.
    assert relaxed["threshold"] < strict["threshold"]
    assert strict["threshold"] == pytest.approx(0.5947, abs=5e-5)
    assert relaxed["threshold"] == pytest.approx(0.409465, abs=1e-6)
    assert (strict["n_eligible_right"], strict["n_candidates"]) == (9, 11)
    # Held-out coverage: the same 16 examples, 10 delivered before and 12 after.
    assert strict["n_test"] == relaxed["n_test"] == 16
    assert (len(strict["delivered"]), len(relaxed["delivered"])) == (10, 12)
    assert set(strict["delivered"]) < set(relaxed["delivered"])
    assert sorted(set(relaxed["delivered"]) - set(strict["delivered"])) == ["t07", "t16"]
    # Risk: wrong answers among those delivered, 1 of 10 before and 3 of 12 after.
    assert strict["wrong"] == ["t08"]
    assert relaxed["wrong"] == ["t07", "t08", "t16"]
    # What is not delivered is queued for review.
    assert (strict["queued"], relaxed["queued"]) == (6, 4)

    readme = (RECIPE / "README.md").read_text(encoding="utf-8")
    for text in (_cell_source("next-md"), readme):
        flat = " ".join(text.split())
        assert "Pipeline exercise" in flat
        assert "`target_accuracy=1.0` to `0.8`" in flat
        assert "can only lower or leave unchanged" in flat
        assert "coverage rises, from 10 to 12 of 16 answers delivered" in flat
        assert "risk rises, from 1 of 10 delivered answers wrong (`t08`)" in flat
        assert "to 3 of 12 (`t07`, `t08` and `t16`)" in flat
        assert "describes this replay only, not a rule for other data" in flat
        assert "pipeline check on synthetic answers" in flat
        assert "how Jev performs" in flat
        # The counterfactual figures live in the test above, not in the prose.
        assert "0.4095" not in flat and "0.5947" not in flat
        assert "mktemp" not in flat and "disposable copy" not in flat
