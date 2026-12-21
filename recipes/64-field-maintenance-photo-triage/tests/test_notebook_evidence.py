"""Exercise the notebook's evidence branches with replay answers and invented provenance."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from jev_cookbook import (
    ChoiceAnswer,
    DecisionResult,
    NoulAnswer,
    Provenance,
    ReplayBackend,
    get_backend,
    load_helpers,
)
from jev_cookbook.evaluation import evaluate_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
FLAGS = helpers.FLAGS
SELECTION = "(a selection step, not a reported result)"


def replay(split):
    """The examples of ``split``, their stored answers and their gold labels."""
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    examples = [e for e in load_inputs(RECIPE) if e.split == split]
    results = []
    for example in examples:
        state, assets = helpers.build_request(example.fields)
        results.append(backend.decide(state, questions, assets=assets))
    return examples, results, [labels[e.id] for e in examples]


def frozen_run(*, no_gate=False):
    """Freeze the settings on validation, then decide every test photograph with them.

    With ``no_gate`` the gate is ``None``, the policy ``choose_condition_gate`` freezes when no
    cutoff reaches the target.
    """
    _examples, val_results, val_golds = replay("validation")
    gate, _n = helpers.choose_condition_gate(
        [r["condition"] for r in val_results],
        [g["condition"] for g in val_golds],
        target_accuracy=1.0,
    )
    policy = helpers.Policy(
        helpers.choose_flag_thresholds(val_results, val_golds), None if no_gate else gate
    )
    examples, results, golds = replay("test")
    outcomes = [
        helpers.decide(e.fields["visit"], r, policy) for e, r in zip(examples, results, strict=True)
    ]
    return policy, examples, results, golds, outcomes


def choice(top, second="alarm"):
    weights = dict.fromkeys(helpers.OPTIONS, 1)
    weights[top], weights[second] = 40, 3
    total = sum(weights.values())
    return ChoiceAnswer.from_probabilities(
        {option: weight / total for option, weight in weights.items()}, Provenance.synthetic()
    )


def answers(condition, **flags):
    """Four answers: the condition, every flag a clear no, then ``flags``."""
    result = {"condition": condition}
    for flag in FLAGS:
        result[flag] = NoulAnswer(flags.get(flag, 0.05), Provenance.synthetic())
    return result


def test_each_question_keeps_its_own_denominator():
    policy, examples, results, golds, outcomes = frozen_run()
    ids = [e.id for e in examples]
    pairs = list(zip(examples, golds, outcomes, strict=True))
    withheld = [e.id for e, _g, o in pairs if o.condition is None]
    delivered = [(e.id, g, o) for e, g, o in pairs if o.condition is not None]
    wrong = [i for i, g, o in delivered if o.condition != g["condition"]]
    # The condition question: 5 of 22 withheld, 1 of 17 delivered wrong.
    assert (len(ids), withheld) == (22, ["t07", "t12", "t17", "t19", "t21"])
    assert (len(delivered), wrong) == (17, ["t08"])
    # The task level is its own figure: a withheld condition with a raised flag still dispatches.
    on_flags = [e.id for e, _g, o in pairs if o.condition is None and o.kind == "dispatch"]
    reviewed = [e.id for e, _g, o in pairs if o.kind == "review"]
    assert on_flags == ["t17", "t19"]
    assert reviewed == ["t07", "t12", "t21"]
    assert len(ids) - len(reviewed) == 19
    assert len(reviewed) == len(withheld) - len(on_flags)
    # Each Noul is classified for every photograph and withheld for none; only its errors differ.
    for flag, expected in (("corrosion", []), ("leak", ["t10"]), ("disconnected_cable", ["t04"])):
        point = evaluate_threshold(
            [g[flag] for g in golds], [r[flag] for r in results], policy.thresholds[flag]
        )
        assert point.tp + point.fp + point.fn + point.tn == len(ids)
        errors = [e.id for e, g, o in pairs if (flag in o.flags) != g[flag]]
        assert errors == expected
        assert point.fp + point.fn == len(expected)


def test_with_no_validated_gate_every_condition_is_withheld_but_a_flag_still_dispatches():
    _policy, examples, results, _golds, outcomes = frozen_run(no_gate=True)
    assert all(o.condition is None for o in outcomes)  # nothing delivered: a zero denominator
    for e, r, o in zip(examples, results, outcomes, strict=True):
        if o.flags:
            assert (o.kind, o.reason) == ("dispatch", f"flag raised: {', '.join(o.flags)}"), e.id
        elif r["condition"].choice == "unknown":
            assert (o.kind, o.reason) == ("review", "the condition answer is unknown"), e.id
        else:
            assert (o.kind, o.reason) == ("review", "no validated threshold"), e.id
    assert {e.id for e, o in zip(examples, outcomes, strict=True) if o.flags} >= {"t17", "t19"}


def test_a_gate_of_none_with_raised_unknown_and_absent_flags():
    gate, n = helpers.choose_condition_gate(
        [choice("alarm", "running")], ["running"], target_accuracy=1.0
    )
    assert (gate, n) == (None, 1)  # no cutoff reaches the target
    policy = helpers.Policy(dict.fromkeys(FLAGS, 0.5), gate)
    for condition in ("running", "unknown"):
        raised = helpers.decide("V-1", answers(choice(condition), leak=0.9, corrosion=0.5), policy)
        assert (raised.kind, raised.condition, raised.flags) == (
            "dispatch",
            None,
            ("corrosion", "leak"),
        )
        assert raised.reason == "flag raised: corrosion, leak"
    unknown = helpers.decide("V-1", answers(choice("unknown")), policy)
    assert (unknown.kind, unknown.flags) == ("review", ())  # absent flags
    assert unknown.reason == "the condition answer is unknown"  # keeps its own reason
    running = helpers.decide("V-1", answers(choice("running")), policy)
    assert (running.kind, running.reason) == ("review", "no validated threshold")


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
    # Only the validation lines of the combinations cell are selection steps.
    lines = streams["combinations"].splitlines()
    validation_lines = [line for line in lines if line.startswith("validation ")]
    test_lines = [line for line in lines if line.startswith("test ")]
    assert len(validation_lines) == len(test_lines) == 3
    assert all(line.endswith(SELECTION) for line in validation_lines)
    assert not any("selection step" in line for line in test_lines)
    # A zero denominator is printed as such, and a NaN rate as n/a.
    assert namespace["share"](1, 17) == "1/17"
    assert namespace["share"](0, 0) == "0/0 (n/a, no denominator)"
    assert namespace["rate"](float("nan")) == "n/a"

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
        # The condition question and the task level print their own denominators.
        assert "task level: delivered 19 of 22, reviewed 3 (" in streams["evaluation"]
        condition = streams["evaluation-condition"]
        assert "condition question, withheld 5/22 " in condition
        assert "delivered 17/22, delivered wrong (risk) 1/17" in condition
        assert (
            "of the 5 withheld, 2 still dispatch on a raised flag (t17, t19), "
            "so the task level reviews 3/22"
        ) in condition
        # Each Noul is classified for all 22 and withheld for none.
        concerns = streams["evaluation-propositions"]
        wrong_by_flag = {"corrosion": "0/22", "leak": "1/22", "disconnected_cable": "1/22"}
        for flag, wrong in wrong_by_flag.items():
            assert f"  {flag}: classified 22/22, withheld 0/22, wrong {wrong}" in concerns
        assert (
            "no gate (a gate of 0.0000; an unknown answer is still withheld), N=22"
            in (streams["gate"])
        )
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
