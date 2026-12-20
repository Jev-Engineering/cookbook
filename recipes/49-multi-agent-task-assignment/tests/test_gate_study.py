"""Tests for the leave-subtasks-out gate study in ``gate_study.py``.

Each test re-derives what it checks straight from the fixtures, the real scheduler and the
shared evaluation helpers, so a bug in the study cannot agree with itself. The independently
computed counts are then pinned to the reference run.
"""

import ast
import importlib.util
from collections import Counter
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import pytest

from jev_cookbook import ReplayBackend, load_helpers
from jev_cookbook.evaluation import score_level, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _load_study():
    spec = importlib.util.spec_from_file_location(
        "recipe49_gate_study_under_test", RECIPE / "gate_study.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = _load_study()


def _validation_rows():
    """``{(agent, subtask): (example id, answer, gold level)}`` read independently."""
    backend = ReplayBackend.from_json(responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    rows = {}
    for e in load_inputs(RECIPE):
        if e.split == "validation":
            answer = backend.decide(helpers.build_state(e.fields), questions)["suitability"]
            rows[(e.fields["agent_id"], e.fields["subtask_id"])] = (e.id, answer, labels[e.id])
    return rows


ROWS = _validation_rows()
SUBTASK_IDS = sorted(s.id for s in helpers.VALIDATION_SUBTASKS)
HOLDOUTS = [set(h) for n in range(1, 6) for h in combinations(SUBTASK_IDS, n)]
SCORES = {k: v[1] for k, v in ROWS.items()}
GOLD = {k: v[2] for k, v in ROWS.items()}


def _independent(holdout):
    """One fold computed again without the study's code."""
    train = [k for k in ROWS if k[1] not in holdout]
    threshold = select_confidence_threshold(
        [score_level(ROWS[k][1]) == ROWS[k][2] for k in train],
        [ROWS[k][1].confidence for k in train],
        min_coverage=0.9,
    )
    gated = helpers.assign(
        helpers.VALIDATION_AGENTS, helpers.VALIDATION_SUBTASKS, SCORES, threshold
    ).by_id()
    control = helpers.assign(
        helpers.VALIDATION_AGENTS, helpers.VALIDATION_SUBTASKS, SCORES, 0.0
    ).by_id()
    return threshold, gated, control


def _gold_agent(subtask_id):
    skill = next(s for s in helpers.VALIDATION_SUBTASKS if s.id == subtask_id).required_skill
    capable = [a.id for a in helpers.VALIDATION_AGENTS if skill in a.skills]
    return sorted(capable, key=lambda a: (-GOLD[(a, subtask_id)], a))[0]


def test_every_nonempty_proper_subset_is_a_fold_with_the_right_sizes():
    folds = study.all_folds(SCORES, GOLD)
    assert len(folds) == 2**6 - 2
    assert [set(f.holdout) for f in folds] == HOLDOUTS
    assert Counter(len(f.holdout) for f in folds) == {1: 6, 2: 15, 3: 20, 4: 15, 5: 6}
    for f in folds:
        assert f.train_pairs == 6 * (6 - len(f.holdout))
        assert [i.subtask for i in f.items] == sorted(f.holdout)


def test_the_study_inputs_are_validation_only():
    scores, gold = study.load_validation()
    assert len(scores) == len(gold) == 36
    assert {s for _, s in scores} == set(SUBTASK_IDS)
    validation_ids = {e.id for e in load_inputs(RECIPE) if e.split == "validation"}
    assert {v[0] for v in ROWS.values()} == validation_ids
    for _, subtask in scores:
        assert subtask[0] == "s"  # no u-numbered test subtask, no d-numbered demo subtask


def test_every_fold_matches_an_independent_derivation():
    for fold in study.all_folds(SCORES, GOLD):
        threshold, gated, control = _independent(set(fold.holdout))
        assert fold.threshold == threshold
        for item in fold.items:
            assert (item.gated.outcome, item.gated.agent_id) == (
                gated[item.subtask].outcome,
                gated[item.subtask].agent_id,
            )
            assert (item.control.outcome, item.control.agent_id) == (
                control[item.subtask].outcome,
                control[item.subtask].agent_id,
            )
            assert item.gold_agent == _gold_agent(item.subtask)


def test_held_out_labels_never_reach_the_threshold_or_the_decisions():
    for holdout in HOLDOUTS:
        poisoned = {k: (4 - v if k[1] in holdout else v) for k, v in GOLD.items()}
        clean = study.run_fold(holdout, SCORES, GOLD)
        leaky = study.run_fold(holdout, SCORES, poisoned)
        assert clean.threshold == leaky.threshold
        for a, b in zip(clean.items, leaky.items, strict=True):
            assert (a.gated, a.control) == (b.gated, b.control)


def test_training_labels_do_move_the_selected_threshold():
    # Ten stored answers, confidence rising from 0.50 to 0.95. With every label right the lowest
    # threshold wins, and with the least confident answer wrong the next one up wins.
    confidences = [0.5 + 0.05 * i for i in range(10)]
    scores = {
        ("a", f"t{i}"): SimpleNamespace(probabilities={0: 0.0, 4: 1.0}, confidence=c)
        for i, c in enumerate(confidences)
    }
    right = {k: 4 for k in scores}
    wrong_lowest = {**right, ("a", "t0"): 0}
    train = list(scores)
    assert study.select_threshold(scores, right, train) == pytest.approx(0.5)
    assert study.select_threshold(scores, wrong_lowest, train) == pytest.approx(0.55)


def test_a_fold_selects_from_its_training_pairs_only():
    holdout = {"s1-api-schema", "s6-load-test"}
    train = [k for k in SCORES if k[1] not in holdout]
    assert len(train) == 24
    assert (
        study.select_threshold(SCORES, GOLD, train)
        == study.run_fold(holdout, SCORES, GOLD).threshold
    )
    # Labels for held-out pairs are absent from this mapping, so any read of them would raise.
    only_train = {k: GOLD[k] for k in train}
    assert study.select_threshold(SCORES, only_train, train) == (
        study.select_threshold(SCORES, GOLD, train)
    )


def test_the_gate_defers_scored_tasks_and_each_deferral_is_the_rules_own():
    folds = study.all_folds(SCORES, GOLD)
    direct = [(f, i) for f in folds for i in f.items if i.kind == "direct"]
    assert direct, "no fold's gate deferred a held-out scored subtask"
    for fold, item in direct:
        assert item.gated.outcome == helpers.REVIEW
        assert item.gated.reason == helpers.BELOW_CONFIDENCE_THRESHOLD
        assert item.gated.confidence < fold.threshold
        if item.control_assigned:
            assert item.control.confidence >= 0.0
        else:
            # Already in review without the gate, so nothing assigned was forgone.
            assert item.control.outcome == helpers.REVIEW
            assert item.control.reason != helpers.BELOW_CONFIDENCE_THRESHOLD
            assert not item.control_ok
        # Recompute the one decision with the real scheduler and the fold's own threshold.
        again = helpers.assign(
            helpers.VALIDATION_AGENTS, helpers.VALIDATION_SUBTASKS, SCORES, fold.threshold
        ).by_id()[item.subtask]
        assert again == item.gated


def test_effect_against_the_control_and_the_forgone_counts():
    folds = study.all_folds(SCORES, GOLD)
    t = study.totals(folds)
    items = [i for f in folds for i in f.items]
    assert t["decisions"] == len(items) == sum(len(f.holdout) for f in folds)
    # The inactive gate never defers for confidence, so it is only a control.
    assert not [i for i in items if i.control.reason == helpers.BELOW_CONFIDENCE_THRESHOLD]
    direct = [i for i in items if i.kind == "direct"]
    assert t["direct"] == len(direct)
    assert t["forgone_ok"] + t["forgone_bad"] + t["already_reviewed"] == len(direct)
    assert t["forgone_ok"] == sum(i.control.agent_id == _gold_agent(i.subtask) for i in direct)
    assert t["forgone_bad"] == sum(
        i.control.outcome == helpers.ASSIGNED and i.control.agent_id != _gold_agent(i.subtask)
        for i in direct
    )
    assert t["already_reviewed"] == sum(i.control.outcome == helpers.REVIEW for i in direct)
    assert t["gated_ok"] == sum(
        i.gated.outcome == helpers.ASSIGNED and i.gated.agent_id == _gold_agent(i.subtask)
        for i in items
    )
    assert t["control_ok"] == sum(i.control.agent_id == _gold_agent(i.subtask) for i in items)
    assert t["gated_assigned"] == sum(i.gated.outcome == helpers.ASSIGNED for i in items)
    assert t["control_assigned"] == sum(i.control.outcome == helpers.ASSIGNED for i in items)
    # Every gold-correct change is either a direct deferral or a spillover, so the books close.
    non_direct = [i for i in items if i.kind in ("dependency", "agent", "newly", "other")]
    assert t["gated_ok"] - t["control_ok"] == t["other_net_ok"] - t["forgone_ok"]
    assert t["other_net_ok"] == sum(
        (i.gated.agent_id == _gold_agent(i.subtask) and i.gated.outcome == helpers.ASSIGNED)
        - (i.control.agent_id == _gold_agent(i.subtask))
        for i in non_direct
    )


def _counts():
    """Held-out totals from the independent derivation alone, never the study's own code."""
    c = Counter()
    reasons = Counter()
    for holdout in HOLDOUTS:
        _, gated, control = _independent(holdout)
        c["folds"] += 1
        for s in holdout:
            g, k = gated[s], control[s]
            gold = _gold_agent(s)
            g_ok = g.outcome == helpers.ASSIGNED and g.agent_id == gold
            k_ok = k.outcome == helpers.ASSIGNED and k.agent_id == gold
            c["n"] += 1
            c["gate_assigned"] += g.outcome == helpers.ASSIGNED
            c["control_assigned"] += k.outcome == helpers.ASSIGNED
            c["gate_ok"] += g_ok
            c["control_ok"] += k_ok
            if g.outcome == helpers.REVIEW:
                reasons[g.reason] += 1
            if g.reason == helpers.BELOW_CONFIDENCE_THRESHOLD:
                c["direct"] += 1
                c["forgone_ok"] += k_ok
                c["forgone_bad"] += k.outcome == helpers.ASSIGNED and not k_ok
                c["already_reviewed"] += k.outcome == helpers.REVIEW
            elif (g.outcome, g.agent_id) != (k.outcome, k.agent_id) or (
                g.outcome == k.outcome == helpers.REVIEW and g.reason != k.reason
            ):
                # "non_direct" is every change that is not a direct confidence review. The study
                # calls only its leftover bucket "other", which is counted apart as "other" here.
                c["non_direct"] += 1
                c["non_direct_net_ok"] += g_ok - k_ok
                if g.reason == helpers.DEPENDENCY_NOT_ASSIGNED:
                    c["dependency"] += 1
                elif g.outcome == k.outcome == helpers.ASSIGNED:
                    c["agent"] += 1
                elif g.outcome == helpers.ASSIGNED and k.outcome == helpers.REVIEW:
                    c["newly"] += 1
                else:
                    c["other"] += 1
    return c, reasons


COUNTS, REASON_COUNTS = _counts()


def test_the_study_totals_match_the_independent_counts_and_the_recorded_audit():
    t = study.totals(study.all_folds(SCORES, GOLD))
    for key in (
        "gate_assigned",
        "gate_ok",
        "control_assigned",
        "control_ok",
        "direct",
        "forgone_ok",
        "forgone_bad",
        "already_reviewed",
    ):
        study_key = {"gate_assigned": "gated_assigned", "gate_ok": "gated_ok"}.get(key, key)
        assert t[study_key] == COUNTS[key], key
    # The study's net figure covers every non-direct change, which the oracle names non_direct.
    assert t["other_net_ok"] == COUNTS["non_direct_net_ok"]
    assert t["decisions"] == COUNTS["n"] and t["folds"] == COUNTS["folds"]
    assert t["kinds"]["agent"] == COUNTS["agent"]
    assert t["kinds"]["newly"] == COUNTS["newly"]
    assert t["kinds"]["dependency"] == COUNTS["dependency"] == 0
    # The study's "other" is only the leftover bucket, never the aggregate of non-direct changes.
    assert t["kinds"]["other"] == COUNTS["other"] == 0
    non_direct_kinds = sum(t["kinds"][k] for k in study.OTHER_KINDS)
    assert non_direct_kinds == COUNTS["non_direct"]
    assert non_direct_kinds == (
        COUNTS["dependency"] + COUNTS["agent"] + COUNTS["newly"] + COUNTS["other"]
    )
    # The same figures as an independent bitmask audit of the stored answers.
    assert (COUNTS["folds"], COUNTS["n"]) == (62, 186)
    assert (COUNTS["control_assigned"], COUNTS["control_ok"]) == (155, 93)
    assert (COUNTS["gate_assigned"], COUNTS["gate_ok"]) == (146, 85)
    assert (COUNTS["direct"], COUNTS["forgone_ok"], COUNTS["forgone_bad"]) == (16, 15, 0)
    assert COUNTS["already_reviewed"] == 1
    assert (COUNTS["agent"], COUNTS["newly"], COUNTS["non_direct"]) == (7, 6, 13)
    assert COUNTS["non_direct_net_ok"] == 7
    assert (
        COUNTS["gate_ok"] - COUNTS["control_ok"]
        == COUNTS["non_direct_net_ok"] - COUNTS["forgone_ok"]
    )


def test_only_the_two_real_review_reasons_appear_and_no_dependency_review_does():
    items = [i for f in study.all_folds(SCORES, GOLD) for i in f.items]
    reasons = Counter(i.gated.reason for i in items if i.gated.outcome == helpers.REVIEW)
    assert reasons == REASON_COUNTS
    assert reasons == {
        helpers.BELOW_CONFIDENCE_THRESHOLD: 16,
        helpers.NO_ELIGIBLE_AGENT: 24,
    }
    assert helpers.DEPENDENCY_NOT_ASSIGNED not in reasons
    assert not [i for i in items if i.kind == "dependency"]


def test_the_dependency_path_is_classified_by_an_explicit_synthetic_control():
    def decision(outcome, reason, agent=None):
        return SimpleNamespace(outcome=outcome, reason=reason, agent_id=agent)

    review_dep = decision(helpers.REVIEW, helpers.DEPENDENCY_NOT_ASSIGNED)
    review_low = decision(helpers.REVIEW, helpers.BELOW_CONFIDENCE_THRESHOLD, "a")
    assigned = decision(helpers.ASSIGNED, "best eligible agent", "a")
    other_agent = decision(helpers.ASSIGNED, "best eligible agent", "b")
    none_left = decision(helpers.REVIEW, helpers.NO_ELIGIBLE_AGENT)
    assert study._kind(review_dep, assigned) == "dependency"
    assert study._kind(review_low, assigned) == "direct"
    assert study._kind(review_low, none_left) == "direct"
    assert study._kind(other_agent, assigned) == "agent"
    assert study._kind(assigned, none_left) == "newly"
    assert study._kind(none_left, assigned) == "other"
    assert study._kind(assigned, assigned) == "same"


def _synthetic_decision(outcome, reason, agent=None):
    return SimpleNamespace(outcome=outcome, reason=reason, agent_id=agent)


def test_reviews_with_the_same_outcome_and_agent_are_told_apart_by_their_reason():
    review = helpers.REVIEW
    dependency = _synthetic_decision(review, helpers.DEPENDENCY_NOT_ASSIGNED)
    no_agent = _synthetic_decision(review, helpers.NO_ELIGIBLE_AGENT)
    low_a = _synthetic_decision(review, helpers.BELOW_CONFIDENCE_THRESHOLD, "a")
    held_a = _synthetic_decision(review, "held for a person", "a")
    # Same outcome and agent, different reason: the reason change is classified, not hidden.
    assert study._kind(dependency, no_agent) == "dependency"
    assert study._kind(no_agent, dependency) == "other"
    # A direct review is direct even when the control also reviews that same agent.
    assert study._kind(low_a, held_a) == "direct"
    # A reason that is not a confidence or dependency reason is a new "other" change.
    assert study._kind(held_a, low_a) == "other"
    assert study._kind(held_a, _synthetic_decision(review, "held again", "a")) == "other"
    # Identical reviews, and assignments that differ only in wording, are still unchanged.
    assert study._kind(no_agent, _synthetic_decision(review, helpers.NO_ELIGIBLE_AGENT)) == "same"
    assert study._kind(low_a, _synthetic_decision(review, low_a.reason, "a")) == "same"
    assert (
        study._kind(
            _synthetic_decision(helpers.ASSIGNED, "best eligible agent", "a"),
            _synthetic_decision(helpers.ASSIGNED, "another wording", "a"),
        )
        == "same"
    )


def test_a_reason_change_is_counted_under_other_and_not_under_direct_or_same():
    gated = _synthetic_decision(helpers.REVIEW, "held for a person", "a")
    control = _synthetic_decision(helpers.REVIEW, helpers.NO_ELIGIBLE_AGENT, "a")
    item = study.Item("s", gated, control, "a", study._kind(gated, control))
    t = study.totals([study.Fold(("s",), 0, 0.0, (item,))])
    assert item.kind == "other"
    assert t["kinds"] == {"other": 1}
    assert t["direct"] == 0
    assert sum(t["kinds"][k] for k in study.OTHER_KINDS) == 1
    assert t["other_net_ok"] == 0


def test_other_changes_are_counted_apart_from_direct_ones():
    items = [i for f in study.all_folds(SCORES, GOLD) for i in f.items]
    for i in items:
        if i.kind == "dependency":
            assert i.gated.reason == helpers.DEPENDENCY_NOT_ASSIGNED
        if i.kind == "direct":
            assert i.gated.reason == helpers.BELOW_CONFIDENCE_THRESHOLD
        if i.kind == "same":
            assert (i.gated.outcome, i.gated.agent_id) == (i.control.outcome, i.control.agent_id)


def test_no_primary_scored_case_is_deferred_by_the_primary_gate():
    threshold, primary = study.primary_check(SCORES, GOLD)
    pool = list(ROWS.values())
    assert threshold == select_confidence_threshold(
        [score_level(a) == g for _, a, g in pool],
        [a.confidence for _, a, _ in pool],
        min_coverage=0.9,
    )
    assert set(primary) == {"validation", "test"}
    assert primary["validation"]["decisions"] == len(helpers.VALIDATION_SUBTASKS)
    assert primary["test"]["decisions"] == len(helpers.TEST_SUBTASKS)
    for name, result in primary.items():
        # The primary confidence gate never defers a scored subtask.
        assert result["reviews"][helpers.BELOW_CONFIDENCE_THRESHOLD] == 0, name
        assert result["lowest"] >= threshold
    # Validation has one deferral of another kind and test has none.
    assert dict(primary["validation"]["reviews"]) == {helpers.NO_ELIGIBLE_AGENT: 1}
    assert dict(primary["test"]["reviews"]) == {}
    # The same reasons come from scheduling directly with the primary threshold.
    direct = helpers.assign(
        helpers.VALIDATION_AGENTS, helpers.VALIDATION_SUBTASKS, SCORES, threshold
    ).decisions
    assert Counter(d.reason for d in direct if d.outcome == helpers.REVIEW) == {
        helpers.NO_ELIGIBLE_AGENT: 1
    }


class _ValidationOnlyLabels(Mapping):
    """The labels mapping with a guard. Only validation ids may be looked up, one at a time."""

    def __init__(self, labels, allowed):
        self._labels = labels
        self._allowed = allowed
        self.looked_up = []

    def __getitem__(self, key):
        self.looked_up.append(key)
        if key not in self._allowed:
            raise AssertionError(f"label lookup outside validation {key!r}")
        return self._labels[key]

    def __iter__(self):
        raise AssertionError("the whole labels mapping was enumerated")

    def __len__(self):
        raise AssertionError("the whole labels mapping was enumerated")


def test_the_report_looks_up_no_label_outside_validation(monkeypatch, capsys):
    validation_ids = {v[0] for v in ROWS.values()}
    test_ids = {e.id for e in load_inputs(RECIPE) if e.split == "test"}
    assert test_ids and not test_ids & validation_ids
    guard = _ValidationOnlyLabels(load_labels(RECIPE), validation_ids)
    # The guard itself rejects a test label lookup and a whole-mapping read.
    with pytest.raises(AssertionError):
        guard[sorted(test_ids)[0]]
    with pytest.raises(AssertionError):
        list(guard.items())
    guard.looked_up.clear()
    loads = []

    def guarded_load_labels(recipe_dir=None):
        loads.append(recipe_dir)
        return guard

    monkeypatch.setattr(study, "load_labels", guarded_load_labels)
    assert study.main(["--examples", "2"]) == 0
    capsys.readouterr()
    assert loads, "the report never loaded labels, so the guard checked nothing"
    assert guard.looked_up
    assert set(guard.looked_up) == validation_ids


def test_the_printed_table_group_heading_columns_and_rows_are_aligned(capsys):
    assert study.main(["--examples", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    start = lines.index(study.GROUPS)
    assert lines[start + 1] == study.HEADER
    rows = lines[start + 2 : start + 2 + 62]
    assert len(rows) == 62
    for r in rows:
        assert r.count("|") == 4, r
    assert "|" not in lines[start + 2 + 62]  # the 62 rows are all of them, then the legend
    table = [lines[start], lines[start + 1], *rows]
    bars = [i for i, ch in enumerate(study.HEADER) if ch == "|"]
    assert len(bars) == 4
    for line in table:
        assert [i for i, ch in enumerate(line) if ch == "|"] == bars
    # The group names are centred in widths of 8, 8, 17 and 16 between the bars.
    segments = study.GROUPS.split("|")[1:]
    assert [len(s) for s in segments] == [8, 8, 17, 16]
    assert [s.strip() for s in segments] == ["gate", "control", "low confidence", "other changes"]
    assert "low-confidence reviews" not in study.GROUPS


def test_each_fold_gets_a_fresh_budget(monkeypatch):
    """Observe the real scheduler building a new ``Budget`` for every schedule it runs.

    The real ``Budget`` class and the real ``assign`` still do all the work. The wrappers only
    remember each budget the moment it is built, with its counters then, and each result.
    """
    assert study.helpers is helpers  # one module, so patching it reaches the study's scheduler
    for agent in helpers.VALIDATION_AGENTS:
        assert agent.capacity == 1
    real_budget, real_assign = helpers.Budget, helpers.assign
    built, results = [], []

    def recording_budget(*args, **limits):
        budget = real_budget(*args, **limits)
        built.append((budget, budget.to_dict()))
        return budget

    def recording_assign(*args, **kwargs):
        result = real_assign(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(helpers, "Budget", recording_budget)
    monkeypatch.setattr(helpers, "assign", recording_assign)

    folds = study.all_folds(SCORES, GOLD)
    # Every fold runs the gated and the control schedule, and each builds its own Budget.
    assert len(folds) == 62
    assert len(results) == len(built) == 2 * len(folds)
    assert len({id(b) for b, _ in built}) == len(built)  # all alive in `built`, so none reused
    cost = {s.id: s.cost for s in helpers.VALIDATION_SUBTASKS}
    capacity = {a.id: a.capacity for a in helpers.VALIDATION_AGENTS}
    spent_anything = False
    for result, (budget, at_construction) in zip(results, built, strict=True):
        assert result.budget is budget  # the schedule's own budget, built for that schedule
        # It started untouched at full capacity, whatever earlier schedules had spent.
        assert at_construction == {
            a: {"limit": cap, "used": 0, "remaining": cap} for a, cap in capacity.items()
        }
        # It holds exactly what this schedule's own assignments cost and nothing carried over.
        expected = dict.fromkeys(capacity, 0)
        for d in result.decisions:
            if d.outcome == helpers.ASSIGNED:
                expected[d.agent_id] += cost[d.subtask_id]
        assert {a: budget.used(a) for a in capacity} == expected
        spent_anything |= any(expected.values())
    assert spent_anything, "no schedule spent any budget, so reuse would have gone unnoticed"
    # A run on its own is repeatable and builds two new budgets again.
    before = len(built)
    holdout = {"s2-api-implementation"}
    assert study.run_fold(holdout, SCORES, GOLD) == study.run_fold(holdout, SCORES, GOLD)
    assert len(built) == before + 4
    assert len({id(b) for b, _ in built}) == len(built)


def test_a_live_request_in_the_environment_is_ignored(monkeypatch, capsys):
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("JEV_COOKBOOK_LIVE_MODEL", raising=False)
    assert study.main(["--examples", "2"]) == 0
    out = capsys.readouterr().out
    assert "every nonempty proper subset" in out
    assert "Totals over 62 folds" in out
    assert out.count(study.SYNTHETIC_NOTE) == 3
    assert out.count(study.SELECTION_NOTE) == 2
    assert out.count(study.PRIMARY_SELECTION_NOTE) == 1
    for reason in (
        helpers.BELOW_CONFIDENCE_THRESHOLD,
        helpers.NO_ELIGIBLE_AGENT,
        helpers.DEPENDENCY_NOT_ASSIGNED,
    ):
        assert f"{REASON_COUNTS[reason]:>4} x '{reason}'" in out
    assert f"{0:>4} x '{helpers.DEPENDENCY_NOT_ASSIGNED}'" in out
    assert "No held-out subtask was deferred because a dependency was not assigned." in out
    assert "cannot support a claim about a model" in out
    assert "look up validation labels only, never a test label" in out
    assert "never looks up a test label" in out
    assert "no live request" in out
    assert "hold out 1 subtask and" in out
    assert "1 subtasks" not in out
    assert (
        f"Direct low-confidence reviews {COUNTS['direct']}. The control had assigned "
        f"{COUNTS['forgone_ok']} correct and {COUNTS['forgone_bad']} incorrect agents there, and "
        f"{COUNTS['already_reviewed']} was already in review."
    ) in out
    assert f"{COUNTS['newly']} assigned instead of review" in out
    assert f"{COUNTS['agent']} different agents" in out
    assert "0 dependency reviews" in out
    # Both kinds of low-confidence review appear as concrete examples.
    examples = [line for line in out.splitlines() if line.lstrip().startswith("e.g.")]
    assert len(examples) == 2
    assert sum("Control assigned" in line for line in examples) == 1
    assert sum("Control was already in review" in line for line in examples) == 1
    assert all(f"reason '{helpers.BELOW_CONFIDENCE_THRESHOLD}'" in line for line in examples)
    review_line = next(line for line in examples if "already in review" in line)
    assert f"with reason '{helpers.NO_ELIGIBLE_AGENT}'" in review_line
    assert "Control assigned None" not in out
    primary = study.primary_check(SCORES, GOLD)[1]
    assert (
        f"validation, {primary['validation']['decisions']} decisions, 0 deferred by the "
        "confidence check, 1 deferred for other reasons {'no eligible agent': 1}"
    ) in out
    assert (
        f"test, {primary['test']['decisions']} decisions, 0 deferred by the confidence check, "
        "0 deferred for other reasons {}"
    ) in out


def test_the_readme_quotes_the_reproduction_command_and_the_observed_counts():
    readme = " ".join((RECIPE / "README.md").read_text("utf-8").split())
    assert "python recipes/49-multi-agent-task-assignment/gate_study.py" in readme
    c = COUNTS
    for claim in (
        f"{c['n']} held-out decisions",
        f"{c['direct']} low-confidence reviews",
        f"{c['forgone_ok']} of them replaced a gold-correct assignment",
        f"{c['forgone_bad']} replaced an incorrect one",
        f"{c['already_reviewed']} was already in review",
        f"{c['agent']} different agents",
        f"{c['newly']} newly assigned instead of review",
        f"net gold-correct change of {c['non_direct_net_ok']:+d}",
        f"{c['folds']} folds",
        "synthetic",
        "overlap",
    ):
        assert claim in readme, claim
    assert "confidence below the threshold" in readme
    assert "no eligible agent" in readme


def test_the_selector_is_imported_by_name_and_called_with_min_coverage_point_nine():
    tree = ast.parse((RECIPE / "gate_study.py").read_text("utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "jev_cookbook.evaluation"
        for alias in node.names
    }
    assert "select_confidence_threshold" in imported
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "select_confidence_threshold"
    ]
    assert len(calls) == 1
    assert [k.arg for k in calls[0].keywords] == ["min_coverage"]
    assert study.MIN_COVERAGE == 0.9
    assert study.NO_GATE == 0.0
