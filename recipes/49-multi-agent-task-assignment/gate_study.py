"""Exhaustive leave-subtasks-out check of recipe 49's confidence gate, offline and validation only.

For every nonempty proper subset of the six validation subtasks, all pairs of those subtasks are
withheld, ``select_confidence_threshold`` picks a threshold from the remaining pairs alone, and
the real scheduler (``helpers.assign``) runs over the whole dependency graph with a fresh budget.
Only the withheld subtasks are scored against gold, next to the same scheduler with the gate
inactive (threshold 0.0), which is a control and not a competing method.

Run from the repository root::

    python recipes/49-multi-agent-task-assignment/gate_study.py

The backend is always the stored replay. ``JEV_COOKBOOK_LIVE`` is never read, so a live request
in the environment changes nothing. Each fold selects its threshold from its training pairs'
labels and uses its held-out pairs' labels only to score decisions afterwards. The primary gate
uses all validation labels. ``load_labels`` parses the whole labels file, but no test label is
looked up. The demo rows and every stored answer are left untouched.
"""

import argparse
import textwrap
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from jev_cookbook import ReplayBackend, load_helpers
from jev_cookbook.evaluation import score_level, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent
helpers = load_helpers(RECIPE)

MIN_COVERAGE = 0.9
NO_GATE = 0.0  # every confidence is at least 0.0, so the confidence check can never fire
OTHER_KINDS = ("dependency", "agent", "newly", "other")
REASONS = (
    helpers.BELOW_CONFIDENCE_THRESHOLD,
    helpers.NO_ELIGIBLE_AGENT,
    helpers.DEPENDENCY_NOT_ASSIGNED,
)

SYNTHETIC_NOTE = (
    "Synthetic: every answer is a hand-written offline replay, so these counts check the "
    "pipeline and say nothing about a model."
)
SELECTION_NOTE = (
    "Selection: each fold's threshold was chosen on its own training pairs only with "
    "min_coverage=0.9, and the folds overlap, so they are not independent trials."
)
PRIMARY_SELECTION_NOTE = (
    "Selection: the primary threshold was chosen on all validation pairs with min_coverage=0.9, "
    "the same rule the notebook uses."
)


@dataclass(frozen=True)
class Item:
    """One held-out subtask under the gate and under the control."""

    subtask: str
    gated: object  # helpers.Decision
    control: object  # helpers.Decision
    gold_agent: str
    kind: str  # same, direct, dependency, agent, newly, other

    @property
    def control_assigned(self) -> bool:
        return self.control.outcome == helpers.ASSIGNED

    @property
    def gated_ok(self) -> bool:
        return self.gated.outcome == helpers.ASSIGNED and self.gated.agent_id == self.gold_agent

    @property
    def control_ok(self) -> bool:
        return self.control.outcome == helpers.ASSIGNED and self.control.agent_id == self.gold_agent


@dataclass(frozen=True)
class Fold:
    holdout: tuple
    train_pairs: int
    threshold: float
    items: tuple


def load_validation():
    """``(scores, gold_levels)`` for the validation pairs, read from the stored replay."""
    scores, gold = _stored_answers("validation", with_labels=True)
    return scores, gold


def _stored_answers(split, with_labels):
    backend = ReplayBackend.from_json(responses_path(RECIPE))
    if backend.mode != "synthetic":
        raise RuntimeError(f"expected a synthetic replay, got {backend.mode!r}")
    questions = helpers.build_questions()
    labels = load_labels(RECIPE) if with_labels else {}
    scores, gold = {}, {}
    for e in load_inputs(RECIPE):
        if e.split != split:
            continue
        key = (e.fields["agent_id"], e.fields["subtask_id"])
        scores[key] = backend.decide(helpers.build_state(e.fields), questions)["suitability"]
        if with_labels:
            gold[key] = labels[e.id]
    return scores, gold


def select_threshold(scores, gold_levels, train_keys):
    """The gate chosen from ``train_keys`` alone. Nothing outside those pairs is read."""
    train_keys = sorted(train_keys)
    correct = [score_level(scores[k]) == gold_levels[k] for k in train_keys]
    confidence = [scores[k].confidence for k in train_keys]
    return select_confidence_threshold(correct, confidence, min_coverage=MIN_COVERAGE)


def _kind(g, c):
    if (g.outcome, g.agent_id) == (c.outcome, c.agent_id):
        # Two reviews of the same agent (or of no agent) can still differ in why they happened.
        # Only then is the reason change classified below instead of being hidden as "same".
        if g.outcome != helpers.REVIEW or g.reason == c.reason:
            return "same"
    if g.reason == helpers.BELOW_CONFIDENCE_THRESHOLD:
        return "direct"
    if g.reason == helpers.DEPENDENCY_NOT_ASSIGNED:
        return "dependency"
    if g.outcome == c.outcome == helpers.ASSIGNED:
        return "agent"
    if g.outcome == helpers.ASSIGNED and c.outcome == helpers.REVIEW:
        return "newly"
    return "other"


def run_fold(holdout, scores, gold_levels):
    agents, subtasks = helpers.VALIDATION_AGENTS, helpers.VALIDATION_SUBTASKS
    train = [k for k in scores if k[1] not in holdout]
    threshold = select_threshold(scores, gold_levels, train)
    # Scheduling ranks eligible candidates by each answer's score and then compares the
    # winner's confidence with the threshold. It is given no gold labels at all. Gold levels
    # are looked up below, after both runs, for the held-out subtasks only.
    gated = helpers.assign(agents, subtasks, scores, threshold).by_id()
    control = helpers.assign(agents, subtasks, scores, NO_GATE).by_id()
    items = tuple(
        Item(
            s,
            gated[s],
            control[s],
            helpers.gold_best_agent(s, agents, gold_levels),
            _kind(gated[s], control[s]),
        )
        for s in sorted(holdout)
    )
    return Fold(tuple(sorted(holdout)), len(train), threshold, items)


def all_folds(scores, gold_levels):
    ids = sorted(s.id for s in helpers.VALIDATION_SUBTASKS)
    return [
        run_fold(set(h), scores, gold_levels)
        for size in range(1, len(ids))
        for h in combinations(ids, size)
    ]


def primary_check(scores, gold_levels):
    """Run the primary gate on both scored scenarios and count deferrals of any kind.

    The threshold uses every validation pair, as the notebook does. The test scenario is then
    scheduled from its stored answers, which the scheduler ranks by score and checks by the
    winner's confidence. ``load_validation`` parsed the full label file but retained only
    validation keys. ``primary_check`` gets no gold test labels and passes none to the
    scheduler. Its extra test read disables label loading via ``with_labels=False``.
    """
    threshold = select_threshold(scores, gold_levels, list(scores))
    test_scores, _ = _stored_answers("test", with_labels=False)
    out = {}
    for name, agents, subtasks, sc in (
        ("validation", helpers.VALIDATION_AGENTS, helpers.VALIDATION_SUBTASKS, scores),
        ("test", helpers.TEST_AGENTS, helpers.TEST_SUBTASKS, test_scores),
    ):
        decisions = helpers.assign(agents, subtasks, sc, threshold).decisions
        out[name] = {
            "decisions": len(decisions),
            "reviews": Counter(d.reason for d in decisions if d.outcome == helpers.REVIEW),
            "lowest": min(d.confidence for d in decisions if d.confidence is not None),
        }
    return threshold, out


def totals(folds):
    items = [i for f in folds for i in f.items]
    kinds = Counter(i.kind for i in items)
    direct = [i for i in items if i.kind == "direct"]
    other = [i for i in items if i.kind in OTHER_KINDS]
    return {
        "folds": len(folds),
        "decisions": len(items),
        "gated_assigned": sum(i.gated.outcome == helpers.ASSIGNED for i in items),
        "gated_ok": sum(i.gated_ok for i in items),
        "control_assigned": sum(i.control.outcome == helpers.ASSIGNED for i in items),
        "control_ok": sum(i.control_ok for i in items),
        "direct": len(direct),
        "forgone_ok": sum(i.control_ok for i in direct),
        "forgone_bad": sum(i.control_assigned and not i.control_ok for i in direct),
        "already_reviewed": sum(not i.control_assigned for i in direct),
        "kinds": kinds,
        "other_net_ok": sum(i.gated_ok - i.control_ok for i in other),
    }


def _short(subtask_id):
    return subtask_id.split("-")[0]


def _row(f):
    its = f.items
    kinds = Counter(i.kind for i in its)
    direct = [i for i in its if i.kind == "direct"]
    g_asg = sum(i.gated.outcome == helpers.ASSIGNED for i in its)
    c_asg = sum(i.control_assigned for i in its)
    names = ",".join(_short(s) for s in f.holdout)
    return (
        f"{names:<17}{len(f.holdout):>2}{f.train_pairs:>6}{f.threshold:>7.3f} |"
        f"{g_asg:>4}{sum(i.gated_ok for i in its):>3} |"
        f"{c_asg:>4}{sum(i.control_ok for i in its):>3}"
        f" |{kinds['direct']:>4}{sum(i.control_ok for i in direct):>4}"
        f"{sum(i.control_assigned and not i.control_ok for i in direct):>4}"
        f"{sum(not i.control_assigned for i in direct):>4} |"
        f"{kinds['dependency']:>4}{kinds['agent']:>4}{kinds['newly']:>4}{kinds['other']:>4}"
    )


HEADER = (
    f"{'held-out':<17}{'k':>2}{'train':>6}{'thr':>7} |{'asg':>4}{'ok':>3} |{'asg':>4}{'ok':>3}"
    f" |{'low':>4}{'ok':>4}{'bad':>4}{'rev':>4} |{'dep':>4}{'agt':>4}{'new':>4}{'oth':>4}"
)
GROUPS = (
    f"{'':<17}{'':>2}{'':>6}{'':>7} |{'gate':^8}|{'control':^8}|{'low confidence':^17}"
    f"|{'other changes':^16}"
)
LEGEND = (
    "k is the number of held-out subtasks and train the pairs that chose thr. asg counts "
    "assignments and ok those given to the gold agent. low counts gate reviews with the reason "
    "'confidence below the threshold'. For those, ok and bad count the control's correct and "
    "incorrect assignments that were forgone and rev counts the ones the control had already "
    "sent to review. dep is a dependency review, agt a different agent, new an assignment where "
    "the control had a review and oth any remaining difference."
)


def _control_phrase(item):
    c = item.control
    if item.control_assigned:
        verdict = "correct" if item.control_ok else "incorrect"
        return f"Control assigned {c.agent_id} ({verdict}), gold {item.gold_agent}."
    return f"Control was already in review with reason '{c.reason}', gold {item.gold_agent}."


def _describe(item, fold):
    g = item.gated
    head = f"holdout {{{','.join(_short(s) for s in fold.holdout)}}} {item.subtask} "
    if item.kind == "direct":
        return (
            head + f"would-be agent {g.agent_id}, confidence {g.confidence:.3f} < threshold "
            f"{fold.threshold:.3f}, reason '{g.reason}'. " + _control_phrase(item)
        )
    return head + f"reason '{g.reason}'. " + _control_phrase(item)


def _examples(folds, kind, count):
    """Concrete items of one kind. Direct reviews show the already-in-review case when present."""
    found = [(f, i) for f in folds for i in f.items if i.kind == kind]
    if kind != "direct" or count < 2:
        return found[:count]
    already = [p for p in found if not p[1].control_assigned]
    assigned = [p for p in found if p[1].control_assigned]
    return assigned[: count - 1 if already else count] + already[:1]


def report(examples=4):
    scores, gold = load_validation()
    folds = all_folds(scores, gold)
    t = totals(folds)
    p = print
    p("Recipe 49 confidence gate, leave-subtasks-out study (offline replay, validation pairs only)")
    p(f"Folds: every nonempty proper subset of the {len(helpers.VALIDATION_SUBTASKS)} subtasks.")
    sizes = Counter(len(f.holdout) for f in folds)
    train_by_size = {len(f.holdout): f.train_pairs for f in folds}
    for k in sorted(sizes):
        noun = "subtask" if k == 1 else "subtasks"
        p(f"  {sizes[k]} folds hold out {k} {noun} and train on {train_by_size[k]} pairs")
    p("Every run is an offline replay of stored answers, with no live request.")
    p("Thresholds and scoring look up validation labels only, never a test label.")
    p("")
    p(GROUPS)
    p(HEADER)
    for f in folds:
        p(_row(f))
    for line in textwrap.wrap(LEGEND, width=100):
        p(line)
    p("")
    p(f"Totals over {t['folds']} folds, {t['decisions']} held-out decisions.")
    p(f"  Gate    {t['gated_assigned']} assigned, {t['gated_ok']} gold-correct.")
    p(
        f"  Control {t['control_assigned']} assigned, {t['control_ok']} gold-correct "
        "(no confidence check, a control only)."
    )
    p(
        f"  Direct low-confidence reviews {t['direct']}. The control had assigned "
        f"{t['forgone_ok']} correct and {t['forgone_bad']} incorrect agents there, and "
        f"{t['already_reviewed']} was already in review."
    )
    k = t["kinds"]
    p(
        f"  Other changes {sum(k[x] for x in OTHER_KINDS)}, being {k['dependency']} dependency "
        f"reviews, {k['agent']} different agents, {k['newly']} assigned instead of review and "
        f"{k['other']} else, with a net gold-correct change of {t['other_net_ok']:+d}."
    )
    p("  " + SYNTHETIC_NOTE)
    p("  " + SELECTION_NOTE)
    p("")
    p("Reasons the scheduler gave for held-out reviews under the gate")
    reasons = Counter(
        i.gated.reason for f in folds for i in f.items if i.gated.outcome == helpers.REVIEW
    )
    for reason in REASONS:
        p(f"  {reasons[reason]:>4} x '{reason}'")
    for kind in ("direct", "dependency"):
        shown = _examples(folds, kind, examples)
        if kind == "dependency" and not shown and not reasons[helpers.DEPENDENCY_NOT_ASSIGNED]:
            p("  No held-out subtask was deferred because a dependency was not assigned.")
        for f, i in shown:
            p("  e.g. " + _describe(i, f))
    p("  " + SYNTHETIC_NOTE)
    p("  " + SELECTION_NOTE)
    p("")
    threshold, primary = primary_check(scores, gold)
    p(
        f"Primary gate (threshold {threshold:.3f}, all validation pairs) on the two scored "
        "scenarios:"
    )
    for name, r in primary.items():
        by_confidence = r["reviews"][helpers.BELOW_CONFIDENCE_THRESHOLD]
        p(
            f"  {name}, {r['decisions']} decisions, {by_confidence} deferred by the confidence "
            f"check, {sum(r['reviews'].values()) - by_confidence} deferred for other reasons "
            f"{dict(r['reviews'])}, lowest compared confidence {r['lowest']:.3f}"
        )
    p("  Only 'confidence below the threshold' comes from the confidence check.")
    p("  This read of the test split schedules stored answers and never looks up a test label.")
    p("  " + SYNTHETIC_NOTE)
    p("  " + PRIMARY_SELECTION_NOTE)
    p("")
    p(
        "How to read this: each subtask is held out in many folds, so the counts overlap and are "
        "not independent. They cannot support a claim about a model, and they do not show that the "
        "primary gate rejected anything, which the primary lines above report directly."
    )
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--examples", type=int, default=4, help="concrete deferrals to show")
    args = parser.parse_args(argv)
    return report(args.examples)


if __name__ == "__main__":
    raise SystemExit(main())
