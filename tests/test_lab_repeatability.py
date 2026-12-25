"""Test the experiment, the pair counts and the independent labels."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.repeatability import draw, rescore, run, score, summarize
from jev_cookbook.labs.run import Scenario, run_selection
from tests.lab_answers import LAB, enable_live
from tests.lab_checks import run_learner_path
from tests.lab_route import capped


def test_experiment_repeats_exactly_the_same_public_requests():
    result = run()
    assert result == run()
    assert result["calls"] == len(result["trace"]) == 6
    for index in (0, 1):
        repeats = result["trace"][index::2]
        assert set(repeats[0]["state"]) == {"notice"}
        assert all(r["state"] == repeats[0]["state"] for r in repeats)
        assert all(r["questions"] == repeats[0]["questions"] for r in repeats)
        assert len({r["result"]["answers"]["bring_gear"]["noul"] for r in repeats}) == 3


def test_stricter_policy_eliminates_disagreement_but_costs_five_correct_answers():
    baseline = run()
    strict = run(challenge=True)
    assert baseline["trace"] == strict["trace"]
    assert baseline["outcome"] == "2/12 pairs disagree, 8/12 decisions correct"
    assert strict["outcome"] == "0/12 pairs disagree, 3/12 decisions correct"
    assert baseline["details"]["disagreement_rate"] == 2 / 12
    assert strict["details"]["accuracy"] == 3 / 12
    assert baseline["details"]["groups"]["Thu gear"] == {
        "gold": False,
        "decisions": [True, True, True],
        "flips": 0,
        "pairs": 3,
        "correct": 0,
    }


def test_count_all_unordered_pairs_and_treat_cutoff_equality_as_negative():
    values = [0.5, 0.2, 0.8, 0.7]
    outcome = summarize(values, gold=True, cutoff=0.5)
    assert outcome["decisions"] == [False, False, True, True]
    assert (outcome["flips"], outcome["pairs"], outcome["correct"]) == (4, 6, 2)
    assert summarize([0.8, 0.5, 0.7, 0.2], gold=False, cutoff=0.5)["flips"] == 4


def test_injected_backend_supplies_every_repeat_for_both_questions():
    def script(state, questions, rng):
        changed = "Friday" in state["notice"]
        return {"schedule": "moved" if changed else "unchanged", "bring_gear": float(changed)}

    result = run(challenge=True, backend=ScriptedBackend(script))
    assert result["outcome"] == "0/12 pairs disagree, 12/12 decisions correct"
    assert result["details"]["accuracy"] == 1
    assert result["calls"] == 6


@pytest.mark.parametrize(
    ("values", "cutoff"),
    [([], 0.5), ([1], 0.5), ([1, -0.01], 0.5), ([0, float("nan")], 0.5), ([0, 1], 1.1)],
)
def test_reject_invalid_experiments(values, cutoff):
    with pytest.raises(ValueError):
        summarize(values, gold=False, cutoff=cutoff)


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file and checks the notebook before its prediction cell against them.
ANSWER_TERMS = ("8 of 12", "3 of 12", "0 of 12", "2 of 12", "7 of 12", "fall")
PREDICTION_OPTIONS = ("rise", "fall", "stay")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "repeatability" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"rise"', "Not yet. Count the decisions that match the answer key"),
    ("right", '"fall"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["repeat-reveal"]
    assert "default      0.50          2 of 12          8 of 12" in outputs["repeat-reveal"]
    assert "challenge    0.75          0 of 12          3 of 12" in outputs["repeat-reveal"]
    assert "0.60          2 of 12          7 of 12" in outputs["repeat-sweep"]
    assert "The reset matches the first reveal." in outputs["repeat-reset"]


def test_the_learner_path_takes_an_edited_cutoff_as_its_control(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess="None",
        edits={"CHALLENGE_CUTOFF = 0.60": "CHALLENGE_CUTOFF = 0.65"},
    )["outputs"]
    feedback = outputs["repeat-feedback"]
    assert "Cutoff 0.65: 2 of 12 pairs disagree, 5 of 12 correct." in feedback
    assert "Default cutoff 0.50: 2 of 12 pairs disagree, 8 of 12 correct." in feedback
    assert "Fri gear      decisions [False, True, True]  answer key yes" in feedback
    assert "default cutoff: 0.5 | challenge cutoff: 0.75" in outputs["repeat-reset"]


def test_cutoff_keyword_default_changes_nothing_and_an_explicit_value_only_rescores():
    assert run() == run(cutoff=0.50)
    assert run(challenge=True) == run(challenge=True, cutoff=0.75)
    rescored = run(challenge=True, cutoff=0.60)
    assert rescored["details"]["cutoff"] == 0.60
    assert rescored["trace"] == run(challenge=True)["trace"]
    assert rescored["outcome"] == "2/12 pairs disagree, 7/12 decisions correct"


def test_cutoff_keyword_at_the_tie_counts_equality_as_no():
    tied = run(cutoff=0.65)
    assert tied["details"]["cutoff"] == 0.65
    assert tied["details"]["groups"]["Fri gear"]["decisions"] == [False, True, True]


def test_the_learner_path_with_a_0_65_cutoff_matches_the_scripted_arithmetic(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "sixty_five",
        guess="None",
        edits={"CHALLENGE_CUTOFF = 0.60": "CHALLENGE_CUTOFF = 0.65"},
    )["outputs"]
    assert "Cutoff 0.65: 2 of 12 pairs disagree, 5 of 12 correct." in outputs["repeat-feedback"]


def test_the_learner_path_at_the_shipped_0_60_cutoff_reports_2_of_12_and_7_of_12(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "shipped", guess="None")["outputs"]
    assert "Cutoff 0.60: 2 of 12 pairs disagree, 7 of 12 correct." in outputs["repeat-feedback"]


# Live route (#915 part 2): one draw of readings, rescored at other cutoffs without a request.
# A fresh draw is a new set of requests, so it is labelled as one in the tests below.

PANELS = {
    "Fri": [(0.45, 0.65), (0.52, 0.71), (0.63, 0.69)],
    "Thu": [(0.10, 0.82), (0.15, 0.83), (0.17, 0.87)],
}


def readings_respond(sequences):
    """Each notice's answers come from its own list, one entry per request, in order."""
    cursor = {notice: 0 for notice in sequences}
    notices = {
        "Fri": "Telescope night moved to Friday. Please bring your own binoculars.",
        "Thu": "Telescope night is still on for Thursday. We will supply the binoculars.",
    }

    def respond(state, questions):
        key = next(k for k, text in notices.items() if text == state["notice"])
        moved, gear = sequences[key][cursor[key]]
        cursor[key] += 1
        return {"schedule": {"moved": moved, "unchanged": 1 - moved}, "bring_gear": gear}

    return respond


def test_one_draw_rescored_at_two_cutoffs_sends_six_requests(monkeypatch):
    enable_live(monkeypatch)
    live, service = capped("repeatability-draw", readings_respond(PANELS))
    with live:
        readings, trial = draw(live.backend)
        assert len(service.calls) == 6
        at_half = rescore(readings, cutoff=0.50)
        at_three_quarters = rescore(readings, cutoff=0.75)
        assert len(service.calls) == 6, "rescoring must not send a request"
    assert len(trial.trace) == 6
    assert at_half["outcome"] == "2/12 pairs disagree, 8/12 decisions correct"
    assert at_three_quarters["outcome"] == "0/12 pairs disagree, 3/12 decisions correct"


def test_a_fresh_draw_is_a_new_set_of_requests_and_readings(monkeypatch):
    enable_live(monkeypatch)
    fresh = {"Fri": PANELS["Fri"] + [(0.95, 0.99)] * 3, "Thu": PANELS["Thu"] + [(0.05, 0.01)] * 3}
    live, service = capped("repeatability-fresh", readings_respond(fresh))
    with live:
        first, first_trial = draw(live.backend)
        second, second_trial = draw(live.backend)
    assert len(service.calls) == 12
    assert first_trial.trace[0]["result"] != second_trial.trace[0]["result"]
    assert score(first, cutoff=0.50)[0] != score(second, cutoff=0.50)[0]


def test_a_reading_at_exactly_the_cutoff_counts_as_no(monkeypatch):
    enable_live(monkeypatch)
    gear = {"Fri": [(0.45, 0.75), (0.52, 0.71), (0.63, 0.69)], "Thu": PANELS["Thu"]}
    live, service = capped("repeatability-tie", readings_respond(gear))
    with live:
        readings, _ = draw(live.backend)
    at_tie = score(readings, cutoff=0.75)[1]["groups"]["Fri gear"]["decisions"]
    just_below = score(readings, cutoff=0.74)[1]["groups"]["Fri gear"]["decisions"]
    assert at_tie == [False, False, False]
    assert just_below == [True, False, False]
    assert len(service.calls) == 6


def test_a_request_cap_of_four_stops_the_second_notice_draw(monkeypatch):
    enable_live(monkeypatch)
    scenario = Scenario(LAB["repeatability"], False)
    live, service = capped("repeatability-cap", readings_respond(PANELS), max_requests=4)
    with live:
        report = run_selection([scenario], live=live)
    assert report.stop is not None and report.stop.reason == "budget exhausted"
    assert report.stop.decisions == len(service.calls) == 4


def test_a_single_reading_cannot_be_scored_and_sends_nothing(monkeypatch):
    enable_live(monkeypatch)
    live, service = capped("repeatability-one", readings_respond(PANELS))
    with live:
        readings, _ = draw(live.backend)
        one = {day: values[:1] for day, values in readings.items()}
        with pytest.raises(ValueError, match="at least two"):
            score(one, cutoff=0.5)
    assert len(service.calls) == 6
