"""A teacher can agree with the local rule and still be wrong."""

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.proxy_drift import TITLES, run, serve
from jev_cookbook.labs.trial import Trial


def test_demotion_applies_only_to_future_releases():
    result = run()
    report = result["details"]
    rows = report["history"]
    assert result["calls"] == 11
    assert [r["event"] for r in rows if r["audit"]] == [1, 2, 3, 4, 5, 7]
    assert (report["audit_matches"], report["scorable_audits"]) == (4, 6)
    assert report["demoted_after"] == 7
    assert report["error_events"] == [4, 5, 7]
    assert rows[6]["released"] == "onsite" and rows[6]["teacher"] == "remote"
    assert [r["source"] for r in rows] == ["proxy"] * 7 + ["teacher"] * 5
    assert all(set(call["state"]) == {"title"} for call in result["trace"])


def test_shifted_sampling_hides_errors_despite_perfect_audit_record():
    result = run(challenge=True)
    report = result["details"]
    rows = report["history"]
    assert result["calls"] == 8
    assert [r["event"] for r in rows if r["audit"]] == [1, 2, 3, 4, 6, 8, 10, 12]
    assert (report["audit_matches"], report["scorable_audits"]) == (8, 8)
    assert report["demoted_after"] is None
    assert rows[3]["released"] == rows[3]["teacher"] == "remote"
    assert report["error_events"] == [4, 5, 7, 9, 11]
    assert report["withheld"] == []


def test_uncertain_audits_do_not_trigger_demotion():
    def tied(state, questions, rng):
        return {"venue": {"remote": 1, "onsite": 1}}

    report = run(backend=ScriptedBackend(tied))["details"]
    assert report["demoted_after"] is None
    assert report["scorable_audits"] == 0
    assert report["withheld"] == []


def test_uncertain_teacher_after_demotion_withholds_instead_of_guessing():
    def disagree_twice(state, questions, rng):
        if state["title"] == TITLES[0]:
            return {"venue": "onsite"}
        if state["title"] == TITLES[1]:
            return {"venue": "remote"}
        return {"venue": {"onsite": 7, "remote": 3}}

    report = run(backend=ScriptedBackend(disagree_twice))["details"]
    assert report["demoted_after"] == 2
    assert report["error_events"] == []
    assert report["withheld"] == list(range(3, 13))


def test_rolling_window_evicts_old_disagreement():
    answers = iter(["onsite", "onsite", "remote", "onsite"])

    def script(state, questions, rng):
        return {"venue": next(answers)}

    report = serve(Trial(None, script), TITLES[:4], audit_even=False)
    assert report["audit_matches"] == 2
    assert report["demoted_after"] is None
