"""Quantities the notebook and README state in words, each re-derived from the committed fixtures
and helpers and pinned to its literal value, together with the sentence that states it."""

import inspect
import json
from collections import Counter
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _flat(text):
    return " ".join(text.split())


def _notebook():
    return json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))


def _markdown():
    cells = _notebook()["cells"]
    return _flat(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def _code():
    return ["".join(c["source"]) for c in _notebook()["cells"] if c["cell_type"] == "code"]


def _readme():
    return _flat((RECIPE / "README.md").read_text(encoding="utf-8"))


def _examples():
    return {e.id: e for e in load_inputs(RECIPE)}


def _decided():
    backend = get_backend(fixtures=responses_path(RECIPE))
    decided = {}
    for e in load_inputs(RECIPE):
        candidates = helpers.shortlist(e.fields["vendor"], e.fields["product"])
        answer = None
        if candidates:
            questions = helpers.build_questions(candidates)
            answer = backend.decide(helpers.build_state(e.fields), questions)["match"]
        decided[e.id] = (candidates, answer)
    return decided


def _real_candidate_pool():
    labels = load_labels(RECIPE)
    decided = _decided()
    return [
        (decided[e.id][1].choice == labels[e.id], decided[e.id][1].confidence)
        for e in select_split(load_inputs(RECIPE), "validation")
        if decided[e.id][1] is not None and decided[e.id][1].choice != helpers.NO_MATCH
    ]


def _gate():
    pool = _real_candidate_pool()
    return select_confidence_threshold(
        [c for c, _ in pool], [conf for _, conf in pool], target_accuracy=1.0
    )


def _results(split):
    decided = _decided()
    gate = _gate()
    results = {}
    for e in select_split(load_inputs(RECIPE), split):
        candidates, answer = decided[e.id]
        if answer is None:
            results[e.id] = helpers.no_candidate_resolution(e.fields["asset_id"])
        else:
            results[e.id] = helpers.match_record(e.fields["asset_id"], candidates, answer, gate)
    return results


def _wrong(split):
    labels = load_labels(RECIPE)
    return {i: r for i, r in _results(split).items() if r.label != labels[i]}


def test_the_pool_holds_sixteen_canonical_records():
    assert len(helpers.CMDB_RECORDS) == 16
    markdown = _markdown()
    assert "a pool of sixteen canonical CMDB records" in markdown
    assert "ranks the sixteen canonical records" in markdown


def test_the_sibling_families():
    """Three records differ only by major version; two differ only by edition."""
    by_version = Counter(
        (r["vendor"], r["product"], r["edition"]) for r in helpers.CMDB_RECORDS.values()
    )
    by_edition = Counter(
        (r["vendor"], r["product"], r["major_version"]) for r in helpers.CMDB_RECORDS.values()
    )
    assert max(by_version.values()) == 3
    assert max(by_edition.values()) == 2
    assert "three major-version siblings, two edition-only siblings" in _markdown()


def test_there_are_two_baselines():
    baselines = [name for name in dir(helpers) if name.startswith("baseline_")]
    assert len(baselines) == 2
    markdown = _markdown()
    assert "against two trivial, Jev-free baselines it must clearly beat" in markdown
    assert "against two trivial, Jev-free baselines, then reports" in markdown
    assert "### Two baselines the rule must beat" in markdown
    assert "two trivial Jev-free baselines" in _readme()


def test_retrieval_keeps_records_above_zero_overlap():
    assert helpers._CANDIDATE_FLOOR == 0.0
    assert "keeps every record above zero overlap" in _markdown()


def test_each_candidate_description_carries_all_four_fields():
    for record in helpers.CMDB_RECORDS.values():
        assert len(record) == 4
    assert "Each candidate's own description carries all four" in _markdown()


def test_the_option_counts_of_the_shown_answers():
    decided = _decided()
    assert len(decided["d01-lookalike"][1].probabilities) == 3
    assert len(decided["d03-decoy-many"][1].probabilities) == 6
    markdown = _markdown()
    assert "with three options on offer" in markdown
    assert "at a confidence of 0.47 over six options" in markdown


def test_the_ledgerstack_family_has_three_records():
    family = [r for r in helpers.CMDB_RECORDS.values() if r["product"] == "LedgerStack Server"]
    assert len(family) == 3
    assert "all three Northcastle LedgerStack Server records" in _markdown()


def test_the_gate_is_applied_to_three_of_the_four_shown_assets_plus_one():
    cells = _notebook()["cells"]
    start = next(
        i for i, c in enumerate(cells) if "".join(c["source"]).startswith("## One answer up close")
    )
    end = next(
        i for i, c in enumerate(cells) if "".join(c["source"]).startswith("## Python's part")
    )
    shown = [c for c in cells[start:end] if c["cell_type"] == "code"]
    assert len(shown) == 4
    gate_lines = [
        line
        for output in cells[end + 1].get("outputs", [])
        for line in "".join(output.get("text", "")).splitlines()
        if " -> " in line
    ]
    assert len(gate_lines) == 4
    assert "Applying that frozen gate to three of the four assets shown above" in _markdown()


def test_validation_real_candidate_confidences_fall_into_two_bands():
    confidences = sorted(conf for _, conf in _real_candidate_pool())
    low = [c for c in confidences if c < 0.11]
    high = [c for c in confidences if c >= 0.74]
    assert low and high
    assert len(low) + len(high) == len(confidences)
    bands = [band for band in (low, high) if band]
    assert len(bands) == 2
    assert "confidences fall into two bands" in _markdown()


def test_the_test_split_errors():
    """Three of the twenty test assets are wrong, each in a different way; two further test
    assets are right but held back for review."""
    labels = load_labels(RECIPE)
    results = _results("test")
    wrong = _wrong("test")
    assert len(results) == 20
    assert len(wrong) == 3
    assert len({r.outcome for r in wrong.values()}) == 3
    held_back = [
        i for i, r in results.items() if r.outcome == helpers.REVIEW and r.label == labels[i]
    ]
    assert len(held_back) == 2
    markdown = _markdown()
    assert "Three of `test`'s twenty assets are wrong, in three different ways" in markdown
    assert "Two further assets are correct but held back" in markdown
    assert "three of them wrong in `test` and one in `validation`" in markdown


def test_four_stored_answers_are_wrong_in_four_different_ways():
    labels = load_labels(RECIPE)
    wrong = {**_wrong("validation"), **_wrong("test")}
    assert len(wrong) == 4
    assert len(_wrong("validation")) == 1
    ways = {(r.outcome, labels[i] == helpers.NO_MATCH) for i, r in wrong.items()}
    assert len(ways) == 4
    readme = _readme()
    assert "four wrong on purpose and in four different ways" in readme
    assert "and three in `test`" in readme


def test_accepted_and_correct_builds_two_arguments():
    assert len(helpers.accepted_and_correct([], {})) == 2
    assert "builds its two arguments" in _markdown()


def test_the_side_effects_go_to_three_containers():
    params = list(inspect.signature(helpers.record_resolution).parameters)
    containers = [p for p in params if p in ("actions", "backlog", "queue")]
    assert len(containers) == 3
    assert "are three `jev_cookbook.simulation` containers" in _markdown()
