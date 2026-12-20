"""Quantities the notebook and README state about the generated reports and where the supporting
entry sits, each re-derived from the committed fixtures and helpers and pinned to the number the
prose states, with the prose checked to still state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _prose(text: str) -> str:
    return " ".join(text.split())


def cell_prose(cell_id: str) -> str:
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    return _prose("".join(next(c["source"] for c in cells if c["id"] == cell_id)))


def readme_prose() -> str:
    return _prose((RECIPE / "README.md").read_text(encoding="utf-8"))


def reports() -> dict:
    return {e.id: helpers.build_report(e.fields["report"]) for e in load_inputs(RECIPE)}


def entry_number(entry: str) -> int:
    return int(entry.removeprefix("E-"))


def test_reports_overshoot_their_targets_and_span_40002_to_160115_characters():
    """Targets run from 40,000 to 160,000 characters. The 25 reports as built run from 40,002
    (v10) to 160,115 (t03)."""
    inputs = load_inputs(RECIPE)
    built = reports()
    assert len(inputs) == 25
    targets = [e.fields["report"]["target_characters"] for e in inputs]
    assert (min(targets), max(targets)) == (40000, 160000)
    sizes = {name: len(report.text) for name, report in built.items()}
    assert (min(sizes.values()), max(sizes.values())) == (40002, 160115)
    assert min(sizes, key=sizes.get) == "v10" and max(sizes, key=sizes.get) == "t03"
    # A range stated as 40,000 to 160,000 would be wrong at both ends.
    assert (min(sizes.values()), max(sizes.values())) != (min(targets), max(targets))
    for text in (cell_prose("setup-md"), readme_prose()):
        assert "40,000" in text and "160,000" in text
        assert "40,002" in text and "160,115" in text


def test_t09_evidence_sits_at_entry_764_of_1697_not_halfway():
    """The fixture builder asks for 0.45. The supporting entry is E-0764 of 1,697, 45.02% by
    entry count, in a report of 160,079 characters, and the statement is E-1646."""
    report = reports()["t09"]
    assert (len(report.entries), len(report.text)) == (1697, 160079)
    assert report.evidence_entry == "E-0764" and report.statement["entry"] == "E-1646"
    share = entry_number(report.evidence_entry) / len(report.entries)
    assert round(100 * share, 2) == 45.02
    assert abs(share - 0.5) > 0.04
    fields = next(e.fields for e in load_inputs(RECIPE) if e.id == "t09")
    assert fields["report"]["evidence"]["at"] == 0.45
    for text in (cell_prose("test-md"), cell_prose("failure-md"), readme_prose()):
        assert "E-0764 of 1,697" in text
        assert "45%" in text
        assert "halfway" not in text
    assert "160,079 characters" in cell_prose("failure-md")


def test_t05_evidence_is_the_one_at_the_midpoint():
    """t05 asks for 0.5, which lands on E-0852 of 1,703. That is the report whose evidence is at
    the midpoint, so the prose cannot give the midpoint to t09."""
    report = reports()["t05"]
    assert len(report.entries) == 1703 and report.evidence_entry == "E-0852"
    share = entry_number(report.evidence_entry) / len(report.entries)
    assert abs(share - 0.5) < 0.001
    assert "E-0852 of 1,703" in cell_prose("test-md")
    assert "midpoint" in readme_prose()


def test_the_test_split_has_two_contradicted_and_three_report_only_cases():
    """The notebook names t03 and t04 as contradicted, and t05, t06 and t09 as report_only. Among
    the three, only t09 has a stored record_supports answer that misses its gold tag."""
    labels = load_labels(RECIPE)
    test_ids = [e.id for e in load_inputs(RECIPE) if e.split == "test"]
    by_outcome = {
        outcome: [i for i in test_ids if labels[i]["outcome"] == outcome]
        for outcome in helpers.OUTCOMES
    }
    assert by_outcome["contradicted"] == ["t03", "t04"]
    assert by_outcome["report_only"] == ["t05", "t06", "t09"]
    backend = get_backend(fixtures=responses_path(RECIPE), images=True, long_context=True)
    inputs = {e.id: e for e in load_inputs(RECIPE)}
    missed = []
    for ident in by_outcome["report_only"]:
        state, questions, assets = helpers.build_request(inputs[ident].fields, RECIPE)
        answer = backend.decide(state, questions, assets=assets).answers["record_supports"]
        if (answer.noul > 0.5) != labels[ident]["claims"]["record_supports"]:
            missed.append(ident)
    assert missed == ["t09"]
    test_md, failure_md = cell_prose("test-md"), cell_prose("failure-md")
    for ident in ("t03", "t04", "t05", "t06", "t09"):
        assert ident in test_md
    assert "report_only" in failure_md and "t09" in failure_md
