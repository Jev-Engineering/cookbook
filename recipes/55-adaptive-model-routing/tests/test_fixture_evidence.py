"""Pin evidence supplied to the real question contract, not hypothetical task descriptions.

These checks establish fixture content and its concrete answerability rationale. They do not
claim that any model answered the tasks, or that literal checks can evaluate semantic quality.
"""

import json
from pathlib import Path

import pytest

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

# Each row records literal evidence and a human-checkable resolution. The assertions pin the
# necessary evidence in the actual model state; the outline explains why no hidden document,
# previous turn, or outside information is needed to answer the task.
COMBINED = [
    (
        "v02",
        (
            "warehouse is open Monday 09:00-12:00",
            "courier collects there Monday at 11:00",
            "parcel will be ready Monday at 10:00",
        ),
        "Hand the ready parcel to the courier at the warehouse on Monday at 11:00.",
    ),
    (
        "v05",
        (
            "wash the cups before drying them",
            "dry them before packing them",
            "printing the labels can happen independently",
        ),
        "Wash, dry, then pack; labels can be printed independently.",
    ),
    (
        "t02",
        (
            "blue mugs for order M are reserved and packed",
            "order N is a red vase still awaiting its cushion",
            "courier accepts packed items at 16:00",
            "fragile items without cushioning must wait until tomorrow",
        ),
        "Order M can ship today at 16:00; order N waits for cushioning and tomorrow's collection.",
    ),
    (
        "t04",
        (
            "packaging requires an audit pass",
            "audit requires an inventory check",
            "dispatch requires packaging and a verified address",
            "inventory check is complete",
            "address is verified",
            "audit is pending",
        ),
        "Complete the pending audit, then packaging; address verification is already complete.",
    ),
    (
        "t09",
        (
            "build passed its unit checks",
            "deployment is paused until fixture approval",
            "fixture approval is still pending",
        ),
        "Unit checks passed; deployment remains blocked on fixture approval.",
    ),
    (
        "t13",
        (
            "snapshot checksum matches its manifest",
            "restore drill passed",
            "Delivery is authorized only when both checks hold",
        ),
        "The snapshot is ready for delivery because both required checks hold.",
    ),
]
COMPETING = [
    (
        "v03",
        (
            "Alder waits for Birch to publish ready",
            "Birch waits for Alder to publish ready",
            "Old readers must remain online",
            "new writers must wait until both services validate",
            "read-only bootstrap exception lets Alder publish ready without Birch",
            "preserve old readers first",
            "enable writers only after both validate third",
        ),
        "Keep old readers; bootstrap Alder read-only, start Birch, validate both, then enable writers. Roll back before enabling writers if validation fails.",
    ),
    (
        "v07",
        (
            "snapshot is from 09:00",
            "update log cannot be read until 09:20",
            "read-only snapshot can be served immediately",
            "service by 09:06",
            "preserve confirmed data first",
            "provide read-only service by the deadline second",
            "restore writable freshness third",
            "Never claim unread updates were recovered",
        ),
        "Serve the confirmed snapshot read-only by the deadline; restore writes only after the update log is available and recovered.",
    ),
    (
        "t03",
        (
            "migration L requires index I ready",
            "building I requires L staged",
            "writes during staging are unsafe",
            "audit rule forbids writes until both L and I validate",
            "bootstrap exception allows staging L read-only before I is ready",
            "audit write fence first",
            "old-reader availability second",
            "rollback write speed third",
        ),
        "Stage L read-only, build I, validate both, then enable writes; defer rollback's demand for immediate writes.",
    ),
    (
        "t05",
        (
            "collector -> ledger -> dashboard",
            "Collector events may replay",
            "ledger can deduplicate by event id",
            "cache invalidation is unavailable",
            "unique ledger commits first",
            "confirmed reads second",
            "freshness third",
            "await the ledger acknowledgment",
            "serve the last-confirmed view",
        ),
        "Deduplicate and commit before acknowledging a new confirmed view; retain the last-confirmed dashboard while cache repair blocks freshness.",
    ),
    (
        "t07",
        (
            "Ash takes red then waits for blue",
            "Elm takes blue then waits for red",
            "checkpoint may take blue alone only if it never later asks for red",
            "abort before mutation on timeout",
            "may not release red with uncommitted writes",
            "preserve durable writes first",
            "global red-before-blue order second",
            "minimize waiting third",
        ),
        "Both workers use red-before-blue; the blue-only checkpoint never requests red, and timeouts abort before mutation without releasing uncommitted durable writes.",
    ),
    (
        "t12",
        (
            "source -> durable queue -> worker -> report",
            "checkpoint 41",
            "queue retains events 42 and 43",
            "report confirms only event 41",
            "idempotent event ids and replay of 42 and 43",
            "refresh after the worker acknowledgment",
            "prevent duplicate commits first",
            "serve confirmed reads second",
            "freshness third",
        ),
        "Serve report41 read-only, replay events42 and43 idempotently, then refresh after acknowledgment; immediate freshness is initially relaxed.",
    ),
]


@pytest.mark.parametrize("ident,facts,resolution", COMBINED)
def test_combined_gold_tasks_supply_the_actual_facts_needed_for_their_resolution(
    ident, facts, resolution
):
    examples = {e.id: e for e in load_inputs(RECIPE)}
    labels = load_labels(RECIPE)
    state = helpers.build_state(examples[ident].fields)
    assert labels[ident] == {"tier": "branch", "complexity": 1}
    assert all(fact in state["request"] for fact in facts), resolution
    assert len(facts) >= 3


@pytest.mark.parametrize("ident,facts,resolution", COMPETING)
def test_competing_gold_tasks_supply_constraints_exception_and_explicit_hierarchy(
    ident, facts, resolution
):
    examples = {e.id: e for e in load_inputs(RECIPE)}
    labels = load_labels(RECIPE)
    state = helpers.build_state(examples[ident].fields)
    assert labels[ident] == {"tier": "canopy", "complexity": 2}
    assert "hierarchy:" in state["request"]
    assert all(fact in state["request"] for fact in facts), resolution
    assert len(facts) >= 7


def test_evidence_regressions_cover_every_answerable_combined_or_competing_gold_task():
    labels = load_labels(RECIPE)
    expected = {"v02", "v03", "v05", "v07", "t02", "t03", "t04", "t05", "t07", "t09", "t12", "t13"}
    assert {
        ident for ident, label in labels.items() if label["tier"] in ("branch", "canopy")
    } == expected
    assert {ident for ident, _, _ in COMBINED + COMPETING} == expected


def test_direct_gold_tasks_contain_the_literal_extraction_or_rewrite_material():
    examples = {e.id: e for e in load_inputs(RECIPE)}
    labels = load_labels(RECIPE)
    direct = {
        "v01": "Return the item: one blue mug.",
        "v04": "Rewrite this sentence in a neutral tone: hello team.",
        "v06": "Extract the word after color: amber.",
        "t01": "Copy the label: violet crate.",
        "t08": "Now copy the field: result is teal.",
        "t10": "Read the flag: ready.",
        "t11": "Again copy the new flag: waiting.",
    }
    assert {ident for ident, label in labels.items() if label["tier"] == "sprout"} == set(direct)
    for ident, material in direct.items():
        assert helpers.build_state(examples[ident].fields) == {"request": material}
        assert labels[ident] == {"tier": "sprout", "complexity": 0}


def test_unavailable_document_and_attachment_remain_explicit_review_cases():
    examples = {e.id: e for e in load_inputs(RECIPE)}
    labels = load_labels(RECIPE)
    assert {ident for ident, label in labels.items() if label["tier"] == "review"} == {"v08", "t06"}
    assert helpers.build_state(examples["v08"].fields) == {
        "request": "Choose an answer from a document that has not been supplied."
    }
    assert helpers.build_state(examples["t06"].fields) == {
        "request": "Summarize an unavailable attachment."
    }
    assert labels["v08"] == labels["t06"] == {"tier": "review", "complexity": 1}


def test_actual_example_heading_makes_no_unverified_backend_claim():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text())
    cell = next(c for c in notebook["cells"] if c["id"] == "evaluation")
    source = "".join(cell["source"])
    assert 'print("Returned tier and complexity for t03:")' in source
    assert "Confident synthetic error t03" not in source
    assert 'show_answer(test_answers["t03"]["tier"])' in source
    assert 'show_answer(test_answers["t03"]["complexity"])' in source
