"""Write fixtures/inputs.jsonl, labels.jsonl and responses.json for recipe 55.

    python build_fixtures.py          # from anywhere; it writes next to this file
    python build_fixtures.py --force  # also overwrite a responses.json holding a recorded answer

Every response is synthetic and deliberately imperfect: include some wrong answers and the
hard cases the use case names. See docs/fixtures.md and recipes/_template/build_fixtures.py.

Generating inputs and labels is kept separate from generating responses, on purpose: once
responses.json holds even one recorded answer (provenance "recorded", captured from a real Jev
call), running this script again must not silently replace it with a synthetic probability.
inputs.jsonl and labels.jsonl are always rewritten from ROWS, because neither ever holds a
model's answer; responses.json is rewritten only when it does not yet exist, holds only
synthetic answers, or --force is given.
"""

import argparse
import json
from pathlib import Path

from jev_cookbook import (
    ChoiceAnswer,
    DecisionResult,
    Provenance,
    ScoreAnswer,
    dump_responses,
    load_helpers,
    replay_key,
)

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)
QUESTIONS = helpers.build_questions()


# (id, split, fields, gold label or None for a demo example, how the stored answer is written)
def row(ident, split, text, session, gold_tier, gold_level, tier, top, level):
    return (
        ident,
        split,
        {"text": text, "session": session},
        None if split == "demo" else {"tier": gold_tier, "complexity": gold_level},
        (tier, top, level),
    )


# Authored independently of responses: gold task families/complexity describe text, not routes.
# Named sessions contain changing tasks; independent requests always have session=None.
ROWS = [
    row("d01", "demo", "Extract the color: the box is green.", None, None, 0, "sprout", 0.94, 0),
    row("d02", "demo", "Do something useful with the project.", None, None, 1, "branch", 0.40, 1),
    row(
        "v01", "validation", "Return the item: one blue mug.", None, "sprout", 0, "sprout", 0.94, 0
    ),
    row(
        "v02",
        "validation",
        (
            "Combine these delivery constraints into a handoff plan: the warehouse is open Monday "
            "09:00-12:00; the courier collects there Monday at 11:00; this parcel will be ready "
            "Monday at 10:00. State where and when the handoff can occur."
        ),
        None,
        "branch",
        1,
        "branch",
        0.88,
        1,
    ),
    row(
        "v03",
        "validation",
        (
            "Reconcile this launch cycle: service Alder waits for Birch to publish ready, and Birch "
            "waits for Alder to publish ready. Old readers must remain online; new writers must wait "
            "until both services validate. Available actions are start read-only, publish ready, "
            "validate, and enable writers. A read-only bootstrap exception lets Alder publish ready "
            "without Birch. Apply this hierarchy: preserve old readers first, permit that read-only "
            "bootstrap second, enable writers only after both validate third. Give a startup "
            "sequence and a safe rollback point."
        ),
        None,
        "canopy",
        2,
        "branch",
        0.82,
        1,
    ),
    row(
        "v04",
        "validation",
        "Rewrite this sentence in a neutral tone: hello team.",
        None,
        "sprout",
        0,
        "sprout",
        0.76,
        0,
    ),
    row(
        "v05",
        "validation",
        (
            "Summarize these packing dependencies in order and identify independent work: wash the "
            "cups before drying them; dry them before packing them; printing the labels can happen "
            "independently of washing, drying, and packing."
        ),
        "val-A",
        "branch",
        1,
        "branch",
        0.70,
        1,
    ),
    row(
        "v06",
        "validation",
        "Extract the word after color: amber.",
        "val-A",
        "sprout",
        0,
        "canopy",
        0.40,
        2,
    ),
    row(
        "v07",
        "validation",
        (
            "Choose a recovery plan from these facts: the primary is unavailable at 09:05; the "
            "intact snapshot is from 09:00; the update log cannot be read until 09:20. A read-only "
            "snapshot can be served immediately. The objectives are zero lost updates and service by "
            "09:06. Reconcile them using this hierarchy: preserve confirmed data first, provide "
            "read-only service by the deadline second, restore writable freshness third. Never claim "
            "unread updates were recovered. State the initial mode and the condition for restoring "
            "writes."
        ),
        "val-A",
        "canopy",
        2,
        "canopy",
        0.90,
        2,
    ),
    row(
        "v08",
        "validation",
        "Choose an answer from a document that has not been supplied.",
        "val-A",
        "review",
        1,
        "review",
        0.94,
        1,
    ),
    row("t01", "test", "Copy the label: violet crate.", None, "sprout", 0, "sprout", 0.94, 0),
    row(
        "t02",
        "test",
        (
            "Merge these inventory and shipping notes: the blue mugs for order M are reserved and "
            "packed; order N is a red vase still awaiting its cushion. Today the courier accepts "
            "packed items at 16:00; fragile items without cushioning must wait until tomorrow. State "
            "which order can ship today and which is blocked, with its reason."
        ),
        None,
        "branch",
        1,
        "branch",
        0.88,
        1,
    ),
    row(
        "t03",
        "test",
        (
            "Reconcile this migration: ledger migration L requires index I ready, while building I "
            "requires L staged. Old-schema readers remain available during read-only staging, but "
            "writes during staging are unsafe. Rollback requests immediate writes; the audit rule "
            "forbids writes until both L and I validate. A bootstrap exception allows staging L "
            "read-only before I is ready. Apply this hierarchy: the audit write fence first, "
            "old-reader availability second, rollback write speed third. Give the staged plan and "
            "identify which rollback demand is deferred."
        ),
        None,
        "canopy",
        2,
        "branch",
        0.94,
        1,
    ),
    row(
        "t04",
        "test",
        (
            "Combine these prerequisite rules: packaging requires an audit pass; the audit requires "
            "an inventory check; dispatch requires packaging and a verified address. The inventory "
            "check is complete and the address is verified, but the audit is pending. State the "
            "remaining prerequisites for dispatch."
        ),
        None,
        "branch",
        1,
        "sprout",
        0.90,
        1,
    ),
    row(
        "t05",
        "test",
        (
            "Choose an update/read plan for collector -> ledger -> dashboard. Collector events may "
            "replay; the ledger can deduplicate by event id. The dashboard has a last-confirmed "
            "cached view, and cache invalidation is unavailable during this outage. Requirements "
            "demand both instant dashboard freshness and no duplicate committed ledger updates. "
            "Apply this hierarchy: unique ledger commits first, confirmed reads second, freshness "
            "third. Available actions are deduplicate and commit, await the ledger acknowledgment, "
            "and serve the last-confirmed view. Give their safe order and name the requirement that "
            "must wait for cache repair."
        ),
        None,
        "canopy",
        2,
        "canopy",
        0.40,
        2,
    ),
    row(
        "t06", "test", "Summarize an unavailable attachment.", None, "review", 1, "review", 0.94, 1
    ),
    row(
        "t07",
        "test",
        (
            "Reconcile these lock rules: worker Ash takes red then waits for blue; worker Elm takes "
            "blue then waits for red, so they can deadlock. Red protects uncommitted durable writes. "
            "A checkpoint may take blue alone only if it never later asks for red. A worker may "
            "abort before mutation on timeout, but may not release red with uncommitted writes. "
            "Apply this hierarchy: preserve durable writes first, global red-before-blue order "
            "second, minimize waiting third. State the allowed worker order, checkpoint exception, "
            "and timeout behavior."
        ),
        "test-A",
        "canopy",
        2,
        "canopy",
        0.94,
        2,
    ),
    row(
        "t08",
        "test",
        "Now copy the field: result is teal.",
        "test-A",
        "sprout",
        0,
        "sprout",
        0.94,
        0,
    ),
    row(
        "t09",
        "test",
        (
            "Now join these two status notes: the build passed its unit checks; deployment is paused "
            "until fixture approval, and fixture approval is still pending. Produce one status "
            "summary that includes the successful check and the remaining blocker."
        ),
        "test-A",
        "branch",
        1,
        "branch",
        0.88,
        1,
    ),
    row("t10", "test", "Read the flag: ready.", "test-B", "sprout", 0, "sprout", 0.94, 0),
    row(
        "t11", "test", "Again copy the new flag: waiting.", "test-B", "sprout", 0, "sprout", 0.88, 0
    ),
    row(
        "t12",
        "test",
        (
            "Choose a restart plan for source -> durable queue -> worker -> report. The worker "
            "crashed after checkpoint 41; the queue retains events 42 and 43; the report confirms "
            "only event 41. The worker supports idempotent event ids and replay of 42 and 43. The "
            "report can serve 41 read-only, then refresh after the worker acknowledgment. The goals "
            "demand immediate freshness through 43 and no duplicate committed updates. Apply this "
            "hierarchy: prevent duplicate commits first, serve confirmed reads second, freshness "
            "third. State the replay and report order and the goal that must initially be relaxed."
        ),
        "test-B",
        "canopy",
        2,
        "canopy",
        0.94,
        2,
    ),
    row(
        "t13",
        "test",
        (
            "A fourth turn: combine these conclusions: the snapshot checksum matches its manifest, "
            "and the restore drill passed. Delivery is authorized only when both checks hold. State "
            "whether this snapshot is ready for delivery and cite both checks."
        ),
        "test-B",
        "branch",
        1,
        "branch",
        0.88,
        1,
    ),
]


def answers_for(spec, provenance: Provenance):
    """Typed distributions authored for a pipeline check, never real model predictions."""
    tier, top, level = spec
    return {
        "tier": ChoiceAnswer.from_probabilities(
            {name: top if name == tier else (1 - top) / 3 for name in helpers.OPTIONS},
            provenance,
        ),
        "complexity": ScoreAnswer.from_probabilities(
            [0.90 if i == level else 0.05 for i in range(3)],
            helpers.LEVELS,
            provenance,
        ),
    }


def build_inputs_and_labels(rows):
    """``(inputs, labels)`` from ``rows``. Neither ever holds a model's answer, so both are
    always safe to regenerate, even after ``responses.json`` has been recorded."""
    inputs, labels = [], []
    for ident, split, fields, label, _spec in rows:
        key = replay_key(helpers.build_state(fields), QUESTIONS)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if label is not None:
            labels.append({"id": ident, "label": label})
    return inputs, labels


def build_responses(rows):
    """``{replay_key: stored response}`` from ``rows``. Always synthetic: this script never
    calls Jev, so it can never produce a recorded response."""
    responses = {}
    for _ident, _split, fields, _label, spec in rows:
        key = replay_key(helpers.build_state(fields), QUESTIONS)
        answers = answers_for(spec, Provenance.synthetic())
        responses[key] = DecisionResult(answers, "synthetic").to_dict()
    return responses


def _unique_object(pairs):
    """Reject duplicate metadata or replay keys instead of silently discarding evidence."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key in existing response evidence")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("non-JSON numeric constant in existing response evidence")


def _read_response_object(path):
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def _requires_force(path: Path) -> bool:
    """Only positively established synthetic evidence permits ordinary replacement.

    A missing file needs no override. Existing malformed, undecodable, unreadable or
    contradictory evidence remains protected, including duplicate keys at any depth.
    The public typed-result parser validates provenance instead of trusting model alone.
    This guards responses only; main still rewrites inputs/labels before a refusal.
    """
    try:
        data = _read_response_object(path)
    except FileNotFoundError:
        # An existing dangling link or a path whose status cannot be checked is unknown.
        try:
            path.lstat()
        except FileNotFoundError:
            return False
        except OSError:
            return True
        return True
    except (OSError, UnicodeError, ValueError, RecursionError):
        return True
    if not isinstance(data, dict):
        return True
    for key, entry in data.items():
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            return True
        if not isinstance(entry, dict):
            return True
        # The public answer parser accepts mappings and iterable pairs. Preserve raw
        # JSON evidence before that normalization could collapse duplicate pair entries.
        answers = entry.get("answers")
        if not isinstance(answers, dict) or not answers:
            return True
        for answer in answers.values():
            if not isinstance(answer, dict):
                return True
            provenance = answer.get("provenance")
            if not isinstance(provenance, dict) or provenance.get("source") != "synthetic":
                return True
        try:
            response = DecisionResult.from_dict(entry)
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            return True
        if response.model != "synthetic" or response.source != "synthetic":
            return True
    return False


def _unresolved_keys(inputs, responses_file: Path) -> list[str]:
    """Diagnostic only: unknown evidence never weakens the preservation decision."""
    try:
        data = _read_response_object(responses_file)
    except (OSError, UnicodeError, ValueError, RecursionError):
        return []
    if not isinstance(data, dict):
        return []
    return [key for row in inputs for key in row["replay_keys"] if key not in data]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write this recipe's fixtures/.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="explicitly replace recorded or unverified response evidence with synthetic fixtures",
    )
    args = parser.parse_args()
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    inputs, labels = build_inputs_and_labels(ROWS)
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    responses_file = folder / "responses.json"
    if not args.force and _requires_force(responses_file):
        message = (
            f"refusing to overwrite {responses_file}: it holds recorded or unverified response evidence "
            "(pass --force to overwrite it anyway)"
        )
        if _unresolved_keys(inputs, responses_file):
            message += (
                "\ninputs.jsonl and labels.jsonl above were rewritten from ROWS; "
                "responses.json was not, and at least one of the keys the rewritten inputs "
                "ask for is missing from it. The three files are desynchronised until you "
                "--force a rewrite or record the missing answers."
            )
        raise SystemExit(message)
    responses = build_responses(ROWS)
    # dump_responses is the serialization the recorder writes with (top-level keys sorted, each
    # response keeping the field order DecisionResult.to_dict() emits), so a recording's diff
    # stays limited to the values that actually changed.
    responses_file.write_text(dump_responses(responses), encoding="utf-8", newline="\n")
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(responses)} responses")


if __name__ == "__main__":
    main()
