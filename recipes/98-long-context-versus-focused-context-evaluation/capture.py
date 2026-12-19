"""Opt-in recording into a separate replayable copy of this recipe; never run by the notebook.

    JEV_COOKBOOK_LIVE=1 TYPESAFE_API_KEY=... python capture.py --output /some/new/folder

Nothing here runs unless ``JEV_COOKBOOK_LIVE=1`` is set, and every request spends live budget.
The recipe folder is copied to ``--output`` (a new directory outside this recipe) without its
synthetic ``responses.json``; the recordings go into the copy, so the committed fixtures are
never touched. Retries are off and the cap comes from ``request_budget.json``'s ``at_most``.

The staged arm's second request depends on its first answer, so recording takes two passes:
the first records every task's full, retrieved and staged first requests; the second reads the
recorded staged answers and records the one section request each of them names. The copy's
``fixtures/inputs.jsonl`` is then rewritten with the replay keys the recorded path took, and
``capture-ledger.json`` beside it holds the recorder's per-call ledger (tokens and latency).
Re-execute the copied notebook offline to read the recorded answers.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from jev_cookbook import DecisionResult, LiveBackend, load_helpers, record, replay_key
from jev_cookbook.accounting import load_budget
from jev_cookbook.fixtures import load_inputs

HERE = Path(__file__).resolve().parent


def _triple(request):
    return (request.state, request.questions, request.assets)


def _key(request):
    return replay_key(request.state, request.questions, assets=request.assets)


def check_output(output: Path) -> Path:
    """The resolved output folder, refused when it is in or above this recipe or already exists."""
    output = output.resolve()
    if output == HERE or HERE in output.parents or output in HERE.parents:
        raise SystemExit("choose a new output directory outside this recipe")
    if output.exists():
        raise SystemExit("recording output must be new; existing evidence is never overwritten")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="a new directory outside this recipe"
    )
    args = parser.parse_args()
    if os.environ.get("JEV_COOKBOOK_LIVE") != "1":
        raise SystemExit("recording requires explicit JEV_COOKBOOK_LIVE=1")
    output = check_output(args.output)
    helpers = load_helpers(HERE)
    examples = load_inputs(HERE)
    backend = LiveBackend(
        helpers.MODEL,
        images=True,
        long_context=True,
        max_requests=load_budget(HERE).cap,
        max_retries=0,
    )
    shutil.copytree(
        HERE,
        output,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "responses.json"),
    )
    responses = output / "fixtures" / "responses.json"
    ledger = output / "capture-ledger.json"

    first = {
        e.id: [
            helpers.full_request(e.fields),
            helpers.retrieved_request(e.fields),
            helpers.staged_first_request(e.fields),
        ]
        for e in examples
    }
    record(
        backend,
        [_triple(r) for requests in first.values() for r in requests],
        responses,
        ledger_path=ledger,
    )

    stored = json.loads(responses.read_text("utf-8"))
    second = {}
    for e in examples:
        answer = DecisionResult.from_dict(stored[_key(first[e.id][2])]).answers["section"]
        if answer.choice != helpers.SUMMARY:
            second[e.id] = helpers.staged_second_request(e.fields, answer.choice)
    record(backend, [_triple(r) for r in second.values()], responses, ledger_path=ledger)

    inputs = output / "fixtures" / "inputs.jsonl"
    rows = [json.loads(line) for line in inputs.read_text("utf-8").splitlines() if line]
    for row in rows:
        keys = [_key(r) for r in first[row["id"]]]
        if row["id"] in second:
            keys.append(_key(second[row["id"]]))
        row["replay_keys"] = keys
    inputs.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"Recorded {backend.requests_made} requests into {output}.")
    print("Re-execute the copied notebook offline; the ledger is capture-ledger.json there.")


if __name__ == "__main__":
    main()
