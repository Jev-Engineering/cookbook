"""Opt-in recording into a separate replayable copy of this recipe; never run by the notebook.

    JEV_COOKBOOK_LIVE=1 TYPESAFE_API_KEY=... python capture.py --output /some/new/folder

Nothing here runs unless ``JEV_COOKBOOK_LIVE=1`` is set, and every request spends live budget.
Only the ``main`` lane is ever recorded. The recipe folder is copied to ``--output`` (a new
directory outside this recipe) without its synthetic ``responses.json``, and the recordings go
into the copy, so the committed fixtures are never touched. The ``saved`` lane's
``responses-saved.json`` is copied byte for byte and is never written, re-recorded or used to
answer a request. Retries are off and the cap comes from the live lane's ``at_most`` in
``request_budget.json``.

The staged arm's second request depends on its first answer, so recording takes two passes:
the first records every task's full, retrieved and staged first requests, and the second reads
the recorded staged answers and records the one section request each of them names. A recorded
answer can name another section than the saved one, or the summary, so a task can take a longer
or shorter path than the saved lane does. No request is added for that. The second pass sends
only what the recorded first answers name, and it is refused before any request if the total
would pass the cap.

The copy's ``fixtures/inputs.jsonl`` is then rewritten. When every task took the same path as
the saved lane, ``replay_keys`` holds the recorded keys and nothing else changes. When any task
took another path, every row of the copy declares ``replay_lanes`` (the format requires all
rows or none), listing the recorded keys for ``responses.json`` and the original keys for
``responses-saved.json``, each in request order, with ``replay_keys`` the union of the two. The
copy's ``request_budget.json`` then declares the recorded request count for the main lane and
its README paragraph is rendered again from it, while the saved lane keeps its own declaration.
``capture-ledger.json`` beside the copy's inputs holds the recorder's per-call ledger (tokens
and latency). Re-execute the copied notebook offline to read the recorded answers.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from jev_cookbook import DecisionResult, LiveBackend, load_helpers, record, replay_key
from jev_cookbook.accounting import NOTE_BEGIN, NOTE_END, load_budget, render_recipe_note
from jev_cookbook.fixtures import load_inputs

HERE = Path(__file__).resolve().parent
MAIN_LANE, SAVED_LANE = "main", "saved"
MAIN_FILE, SAVED_FILE = "responses.json", "responses-saved.json"


def _triple(request):
    return (request.state, request.questions, request.assets)


def _key(request):
    return replay_key(request.state, request.questions, assets=request.assets)


def saved_keys(example) -> list[str]:
    """The keys the saved lane lists for ``example``, in request order.

    It is the example's own saved lane when the inputs already declare lanes, and otherwise
    the shared ``replay_keys``, which the committed saved snapshot holds in full.
    """
    lanes = dict(example.replay_lanes)
    return list(lanes.get(SAVED_FILE, example.replay_keys))


def ordered_union(*lists) -> list[str]:
    """Every key of ``lists`` once, in the order first seen."""
    seen, union = set(), []
    for keys in lists:
        for key in keys:
            if key not in seen:
                seen.add(key)
                union.append(key)
    return union


def lane_rows(rows, main, saved):
    """The copy's input rows, and the ids whose recorded path differs from the saved one.

    ``main`` and ``saved`` map each task id to its ordered keys, the recorded path and the
    preserved saved path. When they agree for every task the rows get the recorded keys as
    ``replay_keys`` and no lanes, the shape the recipe already has. When any task differs,
    every row declares both lanes, main first, and ``replay_keys`` is the union of the two
    lists, so the task's identity and labels stay the same.
    """
    diverged = sorted(ident for ident in main if list(main[ident]) != list(saved[ident]))
    out = []
    for row in rows:
        row = dict(row)
        ident = row["id"]
        if diverged:
            row["replay_keys"] = ordered_union(main[ident], saved[ident])
            row["replay_lanes"] = [
                {"responses": MAIN_FILE, "keys": list(main[ident])},
                {"responses": SAVED_FILE, "keys": list(saved[ident])},
            ]
        else:
            row["replay_keys"] = list(main[ident])
            row.pop("replay_lanes", None)
        out.append(row)
    return out, diverged


def check_lanes_declared(budget):
    """The live lane's declaration, after checking both lanes are declared as this recorder needs.

    The ``main`` lane must be live-capable on ``fixtures/responses.json`` and the ``saved`` lane
    replay-only on ``fixtures/responses-saved.json``, so a recording can never be pointed at
    the saved snapshot.
    """
    declared = {backend.label: backend for backend in budget.backends}
    main, saved = declared.get(MAIN_LANE), declared.get(SAVED_LANE)
    if main is None or main.replay_only or main.fixtures != f"fixtures/{MAIN_FILE}":
        raise SystemExit("request_budget.json must declare a live main lane on responses.json")
    if saved is None or not saved.replay_only or saved.fixtures != f"fixtures/{SAVED_FILE}":
        raise SystemExit(
            "request_budget.json must declare a replay-only saved lane on responses-saved.json"
        )
    return main


def adjust_budget(output: Path, total: int) -> bool:
    """Declare ``total`` requests for the copy's main lane, and say whether that changed anything.

    The recorded paths can take more or fewer requests than the committed run, so the copy's
    declaration follows what was recorded, and each request still carries one image. The bound
    ``at_most`` and the saved lane are left alone, and a total above the bound is refused.
    """
    path = output / "request_budget.json"
    data = json.loads(path.read_text("utf-8"))
    main = data["backends"][MAIN_LANE]
    if main["requests"] == total:
        return False
    if total > main.get("at_most", main["requests"]):
        raise SystemExit(f"{total} recorded requests are above the declared bound in the copy")
    main["requests"] = total
    if "profile" in main:
        main["profile"] = {name: total for name in main["profile"]}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    return True


def refresh_note(output: Path) -> None:
    """Render the copy's README budget paragraph again from the copy's own declaration."""
    readme = output / "README.md"
    text = readme.read_text("utf-8")
    if NOTE_BEGIN not in text or NOTE_END not in text:
        return
    start, end = text.index(NOTE_BEGIN), text.index(NOTE_END) + len(NOTE_END)
    note = render_recipe_note(output).rstrip("\n")
    readme.write_text(text[:start] + note + text[end:], encoding="utf-8", newline="\n")


def check_output(output: Path) -> Path:
    """The resolved output folder, refused when it is in or above this recipe or already exists."""
    output = output.resolve()
    if output == HERE or HERE in output.parents or output in HERE.parents:
        raise SystemExit("choose a new output directory outside this recipe")
    if output.exists():
        raise SystemExit("recording output must be new; existing evidence is never overwritten")
    return output


def run_capture(output, backend, helpers, examples, *, cap, record_fn=None):
    """Record the main lane into the new folder ``output`` and rewrite the copy's inputs.

    ``backend`` is the live backend, and ``record_fn`` (``jev_cookbook.record`` unless given)
    takes the same arguments, so offline doubles can stand in for both. The saved snapshot is
    checked before anything is sent and compared with its copy before and after recording.
    Returns the recorded request total, the ids whose recorded path differs from the saved
    one, and whether the copy's declaration had to change.
    """
    record_fn = record if record_fn is None else record_fn
    check_lanes_declared(load_budget(HERE))
    source = HERE / "fixtures" / SAVED_FILE
    if not source.is_file():
        raise SystemExit(f"{SAVED_FILE} is missing, so the saved inventory cannot be preserved")
    saved = {e.id: saved_keys(e) for e in examples}
    missing = {key for keys in saved.values() for key in keys} - set(
        json.loads(source.read_text("utf-8"))
    )
    if missing:
        raise SystemExit(f"{SAVED_FILE} lacks {len(missing)} key(s) that its inputs list")
    planned = 3 * len(examples)
    if planned > cap:
        raise SystemExit(
            f"the first pass needs {planned} requests and the cap is {cap}, so nothing was sent"
        )
    shutil.copytree(
        HERE,
        output,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", MAIN_FILE),
    )
    copied = output / "fixtures" / SAVED_FILE
    if copied.read_bytes() != source.read_bytes():
        raise SystemExit(f"the copy of {SAVED_FILE} differs from the original, so nothing was sent")
    responses = output / "fixtures" / MAIN_FILE
    ledger = output / "capture-ledger.json"

    first = {
        e.id: [
            helpers.full_request(e.fields),
            helpers.retrieved_request(e.fields),
            helpers.staged_first_request(e.fields),
        ]
        for e in examples
    }
    record_fn(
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
    if planned + len(second) > cap:
        raise SystemExit(
            f"the recorded first answers name {len(second)} follow-ups, which would take the "
            f"total to {planned + len(second)} requests against a cap of {cap}, so no "
            "follow-up was sent"
        )
    record_fn(backend, [_triple(r) for r in second.values()], responses, ledger_path=ledger)

    recorded = {
        e.id: [_key(r) for r in first[e.id]] + ([_key(second[e.id])] if e.id in second else [])
        for e in examples
    }
    inputs = output / "fixtures" / "inputs.jsonl"
    rows = [json.loads(line) for line in inputs.read_text("utf-8").splitlines() if line]
    rows, diverged = lane_rows(rows, recorded, saved)
    inputs.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )
    total = sum(len(keys) for keys in recorded.values())
    changed = adjust_budget(output, total)
    if changed:
        refresh_note(output)
    if copied.read_bytes() != source.read_bytes():
        raise SystemExit(f"{SAVED_FILE} in the copy changed during recording")
    return {"requests": total, "diverged": diverged, "budget_changed": changed}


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
    cap = load_budget(HERE).cap
    backend = LiveBackend(
        helpers.MODEL,
        images=True,
        long_context=True,
        max_requests=cap,
        max_retries=0,
    )
    summary = run_capture(output, backend, helpers, examples, cap=cap)
    print(f"Recorded {backend.requests_made} requests into {output}.")
    if summary["diverged"]:
        print(
            f"The recorded path differs from the saved one for {', '.join(summary['diverged'])}. "
            "Every input row of the copy now declares replay_lanes, and the saved lane keeps "
            "its original keys and answers."
        )
    if summary["budget_changed"]:
        print(
            f"The copy's request_budget.json now declares {summary['requests']} requests for "
            "the main lane and its README paragraph was rendered again. The saved lane keeps "
            "its own declaration."
        )
    print("Re-execute the copied notebook offline; the ledger is capture-ledger.json there.")


if __name__ == "__main__":
    main()
