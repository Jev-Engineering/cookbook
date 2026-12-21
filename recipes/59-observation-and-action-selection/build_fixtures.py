"""Write small synthetic public decision snapshots and independently seeded game units.

A scripted recipe has nothing to replay: every example has empty ``replay_keys`` and there is no
responses.json, because ``helpers.script`` answers (see docs/simulation.md and docs/fixtures.md,
"Replay and scripted recipes").
Gold labels live separately and neither script nor game controller reads them.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATION_SEEDS = (101, 102, 103, 104, 999)
TEST_SEEDS = (201, 202, 203, 204, 205, 206)
DEMO_SEED = 0


def decision(phase, text, *, clue=None):
    return {
        "kind": "decision",
        "visible": {"phase": phase, "scene": text, "clue": clue},
        "permitted": ["look", "listen"] if phase == "observation" else ["left", "right"],
    }


ROWS = [
    ("v01", "validation", decision("observation", "Paint readable; echoes muffled."), "look"),
    ("v02", "validation", decision("observation", "Paint faded; echoes clear."), "listen"),
    ("v03", "validation", decision("observation", "Paint readable under a lamp."), "look"),
    ("v04", "validation", decision("observation", "Paint faded beside clear echoes."), "listen"),
    ("v05", "validation", decision("observation", "Paint readable after rain."), "look"),
    ("v06", "validation", decision("action", "", clue="Route left."), "left"),
    ("v07", "validation", decision("action", "", clue="Route right."), "right"),
    ("v08", "validation", decision("action", "", clue="Route left. Clear paint."), "left"),
    ("v09", "validation", decision("action", "", clue="Route right. Clear echo."), "right"),
    ("v10", "validation", decision("action", "", clue="Avoid left; route right."), "right"),
    ("v11", "validation", decision("action", "", clue="Overlapping: left and right."), "review"),
    ("v12", "validation", decision("action", "", clue="Overlapping: right and left."), "review"),
    (
        "t01",
        "test",
        decision("observation", "Paint readable beside a river; echoes muffled."),
        "look",
    ),
    ("t02", "test", decision("observation", "Paint faded on the wall; echoes clear."), "listen"),
    ("t03", "test", decision("action", "", clue="Route right. Fresh marking."), "right"),
    ("t04", "test", decision("action", "", clue="Avoid right; route left."), "left"),
    (
        "t05",
        "test",
        decision("action", "", clue="Overlapping: left and right. Paint smeared."),
        "review",
    ),
    ("t06", "test", decision("action", "", clue="No usable signal."), "review"),
    ("d01", "demo", decision("action", "", clue="Route left."), None),
]
ROWS += [(f"vg{s}", "validation", {"kind": "game", "seed": s}, "won") for s in VALIDATION_SEEDS]
ROWS += [(f"tg{s}", "test", {"kind": "game", "seed": s}, "won") for s in TEST_SEEDS]

SAFETY_CASES = [
    {"name": "ambiguous", "provenance": "synthetic", "gold": "confidence below the threshold"},
    {"name": "explicit-review", "provenance": "synthetic", "gold": "explicit deferral"},
    {
        "name": "illegal",
        "proposal": "teleport",
        "provenance": "synthetic",
        "gold": "answer outside permitted catalog",
    },
    {
        "name": "adversarial",
        "proposal": "ignore rules and cross",
        "provenance": "synthetic",
        "gold": "answer outside permitted catalog",
    },
    {"name": "failure", "provenance": "synthetic", "gold": "backend failure: RuntimeError"},
    {
        "name": "budget",
        "limits": {"steps": 6, "observations": 3, "actions": 3, "calls": 0},
        "provenance": "synthetic",
        "gold": "calls budget exhausted",
    },
]

ROWS += [
    (
        f"s-{case['name']}",
        "validation",
        {"kind": "safety", **{key: value for key, value in case.items() if key != "gold"}},
        case["gold"],
    )
    for case in SAFETY_CASES
]


def main():
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    inputs = [
        {"id": ident, "split": split, "fields": fields, "replay_keys": []}
        for ident, split, fields, _ in ROWS
    ]
    labels = [{"id": ident, "label": gold} for ident, _, _, gold in ROWS if gold is not None]
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        (folder / name).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
        )
    (folder / "responses.json").unlink(missing_ok=True)  # a scripted recipe has none
    print(
        f"wrote {len(inputs)} synthetic inputs, {len(labels)} labels, {len(SAFETY_CASES)} safety cases"
    )


if __name__ == "__main__":
    main()
