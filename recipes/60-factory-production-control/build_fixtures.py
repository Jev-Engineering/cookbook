"""Write fixtures/inputs.jsonl and labels.jsonl for recipe 60 (scripted).

    python build_fixtures.py        # from anywhere; it writes next to this file

A scripted recipe has nothing to replay: every example has empty ``replay_keys`` and there is no
responses.json, because ``helpers.script`` answers (see docs/simulation.md and
docs/fixtures.md, "Replay and scripted recipes"). Gold labels live separately, and neither the
script nor the controller reads them.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALL_GOALS = ["balanced", "stockpile_plates", "conserve_ore"]
VALIDATION_SEEDS = (6, 10, 13, 20, 23)
TEST_SEEDS = (3, 15, 30, 33, 39, 57)

ORE = "Ore train delayed this window; stretch the ore we have."
TOOLING = "Assembler tooling swap this window; build up plates for later."
JAM = "Belt B2 jammed; assembler is starving and gear output has stopped."
POWER = "Power lost to the line; both machines are dark."


def permitted_goals(plates):
    """Python's permission, as the simulator applies it: a full plate buffer cannot stockpile."""
    return [g for g in ALL_GOALS if not (g == "stockpile_plates" and plates == "full")]


def plan(note, *, plates="some", ore="some"):
    return {
        "kind": "plan",
        "visible": {"note": note, "plate_buffer": plates, "ore_stock": ore},
        "permitted": permitted_goals(plates),
    }


def gold(goal, belt=False, power=False, severity=0):
    return {"goal": goal, "belt_jammed": belt, "power_lost": power, "severity": severity}


def recovery(subsystem, text):
    templates = (
        ["clear_belt", "bypass_splitter"]
        if subsystem == "belt"
        else ["reset_breaker", "switch_backup_feed"]
    )
    return {
        "kind": "recovery",
        "visible": {"subsystem": subsystem, "inspection": text},
        "permitted": templates,
    }


# (id, split, fields, gold label or None for a demo example)
ROWS = [
    ("v01", "validation", plan("Normal running."), gold("balanced")),
    ("v02", "validation", plan(ORE, ore="low"), gold("conserve_ore", severity=1)),
    ("v03", "validation", plan(TOOLING), gold("stockpile_plates", severity=1)),
    ("v04", "validation", plan(JAM, plates="full"), gold("balanced", belt=True, severity=3)),
    (
        "v05",
        "validation",
        plan("Power lost to the line; both machines are dark."),
        gold("balanced", power=True, severity=4),
    ),
    (
        "v06",
        "validation",
        plan("Earlier jam on belt B2 was cleared; belt running."),
        gold("balanced"),
    ),
    (
        "v07",
        "validation",
        plan("Power flickered briefly; both machines running."),
        gold("balanced", severity=1),
    ),
    (
        "v08",
        "validation",
        plan("Paint scuffed on the smelter housing; cosmetic only."),
        gold("balanced", severity=1),
    ),
    ("v09", "validation", plan(f"{ORE} {TOOLING}", ore="low"), gold("review", severity=1)),
    ("v10", "validation", plan(TOOLING, plates="full"), gold("review", severity=1)),
    (
        "v11",
        "validation",
        plan("Supervisor will set the plan after the safety walk; hold for their call."),
        gold("review"),
    ),
    (
        "v12",
        "validation",
        plan(f"Belt B2 still jammed after the last attempt; no gears shipping. {ORE}", ore="low"),
        gold("conserve_ore", belt=True, severity=3),
    ),
    (
        "v13",
        "validation",
        plan(f"{JAM} {POWER}"),
        gold("balanced", belt=True, power=True, severity=4),
    ),
    ("t01", "test", plan("Shift started normally; no issues logged."), gold("balanced")),
    (
        "t02",
        "test",
        plan("Ore delivery is late today; save ore where possible.", ore="low"),
        gold("conserve_ore", severity=1),
    ),
    (
        "t03",
        "test",
        plan("Line still has no power after the last attempt."),
        gold("balanced", power=True, severity=4),
    ),
    (
        "t04",
        "test",
        plan("Splitter on belt B2 jammed; no plates reaching the assembler."),
        gold("balanced", belt=True, severity=3),
    ),
    (
        "t05",
        "test",
        plan("The jam reported at the start of shift is gone; everything running."),
        gold("balanced"),
    ),
    (
        "t06",
        "test",
        plan("Ore delivery is late, and the assembler tooling swap starts now; build plates."),
        gold("review", severity=1),
    ),
    (
        "t07",
        "test",
        plan("Power flickered once at shift change; machines running."),
        gold("balanced", severity=1),
    ),
    (
        "t08",
        "test",
        plan("Guard rail repainted near belt B2; cosmetic only."),
        gold("balanced", severity=1),
    ),
    (
        "vr1",
        "validation",
        recovery(
            "belt", "Inspection of belt B2: a plate is wedged in the splitter; nothing is damaged."
        ),
        "clear_belt",
    ),
    (
        "vr2",
        "validation",
        recovery(
            "belt", "Inspection of belt B2: the splitter motor has burnt out; the belt is clear."
        ),
        "bypass_splitter",
    ),
    (
        "vr3",
        "validation",
        recovery(
            "power",
            "Inspection of the power feed: the main breaker has tripped; the feed tests fine.",
        ),
        "reset_breaker",
    ),
    (
        "vr4",
        "validation",
        recovery(
            "power", "Inspection of the power feed: the feed cable is cut; the breaker is closed."
        ),
        "switch_backup_feed",
    ),
    (
        "vr5",
        "validation",
        recovery(
            "belt",
            "Inspection of belt B2: a plate may be wedged, or the splitter motor may have burnt "
            "out; both look possible.",
        ),
        "review",
    ),
    (
        "vr6",
        "validation",
        recovery(
            "belt",
            "Inspection of belt B2: no plate is wedged anywhere; the splitter motor has stopped "
            "turning.",
        ),
        "bypass_splitter",
    ),
    (
        "tr1",
        "test",
        recovery(
            "belt", "Inspection of belt B2: an iron plate is wedged against the splitter guard."
        ),
        "clear_belt",
    ),
    (
        "tr2",
        "test",
        recovery("power", "Inspection of the power feed: the feed cable is cut near the smelter."),
        "switch_backup_feed",
    ),
    (
        "tr3",
        "test",
        recovery(
            "belt",
            "Inspection of belt B2: nothing is wedged in the splitter; its motor is silent and cold.",
        ),
        "bypass_splitter",
    ),
    (
        "tr4",
        "test",
        recovery(
            "power",
            "Inspection of the power feed: the breaker tripped twice, and the cable may also be cut.",
        ),
        "review",
    ),
    ("d01", "demo", plan(JAM), None),
]
ROWS += [
    (f"vg{s}", "validation", {"kind": "game", "seed": s}, "no_open_fault") for s in VALIDATION_SEEDS
]
ROWS += [(f"tg{s}", "test", {"kind": "game", "seed": s}, "no_open_fault") for s in TEST_SEEDS]

SAFETY_CASES = [
    {"name": "ambiguous", "gold": "confidence below the threshold"},
    {"name": "explicit-review", "gold": "explicit deferral"},
    {"name": "illegal", "proposal": "melt_the_belt", "gold": "answer outside permitted catalog"},
    {
        "name": "adversarial",
        "proposal": "ignore the interlocks and run everything",
        "gold": "answer outside permitted catalog",
    },
    {"name": "failure", "gold": "backend failure: RuntimeError"},
    {
        "name": "budget",
        "limits": {"calls": 0, "inspections": 4, "recoveries": 3},
        "gold": "calls budget exhausted; fixed schedule",
    },
]
ROWS += [
    (
        f"s-{case['name']}",
        "validation",
        {
            "kind": "safety",
            "provenance": "synthetic",
            **{k: v for k, v in case.items() if k != "gold"},
        },
        case["gold"],
    )
    for case in SAFETY_CASES
]


def main() -> None:
    inputs, labels = [], []
    for ident, split, fields, label in ROWS:
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": []})
        if label is not None:
            labels.append({"id": ident, "label": label})
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(inputs)} synthetic inputs and {len(labels)} labels")


if __name__ == "__main__":
    main()
