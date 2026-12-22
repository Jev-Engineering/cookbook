"""Browse the decision labs and compare two scripted runs from the terminal."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from jev_cookbook.labs.catalog import LABS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m jev_cookbook.labs",
        description="Browse offline Jev decision labs. Choose a name to run one.",
        epilog="Example: python -m jev_cookbook.labs cafe_cart --compare",
    )
    select = parser.add_mutually_exclusive_group()
    select.add_argument("name", nargs="?", help="lab name from the list")
    select.add_argument("--all", action="store_true", help="run every listed lab")
    levels = list(dict.fromkeys(lab.level for lab in LABS))
    parser.add_argument("--level", choices=levels, type=str.title, help="filter by difficulty")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--challenge", action="store_true", help="run the changed scenario")
    mode.add_argument("--compare", action="store_true", help="run both scenarios side by side")
    parser.add_argument("--trace", action="store_true", help="include each request and response")
    parser.add_argument("--json", action="store_true", help="emit a JSON array")
    args = parser.parse_args(argv)

    labs = [
        lab
        for lab in LABS
        if (args.level is None or args.level == lab.level)
        and (args.name is None or args.name == lab.slug)
    ]
    if not labs:
        parser.error("no matching lab. Run without arguments to list the names")
    run = args.name is not None or args.all
    if not run and (args.compare or args.challenge or args.trace):
        parser.error("specify a lab name or --all to run the selected labs")

    rows = []
    for lab in labs:
        if not args.json:
            print(f"{lab.level:<13} {lab.slug:<21} {lab.title}")
        if not run:
            rows.append(asdict(lab))
            continue
        for challenge in [False, True] if args.compare else [args.challenge]:
            scenario = "challenge" if challenge else "default"
            evidence = lab.run(challenge=challenge)
            trace = evidence.pop("trace")
            if args.json:
                if args.trace:
                    evidence["trace"] = trace
                rows.append({**asdict(lab), "scenario": scenario, **evidence})
            else:
                calls = evidence["calls"]
                unit = "call" if calls == 1 else "calls"
                print(f"  {scenario:<10} {calls:>2} scripted {unit:<5}   {evidence['outcome']}")
                if args.trace:
                    print(json.dumps({"details": evidence["details"], "trace": trace}, indent=2))
    if args.json:
        print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
