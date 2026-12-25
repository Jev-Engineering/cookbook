"""Browse the decision labs, run them scripted, preview a live run, or opt in to a live run.

Without ``--live`` every command is scripted and offline, exactly as before. ``--preview`` sends
nothing. ``--live`` sends requests through ``jev_cookbook.labs.run`` and needs an explicit model
and attempt cap, plus ``JEV_COOKBOOK_LIVE=1`` and ``TYPESAFE_API_KEY`` in the environment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from dataclasses import asdict
from typing import Any, NoReturn

from jev_cookbook.labs.catalog import LABS
from jev_cookbook.live import LiveConfigError, redact_message

EXIT_STOPPED = 1  # a live run stopped early; completed and partial results were printed
EXIT_USAGE = 2  # bad flags or settings, or a selection refused before anything was sent
EXIT_INTERRUPTED = 130  # Ctrl-C, after the completed results were printed
EXIT_OUTPUT = 3  # the output pipe closed; this is not a stopped run

LIVE_ONLY = ("model", "max_requests", "max_retries", "allow_images", "long_context", "confirm_bulk")
# Flags that existed on main. Their unique abbreviations keep working, as they did there; flags
# added for live runs are never abbreviated.
OLD_FLAGS = ("--all", "--level", "--challenge", "--compare", "--trace", "--json", "--help")
# The only model names the terminal accepts: the two aliases and pinned IDs such as jev-1.13.0.
MODEL_SHAPE = re.compile(r"jev-(?:latest|preview|[0-9]+\.[0-9]+\.[0-9]+)")
GENERIC_ERROR = (
    "invalid arguments. The values you typed are not shown. Run with --help for the options. "
    "A key is never accepted as an argument: set TYPESAFE_API_KEY in the environment instead."
)
HINTS = {
    "budget exhausted": (
        "Nothing was sent after the stop. Raise --max-requests and run again. A new run starts a "
        "new budget, so calls already paid for are paid again: rerun only the labs you need."
    ),
    "service error": (
        "The service failed. Check the key, the model and the network, then run again. No "
        "scripted answer was substituted."
    ),
    "unusable response": (
        "The service answered in a form this lab cannot use. No scripted answer was substituted. "
        "Check the model, then run again."
    ),
    "model mismatch": (
        "The service answered with a different model than the pinned one. That answer was not "
        "used, and its attempt and any tokens are counted. Check the model ID, then run again. "
        "The check compares the exact returned name; see docs/live.md."
    ),
    "configuration": "Fix the setting named above, then run again. Nothing was sent.",
    "lab error": "A lab stopped on an unexpected error. No scripted answer was substituted.",
    "interrupted": (
        "Stopped by Ctrl-C. Results completed before the stop are printed above. The interrupted "
        "request may still have been billed."
    ),
}


class _Parser(argparse.ArgumentParser):
    """Never prints a value the user typed: argparse messages that contain one are replaced."""

    user_values: frozenset[str] = frozenset()

    def error(self, message: str) -> NoReturn:
        if any(_mentions(value, message) for value in self.user_values):
            message = GENERIC_ERROR
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _mentions(value: str, message: str) -> bool:
    pattern = rf"(?<![\w-]){re.escape(value)}(?![\w-])"
    return bool(value) and re.search(pattern, message) is not None


class _Once(argparse.Action):
    """A value flag may be given once: a second value would silently replace the first."""

    def __call__(self, parser, namespace, values, option_string=None):  # type: ignore[no-untyped-def]
        if getattr(namespace, self.dest, None) is not None:
            parser.error(f"{option_string} was given more than once; give it once")
        setattr(namespace, self.dest, values)


def _expand_old_abbreviations(argv: list[str]) -> list[str]:
    """Unique abbreviations of main's flags, expanded as argparse expanded them there."""
    out = []
    for token in argv:
        name, sep, rest = token.partition("=")
        if token.startswith("--") and len(name) > 2:
            matches = [flag for flag in OLD_FLAGS if flag.startswith(name)]
            if len(matches) == 1:
                token = matches[0] + sep + rest
        out.append(token)
    return out


def _flagged(text: str) -> str:
    """Name the command's flags in a message that came from the library's Python arguments."""
    for python_name, flag in (
        ("images=True", "--allow-images"),
        ("max_requests", "--max-requests"),
        ("max_retries", "--max-retries"),
    ):
        text = text.replace(python_name, flag)
    return text


def _emit(text: object, stream: Any = None) -> None:
    """Print text the console can show. Characters it cannot encode are escaped, not dropped."""
    stream = stream or sys.stdout
    encoding = getattr(stream, "encoding", None) or "ascii"
    print(str(text).encode(encoding, "backslashreplace").decode(encoding), file=stream)


def _given(value: Any) -> bool:
    return value is not None and value is not False


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m jev_cookbook.labs",
        description=(
            "Browse Jev decision labs. Run them offline (the default), preview a live run, or run "
            "one live with --live. The key is read from TYPESAFE_API_KEY, never from a flag."
        ),
        epilog=(
            "Examples:\n"
            "  python -m jev_cookbook.labs cafe_cart --compare\n"
            "  python -m jev_cookbook.labs cafe_cart --compare --preview\n"
            "  python -m jev_cookbook.labs cafe_cart --live --model jev-1.13.0 --max-requests 8\n"
            "  python -m jev_cookbook.labs --level Beginner --live --model jev-1.13.0 "
            "--max-requests 40 --confirm-bulk\n"
            "  python -m jev_cookbook.labs cafe_cart --offline   (back to scripted answers)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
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
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit JSON: a list of rows; with --preview, one object. Nothing else is printed to stdout",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="show the requests the selection would make; send nothing (no key or SDK needed)",
    )
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--live", action="store_true", help="send the selection to Jev instead of scripted answers"
    )
    backend.add_argument(
        "--offline", action="store_true", help="scripted answers (the default); back from --live"
    )
    live = parser.add_argument_group("live options (with --live, or --preview --live)")
    live.add_argument(
        "--model",
        action=_Once,
        default=None,
        help="model to request: jev-latest, jev-preview or a pinned ID such as jev-1.13.0 "
        "(required with --live)",
    )
    live.add_argument(
        "--max-requests",
        action=_Once,
        type=int,
        default=None,
        metavar="N",
        help="attempt cap for the whole selection, retries included (required with --live)",
    )
    live.add_argument(
        "--max-retries",
        action=_Once,
        type=int,
        default=None,
        metavar="N",
        help="retries per decision (default: 2)",
    )
    live.add_argument("--allow-images", action="store_true", help="allow image and Box requests")
    live.add_argument(
        "--long-context", action="store_true", help="send the long-context header on each request"
    )
    live.add_argument(
        "--confirm-bulk",
        action="store_true",
        help="required to run --live over --all or --level; there is no prompt",
    )
    return parser


def main(argv: list[str] | None = None, *, client: Any = None) -> None:
    """Run the CLI. ``client`` is for tests and notebooks; no command-line flag can set it."""
    try:
        _run(argv, client)
    except BrokenPipeError:
        _output_pipe_closed()


def _output_pipe_closed() -> None:
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):
        pass
    print(
        "error: the output pipe closed before all output was written. If this was a live run, "
        "the calls it made were paid for; rerun without closing the pipe to see the rest.",
        file=sys.stderr,
    )
    sys.exit(EXIT_OUTPUT)


def _run(argv: list[str] | None, client: Any) -> None:
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    # Values the user typed, so no parser message can repeat one. Flag names are not values.
    values = set()
    for token in argv:
        if token.startswith("-"):
            _, sep, rest = token.partition("=")
            if sep and rest:
                values.add(rest)
        else:
            values.add(token)
    parser.user_values = frozenset(values)
    # Unknown arguments are reported without their values, so a key pasted as one is not printed.
    args, extras = parser.parse_known_args(_expand_old_abbreviations(argv))
    if extras:
        parser.error("unrecognized arguments")

    labs = [
        lab
        for lab in LABS
        if (args.level is None or args.level == lab.level)
        and (args.name is None or args.name == lab.slug)
    ]
    if not labs:
        parser.error("no matching lab. Run without arguments to list the names")
    run = (
        args.name is not None
        or args.all
        or ((args.live or args.preview) and args.level is not None)
    )
    if not run and (args.compare or args.challenge or args.trace):
        parser.error("specify a lab name or --all to run the selected labs")
    if not args.live:
        given = [f"--{name.replace('_', '-')}" for name in LIVE_ONLY if _given(getattr(args, name))]
        if given:
            parser.error(f"{', '.join(given)} only applies with --live")
    else:
        if args.model is None or args.max_requests is None:
            parser.error("--live needs --model and --max-requests. Neither has a default.")
        if not MODEL_SHAPE.fullmatch(args.model):
            parser.error(
                "--model must be jev-latest, jev-preview or a pinned ID such as jev-1.13.0. "
                "The value is not shown."
            )
    if args.preview or args.live:
        if not run:
            parser.error("specify a lab name, --all or --level to preview or run labs")
        _live_or_preview(parser, args, labs, client)
        return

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


def _fail(message: object, code: int) -> NoReturn:
    _emit(f"error: {redact_message(_flagged(str(message)))}", sys.stderr)
    sys.exit(code)


def _settings(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Any:
    from jev_cookbook.labs.run import LiveSettings

    options: dict[str, Any] = {
        "model": args.model,
        "max_requests": args.max_requests,
        "images": args.allow_images,
        "long_context": args.long_context,
    }
    if args.max_retries is not None:
        options["max_retries"] = args.max_retries
    try:
        return LiveSettings(**options)
    except (TypeError, ValueError) as exc:
        parser.error(_flagged(redact_message(str(exc))))


def _live_or_preview(
    parser: argparse.ArgumentParser, args: argparse.Namespace, labs: list, client: Any
) -> None:
    from jev_cookbook.labs.run import (
        LiveRun,
        RunClosed,
        RunNameInUse,
        Scenario,
        SelectionError,
        preview,
        run_selection,
    )

    challenges = [False, True] if args.compare else [args.challenge]
    scenarios = [Scenario(lab, challenge) for lab in labs for challenge in challenges]
    settings = _settings(parser, args) if args.live else None
    bulk = args.live and args.name is None
    if bulk and not args.preview and not args.confirm_bulk:
        parser.error(
            f"a bulk live run sends requests for {len(labs)} labs, sharing one cap of "
            f"{args.max_requests} attempts. Add --confirm-bulk to run it, or --preview to check "
            "it first. Nothing was sent."
        )
    try:
        plan = preview(scenarios, settings)
    except SelectionError as exc:
        _fail(exc, EXIT_USAGE)
    if args.preview:
        if args.json:
            print(json.dumps(plan.as_dict(), indent=2, allow_nan=False))
        else:
            _emit(plan.text())
        return

    try:
        live = LiveRun(f"cli-{uuid.uuid4().hex}", settings, client=client)
    except RunClosed as exc:
        _fail(exc, EXIT_USAGE)
    except RunNameInUse as exc:
        _fail(exc, EXIT_USAGE)
    except LiveConfigError as exc:
        _fail(exc, EXIT_USAGE)

    interrupted = False
    report = None
    refused: LiveConfigError | None = None
    try:
        report = run_selection(scenarios, live=live)
    except KeyboardInterrupt as interrupt:
        interrupted = True
        report = getattr(interrupt, "partial_report", None)
    except LiveConfigError as exc:  # refused before the first request, e.g. the SDK lacks images
        refused = exc
    finally:
        live.close()

    if refused is not None:
        _fail(refused, EXIT_USAGE)
    if args.json:
        print(json.dumps(_live_rows(report, scenarios, args), indent=2, allow_nan=False))
    else:
        _print_live(report, plan, settings, args)
    if interrupted:
        _emit(f"error: {HINTS['interrupted']}", sys.stderr)
        sys.exit(EXIT_INTERRUPTED)
    if report is not None and report.stop is not None:
        stop = report.stop
        _emit(
            f"error: stopped ({stop.reason}) in {stop.scenario}: "
            f"{redact_message(_flagged(stop.message))}",
            sys.stderr,
        )
        _emit(f"error: {HINTS.get(stop.reason, '')}", sys.stderr)
        sys.exit(EXIT_STOPPED)


def _live_rows(report: Any, scenarios: list, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Scripted row shape plus ``live``, ``complete`` and ``ledger``. A stop adds one partial row."""
    if report is None:
        return []
    ledger = report.ledger
    rows: list[dict[str, Any]] = []
    for result in report.results:
        evidence = dict(result.evidence)
        trace = evidence.pop("trace")
        row = {
            **asdict(result.scenario.lab),
            "scenario": _scenario_name(result.scenario),
            **evidence,
            "live": result.live,
            "complete": True,
            "ledger": ledger,
        }
        if args.trace:
            row["trace"] = trace
        rows.append(row)
    if report.stop is not None:
        stop = report.stop
        scenario = next(s for s in scenarios if s.label == stop.scenario)
        row = {
            **asdict(scenario.lab),
            "scenario": _scenario_name(scenario),
            "complete": False,
            "stopped": {
                "reason": stop.reason,
                "message": redact_message(_flagged(stop.message)),
                "decisions": stop.decisions,
                "attempts": stop.attempts,
                "retries": stop.retries,
            },
            "ledger": ledger,
        }
        if args.trace:
            row["trace"] = list(stop.partial_trace)
        rows.append(row)
    return rows


def _scenario_name(scenario: Any) -> str:
    return "challenge" if scenario.challenge else "default"


def _print_live(report: Any, plan: Any, settings: Any, args: argparse.Namespace) -> None:
    _emit(
        f"Live run. Model requested: {settings.model}. Attempt cap for the whole selection: "
        f"{settings.max_requests}, retries included. Retries per decision: {settings.max_retries}."
    )
    # The same wording as the preview: only the first request is the same input.
    for note in plan.notes:
        if note.startswith("Same input"):
            _emit(note)
    if report is None:
        _emit("No lab finished before the run was interrupted.")
        return
    for result in report.results:
        live_info = result.live
        returned = ", ".join(live_info["model_returned"] or []) or "none"
        _emit(
            f"  {result.scenario.label:<28} live {live_info['decisions']:>2} decisions, "
            f"{live_info['attempts']} attempts ({live_info['retries']} retries), model returned "
            f"{returned}, {live_info['remaining']} attempts left   {result.evidence['outcome']}"
        )
        if args.trace:
            evidence = result.evidence
            _emit(
                json.dumps({"details": evidence["details"], "trace": evidence["trace"]}, indent=2)
            )
    if report.stop is not None:
        stop = report.stop
        _emit(
            f"  {stop.scenario:<28} PARTIAL, stopped ({stop.reason}): {stop.decisions} decisions, "
            f"{stop.attempts} attempts ({stop.retries} retries) completed; the lab did not finish."
        )
        if args.trace:
            _emit(json.dumps({"partial_trace": list(stop.partial_trace)}, indent=2))
    ledger = report.ledger
    usage = ledger.get("usage")
    usage_text = (
        ", ".join(f"{name} {count}" for name, count in usage.items())
        if usage
        else "not reported by the service"
    )
    if usage and not ledger["usage_complete"]:
        usage_text += " (partial: some attempts returned no usage counts)"
    _emit(
        f"Attempts used {ledger['requests_made']} of {ledger['max_requests']}; remaining "
        f"{ledger['requests_remaining']}. Usage: {usage_text}."
    )


if __name__ == "__main__":
    main()
