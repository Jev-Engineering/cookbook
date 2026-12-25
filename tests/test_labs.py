"""Keep the decision labs discoverable and independently runnable offline."""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from jev_cookbook import DecisionResult, Noul
from jev_cookbook.labs.__main__ import main
from jev_cookbook.labs.catalog import LABS
from jev_cookbook.labs.trial import Trial

ROOT = Path(__file__).resolve().parents[1]
LESSONS = ROOT / "labs"


def test_catalog_covers_every_lesson_and_implementation():
    names = {lab.slug for lab in LABS}
    levels = ["Beginner", "Easy", "Intermediate", "Advanced", "Expert"]
    assert len(names) == len(LABS)
    assert Counter(lab.level for lab in LABS) == dict.fromkeys(levels, 5)
    assert {p.stem for p in LESSONS.glob("*.md")} == names | {"README"}
    package = ROOT / "src" / "jev_cookbook" / "labs"
    assert {p.stem for p in package.glob("*.py")} == names | {
        "__init__",
        "__main__",
        "trial",
        "catalog",
        "run",
        "exercise",
    }
    index = (LESSONS / "README.md").read_text("utf-8")
    for lab in LABS:
        page = (LESSONS / f"{lab.slug}.md").read_text("utf-8")
        link = f"[{lab.title}]({lab.slug}.md)"
        assert link in index.split(f"## {lab.level}\n")[1].split("\n## ")[0]
        assert page.startswith(f"# {lab.title}\n\n{lab.level} ")
        assert "(README.md)" in page and f"(../src/jev_cookbook/labs/{lab.slug}.py)" in page
        assert f"python -m jev_cookbook.labs {lab.slug} --compare" in page
        assert "(https://" in page
        assert (ROOT / "tests" / f"test_lab_{lab.slug}.py").is_file()


@pytest.mark.parametrize("lab", LABS, ids=lambda lab: lab.slug)
def test_both_scenarios_run_offline_and_reproduce_their_evidence(lab, monkeypatch):
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    runs = [lab.run(challenge=changed) for changed in (False, True)]
    assert runs[0]["outcome"] != runs[1]["outcome"]
    assert runs[0]["details"] != runs[1]["details"]
    for changed, run in enumerate(runs):
        assert run == lab.run(challenge=bool(changed))
        assert run["mode"] == "scripted"
        assert run["calls"] == len(run["trace"]) > 0
        serialized = json.dumps(run, allow_nan=False)
        assert json.loads(serialized) == run
        assert "data_base64" not in serialized
        for call in run["trace"]:
            result = DecisionResult.from_dict(call["result"])
            assert call["questions"].keys() == result.answers.keys()
            for name, answer in call["result"]["answers"].items():
                assert answer["type"] == call["questions"][name]["type"]
                assert answer["provenance"]["source"] == "synthetic"
            for digest in call["assets"].values():
                assert re.fullmatch(r"image:sha256:[a-f0-9]{64}", digest)


def test_trial_freezes_the_inputs_and_counts_only_successes():
    trial = Trial(None, lambda *_: {"done": 0.8})
    state = {"cart": ["chai"]}
    trial.decide(state, {"done": Noul()})
    state["cart"].clear()
    assert trial.trace[0]["state"]["cart"] == ["chai"]
    with pytest.raises(ValueError):
        trial.decide(state, {"different": Noul()})
    assert trial.calls == 1


def test_cli_lists_filters_and_runs_with_optional_evidence(capsys):
    main(["--level", "easy", "--json"])
    rows = json.loads(capsys.readouterr().out)
    assert [row["slug"] for row in rows] == [lab.slug for lab in LABS if lab.level == "Easy"]
    assert all("trace" not in row and "outcome" not in row for row in rows)

    main(["--level", "Beginner", "--all", "--compare", "--json"])
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 10
    assert all("trace" not in row and row["details"] for row in rows)
    main(["cafe_cart", "--challenge", "--json", "--trace"])
    (report,) = json.loads(capsys.readouterr().out)
    assert report["scenario"] == "challenge"
    assert report["details"]["total_cents"] == 615
    assert len(report["trace"]) == 3
    main(["cafe_cart", "--compare"])
    rendered = capsys.readouterr().out
    assert "Quote $6.90" in rendered and "Clarify the correction" in rendered


@pytest.mark.parametrize(
    "args",
    [["unknown"], ["--trace"], ["--all", "cafe_cart"], ["cafe_cart", "--compare", "--challenge"]],
)
def test_cli_rejects_ambiguous_or_missing_selectors(args):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_guided_workbook_replays_in_a_fresh_kernel(tmp_path):
    source = LESSONS / "notebook.ipynb"
    copy = tmp_path / source.name
    shutil.copyfile(source, copy)
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "execute_notebook.py"), str(tmp_path)],
        check=True,
        timeout=150,
    )

    def results(path):
        cells = json.loads(path.read_text("utf-8"))["cells"]
        outputs = [output for cell in cells for output in cell.get("outputs", [])]
        text = "".join("".join(out.get("text", [])) for out in outputs)
        panels = sum("image/png" in out.get("data", {}) for out in outputs)
        return text, panels

    text, panels = results(copy)
    assert "5 unanswered" in text and panels == 5
    assert (text, panels) == results(source)


def test_cli_redirected_to_a_windows_text_file_uses_printable_outcomes(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    path = tmp_path / "comparison.txt"
    with path.open("wb") as stream:
        subprocess.run(
            [sys.executable, "-m", "jev_cookbook.labs", "--all", "--compare"],
            stdout=stream,
            check=True,
            timeout=60,
        )
    text = path.read_text(encoding="cp1252")
    assert "A café order" in text
    assert text.count("scripted call") == 2 * len(LABS)


# -- terminal live option: offline by default, explicit live, preview, and stops ----------

from jev_cookbook.labs.catalog import SAME_INPUT_CHALLENGES  # noqa: E402
from jev_cookbook.labs.run import Scenario, preview  # noqa: E402
from tests.test_lab_run import (  # noqa: E402
    DUMMY,
    ApiError,
    FakeService,
    Resp,
    sdk_for_fake_clients,  # noqa: F401  (autouse stand-in for the SDK)
)

PINNED = "jev-1.13.0"


class Counting(FakeService):
    """A fake service: every send is recorded in ``calls`` and answered like a real one."""


class OtherModel(FakeService):
    """Answers normally, but names a different pinned model than the one requested."""

    def system_one(self, **kwargs):
        resp = super().system_one(**kwargs)
        body = json.loads(resp.model_dump_json())
        body["model"] = "jev-1.12.0"
        return Resp(body)


@pytest.fixture
def live_env(monkeypatch):
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    return monkeypatch


def _cli(capsys, argv, client=None):
    try:
        main(argv, client=client)
        code = 0
    except SystemExit as exc:
        code = exc.code
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_offline_commands_ignore_the_key_and_the_live_switch(capsys, live_env):
    client = Counting()
    code, out, _ = _cli(capsys, ["cafe_cart", "--compare"], client=client)
    assert code == 0 and "Quote $6.90" in out and "scripted calls" in out
    assert client.calls == []
    code, out, _ = _cli(capsys, ["--level", "easy", "--json"], client=client)
    assert code == 0 and len(json.loads(out)) == 5


def test_key_alone_and_flag_alone_stay_scripted(capsys, monkeypatch):
    client = Counting()
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    monkeypatch.delenv("JEV_COOKBOOK_LIVE", raising=False)
    code, out, _ = _cli(capsys, ["cafe_cart"], client=client)
    assert code == 0 and "scripted" in out and client.calls == []
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.delenv("TYPESAFE_API_KEY")
    code, out, _ = _cli(capsys, ["cafe_cart"], client=client)
    assert code == 0 and "scripted" in out and client.calls == []


def test_help_and_listing_need_no_sdk_or_key(capsys, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("JEV_COOKBOOK_LIVE", raising=False)
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "--preview" in capsys.readouterr().out
    code, out, _ = _cli(capsys, ["--level", "Expert"])
    assert code == 0 and out.count("\n") == 5


def test_a_raw_key_is_never_a_flag(capsys):
    code, _, err = _cli(capsys, ["cafe_cart", "--live", "--api-key", DUMMY])
    assert code == 2 and DUMMY not in err


@pytest.mark.parametrize(
    "argv",
    [
        ["cafe_cart", "--model", PINNED],
        ["cafe_cart", "--max-requests", "5"],
        ["cafe_cart", "--allow-images"],
    ],
)
def test_live_options_need_live(capsys, argv):
    code, _, err = _cli(capsys, argv)
    assert code == 2 and "applies only with --live" in err


def test_live_needs_an_explicit_model_and_cap(capsys, live_env):
    client = Counting()
    code, _, err = _cli(capsys, ["cafe_cart", "--live", "--model", PINNED], client=client)
    assert code == 2 and "--max-requests" in err and client.calls == []
    code, _, err = _cli(capsys, ["cafe_cart", "--live", "--max-requests", "5"], client=client)
    assert code == 2 and "--model" in err and client.calls == []


def test_explicit_live_run_one_lab_reports_live_not_scripted(capsys, live_env):
    client = Counting()
    code, out, err = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "10", "--json", "--trace"],
        client=client,
    )
    assert code == 0 and err == ""
    (row,) = json.loads(out)
    assert row["mode"] == "live" and row["complete"] is True
    assert row["live"]["model_returned"] == [PINNED]
    assert row["ledger"]["requests_made"] == len(client.calls) == 3
    assert row["ledger"]["requests_remaining"] == 7
    assert DUMMY not in out and DUMMY not in err
    code, out, _ = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "10"],
        client=Counting(),
    )
    assert code == 0 and "scripted" not in out and "live" in out
    assert "Attempts used 3 of 10; remaining 7." in out
    out.encode("cp1252")  # a Windows console can print it


def test_same_input_challenge_is_said_in_preview_and_live_output(capsys, live_env):
    client = Counting()
    code, out, _ = _cli(
        capsys,
        [
            "seam_shift",
            "--compare",
            "--live",
            "--model",
            PINNED,
            "--max-requests",
            "40",
            "--allow-images",
        ],
        client=client,
    )
    assert code == 0 and "Same input: seam_shift/challenge" in out
    code, out, _ = _cli(
        capsys,
        [
            "seam_shift",
            "--compare",
            "--preview",
            "--live",
            "--model",
            PINNED,
            "--max-requests",
            "40",
            "--allow-images",
        ],
    )
    assert code == 0 and "Same input: seam_shift/challenge" in out


def test_same_input_labs_really_send_the_same_first_request():
    # Later requests can depend on scripted answers, so only the first request is the input.
    for lab in LABS:
        default, challenge = preview([Scenario(lab, False), Scenario(lab, True)]).scenarios
        assert challenge.same_input is (lab.slug in SAME_INPUT_CHALLENGES)
        assert default.same_input is False
        if lab.slug in SAME_INPUT_CHALLENGES:
            first, first_changed = default.requests[0], challenge.requests[0]
            assert first.state_full == first_changed.state_full
            assert first.questions_full == first_changed.questions_full
            assert first.images == first_changed.images


def test_preview_sends_nothing_and_needs_no_key_or_sdk(capsys, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("JEV_COOKBOOK_LIVE", raising=False)
    code, out, _ = _cli(capsys, ["cafe_cart", "--compare", "--preview"])
    assert code == 0 and "Scripted run: offline, no request is sent" in out
    client = Counting()
    monkeypatch.setenv("JEV_COOKBOOK_LIVE", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", DUMMY)
    code, out, _ = _cli(
        capsys,
        [
            "cafe_cart",
            "--compare",
            "--preview",
            "--live",
            "--model",
            PINNED,
            "--max-requests",
            "6",
            "--json",
        ],
        client=client,
    )
    payload = json.loads(out)
    assert code == 0 and client.calls == [] and payload["mode"] == "live"
    assert payload["max_requests"] == 6 and DUMMY not in out


@pytest.mark.parametrize(
    "argv, setup",
    [
        (["cafe_cart", "--live", "--model", PINNED, "--max-requests", "0"], None),
        (["cafe_cart", "--live", "--model", "", "--max-requests", "5"], None),
        (
            [
                "cafe_cart",
                "--live",
                "--model",
                PINNED,
                "--max-requests",
                "5",
                "--max-retries",
                "-1",
            ],
            None,
        ),
        (["seam_shift", "--live", "--model", PINNED, "--max-requests", "5"], None),
        (["ocr_check", "--live", "--model", PINNED, "--max-requests", "5", "--allow-images"], None),
        (
            ["seam_shift", "--compare", "--live", "--model", "jev-latest", "--max-requests", "9"],
            None,
        ),
        (["--level", "Easy", "--live", "--model", PINNED, "--max-requests", "50"], None),
        (["cafe_cart", "--live", "--model", PINNED, "--max-requests", "5"], "no-key"),
        (["cafe_cart", "--live", "--model", PINNED, "--max-requests", "5"], "no-switch"),
    ],
)
def test_every_validation_failure_sends_zero_requests(capsys, live_env, argv, setup):
    if setup == "no-key":
        live_env.delenv("TYPESAFE_API_KEY")
    if setup == "no-switch":
        live_env.delenv("JEV_COOKBOOK_LIVE")
    client = Counting()
    code, out, err = _cli(capsys, argv, client=client)
    assert code == 2 and out == "" and client.calls == []
    assert DUMMY not in err and "error:" in err


def test_mixed_image_requirements_refuse_the_whole_selection(capsys, live_env):
    client = Counting()
    code, _, err = _cli(
        capsys,
        [
            "--level",
            "Beginner",
            "--live",
            "--model",
            PINNED,
            "--max-requests",
            "100",
            "--confirm-bulk",
        ],
        client=client,
    )
    assert code == 0 and client.calls  # text labs alone need no images
    code, _, err = _cli(
        capsys,
        ["--level", "Easy", "--live", "--model", PINNED, "--max-requests", "100", "--confirm-bulk"],
        client=Counting(),
    )
    assert code == 2 and "--allow-images" in err


def test_bulk_live_needs_confirmation_and_shares_one_cap(capsys, live_env):
    client = Counting()
    code, _, err = _cli(
        capsys,
        ["--level", "Beginner", "--live", "--model", PINNED, "--max-requests", "100"],
        client=client,
    )
    assert code == 2 and "--confirm-bulk" in err and client.calls == []
    code, out, _ = _cli(
        capsys,
        [
            "--level",
            "Beginner",
            "--live",
            "--model",
            PINNED,
            "--max-requests",
            "100",
            "--confirm-bulk",
            "--json",
        ],
        client=client,
    )
    rows = json.loads(out)
    assert code == 0 and len(rows) == 5 and all(row["complete"] for row in rows)
    assert {row["ledger"]["max_requests"] for row in rows} == {100}
    assert rows[-1]["ledger"]["requests_made"] == len(client.calls)
    assert rows[-1]["live"]["remaining"] == 100 - len(client.calls)


def test_depleted_budget_keeps_partial_results_and_exits_nonzero(capsys, live_env):
    client = Counting()
    code, out, err = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "2", "--json", "--trace"],
        client=client,
    )
    (row,) = json.loads(out)
    assert code == 1 and row["complete"] is False
    assert row["stopped"]["reason"] == "budget exhausted"
    assert row["stopped"]["attempts"] == len(client.calls) == 2
    assert len(row["trace"]) == row["stopped"]["decisions"] == 2
    assert "--max-requests" in err and DUMMY not in err


def test_model_mismatch_stops_without_using_the_answer(capsys, live_env):
    client = OtherModel()
    code, out, err = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "10", "--json"],
        client=client,
    )
    (row,) = json.loads(out)
    assert code == 1 and row["stopped"]["reason"] == "model mismatch"
    assert row["stopped"]["decisions"] == 0 and len(client.calls) == 1
    assert "jev-1.12.0" in err and DUMMY not in err


def test_service_failure_stops_with_an_actionable_message(capsys, live_env):
    client = FakeService(ApiError(401))
    code, out, err = _cli(
        capsys, ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "10"], client=client
    )
    assert code == 1 and "stopped (service error)" in out
    assert "Check the key" in err and "No scripted answer" in err
    assert "Traceback" not in err and DUMMY not in out + err
    assert len(client.calls) == 1


def test_ctrl_c_reports_completed_results_and_exits_130(capsys, live_env):
    client = FakeService(None, None, KeyboardInterrupt())
    code, out, err = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "10", "--json"],
        client=client,
    )
    rows = json.loads(out)
    assert code == 130 and rows[-1]["stopped"]["reason"] == "interrupted"
    assert rows[-1]["complete"] is False and "Ctrl-C" in err
    assert len(client.calls) == 3


# -- review of #930 (second round): no typed key printed, named flags, exit codes -----------


def _every_flag():
    from jev_cookbook.labs.__main__ import build_parser

    return sorted(
        flag
        for flag in build_parser()._option_string_actions
        if flag.startswith("--") and flag != "--help"
    )


KEY_VARIANTS = [
    DUMMY,  # plain
    DUMMY + "\n",  # with a trailing newline
    DUMMY + "\\",  # with a backslash
    "Dummy-Not-A-Key-0123456789",  # in mixed case
]


def _key_forms(flag, value):
    """Every way the value can reach the parser through one flag: plain, =value, abbreviation."""
    forms = [[flag, value], [f"{flag}={value}"], ["cafe_cart", "--live", flag, value]]
    for cut in range(4, len(flag)):
        forms.append([flag[:cut], value])
        forms.append([f"{flag[:cut]}={value}"])
    return forms


@pytest.mark.parametrize("flag", _every_flag())
def test_a_typed_key_is_never_printed_through_any_flag(capsys, live_env, flag):
    """Fails if a parser message can carry a typed value, in any case or escaped form."""
    for value in KEY_VARIANTS:
        for argv in _key_forms(flag, value) + [[value], ["cafe_cart", value]]:
            client = Counting()
            code, out, err = _cli(capsys, argv, client=client)
            assert code == 2, argv
            assert DUMMY.lower() not in (out + err).lower(), argv
            assert client.calls == [], argv


def test_a_typed_key_as_model_or_cap_is_refused_without_repeating_it(capsys, live_env):
    for value in KEY_VARIANTS:
        for argv in (
            ["cafe_cart", "--live", "--model", value, "--max-requests", "5"],
            ["cafe_cart", "--live", "--model", PINNED, "--max-requests", value],
            [
                "cafe_cart",
                "--live",
                "--model",
                PINNED,
                "--max-retries",
                value,
                "--max-requests",
                "5",
            ],
        ):
            client = Counting()
            code, out, err = _cli(capsys, argv, client=client)
            assert code == 2 and client.calls == [], argv
            assert DUMMY.lower() not in (out + err).lower(), argv


@pytest.mark.parametrize(
    "argv, flag_text, value_text",
    [
        (["cafe_cart", "--comprae"], "Did you mean --compare?", None),
        (
            ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "abc"],
            "--max-requests",
            "1 or more",
        ),
        (
            ["cafe_cart", "--live", "--model", PINNED, "--max-retries", "-1"],
            "--max-retries",
            "0 or more",
        ),
        (["--level", "Nope"], "--level", "Beginner"),
        (
            ["cafe_cart", "--live", "--model", "jev-1.13", "--max-requests", "5"],
            "--model",
            "jev-latest",
        ),
        (["cafe_cart", "--compare=x"], "argument --compare: does not take a value", None),
    ],
)
def test_ordinary_typos_name_the_flag_and_what_it_accepts(
    capsys, live_env, argv, flag_text, value_text
):
    code, out, err = _cli(capsys, argv, client=Counting())
    assert code == 2 and flag_text in err
    if value_text:
        assert value_text in err


def test_an_unknown_flag_with_capitals_is_not_named_and_its_value_is_never_printed(capsys):
    code, out, err = _cli(capsys, ["cafe_cart", "--Comprae=" + DUMMY])
    assert code == 2 and "--Comprae" not in err
    assert "Did you mean --compare?" in err
    assert DUMMY.lower() not in (out + err).lower()


def test_an_unknown_argument_with_no_close_flag_is_not_printed_at_all(capsys):
    unknown = "--zzqxv" + DUMMY
    code, out, err = _cli(capsys, ["cafe_cart", unknown])
    assert code == 2 and "an argument was not recognized" in err
    assert unknown.lower() not in (out + err).lower()
    assert "zzqxv" not in (out + err)


def test_a_mistyped_lab_name_is_suggested_not_echoed(capsys):
    code, out, err = _cli(capsys, ["cafe_crat"])
    assert code == 2 and "Did you mean cafe_cart?" in err and "cafe_crat" not in err


def test_a_known_lab_name_outside_the_level_gets_no_typo_hint(capsys):
    """Fails if the hint is offered for a real name that --level filters out."""
    code, out, err = _cli(capsys, ["cafe_cart", "--level", "Expert"])
    assert code == 2 and "no matching lab." in err and "Did you mean" not in err


def test_bulk_refusal_explains_confirm_bulk(capsys, live_env):
    client = Counting()
    code, _, err = _cli(
        capsys,
        ["--level", "Beginner", "--live", "--model", PINNED, "--max-requests", "100"],
        client=client,
    )
    assert code == 2 and client.calls == []
    assert "Add --confirm-bulk to run it, or --preview to check it first." in err
    assert "sharing one cap of 100 attempts" in err


def test_live_only_flags_without_live_say_what_to_do(capsys):
    code, _, err = _cli(capsys, ["cafe_cart", "--model", PINNED])
    assert code == 2
    assert "--model applies only with --live." in err
    assert "--live with --preview previews a live run and still sends nothing." in err
    code, _, err = _cli(capsys, ["cafe_cart", "--model", PINNED, "--max-requests", "5"])
    assert code == 2 and "--model and --max-requests apply only with --live." in err


def test_a_repeated_cap_and_a_zero_cap_without_live_are_refused(capsys, live_env):
    client = Counting()
    code, _, err = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "5", "--max-requests", "500"],
        client=client,
    )
    assert code == 2 and "given more than once" in err and client.calls == []
    code, _, err = _cli(capsys, ["cafe_cart", "--max-requests", "0"], client=client)
    assert code == 2 and "argument --max-requests: must be a whole number of 1 or more" in err


def test_abbreviations_behave_as_on_main_and_new_flags_are_never_abbreviated(capsys):
    for argv in (["cafe_cart", "--comp"], ["cafe_cart", "--cha"], ["--lev", "Easy", "--json"]):
        code, out, _ = _cli(capsys, argv)
        assert code == 0 and out, argv
    code, _, err = _cli(
        capsys, ["cafe_cart", "--live", "--mod", PINNED, "--max", "5"], client=Counting()
    )
    assert code == 2 and "Did you mean --model?" in err
    code, _, _ = _cli(capsys, ["cafe_cart", "--allow"], client=Counting())
    assert code == 2


def test_alias_models_skip_the_mismatch_check(capsys, live_env):
    """Fails if the pinned-only rule is removed: a version change under an alias is allowed."""
    code, out, err = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", "jev-latest", "--max-requests", "10", "--json"],
        client=OtherModel(),
    )
    (row,) = json.loads(out)
    assert code == 0 and row["complete"] is True and "mismatch" not in err
    assert row["live"]["model_returned"] == ["jev-1.12.0"]


def test_live_close_is_called_once_for_each_run(capsys, live_env, monkeypatch):
    """Fails if the CLI stops closing its run."""
    from jev_cookbook.live import LiveBackend

    closed = []
    real_close = LiveBackend.close

    def counting_close(self):
        closed.append(self)
        return real_close(self)

    monkeypatch.setattr(LiveBackend, "close", counting_close)
    code, _, _ = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "10", "--json"],
        client=Counting(),
    )
    assert code == 0 and len(closed) == 1


def test_an_unprintable_returned_model_is_escaped_and_the_result_kept(
    monkeypatch, live_env, capsys
):
    """A non-cp1252 character in a returned name must not lose a paid result."""

    class Odd(FakeService):
        def system_one(self, **kwargs):
            resp = super().system_one(**kwargs)
            body = json.loads(resp.model_dump_json())
            body["model"] = "jev-1.13.0\u200b"
            return Resp(body)

    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    code, _, _ = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", "jev-latest", "--max-requests", "10"],
        client=Odd(),
    )
    stream.flush()
    text = stream.buffer.getvalue().decode("cp1252")
    assert code == 0 and "\\u200b" in text and "Attempts used 3 of 10" in text


def test_live_text_prints_the_trace_as_the_offline_run_does(capsys, live_env):
    code, out, _ = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "10", "--trace"],
        client=Counting(),
    )
    assert code == 0 and '"trace"' in out and '"details"' in out


def test_same_input_wording_matches_the_preview(capsys, live_env):
    code, out, _ = _cli(
        capsys,
        [
            "seam_shift",
            "--challenge",
            "--live",
            "--model",
            PINNED,
            "--max-requests",
            "40",
            "--allow-images",
        ],
        client=Counting(),
    )
    assert code == 0 and "first request as its default" in out


def test_a_refusal_from_the_sdk_is_a_usage_error_not_a_traceback(monkeypatch, capsys, live_env):
    import types

    import jev_cookbook.labs.run as run_module

    monkeypatch.setattr(run_module, "check_live_environment", lambda: types.SimpleNamespace())
    client = Counting()
    code, _, err = _cli(
        capsys,
        ["seam_shift", "--live", "--model", PINNED, "--max-requests", "40", "--allow-images"],
        client=client,
    )
    assert code == 2 and "Traceback" not in err and client.calls == []


def test_level_with_preview_does_not_need_live(capsys):
    code, out, _ = _cli(capsys, ["--level", "Beginner", "--preview"])
    assert code == 0 and "no request is sent" in out


def test_help_names_the_bulk_example_that_works(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    text = capsys.readouterr().out
    assert "--level Beginner --live" in text and "--level Easy --live" not in text


@pytest.mark.parametrize(
    "model",
    [
        "JEV-1.13.0",  # case
        " jev-1.13.0",  # leading space
        "jev-1.13.0\u200b",  # zero-width character
        "jev-1.13.0 extra",  # trailing text: fails a fullmatch, passes a prefix match
        "jev-1.13",  # not a pinned ID
        "gpt-4",  # not a Jev model
    ],
)
def test_a_model_outside_the_shape_is_refused_before_anything_is_sent(capsys, live_env, model):
    """Fails if the model check is loosened: a prefix match, or case-insensitive matching."""
    client = Counting()
    code, out, err = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", model, "--max-requests", "5"],
        client=client,
    )
    assert code == 2 and client.calls == []
    assert "--model: must be jev-latest, jev-preview or a pinned ID" in err


def test_a_budget_message_names_the_flag_not_the_python_argument(capsys, live_env):
    """Fails if the message translation for --max-requests is removed. (--max-retries is refused
    earlier, by the argument check, so it has no settings message to translate here.)"""
    code, _, err = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "2"],
        client=Counting(),
    )
    assert code == 1 and "--max-requests" in err and "max_requests" not in err


def test_a_key_in_a_refusal_message_is_redacted(capsys, live_env, monkeypatch):
    """Fails if redaction is removed from the refusal path."""
    import jev_cookbook.labs.run as run_module
    from jev_cookbook.labs.run import SelectionError

    def leaky(*_args, **_kwargs):
        raise SelectionError(f"refused with the key {DUMMY} in the text")

    monkeypatch.setattr(run_module, "preview", leaky)
    code, out, err = _cli(
        capsys,
        ["cafe_cart", "--live", "--model", PINNED, "--max-requests", "5"],
        client=Counting(),
    )
    assert code == 2 and DUMMY not in out + err
