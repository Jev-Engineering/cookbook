"""Keep the decision labs discoverable and independently runnable offline."""

from __future__ import annotations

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
