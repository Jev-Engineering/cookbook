"""The quantity-word scanner finds a planted case and skips what it says it skips (#367)."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import scan_quantity_words as scanner  # noqa: E402


def write_notebook(folder: Path, cells: list[tuple[str, str]]) -> None:
    notebook = {
        "cells": [
            {"cell_type": kind, "metadata": {}, "source": text}
            | ({"outputs": [], "execution_count": None} if kind == "code" else {})
            for kind, text in cells
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (folder / "notebook.ipynb").write_text(json.dumps(notebook), encoding="utf-8")


def planted_repo(tmp_path: Path) -> Path:
    published = tmp_path / "recipes" / "99-planted"
    published.mkdir(parents=True)
    write_notebook(
        published,
        [
            ("markdown", "# Planted\n\nThe question has seven options, and Twenty-three rows."),
            ("code", "# nine leaves in a comment\nprint('eleven')"),
            (
                "markdown",
                "Skipped: `four labels` in code, <!-- five rows --> in a comment,\n"
                "```text\nsix rows in a fence\n```\n"
                "a link [to two recipes](../two-folder/) keeps its text, not its URL.\n"
                "Not numbers: someone, often, tension, twentieth, one question, two-step.",
            ),
        ],
    )
    (published / "README.md").write_text(
        "# Planted\n\nIt has nine leaves and a dozen fixtures, zero misses.\n\n"
        "[ref]: https://example.com/three-things\n",
        encoding="utf-8",
    )
    unpublished = tmp_path / "recipes" / "98-draft"
    unpublished.mkdir()
    (unpublished / "README.md").write_text("Eight rows, not published.\n", encoding="utf-8")
    template = tmp_path / "recipes" / "_template"
    template.mkdir()
    write_notebook(template, [("markdown", "Three rows in the template.")])
    return tmp_path


def test_planted_case_is_found_and_decoys_are_not(tmp_path):
    hits = scanner.scan(planted_repo(tmp_path))
    found = [(hit.source, hit.cell, hit.line, hit.word) for hit in hits]
    assert found == [
        ("notebook.ipynb", 0, 3, "seven"),
        ("notebook.ipynb", 0, 3, "twenty-three"),
        ("notebook.ipynb", 2, 5, "two"),
        ("README.md", None, 3, "nine"),
        ("README.md", None, 3, "dozen"),
        ("README.md", None, 3, "zero"),
    ]
    assert {hit.recipe for hit in hits} == {"99-planted"}


def test_hyphenated_number_is_one_hit_but_a_hyphenated_compound_word_is_none():
    words = [hit.word for hit in scanner.hits_in("forty two-way splits, fifty-five", "r", "s", 0)]
    assert words == ["forty", "fifty-five"]


def test_command_line_summary_runs_on_the_planted_repo(tmp_path):
    root = planted_repo(tmp_path)
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "scan_quantity_words.py"), "--root", str(root)]
        + ["--summary"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "    6  hits in 1 published recipes" in result.stdout
