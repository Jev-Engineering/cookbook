#!/usr/bin/env python3
"""List the quantities that published recipes write as words, for the review sweep in #367.

Standard library only. This is a measuring instrument, not a lint: CONTRIBUTING.md section 6
keeps the "print it or pin it" rule for number words a review rule, and nothing in CI runs
this script. It finds candidates; whether each one is a claim about the recipe's data is a
reader's call, recorded in docs/quantity-words.md.

    python tools/scan_quantity_words.py              # one line per hit
    python tools/scan_quantity_words.py --summary    # hit counts per recipe and per word
    python tools/scan_quantity_words.py --json       # every hit as a JSON object per line

What it reads, in each published recipe (a ``recipes/NN-slug/`` folder with a committed
``notebook.ipynb``): the notebook's markdown cells and the recipe's ``README.md``. It does not
read code cells, code-cell outputs, ``helpers.py``, tests or fixtures: a number word typed
into code is not prose a reader is asked to believe, and an output is printed by definition.

What it removes before matching: fenced code blocks, inline code spans, HTML comments, and
the destination of every Markdown link or image (the link text stays), so ``two`` in
``[two](../02-refund-intent-detection/)`` is read but a word inside a URL is not.

What it matches, whole words and any case: ``zero``, ``two`` to ``nineteen``, the tens
``twenty`` to ``ninety`` (alone or joined to a unit by a hyphen or a space, read as one
hit: ``twenty-three``), ``hundred``, ``thousand`` and ``dozen``. ``one`` is not matched: in
this prose it is nearly always a determiner or pronoun ("one question per label", "each
one"), and a quantity of one that matters is usually stated beside a larger count that is
matched ("one of the nineteen tickets"). Ordinals (``second``, ``third``) and words such as
``both``, ``pair``, ``single`` and ``half`` are not matched either.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

UNITS = (
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen"
).split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
UNIT_DIGITS = "one two three four five six seven eight nine".split()
OTHER = ["zero", "hundred", "thousand", "dozen"]

_TENS_UNIT = r"(?:" + "|".join(TENS) + r")(?:[- ](?:" + "|".join(UNIT_DIGITS) + r"))?"
NUMBER_WORD = re.compile(
    r"(?<![\w-])(" + _TENS_UNIT + r"|" + "|".join(UNITS + OTHER) + r")(?![\w-])",
    re.IGNORECASE,
)

FENCE = re.compile(r"^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*$", re.MULTILINE | re.DOTALL)
INLINE_CODE = re.compile(r"(`+)(?!`).+?(?<!`)\1(?!`)", re.DOTALL)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
LINK_DESTINATION = re.compile(r"(\]\()([^)\s]*)((?:\s+\"[^\"]*\")?\))")
REFERENCE_DEFINITION = re.compile(r"^[ \t]*\[[^\]]+\]:[ \t]+\S+.*$", re.MULTILINE)


@dataclass(frozen=True)
class Hit:
    recipe: str
    source: str  # "README.md" or "notebook.ipynb"
    cell: int | None  # index among all notebook cells (markdown only are read), None for README
    line: int  # 1-based line within the cell or README
    word: str
    context: str


def blank(match: re.Match[str]) -> str:
    """Replace a match with spaces, keeping its newlines so line numbers stay right."""
    return re.sub(r"[^\n]", " ", match.group(0))


def prose_only(text: str) -> str:
    """Return ``text`` with code, comments and link destinations blanked, same length."""
    text = FENCE.sub(blank, text)
    text = HTML_COMMENT.sub(blank, text)
    text = INLINE_CODE.sub(blank, text)
    text = REFERENCE_DEFINITION.sub(blank, text)
    return LINK_DESTINATION.sub(
        lambda m: m.group(1) + re.sub(r"[^\n]", " ", m.group(2)) + m.group(3), text
    )


def hits_in(text: str, recipe: str, source: str, cell: int | None) -> list[Hit]:
    cleaned = prose_only(text)
    found = []
    for match in NUMBER_WORD.finditer(cleaned):
        line_no = cleaned.count("\n", 0, match.start()) + 1
        line = cleaned.splitlines()[line_no - 1]
        context = " ".join(line.split())
        found.append(Hit(recipe, source, cell, line_no, match.group(1).lower(), context))
    return found


def published_recipes(root: Path) -> list[Path]:
    return sorted(
        path
        for path in (root / "recipes").iterdir()
        if path.is_dir() and path.name[:2].isdigit() and (path / "notebook.ipynb").is_file()
    )


def scan_recipe(folder: Path) -> list[Hit]:
    found: list[Hit] = []
    notebook = json.loads((folder / "notebook.ipynb").read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "markdown":
            continue
        source = cell.get("source", "")
        text = "".join(source) if isinstance(source, list) else source
        found += hits_in(text, folder.name, "notebook.ipynb", index)
    readme = folder / "README.md"
    if readme.is_file():
        found += hits_in(readme.read_text(encoding="utf-8"), folder.name, "README.md", None)
    return found


def scan(root: Path) -> list[Hit]:
    found: list[Hit] = []
    for folder in published_recipes(root):
        found += scan_recipe(folder)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summary", action="store_true", help="counts per recipe and word")
    mode.add_argument("--json", action="store_true", help="one JSON object per hit")
    args = parser.parse_args(argv)

    found = scan(args.root)
    if args.json:
        for hit in found:
            print(json.dumps(asdict(hit), ensure_ascii=False))
    elif args.summary:
        recipes = published_recipes(args.root)
        per_recipe = Counter(hit.recipe for hit in found)
        for folder in recipes:
            print(f"{per_recipe[folder.name]:5d}  {folder.name}")
        print(f"{len(found):5d}  hits in {len(recipes)} published recipes")
        for word, count in Counter(hit.word for hit in found).most_common():
            print(f"{count:5d}  {word}")
    else:
        for hit in found:
            where = hit.source if hit.cell is None else f"{hit.source} cell {hit.cell}"
            print(f"{hit.recipe}  {where} line {hit.line}  [{hit.word}]  {hit.context}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
