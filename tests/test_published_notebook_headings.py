"""The template and every published notebook share the scaffold's nine sections (#879)."""

import json
import runpy
from itertools import zip_longest
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = runpy.run_path(str(ROOT / "tools/new_recipe.py"))["SECTIONS"]
# Heading blocks already carry the title source. Skip parsing inline styles and links.
MARKDOWN = MarkdownIt("commonmark").disable("inline")


def _notebook_paths():
    catalog = json.loads((ROOT / "catalog/recipes.json").read_text(encoding="utf-8"))
    recipes = ROOT / "recipes"
    paths = [recipes / recipe["slug"] / "notebook.ipynb" for recipe in catalog["recipes"]]
    published = [path for path in paths if path.is_file()]
    assert published, "no published notebooks found"
    return [recipes / "_template/notebook.ipynb", *published]


def _headings(cells):
    for number, cell in enumerate(cells, start=1):
        if cell["cell_type"] != "markdown":
            continue
        # A fence or Setext underline belongs to one cell. Level zero excludes
        # real headings nested inside lists and block quotes.
        tokens = MARKDOWN.parse("".join(cell["source"]))
        for index, token in enumerate(tokens):
            if token.type == "heading_open" and token.tag == "h2" and token.level == 0:
                yield tokens[index + 1].content, f"cell {number}, line {token.map[0] + 1}"


def _check_outline(slug, cells):
    for position, (expected, heading) in enumerate(
        zip_longest(SECTIONS, _headings(cells)), start=1
    ):
        actual, location = heading if heading is not None else ("<missing>", "end of notebook")
        assert expected == actual, (
            f"{slug}, section {position} ({location}): "
            f"expected {expected or '<end of outline>'!r}, found {actual!r}"
        )


@pytest.mark.parametrize("path", _notebook_paths(), ids=lambda path: path.parent.name)
def test_published_notebook_sections(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    _check_outline(path.parent.name, notebook["cells"])


@pytest.mark.parametrize("as_list", [False, True])
def test_only_top_level_markdown_headings_count(as_list):
    # Include both ATX and Setext forms in one cell and a fence left open in the previous cell.
    source = (
        "# Lesson\n\n"
        "### Subsection\n\n"
        "    ## Indented code\n\n"
        "~~~\n## Fenced code\n~~~\n\n"
        "<!--\n## Hidden\n-->\n\n"
        "> ## Quoted\n\n"
        "- ## List item\n\n"
        "Introduction.\n\n"
        f"  ## {SECTIONS[0]} ##\n\n"
        f"{SECTIONS[1]}\n---\n\n" + "\n".join(f"## {title}" for title in SECTIONS[2:])
    )
    cells = [
        {"cell_type": "code", "source": "## Code", "outputs": [{"text": "## Output"}]},
        {"cell_type": "raw", "source": "## Raw"},
        {"cell_type": "markdown", "source": "Ordinary paragraph."},
        {"cell_type": "markdown", "source": "---"},
        {"cell_type": "markdown", "source": "```\n## Example"},
        {
            "cell_type": "markdown",
            "source": source.splitlines(keepends=True) if as_list else source,
        },
    ]
    _check_outline("valid", cells)


@pytest.mark.parametrize(
    ("replacement", "line", "found"),
    [
        pytest.param("Extra\n---\n\n## The state\n## The questions", 5, "Extra", id="extra-setext"),
        pytest.param("## The questions", 5, "The questions", id="missing"),
        pytest.param(
            "## Setup and run mode\n## The state\n## The questions",
            5,
            "Setup and run mode",
            id="duplicate",
        ),
        pytest.param("## The questions\n## The state", 5, "The questions", id="reordered"),
        pytest.param("### The state\n## The questions", 6, "The questions", id="demoted"),
        pytest.param("## The inputs\n## The questions", 5, "The inputs", id="renamed"),
    ],
)
def test_bad_outline_names_the_first_mismatch(replacement, line, found):
    headings = [f"## {title}" for title in SECTIONS]
    headings[2:4] = [replacement]
    cells = [
        {"cell_type": "markdown", "source": "# A lesson"},
        {"cell_type": "markdown", "source": "\n\n".join(headings)},
    ]
    with pytest.raises(AssertionError) as error:
        _check_outline("broken", cells)
    assert f"broken, section 3 (cell 2, line {line}): expected 'The state', found '{found}'" in str(
        error.value
    )


@pytest.mark.parametrize(
    ("suffix", "message"),
    [
        ("", "section 9 (end of notebook): expected 'Next steps', found '<missing>'"),
        (
            "## Next steps\n## More",
            "section 10 (cell 1, line 10): expected '<end of outline>', found 'More'",
        ),
    ],
)
def test_outline_cannot_end_early_or_late(suffix, message):
    source = "".join(f"## {title}\n" for title in SECTIONS[:-1]) + suffix
    with pytest.raises(AssertionError) as error:
        _check_outline("broken", [{"cell_type": "markdown", "source": source}])
    assert message in str(error.value)
