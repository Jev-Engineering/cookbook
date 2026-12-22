"""Render the generated regions of README.md from catalog/recipes.json.

A recipe counts as published once recipes/<slug>/notebook.ipynb exists; until
then it is listed as coming soon. Standard library only.

    python tools/render_catalog.py           # rewrite README.md in place
    python tools/render_catalog.py --check   # exit 1 if README.md is stale
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/Jev-Engineering/cookbook"
PINK, INK, MAGENTA = "F386A1", "1E1E1E", "E551BA"


def badge(label: str, message: str, color: str) -> str:
    def esc(text: str) -> str:
        return text.replace("-", "--").replace("_", "__").replace(" ", "%20")

    url = f"https://img.shields.io/badge/{esc(label)}-{esc(message)}-{color}?style=flat-square&labelColor={INK}"
    return f"![{label}: {message}]({url})"


def is_published(recipe: dict) -> bool:
    return (ROOT / "recipes" / recipe["slug"] / "notebook.ipynb").is_file()


def notebook_link(recipe: dict, text: str) -> str:
    """Use one destination for a published title and its category number."""
    return f"[{text}](recipes/{recipe['slug']}/notebook.ipynb)"


def recipe_heading(recipe: dict) -> str:
    title = f"**{recipe['title']}**"
    if is_published(recipe):
        return f"{notebook_link(recipe, title)} · [Guide](recipes/{recipe['slug']}/README.md)"
    issue = recipe.get("issue")
    link = f" · [#{issue}]({REPO_URL}/issues/{issue})" if issue else ""
    return f"{title} · Coming soon{link}"


def decision_cell(recipe: dict) -> str:
    return " + ".join(f"`{t}`" for t in recipe["decision_types"])


def render_progress(catalog: dict) -> str:
    recipes = catalog["recipes"]
    done = sum(is_published(r) for r in recipes)
    status = "coming soon" if done == 0 else ("in progress" if done < len(recipes) else "complete")
    badges = [
        badge("Recipes", f"{done} of {len(recipes)} published", PINK),
        badge("Status", status, MAGENTA),
        badge("Categories", str(len({r["category"] for r in recipes})), PINK),
        badge("Levels", str(len(catalog["levels"])), PINK),
    ]
    return " ".join(badges)


def number_ranges(numbers: list[int], width: int = 1) -> str:
    """Describe only actual contiguous runs, never the gaps between tracks."""
    runs: list[list[int]] = []
    for number in sorted(set(numbers)):
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    return (
        ", ".join(
            f"{run[0]:0{width}d}" if len(run) == 1 else f"{run[0]:0{width}d} to {run[-1]:0{width}d}"
            for run in runs
        )
        or "—"
    )


def level_links(catalog: dict, level: dict, ranks: list[int]) -> str:
    """Only link to sections that render_recipes will emit for this level."""
    name = level["name"].lower()
    anchor = f"level-{level['level']}--{name}"
    links = []
    if not catalog.get("tracks") and ranks:
        links.append(f"[Recipes](#{anchor})")
    for track in catalog.get("tracks", []):
        if not any(track["first_rank"] <= n <= track["last_rank"] for n in ranks):
            continue
        if track["id"] == "multimodal":
            links.append(f"[Vision](#multimodal-{anchor})")
        else:
            links.append(f"[Text](#{anchor})")
    links.append(f"[Labs](labs/README.md#{name})")
    return " · ".join(links)


def render_levels(catalog: dict) -> str:
    lines = ["| Level | What you’ll practice |", "| --- | --- |"]
    for level in catalog["levels"]:
        ranks = [r["rank"] for r in catalog["recipes"] if r["level"] == level["level"]]
        links = level_links(catalog, level, ranks)
        lines.append(
            f"| **{level['level']} · {level['name']}**<br>"
            f"{len(ranks)} {'recipe' if len(ranks) == 1 else 'recipes'}"
            f"<br><sub>{number_ranges(ranks, width=2)}</sub> | {level['scope']}<br>{links} |"
        )
    return "\n".join(lines)


def render_categories(catalog: dict) -> str:
    groups: dict[str, list[dict]] = {}
    for recipe in catalog["recipes"]:
        groups.setdefault(recipe["category"], []).append(recipe)
    lines = ["| Category | Open a notebook |", "| --- | --- |"]
    for name, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        levels = sorted({r["level"] for r in items})
        span = number_ranges(levels)
        numbers = []
        for recipe in items:
            rank = f"{recipe['rank']:02d}"
            numbers.append(notebook_link(recipe, rank) if is_published(recipe) else rank)
        count = f"{len(items)} {'recipe' if len(items) == 1 else 'recipes'}"
        scope = f"{'Level' if len(levels) == 1 else 'Levels'} {span}"
        lines.append(f"| **{name}**<br>{count} · {scope} | {' · '.join(numbers)} |")
    return "\n".join(lines)


def render_recipes(catalog: dict) -> str:
    blocks = []
    # Catalog fixtures predating tracks retain the original single-track layout.
    for track in catalog.get("tracks", [None]):
        recipes = catalog["recipes"]
        if track is not None:
            recipes = [r for r in recipes if track["first_rank"] <= r["rank"] <= track["last_rank"]]
            blocks.append(
                f"### {track['title']} ({track['first_rank']:02d}–{track['last_rank']:02d})"
                f"\n\n{track['description']}"
            )
        for level in catalog["levels"]:
            items = [r for r in recipes if r["level"] == level["level"]]
            if not items:
                continue
            heading = "###" if track is None else "####"
            prefix = "Multimodal level" if track and track["id"] == "multimodal" else "Level"
            lines = [
                f"{heading} {prefix} {level['level']} · {level['name']}",
                "",
                f"{level['scope']}",
                "",
                "| # | Recipe |",
                "| :---: | --- |",
            ]
            for r in items:
                lines.append(
                    f"| {r['rank']:02d} | {recipe_heading(r)}<br>{r['use_case']}<br>"
                    f"{decision_cell(r)} · {r['category']} |"
                )
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_sources(catalog: dict) -> str:
    lines = ["| ID | Reference | What it supports |", "| :---: | --- | --- |"]
    for s in catalog["sources"]:
        lines.append(f"| {s['id']} | [{s['reference']}]({s['url']}) | {s['supports']} |")
    return "\n".join(lines)


REGIONS = {
    "progress": render_progress,
    "levels": render_levels,
    "categories": render_categories,
    "recipes": render_recipes,
    "sources": render_sources,
}


def render(readme: str, catalog: dict) -> str:
    for name, fn in REGIONS.items():
        pattern = re.compile(
            rf"(<!-- catalog:{name}:start -->\n)(?:.*?\n)?(<!-- catalog:{name}:end -->)", re.S
        )
        if not pattern.search(readme):
            raise SystemExit(f"README.md is missing the catalog:{name} markers")
        body = fn(catalog)
        readme = pattern.sub(lambda m, body=body: m.group(1) + body + "\n" + m.group(2), readme)
    return readme


def main() -> int:
    catalog = json.loads((ROOT / "catalog" / "recipes.json").read_text(encoding="utf-8"))
    path = ROOT / "README.md"
    current = path.read_text(encoding="utf-8")
    updated = render(current, catalog)
    if "--check" in sys.argv[1:]:
        if updated != current:
            print("README.md is out of date. Run: python tools/render_catalog.py")
            return 1
        return 0
    if updated != current:
        path.write_text(updated, encoding="utf-8", newline="\n")
        print("README.md updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
