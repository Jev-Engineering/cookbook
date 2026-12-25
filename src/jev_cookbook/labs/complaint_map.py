"""Map the mean impact per rated 311 report on a fictional park grid."""

from __future__ import annotations

from collections import Counter
from math import fsum, isclose

from jev_cookbook import Backend, Noul, Score
from jev_cookbook.labs.trial import Trial


def cell(x: int, y: int) -> str:
    """Use local coordinates in metres, with the origin at the southwest corner."""
    if not (0 <= x < 200 and 0 <= y < 200):
        raise ValueError("Report outside the park grid")
    return ("N" if y >= 100 else "S") + ("E" if x >= 100 else "W")


def heatmap(reports: list[tuple[int, int, str]], trial: Trial) -> dict:
    """Judge each distinct text once, retaining its count separately in every cell."""
    counts = {name: Counter() for name in ("NW", "NE", "SW", "SE")}
    for x, y, text in reports:
        counts[cell(x, y)][text] += 1

    questions = {
        "specific": Noul(instructions="The report explains how use of a facility is affected."),
        "impact": Score(
            instructions="How much use of the reported facility is lost?",
            criteria=["Cosmetic only, fully usable", "Partially usable", "Unusable"],
        ),
    }
    scores = {}
    for text in dict.fromkeys(text for _, _, text in reports):
        answer = trial.decide({"report": text}, questions)
        # Require yes to outweigh no. The expected level uses the entire Score distribution.
        if answer["specific"].noul > 0.5:
            scores[text] = answer["impact"].score

    cells = {}
    for name, bucket in counts.items():
        rated = {text: n for text, n in bucket.items() if text in scores}
        n_rated = sum(rated.values())
        total = fsum(scores[text] * n for text, n in rated.items())
        naive_total = fsum(scores[text] for text in rated)
        cells[name] = {
            "reports": sum(bucket.values()),
            "rated": n_rated,
            "per_report": total / n_rated if n_rated else None,
            "per_text": naive_total / len(rated) if rated else None,
        }
    return cells


def highest(cells: dict, metric: str) -> list[str]:
    """Omit missing cells and keep all ties, allowing for floating-point roundoff."""
    available = {name: row[metric] for name, row in cells.items() if row[metric] is not None}
    if not available:
        return []
    peak = max(available.values())
    return [name for name, value in available.items() if isclose(value, peak)]


def plot(cells: dict):
    """Draw comparable heatmaps in memory, with grey for missing observations."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(5, 3.4), layout="constrained")
    rows = (("NW", "NE"), ("SW", "SE"))
    panels = (("per_text", "One vote per text"), ("per_report", "One vote per report"))
    for axis, (key, title) in zip(figure.subplots(1, 2), panels, strict=True):
        grid = [[cells[name][key] for name in row] for row in rows]
        values = [[v if v is not None else float("nan") for v in row] for row in grid]
        axis.set_facecolor("#e1e5eb")
        axis.imshow(values, cmap="YlOrRd", vmin=0, vmax=2, origin="upper", interpolation="nearest")
        axis.set_title(title, loc="center")
        axis.set(xticks=[], yticks=[])
        for y, row in enumerate(rows):
            for x, name in enumerate(row):
                value = grid[y][x]
                label = "No rating" if value is None else f"{value:.2f}"
                ink = "white" if value is not None and value >= 1.3 else "black"
                cell_data = cells[name]
                coverage = f"{cell_data['rated']} of {cell_data['reports']} rated"
                if not cell_data["reports"]:
                    coverage = "No reports"
                axis.text(x, y, f"{name}\n{label}\n{coverage}", ha="center", va="center", color=ink)
    return figure


PAINT = "The bench paint has chipped but we can still sit here."
CLOSURE = "The climbing frame is fenced off. Nobody can use it."
COURTS = "One of the two tennis courts is closed."
VAGUE = "Please check the park."


def reports(
    *, challenge: bool = False, added_text: str | None = None
) -> list[tuple[int, int, str]]:
    """The synthetic reports as (x, y, text). The challenge adds three reports to the northwest.

    ``added_text`` replaces the text of those three; the default keeps the bench paint.
    """
    result = [
        (25, 160, PAINT),
        (60, 130, CLOSURE),
        (145, 155, COURTS),
        (80, 70, PAINT),
        (35, 50, VAGUE),
    ]
    if challenge:
        added = PAINT if added_text is None else added_text
        result.extend([(12, 120, added), (75, 115, added), (88, 177, added)])
    return result


def run(
    *, challenge: bool = False, backend: Backend | None = None, added_text: str | None = None
) -> dict:
    """Compare report-weighted impact to the biased one-vote-per-text baseline.

    ``added_text`` is the text of the three challenge reports; the default is the bench paint.
    """
    reports_list = reports(challenge=challenge, added_text=added_text)

    def script(state, questions, rng):
        specific, weights = {
            PAINT: (0.98, [9, 1, 0]),
            CLOSURE: (0.96, [0, 1, 9]),
            COURTS: (0.93, [2, 8, 0]),
            VAGUE: (0.12, [1, 1, 1]),
        }[state["report"]]
        return {"specific": specific, "impact": weights}

    trial = Trial(backend, script)
    cells = heatmap(reports_list, trial)
    rated = [name for name, row in cells.items() if row["per_report"] is not None]
    # One rated cell has nothing to compare against, so it is not listed as a highest either.
    leaders = highest(cells, "per_report") if len(rated) > 1 else []
    if not rated:
        outcome = "No rated reports"
    elif len(rated) == 1:
        # One rated cell has nothing to compare against, so it is not a highest.
        outcome = f"Only {rated[0]} has a rated report, so no cell can be compared"
    else:
        outcome = f"Highest mean impact in {', '.join(leaders)}"
    return trial.finish(
        outcome, cells=cells, highest=leaders, naive_highest=highest(cells, "per_text")
    )
