"""Refresh only changed listings and keep SQLite's search filters up to date."""

from __future__ import annotations

import sqlite3
from contextlib import closing

from jev_cookbook import Backend, Choice, Noul
from jev_cookbook.labs.trial import Trial


def create_index(db: sqlite3.Connection) -> None:
    """Store the input and policy version alongside each shelf assignment."""
    db.execute("CREATE TABLE facets (sku TEXT PRIMARY KEY, listing TEXT, policy TEXT, shelf TEXT)")
    db.execute("CREATE TABLE tags (sku TEXT, tag TEXT, PRIMARY KEY (sku, tag))")
    db.execute("CREATE INDEX by_tag ON tags (tag, sku)")


def refresh(
    db: sqlite3.Connection, trial: Trial, products: dict[str, str], *, policy: str = "v1"
) -> list[str]:
    """Insert or update supplied SKUs. Bump policy when the classification rules change."""
    changed = []
    for sku, listing in products.items():
        old = db.execute("SELECT listing, policy FROM facets WHERE sku = ?", (sku,)).fetchone()
        if old == (listing, policy):
            continue

        result = trial.decide(
            {"listing": listing},
            {
                "shelf": Choice(
                    instructions="Which shelf fits this product best?",
                    criteria={
                        "writing": "Pens, pencils and other writing tools",
                        "paper": "Notebooks and loose paper",
                        "other": "Other goods",
                    },
                ),
                "refillable": Noul(instructions="Can the owner refill this product?"),
                "erasable": Noul(instructions="Does the product make erasable marks?"),
            },
        )
        pick = result["shelf"]
        shelf = pick.choice
        scores = {name: answer.noul for name, answer in result.nouls.items()}
        tags = [name for name, score in scores.items() if score >= 0.8]
        if pick.probabilities[shelf] < 0.8 or any(0.2 < p < 0.8 for p in scores.values()):
            shelf, tags = "review", []

        # Replace the complete set in one transaction so old tags cannot linger.
        with db:
            db.execute(
                "INSERT OR REPLACE INTO facets VALUES (?, ?, ?, ?)", (sku, listing, policy, shelf)
            )
            db.execute("DELETE FROM tags WHERE sku = ?", (sku,))
            db.executemany("INSERT INTO tags VALUES (?, ?)", [(sku, tag) for tag in tags])
        changed.append(sku)
    return changed


def refillable_writing(db: sqlite3.Connection) -> list[str]:
    """Combine the shelf and tag in SQL without another decision."""
    rows = db.execute(
        "SELECT sku FROM facets JOIN tags USING (sku) "
        "WHERE shelf = 'writing' AND tag = 'refillable' ORDER BY sku"
    )
    return [sku for (sku,) in rows]


def run(*, challenge: bool = False, backend: Backend | None = None, policy: str = "v1") -> dict:
    """Revisit a stationery feed with either zero changes or one replacement.

    ``policy`` is the rules version for the second import. The first import always uses v1.
    """
    products = {
        "A": "Refillable rollerball with blue permanent ink.",
        "B": "Fountain pen accepting refill cartridges. Permanent ink.",
        "C": "Pocket ring notebook. Insert loose refills when full.",
    }
    replacement = "Single-use pen with erasable ink."
    answers = {
        products["A"]: ({"writing": 99, "other": 1}, 0.97, 0.02),
        products["B"]: ({"writing": 95, "other": 5}, 0.91, 0.05),
        products["C"]: ({"paper": 97, "other": 3}, 0.92, 0.03),
        replacement: ({"writing": 98, "other": 2}, 0.04, 0.96),
    }

    def script(state, questions, rng):
        shelf, refillable, erasable = answers[state["listing"]]
        return {"shelf": shelf, "refillable": refillable, "erasable": erasable}

    trial = Trial(backend, script)
    with closing(sqlite3.connect(":memory:")) as db:
        create_index(db)
        initial = refresh(db, trial, products)
        if challenge:
            products["A"] = replacement
        refreshed = refresh(db, trial, products, policy=policy)
        matches = refillable_writing(db)
        tags = {sku: [] for sku in products}
        for sku, tag in db.execute("SELECT sku, tag FROM tags ORDER BY sku, tag"):
            tags[sku].append(tag)
        review = [
            sku
            for (sku,) in db.execute("SELECT sku FROM facets WHERE shelf = 'review' ORDER BY sku")
        ]
        outcome = f"Found {len(matches)} refillable writing tool{'s' if len(matches) != 1 else ''}"
        if review:
            # Items in review are unresolved, not absent: say so rather than report a clean count.
            n = len(review)
            outcome += (
                f"; {n} item{'s' if n != 1 else ''} {'waits' if n == 1 else 'wait'} for review"
            )
        return trial.finish(
            outcome,
            initial=initial,
            refreshed=refreshed,
            matches=matches,
            tags=tags,
            review=review,
        )
