"""Build a two-cup quote, then change a size only when the correction is clear."""

from __future__ import annotations

from collections.abc import Iterable

from jev_cookbook import Backend, Choice
from jev_cookbook.labs.trial import Trial

BASE_CENTS = {"chai": 325, "cocoa": 290}
SIZE_CENTS = {"regular": 0, "large": 75}
CUPS = ("Blue", "Gold")


def total_cents(cart: dict[str, dict[str, str]]) -> int:
    """One drink per named cup. Each large drink pays the modifier once."""
    return sum(BASE_CENTS[item["drink"]] + SIZE_CENTS[item["size"]] for item in cart.values())


def field(prompt: str, options: Iterable[str]) -> Choice:
    criteria = {name: name for name in options}
    criteria["ask"] = "The requested value is unclear, absent or outside the menu."
    return Choice(instructions=prompt, criteria=criteria)


def read_fields(trial: Trial, state: dict, questions: dict[str, Choice]) -> dict[str, str] | None:
    """Keep all the fields together. An uncertain field blocks the entire change."""
    result = trial.decide(state, questions)
    fields = {}
    for key in questions:
        answer = result[key]
        if answer.choice == "ask" or answer.probabilities[answer.choice] < 0.75:
            return None
        fields[key] = answer.choice
    return fields


def quote(trial: Trial, order: str, correction: str) -> dict:
    """Read one drink per cup and one resize request. No order is placed."""
    cart = {}
    for cup in CUPS:
        item = read_fields(
            trial,
            {"order": order, "cup": cup},
            {
                "drink": field("Which drink goes in this cup?", BASE_CENTS),
                "size": field("Which size did the customer request for this cup?", SIZE_CENTS),
            },
        )
        if item is None:
            return trial.finish("Clarify the original order", cup=cup, cart={}, total_cents=None)
        cart[cup] = item

    original = total_cents(cart)
    edit = read_fields(
        trial,
        {"cart": cart, "correction": correction},
        {
            "cup": field("Which single cup does the correction resize?", CUPS),
            "size": field("What is its new size?", SIZE_CENTS),
        },
    )
    if edit is None:
        return trial.finish("Clarify the correction", cart=cart, total_cents=original)

    # Replace just the chosen entry. The request trace keeps the original cart.
    cup = edit["cup"]
    revised = {**cart, cup: {**cart[cup], "size": edit["size"]}}
    total = total_cents(revised)
    return trial.finish(
        f"Quote ${total // 100}.{total % 100:02d}",
        cart=revised,
        original_cents=original,
        total_cents=total,
    )


def run(*, challenge: bool = False, backend: Backend | None = None) -> dict:
    """Compare a correction naming the cup with one leaving it ambiguous."""
    order = "A regular chai for Blue and a regular cocoa for Gold."
    correction = "Make one of those large." if challenge else "Make Blue a large."

    def script(state, questions, rng):
        if "order" in state:
            drink = "chai" if state["cup"] == "Blue" else "cocoa"
            return {"drink": drink, "size": {"regular": 96, "large": 4}}
        target = {"Blue": 95, "Gold": 5} if state["correction"] == "Make Blue a large." else "ask"
        return {"cup": target, "size": {"large": 98, "regular": 2}}

    return quote(Trial(backend, script), order, correction)
