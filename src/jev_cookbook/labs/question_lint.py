"""Inspect a draft Choice as data before anyone uses it to make a decision."""

from __future__ import annotations

from jev_cookbook import Backend, Choice, Noul
from jev_cookbook.labs.trial import Trial


def check_wording(draft: Choice) -> list[str]:
    """Require a written question and distinct descriptions for this editorial exercise."""
    if not isinstance(draft.instructions, str) or not draft.instructions.strip():
        return ["missing instructions"]
    descriptions = set()
    for text in draft.criteria.values():
        if not isinstance(text, str) or not text.strip():
            return ["missing description"]
        normalized = " ".join(text.casefold().split())
        if normalized in descriptions:
            return ["duplicate descriptions"]
        descriptions.add(normalized)
    return []


def lint(trial: Trial, sample: dict, draft: Choice) -> dict:
    """Flag definite problems and keep borderline findings for a human reader."""
    errors = check_wording(draft)
    if errors:
        return {"status": "revise", "errors": errors, "review": []}

    questions = {
        "bundled": Noul(instructions="Does the draft ask for multiple independent decisions?"),
        "unsupported": Noul(instructions="Does the draft require facts missing from the sample?"),
        "overlap": Noul(
            instructions="Could the sample pitch reasonably fit more than one section?"
        ),
    }
    result = trial.decide({"sample": sample, "draft": draft.to_dict()}, questions)
    review = []
    for name in questions:
        probability = result[name].noul
        if probability >= 0.8:
            errors.append(name)
        elif probability > 0.2:
            review.append(name)

    status = "pass"
    if errors:
        status = "revise"
    elif review:
        status = "review"
    return {"status": status, "errors": errors, "review": review}


def run(*, challenge: bool = False, backend: Backend | None = None) -> dict:
    """Check whether an editor could use one Choice to route a story pitch."""
    sample = {"pitch": "The footbridge reopens to pedestrians on Friday."}
    draft = Choice(
        instructions=(
            "Which section fits this pitch and what did the photographer charge?"
            if challenge
            else "Which section fits this pitch?"
        ),
        criteria={"notice": "Announce a local change.", "profile": "Tell a resident's story."},
    )

    def script(state, questions, rng):
        if "photographer" in state["draft"]["instructions"]:
            return {"bundled": 0.96, "unsupported": 0.92, "overlap": 0.06}
        return {"bundled": 0.04, "unsupported": 0.08, "overlap": 0.06}

    trial = Trial(backend, script)
    report = lint(trial, sample, draft)
    findings = report["errors"] + report["review"]
    outcome = "Draft passes"
    if findings:
        outcome = f"{report['status'].capitalize()} draft -> {', '.join(findings)}"
    return trial.finish(outcome, **report)
