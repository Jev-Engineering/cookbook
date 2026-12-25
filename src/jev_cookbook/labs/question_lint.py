"""Inspect a draft Choice as data before anyone uses it to make a decision."""

from __future__ import annotations

from jev_cookbook import Backend, Choice, Noul
from jev_cookbook.labs.trial import Trial

PITCH = {"pitch": "The footbridge reopens to pedestrians on Friday."}
NOTICE = "Announce a local change."
PROFILE = "Tell a resident's story."


def normalize(text: str) -> str:
    """The form two descriptions are compared in: letter case and runs of spaces do not count."""
    return " ".join(text.casefold().split())


def duplicate_groups(draft: Choice) -> dict[str, list[str]]:
    """Each normalized description that two or more options share, with the option names."""
    names: dict[str, list[str]] = {}
    for name, text in draft.criteria.items():
        if isinstance(text, str) and text.strip():
            names.setdefault(normalize(text), []).append(name)
    return {text: group for text, group in names.items() if len(group) > 1}


def check_wording(draft: Choice) -> list[str]:
    """Require a written question and distinct descriptions for this editorial exercise."""
    if not isinstance(draft.instructions, str) or not draft.instructions.strip():
        return ["missing instructions"]
    descriptions = set()
    for text in draft.criteria.values():
        if not isinstance(text, str) or not text.strip():
            return ["missing description"]
        normalized = normalize(text)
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


def draft_for(*, challenge: bool = False, profile: str = PROFILE) -> Choice:
    """The draft an editor writes. profile is the second description; the default is the lab's."""
    return Choice(
        instructions=(
            "Which section fits this pitch and what did the photographer charge?"
            if challenge
            else "Which section fits this pitch?"
        ),
        criteria={"notice": NOTICE, "profile": profile},
    )


def outcome_for(report: dict) -> str:
    """Name decided defects first; name items still in review apart from them, never as defects."""
    errors, review = report["errors"], report["review"]
    if not errors and not review:
        return "Draft passes"
    if errors:
        outcome = f"Revise draft -> {', '.join(errors)}"
    else:
        return f"Review draft -> {', '.join(review)}"
    if review:
        outcome += f"; {', '.join(review)} {'waits' if len(review) == 1 else 'wait'} for review"
    return outcome


def run(*, challenge: bool = False, backend: Backend | None = None, profile: str = PROFILE) -> dict:
    """Check whether an editor could use one Choice to route a story pitch."""
    sample = PITCH
    draft = draft_for(challenge=challenge, profile=profile)

    def script(state, questions, rng):
        if "photographer" in state["draft"]["instructions"]:
            return {"bundled": 0.96, "unsupported": 0.92, "overlap": 0.06}
        return {"bundled": 0.04, "unsupported": 0.08, "overlap": 0.06}

    trial = Trial(backend, script)
    report = lint(trial, sample, draft)
    return trial.finish(outcome_for(report), **report)
