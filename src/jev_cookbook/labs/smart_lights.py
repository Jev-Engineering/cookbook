"""Preview one lighting command against a small, simulated inventory."""

from __future__ import annotations

from jev_cookbook import Backend, Choice
from jev_cookbook.labs.trial import Trial

# The studio pendant has a simple switch. Only the other two lights can dim.
SUPPORTED = {
    ("hall", "pendant"): ("on", "off", "half"),
    ("studio", "pendant"): ("on", "off"),
    ("studio", "lamp"): ("on", "off", "half"),
}
BRIGHTNESS = {"on": 100, "off": 0, "half": 50}


def field(prompt: str, options: dict[str, str]) -> Choice:
    return Choice(
        instructions=prompt,
        criteria={
            **options,
            "unclear": "Missing or ambiguous",
            "unsupported": "Clearly outside the listed options",
        },
    )


def preview(trial: Trial, request: str) -> dict:
    """Ask all four questions together. Only a complete, supported command gets a preview."""
    questions = {
        "intent": field(
            "Is the user asking to change a single light?",
            {"command": "One explicit lighting change", "other": "Question or conversation"},
        ),
        "room": field("Which room is named?", {"hall": "Hallway", "studio": "Studio"}),
        "device": field(
            "Which fixture is named?", {"lamp": "Desk lamp", "pendant": "Pendant light"}
        ),
        "action": field(
            "What setting is requested?",
            {"on": "Switch on", "off": "Switch off", "half": "Set to half brightness"},
        ),
    }
    result = trial.decide({"request": request}, questions)
    selected = {}
    for key in questions:
        answer = result[key]
        value = answer.choice
        if value == "unclear" or answer.probabilities[value] < 0.8:
            return trial.finish("Ask for clarification", field=key, preview=None)
        if value in ("other", "unsupported"):
            return trial.finish("Skip unsupported request", field=key, preview=None)
        selected[key] = value

    room, device, action = selected["room"], selected["device"], selected["action"]
    if action not in SUPPORTED.get((room, device), ()):
        return trial.finish("Reject unsupported combination", field="combination", preview=None)

    return trial.finish(
        f"Preview {room} {device} at {BRIGHTNESS[action]}%",
        preview={"room": room, "device": device, "brightness_pct": BRIGHTNESS[action]},
    )


def run(*, challenge: bool = False, backend: Backend | None = None) -> dict:
    """Change only the room and check whether the pendant can still dim."""
    room = "studio" if challenge else "hall"
    request = f"Set the {room} pendant to half brightness."

    def script(state, questions, rng):
        return {
            "intent": "command",
            "room": {"studio": 98, "hall": 2} if "studio" in state["request"] else "hall",
            "device": {"pendant": 97, "lamp": 3},
            "action": {"half": 99, "on": 1},
        }

    return preview(Trial(backend, script), request)
