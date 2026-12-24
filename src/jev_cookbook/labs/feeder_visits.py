"""Turn paired perch judgments into a visit log with bounded gaps."""

from __future__ import annotations

from math import isfinite

from PIL import Image, ImageDraw

from jev_cookbook import Backend, Choice
from jev_cookbook.frames import TIME_EPSILON, frame_timestamps
from jev_cookbook.labs.trial import Trial, picture


def draw_frame(left: str = "cardinal", right: str = "jay") -> Image.Image:
    """Illustrate two perches. A branch may completely obscure either perch."""
    image = Image.new("RGB", (560, 320), "#ddeee9")
    draw = ImageDraw.Draw(image)
    draw.ellipse((385, 12, 505, 132), "#fff4c0")
    draw.rectangle((255, 230, 305, 319), "#784529")
    draw.polygon([(190, 100), (280, 33), (370, 100)], "#994432")
    draw.rectangle((213, 100, 347, 237), "#d89d57")
    draw.rectangle((236, 116, 324, 214), "#633b26")
    draw.polygon([(236, 214), (236, 181), (294, 156), (324, 171), (324, 214)], "#ffca57")
    draw.rounded_rectangle((41, 234, 519, 253), 8, "#a7663b")
    for x, name in ((136, left), (424, right)):
        if name == "empty":
            continue
        if name == "blocked":
            draw.line((x - 75, 320, x + 66, 54), "#59331a", 19)
            draw.ellipse((x - 103, 75, x + 91, 265), "#417f51")
            draw.ellipse((x - 82, 50, x + 25, 205), "#679f59")
            continue
        plumage, wing = {"cardinal": ("#ca312b", "#8f2228"), "jay": ("#2a76ab", "#164a7d")}[name]
        for foot in (x - 11, x + 5):
            draw.line((foot, 203, foot, 234), "#473431", 5)
        draw.polygon([(x - 16, 195), (x - 78, 216), (x - 29, 160)], plumage)
        draw.ellipse((x - 48, 137, x + 38, 221), plumage)
        draw.ellipse((x - 44, 160, x + 5, 195), wing)
        draw.polygon([(x - 7, 132), (x + 3, 89), (x + 32, 132)], plumage)
        draw.ellipse((x - 9, 109, x + 48, 167), plumage)
        draw.polygon([(x + 42, 132), (x + 68, 140), (x + 42, 146)], "#eb9e24")
        draw.ellipse((x + 24, 124, x + 34, 134), "#152b39")
    return image


def visit_log(observations: list[tuple[float, str]], *, max_gap: float = 2) -> list[dict]:
    """Group one perch's sightings. Only a short, blocked view may bridge a gap."""
    if not isfinite(max_gap) or max_gap < 0:
        raise ValueError("max_gap must be finite and nonnegative")
    times = frame_timestamps({"timestamp_seconds": t} for t, _ in observations)
    visits = []
    active = None
    for t, (_, label) in zip(times, observations, strict=True):
        if label == "blocked":
            continue
        if label in {"empty", "uncertain"}:
            active = None
            continue
        if label not in {"jay", "cardinal"}:
            raise ValueError(f"Unknown observation {label!r}")
        if (
            active is None
            or active["species"] != label
            or t - active["last"] > max_gap + TIME_EPSILON
        ):
            active = {"species": label, "first": t, "last": t, "sightings": 0}
            visits.append(active)
        active["last"] = t
        active["sightings"] += 1
    return visits


def frames(*, challenge: bool = False) -> list[Image.Image]:
    """The five synthetic frames, one per second. A branch hides the left perch in the challenge."""
    return [
        draw_frame("cardinal", "empty"),
        draw_frame("blocked", "jay"),
        draw_frame("blocked" if challenge else "cardinal", "jay"),
        draw_frame("cardinal", "empty"),
        draw_frame("empty", "empty"),
    ]


def run(*, challenge: bool = False, backend: Backend | None = None, max_gap: float = 2) -> dict:
    """A branch hides the left perch for longer in the challenge. ``max_gap`` is in seconds."""
    picture_frames = frames(challenge=challenge)

    def script(state, questions, rng):
        # Handwritten answers for these drawings. The visit counter only reads the decisions.
        left = [
            {"cardinal": 0.95, "jay": 0.05},
            {"blocked": 0.94, "empty": 0.06},
            {"blocked": 0.91, "empty": 0.09} if challenge else {"cardinal": 0.87, "jay": 0.13},
            {"cardinal": 0.93, "jay": 0.07},
            {"empty": 0.96, "blocked": 0.04},
        ]
        t = state["timestamp_seconds"]
        right = {"jay": 0.92, "cardinal": 0.08} if t in (1, 2) else {"empty": 0.95, "jay": 0.05}
        return {"left": left[t], "right": right}

    trial = Trial(backend, script)
    questions = {
        side: Choice(
            instructions=f"What is on the {side} perch in the frame?",
            criteria={
                "cardinal": "A red bird with a crest",
                "jay": "A blue bird with a crest",
                "empty": "A clearly visible, vacant perch",
                "blocked": "Foliage obscures the perch",
            },
        )
        for side in ("left", "right")
    }
    observations = {side: [] for side in questions}
    review = []
    for t, frame in enumerate(picture_frames):
        result = trial.decide(
            {"frame": "<frame>", "timestamp_seconds": t},
            questions,
            assets={"<frame>": picture(frame)},
        )
        for side in questions:
            answer = result[side]
            label = answer.choice
            if answer.probabilities[label] < 0.8:
                label = "uncertain"
                review.append({"perch": side, "timestamp_seconds": t})
            observations[side].append((t, label))
    visits = {side: visit_log(rows, max_gap=max_gap) for side, rows in observations.items()}
    count = sum(len(log) for log in visits.values())
    unit = "visit" if count == 1 else "visits"
    outcome = "Review uncertain sightings" if review else f"Logged {count} feeder {unit}"
    return trial.finish(outcome, visits=visits, review=review)
