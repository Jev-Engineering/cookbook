"""Pick a lesson by name or follow the progression within a level."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module

from jev_cookbook import Backend


@dataclass(frozen=True)
class Lab:
    slug: str
    title: str
    level: str

    def run(self, *, challenge: bool = False, backend: Backend | None = None) -> dict:
        """Run this lesson offline unless the caller supplies a different backend."""
        module = import_module(f"jev_cookbook.labs.{self.slug}")
        return module.run(challenge=challenge, backend=backend)


LABS = (
    Lab("date_anchor", "Which day is pickup?", "Beginner"),
    Lab("cafe_cart", "A café order with a correction", "Beginner"),
    Lab("quiet_cues", "Leave room for the crowd", "Beginner"),
    Lab("question_lint", "Check a draft question before you ask it", "Beginner"),
    Lab("teach_back", "Check a learner’s explanation twice", "Beginner"),
    Lab("facet_index", "Refresh a product facet index", "Easy"),
    Lab("meeting_delta", "Catch new meeting commitments", "Easy"),
    Lab("outline_reflow", "Rebuild an outline from wrapped text", "Easy"),
    Lab("smart_lights", "Preview a smart light command", "Easy"),
    Lab("seam_shift", "Keep a sailboat in one crop", "Easy"),
    Lab("complaint_map", "Map 311 reports without losing repeats", "Intermediate"),
    Lab("workflow_graph", "Recover a flowchart from named steps", "Intermediate"),
    Lab("end_of_turn", "Wait for the end of a voice request", "Intermediate"),
    Lab("feeder_visits", "Count feeder visits through an occlusion", "Intermediate"),
    Lab("ocr_check", "Verify a drawer number with two views", "Intermediate"),
    Lab("circuit_breaker", "Guard a circuit breaker against late advice", "Advanced"),
    Lab("repeatability", "Compare repeatability with accuracy", "Advanced"),
    Lab("contact_tournament", "Find the right key in a contact-sheet tournament", "Advanced"),
    Lab("probability_islands", "Find a connector by pooling neighboring cells", "Advanced"),
    Lab("mask_test", "When the wrong symbol wins the mask test", "Advanced"),
    Lab("reading_load", "Catch a dropped condition in a game rule", "Expert"),
    Lab("message_router", "Route a correction before queued work starts", "Expert"),
    Lab("proxy_drift", "Retire a drifting local classifier", "Expert"),
    Lab("plan_compiler", "Compile and resume a question graph", "Expert"),
    Lab("switchback", "Find a seal across a seam in eight requests", "Expert"),
)
