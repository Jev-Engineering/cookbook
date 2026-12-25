"""Pick a lesson by name or follow the progression within a level."""

from __future__ import annotations

from collections.abc import Mapping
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

    def max_decisions(self, *, challenge: bool = False) -> int | None:
        """Most decisions one run of this scenario can make; ``None`` when no fixed bound exists."""
        default, changed = MAX_DECISIONS[self.slug]
        return changed if challenge else default


# Most successful decisions one run can make, as (default, challenge). Each number is an upper
# bound, derived by reading the lab's loops and early exits, not a sample. Answers can end a lab
# early or skip questions, so a run may make fewer decisions than its bound, but no answer can make
# a lab ask more than its bound. A scripted or alternate-answer run must never exceed it
# (tests/test_lab_run.py). ``None`` would mean no fixed bound; the preview then says so.
MAX_DECISIONS: Mapping[str, tuple[int | None, int | None]] = {
    "date_anchor": (1, 1),  # one pickup question
    "cafe_cart": (3, 3),  # one per cup, then one correction
    "quiet_cues": (2, 2),  # one cue choice per break
    "question_lint": (1, 1),  # one review of three Noul questions
    "teach_back": (4, 4),  # one per non-blank chunk
    "facet_index": (3, 4),  # one per SKU whose listing or policy changed (3, then 1)
    "meeting_delta": (4, 4),  # one per distinct transcript turn
    "outline_reflow": (12, 12),  # adjacent-line joins (5) plus one role per line (7)
    "smart_lights": (1, 1),  # one question set
    "seam_shift": (2, 2),  # one per grid pass (fixed grid, then the half-tile extras)
    "complaint_map": (4, 4),  # one per distinct report text
    "workflow_graph": (2, 2),  # roles, then one batch of branch destinations
    "end_of_turn": (3, 3),  # one per transcript revision
    "feeder_visits": (5, 5),  # one per frame
    "ocr_check": (2, 2),  # full photo, then the crop if the plate is visible
    "circuit_breaker": (4, 4),  # four advice requests
    "repeatability": (6, 6),  # two notices, three repeats each
    "contact_tournament": (5, 5),  # three heats, one final, one verification
    "probability_islands": (2, 2),  # coarse grid, then one close-up
    "mask_test": (12, 12),  # two readings before and after filling, for six tiles
    "reading_load": (4, 4),  # one per clause
    "message_router": (3, 4),  # one routing decision per message that reaches the router
    "proxy_drift": (12, 12),  # at most one per event, teacher-checked or teacher-served
    "plan_compiler": (3, 2),  # one per question asked, capped at the run's cap
    "switchback": (8, 8),  # two tile passes, two votes, design, box, two checks
}


# Labs whose challenge changes only the scripted answers, not the input. A live run has no
# scripted answers to change, so its challenge sends the same first request as its default.
# tests/test_labs.py checks this against the labs themselves.
SAME_INPUT_CHALLENGES: frozenset[str] = frozenset(
    {"seam_shift", "mask_test", "reading_load", "contact_tournament", "switchback"}
)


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
