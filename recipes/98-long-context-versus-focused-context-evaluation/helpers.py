"""Python's half of recipe 98: the workload, the three ways of building a request, and the rules.

The fixture generator, the notebook, ``capture.py`` and the tests all load this file with
``jev_cookbook.load_helpers``, so the maintenance records, the questions and the rules come from
one place.

Each labelled task is one maintenance record for an invented bottling line, generated from a
seed, and one drawn control-panel image. The same five questions are answered for every task
three ways, the three context arms:

* ``full``: the whole record goes in the state, at the size the task's fields ask for;
* ``retrieved``: a deterministic Python keyword score picks a few paragraphs, and only those go;
* ``staged``: a first request sends the record's summary and its section headings and asks which
  part holds the entry; when the answer names a section, Python builds a second, dependent
  request holding only that section.

Python owns the record, the retrieval, the staging, every threshold and every count. Context
size is counted in characters and UTF-8 bytes with ``vision.context_size``, never in tokens.
"""

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from jev_cookbook import Box, Choice, Noul, Score
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    exact_agreement,
    mean_absolute_error,
    noul_confidence,
    score_level,
    select_confidence_threshold,
    sum_usage,
)
from jev_cookbook.vision import (
    box_confidence,
    box_iou,
    context_size,
    gold_box,
    image_asset,
    image_reference,
    image_request_profile,
    localization_report,
    normalized_box,
    preflight_image_request,
    resolve_asset_path,
    run_record,
)

# No ``from __future__ import annotations`` here: load_helpers removes this module from
# ``sys.modules``, so typing.get_type_hints cannot resolve postponed annotations on a dataclass.

ROOT = Path(__file__).resolve().parent

# The one pinned model every arm asks. A Box needs jev-1.14.0, and a moving alias such as
# jev-latest could answer one arm from one release and another arm from the next.
MODEL = "jev-1.14.0"

ARMS = ("full", "retrieved", "staged")
DECISIONS = ("cause", "isolated", "severity", "component")
LOCATED, ABSENT, REVIEW = "located", "absent", "review"  # what localization_report counts
GATED = "confidence below the threshold"
IOU_TARGET = 0.5
TOP_K = 3  # paragraphs the retrieved arm sends
SUMMARY = "summary"  # the staged arm's option for "the summary already holds the entry"

# The words the retrieval scores a paragraph by: how many distinct ones it contains.
QUERY_TERMS = frozenset(
    {"failure", "failed", "fault", "tripped", "stopped", "isolated", "breakdown", "outage"}
)

CAUSES = {
    "electrical": "An electrical cause: a supply, wiring, breaker, coil, motor winding or sensor signal problem.",
    "mechanical": "A mechanical cause: wear, a seized, bent, cracked or broken part, or misalignment.",
    "process": "A process cause: product, raw material, a wrong setting or the load put on the part was more than it is built for.",
    "not_stated": "The record does not say why the component failed.",
}

SEVERITY = [
    "No effect on production is recorded.",
    "Production slowed or ran on a spare, but the line kept running.",
    "The line came to a halt and restarted before the end of that shift.",
    "The line stayed down for the rest of that shift and the whole of the next.",
]

# Each task's incident entry: the tag of the component that failed and the paragraph that
# records it. The gold labels for these paragraphs are written next to the rows in
# build_fixtures.py. Four entries avoid every QUERY_TERMS word (belt-overload, sensor-signal,
# conveyor-bearing, sensor-bracket), so the keyword retrieval cannot find them; every other
# entry uses at least three of the words. The four that open "Summary note" go in a summary.
INCIDENTS = {
    "pump-winding": (
        "P-104",
        "14:10: Transfer pump P-104 failed during the second batch. The motor breaker tripped "
        "and the electrician found a burnt winding on the motor. P-104 was isolated and locked "
        "out before the cover came off. The line stopped and restarted before the end of the "
        "shift.",
    ),
    "valve-stem": (
        "V-221",
        "Summary note: diverter valve V-221 failed to close fully because its stem was bent. "
        "The crew kept the line running on the bypass at reduced speed, so nothing stopped. "
        "The fitter worked on V-221 straight away and nobody isolated it first.",
    ),
    "belt-overload": (
        "C-415",
        "16:35: The outfeed belt drive C-415 jammed solid when a run of wet, oversized cartons "
        "piled onto it faster than it is built to carry. Crew B locked out and tagged C-415 "
        "before clearing the cartons. Line 3 stayed down for the remainder of the shift and "
        "the whole of the following one while the cartons were reworked.",
    ),
    "heater-unknown": (
        "H-502",
        "02:50: Tank heater H-502 failed and the fault light stayed on. The cause was not found "
        "and the engineers are still investigating. The night crew carried on with work at the "
        "panel without H-502 being isolated. The line stopped and was back before the end of "
        "the night shift.",
    ),
    "mixer-wear": (
        "M-310",
        "10:05: Mixer M-310 failed with a worn coupling that slipped under load, a mechanical "
        "fault. It was isolated before the coupling was changed. Production carried on as "
        "normal from the second mixer and the line never stopped.",
    ),
    "fan-supply": (
        "F-118",
        "21:15: Cooling fan F-118 failed when a fault in its supply cable blew the fuse; the "
        "breaker tripped twice. The crew worked on F-118 without it being isolated. Line 3 ran "
        "slower until the fan was back, and nothing stopped.",
    ),
    "compressor-setting": (
        "K-233",
        "Summary note: compressor K-233 failed after the pressure setpoint was entered ten "
        "times too high at the changeover. K-233 was isolated before anyone touched it. The "
        "line stopped and restarted within the same shift once the setting was corrected.",
    ),
    "sensor-signal": (
        "T-640",
        "08:20: Level sensor T-640 lost its signal when the wiring loom behind the tank chafed "
        "through. The day crew opened the junction box straight away without locking out or "
        "tagging T-640. Filling could not run blind, so Line 3 stayed down for the remainder of "
        "the shift and the whole of the next one while the loom was replaced.",
    ),
    "pump-seal": (
        "P-117",
        "11:40: Booster pump P-117 failed when its shaft seal wore through, a mechanical fault. "
        "P-117 was isolated and locked out before the seal kit was fitted. The line stopped and "
        "restarted before the end of the shift.",
    ),
    "valve-coil": (
        "V-208",
        "Summary note: rinse valve V-208 failed when its solenoid coil burnt out; the breaker "
        "tripped. The crew swapped the coil with V-208 still live, not isolated. Production "
        "carried on as normal and nothing stopped, because the rinse runs only at changeovers.",
    ),
    "conveyor-bearing": (
        "C-402",
        "15:25: Infeed conveyor C-402 seized when a bearing collapsed and the shaft dropped out "
        "of line. Crew C locked out and tagged C-402 before lifting the guard. Line 3 stayed "
        "down for the remainder of the shift and the whole of the next one while a new shaft "
        "was fitted.",
    ),
    "heater-scale": (
        "H-519",
        "03:30: Heater H-519 failed when scale from an untreated water batch built up on the "
        "element and overloaded it. H-519 was isolated before the element was drawn. The line "
        "stopped and restarted before the end of the night shift.",
    ),
    "mixer-unknown": (
        "M-325",
        "12:15: Mixer M-325 failed and the fault has not been traced. The crew left M-325 "
        "running on manual, not isolated, while they watched it. Line 3 ran slower on the "
        "second mixer until the end of the shift, and nothing stopped.",
    ),
    "fan-relay": (
        "F-131",
        "19:05: Extract fan F-131 failed when its contactor coil burnt out and the breaker "
        "tripped. F-131 was isolated before the contactor was changed. The line ran slower on "
        "natural extraction and nothing stopped.",
    ),
    "compressor-product": (
        "K-246",
        "Summary note: compressor K-246 failed after syrup carried over into the air line and "
        "overloaded it. Nobody isolated K-246 before the line was opened. The line stopped for "
        "the rest of the shift and the whole of the next while the air line was cleaned.",
    ),
    "sensor-bracket": (
        "T-655",
        "09:45: The bracket holding level sensor T-655 cracked and the probe swung out of the "
        "tank, so the reading went wrong. Crew A locked out and tagged T-655 before refitting "
        "it. Filling carried on as normal from the second tank throughout.",
    ),
    "pump-cable": (
        "P-130",
        "13:20: Dosing pump P-130 failed when its power cable came loose in the terminal box "
        "and the breaker tripped. P-130 was isolated and locked out before the box was opened. "
        "The line stopped and restarted before the end of the shift.",
    ),
}

# Routine log sentences. None uses a QUERY_TERMS word.
ROUTINE = (
    "{time}: Crew {crew} logged {tag} at {value} {unit}, inside the normal band.",
    "{time}: Walk-round by crew {crew}; {tag} sounded normal and its guard was in place.",
    "{time}: Crew {crew} topped up the lubricant on {tag} as scheduled.",
    "{time}: Product changeover to {product}; crew {crew} cleaned the infeed chute.",
    "{time}: Crew {crew} noted the floor drain near {tag} was slow and raised a housekeeping request.",
    "{time}: Temperature at {tag} read {value} degrees, the same as the previous shift.",
    "{time}: Crew {crew} checked the label stock and signed the line log.",
    "{time}: Quality sample from {product} passed the fill-height check.",
)
# Near-miss sentences that do use QUERY_TERMS words, at most one per paragraph and at most two
# words each, so a routine paragraph scores at most two and a plainly worded entry ranks first.
DISTRACTORS = (
    "{time}: Weekly breaker test on {tag}: nothing tripped and no fault was logged.",
    "{time}: Crew {crew} went through the failure modes sheet for {tag} during training.",
    "{time}: Interlock check on {tag} confirmed the drive stopped when its guard opened, as designed.",
)
HEADING_KINDS = (
    "Shift log",
    "Routine readings",
    "Maintenance notes",
    "Handover notes",
    "Quality checks",
)
FILLER_TAGS = (
    "P-104", "P-117", "P-130", "V-221", "V-208", "C-415", "C-402", "H-502", "H-519", "M-310",
    "M-325", "F-118", "F-131", "K-233", "K-246", "T-640", "T-655", "P-109", "V-230", "C-420",
)  # fmt: skip
PRODUCTS = ("still water", "sparkling water", "orange cordial", "lemon cordial", "apple juice")
UNITS = ("bar", "litres per minute", "amps", "percent")


@dataclass(frozen=True)
class Section:
    """One part of a maintenance record: its identifier, heading and paragraphs."""

    ident: str
    heading: str
    paragraphs: tuple[str, ...]


@dataclass(frozen=True)
class Record:
    """A generated maintenance record and where its incident entry sits."""

    sections: tuple[Section, ...]
    evidence: tuple[int, int]  # (section index, paragraph index)
    tag: str

    @property
    def text(self) -> str:
        return "\n\n".join(
            f"## {section.heading}\n\n" + "\n\n".join(section.paragraphs)
            for section in self.sections
        )

    @property
    def evidence_text(self) -> str:
        section, paragraph = self.evidence
        return self.sections[section].paragraphs[paragraph]

    def section(self, ident: str) -> Section:
        for section in self.sections:
            if section.ident == ident:
                return section
        raise KeyError(f"no section {ident!r} in this record")


def _digest(*parts: Any) -> bytes:
    return hashlib.sha256(":".join(str(part) for part in parts).encode("utf-8")).digest()


def _sentence(template: str, digest: bytes) -> str:
    return template.format(
        time=f"{digest[1] % 24:02d}:{digest[2] % 60:02d}",
        crew="ABCD"[digest[3] % 4],
        tag=FILLER_TAGS[digest[4] % len(FILLER_TAGS)],
        value=10 + digest[5] % 80,
        unit=UNITS[digest[6] % len(UNITS)],
        product=PRODUCTS[digest[7] % len(PRODUCTS)],
    )


def _paragraph(seed: int, section: int, index: int) -> str:
    """Four routine sentences, the third sometimes a near-miss distractor."""
    sentences = []
    for i in range(4):
        digest = _digest(seed, section, index, i)
        if i == 2 and digest[0] % 3 == 0:
            sentences.append(_sentence(DISTRACTORS[digest[8] % len(DISTRACTORS)], digest))
        else:
            sentences.append(_sentence(ROUTINE[digest[8] % len(ROUTINE)], digest))
    return " ".join(sentences)


def build_record(fields: dict[str, Any]) -> Record:
    """The maintenance record a task's fields describe, built from nothing but those fields.

    ``fields`` holds ``seed``, ``target_characters`` (the approximate size of the whole record),
    ``sections`` (how many parts, the summary included), ``evidence_section`` (0 puts the incident
    entry in the summary), ``summary_points`` (whether a summary without the entry names the day
    it was logged, which the staged arm's first request relies on) and ``incident`` (a key of
    ``INCIDENTS``). The same fields always give
    the same text, so the replay key of every request follows from the fields alone.
    """
    seed, target = fields["seed"], fields["target_characters"]
    count, where = fields["sections"], fields["evidence_section"]
    if not 2 <= count <= 12 or not 0 <= where < count:
        raise ValueError("a record has 2 to 12 sections and its entry must be in one of them")
    tag, entry = INCIDENTS[fields["incident"]]
    if where == 0:
        summary: tuple[str, ...] = ("Summary for the period on Line 3.", entry)
        evidence = (0, 1)
    elif fields["summary_points"]:
        summary = (
            "Summary for the period on Line 3: routine operation apart from one equipment "
            f"entry, logged on day {where}. The shift logs, readings and notes are below.",
        )
        evidence = (-1, -1)
    else:
        summary = (
            "Summary for the period on Line 3: routine operation, with the shift logs, "
            "readings and notes in the sections below.",
        )
        evidence = (-1, -1)
    sections = [Section(SUMMARY, "Summary", summary)]
    per_section = max(400, (target - sum(len(p) for p in summary)) // (count - 1))
    for number in range(1, count):
        digest = _digest(seed, "heading", number)
        heading = f"{HEADING_KINDS[digest[0] % len(HEADING_KINDS)]}, day {number}"
        paragraphs, size, index = [], 0, 0
        while size < per_section:
            paragraphs.append(_paragraph(seed, number, index))
            size += len(paragraphs[-1]) + 2
            index += 1
        if number == where:
            position = round(0.6 * len(paragraphs))
            paragraphs.insert(position, entry)
            evidence = (number, position)
        sections.append(Section(f"s{number:02d}", heading, tuple(paragraphs)))
    return Record(tuple(sections), evidence, tag)


def keyword_score(text: str) -> int:
    """How many distinct ``QUERY_TERMS`` words a paragraph contains."""
    return len(set(re.findall(r"[a-z]+", text.lower())) & QUERY_TERMS)


def retrieve(record: Record, k: int = TOP_K) -> list[tuple[int, int, str]]:
    """The ``k`` paragraphs with the highest keyword score, as ``(section, paragraph, text)``.

    Ties go to the earlier paragraph, and a paragraph that scores zero is never retrieved, so
    the result can be shorter than ``k``. Deterministic: no embedding and no model call.
    """
    scored = [
        (keyword_score(text), s, p, text)
        for s, section in enumerate(record.sections)
        for p, text in enumerate(section.paragraphs)
    ]
    ranked = sorted((item for item in scored if item[0] > 0), key=lambda t: (-t[0], t[1], t[2]))
    return [(s, p, text) for _score, s, p, text in ranked[:k]]


def panel(fields: dict[str, Any]) -> tuple[str, dict[str, dict[str, str]]]:
    """The control-panel image's reference and its asset, loaded from the recipe folder."""
    asset = image_asset(fields["panel"], root=ROOT)
    reference = image_reference(asset)
    return reference, {reference: asset}


def decision_questions() -> dict[str, Any]:
    """The five questions every arm's deciding request asks, worded the same for every arm.

    They are independent of one another, so they share one request. ``panel_shows`` is the
    presence check the Box needs: a returned rectangle never proves the target is there.
    """
    return {
        "cause": Choice(
            instructions=(
                "The `maintenance_record` describes a component that failed. Which kind of cause "
                "does it give for that failure?"
            ),
            criteria=dict(CAUSES),
        ),
        "isolated": Noul(
            instructions=(
                "The `maintenance_record` states that the component that failed was isolated "
                "(locked out, tagged or taken out of service) before anyone worked on it."
            )
        ),
        "severity": Score(
            instructions="How much did the failure in the `maintenance_record` affect production?",
            criteria=list(SEVERITY),
        ),
        "panel_shows": Noul(
            instructions=(
                "The `control_panel` image shows a component labelled with the tag that the "
                "`maintenance_record` gives for the component that failed."
            )
        ),
        "component": Box(
            instructions=(
                "On the `control_panel` image, the component labelled with the tag that the "
                "`maintenance_record` gives for the component that failed: its tag plate and "
                "symbol together."
            )
        ),
    }


def section_question(record: Record) -> Choice:
    """The staged arm's first question: which part of the record holds the incident entry.

    The options come from the record's own section identifiers and headings, so the answer can
    only name a part that exists.
    """
    criteria = {
        SUMMARY: "The summary in the state already describes the component that failed.",
        **{section.ident: section.heading for section in record.sections[1:]},
    }
    return Choice(
        instructions=(
            "Which part of the `maintenance_record` most likely holds the entry about a "
            "component that failed? Only the summary and the section headings are in the state."
        ),
        criteria=criteria,
    )


@dataclass(frozen=True)
class Request:
    """One request as Python built it: what it sends, the questions it asks, its images."""

    state: dict[str, Any]
    questions: dict[str, Any]
    assets: dict[str, dict[str, str]]


def full_request(fields: dict[str, Any]) -> Request:
    """The full-context arm: the whole record, deliberately, plus the panel image.

    This arm sends material unrelated to the decision on purpose, because sending the whole
    record is what it compares (the README names the exception to the state-size rule).
    """
    reference, assets = panel(fields)
    state = {"maintenance_record": build_record(fields).text, "control_panel": reference}
    return Request(state, decision_questions(), assets)


def retrieved_request(fields: dict[str, Any]) -> Request:
    """The retrieved arm: only the paragraphs ``retrieve`` picks, in record order."""
    reference, assets = panel(fields)
    picked = sorted(retrieve(build_record(fields)))
    state = {
        "maintenance_record": [text for _s, _p, text in picked],
        "control_panel": reference,
    }
    return Request(state, decision_questions(), assets)


def staged_first_request(fields: dict[str, Any]) -> Request:
    """The staged arm's first request: the summary, the headings, which part, and the decisions.

    The decision questions can be built before the section answer, so they go in this request
    too; Python keeps their answers only when the answer is that the summary holds the entry.
    """
    record = build_record(fields)
    reference, assets = panel(fields)
    state = {
        "maintenance_record": {
            "summary": "\n\n".join(record.sections[0].paragraphs),
            "section_headings": {s.ident: s.heading for s in record.sections[1:]},
        },
        "control_panel": reference,
    }
    return Request(state, {"section": section_question(record), **decision_questions()}, assets)


def staged_second_request(fields: dict[str, Any], section: str) -> Request:
    """The staged arm's dependent request: only the section the first answer named.

    Python cannot build this state until it has that answer, which is why it is a second
    request rather than another question in the first.
    """
    if section == SUMMARY:
        raise ValueError("the summary needs no second request")
    part = build_record(fields).section(section)
    reference, assets = panel(fields)
    state = {
        "maintenance_record": {"heading": part.heading, "text": "\n\n".join(part.paragraphs)},
        "control_panel": reference,
    }
    return Request(state, decision_questions(), assets)


def requests_for(fields: dict[str, Any], arm: str, section: str | None = None) -> list[Request]:
    """Every request one arm sends for one task, given the staged arm's section answer."""
    if arm == "full":
        return [full_request(fields)]
    if arm == "retrieved":
        return [retrieved_request(fields)]
    if arm != "staged":
        raise ValueError(f"unknown arm {arm!r}")
    first = staged_first_request(fields)
    if section is None or section == SUMMARY:
        return [first]
    return [first, staged_second_request(fields, section)]


def evidence_sent(fields: dict[str, Any], request: Request) -> bool:
    """Whether the incident entry's paragraph is somewhere in what the request sends."""
    entry = build_record(fields).evidence_text
    sent = request.state["maintenance_record"]
    if isinstance(sent, str):
        return entry in sent
    if isinstance(sent, list):
        return entry in sent
    return any(isinstance(value, str) and entry in value for value in sent.values())


@dataclass(frozen=True)
class ArmRun:
    """What one arm sent and got back for one task."""

    arm: str
    requests: tuple[Request, ...]
    results: tuple[Any, ...]
    picked: str | None = None  # the staged arm's section answer

    @property
    def answers(self) -> dict[str, Any]:
        """The decision answers Python uses: those of the arm's last request."""
        final = self.results[-1].answers
        return {name: final[name] for name in decision_questions()}


def decide(backend: Any, request: Request) -> Any:
    """Check the aggregate image size, then send the request through the backend once."""
    preflight_image_request(image_request_profile(request.state, request.questions, request.assets))
    return backend.decide(request.state, request.questions, assets=request.assets)


def run_arm(backend: Any, fields: dict[str, Any], arm: str) -> ArmRun:
    """Ask one task's five questions the way ``arm`` builds its context."""
    if arm != "staged":
        (request,) = requests_for(fields, arm)
        return ArmRun(arm, (request,), (decide(backend, request),))
    first = staged_first_request(fields)
    first_result = decide(backend, first)
    picked = first_result.answers["section"].choice
    if picked == SUMMARY:
        return ArmRun(arm, (first,), (first_result,), picked)
    second = staged_second_request(fields, picked)
    return ArmRun(arm, (first, second), (first_result, decide(backend, second)), picked)


@dataclass(frozen=True)
class Policy:
    """One arm's frozen confidence gates, each chosen on validation."""

    cause: float
    isolated: float
    severity: float
    presence: float
    box: float

    def __post_init__(self):
        for name in ("cause", "isolated", "severity", "presence", "box"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} threshold must be between 0 and 1, got {value!r}")


@dataclass(frozen=True)
class Localized:
    """What Python decided about the panel: a rectangle, an absence, or a review."""

    kind: str
    box: dict[str, float] | None
    reason: str

    @property
    def outcome(self) -> tuple[str, dict[str, float] | None]:
        """The pair ``jev_cookbook.vision.localization_report`` takes for this task."""
        return (self.kind, self.box)


def locate(
    presence: Any, location: Any, presence_threshold: float, box_threshold: float
) -> Localized:
    """Accept a rectangle only when a confident presence answer says the tag is on the panel.

    A presence answer below ``presence_threshold`` goes to review, never to absent. A probability
    of yes at or below one half means absent, and the rectangle is ignored. A present tag is
    located only when its rectangle carries a confidence of at least ``box_threshold``.
    """
    for name, value in (
        ("presence_threshold", presence_threshold),
        ("box_threshold", box_threshold),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value!r}")
    if noul_confidence([presence.noul])[0] < presence_threshold:
        return Localized(REVIEW, None, GATED)
    if presence.noul <= 0.5:
        return Localized(ABSENT, None, "the presence answer is no")
    confidence = box_confidence(location)
    if confidence is None:
        return Localized(REVIEW, None, "the rectangle has no confidence")
    if confidence < box_threshold:
        return Localized(REVIEW, None, GATED)
    return Localized(LOCATED, normalized_box(location), "confident rectangle")


@dataclass(frozen=True)
class Decided:
    """One task's decisions under a frozen policy; ``REVIEW`` where a gate held one back."""

    cause: str
    isolated: bool | str
    severity: int | str
    location: Localized
    reasons: dict[str, str] = field(default_factory=dict)


def isolated_outcome(answer: Any, threshold: float) -> bool | str:
    """The isolation decision: ``REVIEW`` below the frozen gate, else whether yes is above half.

    The gate is the Noul confidence ``|2p - 1|``, so it is a band around one half: it can hold
    back a weak yes and a weak no alike, and a review is never read as either."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold!r}")
    if noul_confidence([answer.noul])[0] < threshold:
        return REVIEW
    return answer.noul > 0.5


def decide_task(answers: dict[str, Any], policy: Policy) -> Decided:
    """Apply one arm's frozen gates to its answers. The rule holds whatever the model answers."""
    reasons = {}
    cause = answers["cause"].choice
    if answers["cause"].confidence < policy.cause:
        cause, reasons["cause"] = REVIEW, GATED
    isolated = isolated_outcome(answers["isolated"], policy.isolated)
    if isolated == REVIEW:
        reasons["isolated"] = GATED
    severity: int | str = score_level(answers["severity"])
    if answers["severity"].confidence < policy.severity:
        severity, reasons["severity"] = REVIEW, GATED
    location = locate(answers["panel_shows"], answers["component"], policy.presence, policy.box)
    if location.kind == REVIEW:
        reasons["component"] = location.reason
    return Decided(cause, isolated, severity, location, reasons)


def select_policy(tasks, runs, labels, min_coverage: float = 0.5) -> Policy:
    """Freeze one arm's five gates on its validation answers.

    ``runs`` maps a task id to that arm's ``ArmRun``. Each gate keeps at least ``min_coverage``
    of its validation answers and, among the thresholds that do, has the highest accuracy on
    what it answers. The Box gate is chosen last, over the rectangles the frozen presence gate
    lets through on tasks whose tag really is on the panel.
    """
    if not tasks or any(task.split != "validation" for task in tasks):
        raise ValueError("policies are chosen on validation examples only")
    rows = [(runs[task.id].answers, labels[task.id]) for task in tasks]

    def gate(correct, confidence):
        return select_confidence_threshold(correct, confidence, min_coverage=min_coverage)

    cause = gate(
        [a["cause"].choice == g["cause"] for a, g in rows],
        [a["cause"].confidence for a, _ in rows],
    )
    isolated = gate(
        [(a["isolated"].noul > 0.5) == g["isolated"] for a, g in rows],
        noul_confidence([a["isolated"].noul for a, _ in rows]),
    )
    severity = gate(
        [score_level(a["severity"]) == g["severity"] for a, g in rows],
        [a["severity"].confidence for a, _ in rows],
    )
    presence = gate(
        [(a["panel_shows"].noul > 0.5) == g["panel_shows"] for a, g in rows],
        noul_confidence([a["panel_shows"].noul for a, _ in rows]),
    )
    eligible = [
        (box_iou(a["component"].box, gold_box(g["component"])) >= IOU_TARGET, confidence)
        for a, g in rows
        if g["panel_shows"]
        and locate(a["panel_shows"], a["component"], presence, 0.0).kind == LOCATED
        and (confidence := box_confidence(a["component"])) is not None
    ]
    if not eligible:
        raise ValueError(
            "no validation rectangle passes the presence gate; cannot freeze a Box gate"
        )
    box = gate([ok for ok, _ in eligible], [c for _, c in eligible])
    return Policy(cause, isolated, severity, presence, box)


def _selective(accepted, correct) -> dict[str, Any]:
    report = evaluate_outcomes(accepted, correct)
    return {
        "N": len(correct),
        "answered": report.n_answered,
        "reviewed": len(correct) - report.n_answered,
        "coverage": report.coverage,
        "answered_accuracy": report.accuracy,
    }


def summarize(tasks, runs, decided, labels) -> dict[str, Any]:
    """Every figure for one arm on one split, with the denominators that go beside it.

    ``runs`` and ``decided`` map task ids to the arm's ``ArmRun`` and ``Decided``. Every task is
    in every denominator: a review stays a review, and an absent tag stays in the Box report.
    """
    gold = [labels[task.id] for task in tasks]
    answers = [runs[task.id].answers for task in tasks]
    outs = [decided[task.id] for task in tasks]
    cause = _selective(
        [o.cause != REVIEW for o in outs],
        [a["cause"].choice == g["cause"] for a, g in zip(answers, gold, strict=True)],
    )
    isolated = _selective(
        [o.isolated != REVIEW for o in outs],
        [(a["isolated"].noul > 0.5) == g["isolated"] for a, g in zip(answers, gold, strict=True)],
    )
    answered = [
        (g["severity"], a["severity"])
        for o, a, g in zip(outs, answers, gold, strict=True)
        if o.severity != REVIEW
    ]
    severity = {
        "N": len(tasks),
        "answered": len(answered),
        "reviewed": len(tasks) - len(answered),
        "exact_agreement": exact_agreement([g for g, _ in answered], [a for _, a in answered])
        if answered
        else None,
        "mean_absolute_error": mean_absolute_error(
            [g for g, _ in answered], [a for _, a in answered]
        )
        if answered
        else None,
    }
    spatial = localization_report(
        [g["component"] for g in gold], [o.location.outcome for o in outs], iou_threshold=IOU_TARGET
    )
    return {"cause": cause, "isolated": isolated, "severity": severity, "component": spatial}


def evidence_reach(tasks, runs) -> int:
    """How many of ``tasks`` had the incident entry in the request that the arm decided on."""
    return sum(evidence_sent(task.fields, runs[task.id].requests[-1]) for task in tasks)


def resources(tasks, runs) -> dict[str, int]:
    """What one arm sent over ``tasks``: requests, image copies, characters and UTF-8 bytes.

    Characters and bytes come from ``vision.context_size`` and are counted on this machine.
    They are not tokens: a token count exists only as the ``usage`` of a recorded response.
    """
    totals = {"requests": 0, "image_copies": 0, "characters": 0, "utf8_bytes": 0}
    for task in tasks:
        for request in runs[task.id].requests:
            size = context_size(request.state, request.questions)
            profile = image_request_profile(request.state, request.questions, request.assets)
            totals["requests"] += 1
            totals["image_copies"] += profile.copies
            totals["characters"] += size["characters"]
            totals["utf8_bytes"] += size["utf8_bytes"]
    return totals


def accounting_row(label: str, tasks, runs, mode: str) -> dict[str, Any]:
    """One arm's row for ``vision.comparison_table``: what it sent, and what the API reported.

    Characters and bytes are counted here. In a synthetic or scripted run ``run_record`` leaves
    the model, tokens, latency and cost empty, which the table prints as "not measured". In a
    recorded or live run the tokens are the sum of what every response of the arm reported
    (empty if any response reported none), and latency and cost stay empty: this notebook reads
    no timing and computes no price.
    """
    results = [result for task in tasks for result in runs[task.id].results]
    size = resources(tasks, runs)
    base = {"label": label, "characters": size["characters"], "utf8_bytes": size["utf8_bytes"]}
    if mode in ("synthetic", "scripted"):
        return {**base, **run_record(results[0], mode=mode, n=len(tasks))}
    rows = [run_record(result, mode=mode) for result in results]
    models = {row["model"] for row in rows}
    if len(models) != 1:
        raise ValueError(f"arm {label!r} was answered by more than one model: {sorted(models)}")
    usage = sum_usage(result.usage for result in results)
    row = {
        **base,
        "mode": mode,
        "model": models.pop(),
        "input_tokens": None if usage.requests_missing_input else usage.input_tokens,
        "output_tokens": None if usage.requests_missing_output else usage.output_tokens,
        "latency_seconds": None,
        "cost_usd": None,
        "n": len(tasks),
    }
    dates = {result.recorded_date for result in results} - {None}
    if mode == "recorded":
        if len(dates) != 1:
            raise ValueError(f"arm {label!r} was recorded on {sorted(dates)}, not on one date")
        row["capture_date"] = dates.pop()
    return row


def largest_request(tasks, runs) -> dict[str, int]:
    """The largest single request one arm sent, in characters and UTF-8 bytes."""
    sizes = [
        context_size(request.state, request.questions)
        for task in tasks
        for request in runs[task.id].requests
    ]
    return max(sizes, key=lambda size: size["characters"])


def open_image(path: str) -> Image.Image:
    """The image at ``path`` (relative to the recipe) as an RGB Pillow image to draw on."""
    with Image.open(resolve_asset_path(path, root=ROOT)) as picture:
        return picture.convert("RGB")


def png_bytes(image: Image.Image) -> bytes:
    """``image`` as PNG bytes, for ``IPython.display.Image(data=..., format="png")``."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
