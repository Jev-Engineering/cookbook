"""Write fixtures/inputs.jsonl, labels.jsonl and responses.json for recipe 53.

    python build_fixtures.py          # from anywhere; it writes next to this file
    python build_fixtures.py --force  # also overwrite a responses.json holding a recorded answer

Every response is synthetic and deliberately imperfect: include some wrong answers and the
hard cases the use case names. See docs/fixtures.md and recipes/_template/build_fixtures.py.

Generating inputs and labels is kept separate from generating responses, on purpose: once
responses.json holds even one recorded answer (provenance "recorded", captured from a real Jev
call), running this script again must not silently replace it with a synthetic probability.
inputs.jsonl and labels.jsonl are always rewritten from ROWS, because neither ever holds a
model's answer; responses.json is rewritten only when it does not yet exist, holds only
synthetic answers, or --force is given.
"""

import argparse
import hashlib
import json
from pathlib import Path

from jev_cookbook import (
    DecisionResult,
    NoulAnswer,
    Provenance,
    ScoreAnswer,
    dump_responses,
    load_helpers,
    replay_key,
)

HERE = Path(__file__).resolve().parent
helpers = load_helpers(HERE)
# External proposal artifact, supplied as fixture input on every row. These are
# recipe35's published six feature definitions, plus a proposed rubric feature.
# No model or notebook invents a candidate. The text and labels below are new.
DEFINITIONS = {
    "mentions_price": {
        "type": "noul",
        "instructions": "The feedback mentions a specific price, fee, charge, subscription cost, or billing amount.",
    },
    "expresses_frustration": {
        "type": "noul",
        "instructions": "The feedback expresses frustration, anger, or strong disappointment with the product or service.",
    },
    "requests_refund_or_cancellation": {
        "type": "noul",
        "instructions": "The feedback explicitly asks for a refund, a credit, or to cancel the subscription.",
    },
    "mentions_competitor": {
        "type": "noul",
        "instructions": "The feedback names, or clearly and specifically identifies, a competing product or service.",
    },
    "reports_technical_issue": {
        "type": "noul",
        "instructions": "The feedback reports a bug, a crash, an error message, or something not working as expected.",
    },
    "expresses_satisfaction": {
        "type": "noul",
        "instructions": "The feedback expresses satisfaction, praise, or a positive experience with the product.",
    },
    "detail": {
        "type": "score",
        "instructions": "How specific are the procedural details in the feedback?",
        "criteria": [
            "No procedural details: no concrete navigation step, control name, or exact sequence.",
            "Partial procedural details: a concrete control or navigation step, without an exact sequence.",
            "Precise procedural details: an exact ordered sequence with named controls or steps.",
        ],
    },
}
QUESTIONS = helpers.build_questions(DEFINITIONS)

# (id, split, fields, gold label or None for a demo example, how the stored answer is written)
FRAGMENTS = (
    "The subscription invoice lists a $17 charge.",
    "I am angry and deeply disappointed with the service.",
    "Please cancel my subscription and refund the remainder.",
    "The competing application PaperComet is another option I am considering.",
    "The application displays an unexpected error instead of opening the document.",
    "I appreciate the product and am satisfied with the helpful support.",
)

TRAIN_FRAGMENTS = (
    "The quarterly tariff on my receipt is $26.",
    "I feel deeply irritated by the service and let down by the experience.",
    "Terminate this plan and repay the unused portion, please.",
    "A competing editor named GridMarten is on my shortlist.",
    "The editor exits unexpectedly before my work is saved.",
    "The product has been useful and I am happy with the assistance I received.",
)


def make_train_rows():
    """Independently authored desktop comments, crossing both Score endpoints.

    Correct response pools are fixed synthetic controls. They are distinct raw
    observations from validation/test, while preserving the intended bit mapping.
    """
    rows = []
    for mask in range(64):
        bits = tuple(bool(mask & (1 << j)) for j in range(6))
        for detail in (False, True):
            body = ["I am describing a desktop editing session."]
            body.extend(TRAIN_FRAGMENTS[j] for j in (2, 5, 0, 3, 1, 4) if bits[j])
            body.append(
                "Open Menu, choose Appearance, then select Text Size and confirm Large."
                if detail
                else "I have only general impressions to add, without navigation details."
            )
            yes = (0.91, 0.94, 0.92, 0.96, 0.93, 0.95)
            no = (0.02, 0.08, 0.05, 0.03, 0.07, 0.04)
            probabilities = tuple(yes[j] if bit else no[j] for j, bit in enumerate(bits))
            score = (0.03, 0.09, 0.88) if detail else (0.88, 0.09, 0.03)
            fields = {"text": " ".join(body), "candidate_features": DEFINITIONS}
            label = {
                "features": dict(zip(helpers.FEATURE35, bits, strict=True)),
                "detail": 2 if detail else 0,
                "follow_up": sum(int(bit) for bit in bits) + int(detail) >= 4,
            }
            rows.append(
                (f"tr{mask:02d}{int(detail)}", "train", fields, label, (probabilities, score))
            )
    return rows


# Separately authored held-out wording and fixed controls. None of these schedules
# is chosen by the validation search or adjusted from held-out metric results.
TEST_FRAGMENTS = (
    "My renewal receipt shows that the weekly plan costs $33.",
    "The service has left me furious; the experience is extremely disappointing.",
    "End my membership, please, and return the unused credit to me.",
    "I might move to the rival workspace called ChartBadger.",
    "Saving a draft fails with an error dialog, and the draft never appears in the library.",
    "The product suits my work and I am pleased with the support team's help.",
)
TEST_NOUL_ERROR_MASKS = (12, 18, 25, 34, 45, 52)
TEST_TARGET_EXCEPTIONS = frozenset((10, 37, 58))
TEST_SCORE_ERROR_MASKS = frozenset((6, 11))


def make_test_rows():
    """All truth combinations, with a separate text/detail/error/exception design.

    Gold detail is the exclusive-or of mask bits one and three. Response pools,
    wrong readings and target exceptions are fixed independently of validation.
    This corrects a synthetic harness design; it is not a new blinded study.
    """
    rows = []
    for mask in range(64):
        bits = tuple(bool(mask & (1 << j)) for j in range(6))
        detail = bool(mask & 2) != bool(mask & 8)
        body = ["I used the tablet workspace during the evening shift."]
        # Different discourse order as well as new content, rather than a renamed
        # opening sentence around validation's exact body.
        body.extend(TEST_FRAGMENTS[j] for j in (4, 0, 5, 2, 1, 3) if bits[j])
        body.append(
            "Choose Tools, then Preferences, then Display; finish by selecting Wide."
            if detail
            else "I have no navigation sequence to describe in this comment."
        )
        target = sum(int(bit) for bit in bits) + int(detail) >= 4
        if mask in TEST_TARGET_EXCEPTIONS:
            target = not target
        yes = (0.94, 0.93, 0.96, 0.95, 0.92, 0.97)
        no = (0.04, 0.07, 0.03, 0.05, 0.08, 0.06)
        probabilities = [yes[j] if bit else no[j] for j, bit in enumerate(bits)]
        for j, wrong_mask in enumerate(TEST_NOUL_ERROR_MASKS):
            if mask == wrong_mask:
                probabilities[j] = no[j] if bits[j] else yes[j]
        if mask == 7:
            probabilities[0] = 0.48  # an uncertain true proposition read below its cut
        score_probabilities = (0.04, 0.12, 0.84) if detail else (0.82, 0.14, 0.04)
        if mask in TEST_SCORE_ERROR_MASKS:
            score_probabilities = (0.74, 0.18, 0.08) if detail else (0.08, 0.18, 0.74)
        fields = {"text": " ".join(body), "candidate_features": DEFINITIONS}
        label = {
            "features": dict(zip(helpers.FEATURE35, bits, strict=True)),
            "detail": 2 if detail else 0,
            "follow_up": target,
        }
        rows.append(
            (
                f"t{mask:02d}{int(detail)}",
                "test",
                fields,
                label,
                (tuple(probabilities), score_probabilities),
            )
        )
    return rows


def make_rows():
    """Factorial synthetic controls, not a sampled customer population.

    Train crosses six binary propositions with both rubric endpoints. Validation
    alternates detail endpoints by mask parity; test has its own fixed design.
    Every Noul combination is admitted: praise and frustration can concern
    different aspects. The artificial target is a majority of these seven authored
    bits, with deliberately exceptional annotations in the scored splits. This
    construction makes all seven features potentially useful; it is not evidence
    that these features predict real follow-up needs.
    """
    rows = make_train_rows()
    for split, prefix, opening in (("validation", "v", "A note about the summer edition."),):
        for mask in range(64):
            bits = tuple(bool(mask & (1 << j)) for j in range(6))
            details = (False, True) if split == "train" else (bool(mask % 2),)
            for detail in details:
                ident = f"{prefix}{mask:02d}{int(detail)}"
                body = [opening, *(text for text, bit in zip(FRAGMENTS, bits, strict=True) if bit)]
                body.append(
                    "First open Settings; next choose Layout; finally select Compact."
                    if detail
                    else "This is general feedback without procedural details."
                )
                features = dict(zip(helpers.FEATURE35, bits, strict=True))
                target = sum(int(bit) for bit in bits) + int(detail) >= 4
                if split != "train" and mask == 63:
                    target = not target  # exception: target is deliberately imperfect
                probabilities = [0.9 if bit else 0.1 for bit in bits]
                if split != "train" and mask in range(6):
                    probabilities[mask] = 1 - probabilities[mask]  # each Noul wrong once
                if split != "train" and mask in (0, 1, 62):
                    # Two low false readings and one low true reading. F1 prefers
                    # excluding this cluster, so the pooled uncertainty diagnostic
                    # has a genuine wrong low-certainty answer to send to review.
                    probabilities[1] = 0.51
                if split != "train" and mask == 4:
                    probabilities[1] = 0.9  # confident error for this proposition
                score_probabilities = (0.05, 0.1, 0.85) if detail else (0.85, 0.1, 0.05)
                if split != "train" and mask == 61:
                    score_probabilities = (0.6, 0.3, 0.1)  # wrong high-detail reading
                fields = {"text": " ".join(body), "candidate_features": DEFINITIONS}
                label = {"features": features, "detail": 2 if detail else 0, "follow_up": target}
                rows.append(
                    (ident, split, fields, label, (tuple(probabilities), score_probabilities))
                )
    return rows + make_test_rows()


ROWS = make_rows()


def answers_for(spec, provenance: Provenance):
    """Typed independent answers, all synthetic; no inference is performed here."""
    probabilities, score_probabilities = spec
    answers = {
        name: NoulAnswer(p, provenance)
        for name, p in zip(helpers.FEATURE35, probabilities, strict=True)
    }
    answers["detail"] = ScoreAnswer.from_probabilities(
        score_probabilities, DEFINITIONS["detail"]["criteria"], provenance
    )
    return answers


def write_split_index(inputs, labels):
    """Describe contiguous byte spans so selection never loads held-out examples."""
    index = {
        split: {"count": sum(int(r["split"] == split) for r in inputs)}
        for split in ("train", "validation", "test")
    }
    split_of = {r["id"]: r["split"] for r in inputs}
    for filename, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        start = 0
        for split in index:
            data = "".join(
                json.dumps(row) + "\n" for row in rows if split_of[row["id"]] == split
            ).encode("utf-8")
            index[split][filename] = {
                "start": start,
                "length": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            start += len(data)
    (HERE / "split_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def build_inputs_and_labels(rows):
    """``(inputs, labels)`` from ``rows``. Neither ever holds a model's answer, so both are
    always safe to regenerate, even after ``responses.json`` has been recorded."""
    inputs, labels = [], []
    for ident, split, fields, label, _spec in rows:
        key = replay_key(helpers.build_state(fields), QUESTIONS)
        inputs.append({"id": ident, "split": split, "fields": fields, "replay_keys": [key]})
        if label is not None:
            labels.append({"id": ident, "label": label})
    return inputs, labels


def build_responses(rows):
    """``{replay_key: stored response}`` from ``rows``. Always synthetic: this script never
    calls Jev, so it can never produce a recorded response."""
    responses = {}
    for _ident, _split, fields, _label, spec in rows:
        key = replay_key(helpers.build_state(fields), QUESTIONS)
        answers = answers_for(spec, Provenance.synthetic())
        responses[key] = DecisionResult(answers, "synthetic").to_dict()
    return responses


def _unique_object(pairs):
    """Reject duplicate metadata or replay keys instead of silently discarding evidence."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key in existing response evidence")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("non-JSON numeric constant in existing response evidence")


def _read_response_object(path):
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def _requires_force(path: Path) -> bool:
    """Only positively established nonempty synthetic evidence permits ordinary replacement.

    A missing file needs no override. Existing malformed, undecodable, unreadable or
    contradictory evidence remains protected, including duplicate keys at any depth.
    The public typed-result parser validates provenance instead of trusting model alone.
    This guards responses only; main still rewrites inputs/labels before a refusal.
    """
    try:
        data = _read_response_object(path)
    except FileNotFoundError:
        # An existing dangling link or a path whose status cannot be checked is unknown.
        try:
            path.lstat()
        except FileNotFoundError:
            return False
        except OSError:
            return True
        return True
    except (OSError, UnicodeError, ValueError, RecursionError):
        return True
    if not isinstance(data, dict) or not data:
        return True
    for key, entry in data.items():
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            return True
        if not isinstance(entry, dict):
            return True
        # The public answer parser accepts mappings and iterable pairs. Preserve raw
        # JSON evidence before that normalization could collapse duplicate pair entries.
        answers = entry.get("answers")
        if not isinstance(answers, dict) or not answers:
            return True
        for answer in answers.values():
            if not isinstance(answer, dict):
                return True
            provenance = answer.get("provenance")
            if not isinstance(provenance, dict) or provenance.get("source") != "synthetic":
                return True
        try:
            response = DecisionResult.from_dict(entry)
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            return True
        if response.model != "synthetic" or response.source != "synthetic":
            return True
    return False


def _unresolved_keys(inputs, responses_file: Path) -> list[str]:
    """Diagnostic only: unknown evidence never weakens the preservation decision."""
    try:
        data = _read_response_object(responses_file)
    except (OSError, UnicodeError, ValueError, RecursionError):
        return []
    if not isinstance(data, dict):
        return []
    return [key for row in inputs for key in row["replay_keys"] if key not in data]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write this recipe's fixtures/.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite responses.json even if it holds a recorded (non-synthetic) answer",
    )
    args = parser.parse_args()
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    inputs, labels = build_inputs_and_labels(ROWS)
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    write_split_index(inputs, labels)
    responses_file = folder / "responses.json"
    if not args.force and _requires_force(responses_file):
        message = (
            f"refusing to overwrite {responses_file}: it holds recorded or unverified response evidence "
            "(pass --force to overwrite it anyway)"
        )
        if _unresolved_keys(inputs, responses_file):
            message += (
                "\ninputs.jsonl and labels.jsonl above were rewritten from ROWS; "
                "responses.json was not, and at least one of the keys the rewritten inputs "
                "ask for is missing from it. The three files are desynchronised until you "
                "--force a rewrite or record the missing answers."
            )
        raise SystemExit(message)
    responses = build_responses(ROWS)
    # dump_responses is the serialization the recorder writes with (top-level keys sorted, each
    # response keeping the field order DecisionResult.to_dict() emits), so a recording's diff
    # stays limited to the values that actually changed.
    responses_file.write_text(dump_responses(responses), encoding="utf-8", newline="\n")
    print(f"wrote {len(inputs)} examples, {len(labels)} labels, {len(responses)} responses")


if __name__ == "__main__":
    main()
