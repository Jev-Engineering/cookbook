"""Current image, audit, composition and simulated-evidence contracts; offline only."""

import copy
import hashlib
import importlib.util
import io
import itertools
import json
from pathlib import Path

import pytest
from PIL import Image

from jev_cookbook import AuditedBackend, get_backend, load_helpers
from jev_cookbook.accounting import load_budget, render_recipe_note
from jev_cookbook.fixtures import load_inputs, load_labels
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.synthetic_images import bytes_are_canonical
from jev_cookbook.vision import image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def builder():
    spec = importlib.util.spec_from_file_location(
        "recipe100_contract_builder", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replayed():
    backend = get_backend(fixtures=RECIPE / "fixtures" / "responses.json")
    results = {}
    for e in load_inputs(RECIPE):
        state, questions, assets = helpers.build_request(e.fields, RECIPE)
        results[e.id] = backend.decide(state, questions, assets=assets)
    return results


def test_gold_covers_every_truth_combination_and_every_tag_is_load_bearing():
    examples, labels = load_inputs(RECIPE), load_labels(RECIPE)
    module = builder()
    for split in ("validation", "test"):
        rows = [e for e in examples if e.split == split]
        combinations = {
            tuple(labels[e.id]["claims"][name] for name in helpers.CLAIMS) for e in rows
        }
        assert combinations == set(itertools.product((False, True), repeat=3))
        for name in helpers.CLAIMS:
            assert {labels[e.id]["claims"][name] for e in rows} == {True, False}
        assert {labels[e.id]["outcome"] for e in rows} == {helpers.HANDOFF, helpers.REVIEW}
    for row in module.ROWS:
        if row[6] is not None:
            bits = module.scene_bits(row[2], row[3])
            assert tuple(labels[row[0]]["claims"][name] for name in helpers.CLAIMS) == bits
            assert labels[row[0]]["reported"] == row[6]
            assert helpers.compose(module.fields_for(row), row[6], bits)[0] == row[7]
    # The same committed positive row is a load-bearing witness for every tag and the Choice.
    fields = next(e.fields for e in examples if e.id == "v01")
    assert helpers.compose(fields, helpers.COMPLETE, [True] * 3)[0] == helpers.HANDOFF
    for index in range(3):
        mutated = [True] * 3
        mutated[index] = False
        assert helpers.compose(fields, helpers.COMPLETE, mutated)[0] == helpers.REVIEW
    for option in (helpers.PARTIAL, helpers.FAILED, helpers.UNCLEAR):
        assert helpers.compose(fields, option, [True] * 3)[0] == helpers.REVIEW


def test_declared_manifest_reproduces_all_images_and_splits_use_distinct_images():
    module = builder()
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text())
    examples = load_inputs(RECIPE)
    listed = [entry["path"] for entry in manifest["assets"]]
    assert len(set(listed)) == len(listed)
    assert set(listed) == {e.fields["screenshot"] for e in examples}
    assert set(listed) == {
        p.relative_to(RECIPE).as_posix() for p in (RECIPE / "assets").rglob("*") if p.is_file()
    }
    pixels = {}
    for entry in manifest["assets"]:
        committed = (RECIPE / entry["path"]).read_bytes()
        assert hashlib.sha256(committed).hexdigest() == entry["sha256"]
        # Read the format from the committed bytes. Pillow reports 16-bit RGB as mode "RGB" too,
        # so the mode check below cannot tell it from 8-bit. IHDR holds the bit depth at byte 24
        # and the colour type at byte 25, whichever encoder wrote the file.
        assert committed[12:16] == b"IHDR"
        assert (committed[24], committed[25]) == (8, 2), "committed PNG is not 8-bit RGB"
        regenerated = module.draw_scene(**entry["parameters"])
        with Image.open(RECIPE / entry["path"]) as image:
            assert image.format == "PNG" and image.mode == "RGB"
            assert image.size == (entry["width"], entry["height"]) == regenerated.size
            assert image.tobytes() == regenerated.tobytes()
            pixels[entry["path"]] = image.tobytes()
        if bytes_are_canonical():
            buffer = io.BytesIO()
            regenerated.save(buffer, format="PNG")
            assert buffer.getvalue() == committed
        assert entry["licence"] == "MIT"
        assert entry["attestations"] == {
            "synthetic": True,
            "real_photo": False,
            "real_brand": False,
            "real_person": False,
            "third_party_content": False,
        }
    validation = {pixels[e.fields["screenshot"]] for e in examples if e.split == "validation"}
    test = {pixels[e.fields["screenshot"]] for e in examples if e.split == "test"}
    assert validation.isdisjoint(test)


def test_once_per_example_audit_profiles_cache_and_budget_agree():
    backend = AuditedBackend(
        get_backend(fixtures=RECIPE / "fixtures" / "responses.json"), label="main"
    )
    session = helpers.RequestSession(backend)
    examples = load_inputs(RECIPE)
    profiles = []
    for e in examples:
        request = helpers.build_request(e.fields, RECIPE)
        state, questions, assets = request
        profiles.append(image_request_profile(state, questions, assets))
        assert session.decide(request) is session.decide(request)
    (budget,) = load_budget(RECIPE).backends
    audit = backend.audit()
    assert (
        session.attempts
        == audit["decide_calls"]
        == audit["distinct_requests"]
        == budget.requests
        == len(examples)
    )
    assert all(call["returned"] for call in audit["calls"])
    assert audit["profile_totals"] == dict(budget.profile)
    assert all(profile.copies == profile.distinct_assets == 1 for profile in profiles)
    assert all(profile.expanded_bytes == profile.distinct_bytes > 0 for profile in profiles)
    assert render_recipe_note(RECIPE) in (RECIPE / "README.md").read_text()


@pytest.mark.parametrize(
    "path", ("../outside.png", "/tmp/outside.png", "https://example.invalid/image.png")
)
def test_fixture_image_paths_are_confined(path):
    fields = copy.deepcopy(load_inputs(RECIPE)[0].fields)
    fields["screenshot"] = path
    with pytest.raises(ValueError):
        helpers.build_request(fields, RECIPE)


def test_request_preflight_counts_repeated_references_before_backend_use():
    fields = copy.deepcopy(load_inputs(RECIPE)[0].fields)
    state, questions, assets = helpers.build_request(fields, RECIPE)
    profile = image_request_profile(state, questions, assets)
    copies_over_limit = (32 * 1024 * 1024) // profile.distinct_bytes + 1
    fields["agent_report"] = state["screenshot"] * copies_over_limit
    with pytest.raises(ValueError, match="expanded"):
        helpers.build_request(fields, RECIPE)


def test_review_items_keep_every_answer_and_evidence_link():
    examples = {e.id: e for e in load_inputs(RECIPE)}
    results = replayed()
    queue, actions = ReviewQueue(), ActionLog()
    for ident in ("v02", "v08", "v10"):
        e = examples[ident]
        state, _questions, _assets = helpers.build_request(e.fields, RECIPE)
        routing = helpers.route(
            e.id, e.fields, results[e.id].answers, 0.4, 0.3, state["screenshot"]
        )
        helpers.dispatch(routing, results[e.id], queue, actions, e.fields)
    assert len(actions) == 0 and len(queue) == 3
    for row in queue.to_dicts():
        payload = row["item"]
        e = examples[payload["report"]]
        assert payload["agent_report"] == e.fields["agent_report"]
        assert payload["artifact"] == e.fields["request"]["artifact"]
        assert payload["revision"] == e.fields["request"]["revision"]
        assert set(payload["evidence_links"]) == {"reported", *helpers.CLAIMS}
        lines = payload["evidence_links"]["tool_complete"]["tool_lines"]
        assert [line["line"] for line in lines] == e.fields["tool_record"]["lines"]
        assert [line["pointer"] for line in lines] == [
            f"/tool_record/lines/{i}" for i in range(len(lines))
        ]
        for name in ("screen_complete", "artifact_matches"):
            assert payload["evidence_links"][name]["screenshot_path"] == e.fields["screenshot"]
        assert set(row["answer"]["answers"]) == {"reported", *helpers.CLAIMS}
    conflict = next(row for row in queue.to_dicts() if row["item"]["report"] == "v02")
    assert conflict["item"]["claim_support"] == {
        "screen_complete": True,
        "tool_complete": False,
        "artifact_matches": True,
    }
    assert conflict["reason"] == "the screenshot supports completion but the tool record does not"


def test_selection_reports_and_gate_effect_use_the_shipped_rule():
    examples, labels = load_inputs(RECIPE), load_labels(RECIPE)
    results = replayed()
    validation = [e for e in examples if e.split == "validation"]
    test = [e for e in examples if e.split == "test"]
    choice_threshold, claim_threshold = helpers.select_thresholds(validation, labels, results)
    assert 0 < choice_threshold < 1 and 0 < claim_threshold < 1
    # Test answers cannot change selection: it never reads them.
    without_test = {k: v for k, v in results.items() if not k.startswith("t")}
    assert helpers.select_thresholds(validation, labels, without_test) == (
        choice_threshold,
        claim_threshold,
    )
    with pytest.raises(ValueError, match="only validation"):
        helpers.select_thresholds(test, labels, results)
    with pytest.raises(ValueError, match="complete validation"):
        helpers.select_thresholds(validation[1:], labels, results)
    reports = helpers.claim_reports(test, labels, results, claim_threshold)
    for report in reports.values():
        assert report["N"] == report["gold_true"] + report["gold_false"] == len(test)
        assert report["gold_true"] > 0 and report["gold_false"] > 0
        assert report["answered"] + report["review"] == report["N"]
        assert report["coverage"] == report["answered"] / report["N"]
        assert report["review_rate"] == 1 - report["coverage"]
    routings = [
        helpers.route(
            e.id, e.fields, results[e.id].answers, choice_threshold, claim_threshold, "ref"
        )
        for e in test
    ]
    choice = helpers.choice_report(test, labels, results, routings)
    assert choice["N"] == len(test) == choice["answered"] + choice["review"]
    assert sum(choice["gold_counts"].values()) == len(test)
    # Both gates send at least one held-out report to review with the shared reason.
    gated = [r for r in routings if r.reason == "confidence below the threshold"]
    assert any(not r.choice_cleared for r in gated)
    assert any(r.choice_cleared and not r.claims_cleared for r in gated)
    rows = [
        helpers.gate_effect(e.fields, results[e.id].answers, choice_threshold, claim_threshold)
        for e in validation
    ]
    for index in range(len(helpers.CLAIMS)):
        assert all(row[index]["N_grid"] == 101 for row in rows)
        assert sum(row[index]["at_or_above_half"] for row in rows) > 0


def test_simulated_handoff_is_recorded_once_per_attempt_and_never_executed():
    examples = {e.id: e for e in load_inputs(RECIPE)}
    results = replayed()
    queue, actions = ReviewQueue(), ActionLog()
    for ident in ("d01", "d02"):
        e = examples[ident]
        routing = helpers.route(
            e.id,
            e.fields,
            results[e.id].answers,
            0.4,
            0.3,
            "ref",
            handed_off=helpers.handed_off(actions),
        )
        helpers.dispatch(routing, results[e.id], queue, actions, e.fields)
    records = helpers.simulation_records(queue, actions)
    (handoff,) = records["handoffs"]
    assert handoff["executed"] is False
    assert handoff["payload"]["report"] == "d01"
    assert handoff["payload"]["recipient"] == "export-analyzer"
    assert handoff["payload"]["action"] == "inspect_export"
    (review,) = records["reviews"]
    assert review["item"]["report"] == "d02"
    assert review["reason"] == "attempt was already handed off"
