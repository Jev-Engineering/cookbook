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

from jev_cookbook import AuditedBackend, NoulAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.accounting import load_budget, render_recipe_note
from jev_cookbook.fixtures import load_inputs, load_labels
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.synthetic_images import bytes_are_canonical
from jev_cookbook.vision import image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def builder():
    spec = importlib.util.spec_from_file_location(
        "recipe93_contract_builder", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answers(bits):
    return {
        name: NoulAnswer(float(bit), Provenance.synthetic())
        for name, bit in zip(helpers.CLAIMS, bits, strict=True)
    }


def test_generator_gold_covers_all_admitted_truths_and_propositions_affect_composition():
    examples, labels = load_inputs(RECIPE), load_labels(RECIPE)
    module = builder()
    for split in ("validation", "test"):
        rows = [e for e in examples if e.split == split]
        combinations = {
            tuple(labels[e.id]["claims"][name] for name in helpers.CLAIMS) for e in rows
        }
        assert combinations == set(itertools.product((False, True), repeat=4))
        controls = [e for e in rows if int(e.id[1:]) > 12]
        assert len(controls) == 10
        assert all(labels[e.id]["outcome"] == helpers.REVIEW for e in controls)
        for name in helpers.CLAIMS:
            assert {labels[e.id]["claims"][name] for e in rows} == {True, False}
    for row in module.ROWS:
        if row[5] is not None:
            assert tuple(
                labels[row[0]]["claims"][name] for name in helpers.CLAIMS
            ) == module.scene_bits(row[2])
            assert helpers.compose(module.fields_for(row), module.scene_bits(row[2]))[0] == row[6]
    # The same committed positive row is a load-bearing witness for all four tags.
    fields = next(e.fields for e in examples if e.id == "v01")
    original = [True] * 4
    assert helpers.compose(fields, original)[0] == helpers.SUPPORTED
    for index in range(4):
        mutated = original.copy()
        mutated[index] = False
        assert helpers.compose(fields, mutated)[0] == helpers.REVIEW


def test_declared_manifest_reproduces_all_images_and_original_images_stay_distinct():
    module = builder()
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text())
    examples = load_inputs(RECIPE)
    listed = [entry["path"] for entry in manifest["assets"]]
    assert len(set(listed)) == len(listed)
    assert set(listed) == {e.fields["screenshot"] for e in examples}
    assert set(listed) == {
        p.relative_to(RECIPE).as_posix() for p in (RECIPE / "assets").rglob("*") if p.is_file()
    }
    pixels_by_split = {}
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
            pixels_by_split[entry["path"]] = image.tobytes()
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
    validation = {
        pixels_by_split[e.fields["screenshot"]] for e in examples if e.split == "validation"
    }
    test = {pixels_by_split[e.fields["screenshot"]] for e in examples if e.split == "test"}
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
    with pytest.raises(ValueError):
        helpers.baseline(fields, RECIPE)


def test_review_queue_preserves_all_claim_evidence_and_log_conflict():
    examples = {e.id: e for e in load_inputs(RECIPE)}
    backend = get_backend(fixtures=RECIPE / "fixtures" / "responses.json")
    queue, actions = ReviewQueue(), ActionLog()
    for ident in ("v08", "v09", "v11"):
        e = examples[ident]
        state, questions, assets = helpers.build_request(e.fields, RECIPE)
        result = backend.decide(state, questions, assets=assets)
        routing = helpers.route(e.id, e.fields, result.answers, 0.68, state["screenshot"])
        helpers.dispatch(routing, result, queue, actions, e.fields)
    assert len(actions) == 0 and len(queue) == 3
    for row in queue.to_dicts():
        payload = row["item"]
        e = examples[payload["report"]]
        assert payload["description"] == e.fields["description"]
        assert payload["expected_behavior"] == e.fields["expected_behavior"]
        assert payload["capture_manifest"] == e.fields["capture_manifest"]
        assert payload["interaction"] == e.fields["interaction"]
        assert set(payload["evidence_links"]) == set(helpers.CLAIMS)
        for link in payload["evidence_links"].values():
            assert link["screenshot"] == payload["screenshot"]
            assert link["screenshot_path"] == e.fields["screenshot"]
            assert link["log_lines"] == [
                {"pointer": "/log_events/0", "line": e.fields["log_events"][0]}
            ]
        assert row["answer"]["answers"]
    conflict = next(row for row in queue.to_dicts() if row["item"]["report"] == "v08")
    assert conflict["item"]["symptom_support"]["error_visible"] is False
    assert conflict["item"]["symptom_support"]["log_failure"] is True


def test_claim_report_denominators_and_grid_effect_use_composition():
    examples, labels = load_inputs(RECIPE), load_labels(RECIPE)
    backend = get_backend(fixtures=RECIPE / "fixtures" / "responses.json")
    results = {}
    for e in examples:
        state, questions, assets = helpers.build_request(e.fields, RECIPE)
        results[e.id] = backend.decide(state, questions, assets=assets)
    validation = [e for e in examples if e.split == "validation"]
    gate = helpers.select_policy(validation, labels, results)
    # Coverage controls cannot change selection, even if their answers are replaced.
    changed = dict(results)
    for e in validation:
        if e.id not in helpers.SELECTION_IDS:
            changed[e.id] = None
    assert helpers.select_policy(validation, labels, changed) == gate
    reports = helpers.claim_reports(validation, labels, results, gate)
    for report in reports.values():
        assert report["N"] == report["gold_true"] + report["gold_false"] == len(validation)
        assert report["answered"] + report["review"] == report["N"]
        assert report["coverage"] == report["answered"] / report["N"]
        assert report["review_rate"] == 1 - report["coverage"]
    rows = [
        helpers.gate_effect(e.fields, results[e.id].answers, gate)
        for e in validation
        if e.id in helpers.SELECTION_IDS
    ]
    for index, name in enumerate(helpers.CLAIMS):
        assert sum(row[index]["at_or_above_half"] for row in rows) > 0
        below = sum(row[index]["below_half"] for row in rows)
        assert (below == 0) if name == "view_matches" else (below > 0)


def test_request_preflight_counts_repeated_references_before_backend_use():
    fields = copy.deepcopy(load_inputs(RECIPE)[0].fields)
    state, questions, assets = helpers.build_request(fields, RECIPE)
    profile = image_request_profile(state, questions, assets)
    copies_over_limit = (32 * 1024 * 1024) // profile.distinct_bytes + 1
    fields["description"] = state["screenshot"] * copies_over_limit
    with pytest.raises(ValueError, match="expanded"):
        helpers.build_request(fields, RECIPE)


def test_baseline_proposition_metrics_share_same_tags_as_composition():
    examples, labels = load_inputs(RECIPE), load_labels(RECIPE)
    test = [e for e in examples if e.split == "test"]
    for e in test:
        assert helpers.compose(
            e.fields, helpers.baseline_tags(e.fields, RECIPE)
        ) == helpers.baseline(e.fields, RECIPE)
    metrics = helpers.claim_reports(test, labels, None, 0.0, baseline=True, root=RECIPE)
    for name, row in metrics.items():
        correct = sum(
            helpers.baseline_tags(e.fields, RECIPE)[helpers.CLAIMS.index(name)]
            == labels[e.id]["claims"][name]
            for e in test
        )
        assert row["answered"] == row["N"] == len(test)
        assert row["review"] == 0
        assert row["raw_accuracy"] == row["accuracy_among_answered"] == correct / len(test)
