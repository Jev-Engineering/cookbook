"""Recipe 50's lane inventories: each lane answers the full request for every statement.

These tests live apart from ``test_build_fixtures.py``, which the recipe guard holds
byte-identical to the scaffold, so the three-arm generator and inventory checks sit here."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jev_cookbook import (
    AuditedBackend,
    FixtureError,
    ReplayBackend,
    ReplayMiss,
    load_helpers,
    replay_key,
)
from jev_cookbook.evaluation import score_level
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent


def load_module_at(path, name):
    """Import build_fixtures.py by file path so its functions and module-level values are plain
    Python objects."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_generator_reproduces_every_committed_lane_file(tmp_path):
    copy = tmp_path / "50-model-comparison-and-calibration"
    copy.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (copy / name).write_bytes((RECIPE / name).read_bytes())
    done = subprocess.run(
        [sys.executable, str(copy / "build_fixtures.py")], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    for name in (
        "inputs.jsonl",
        "labels.jsonl",
        "responses.json",
        "responses-atlas.json",
        "responses-north.json",
    ):
        assert (copy / "fixtures" / name).read_bytes() == (RECIPE / "fixtures" / name).read_bytes()


def test_each_arm_stores_exactly_its_policy_reachable_requests():
    helpers = load_helpers(RECIPE)
    questions = helpers.build_questions()
    module = load_module_at(RECIPE / "build_fixtures.py", "recipe50_policy_inventory")
    examples = load_inputs(RECIPE)
    declared = {key for e in examples for key in e.replay_keys}
    assert len(examples) == len(declared) == 23
    assert module.BACKEND_TAGS == {"jev": None, "atlas-compact": "atlas", "northstar-7b": "north"}
    for name, tag in module.BACKEND_TAGS.items():
        path = responses_path(RECIPE, tag=tag)
        committed = json.loads(path.read_text("utf-8"))
        assert committed == module.build_responses(module.ROWS, name)
        assert set(committed) == declared
        audit = AuditedBackend(ReplayBackend(committed), label=name, replay_only=tag is not None)
        lane = helpers.MemoisingBackend(audit)
        for example in examples:
            state = helpers.build_state(example.fields)
            result = lane.decide(state, questions)
            assert result is lane.decide(state, questions)
            assert set(result.answers) == {"category", "verifiable", "names_control", "specificity"}
            assert result.to_dict() == committed[replay_key(state, questions)]
        assert lane.calls == lane.requests == lane.repeats == 23
        assert lane.components == 92
        assert audit.audit()["calls"] == [
            {"replay_key": key, "returned": True}
            for e in examples
            for key in dict(e.replay_lanes)[path.name]
        ]


def test_the_new_ratings_on_other_do_not_add_or_change_gold_labels():
    helpers = load_helpers(RECIPE)
    labels = load_labels(RECIPE)
    assert "d02" not in labels
    assert labels["t03"]["category"] == "business_continuity"
    assert labels["t03"]["specificity"] == 1
    for tag in (None, "atlas", "north"):
        lane = ReplayBackend.from_json(responses_path(RECIPE, tag=tag))
        ignored = {}
        for example in load_inputs(RECIPE):
            answers = lane.decide(helpers.build_state(example.fields), helpers.build_questions())
            if answers["category"].choice == "other":
                ignored[example.id] = score_level(answers["specificity"])
        expected = {"d02": 0, "v04": 0, "v10": 0, "t04": 0, "t09": 0}
        assert all("specificity" not in labels[key] for key in expected if key != "d02")
        if tag == "atlas":
            expected["t03"] = 1
        assert ignored == expected


@pytest.mark.parametrize("tag", [None, "atlas", "north"])
def test_separate_old_requests_cannot_answer_the_combined_request(tag):
    helpers = load_helpers(RECIPE)
    example = next(e for e in load_inputs(RECIPE) if e.id == "d01")
    state = helpers.build_state(example.fields)
    questions = helpers.build_questions()
    key = replay_key(state, questions)
    result = json.loads(responses_path(RECIPE, tag=tag).read_text("utf-8"))[key]
    # Recreate the two well-formed responses that the old split questions would have returned.
    stale = {}
    for names in (("category", "verifiable", "names_control"), ("specificity",)):
        old_questions = {name: questions[name] for name in names}
        old_answers = {name: result["answers"][name] for name in names}
        old_key = replay_key(state, old_questions)
        stale[old_key] = {**result, "answers": old_answers}
        assert ReplayBackend(stale).decide(state, old_questions).to_dict() == stale[old_key]
    with pytest.raises(ReplayMiss) as miss:
        ReplayBackend(stale).decide(state, questions)
    assert miss.value.key == key
    # Moving an incomplete response under the new key must also fail.
    for partial in stale.values():
        with pytest.raises(FixtureError, match="differ from questions"):
            ReplayBackend({key: partial}).decide(state, questions)
