"""The fixture rows: the hard cases this use case names are present, every gold label comes from
helpers.gold_label, both lanes answer the identical tasks, and the drawings are what they say."""

import importlib.util
import json
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from jev_cookbook import dump_responses, load_helpers

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _load_build_fixtures():
    spec = importlib.util.spec_from_file_location(
        "recipe96_build_fixtures_rows", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load_build_fixtures()


def _jsonl(name):
    lines = (RECIPE / "fixtures" / name).read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _scored(split):
    return [row for row in build.ROWS if row[1] == split]


def test_ids_and_captures_are_unique_and_the_splits_are_separate():
    ids = [row[0] for row in build.ROWS]
    captures = [row[2] for row in build.ROWS]
    assert len(set(ids)) == len(ids)
    assert len(set(captures)) == len(captures)
    splits = Counter(row[1] for row in build.ROWS)
    assert splits == {"validation": 12, "test": 12, "demo": 1}


def test_every_gold_label_is_the_one_gold_label_reads_from_the_drawing():
    labels = {row["id"]: row["label"] for row in _jsonl("labels.jsonl")}
    for row in build.ROWS:
        if row[1] == "demo":
            assert row[0] not in labels
            continue
        expected = helpers.gold_label(row[3], row[5], legible=row[7] is None)
        assert labels[row[0]] == expected, row[0]


def test_the_hard_cases_are_in_both_scored_splits():
    for split in ("validation", "test"):
        rows = _scored(split)
        gold = [build.gold(row) for row in rows]
        # signage that contradicts the instruction
        assert gold.count(helpers.CONTRADICTS) >= 3, split
        # a sign in a language the instruction does not match, where the meaning still decides
        crossed = [r for r in rows if r[4] != r[6] and build.gold(r) == helpers.SUPPORTS]
        assert len(crossed) >= 3, split
        # a partly legible sign, gold uncertain
        hidden = [r for r in rows if r[7] is not None]
        assert len(hidden) >= 2, split
        assert all(build.gold(r) == helpers.UNCERTAIN for r in hidden)
        # a legible sign about something else, gold uncertain
        unrelated = [r for r in rows if r[7] is None and r[5] not in (r[3], helpers.OPPOSITE[r[3]])]
        assert unrelated, split
        # every language appears on a sign and in an instruction
        assert {r[4] for r in rows} == set(helpers.LANGUAGES), split
        assert {r[6] for r in rows} == set(helpers.LANGUAGES), split


def test_both_lanes_answer_the_same_replay_keys_and_nothing_else():
    keys = [key for row in _jsonl("inputs.jsonl") for key in row["replay_keys"]]
    assert len(keys) == len(set(keys)) == len(build.ROWS)
    for arm in helpers.ARMS:
        stored = json.loads((RECIPE / arm.responses).read_text("utf-8"))
        assert sorted(stored) == sorted(keys), arm.label
        assert {entry["model"] for entry in stored.values()} == {"synthetic"}


def test_the_lanes_answers_differ_so_the_comparison_has_something_to_show():
    first = json.loads((RECIPE / helpers.LIVE_ARM.responses).read_text("utf-8"))
    second = json.loads((RECIPE / helpers.SAVED_ARM.responses).read_text("utf-8"))
    assert first.keys() == second.keys()
    assert sum(first[key] != second[key] for key in first) >= len(first) // 2


def test_no_field_carries_the_gold_label_or_the_meanings():
    for row in _jsonl("inputs.jsonl"):
        assert set(row["fields"]) == {"capture", "image", "instruction"}
        # The instruction is the one field written in words, and it is what was asked: the
        # identifier and the file name say nothing about the sign or the gold label.
        text = f"{row['fields']['capture']} {row['fields']['image']}".lower()
        for word in (*helpers.OPTIONS, *helpers.MEANINGS, "hide", "cover", "en", "ru", "el"):
            assert word not in text, (row["id"], word)


def test_every_sign_and_instruction_is_in_its_own_script():
    for row in build.ROWS:
        helpers.check_sign_wording(row[5], row[6])
        # The instruction is sent as text, not drawn, so it may use letters the bitmap font
        # lacks (such as Ё); its letters are checked by their Unicode names instead.
        instruction = helpers.INSTRUCTIONS[row[3]][row[4]]
        scripts = {unicodedata.name(c).split()[0] for c in instruction if c.isalpha()}
        assert scripts == {helpers.SCRIPT_OF[row[4]].upper()}, row[0]


def test_a_drawing_is_reproducible_and_hiding_changes_it():
    plain = build.draw_scene(sign=helpers.PUSH, language=helpers.GREEK, seed=7)
    again = build.draw_scene(sign=helpers.PUSH, language=helpers.GREEK, seed=7)
    hidden = build.draw_scene(
        sign=helpers.PUSH, language=helpers.GREEK, seed=7, hide=build.HIDE_WORD_START
    )
    assert plain.png() == again.png()
    assert plain.png() != hidden.png()
    assert plain.generator == "build_fixtures.py:draw_scene"
    assert hidden.parameters["hide"] == list(build.HIDE_WORD_START)


def test_the_manifest_lists_every_image_once():
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    paths = sorted(entry["path"] for entry in manifest["assets"])
    assert paths == sorted(build.image_path(row[0]) for row in build.ROWS)


def test_the_saved_lane_file_is_byte_identical_to_what_the_generator_writes():
    column = build.LANE_COLUMN[helpers.SAVED_ARM.responses]
    raw = (RECIPE / helpers.SAVED_ARM.responses).read_text("utf-8")
    assert raw == dump_responses(build.build_responses(build.ROWS, column=column))


def test_a_recorded_saved_lane_file_is_protected_too(tmp_path):
    """The saved jev-1.13.0 lane's file is the one most worth keeping once it is recorded,
    because 1.13 can be recorded only while it is served: a rerun must refuse to replace it,
    and must leave the other lane's synthetic file as it was."""
    copy = tmp_path / "96-multilingual-visual-instruction-verification"
    copy.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (copy / name).write_bytes((RECIPE / name).read_bytes())
    shutil.copytree(RECIPE / "assets", copy / "assets")
    script = copy / "build_fixtures.py"
    first = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    saved = copy / helpers.SAVED_ARM.responses
    for name in (helpers.LIVE_ARM.responses, helpers.SAVED_ARM.responses):
        assert (copy / name).read_bytes() == (RECIPE / name).read_bytes(), name
    data = json.loads(saved.read_text("utf-8"))
    for value in data.values():
        value["model"] = "jev-1.13.0"
    saved.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    before = saved.read_bytes()
    live_before = (copy / helpers.LIVE_ARM.responses).read_bytes()
    refused = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert refused.returncode != 0
    assert "responses-jev-1.13.0.json" in refused.stderr and "--force" in refused.stderr
    assert saved.read_bytes() == before
    assert (copy / helpers.LIVE_ARM.responses).read_bytes() == live_before
