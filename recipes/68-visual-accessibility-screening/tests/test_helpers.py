"""Tests for recipe 68's helpers. They load the helpers by file path."""

import ast
import importlib.util
import inspect
import itertools
import json
from collections import Counter
from pathlib import Path

import pytest

from jev_cookbook import NoulAnswer, Provenance, get_backend, load_helpers, replay_key
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

CONCERNS = ("clipping", "low_contrast", "crowding", "overlap")


def noul(probability):
    return NoulAnswer(probability, Provenance.synthetic())


def answers(**values):
    """All four answers: a clear no each, then ``values``."""
    result = {name: noul(0.05) for name in CONCERNS}
    result.update({name: noul(value) for name, value in values.items()})
    return result


POLICY = helpers.Policy(dict.fromkeys(CONCERNS, 0.5), 0.6)


def generator():
    script = RECIPE / "build_fixtures.py"
    spec = importlib.util.spec_from_file_location("recipe68_generator", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def all_results(split):
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    labels = load_labels(RECIPE)
    questions = helpers.build_questions()
    chosen = [e for e in load_inputs(RECIPE) if e.split == split]
    results = []
    for example in chosen:
        state, assets = helpers.build_request(example.fields)
        results.append(backend.decide(state, questions, assets=assets))
    return chosen, results, [labels[e.id] for e in chosen]


def frozen_policy(target_accuracy=1.0):
    _examples, results, golds = all_results("validation")
    thresholds = helpers.choose_thresholds(results, golds)
    gate, _n = helpers.choose_gate(results, golds, thresholds, target_accuracy=target_accuracy)
    return helpers.Policy(thresholds, gate)


def screenings(split, policy):
    examples, results, golds = all_results(split)
    return {
        e.id: (helpers.screen(e.fields["capture"], r, policy), g)
        for e, r, g in zip(examples, results, golds, strict=True)
    }


def test_questions_are_built_by_python():
    questions = helpers.build_questions()
    assert list(questions) == list(CONCERNS)
    assert [q.to_dict()["type"] for q in questions.values()] == ["noul"] * 4
    for name, question in questions.items():
        text = question.instructions
        assert text.startswith(
            "The `screenshot` image is a screenshot of one screen of an app. This check looks "
            "only at what is visible."
        )
        assert text == f"{helpers.CONTEXT} {helpers.STATEMENTS[name]}"
        assert "None of these is a problem here." in text
    assert helpers.STATEMENTS["low_contrast"] == (
        "Some text on the screen appears hard to read because its colour is too close to the "
        "colour behind it."
    )
    assert helpers.STATEMENTS["overlap"] == (
        "One element on the screen is drawn on top of another element and covers part of it."
    )


def test_no_question_is_worded_negatively_or_carries_a_number():
    # A high noul must mean the concern is there; no question asks for a count, and no question
    # carries a colour value or a contrast ratio, which Python computes and keeps for the gold.
    for statement in helpers.STATEMENTS.values():
        assert statement.startswith(("Some ", "One element"))
        for phrase in (" not ", " no ", "free of", "how many", "number of", "count"):
            assert phrase not in statement
    for question in helpers.build_questions().values():
        text = question.instructions.lower()
        assert not any(ch.isdigit() for ch in text)
        for phrase in ("#", "rgb", "ratio", "wcag", "contrast"):
            assert phrase not in text


def test_every_replay_key_in_the_fixtures_matches_the_current_request():
    # One request per screenshot: the four questions are independent, so they share it. The key
    # covers the image's bytes, so a changed picture fails here.
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_a_request_sends_one_image_once_and_keeps_the_capture_in_python():
    fields = {"capture": "A-1", "screenshot": "assets/screen-v01.png"}
    state, assets = helpers.build_request(fields)
    assert list(state) == ["screenshot"]
    assert "A-1" not in json.dumps(state)
    profile = image_request_profile(state, helpers.build_questions(), assets=assets)
    assert (profile.distinct_assets, profile.copies, profile.state_copies) == (1, 1, 1)
    assert dict(profile.per_question) == dict.fromkeys(CONCERNS, 0)


def notebook_cell_source(cell_id):
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == cell_id)
    return "".join(cell["source"])


def test_every_screenshot_shows_its_capture_stamp_though_no_state_carries_it():
    # Omitting the identifier as a structured field is not hiding it: the generator draws it as
    # visible text, so Jev can read it in the image. Check every actual row, redrawn.
    module = generator()
    examples = {e.id: e for e in load_inputs(RECIPE)}
    assert len(module.ROWS) == len(examples) == 41
    for ident, _split, capture, base, changes, _answers in module.ROWS:
        fields = examples[ident].fields
        assert fields["capture"] == capture
        state, _assets = helpers.build_request(fields)
        assert list(state) == ["screenshot"]
        assert capture not in json.dumps(state), ident
        stamp = module.app_screen(base=base, capture=capture, changes=changes).objects["stamp"]
        assert stamp.attrs["text"] == f"SCREEN {capture}", ident
    assert examples["d01"].fields["capture"] == "A-3001"
    assert module.app_screen(base="e", capture="A-3001").objects["stamp"].attrs["text"] == (
        "SCREEN A-3001"
    )


def test_the_state_cell_discloses_the_visible_stamp_and_does_not_claim_the_image_hides_it():
    source = notebook_cell_source("state-md")
    assert "structured field" in source
    assert "not in the state" in source
    assert "SCREEN A-3001" in source  # what the demo screenshot visibly shows
    assert "Jev can read that text" in source
    # The earlier sentence put the identifier among the things that never reach the model.
    assert "Python keeps the identifier for itself, and which changes" not in source


def test_every_scene_can_be_redrawn_from_its_manifest_entry():
    # Every picture is drawn by a function in build_fixtures.py, which the emitted test that
    # reruns that script covers by comparing every fixture, manifest and image byte.
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert manifest["assets"], "the image recipe must have manifest entries"
    for entry in manifest["assets"]:
        module, separator, function = entry["generator"].partition(":")
        assert separator and function, "each entry must name a generator function"
        if module == "jev_cookbook.synthetic_images":
            assert si.check_reproducible(RECIPE, entry) in ("unchanged", "kept-committed-bytes")
        else:
            assert module == "build_fixtures.py", "extend the regeneration test for this script"
            script = RECIPE / module
            assert script.is_file(), "the declared generator script must exist"
            definitions = ast.parse(script.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef) and node.name == function for node in definitions
            )
            coverage = RECIPE / "tests" / "test_build_fixtures.py"
            assert coverage.is_file(), "custom scenes need the fixture/image regeneration test"
            checks = ast.parse(coverage.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef)
                and node.name == "test_the_generator_reproduces_the_committed_fixtures_and_images"
                for node in checks
            )


def test_the_contrast_ratio_follows_wcag_2():
    assert helpers.contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0)
    assert helpers.contrast_ratio("white", "white") == pytest.approx(1.0)
    # Symmetric, and a named PALETTE colour is the same as its RGB value.
    assert helpers.contrast_ratio("grey", "white") == helpers.contrast_ratio("white", "grey")
    assert helpers.contrast_ratio("mid", "white") == helpers.contrast_ratio(
        si.PALETTE["mid"], (255, 255, 255)
    )
    assert helpers.relative_luminance((255, 255, 255)) == pytest.approx(1.0)


def test_the_gold_label_is_read_from_the_changes_drawn():
    assert helpers.gold_label(["title_clipped", "help_faint", "badge_over_value"]) == {
        "clipping": True,
        "low_contrast": True,
        "crowding": False,
        "overlap": True,
    }
    # Look-alikes alter pixels but are no concern; the two panel styles clear the AA minimum.
    lookalikes = ["title_ellipsis", "chips_compact", "badge_beside_field", "help_on_accent"]
    assert helpers.gold_label(lookalikes) == dict.fromkeys(CONCERNS, False)
    assert helpers.gold_outcome(helpers.gold_label(lookalikes)) == "not_flagged"
    assert helpers.gold_label(["help_tinted"])["low_contrast"] is False
    assert helpers.gold_label(["help_muted"])["low_contrast"] is True
    with pytest.raises(ValueError, match="is not one of"):
        helpers.gold_label(["text_upside_down"])
    with pytest.raises(ValueError, match="two changes touch title"):
        helpers.gold_label(["title_clipped", "title_ellipsis"])
    with pytest.raises(ValueError, match="two changes touch help"):
        helpers.gold_label(["help_faint", "help_tinted"])


def test_low_contrast_gold_is_the_ratio_against_the_aa_minimum():
    assert helpers.AA_MINIMUM == 4.5
    for style, (ink, paper) in helpers.HELP_STYLES.items():
        expected = helpers.contrast_ratio(ink, paper) < 4.5
        assert helpers.gold_label([style])["low_contrast"] is expected, style
    ink, paper = helpers.DEFAULT_HELP
    assert helpers.contrast_ratio(ink, paper) >= 4.5
    assert helpers.gold_label([])["low_contrast"] is False


def test_every_other_text_on_the_screen_clears_the_aa_minimum():
    # The README and notebook say low contrast appears only in the help paragraph: every other
    # piece of text is drawn in one of these pairs (labels and values, the tooltip, the badge,
    # the window title, the buttons and the stamp).
    pairs = [
        ("ink", "white"),
        ("dark", "white"),
        ("white", "navy"),
        ("white", "red"),
        ("white", "dark"),
        ("white", "blue"),
    ]
    for ink, paper in pairs:
        assert helpers.contrast_ratio(ink, paper) >= 4.5, (ink, paper)


def test_a_concern_is_decisive_only_when_it_alone_flags_the_screen():
    assert helpers.decisive_concerns(helpers.gold_label(["chips_crowded"])) == ["crowding"]
    assert helpers.decisive_concerns(helpers.gold_label(["help_faint", "chips_compact"])) == [
        "low_contrast"
    ]
    assert helpers.decisive_concerns(helpers.gold_label(["title_clipped", "help_faint"])) == []
    assert helpers.decisive_concerns(helpers.gold_label([])) == []


def test_every_concern_confidently_false_is_not_flagged():
    screening = helpers.screen("A-1", answers(), POLICY)
    assert (screening.kind, screening.flags, screening.reason) == (
        "not_flagged",
        (),
        "every concern confidently false",
    )


def test_confident_concerns_are_flagged_and_all_are_named():
    screening = helpers.screen("A-1", answers(clipping=0.9, overlap=0.95), POLICY)
    assert screening.kind == "flagged"
    assert screening.flags == ("clipping", "overlap")
    assert screening.reason == "candidates for further accessibility testing"


def test_an_unsure_concern_sends_the_screenshot_to_review_on_either_side():
    # 0.7 is read as true but its confidence 0.4 is under the gate 0.6; 0.3 is read as false,
    # just as unsure. Either way the screenshot is a review, keeping what the answers said.
    unsure_yes = helpers.screen("A-1", answers(crowding=0.7), POLICY)
    assert (unsure_yes.kind, unsure_yes.reason) == ("review", "confidence below the threshold")
    assert unsure_yes.flags == ("crowding",)
    unsure_no = helpers.screen("A-1", answers(clipping=0.9, low_contrast=0.3), POLICY)
    assert (unsure_no.kind, unsure_no.flags) == ("review", ("clipping",))


def test_with_no_validated_gate_every_screenshot_is_a_review():
    policy = helpers.Policy(dict.fromkeys(CONCERNS, 0.5), None)
    screening = helpers.screen("A-1", answers(clipping=0.99), policy)
    assert (screening.kind, screening.reason) == ("review", "no validated threshold")


def test_a_setting_outside_zero_to_one_is_an_error():
    with pytest.raises(ValueError, match="gate"):
        helpers.screen("A-1", answers(), helpers.Policy(dict.fromkeys(CONCERNS, 0.5), 1.5))
    with pytest.raises(ValueError, match="overlap threshold"):
        thresholds = {**dict.fromkeys(CONCERNS, 0.5), "overlap": -0.1}
        helpers.screen("A-1", answers(), helpers.Policy(thresholds, 0.5))


def test_the_rule_holds_over_a_grid_of_answers():
    values = [0.0, 0.15, 0.35, 0.5, 0.65, 0.85, 1.0]
    for probabilities in itertools.product(values, repeat=4):
        row = dict(zip(CONCERNS, probabilities, strict=True))
        screening = helpers.screen("grid", answers(**row), POLICY)
        confident = all(abs(2 * p - 1) >= 0.6 for p in probabilities)
        flags = tuple(name for name, p in row.items() if p >= 0.5)
        assert screening.flags == flags
        if not confident:
            assert screening.kind == "review"
        else:
            assert screening.kind == ("flagged" if flags else "not_flagged")


def test_the_confidence_is_the_shared_helpers():
    for p in (0.0, 0.2, 0.5, 0.84, 1.0):
        assert helpers.confidence_of(p) == noul_confidence([p])[0]


def test_the_gate_is_none_when_no_gate_reaches_the_target():
    result = answers(clipping=0.99)
    gold = helpers.gold_label([])  # nothing to flag, so the confident yes is wrong
    thresholds = dict.fromkeys(CONCERNS, 0.5)
    assert helpers.choose_gate([result], [gold], thresholds, target_accuracy=1.0) == (None, 4)
    assert helpers.choose_gate([], [], thresholds, target_accuracy=1.0) == (None, 0)


def test_the_frozen_settings():
    policy = frozen_policy()
    assert policy.thresholds == {
        "clipping": 0.44,
        "low_contrast": 0.67,
        "crowding": 0.45,
        "overlap": 0.6,
    }
    assert round(policy.gate, 2) == 0.28


def test_queue_reviews_writes_only_the_reviews_of_the_test_split():
    policy = frozen_policy()
    test = screenings("test", policy)
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, [screening for screening, _gold in test.values()])
    assert routed.review_keys == ("A-2007", "A-2009")
    pending = queue.pending()
    expected = {
        screening.capture: screening.result.to_dict()
        for screening, _gold in test.values()
        if screening.kind == "review"
    }
    assert {item.item["capture"]: item.answer for item in pending} == expected
    assert [(item.item, item.reason) for item in pending] == [
        (
            {
                "capture": "A-2007",
                "noul": {"clipping": 0.08, "low_contrast": 0.13, "crowding": 0.57, "overlap": 0.09},
            },
            "confidence below the threshold",
        ),
        (
            {
                "capture": "A-2009",
                "noul": {"clipping": 0.84, "low_contrast": 0.42, "crowding": 0.06, "overlap": 0.11},
            },
            "confidence below the threshold",
        ),
    ]


def test_the_fixture_set_covers_every_combination_and_every_decisive_concern():
    labels = load_labels(RECIPE)
    examples = [e for e in load_inputs(RECIPE) if e.split in ("validation", "test")]
    for split in ("validation", "test"):
        rows = [labels[e.id] for e in examples if e.split == split]
        assert len(Counter(helpers.truth_combination(r) for r in rows)) == 16, split
        for concern in CONCERNS:
            assert any(r[concern] for r in rows) and not all(r[concern] for r in rows)
            assert any(concern in helpers.decisive_concerns(r) for r in rows), (split, concern)


def test_the_combinations_cell_labels_every_validation_count_a_selection_step(capsys):
    # Run the notebook's own cell over the committed rows and read what it prints.
    check = " (a pipeline check, not a Jev result)"
    selection = " (a selection step, not a reported result)"
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    namespace = {
        "Counter": Counter,
        "helpers": helpers,
        "examples": examples,
        "labels": labels,
        "check": check,
        "selection": selection,
    }
    exec(notebook_cell_source("combinations"), namespace)
    lines = capsys.readouterr().out.splitlines()

    # The table mixes the two splits, so a line above it labels the validation column.
    column_note = [line for line in lines if "validation column" in line]
    assert column_note == [f"  the validation column counts the selection split{selection}{check}"]

    codes = dict(zip(CONCERNS, "CLRO", strict=True))
    expected = {
        split: Counter(
            "".join(codes[c] if labels[e.id][c] else "-" for c in CONCERNS)
            for e in examples
            if e.split == split
        )
        for split in ("validation", "test")
    }
    table = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 3 and len(parts[0]) == 4 and set(parts[0]) <= set("CLRO-"):
            table[parts[0]] = (int(parts[1]), int(parts[2]))
    assert len(table) == 16
    assert sum(v for v, _t in table.values()) == sum(t for _v, t in table.values()) == 20
    for name, (validation, test) in table.items():
        assert (validation, test) == (expected["validation"][name], expected["test"][name])

    for split in ("validation", "test"):
        rows = [line for line in lines if line.startswith(f"{split} ")]
        assert [line.split(":")[0] for line in rows] == [f"{split} {c}" for c in CONCERNS]
        for line, concern in zip(rows, CONCERNS, strict=True):
            chosen = [e for e in examples if e.split == split]
            decisive = [e.id for e in chosen if concern in helpers.decisive_concerns(labels[e.id])]
            assert f"decides the outcome in {len(decisive)}: {', '.join(decisive)}" in line
            assert line.endswith(check)
            if split == "validation":
                assert line.endswith(f"{selection}{check}"), line
            else:
                assert selection not in line, line


def test_the_named_hard_cases_are_in_both_scored_splits():
    module = generator()
    lookalikes = {name for name, (kind, _region) in helpers.CHANGES.items() if kind is None}
    lookalikes |= {"help_tinted", "help_on_accent"}
    for split in ("validation", "test"):
        rows = [row for row in module.ROWS if row[1] == split]
        assert any(row[4] == () for row in rows), split  # a screen with no concern
        assert any(set(row[4]) and set(row[4]) <= lookalikes for row in rows), split
        assert any(sum(helpers.gold_label(row[4]).values()) == 4 for row in rows), split
        used = {change for row in rows for change in row[4]}
        assert lookalikes <= used, split  # every look-alike appears in every scored split


def test_no_picture_is_shared_between_the_splits():
    module = generator()
    splits = ("validation", "test", "demo")
    bases = {split: {row[3] for row in module.ROWS if row[1] == split} for split in splits}
    assert bases == {"validation": {"a", "b"}, "test": {"c", "d"}, "demo": {"e"}}
    assert len({row[2] for row in module.ROWS}) == len(module.ROWS)


def test_stored_answers_are_not_all_right_above_the_frozen_gate():
    # Re-derive the gate on validation with the selection written out, then require a test
    # answer on the wrong side of its business threshold at a confidence at or above the gate:
    # a mistake the gate lets through, which is what evaluating on test exists to catch.
    _examples, val_results, val_golds = all_results("validation")
    thresholds = helpers.choose_thresholds(val_results, val_golds)
    right, confidence = [], []
    for result, gold in zip(val_results, val_golds, strict=True):
        for c in CONCERNS:
            right.append((result[c].noul >= thresholds[c]) == gold[c])
            confidence.append(helpers.confidence_of(result[c].noul))
    gate = select_confidence_threshold(right, confidence, target_accuracy=1.0)

    examples, test_results, test_golds = all_results("test")
    wrong_and_confident = [
        (e.id, c)
        for e, result, gold in zip(examples, test_results, test_golds, strict=True)
        for c in CONCERNS
        if (result[c].noul >= thresholds[c]) != gold[c]
        and helpers.confidence_of(result[c].noul) >= gate
    ]
    assert wrong_and_confident == [("t03", "low_contrast")]


def test_the_selections_use_the_f1_objective_and_the_target_accuracy():
    threshold_source = inspect.getsource(helpers.choose_thresholds)
    assert 'objective="f1"' in threshold_source
    gate_source = inspect.getsource(helpers.choose_gate)
    assert "target_accuracy=target_accuracy" in gate_source
    assert "min_coverage" not in gate_source
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert "TARGET_ACCURACY = 1.0" in source
    assert "min_coverage" not in source


def _gaps(objects, names):
    drawn = [objects[name] for name in names]
    return [b.left - a.right for a, b in itertools.pairwise(drawn)]


def _overlaps(a, b):
    return a.left < b.right and b.left < a.right and a.top < b.bottom and b.top < a.bottom


def test_the_drawn_quantities_the_notebook_states():
    # Read from the drawing ledger of the generator that wrote the committed pictures.
    module = generator()
    plain = module.app_screen(base="a", capture="A-1").objects
    box = plain["title box"]
    assert plain["title"].right <= box.right  # the plain title fits its box
    clipped = module.app_screen(base="a", capture="A-1", changes=("title_clipped",)).objects
    assert clipped["title"].left < box.right < clipped["title"].right  # cut at the box's edge
    ellipsis = module.app_screen(base="a", capture="A-1", changes=("title_ellipsis",)).objects
    assert ellipsis["title"].attrs["text"].endswith("...")
    assert ellipsis["title"].right <= box.right
    # The long team name runs past its field but ends inside the window, so the field cuts it.
    long_value = module.app_screen(base="a", capture="A-1", changes=("value_clipped",)).objects
    window = long_value["window"].attrs["content"]
    assert long_value["field2"].right < long_value["value2"].right <= window[2]
    assert plain["value2"].right <= plain["field2"].right

    chips = [f"chip {label}" for label in module.CHIPS]
    buttons = [f"button {label}" for label, _w, _style in module.BUTTONS]
    assert _gaps(plain, chips) == [16, 16, 16]
    assert _gaps(plain, buttons) == [16, 16]
    crowded = module.app_screen(
        base="a", capture="A-1", changes=("chips_crowded", "buttons_crowded")
    ).objects
    assert _gaps(crowded, chips) == [0, 0, 0]
    assert _gaps(crowded, buttons) == [0, 0]
    compact = module.app_screen(base="a", capture="A-1", changes=("chips_compact",)).objects
    assert _gaps(compact, chips) == [6, 6, 6]

    over = module.app_screen(
        base="a", capture="A-1", changes=("badge_over_value", "tooltip_over_field")
    ).objects
    assert _overlaps(over["badge"], over["value1"])
    assert _overlaps(over["tooltip"], over["value0"])
    beside = module.app_screen(base="a", capture="A-1", changes=("badge_beside_field",)).objects
    assert not _overlaps(beside["badge"], beside["field1"])


def test_the_next_steps_exercise_lets_the_low_contrast_miss_through():
    # Next steps: TARGET_ACCURACY 1.0 -> 0.95 lowers the gate from 0.28; both test reviews
    # become lists, and t09 (low-contrast help text read as an unsure no) is delivered wrong.
    strict, loose = frozen_policy(1.0), frozen_policy(0.95)
    assert round(strict.gate, 2) == 0.28
    assert loose.gate < strict.gate
    test = screenings("test", loose)
    reviews = [i for i, (screening, _gold) in test.items() if screening.kind == "review"]
    assert reviews == []
    wrong = [
        i
        for i, (screening, gold) in test.items()
        if screening.kind != "review" and not helpers.screening_is_right(screening, gold)
    ]
    assert wrong == ["t03", "t09"]
    assert test["t09"][0].flags == ("clipping",)
