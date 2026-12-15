"""The fixture builder's rows: every photograph is drawn with the evidence its gold label rests
on, every stored answer is well formed, and a bad row fails naming itself."""

import importlib.util
from pathlib import Path

import pytest

from jev_cookbook import Provenance, load_helpers

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

# The named objects each concern is drawn with, so the label rests on something visible.
EVIDENCE = {
    "rust_patches": ("rust_0", "rust_1", "rust_2", "rust_3", "rust_4"),
    "drip_puddle": ("drop_0", "puddle"),
    "warning_label": ("label",),
    "dry_stain": ("stain",),
    "cable_loop": ("cable_loop",),
}


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, RECIPE / "build_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def draw(module, row):
    return module.cabinet_photo(**module._scene(row))


def test_every_mark_is_drawn_with_the_objects_its_label_rests_on():
    module = load_module("recipe64_build_fixtures_for_test_evidence")
    for row in module.ROWS:
        canvas = draw(module, row)
        for mark in row[4]:
            for name in EVIDENCE.get(mark, ()):
                assert name in canvas.objects, (row[0], mark, name)
        if "rust_patches" not in row[4]:
            assert "rust_0" not in canvas.objects, row[0]
        if "drip_puddle" not in row[4]:
            assert "puddle" not in canvas.objects, row[0]


def test_an_unplugged_cable_ends_away_from_its_port():
    module = load_module("recipe64_build_fixtures_for_test_cable")
    plugged = module.cabinet_photo(panel="panel_running", unit=1, seed=1)
    unplugged = module.cabinet_photo(
        panel="panel_running", marks=("cable_unplugged",), unit=1, seed=1
    )
    port = plugged.objects["port"]
    assert port.left <= plugged.objects["plug"].left and plugged.objects["plug"].right <= port.right
    assert unplugged.objects["plug"].right < port.left
    with pytest.raises(ValueError, match="no loop"):
        module.cabinet_photo(
            panel="panel_running", marks=("cable_unplugged", "cable_loop"), unit=1, seed=1
        )


def test_the_panel_drawing_follows_the_condition():
    module = load_module("recipe64_build_fixtures_for_test_panels")

    def photo(panel, dark_percent=0):
        return module.cabinet_photo(panel=panel, unit=1, seed=1, dark_percent=dark_percent)

    assert "reading" in photo("panel_running").objects
    assert "reading" in photo("panel_alarm").objects
    assert "reading" not in photo("panel_off").objects
    assert "board" in photo("panel_covered").objects
    assert "darkness" in photo("photo_dark", 7).objects
    # Running and alarm differ in the lit lamps, not only in the stored answer.
    running, alarm = photo("panel_running").image, photo("panel_alarm").image
    lamp = photo("panel_alarm").objects["lamp_alm"]
    centre = (lamp.left + lamp.width // 2, lamp.top + lamp.height // 2)
    assert running.getpixel(centre) != alarm.getpixel(centre)


def test_door_glare_brightens_the_door_and_darkness_dims_the_picture():
    module = load_module("recipe64_build_fixtures_for_test_light")
    plain = module.cabinet_photo(panel="panel_running", unit=1, seed=1).image.convert("L")
    glare = module.cabinet_photo(
        panel="panel_running", marks=("door_glare",), unit=1, seed=1
    ).image.convert("L")
    dark = module.cabinet_photo(panel="photo_dark", unit=1, seed=1, dark_percent=7).image
    door = (420, 300)
    assert glare.getpixel(door) > plain.getpixel(door)
    assert max(high for _low, high in dark.getextrema()) < 40


def test_dark_percent_goes_with_a_dark_photograph_only():
    module = load_module("recipe64_build_fixtures_for_test_dark")
    with pytest.raises(ValueError, match="dark_percent"):
        module.cabinet_photo(panel="photo_dark", unit=1, seed=1)
    with pytest.raises(ValueError, match="dark_percent"):
        module.cabinet_photo(panel="panel_running", unit=1, seed=1, dark_percent=7)


def test_an_unlabelled_panel_or_mark_raises_before_anything_is_drawn():
    module = load_module("recipe64_build_fixtures_for_test_unlabelled")
    with pytest.raises(ValueError, match="mystery"):
        module.cabinet_photo(panel="mystery", unit=1, seed=1)
    with pytest.raises(ValueError, match="smudge"):
        module.cabinet_photo(panel="panel_running", marks=("smudge",), unit=1, seed=1)


def test_a_bad_answer_row_raises_naming_the_row():
    module = load_module("recipe64_build_fixtures_for_test_answers")
    good = ("x1", "test", "V-9", "panel_running", (), {"condition": ("running", 40, "alarm", 3)})
    assert module.answers_for(good, Provenance.synthetic())
    for bad in (
        ("running", 40, "nope", 3),  # runner-up not an option
        ("nope", 40, "alarm", 3),  # top not an option
        ("running", 40, "running", 3),  # the same option twice
        ("running", 3, "alarm", 40),  # weights out of order
        ("running", 30, "alarm", 30),  # a tie
        ("running", 40, "alarm", 0),  # a zero weight
        ("running", 40, "alarm", 1.5),  # a fractional weight
    ):
        with pytest.raises(ValueError, match="x1"):
            module.answers_for(good[:-1] + ({"condition": bad},), Provenance.synthetic())
    with pytest.raises(ValueError, match="x1"):
        module.answers_for(good[:-1] + ({"rust": 0.5},), Provenance.synthetic())


def test_the_stored_probabilities_are_the_weights_over_their_total():
    module = load_module("recipe64_build_fixtures_for_test_probabilities")
    row = ("x1", "test", "V-9", "panel_running", (), {"condition": ("running", 40, "alarm", 3)})
    answers = module.answers_for(row, Provenance.synthetic())
    # weights: running 40, alarm 3, and 1 for each of the two other options, total 45
    condition = answers["condition"]
    assert condition.probabilities["running"] == pytest.approx(40 / 45)
    assert condition.probabilities["alarm"] == pytest.approx(3 / 45)
    assert condition.probabilities["unknown"] == pytest.approx(1 / 45)
    assert condition.choice == "running"
    assert set(answers) == {"condition", *helpers.FLAGS}


def test_every_row_has_a_unique_id_and_visit_and_a_known_split():
    module = load_module("recipe64_build_fixtures_for_test_ids")
    ids = [row[0] for row in module.ROWS]
    visits = [row[2] for row in module.ROWS]
    assert len(set(ids)) == len(ids) == 45
    assert len(set(visits)) == len(visits)
    splits = [row[1] for row in module.ROWS]
    assert (splits.count("validation"), splits.count("test"), splits.count("demo")) == (22, 22, 1)
