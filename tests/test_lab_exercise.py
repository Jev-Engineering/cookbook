"""src/jev_cookbook/labs/exercise.py: a blank, a wrong and a right prediction, and a safe edit."""

from __future__ import annotations

import types

import pytest

from jev_cookbook.labs.exercise import RIGHT, UNSCORED, WRONG, check_prediction, temporary


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_a_blank_prediction_is_unscored_not_wrong(blank):
    verdict = check_prediction(blank, "neither", "hint")
    assert verdict.status == UNSCORED
    assert "hint" not in verdict.message
    assert "Fill in the prediction cell, run it, then run this cell again." in verdict.message


def test_a_wrong_prediction_gets_the_callers_hint_and_a_right_one_is_confirmed():
    wrong = check_prediction("Gold", "neither", "Check the 0.75 rule.")
    assert wrong.status == WRONG
    assert wrong.message.endswith("Check the 0.75 rule.")
    assert check_prediction("neither", "neither", "hint").status == RIGHT


def test_a_mapping_is_changed_inside_the_block_and_restored_after_an_error():
    settings = {"large": 75, "regular": 0}
    with pytest.raises(RuntimeError):
        with temporary(settings, large=100):
            assert settings == {"large": 100, "regular": 0}
            raise RuntimeError("a failing cell")
    assert settings == {"large": 75, "regular": 0}


def test_a_module_attribute_is_changed_and_restored():
    module = types.SimpleNamespace(rate=3)
    with temporary(module, rate=9):
        assert module.rate == 9
    assert module.rate == 3


def test_a_misspelled_name_raises_before_anything_changes():
    settings = {"large": 75}
    with pytest.raises(KeyError, match="larg"):
        with temporary(settings, larg=100):
            pytest.fail("the block must not run")
    assert settings == {"large": 75}
    module = types.SimpleNamespace(rate=3)
    with pytest.raises(AttributeError, match="rat"):
        with temporary(module, rat=9):
            pytest.fail("the block must not run")
    assert not hasattr(module, "added")


def test_the_target_is_positional_only_so_a_setting_can_be_named_target():
    settings = {"target": 1}
    with temporary(settings, target=2):
        assert settings["target"] == 2
    assert settings["target"] == 1


@pytest.mark.parametrize(
    "guess,expected",
    [("Neither", "neither"), ("neither ", "neither"), ([" a", "B"], ("a", "b")), (("a",), ["A"])],
)
def test_strings_ignore_case_and_spaces_and_lists_match_equal_tuples(guess, expected):
    assert check_prediction(guess, expected, "hint").status == RIGHT


def test_a_different_string_is_still_wrong_after_normalising():
    assert check_prediction("Gold", "neither", "hint").status == WRONG
