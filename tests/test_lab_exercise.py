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


def test_a_wrong_prediction_gets_the_callers_hint_and_a_right_one_is_confirmed():
    wrong = check_prediction("Gold", "neither", "Check the 0.75 rule.")
    assert wrong.status == WRONG
    assert wrong.message.endswith("Check the 0.75 rule.")
    assert check_prediction("neither", "neither", "hint").status == RIGHT


def test_a_mapping_is_changed_inside_the_block_and_restored_after_an_error():
    settings = {"large": 75, "regular": 0}
    with pytest.raises(RuntimeError):
        with temporary(settings, large=100, extra=1):
            assert settings == {"large": 100, "regular": 0, "extra": 1}
            raise RuntimeError("a failing cell")
    assert settings == {"large": 75, "regular": 0}


def test_a_module_attribute_is_restored_and_a_new_one_is_removed():
    module = types.SimpleNamespace(rate=3)
    with temporary(module, rate=9, added=True):
        assert (module.rate, module.added) == (9, True)
    assert module.rate == 3
    assert not hasattr(module, "added")
