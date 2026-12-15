"""#532: the one seconds rule, ``jev_cookbook._canonical.seconds``, and the shared string walk.

``frames`` and ``evaluation`` each used to keep a copy of the seconds rule, held together by a
parity test that compared outcomes with ``==`` and never ran ``positive=True``. Both now import
this one function, so its contract is pinned here once, with literal expectations: return type and
value, signed zero, ``positive=``, the error message and the chained ``OverflowError``.
"""

from __future__ import annotations

import math
import numbers
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from jev_cookbook import _canonical, backends, evaluation, frames
from jev_cookbook._canonical import seconds

FINITE = "t must be a finite number of seconds"


def test_frames_and_evaluation_use_the_one_seconds_rule():
    assert frames._seconds is evaluation._seconds is seconds


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, 0.0),
        (0.0, 0.0),
        (1, 1.0),
        (2.5, 2.5),
        (10**6, 1e6),
        (np.float64(0.25), 0.25),
        (np.int64(3), 3.0),
        (Fraction(1, 4), 0.25),
        (5e-324, 5e-324),
    ],
)
def test_a_finite_non_negative_real_is_returned_as_a_float(value, expected):
    result = seconds(value, "t")
    assert type(result) is float and result == expected


def test_negative_zero_stays_negative_zero_unless_positive_refuses_it():
    result = seconds(-0.0, "t")
    assert result == 0.0 and math.copysign(1.0, result) == -1.0
    with pytest.raises(ValueError, match="^t must be positive$"):
        seconds(-0.0, "t", positive=True)


@pytest.mark.parametrize("value", [-1, -1e-12, Fraction(-1, 3)])
def test_a_negative_number_is_refused(value):
    with pytest.raises(ValueError, match="^t must be non-negative$"):
        seconds(value, "t")
    with pytest.raises(ValueError, match="^t must be positive$"):
        seconds(value, "t", positive=True)


def test_positive_refuses_zero_and_accepts_any_positive_number():
    for zero in (0, 0.0, np.float64(0.0)):
        with pytest.raises(ValueError, match="^t must be positive$"):
            seconds(zero, "t", positive=True)
    assert seconds(1e-12, "t", positive=True) == 1e-12


@pytest.mark.parametrize(
    "value",
    [True, False, np.bool_(True), "1.0", None, [1.0], Decimal("1.5"), 1 + 0j],
)
def test_a_boolean_or_a_non_real_is_not_a_number_of_seconds(value):
    with pytest.raises(ValueError, match=f"^{FINITE}$"):
        seconds(value, "t")


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, np.float64("nan")])
def test_nan_and_infinity_are_refused(value):
    with pytest.raises(ValueError, match=f"^{FINITE}$"):
        seconds(value, "t")


@pytest.mark.parametrize("value", [10**400, Fraction(10**400, 1)])
def test_an_overflowing_conversion_is_a_value_error_chained_to_the_overflow(value):
    with pytest.raises(ValueError, match=f"^{FINITE}$") as caught:
        seconds(value, "t")
    assert isinstance(caught.value.__cause__, OverflowError)


def test_a_real_whose_float_conversion_fails_otherwise_propagates_that_error():
    class Broken(numbers.Real):
        def __float__(self):
            raise ArithmeticError("no float")

    Broken.__abstractmethods__ = frozenset()
    with pytest.raises(ArithmeticError, match="no float"):
        seconds(Broken(), "t")


def test_the_error_names_the_value_the_caller_named():
    with pytest.raises(ValueError, match="^tolerance_seconds must be non-negative$"):
        evaluation.transition_metrics([("a", 1.0)], [("a", 1.0)], tolerance_seconds=-1)
    with pytest.raises(ValueError, match="^every_seconds must be positive$"):
        frames.sample_frames([0.0, 1.0], every_seconds=0)


def test_finite_number_keeps_its_own_wording():
    with pytest.raises(ValueError, match="^x must be a finite number$"):
        _canonical.finite_number(math.nan, "x")


def test_backends_and_vision_share_the_one_string_walk():
    from jev_cookbook import vision

    assert backends._string_values is vision._string_values is _canonical.string_values
    value = {"k": ["a", {"j": "b"}], "n": 1}
    assert list(_canonical.string_values(value)) == ["a", "b"]
    assert list(_canonical.string_values(value, include_keys=True)) == ["k", "a", "j", "b", "n"]
