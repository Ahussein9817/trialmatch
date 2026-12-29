import pytest

from evals.bootstrap import difference, interval


def test_interval_of_identical_values_has_no_width() -> None:
    assert interval([0.5] * 20) == pytest.approx((0.5, 0.5))


def test_interval_surrounds_the_average() -> None:
    low, high = interval([0.0, 1.0] * 20)
    assert 0.0 < low < 0.5 < high < 1.0


def test_difference_is_paired() -> None:
    old = [0.1, 0.9, 0.4]
    assert difference([v + 0.1 for v in old], old) == pytest.approx((0.1, 0.1, 0.1))
