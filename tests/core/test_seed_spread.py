"""種によるぶれの判断の式(core/seed_spread.py)のテスト。"""

import pytest

from core import seed_spread as spread


def test_seeds_do_not_overlap_original_or_forecast_seeds():
    assert len(spread.SEEDS) == 4
    assert not {1, 2} & set(spread.SEEDS)  # 検証の種(1)と本番の種(2)


def test_width_is_max_minus_min():
    assert spread.width([1.0, 1.3, 0.9]) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        spread.width([1.0])


def test_best_and_top_two():
    scores = {"a": 1.2, "b": 0.9, "c": 1.0}
    assert spread.best(scores) == "b"
    assert spread.top_two(scores) == ("b", "c")
    with pytest.raises(ValueError):
        spread.top_two({"a": 1.0})


def test_threshold_is_twice_the_larger_width():
    assert spread.threshold([0.01, 0.03]) == pytest.approx(0.06)


def test_additions_are_candidates_closer_than_the_limit_except_top_two():
    scores = {"a": 1.00, "b": 1.01, "c": 1.05, "d": 1.06, "e": 1.20}
    assert spread.additions(scores, 0.06) == ("c",)  # d は差 0.06 で、未満ではない
    assert spread.additions(scores, 0.0) == ()


def test_within_width_uses_absolute_difference():
    assert spread.within_width(-0.01, 0.01)
    assert not spread.within_width(0.02, 0.01)
