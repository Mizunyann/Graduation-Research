"""core/timeline.py のテスト。期間と検証の起点は規則だけで決まるため、仕様書の値を正解とする。"""

from core.period import quarters
from core.timeline import (
    COMMON,
    ELASTICITY_HALVES,
    FORECAST,
    FULL_SAMPLE,
    SELECTION,
    SELECTION_ORIGINS,
    TAX_ELASTICITY_YEARS,
    TEST,
    TEST_HORIZON_GROUPS,
    TEST_ORIGINS,
)


def _span(index):
    return (str(index[0]), str(index[-1]), len(index))


def test_periods():
    assert _span(FULL_SAMPLE) == ("1994Q1", "2026Q2", 130)
    assert _span(SELECTION) == ("2012Q4", "2021Q4", 37)
    assert _span(TEST) == ("2022Q1", "2026Q2", 18)
    assert _span(FORECAST) == ("2026Q3", "2032Q1", 23)
    assert _span(COMMON) == ("2026Q3", "2027Q1", 3)
    assert list(TAX_ELASTICITY_YEARS) == list(range(1996, 2026))
    # 税収弾性値の確かめの前後半(7.6節)は15年度ずつ
    assert [list(half) for half in ELASTICITY_HALVES] == [list(range(1996, 2011)), list(range(2011, 2026))]


def test_selection_origins_match_spec_table():
    # Research-Spec.md 4章の2.「選定期間の起点」の表
    expected = {
        "2012Q4": 4,
        "2014Q4": 8,
        "2015Q4": 8,
        "2016Q4": 8,
        "2017Q4": 6,
        "2018Q4": 2,
        "2020Q4": 4,
    }
    assert {str(o.origin): o.horizons for o in SELECTION_ORIGINS} == {
        k: range(1, n + 1) for k, n in expected.items()
    }


def test_test_origins_reach_end_of_test_period():
    # Research-Spec.md 4章の2.「テスト期間の起点」。どれも2026Q2まで予測する(最長18期先)
    assert [str(o.origin) for o in TEST_ORIGINS] == [f"{y}Q4" for y in range(2021, 2026)]
    assert [o.horizons for o in TEST_ORIGINS] == [range(1, n + 1) for n in (18, 14, 10, 6, 2)]
    for o in TEST_ORIGINS:
        assert o.origin + o.horizons[-1] == TEST[-1]


def test_test_horizon_groups():
    assert TEST_HORIZON_GROUPS == (range(1, 5), range(5, 9), range(9, 19))


def test_periods_are_contiguous():
    assert list(SELECTION) + list(TEST) == list(quarters(SELECTION[0], FULL_SAMPLE[-1]))
    assert FORECAST[0] == FULL_SAMPLE[-1] + 1


def test_debt_term_periods_cover_full_sample_years_in_order():
    from core.timeline import DEBT_TERM_PERIODS, FULL_SAMPLE

    spans = list(DEBT_TERM_PERIODS.values())
    assert spans[0][0] == FULL_SAMPLE[0].year
    assert spans[-1][1] == FULL_SAMPLE[-1].year
    for (_, last), (first, _) in zip(spans, spans[1:]):
        assert first == last + 1


def test_refit_exclusions_lie_within_full_sample():
    from core.timeline import FULL_SAMPLE, REFIT_EXCLUSIONS

    for first, last in REFIT_EXCLUSIONS.values():
        assert FULL_SAMPLE[0].year <= first <= last <= FULL_SAMPLE[-1].year
