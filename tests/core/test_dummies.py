"""core/dummies.py のテスト。1とする四半期は規則だけで決まるため、仕様書の値を正解とする。"""

from datetime import date

from core.dummies import DUMMIES, EVENTS, TAX_HIKES, TAX_RUSHES
from core.hyperparams import DUMMY_LAG
from core.period import quarter
from core.variable_spec import Form, Role, Seasonal


def _quarters(dummies):
    return [str(d.quarter) for d in dummies]


def test_ten_dummies_with_unique_names():
    assert len(DUMMIES) == 10
    assert len({d.spec.name for d in DUMMIES}) == 10
    assert DUMMIES == (*EVENTS, *TAX_HIKES, *TAX_RUSHES)


def test_event_quarters():
    # Research-Spec.md 6.3節の2.の表。四半期の最後の月に起きた出来事は次の四半期とする
    assert _quarters(EVENTS) == ["1995Q1", "2008Q4", "2011Q2", "2020Q2"]


def test_tax_hike_and_rush_quarters():
    # Research-Spec.md 6.3節の3.の表
    assert _quarters(TAX_HIKES) == ["1997Q2", "2014Q2", "2019Q4"]
    assert _quarters(TAX_RUSHES) == ["1997Q1", "2014Q1", "2019Q3"]


def test_base_days():
    # Research-Spec.md 6.3節の2.・3.の表。駆け込みダミーの基準の日は、その前の引き上げの日とする
    assert [d.day for d in EVENTS] == [
        date(1995, 1, 17),
        date(2008, 9, 15),
        date(2011, 3, 11),
        date(2020, 3, 11),
    ]
    hikes = [date(1997, 4, 1), date(2014, 4, 1), date(2019, 10, 1)]
    assert [d.day for d in TAX_HIKES] == hikes
    assert [d.day for d in TAX_RUSHES] == hikes


def test_bases():
    # Research-Spec.md 6.3節の2.・3.の表の括弧の中。駆け込みダミーは、その後の引き上げと同じ
    assert [d.basis for d in EVENTS] == [
        "発生",
        "リーマン・ブラザーズの破綻",
        "発生",
        "WHOのパンデミック宣言",
    ]
    rates = ["3%→5%", "5%→8%", "8%→10%、軽減税率の導入"]
    assert [d.basis for d in TAX_HIKES] == rates
    assert [d.basis for d in TAX_RUSHES] == rates


def test_declarations():
    for d in DUMMIES:
        assert d.spec.role is Role.EXOGENOUS
        assert d.spec.form is Form.BINARY
        assert d.spec.seasonal is Seasonal.NONE
        assert d.spec.unit == "なし"


def test_quarters_removed_from_estimation():
    # Research-Spec.md 6.3節「ダミー変数で取り除かれる期の合計」：1とした期とその後の q_d 期
    removed = {d.quarter + lag for d in DUMMIES for lag in range(DUMMY_LAG + 1)}
    spans = [
        ("1995Q1", "1995Q3"),
        ("1997Q1", "1997Q4"),
        ("2008Q4", "2009Q2"),
        ("2011Q2", "2011Q4"),
        ("2014Q1", "2014Q4"),
        ("2019Q3", "2020Q4"),
    ]
    expected = set()
    for start, end in spans:
        q = quarter(start)
        while q <= quarter(end):
            expected.add(q)
            q += 1
    assert removed == expected
    assert len(removed) == 23
