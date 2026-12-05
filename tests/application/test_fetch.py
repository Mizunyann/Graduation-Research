"""fetch 段階(application/fetch.py)のテスト。"""

import pandas as pd
import pytest

from application import fetch
from fakes import FakeDataSource


@pytest.fixture
def sources():
    return [
        FakeDataSource("boj", {"PF02": pd.DataFrame(), "FM02": pd.DataFrame()}),
        FakeDataSource("cbo", {"projections": pd.DataFrame()}),
    ]


def test_fetches_all_sources_with_their_refetch(sources):
    fetch.run(sources, {"boj": frozenset({"PF02"})})
    assert sources[0].fetch_calls == [frozenset({"PF02"})]
    assert sources[1].fetch_calls == [frozenset()]


@pytest.mark.parametrize(
    "refetch", [{"unknown": frozenset({"x"})}, {"boj": frozenset({"PF02", "zzz"})}]
)
def test_unknown_refetch_stops_before_fetching(sources, refetch):
    with pytest.raises(ValueError):
        fetch.run(sources, refetch)
    assert all(s.fetch_calls == [] for s in sources)


def test_duplicated_source_names_are_an_error():
    twins = [FakeDataSource("boj", {}), FakeDataSource("boj", {})]
    with pytest.raises(ValueError, match="重なっている"):
        fetch.run(twins, {})
