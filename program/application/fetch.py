"""fetch 段階：取得先ごとの取得処理を順に呼び、data/raw/ に保存する(README 3章 application/)。

ネットにつなぐのはこの段階だけとする。
"""

from collections.abc import Mapping, Sequence

from application.ports import DataSource


def run(sources: Sequence[DataSource], refetch: Mapping[str, frozenset[str]]) -> None:
    """取得先を順に取得する。

    取り直す指定に知らない取得先や名前があれば、取得を始める前にエラーにする。

    Args:
        sources: 取得先。
        refetch: 取得先の名前 → 取り直すものの名前。
    """
    by_name: dict[str, DataSource] = {}
    for source in sources:
        if source.name in by_name:
            raise ValueError(f"取得先の名前が重なっている：{source.name}")
        by_name[source.name] = source
    for name, keys in refetch.items():
        if name not in by_name:
            raise ValueError(f"取り直す指定の取得先がない：{name}")
        unknown = keys - by_name[name].keys
        if unknown:
            raise ValueError(f"取り直す指定の {name} に {', '.join(sorted(unknown))} はない。")
    for source in sources:
        source.fetch(refetch.get(source.name, frozenset()))
