"""main.py のテスト。段階の受け取り方と実行の順だけを確かめる。

段階の中身(application と adapters)には依存しないよう、段階の関数は呼ばれたことを記録するだけの
関数に差し替える。段階の中身のテストは、各段階を実装するときにその段階のテストとして書く。
"""

from pathlib import Path

import pytest

import main

README_ORDER = [
    "fetch",
    "preprocess",
    "describe",
    "validate",
    "scenarios",
    "forecast",
    "sensitivity",
    "report",
]


@pytest.fixture
def calls(monkeypatch):
    """段階の関数と設定の読み込みを差し替え、呼ばれた順を記録する。"""
    record: list[str] = []
    stages = {name: (lambda config, args, name=name: record.append(name)) for name in main.STAGES}
    monkeypatch.setattr(main, "STAGES", stages)

    def fake_load(path):
        record.append(f"load:{Path(path).name}")
        return object()

    monkeypatch.setattr(main, "load", fake_load)
    return record


def test_stage_order_matches_readme():
    assert list(main.STAGES) == README_ORDER


def test_runs_stages_in_fixed_order(calls):
    main.main(["forecast", "validate"])
    assert calls == ["load:run.toml", "validate", "forecast"]


def test_config_option_is_passed_to_load(calls, tmp_path):
    main.main(["report", "--config", str(tmp_path / "other.toml")])
    assert calls == ["load:other.toml", "report"]


@pytest.mark.parametrize("argv", [[], ["unknown"], ["fetch", "fetch"]])
def test_rejects_bad_arguments(calls, argv):
    with pytest.raises(SystemExit):
        main.main(argv)
    assert calls == []  # 設定を読む前に止まる


def test_refetch_is_parsed_into_pairs(monkeypatch):
    received = {}
    monkeypatch.setattr(main, "load", lambda path: object())
    monkeypatch.setattr(main, "STAGES", {"fetch": lambda config, args: received.update(r=args.refetch)})
    main.main(["fetch", "--refetch", "boj:PF02", "--refetch", "esri_qe:gaku-jk"])
    assert received["r"] == [("boj", "PF02"), ("esri_qe", "gaku-jk")]


@pytest.mark.parametrize(
    "argv",
    [
        ["fetch", "--refetch", "boj"],  # 取得先だけの指定は受け付けない
        ["fetch", "--refetch", ":PF02"],
        ["fetch", "--refetch", "boj:"],
        ["preprocess", "--refetch", "boj:PF02"],  # fetch と一緒でなければ書けない
    ],
)
def test_rejects_bad_refetch(calls, argv):
    with pytest.raises(SystemExit):
        main.main(argv)
    assert calls == []


def test_restart_only_with_validate(calls):
    with pytest.raises(SystemExit):
        main.main(["forecast", "--restart"])
    assert calls == []
    main.main(["validate", "--restart"])
    assert calls == ["load:run.toml", "validate"]


def test_seed_spread_only_with_validate_and_without_restart(calls):
    for argv in (["forecast", "--seed-spread"], ["validate", "--seed-spread", "--restart"]):
        with pytest.raises(SystemExit):
            main.main(argv)
    assert calls == []
    main.main(["validate", "--seed-spread"])
    assert calls == ["load:run.toml", "validate"]


def test_test_fits_only_with_validate_and_alone(calls):
    for argv in (
        ["forecast", "--test-fits"],
        ["validate", "--test-fits", "--restart"],
        ["validate", "--test-fits", "--seed-spread"],
    ):
        with pytest.raises(SystemExit):
            main.main(argv)
    assert calls == []
    main.main(["validate", "--test-fits"])
    assert calls == ["load:run.toml", "validate"]


def test_drivers_only_with_forecast(calls):
    with pytest.raises(SystemExit):
        main.main(["validate", "--drivers"])
    assert calls == []
    main.main(["forecast", "--drivers"])
    assert calls == ["load:run.toml", "forecast"]


def test_case_only_with_sensitivity(calls):
    with pytest.raises(SystemExit):
        main.main(["forecast", "--case", "shares_low"])
    args = main.parse_args(["sensitivity", "--case", "shares_low", "--case", "elasticity_1.2"])
    assert args.case == ["shares_low", "elasticity_1.2"]
    assert main.parse_args(["sensitivity"]).case == []
