"""run_config/load.py のテスト。決まりに合わない設定が、読むときにエラーになるか。"""

import re

import pytest

from core.scenario import Category
from run_config.load import DEFAULT_PATH, REPO_ROOT, load

ORIGINAL = DEFAULT_PATH.read_text(encoding="utf-8")


def test_loads_current_run_toml():
    config = load()
    assert config.paths.raw == REPO_ROOT / "data" / "raw"
    assert all(p.is_absolute() for p in vars(config.paths).values())
    assert set(config.sensitivity.shares_low) == set(Category)
    assert config.sensitivity.supplementary_ratios == (0.284, 0.898)
    assert config.sensitivity.reference_elasticities == (1.2, 1.0)
    assert config.mcmc_validate.seed != config.mcmc_forecast.seed


def _load_with(tmp_path, old: str, new: str):
    """run.toml の old(1か所だけ)を new に替えた一時ファイルを読む。"""
    assert len(re.findall(re.escape(old), ORIGINAL)) == 1, old
    path = tmp_path / "run.toml"
    path.write_text(ORIGINAL.replace(old, new), encoding="utf-8")
    return load(path)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('results = "results"', 'results = "results"\nextra = "x"'),  # 知らない項目
        ('results = "results"\n', ""),  # 足りない項目
        ('"官需・公共" = 0.8', '"官需・公共" = 1.2'),  # 割合が0〜1の外
        ('"研究開発" = 0.4', '"研究開発" = 0.7'),  # 低めが高めより大きい
        ("last_weight = 0.5", "last_weight = 0.6"),  # 重みの平均が1でない
        ("ratios = [0.284, 0.898]", "ratios = [0.284, 0.0]"),  # 補正予算の倍率が正でない
        ("ratios = [0.284, 0.898]", "ratios = []"),  # 補正予算の倍率がない
        ("interval = 0.95", "interval = 1.0"),  # 信頼区間の幅が0〜1の外
    ],
)
def test_rejects_invalid_values(tmp_path, old, new):
    with pytest.raises(ValueError):
        _load_with(tmp_path, old, new)


@pytest.mark.parametrize("value", ["0", "1.5", "true"])
def test_rejects_non_positive_integer_mcmc_counts(tmp_path, value):
    # [mcmc.validate] の chains だけを替える
    old = "[mcmc.validate]  # 検証(4章)。選定期間の140回とテスト期間の5回を推定するため、組を減らせるように本番と分けておく\nchains = 4"
    new = old.replace("chains = 4", f"chains = {value}")
    with pytest.raises(ValueError):
        _load_with(tmp_path, old, new)


def test_rejects_negative_seed(tmp_path):
    with pytest.raises(ValueError):
        _load_with(tmp_path, "seed = 1", "seed = -1")
