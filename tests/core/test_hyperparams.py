"""core/hyperparams.py のテスト。候補と固定値は規則だけで決まるため、仕様書の値を正解とする。"""

from itertools import product

import pytest

from core import hyperparams as hp
from core.hyperparams import Hyperparams, stage1_candidates, stage2_candidates


def test_stage1_has_nine_candidates_with_fixed_lambda_theta():
    candidates = stage1_candidates()
    assert len(candidates) == 9
    assert {(c.p, c.q_g) for c in candidates} == set(product((1, 2, 4), (0, 2, 4)))
    assert {(c.lam, c.theta) for c in candidates} == {(0.2, 0.25)}


def test_stage2_has_twelve_candidates_with_one_overlap():
    choice = Hyperparams(2, 4, 0.2, 0.25)
    candidates = stage2_candidates(choice)
    assert len(candidates) == 12
    assert {(c.p, c.q_g) for c in candidates} == {(2, 4)}
    assert {(c.lam, c.theta) for c in candidates} == set(
        product((0.05, 0.1, 0.2, 0.4), (0.25, 0.5, 0.75))
    )
    # 1段階目と重なるのは λ=0.2, θ=0.25 の1通りだけ(Research-Spec.md 4章の4.)
    assert set(candidates) & set(stage1_candidates()) == {choice}


@pytest.mark.parametrize(
    "args",
    [(0, 0, 0.2, 0.25), (1, -1, 0.2, 0.25), (1, 0, 0.0, 0.25), (1, 0, 0.2, 0.0), (1, 0, 0.2, 1.0)],
)
def test_rejects_out_of_range(args):
    with pytest.raises(ValueError):
        Hyperparams(*args)


def test_fixed_values_match_spec():
    # Research-Spec.md 7.3.6節の表
    assert hp.EXOGENOUS_LAG == 1
    assert hp.DUMMY_LAG == 2
    assert hp.WIDE_PRIOR_SCALE == 100.0
    assert hp.ERROR_SCALE_PRIOR_SCALE == 2.0
    assert hp.LKJ_ETA == 2.0
