"""別プロセスでの実行(adapters/isolated.py)のテスト。"""

import os
import pickle

import pytest

from adapters.isolated import in_fresh_process


def _pid_and_sum(a, b):
    return os.getpid(), a + b


def _fail():
    raise ValueError("子プロセスの中のエラー")


def test_runs_in_a_new_process_each_time():
    execute = in_fresh_process()
    first_pid, total = execute(_pid_and_sum, 1, 2)
    second_pid, _ = execute(_pid_and_sum, 3, 4)
    assert total == 3
    assert first_pid != os.getpid()
    assert first_pid != second_pid  # 推定1回ごとに子プロセスを捨てる


def test_exception_in_child_is_raised_in_parent():
    with pytest.raises(ValueError, match="子プロセスの中のエラー"):
        in_fresh_process()(_fail)


def test_validate_arguments_can_be_sent_to_a_child_process():
    """validate が子プロセスに渡すもの(実データの表、宣言、予測の手法)は pickle できる。"""
    from adapters import variables
    from adapters.models.bayesian_var import BayesianVAR
    from adapters.models.random_walk import RandomWalk
    from core.dummies import DUMMIES

    specs = [plugin.spec for plugin in variables.registered()] + [d.spec for d in DUMMIES]
    for obj in (specs, BayesianVAR(4, 3000, 1000, 1), RandomWalk(12000, 1)):
        assert pickle.loads(pickle.dumps(obj)) is not None
