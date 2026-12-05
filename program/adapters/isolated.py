"""関数を、使い捨ての別プロセスで実行する(validate の推定1回に用いる)。

推定のたびに nutpie(numba)がコンパイルしたモデルのコードは、プロセスが終わるまで解放されない。
validate は推定を145回行うため、同じプロセスで続けるとメモリがたまり続けて足りなくなる
(2026年11月22日に確認。1回ごとに20〜95MB 増えた)。そこで推定1回ごとに子プロセスを作り、
終わったら子プロセスごと捨てる。
"""

import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor


def in_fresh_process(preload: Sequence[str] = ()) -> Callable[..., object]:
    """execute(fn, *args) の形で、fn(*args) を新しい子プロセスで実行して値を返す関数を作る。

    子プロセスは forkserver から作る。preload に挙げたモジュールは forkserver が最初に1回だけ
    読み込み、子プロセスはそれを受け継ぐ(重いライブラリの読み込みを毎回繰り返さないため)。
    読み込むだけでコンパイルはしないので、子プロセスどうしでメモリがたまることはない。
    fn と引数・戻り値は pickle できるものに限る。子プロセスの中の例外は、親でそのまま投げ直される。
    """
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(list(preload))

    def execute(fn: Callable[..., object], *args: object) -> object:
        with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
            return pool.submit(fn, *args).result()

    return execute
