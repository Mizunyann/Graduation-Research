"""ネットからファイルを受け取る(README 3章 adapters/sources/)。

受け取ったバイト列は、文字コードや形式を変えずにそのまま返す。
"""

import time
from collections.abc import Callable, Mapping

import requests

TIMEOUT = (10, 60)
"""(接続, 読み込み)の待ち時間の上限(秒)。"""

RETRY_WAITS = (1, 2, 4, 8, 16)
"""再試行の前に待つ秒数。この数だけ再試行する(IMF の API は混雑の応答が続くことがあるため5回とする)。"""

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
"""再試行する応答の番号(混雑とサーバー側の誤り)。"""

USER_AGENT = "graduation-research-fetch/1.0"

Downloader = Callable[[str, Mapping[str, str]], bytes]
"""(URL, 問い合わせの引数)を受け取り、受け取ったバイト列を返す関数の型。テストで差し替える。"""


class DownloadError(RuntimeError):
    """ファイルを受け取れなかった。"""


def download(url: str, params: Mapping[str, str] | None = None) -> bytes:
    """URL のファイルを受け取る。

    つながらない場合と、RETRY_STATUS の応答の場合は、RETRY_WAITS の間を空けて再試行する。
    それ以外の誤りの応答(403、404 など)は再試行せずにエラーにする。

    Raises:
        DownloadError: 再試行しても受け取れなかった場合と、再試行しない誤りの応答の場合。
    """
    last_error: Exception | None = None
    for wait in (0, *RETRY_WAITS):
        time.sleep(wait)
        try:
            response = requests.get(
                url, params=params, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT}
            )
        except (requests.ConnectionError, requests.Timeout) as e:
            last_error = e
            continue
        if response.status_code in RETRY_STATUS:
            last_error = DownloadError(f"応答 {response.status_code}")
            continue
        if response.status_code == 403:
            raise DownloadError(
                f"{url} が自動の取得を拒んだ(403)。手で置くファイル(Manual)として扱うこと。"
            )
        if not response.ok:
            raise DownloadError(f"{url} を受け取れなかった(応答 {response.status_code})。")
        return response.content
    raise DownloadError(f"{url} を受け取れなかった(再試行 {len(RETRY_WAITS)} 回)：{last_error}")
