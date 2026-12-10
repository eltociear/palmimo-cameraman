"""カメラの「今」のフレームを取るための薄いラッパー。

``HeadCamera.read()`` を直接呼ぶと、首や体を動かす前にバッファに溜まった古いフレームが
返ってくることがある。ここではカメラの背景読み取り（drain）を回し、各フレームに
受け取った時刻を付けておく。``fresh(after=t)`` は時刻 t より後に届いたフレームだけを返すので、
「動き終わってから撮れた画像」で判断できる。

受け取った時刻は「露光した時刻」より少し遅い。動いた直後の 1 枚は動いている間に
露光していることがあるので、``skip=1`` でそれを読み捨てられる。
"""

from __future__ import annotations

import threading
import time


class FrameFeed:
    def __init__(self, camera) -> None:
        self._camera = camera
        self._cond = threading.Condition()
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        camera.add_consumer(self._on_frame)

    def start(self) -> None:
        self._camera.start_drain()

    def stop(self) -> None:
        try:
            self._camera.stop_drain()
        except Exception:  # 片付けの途中。カメラがもう閉じていても止まればよい
            pass

    def _on_frame(self, frame, ts: float) -> None:
        with self._cond:
            self._frame, self._ts = frame, ts
            self._seq += 1
            self._cond.notify_all()

    def fresh(self, *, after: float | None = None, skip: int = 0, timeout: float = 3.0):
        """``after``（既定は今）より後に届いたフレームを、``skip`` 枚読み捨ててから返す。

        ``timeout`` 秒以内に来なければ None。
        """
        after = time.monotonic() if after is None else after
        deadline = time.monotonic() + timeout
        with self._cond:
            if not self._wait(lambda: self._ts > after, deadline):
                return None
            target = self._seq + skip
            if not self._wait(lambda: self._seq >= target, deadline):
                return None
            return self._frame

    def _wait(self, ready, deadline: float) -> bool:
        while not ready():
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            self._cond.wait(left)
        return True

    def measure_fps(self, seconds: float = 2.0) -> float:
        """実際に届いているフレームの速さ（枚/秒）。"""
        with self._cond:
            start = self._seq
        time.sleep(seconds)
        with self._cond:
            return (self._seq - start) / seconds
