"""カメラの「今」のフレームを取るための薄いラッパー。

``HeadCamera.read()`` を直接呼ぶと、首や体を動かす前にバッファに溜まった古いフレームが
返ってくることがある。ここではカメラの背景読み取り（drain）を回し、各フレームに
受け取った時刻を付けておく。``fresh(after=t)`` は時刻 t より後に届いたフレームだけを返すので、
「動き終わってから撮れた画像」で判断できる。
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
        camera.add_consumer(self._on_frame)

    def start(self) -> None:
        self._camera.start_drain()

    def stop(self) -> None:
        self._camera.stop_drain()

    def _on_frame(self, frame, ts: float) -> None:
        with self._cond:
            self._frame, self._ts = frame, ts
            self._cond.notify_all()

    def fresh(self, *, after: float | None = None, timeout: float = 3.0):
        """``after``（既定は今）より後に届いたフレームを待って返す。来なければ None。"""
        after = time.monotonic() if after is None else after
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._ts <= after:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)
            return self._frame
