from __future__ import annotations

import threading
import time

from feed import FrameFeed


class FakeCamera:
    """drain スレッドの代わりに、一定間隔でフレーム番号を流す。"""

    def __init__(self, interval=0.02):
        self.interval = interval
        self.consumers = []
        self.stop_event = threading.Event()
        self.n = 0

    def add_consumer(self, fn):
        self.consumers.append(fn)

    def start_drain(self):
        def loop():
            while not self.stop_event.is_set():
                self.n += 1
                for fn in self.consumers:
                    fn(self.n, time.monotonic())
                time.sleep(self.interval)
        threading.Thread(target=loop, daemon=True).start()

    def stop_drain(self):
        self.stop_event.set()


def test_fresh_only_returns_frames_after_the_motion():
    cam = FakeCamera()
    feed = FrameFeed(cam)
    feed.start()
    try:
        time.sleep(0.1)
        moved_at = time.monotonic()
        n_at_move = cam.n
        frame = feed.fresh(after=moved_at)
        assert frame is not None and frame > n_at_move
    finally:
        feed.stop()


def test_fresh_times_out_when_camera_is_silent():
    cam = FakeCamera()
    feed = FrameFeed(cam)  # drain を始めない
    t = time.monotonic()
    assert feed.fresh(timeout=0.1) is None
    assert time.monotonic() - t < 1.0
