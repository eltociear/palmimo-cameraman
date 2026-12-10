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


def test_skip_discards_frames_exposed_during_motion():
    cam = FakeCamera()
    feed = FrameFeed(cam)
    feed.start()
    try:
        time.sleep(0.05)
        moved_at = time.monotonic()
        first = feed.fresh(after=moved_at)
        second = feed.fresh(after=moved_at, skip=1)
        assert second > first
    finally:
        feed.stop()


def test_self_check_reports_fps_and_detection_time():
    import numpy as np

    import main
    from status import Monitor
    from vision import Group

    class Cam(FakeCamera):
        def start_drain(self):
            def loop():
                while not self.stop_event.is_set():
                    for fn in self.consumers:
                        fn(np.zeros((48, 64, 3), np.uint8), time.monotonic())
                    time.sleep(0.05)
            threading.Thread(target=loop, daemon=True).start()

    class Finder:
        def find(self, frame, expressions=False):
            time.sleep(0.01)
            return Group([])

    cam = Cam()
    feed = FrameFeed(cam)
    feed.start()
    monitor = Monitor()
    try:
        diag = main.self_check(feed, Finder(), monitor)
    finally:
        feed.stop()
    assert 5 < diag["camera_fps"] < 30 and diag["frame"] == "64x48" and diag["detect_ms"] >= 10
    assert monitor.snapshot()["diagnostics"] == diag


def test_connect_hints_cover_the_usual_suspects():
    import palmimo_sdk as sdk

    import main

    assert "AC アダプタ" in main.connect_hint(sdk.PortDetectionError("no port"))
    assert "ほかのアプリ" in main.connect_hint(sdk.ResourceBusyError.__new__(sdk.ResourceBusyError))
    assert main.connect_hint(ValueError("x")) is None
    assert "カメラ" in main.connect_hint(RuntimeError("Cannot open camera 0"))
    assert "ダウンロード" in main.connect_hint(RuntimeError("piper is not available: ConnectionError: timed out"))
