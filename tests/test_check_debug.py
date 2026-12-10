"""点検モード、判断の記録、首の待ち時間、main() の通し。"""

import json
import urllib.request

import numpy as np
import pytest

from cameraman import NECK_DEG_PER_S, NECK_SETTLE_S, Cameraman
from check import run_check
from status import DebugTrail, Monitor
from tests.sim import Person, World, args
from vision import Face, Group


def make(w, tmp_path, trail=None, **over):
    return Cameraman(w, w, w, tmp_path, args(**over), clock=w.clock, trail=trail)


def test_neck_waits_long_enough_for_a_full_swing(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path)
    t0 = w.t
    m.point(-22.0, None)
    small = w.t - t0
    t1 = w.t
    m.point(22.0, None)  # 44° 振る
    big = w.t - t1
    assert big >= NECK_SETTLE_S + 44 / NECK_DEG_PER_S - 1e-9
    assert big > small


def test_check_mode_passes_on_a_healthy_robot(tmp_path):
    w = World([Person(0, smile=0.8)])
    m = make(w, tmp_path)
    m.monitor = Monitor()
    items = run_check(m)
    by = {i.name: i for i in items}
    assert by["スピーカー"].ok and by["カメラ"].ok and by["顔の検出"].ok and by["脚"].ok
    assert all(by[f"首（{d}）"].ok for d in "右左上下")
    assert by["保存"].ok and list(tmp_path.glob("*.jpg"))
    assert m.monitor.snapshot()["diagnostics"]["check"]
    assert any("ぜんぶばっちり" in s for s in w.said)


def test_check_mode_catches_a_reversed_neck_and_a_tired_leg(tmp_path):
    w = World([Person(0)], yaw_sign=-1, trip_on="backward")
    m = make(w, tmp_path)
    m.monitor = Monitor()
    by = {i.name: i for i in run_check(m)}
    assert by["首（右）"].ok is False and by["脚"].ok is False
    assert any("うまくいかないところ" in s for s in w.said)


def test_check_mode_does_not_walk_when_back_steps_are_zero(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path, max_back_steps=0)
    m.monitor = Monitor()
    run_check(m)
    assert "backward" not in w.moves


def test_debug_trail_records_decisions_and_keeps_a_limit(tmp_path):
    trail = DebugTrail(tmp_path / "debug", limit=5)
    w = World([Person(-10), Person(10)])
    m = make(w, tmp_path, trail=trail)
    assert m.compose()
    labels = [e["label"] for e in trail.entries()]
    assert "survey-result" in labels and "composed" in labels
    assert len(labels) <= 5 and len(list((tmp_path / "debug").glob("*.jpg"))) == len(labels)


def test_gallery_serves_debug_only_when_enabled(tmp_path):
    from gallery import serve

    trail = DebugTrail(tmp_path / "debug")
    img = np.full((480, 640, 3), 120, np.uint8)
    name = trail.add("composed", img, Group([Face(0.4, 0.3, 0.5, 0.45, 0.9)]), "真ん中に入った")
    g = serve(tmp_path / "photos", 0, "http://x/", Monitor(), trail=trail, live=False)
    base = f"http://127.0.0.1:{g.server_address[1]}"
    try:
        es = json.loads(urllib.request.urlopen(base + "/debug.json", timeout=5).read())
        assert es[0]["name"] == name and es[0]["note"] == "真ん中に入った"
        assert urllib.request.urlopen(base + "/debug/" + name, timeout=5).read()[:2] == b"\xff\xd8"
        assert "判断の記録" in urllib.request.urlopen(base + "/debug", timeout=5).read().decode()
        page = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        assert '<button hidden id="eye"' in page
        for bad in ("/live.mjpg", "/debug/000999-nope.jpg", "/debug/../photos.json"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad, timeout=5)
    finally:
        g.shutdown()
    g = serve(tmp_path / "photos", 0, "http://x/", Monitor())  # 記録なし
    try:
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{g.server_address[1]}/debug.json", timeout=5)
    finally:
        g.shutdown()


class FakeCamera:
    """HeadCamera の代わり: start_drain したら別スレッドでフレームを配る。"""

    def __init__(self):
        import threading

        self._consumers, self._stop, self._threading = [], threading.Event(), threading

    def add_consumer(self, fn):
        self._consumers.append(fn)

    def start_drain(self):
        import time

        def pump():
            while not self._stop.is_set():
                frame = np.full((480, 640, 3), 128, np.uint8)
                for fn in self._consumers:
                    fn(frame, time.monotonic())
                time.sleep(0.02)

        self._t = self._threading.Thread(target=pump, daemon=True)
        self._t.start()

    def stop_drain(self):
        self._stop.set()


class FakeRobot(World):
    """main() から見た Palmimo。動きは World、時間は本物（run は少しだけ眠る）。"""

    def __init__(self, stop_after_runs=None):
        super().__init__([Person(0, smile=0.9)])
        self.camera = FakeCamera()
        self.is_connected = False
        self.has_connectable_resource = True
        self.parked = 0
        self.runs = 0
        self.stop_after_runs = stop_after_runs

    def connect(self):
        self.is_connected = True
        return self

    def disconnect(self, park=True):
        self.parked += 1
        self.is_connected = False

    def run(self, seconds=None, steps=None):
        self.runs += 1
        if self.stop_after_runs and self.runs >= self.stop_after_runs:
            raise KeyboardInterrupt  # Portal の「停止」
        super().run(seconds=seconds, steps=steps)


@pytest.mark.parametrize("mode", ["check", "run"])
def test_main_runs_end_to_end_and_always_parks(tmp_path, monkeypatch, mode):
    import time as _time

    import main
    import vision

    robot = FakeRobot(stop_after_runs=60)
    monkeypatch.setattr(main, "build_robot", lambda a: robot)

    class Finder:  # 本物のモデルの代わりに、World の見え方で顔を返す
        def __init__(self, *a, **k):
            pass

        def find(self, frame, *, expressions=False):
            return robot.find(frame, expressions=expressions)

        def close(self):
            pass

    monkeypatch.setattr(vision, "FaceFinder", Finder)
    monkeypatch.setattr(main.FrameFeed, "measure_fps", lambda self, seconds=2.0: 15.0)
    sleeps = {"n": 0}
    real_sleep = _time.sleep

    def fake_sleep(s):  # check の後の「停止まで待つ」ループを止める
        sleeps["n"] += 1
        if sleeps["n"] > 3 and s >= 1.0:
            raise KeyboardInterrupt
        real_sleep(min(s, 0.01))

    monkeypatch.setattr(main.time, "sleep", fake_sleep)
    main.main(["--mode", mode, "--port", "0", "--data-dir", str(tmp_path), "--max-back-steps", "1"])
    assert robot.parked >= 1  # どの終わり方でもトルクを抜く


def test_without_the_expression_model_it_shoots_without_waiting_for_smiles(tmp_path):
    """libEGL が無くて表情モデルを読み込めない機械でも、笑顔待ちで止まらずに撮る。"""
    w = World([Person(0, smile=0.0)])
    w.expressions_available = False
    m = make(w, tmp_path, smile_timeout=30.0)
    m.compose()
    t0 = w.t
    shot = m.shoot()
    assert shot is not None and w.t - t0 < 15.0  # 30 秒待たない
    m.monitor = Monitor()
    by = {i.name: i for i in run_check(m)}
    assert by["表情モデル"].ok is False and "libegl1" in by["表情モデル"].detail


def test_face_finder_falls_back_when_the_landmarker_cannot_load(monkeypatch):
    from mediapipe.tasks.python import vision as mp_vision

    import vision

    def broken(options):
        raise OSError("libEGL.so.1: cannot open shared object file")

    monkeypatch.setattr(mp_vision.FaceLandmarker, "create_from_options", staticmethod(broken))
    f = vision.FaceFinder()
    assert not f.expressions_available and "libEGL" in f.expression_error
    g = f.find(np.full((480, 640, 3), 128, np.uint8), expressions=True)
    assert len(g) == 0
    f.close()
