"""実機に近い通し運転: SDK の本物の Palmimo（動きの計算・首・保護・起き上がり・park）と本物のカメラ処理
（HeadCamera が動画ファイルを読む）、本物の表情モデル・Speaker（声の合成まで）で main.py を動かす。
偽物はサーボ（書いた位置を覚えるだけ）と顔の表示（つながない）だけ。

    uv run python scripts/rig.py --video scene.avi --mode check --seconds 60
    uv run python scripts/rig.py --video scene.avi --mode run --seconds 120 -- --max-back-steps 1

--seconds たったら Portal の「停止」と同じ SIGTERM を自分に送り、片付け（park）まで通す。
音は鳴らさない（--play で鳴らす）。動画が無ければ灰色の動画を作る（顔なし）。
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from palmimo_sdk import HeadCamera, HeadCameraConfig, Palmimo, Speaker, SpeakerConfig  # noqa: E402
from palmimo_sdk.io.base import ServoDriver  # noqa: E402

import main  # noqa: E402


class FakeServoDriver(ServoDriver):
    """書いた目標位置を覚えて、そのまま「今の位置」として返すサーボ。"""

    def __init__(self) -> None:
        from palmimo_sdk.kinematics import LEG_MOTORS
        from palmimo_sdk.thermal import NECK_MOTORS

        self._connected = False
        self.positions: dict[str, int] = {m: 2048 for m in (*LEG_MOTORS, *NECK_MOTORS)}  # 中立で置いてある
        self.writes = 0

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def _write_positions(self, positions: dict[str, int]) -> None:
        self.positions.update(positions)
        self.writes += 1

    def read_positions(self) -> dict[str, int]:
        return dict(self.positions)


class LoopingCapture:
    """動画ファイルを、本物のカメラのように一定の速さ（fps）でくり返し流す cv2.VideoCapture。"""

    def __init__(self, path, *a, fps: float = 10.0) -> None:
        self._real = _RealCapture(path, *a)
        self._path, self._dt, self._next = path, 1.0 / fps, time.monotonic()

    def isOpened(self):  # noqa: N802
        return self._real.isOpened()

    def set(self, *a):
        return True

    def get(self, *a):
        return self._real.get(*a)

    def read(self):
        delay = self._next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next = max(self._next + self._dt, time.monotonic())
        ok, frame = self._real.read()
        if not ok:
            self._real.release()
            self._real = _RealCapture(self._path)
            ok, frame = self._real.read()
        return ok, frame

    def grab(self):
        return self.read()[0]

    def release(self):
        self._real.release()


_RealCapture = cv2.VideoCapture

TICKS_PER_DEG = 4096 / 360
BODY = {"deg": 0.0, "motion": None}
BODY_DEG_PER_S = 30.0  # 体の回る速さ（キャリブレーション前の推測値と同じ）


class RigPalmimo(Palmimo):
    """体の回転（rotate_left / rotate_right を run した時間）を、カメラの景色に反映する Palmimo。"""

    def rotate_right(self):
        BODY["motion"] = +1
        return super().rotate_right()

    def rotate_left(self):
        BODY["motion"] = -1
        return super().rotate_left()

    def stop(self):
        BODY["motion"] = None
        return super().stop()

    def run(self, *, seconds=None, steps=None):
        if BODY["motion"] and seconds:
            BODY["deg"] += BODY["motion"] * BODY_DEG_PER_S * seconds
        return super().run(seconds=seconds, steps=steps)
PX_PER_DEG = 20.0  # 1280 px ≒ 64°（キャリブレーション前の推測値 65° に近い）


class SceneCapture:
    """首の向き（サーボに書いた neck_yaw）に合わせて、大きな景色から 1280x720 を切り出すカメラ。

    首を右に振れば景色が左へ流れる。stuck=True なら首の向きを無視する（首が動かない故障）。
    """

    def __init__(self, scene, driver, *, fps: float = 10.0, stuck: bool = False, empty=None,
                 cycle: tuple[float, float] | None = None) -> None:
        self.scene, self.driver, self.stuck = scene, driver, stuck
        self.empty, self.cycle, self.t0 = empty, cycle, time.monotonic()
        self._dt, self._next = 1.0 / fps, time.monotonic()

    def isOpened(self):  # noqa: N802
        return True

    def set(self, *a):
        return True

    def get(self, *a):
        return 0.0

    def read(self):
        delay = self._next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next = max(self._next + self._dt, time.monotonic())
        yaw = 0.0 if self.stuck else (self.driver.positions.get("neck_yaw", 2048) - 2048) / TICKS_PER_DEG
        yaw += BODY["deg"]  # 体ごと回った分
        scene = self.scene
        if self.cycle:  # 人が来て（on 秒）、去る（off 秒）をくり返す
            on, off = self.cycle
            if (time.monotonic() - self.t0) % (on + off) >= on:
                scene = self.empty
        h, w = scene.shape[:2]
        x0 = int(round(w / 2 + yaw * PX_PER_DEG - 640))
        x0 = max(0, min(w - 1280, x0))
        y0 = (h - 720) // 2
        return True, scene[y0:y0 + 720, x0:x0 + 1280].copy()

    def grab(self):
        return True

    def release(self):
        pass


def make_scene(face_path: Path, angles: list[float]):
    """横 180° ぶんの景色に、指定した角度（正面が 0、右が +）へ顔を置く。"""
    face = cv2.resize(cv2.imread(str(face_path)), (150, 188))
    w, h = int(180 * PX_PER_DEG) + 1280, 1200
    scene = np.full((h, w, 3), 120, np.uint8)
    cv2.putText(scene, "|", (w // 2, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
    for a in angles:
        x = int(w / 2 + a * PX_PER_DEG - 75)
        y = h // 2 - 150
        scene[y:y + 188, x:x + 150] = face
    return scene


def gray_video(path: Path, seconds: float = 5, fps: int = 10) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), fps, (1280, 720))
    frame = np.full((720, 1280, 3), 128, np.uint8)
    for _ in range(int(seconds * fps)):
        w.write(frame)
    w.release()


def main_rig() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path)
    ap.add_argument("--mode", default="check")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--face", type=Path, help="顔の画像（--people と使う）")
    ap.add_argument("--people", help="人の角度（例: -10,0,10）。首の向きで景色が動くカメラになる")
    ap.add_argument("--stuck-neck", action="store_true", help="首が動かない故障をまねる")
    ap.add_argument("--expect-photos", type=int, default=None, help="少なくともこの枚数を撮っていなければ失敗")
    ap.add_argument("--cycle", help="人が来ている秒数,いない秒数（例: 45,20）。長時間の通し運転（ソーク）に")
    ap.add_argument("--max-rss-growth-mb", type=float, default=None, help="メモリの増え方の上限（最初の 1 分以降）")
    ap.add_argument("rest", nargs="*")
    a = ap.parse_args()

    tmp = Path(tempfile.mkdtemp())
    os.environ.setdefault("XDG_CACHE_HOME", str(tmp / "cache"))  # 実機の初回と同じ: キャッシュは空
    video = a.video
    if video is None:
        video = tmp / "gray.avi"
        gray_video(video)

    if not a.play:
        import palmimo_sdk.io.speaker as sp

        sp._playback_argv_candidates = lambda wav: [[sys.executable, "-c", "pass"]]

    driver = FakeServoDriver()
    if a.people:
        scene = make_scene(a.face, [float(v) for v in a.people.split(",")])
        cycle = tuple(float(v) for v in a.cycle.split(",")) if a.cycle else None
        empty = make_scene(a.face, [])
        cv2.VideoCapture = lambda dev, *x: SceneCapture(scene, driver, stuck=a.stuck_neck, empty=empty, cycle=cycle)
    else:
        cv2.VideoCapture = lambda dev, *x: LoopingCapture(dev, *x) if isinstance(dev, str) else _RealCapture(dev, *x)

    def build_robot(args):
        cam = HeadCamera(HeadCameraConfig(device=str(video), rotation=0, capture_width=1280, capture_height=720,
                                          proc_width=1280, proc_height=720))
        return RigPalmimo(driver=driver, speaker=Speaker(SpeakerConfig(lang="ja", device_name_hint="ReSpeaker")),
                       camera=cam)

    main.build_robot = build_robot

    def stop_later():
        time.sleep(a.seconds)
        print(f"[rig] {a.seconds:.0f} 秒たったので SIGTERM（Portal の「停止」）", flush=True)
        os.kill(os.getpid(), signal.SIGTERM)

    t0 = time.monotonic()
    threading.Thread(target=stop_later, daemon=True).start()
    rss: list[tuple[float, float]] = []

    def watch_memory():
        import subprocess

        while True:
            try:
                kb = float(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True,
                                          text=True).stdout.strip())
                rss.append((time.monotonic() - t0, kb / 1024))
            except ValueError:
                pass
            time.sleep(10)

    threading.Thread(target=watch_memory, daemon=True).start()
    main.main(["--mode", a.mode, "--port", "0", "--data-dir", str(tmp / "data"), "--debug", *a.rest])
    photos = sorted((tmp / "data" / "photos").glob("*.jpg"))
    print(f"[rig] 体の向き {BODY['deg']:+.0f}°", flush=True)
    print(f"[rig] main() が終わった（{time.monotonic() - t0:.1f} 秒）。サーボへの書き込み {driver.writes} 回、"
          f"つながったまま: {driver.is_connected}、写真 {len(photos)} 枚: {[p.name for p in photos]}", flush=True)
    assert not driver.is_connected, "park でサーボを放していない"
    assert driver.writes > 0, "サーボに一度も書いていない"
    if a.expect_photos is not None:
        assert len(photos) >= a.expect_photos, f"写真が {len(photos)} 枚（{a.expect_photos} 枚は撮れるはず）"
    if rss:
        later = [mb for t, mb in rss if t >= 60] or [mb for _, mb in rss]
        growth = later[-1] - later[0]
        print(f"[rig] メモリ: 最初 {rss[0][1]:.0f} MB → 1 分後 {later[0]:.0f} MB → 最後 {later[-1]:.0f} MB"
              f"（1 分後からの増え方 {growth:+.0f} MB、最大 {max(mb for _, mb in rss):.0f} MB）", flush=True)
        if a.max_rss_growth_mb is not None:
            assert growth <= a.max_rss_growth_mb, f"メモリが {growth:.0f} MB 増え続けている"
    print("[rig] OK", flush=True)


if __name__ == "__main__":
    main_rig()
