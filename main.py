"""カメラマン Palmimo: 人が集まったら構図を整え、全員が笑った瞬間に集合写真を撮る。

  --mode run        撮影（ふだんはこれ）
  --mode calibrate  1 人に正面に立ってもらい、カメラの画角と首・体の回る向きを測って保存する
  --local           Mac などの Web カメラで動作確認（サーボ・顔・スピーカーなし）

ふるまいは cameraman.py、顔と表情の検出は vision.py、採点と保存は photo.py、
ギャラリーは gallery.py にある。
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

from calibration import Calibration
from cameraman import Cameraman
from feed import FrameFeed
from gallery import page_url, serve
from photo import purge
from status import Monitor

logger = logging.getLogger("cameraman")


def build_robot(args: argparse.Namespace):
    from palmimo_sdk import HeadCamera, HeadCameraConfig, Palmimo

    if args.local:
        # 手元の PC の Web カメラだけで動かす。動きは計算だけで、何も動かない
        cam = HeadCamera(HeadCameraConfig(device=0, rotation=0, capture_width=1280, capture_height=720,
                                          proc_width=1280, proc_height=720))
        return Palmimo(camera=cam)

    from palmimo_sdk import DynamixelDriver, FaceDisplay, Speaker, SpeakerConfig

    size = {"full": (2592, 1944), "half": (1296, 972)}[args.resolution]
    return Palmimo(
        driver=DynamixelDriver(),
        display=FaceDisplay(),
        speaker=Speaker(SpeakerConfig(lang="ja", device_name_hint="ReSpeaker")),
        camera=HeadCamera(HeadCameraConfig(proc_width=size[0], proc_height=size[1])),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="カメラマン Palmimo")
    p.add_argument("--mode", choices=["run", "calibrate"], default="run")
    p.add_argument("--port", type=int, default=8080, help="写真ギャラリーのポート")
    p.add_argument("--host", default="localhost", help="LAN の IP が分からないときに URL に使う名前（Portal が {host} を渡す）")
    p.add_argument("--min-people", type=int, default=1)
    p.add_argument("--max-back-steps", type=int, default=3, help="後ろに下がる最大回数（机から落ちないように）")
    p.add_argument("--compose-timeout", type=float, default=25.0)
    p.add_argument("--smile-threshold", type=float, default=0.5)
    p.add_argument("--smile-timeout", type=float, default=8.0)
    p.add_argument("--shutter-window", type=float, default=1.8, help="「チーズ」のあと撮り続ける秒数")
    p.add_argument("--max-retakes", type=int, default=1, help="目つぶりや見切れで撮り直す最大回数")
    p.add_argument("--barker-interval", type=float, default=40.0, help="誰もいないときに呼び込む間隔（秒、0 で呼び込まない）")
    p.add_argument("--rearm-seconds", type=float, default=45.0, help="撮った組が残っていても、これだけ経てば次を撮る")
    p.add_argument("--stamp", action="store_true", help="写真の右下に日付を入れる")
    p.add_argument("--keep-hours", type=float, default=0.0, help="これより古い写真を消す（時間、0 で消さない）")
    p.add_argument("--resolution", choices=["full", "half"], default="full")
    p.add_argument("--data-dir", type=Path, default=None, help="写真とキャリブレーションの保存先")
    p.add_argument("--local", action="store_true", help="PC の Web カメラで動作確認（ロボットなし）")
    return p.parse_args(argv)


def self_check(feed: FrameFeed, finder, monitor: Monitor) -> dict:
    """起動時に、カメラの速さと顔検出にかかる時間を測ってログに出す（会場で重さを判断するため）。"""
    fps = feed.measure_fps(2.0)
    frame = feed.fresh(timeout=3.0)
    diag: dict = {"camera_fps": round(fps, 1)}
    if frame is None:
        logger.error("自己診断: カメラからフレームが届きません")
    else:
        diag["frame"] = f"{frame.shape[1]}x{frame.shape[0]}"
        t = time.perf_counter()
        finder.find(frame, expressions=True)
        diag["detect_ms"] = round((time.perf_counter() - t) * 1000)
    monitor.diagnostics = diag
    logger.info("自己診断: %s", diag)
    if fps < 2.0 or diag.get("detect_ms", 0) > 500:
        logger.warning("自己診断: 重めです。動きがもたつくなら resolution を half にしてください")
    return diag


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    app_id = os.environ.get("PALMIMO_APP_ID", "local.cameraman")
    data_dir = args.data_dir or Path.home() / ".local" / "share" / app_id
    photo_dir = data_dir / "photos"
    cal_path = data_dir / ("calibration-local.json" if args.local else "calibration.json")
    cal = Calibration.load(cal_path)

    monitor = Monitor(args.smile_threshold)
    server = None
    if args.mode == "run":
        removed = purge(photo_dir, args.keep_hours)
        if removed:
            logger.info("%d 時間より古い写真を %d 枚消しました", args.keep_hours, removed)
        url = page_url(args.host, args.port)
        server = serve(photo_dir, args.port, url, monitor)
        logger.info("ギャラリー: %s  （写真の保存先: %s）", url, photo_dir)
    else:
        args.barker_interval = 0  # 測っている間は呼び込まない

    from palmimo_sdk import shutdown
    from vision import FaceFinder

    robot = build_robot(args)
    finder = FaceFinder()
    feed = FrameFeed(robot.camera)
    stop = shutdown.StopRequest()
    with shutdown.interrupt_on_signals(stop):  # Portal の「停止」(SIGTERM) でも finally まで届く
        try:
            robot.connect()
            feed.start()
            self_check(feed, finder, monitor)
            man = Cameraman(robot, feed, finder, photo_dir, args, cal, monitor=monitor)
            if args.mode == "calibrate":
                try:
                    man.calibrate().save(cal_path)
                    logger.info("保存しました: %s", cal_path)
                except RuntimeError as e:
                    logger.error("キャリブレーション失敗: %s", e)
                    man.face("SAD")
                    man.say(str(e))
            else:
                man.loop()
        except KeyboardInterrupt:
            logger.info("停止します")
        finally:
            feed.stop()
            shutdown.park(robot)  # 待機姿勢に戻してトルクを抜く
            finder.close()
            if server is not None:
                server.shutdown()


if __name__ == "__main__":
    main()
