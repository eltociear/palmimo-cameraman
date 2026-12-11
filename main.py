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
from director import Director
from listen import Listener
from feed import FrameFeed
from gallery import page_url, qr_text, serve
from photo import LOW_DISK_MB, clock_ok, free_mb, purge
from check import run_check
from status import DebugTrail, Monitor

logger = logging.getLogger("cameraman")

# 日本語の声（多言語モデル）が起動時に要求する NLTK のデータ。同梱したものを使い、ダウンロードしない
NLTK_DIR = Path(__file__).parent / "models" / "nltk_data"


def use_bundled_nltk_data() -> None:
    """NLTK が同梱のデータを最初に探すようにする（NLTK を読み込む前に呼ぶ）。"""
    current = os.environ.get("NLTK_DATA", "")
    if str(NLTK_DIR) not in current.split(os.pathsep):
        os.environ["NLTK_DATA"] = os.pathsep.join(p for p in (str(NLTK_DIR), current) if p)

# DevKit の上でほかのものが使っているポート（palmimo-devkit の teleop の注記より）
RESERVED_PORTS = {80: "Palmimo Portal", 8080: "Palmimo Portal", 8765: "MCP サーバー", 8000: "teleop アプリ"}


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
    p.add_argument("--mode", choices=["run", "calibrate", "check"], default="run")
    p.add_argument("--port", type=int, default=8088, help="写真ギャラリーのポート（80/8080 は Portal、8765 は MCP サーバーが使う）")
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
    p.add_argument("--shots", type=int, default=2, help="1 組で撮る枚数（2 枚目からはポーズを変えて撮る）")
    p.add_argument("--style", default="", help="撮りたい写真のイメージ（OPENAI_API_KEY があれば AI がポーズを考える）")
    p.add_argument("--model", default="", help="AI の演出に使う OpenAI のモデル（空なら既定）")
    p.add_argument("--data-dir", type=Path, default=None, help="写真とキャリブレーションの保存先")
    p.add_argument("--no-live", dest="live", action="store_false",
                   help="ギャラリーで「Palmimo の目」（カメラの映像）を配らない")
    p.add_argument("--debug", action="store_true", help="判断の記録を残し、ギャラリーの /debug で見られるようにする")
    p.add_argument("--local", action="store_true", help="PC の Web カメラで動作確認（ロボットなし）")
    return p.parse_args(argv)


def connect_hint(error: BaseException) -> str | None:
    """起動時につながらなかったときの、会場で次にやること。"""
    import palmimo_sdk as sdk

    hints = [
        (getattr(sdk, "ResourceBusyError", ()), "ほかのアプリがカメラやサーボを使っています。Portal でほかのアプリを停止してから起動してください"),
        (getattr(sdk, "PortDetectionError", ()), "サーボがつながっていません。AC アダプタと USB ケーブルを確かめてください"),
        (getattr(sdk, "DynamixelConnectTimeoutError", ()), "サーボが応答しません。AC アダプタをいったん抜いて挿し直してください"),
        (getattr(sdk, "FaceDisplayError", ()), "顔のディスプレイがつながっていません。USB ケーブルを確かめてください"),
        (getattr(sdk, "WakeAbortedError", ()), "起き上がる途中で止まりました。脚や首が何かに引っかかっていないか確かめてください"),
    ]
    for kind, hint in hints:
        if kind and isinstance(error, kind):
            return hint
    # SDK が RuntimeError の文面で知らせるもの
    text = str(error)
    by_text = [
        ("Cannot open camera", "カメラを開けません。カメラのケーブルと、ほかのアプリがカメラを使っていないかを確かめてください"),
        ("NLTK", "英語の読みのデータ（NLTK）が見つかりません。models/nltk_data がそろっているか（アプリを更新し直す）確かめてください"),
        ("piper", "声の準備ができません。最初の起動は声のモデル（約 38 MB）をダウンロードするので、ネットにつながっているか確かめてください"),
        ("audio player", "音を出すプログラム（aplay）が見つかりません。Palmimo で sudo apt install -y alsa-utils"),
        ("audio playback", "スピーカーで音を出せません。ReSpeaker の USB ケーブルを確かめてください"),
    ]
    for needle, hint in by_text:
        if needle.lower() in text.lower():
            return hint
    return None


def self_check(feed: FrameFeed, finder, monitor: Monitor) -> dict:
    """起動時に、カメラの速さと顔検出にかかる時間を測ってログに出す（会場で重さを判断するため）。"""
    fps = feed.measure_fps(2.0)
    frame = feed.fresh(timeout=3.0)
    diag: dict = {"camera_fps": round(fps, 1), "expressions": getattr(finder, "expressions_available", True)}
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
    use_bundled_nltk_data()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    app_id = os.environ.get("PALMIMO_APP_ID", "local.cameraman")
    data_dir = args.data_dir or Path.home() / ".local" / "share" / app_id
    photo_dir = data_dir / "photos"
    cal_path = data_dir / ("calibration-local.json" if args.local else "calibration.json")
    cal = Calibration.load(cal_path)

    monitor = Monitor(args.smile_threshold)
    # 点検・キャリブレーションでも開く（スマホでの見え方や「Palmimo の目」、判断の記録を確かめられる）
    trail = DebugTrail(data_dir / "debug") if args.debug or args.mode != "run" else None
    if args.mode == "run":
        removed = purge(photo_dir, args.keep_hours)
        if removed:
            logger.info("%d 時間より古い写真を %d 枚消しました", args.keep_hours, removed)
    else:
        args.barker_interval = 0  # 測っている間は呼び込まない
    url = page_url(args.host, args.port)
    if args.port in RESERVED_PORTS:
        logger.warning("ポート %d は %s が使っています。port を 8088 などに変えてください", args.port, RESERVED_PORTS[args.port])
    try:
        server = serve(photo_dir, args.port, url, monitor, trail=trail, live=args.live)
    except OSError as e:
        logger.error("ギャラリーをポート %d で開けませんでした（%s）。ほかのアプリが使っています。"
                     "Portal でこのアプリの port を別の番号（8088 など）に変えてください", args.port, e)
        raise
    logger.info("ギャラリー: %s  （写真の保存先: %s）", url, photo_dir)
    if trail is not None:
        logger.info("判断の記録: %sdebug", url)
    logger.info("スマホでこの QR コードを読むとギャラリーが開きます:\n%s", qr_text(url))
    if free_mb(photo_dir) < LOW_DISK_MB:
        logger.warning("空き容量が %.0f MB しかありません。古い写真を消すか keep_hours を設定してください", free_mb(photo_dir))
    if not clock_ok():
        logger.warning("時計が合っていないようです（%s）。写真の日付は入れません", time.strftime("%Y-%m-%d"))

    from palmimo_sdk import shutdown
    from vision import FaceFinder

    robot = build_robot(args)
    finder = FaceFinder()
    feed = FrameFeed(robot.camera)
    stop = shutdown.StopRequest()
    listener = None
    with shutdown.interrupt_on_signals(stop):  # Portal の「停止」(SIGTERM) でも finally まで届く
        try:
            logger.info("起動中: サーボ・顔・スピーカー・カメラにつなぎます。最初の 1 回は声のモデル（約 38 MB）を"
                        "ダウンロードするので少しかかります。このあと立ち上がるので、Palmimo から手を離してください")
            try:
                robot.connect()
            except Exception as e:
                hint = connect_hint(e)
                if hint:
                    logger.error("起動できませんでした: %s（%s）", hint, e)
                raise
            feed.start()
            self_check(feed, finder, monitor)
            director = Director(args.style, model=args.model)
            logger.info("AI の演出: %s", f"あり（{director.model}、{director.style or '指定なし'}）" if director.enabled
                        else "なし（OPENAI_API_KEY を入れると、AI がポーズを考えて講評します）")
            man = Cameraman(robot, feed, finder, photo_dir, args, cal, monitor=monitor, trail=trail, director=director)
            if args.mode == "check":
                run_check(man)
                shutdown.park(robot)  # 点検はおしまい。トルクを抜いて、ギャラリーだけ「停止」まで開けておく
                monitor.set_state("checked")
                while True:
                    time.sleep(1.0)
            elif args.mode == "calibrate":
                try:
                    man.calibrate().save(cal_path)
                    logger.info("保存しました: %s", cal_path)
                except RuntimeError as e:
                    logger.error("キャリブレーション失敗: %s", e)
                    man.face("SAD")
                    man.say(str(e))
            else:
                if not args.local:
                    listener = Listener.from_env(
                        busy=lambda: man._speech is not None and man._speech.is_alive(), said=lambda: man.spoken)
                man.listener = listener and listener.start()
                logger.info("歩いて撮る: %s", "「歩いて撮って」と言われた組だけ（声を聞きます）" if listener
                            else "歩かずに首だけで合わせます（OPENAI_API_KEY を入れると「歩いて撮って」で歩きます）")
                man.loop()
        except KeyboardInterrupt:
            logger.info("停止します")
        finally:
            # いちばん先にトルクを抜く。park は 2 回目の「停止」も無視して最後まで走るが、
            # その前に時間のかかる片付け（カメラの読み終わり待ちなど）を置くと、そこで
            # 2 回目の停止を受けてトルクが入ったまま終わる。カメラは disconnect が閉じる
            shutdown.park(robot)
            with shutdown.signals_ignored():
                if listener is not None:
                    listener.stop()
                feed.stop()
                finder.close()
                if server is not None:
                    server.shutdown()


if __name__ == "__main__":
    main()
