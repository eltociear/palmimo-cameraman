"""カメラマン Palmimo: 人が集まったら構図を整え、全員が笑った瞬間に集合写真を撮る。

流れ:
  1. 待機      カメラに min_people 人以上の顔が続けて映ったら開始
  2. 構図合わせ  全員の顔が収まるまで後ろに下がり、首で真ん中に合わせ、離れている人に声をかける
  3. 撮影      カウントダウン → 全員が笑ったら（または時間切れで）シャッター
  4. 片付け    写真を保存してギャラリーに出し、下がった分だけ前に戻る

`--local` で Mac などの Web カメラを使った動作確認ができる（サーボ・顔・スピーカーなし）。
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import cv2

from gallery import serve
from vision import FaceFinder, Group

logger = logging.getLogger("cameraman")

# 頭カメラの画角（度）。実機で 1 枚撮って合わせる。首をどれだけ振るかの換算にだけ使う。
HFOV_DEG = 65.0
VFOV_DEG = 50.0
# 首の可動範囲（API リファレンスの値より少し内側）
YAW_LIMIT_DEG = 25.0
PITCH_DOWN_LIMIT_DEG = 25.0
PITCH_UP_LIMIT_DEG = 36.0

MARGIN_X = 0.07  # 左右に空ける余白（フレーム幅に対する割合）
MARGIN_TOP = 0.10
TARGET_CY = 0.40  # 顔の高さの目標。少し上にすると体も入る
SURVEY_YAW_DEG = 22.0  # 見渡すときに左右へ振る角度
STEP_SECONDS = 1.0  # 1 回に下がる／進む時間
EXPRESSIONS_COUNTDOWN = [("さん", "SURPRISED"), ("にー", "IDEA"), ("いち", "LAUGH")]


class Cameraman:
    def __init__(self, robot, finder: FaceFinder, photo_dir: Path, args: argparse.Namespace) -> None:
        self.robot = robot
        self.finder = finder
        self.photo_dir = photo_dir
        self.args = args
        self.yaw = 0.0
        self.pitch = 0.0
        self.backs = 0  # 下がった回数。撮影後に同じだけ前に戻る

    # ---- 体の基本動作 ----------------------------------------------------

    def say(self, text: str, *, wait: bool = True) -> None:
        logger.info("🗣 %s", text)
        handle = self.robot.say(text)
        if wait and handle is not None:
            handle.join()

    def face(self, name: str) -> None:
        self.robot.set_expression(name)

    def settle(self, seconds: float = 0.4) -> None:
        """今の動き（待機姿勢なら首の移動だけ）を少し進める。"""
        self.robot.run(seconds=seconds)

    def walk(self, motion: str, seconds: float = STEP_SECONDS) -> None:
        getattr(self.robot, motion)()
        self.robot.run(seconds=seconds)
        self.robot.stop()
        self.robot.run(seconds=0.6)  # 待機姿勢に戻りきるまで

    def aim(self) -> None:
        self.yaw = max(-YAW_LIMIT_DEG, min(YAW_LIMIT_DEG, self.yaw))
        self.pitch = max(-PITCH_UP_LIMIT_DEG, min(PITCH_DOWN_LIMIT_DEG, self.pitch))
        from palmimo_sdk import NeckPitchDegrees, NeckYawDegrees

        if not self.robot.look(NeckPitchDegrees(self.pitch), NeckYawDegrees(self.yaw)):
            logger.warning("首が熱で休憩中なので向きを変えられない")
        self.settle(0.5)

    def grab(self, flush: int = 2):
        """最新のフレームを取る。カメラのバッファに残った古いフレームは捨てる。"""
        frame = None
        for _ in range(flush + 1):
            ok, f = self.robot.camera.read()
            if ok:
                frame = f
        return frame

    def look(self, *, smiles: bool = False) -> tuple[Group, object]:
        frame = self.grab()
        if frame is None:
            return Group([]), None
        return self.finder.find(frame, smiles=smiles), frame

    # ---- 1. 待機 ----------------------------------------------------------

    def wait_for_people(self) -> None:
        self.face("SMILE")
        streak = 0
        while True:
            group, _ = self.look()
            streak = streak + 1 if len(group) >= self.args.min_people else 0
            if streak >= 3:
                return
            self.settle(0.3)

    # ---- 2. 構図合わせ -----------------------------------------------------

    def survey(self) -> tuple[int, float, float] | None:
        """首を左右に振ってグループ全体を見渡す。

        画面の端で見切れた顔は検出されないので、1 か所から見ただけでは全員かどうか
        分からない。3 方向から見て、顔の左右の広がりを首の角度（度）で返す:
        (1 方向で見えた最大人数, 左端の角度, 右端の角度)。誰もいなければ None。
        """
        self.face("THINKING")
        most, left, right = 0, None, None
        for yaw in (-SURVEY_YAW_DEG, 0.0, SURVEY_YAW_DEG):
            self.yaw = yaw
            self.aim()
            group, _ = self.look()
            most = max(most, len(group))
            for f in group.faces:
                a0 = yaw + (f.x0 - 0.5) * HFOV_DEG
                a1 = yaw + (f.x1 - 0.5) * HFOV_DEG
                left = a0 if left is None else min(left, a0)
                right = a1 if right is None else max(right, a1)
        if left is None:
            return None
        logger.info("見渡し: 最大 %d 人, 左右 %.1f°〜%.1f°", most, left, right)
        return most, left, right

    def compose(self) -> bool:
        self.face("HAPPY")
        self.say("写真撮りますよー！ 集まってくださーい！")
        self.settle(2.0)  # 集まる時間

        # 見渡して、入りきるまで下がる
        usable = HFOV_DEG * (1 - 2 * MARGIN_X)
        expected = 0
        while True:
            seen = self.survey()
            if seen is None:
                self.face("SAD")
                self.say("あれ、誰もいなくなっちゃった…")
                return False
            expected, left, right = seen
            if right - left <= usable or self.backs >= self.args.max_back_steps:
                break
            self.face("THINKING")
            self.say("全員入らないので、ちょっと下がりますね")
            self.walk("backward")
            self.backs += 1
        self.yaw = (left + right) / 2
        self.aim()

        deadline = time.monotonic() + self.args.compose_timeout
        good = misses = squeeze_asks = 0
        last_nag = 0.0

        while time.monotonic() < deadline:
            group, _ = self.look()
            if not group:
                misses += 1
                if misses >= 5:
                    self.face("SAD")
                    self.say("あれ、誰もいなくなっちゃった…")
                    return False
                self.settle(0.3)
                continue
            misses = 0
            x0, y0, x1, y1 = group.box
            width = x1 - x0

            # 入りきらない（または見渡したときより人数が少ない = 誰か見切れている）
            # → 下がる。下がれないなら寄ってもらう
            if width > 1 - 2 * MARGIN_X or len(group) < expected:
                good = 0
                if self.backs < self.args.max_back_steps:
                    self.face("THINKING")
                    self.say("全員入らないので、ちょっと下がりますね")
                    self.walk("backward")
                    self.backs += 1
                elif squeeze_asks < 2:
                    self.face("SURPRISED")
                    self.say("これ以上下がれません！ ぎゅっと寄ってください！")
                    squeeze_asks += 1
                    self.settle(1.5)
                else:
                    expected = len(group)  # 詰めてもらっても入らない。今見えている人で撮る
                    if width > 1 - 2 * MARGIN_X:
                        return True
                continue

            # 小さく写りすぎ → 前に出る（下がった分まで）
            if width < 0.25 and self.backs > 0:
                good = 0
                self.say("ちょっと近づきますね")
                self.walk("forward")
                self.backs -= 1
                continue

            # 端の人が離れていたら声をかける
            if len(group) >= 2 and time.monotonic() - last_nag > 5.0:
                widths = sorted(f.width for f in group.faces)
                gap_limit = widths[len(widths) // 2] * 3.0
                faces = group.faces
                if faces[1].x0 - faces[0].x1 > gap_limit:
                    self.say("向かって左の方、もうちょっと真ん中に寄ってくださーい", wait=False)
                    last_nag = time.monotonic()
                elif faces[-1].x0 - faces[-2].x1 > gap_limit:
                    self.say("向かって右の方、もうちょっと真ん中に寄ってくださーい", wait=False)
                    last_nag = time.monotonic()

            # 首で真ん中に合わせる
            err_x = (x0 + x1) / 2 - 0.5
            err_y = (y0 + y1) / 2 - TARGET_CY
            inside = x0 >= MARGIN_X and x1 <= 1 - MARGIN_X and y0 >= MARGIN_TOP
            if abs(err_x) < 0.06 and abs(err_y) < 0.08 and inside:
                good += 1
                if good >= 2:
                    return True
                self.settle(0.3)
                continue
            good = 0
            # 画像の右 = ロボット自身の右 = 正の yaw。画像の下 = あごを引く = 正の pitch
            self.yaw += err_x * HFOV_DEG * 0.7
            self.pitch += err_y * VFOV_DEG * 0.7
            if abs(self.yaw) > YAW_LIMIT_DEG and abs(err_x) > 0.1:
                # 首が回りきったら体ごと向きを変える
                self.walk("rotate_right" if err_x > 0 else "rotate_left", 0.6)
                self.yaw = 0.0
            self.aim()

        return True  # 時間切れ。今の構図で撮る

    # ---- 3. 撮影 -----------------------------------------------------------

    def shoot(self) -> Path | None:
        self.face("HAPPY")
        self.say("いきますよー！")
        for word, expr in EXPRESSIONS_COUNTDOWN:
            self.face(expr)
            self.say(word)
            self.settle(0.2)

        # 全員が笑うのを待つ
        threshold = self.args.smile_threshold
        deadline = time.monotonic() + self.args.smile_timeout
        nagged = False
        while time.monotonic() < deadline:
            group, _ = self.look(smiles=True)
            logger.info("笑顔: %s", [round(f.smile, 2) for f in group.faces])
            if group and group.min_smile >= threshold:
                break
            if not nagged and time.monotonic() > deadline - self.args.smile_timeout / 2:
                self.face("LAUGH")
                self.say("もっと笑ってー！ にっこりー！")
                nagged = True

        self.face("HEART")
        self.say("はい、チーズ！")
        # 連写して、一番みんなが笑っている 1 枚を残す
        best, best_score = None, (-1, -1.0)
        for _ in range(self.args.burst):
            group, frame = self.look(smiles=True)
            if frame is None:
                continue
            score = (len(group), group.mean_smile)
            if score > best_score:
                best, best_score = frame, score
        if best is None:
            self.face("SAD")
            self.say("ごめんなさい、カメラの調子が悪いみたいです")
            return None

        path = self.photo_dir / time.strftime("%Y%m%d-%H%M%S.jpg")
        cv2.imwrite(str(path), best, [cv2.IMWRITE_JPEG_QUALITY, 92])
        logger.info("保存: %s（%d 人, 笑顔 %.2f）", path, *best_score)
        return path

    # ---- 4. 片付け ---------------------------------------------------------

    def celebrate(self) -> None:
        self.face("LOVE")
        self.say("撮れました！ ポータルのリンクから、スマホで見られますよ")
        self.robot.clap()
        self.robot.run(seconds=3.0)
        self.robot.stop()
        self.go_home()

    def go_home(self) -> None:
        self.yaw = self.pitch = 0.0
        self.aim()
        while self.backs > 0:
            self.walk("forward")
            self.backs -= 1

    def loop(self) -> None:
        while True:
            self.wait_for_people()
            if self.compose() and self.shoot():
                self.celebrate()
            else:
                self.go_home()
            self.face("SMILE")
            self.say("次の方どうぞー！")
            time.sleep(self.args.cooldown)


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


def main() -> None:
    p = argparse.ArgumentParser(description="カメラマン Palmimo")
    p.add_argument("--port", type=int, default=8080, help="写真ギャラリーのポート")
    p.add_argument("--host", default="localhost", help="ギャラリーの URL 表示用（Portal が {host} を渡す）")
    p.add_argument("--min-people", type=int, default=1)
    p.add_argument("--max-back-steps", type=int, default=3, help="後ろに下がる最大回数（机から落ちないように）")
    p.add_argument("--compose-timeout", type=float, default=25.0)
    p.add_argument("--smile-threshold", type=float, default=0.5)
    p.add_argument("--smile-timeout", type=float, default=8.0)
    p.add_argument("--burst", type=int, default=3)
    p.add_argument("--cooldown", type=float, default=5.0)
    p.add_argument("--resolution", choices=["full", "half"], default="full")
    p.add_argument("--photo-dir", type=Path, default=None)
    p.add_argument("--local", action="store_true", help="PC の Web カメラで動作確認（ロボットなし）")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app_id = os.environ.get("PALMIMO_APP_ID", "local.cameraman")
    photo_dir = args.photo_dir or Path.home() / ".local" / "share" / app_id / "photos"
    photo_dir.mkdir(parents=True, exist_ok=True)

    server = serve(photo_dir, args.port)
    logger.info("ギャラリー: http://%s:%d/  （写真の保存先: %s）", args.host, args.port, photo_dir)

    from palmimo_sdk import shutdown

    robot = build_robot(args)
    finder = FaceFinder()
    stop = shutdown.StopRequest()
    with shutdown.interrupt_on_signals(stop):  # Portal の「停止」(SIGTERM) でも finally まで届く
        try:
            robot.connect()
            Cameraman(robot, finder, photo_dir, args).loop()
        except KeyboardInterrupt:
            logger.info("停止します")
        finally:
            shutdown.park(robot)  # 待機姿勢に戻してトルクを抜く
            finder.close()
            server.shutdown()


if __name__ == "__main__":
    main()
