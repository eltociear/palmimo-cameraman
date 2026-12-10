"""カメラマン Palmimo のふるまい。

角度の約束:
  * 「視野の角度」は、ロボットが最初に向いていた方向を 0 として、右が +、下が + の度。
  * 首のコマンド値 (yaw, pitch) と視野の向きの対応は、実機ごとに Calibration の符号で決まる。
  * 体の向き (body) も同じ「右が +」で数え、帰るときに元へ戻す。
"""

from __future__ import annotations

import logging
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import photo
from calibration import Calibration, fov_from_shift, sign_from_shift
from vision import Group

logger = logging.getLogger("cameraman")

YAW_LIMIT_DEG = 25.0  # 首の可動範囲（API リファレンスの値より少し内側）
PITCH_DOWN_LIMIT_DEG = 25.0
PITCH_UP_LIMIT_DEG = 36.0

MARGIN_X = 0.07  # 左右に空ける余白（フレーム幅に対する割合）
MARGIN_TOP = 0.10
TARGET_CY = 0.40  # 顔の高さの目標。少し上にすると体も入る
SURVEY_DEG = 22.0  # 見渡すときに左右へ振る角度
STEP_SECONDS = 1.0  # 1 回に下がる／進む時間
AIM_GAIN = 0.7  # ずれの何割を 1 回で直すか（行き過ぎ防止）
TRIGGER_SECONDS = 1.5  # これだけ続けて人が映ったら撮影を始める
LEAVE_SECONDS = 2.0  # これだけ続けて人がいなくなったら次の組を待つ

COUNTDOWN = [("さん", "SURPRISED"), ("にー", "IDEA"), ("いち", "LAUGH")]
BARKER_LINES = [
    "記念写真、いかがですかー！",
    "カメラマンのパルミモです。撮りますよー！",
    "みんなで並んでくれたら、撮りますよー！",
]


def count_people(spans: list[tuple[float, float]]) -> int:
    """方向を変えて見た顔（角度の区間）から、重なりを除いた人数を数える。

    同じ人は、どの方向から見てもほぼ同じ角度に写る。中心どうしが顔幅の半分より
    近ければ同じ人とみなす。
    """
    people: list[tuple[float, float]] = []  # (中心, 幅)
    for a, b in sorted(spans, key=lambda s: (s[0] + s[1]) / 2):
        c, w = (a + b) / 2, b - a
        if people and c - people[-1][0] < max(w, people[-1][1]) * 0.5:
            continue
        people.append((c, w))
    return len(people)


@dataclass
class Shot:
    path: Path
    group: Group
    score: float


class Cameraman:
    def __init__(self, robot, feed, finder, photo_dir: Path, args, cal: Calibration | None = None, clock=time.monotonic):
        self.robot = robot
        self.feed = feed
        self.finder = finder
        self.photo_dir = photo_dir
        self.args = args
        self.cal = cal or Calibration()
        self.clock = clock

        self.yaw = 0.0  # 首のコマンド値（度）
        self.pitch = 0.0
        self.body = 0.0  # 体の向き（視野の角度で、右が +）
        self.backs = 0  # 下がった回数。撮影後に同じだけ前に戻る
        self.expected = 0  # 見渡して数えた人数
        self._moved_at = 0.0  # 最後に体や首を動かし終えた時刻
        self._barker_i = 0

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
        self._moved_at = self.clock()

    def walk(self, motion: str, seconds: float = STEP_SECONDS) -> None:
        getattr(self.robot, motion)()
        self.robot.run(seconds=seconds)
        self.robot.stop()
        self.settle(0.6)  # 待機姿勢に戻りきるまで

    # 視野の向き（度）と首のコマンド値の換算
    @property
    def neck_h(self) -> float:
        return self.cal.yaw_sign * self.yaw

    @property
    def neck_v(self) -> float:
        return self.cal.pitch_sign * self.pitch

    def point(self, h: float | None = None, v: float | None = None) -> None:
        """首を、視野の向き (h: 右が +, v: 下が +) へ向ける。範囲外は端で止める。"""
        if h is not None:
            self.yaw = max(-YAW_LIMIT_DEG, min(YAW_LIMIT_DEG, self.cal.yaw_sign * h))
        if v is not None:
            self.pitch = max(-PITCH_UP_LIMIT_DEG, min(PITCH_DOWN_LIMIT_DEG, self.cal.pitch_sign * v))
        from palmimo_sdk import NeckPitchDegrees, NeckYawDegrees

        if not self.robot.look(NeckPitchDegrees(self.pitch), NeckYawDegrees(self.yaw)):
            logger.warning("首が熱で休憩中なので向きを変えられない")
        self.settle(0.5)

    def turn(self, deg: float) -> float:
        """体ごと視野を deg 度（右が +）回す。実際に回ったと見込む角度を返す。"""
        if abs(deg) < 2.0:
            return 0.0
        seconds = min(2.0, max(0.3, abs(deg) / self.cal.rotate_deg_per_s))
        rightward = (deg > 0) == (self.cal.rotate_sign > 0)
        self.walk("rotate_right" if rightward else "rotate_left", seconds)
        moved = (1 if deg > 0 else -1) * seconds * self.cal.rotate_deg_per_s
        self.body += moved
        return moved

    def snap(self):
        """首や体を動かし終えた後に届いたフレーム。"""
        return self.feed.fresh(after=self._moved_at)

    def look(self, *, expressions: bool = False) -> tuple[Group, object]:
        frame = self.snap()
        if frame is None:
            return Group([]), None
        return self.finder.find(frame, expressions=expressions), frame

    # ---- 1. 待機と呼び込み ------------------------------------------------

    def wait_for_people(self) -> None:
        self.face("SMILE")
        since = None
        idle_from = self.clock()
        while True:
            group, _ = self.look()
            now = self.clock()
            if len(group) >= self.args.min_people:
                since = since if since is not None else now
                if now - since >= TRIGGER_SECONDS:
                    return
                idle_from = now
            else:
                since = None
                if self.args.barker_interval and now - idle_from >= self.args.barker_interval:
                    self.bark()
                    idle_from = self.clock()
            self.settle(0.3)

    def bark(self) -> None:
        """誰もいないときの呼び込み。見回して、声をかけて、手を振る。"""
        self.face("HAPPY")
        for h in (-15.0, 15.0, 0.0):
            self.point(h, 0.0)
        self.say(BARKER_LINES[self._barker_i % len(BARKER_LINES)], wait=False)
        self._barker_i += 1
        self.walk("wave", 2.5)
        self.face("SMILE")

    def wait_until_gone(self) -> None:
        """撮った組がいなくなるまで待つ（同じ組を延々と撮らないため）。"""
        start = self.clock()
        gone_since = None
        while True:
            group, _ = self.look()
            now = self.clock()
            if len(group) < self.args.min_people:
                gone_since = gone_since if gone_since is not None else now
                if now - gone_since >= LEAVE_SECONDS:
                    return
            else:
                gone_since = None
                if now - start >= self.args.rearm_seconds:
                    self.face("HAPPY")
                    self.say("もう一枚撮りますか？ そのままいてくれたら、また撮りますよ！")
                    return
            self.settle(0.5)

    # ---- 2. 構図合わせ -----------------------------------------------------

    def survey(self) -> tuple[int, float, float] | None:
        """首を左右に振ってグループ全体を見渡す。

        画面の端で見切れた顔は検出されないので、1 か所から見ただけでは全員かどうか
        分からない。3 方向から見て、(人数, 左端, 右端) を体の正面を 0 とした視野の角度で返す。
        人数は、方向ごとに見えた顔を角度で突き合わせ、同じ人を 1 回だけ数えたもの。
        誰もいなければ None。
        """
        self.face("THINKING")
        seen: list[tuple[float, float]] = []  # (顔の左端, 右端) の角度
        hfov = self.cal.hfov
        for h in (-SURVEY_DEG, 0.0, SURVEY_DEG):
            self.point(h, None)
            group, _ = self.look()
            for f in group.faces:
                seen.append((self.neck_h + (f.x0 - 0.5) * hfov, self.neck_h + (f.x1 - 0.5) * hfov))
        if not seen:
            return None
        count = count_people(seen)
        left, right = min(a for a, _ in seen), max(b for _, b in seen)
        logger.info("見渡し: %d 人, 左右 %.1f°〜%.1f°", count, left, right)
        return count, left, right

    def compose(self) -> bool:
        self.face("HAPPY")
        self.say("写真撮りますよー！ 集まってくださーい！")
        self.settle(2.0)  # 集まる時間

        # 見渡して、入りきるまで下がる
        usable = self.cal.hfov * (1 - 2 * MARGIN_X)
        while True:
            seen = self.survey()
            if seen is None:
                self.face("SAD")
                self.say("あれ、誰もいなくなっちゃった…")
                return False
            self.expected, left, right = seen
            if right - left <= usable or self.backs >= self.args.max_back_steps:
                break
            self.step_back()
        self.point((left + right) / 2, None)
        self.say(f"{self.expected}人ですね！" if self.expected > 1 else "おひとりですね！", wait=False)
        self.check_light()

        deadline = self.clock() + self.args.compose_timeout
        good = misses = squeeze_asks = 0
        last_nag = -1e9

        while self.clock() < deadline:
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

            # 入りきらない（または見渡したときより少ない = 誰か見切れている）→ 下がる。下がれないなら寄ってもらう
            if width > 1 - 2 * MARGIN_X or len(group) < self.expected:
                good = 0
                if self.backs < self.args.max_back_steps:
                    self.step_back()
                elif squeeze_asks < 2:
                    self.face("SURPRISED")
                    self.say("これ以上下がれません！ ぎゅっと寄ってください！")
                    squeeze_asks += 1
                    self.settle(1.5)
                else:
                    self.expected = len(group)  # 詰めてもらっても入らない。今見えている人で撮る
                    if width > 1 - 2 * MARGIN_X:
                        return True
                continue

            # 小さく写りすぎ → 前に出る（下がった分まで）
            if width < 0.25 and self.backs > 0:
                good = 0
                self.say("ちょっと近づきますね", wait=False)
                self.walk("forward")
                self.backs -= 1
                continue

            # 離れて立っている人がいたら声をかける
            if self.clock() - last_nag > 5.0:
                advice = self.spacing_advice(group)
                if advice:
                    self.say(advice, wait=False)
                    last_nag = self.clock()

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
            want_h = self.neck_h + err_x * self.cal.hfov * AIM_GAIN
            want_v = self.neck_v + err_y * self.cal.vfov * AIM_GAIN
            if abs(want_h) > YAW_LIMIT_DEG:
                want_h -= self.turn(want_h)  # 首が回りきるなら体ごと向きを変え、首は真ん中寄りに戻す
            self.point(want_h, want_v)

        return True  # 時間切れ。今の構図で撮る

    def step_back(self) -> None:
        self.face("THINKING")
        self.say("全員入らないので、ちょっと下がりますね")
        self.walk("backward")
        self.backs += 1

    @staticmethod
    def spacing_advice(group: Group) -> str | None:
        """並び方へのひとこと。端の 1 人だけ離れているのか、全員ばらけているのかで言い分ける。

        肩を並べて立つと、顔と顔のすき間は顔幅の 1〜2 倍くらいになる。
        """
        faces = group.faces
        if len(faces) < 2:
            return None
        fw = statistics.median(f.width for f in faces)
        gaps = [b.x0 - a.x1 for a, b in zip(faces, faces[1:])]
        if len(gaps) >= 2:
            if gaps[0] > max(2.5 * fw, 2.5 * statistics.median(gaps[1:])):
                return "向かって左の方、もうちょっと真ん中に寄ってくださーい"
            if gaps[-1] > max(2.5 * fw, 2.5 * statistics.median(gaps[:-1])):
                return "向かって右の方、もうちょっと真ん中に寄ってくださーい"
        if min(gaps) > 2.5 * fw:
            return "みなさん、もうちょっとぎゅっと寄ってくださーい" if len(faces) > 2 else "おふたり、もうちょっと近づいてくださーい"
        return None

    def check_light(self) -> None:
        frame = self.snap()
        if frame is not None and photo.brightness(frame) < photo.DARK_LEVEL:
            self.say("ちょっと暗いですね。明るい方を向いてもらえると、きれいに撮れますよ", wait=False)

    # ---- 3. 撮影 -----------------------------------------------------------

    def shoot(self) -> Shot | None:
        best: tuple[float, Group, object] | None = None
        for attempt in range(self.args.max_retakes + 1):
            take = self._take(first=attempt == 0)
            if take is None:
                break
            if best is None or take[0] > best[0]:
                best = take
            _, group, _ = take
            missing = self.expected - len(group)
            if group.closed_eyes == 0 and missing <= 0:
                break
            if attempt < self.args.max_retakes:
                self.face("SURPRISED")
                if group.closed_eyes:
                    self.say("あっ、目をつぶっちゃった人がいました！ もう一枚いきますね！")
                else:
                    self.say("全員写らなかったので、もう一枚いきますね！")

        if best is None:
            self.face("SAD")
            self.say("ごめんなさい、カメラの調子が悪いみたいです")
            return None
        s, group, frame = best
        if self.args.stamp:
            frame = photo.stamp(frame, time.strftime("Palmimo  %Y.%m.%d"))
        path = photo.save(frame, self.photo_dir)
        logger.info("保存: %s（%d 人, 笑顔 %.2f, 目つぶり %d, 点数 %.1f）",
                    path, len(group), group.mean_smile, group.closed_eyes, s)
        return Shot(path, group, s)

    def _take(self, *, first: bool) -> tuple[float, Group, object] | None:
        """カウントダウン → 笑顔待ち → シャッター。採点がいちばん高いフレームを返す。"""
        self.face("HAPPY")
        if first:
            self.say("いきますよー！")
            for word, expr in COUNTDOWN:
                self.face(expr)
                self.say(word)
        else:
            self.say("もう一回！")

        # 全員が笑うのを待つ。急かしても止まらずに見続ける
        deadline = self.clock() + self.args.smile_timeout
        nagged = False
        while self.clock() < deadline:
            group, _ = self.look(expressions=True)
            logger.info("笑顔: %s", [round(f.smile, 2) for f in group.faces])
            if (group and group.min_smile >= self.args.smile_threshold and group.closed_eyes == 0
                    and len(group) >= self.expected):
                break
            if not nagged and self.clock() > deadline - self.args.smile_timeout / 2:
                self.face("LAUGH")
                self.say("もっと笑ってー！ にっこりー！", wait=False)
                nagged = True
            self.settle(0.05)

        # 「チーズ」と言っている間も撮り続け、いちばん良い 1 枚を選ぶ
        self.face("HEART")
        self.say("はい、チーズ！", wait=False)
        t0 = self.clock()
        best = None
        while self.clock() - t0 < self.args.shutter_window:
            group, frame = self.look(expressions=True)
            if frame is not None:
                s = photo.score(group, frame, self.expected)
                if best is None or s > best[0]:
                    best = (s, group, frame)
            self.settle(0.05)
        return best

    # ---- 4. 片付け ---------------------------------------------------------

    def celebrate(self, shot: Shot) -> None:
        self.face("LOVE")
        n = len(shot.group)
        line = f"{n}人、ばっちり撮れました！" if n > 1 else "ばっちり撮れました！"
        if shot.group.mean_smile >= 0.7:
            line += " いい笑顔！"
        self.say(line + " スマホで見られますよ")
        self.walk("clap", 3.0)
        self.go_home()

    def go_home(self) -> None:
        self.point(0.0, 0.0)
        if abs(self.body) >= 2.0:
            self.turn(-self.body)
        while self.backs > 0:
            self.walk("forward")
            self.backs -= 1

    def loop(self) -> None:
        while True:
            self.wait_for_people()
            shot = self.shoot() if self.compose() else None
            if shot:
                self.celebrate(shot)
            else:
                self.go_home()
            self.face("SMILE")
            self.say("次の方どうぞー！", wait=False)
            self.wait_until_gone()

    # ---- キャリブレーション --------------------------------------------------

    def calibrate(self) -> Calibration:
        """正面に立った 1 人の顔を手がかりに、画角と首・体の回る向きを測る。"""
        self.face("THINKING")
        self.say("キャリブレーションをします。おひとりだけ、正面に立ってください")
        self.point(0.0, 0.0)
        self.wait_for_people()

        def where() -> tuple[float, float]:
            xs, ys = [], []
            for _ in range(3):
                group, _ = self.look()
                f = group.largest()
                if f is not None:
                    xs.append(f.cx)
                    ys.append(f.cy)
            if not xs:
                raise RuntimeError("顔を見失いました。正面に立ったまま、もう一度やってください")
            return statistics.median(xs), statistics.median(ys)

        before = self.cal
        self.cal = Calibration()  # 測っている間は首のコマンド値をそのまま使う（符号 +1）
        try:
            cal = self._measure(where)
        except BaseException:
            self.cal = before
            raise
        self.cal = cal
        logger.info("キャリブレーション結果: %s", cal)
        self.face("HAPPY")
        self.say(f"測れました！ 画角は横{cal.hfov:.0f}度、縦{cal.vfov:.0f}度でした")
        return cal

    def _measure(self, where) -> Calibration:
        cal = Calibration(measured=True)
        x0, y0 = where()
        yaw_runs, pitch_runs = [], []
        for d in (12.0, -12.0):
            self.point(d, 0.0)
            x, _ = where()
            yaw_runs.append((d, x - x0))
        for d in (10.0, -10.0):
            self.point(0.0, d)
            _, y = where()
            pitch_runs.append((d, y - y0))
        self.point(0.0, 0.0)

        for label, runs in (("首の左右", yaw_runs), ("首の上下", pitch_runs)):
            if any(abs(shift) < 0.02 for _, shift in runs):
                raise RuntimeError(f"{label}を動かしても顔が動きませんでした。首が熱で休んでいないか確かめてください")
        cal.yaw_sign = sign_from_shift(*yaw_runs[0])
        cal.hfov = statistics.mean(fov_from_shift(d, s) for d, s in yaw_runs)
        cal.pitch_sign = sign_from_shift(*pitch_runs[0])
        cal.vfov = statistics.mean(fov_from_shift(d, s) for d, s in pitch_runs)

        # 体の回転: rotate_right で何度、どちらへ回るか
        x0, _ = where()
        self.walk("rotate_right", 0.8)
        x1, _ = where()
        shift = x1 - x0
        if abs(shift) >= 0.02:
            cal.rotate_sign = 1 if shift < 0 else -1
            cal.rotate_deg_per_s = abs(shift) * cal.hfov / 0.8
        else:
            logger.warning("体を回しても顔が動かなかったので、回転は推測値のままにします")
        self.walk("rotate_left", 0.8)

        problems = []
        if not 30 <= cal.hfov <= 130:
            problems.append(f"横の画角 {cal.hfov:.0f}°")
        if not 20 <= cal.vfov <= 110:
            problems.append(f"縦の画角 {cal.vfov:.0f}°")
        if problems:
            raise RuntimeError("測った値がおかしいので保存しません: " + "、".join(problems))
        return cal
