"""カメラマン Palmimo のふるまい。

角度の約束:
  * 「視野の角度」は、ロボットが最初に向いていた方向を 0 として、右が +、下が + の度。
  * 首のコマンド値 (yaw, pitch) と視野の向きの対応は、実機ごとに Calibration の符号で決まる。
  * 体の向き (body) も同じ「右が +」で数え、帰るときに元へ戻す。

安全の約束:
  * 脚の過負荷・電圧低下で SDK が動きを止めたら、その回はもう歩かない（何かに引っかかっている）。
  * 後ろに下がった回数は、元に戻れなかったときも覚えておき、合計が上限を超えないようにする。
  * 1 回分の撮影で予期しないエラーが起きても、その回だけあきらめて次を待つ。
"""

from __future__ import annotations

import logging
import statistics
import time
from dataclasses import dataclass, replace
from pathlib import Path

import lines as L
from director import Review, review_offline
import photo
from calibration import Calibration, fov_from_shift, sign_from_shift
from status import Monitor
from vision import BLINK_CLOSED, Face, Group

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
CALIB_TURN_SECONDS = 0.4  # キャリブレーションで体を回す時間（正面の人が画面から出ない程度）
MAX_FAILURES = 3  # 続けてこれだけ失敗したらアプリを止める



def count_people(spans: list[tuple[float, float]]) -> int:
    """方向を変えて見た顔（角度の区間）から、重なりを除いた人数を数える。

    同じ人は、どの方向から見てもほぼ同じ角度に写る。ただし画角が 1 割ずれていると、
    見渡しの左右で 2° ほど（2 m 先の顔幅の半分ほど）ずれる。頬を寄せて並んだ人どうしでも
    顔の中心は顔幅の 1.1 倍以上離れるので、顔幅の 0.8 倍より近ければ同じ人とみなす
    （画角の誤差 15% ほどまで二重に数えない）。
    """
    people: list[tuple[float, float]] = []  # (中心, 幅)
    for a, b in sorted(spans, key=lambda s: (s[0] + s[1]) / 2):
        c, w = (a + b) / 2, b - a
        if people and c - people[-1][0] < max(w, people[-1][1]) * 0.8:
            continue
        people.append((c, w))
    return len(people)


class BlinkBaseline:
    """人ごとの「ふだんの目つぶり度」を覚えておき、それより目立って閉じたときだけ目つぶりとする。

    思いきり笑うと目が細くなり、eyeBlink が 0.5 を超える人がいる。一律の基準だと
    いちばん良い笑顔を「目つぶり」として減点・撮り直ししてしまう。並んで撮る間は
    人の左右の順は変わらないので、横位置の近さで同じ人を追う。
    """

    MARGIN = 0.25  # ふだんよりこれだけ閉じたら目つぶり
    MIN_SAMPLES = 3

    def __init__(self) -> None:
        self._tracks: list[tuple[float, list[float]]] = []  # (横位置, 目つぶり度の記録)

    def _track(self, f: Face) -> list[float]:
        best = min(self._tracks, key=lambda t: abs(t[0] - f.cx), default=None)
        if best is not None and abs(best[0] - f.cx) < f.width:
            self._tracks.remove(best)
            self._tracks.append((f.cx, best[1]))
            return best[1]
        samples: list[float] = []
        self._tracks.append((f.cx, samples))
        return samples

    def learn(self, group: Group) -> None:
        for f in group.faces:
            self._track(f).append(f.blink)

    def adjust(self, group: Group) -> Group:
        """目つぶり度を「ふだんとの差」に読み替えた Group を返す（eyes_closed の判定がそのまま使える）。"""
        faces = []
        for f in group.faces:
            samples = self._track(f)
            if len(samples) >= self.MIN_SAMPLES:
                limit = max(BLINK_CLOSED, statistics.median(samples) + self.MARGIN)
                f = replace(f, blink=max(0.0, min(1.0, f.blink - (limit - BLINK_CLOSED))))
            faces.append(f)
        return Group(faces)


MIN_TURN_SECONDS = 0.3
POSE_SECONDS = 2.5  # ポーズを頼んでから、みんながポーズを作るまで待つ時間
COUNT_SECONDS = 0.8  # カウントダウンの 1 つぶんの最短の間隔
STALE_FRAMES = 3  # 動いた直後に読み捨てる枚数（V4L2 の既定のバッファは 4 枚）
FOLLOW_DEADBAND = 0.12  # 待っている間、これ以上まん中からずれたら人のほうを向く（画面幅の割合）
SCAN_SECONDS = 6.0  # 誰も見えないまま、これだけ経ったら首を振って探す
BODY_LIMIT_DEG = 100.0  # 待っている間に体ごと向いてよい角度（正面から）
NECK_DEG_PER_S = 70.0  # SDK の首の追従（15 tick/フレーム × 60 fps ≒ 79°/秒）より少し遅めに見積もる
NECK_SETTLE_S = 0.25  # 止まってから揺れが収まるまで
LOCOMOTION = ("backward", "forward", "rotate_left", "rotate_right")


def neck_did_not_move(views: list[Group]) -> bool:
    """左・正面・右に首を振って見た 3 枚で、顔がどれも画面の同じ位置にいれば True（首が動いていない）。

    首が動いていれば、22° 振るごとに顔は画面幅の 3 割ほど横へずれる。
    """
    left, center, right = views
    if not center or len(left) != len(center) or len(right) != len(center):
        return False
    same = lambda a, b: all(abs(x.cx - y.cx) < 0.03 and abs(x.cy - y.cy) < 0.03 for x, y in zip(a.faces, b.faces))  # noqa: E731
    return same(left, center) and same(right, center)


def leg_trip(trip) -> bool:
    """SDK の保護の記録が、脚（体を支える側）の問題か。OverloadTrip.channel は "arm" / "leg"、
    RailTrip（電源の電圧低下）は脚の問題として扱う。中身が分からないものも、安全側で脚とみなす。"""
    channel = getattr(trip, "channel", None)
    return channel != "arm"


@dataclass
class Shot:
    path: Path
    group: Group
    score: float
    frame: object = None


class Cameraman:
    def __init__(self, robot, feed, finder, photo_dir: Path, args, cal: Calibration | None = None,
                 clock=time.monotonic, monitor: Monitor | None = None, trail=None, director=None, listener=None):
        self.robot = robot
        self.feed = feed
        self.finder = finder
        self.photo_dir = photo_dir
        self.args = args
        self.cal = cal or Calibration()
        self.clock = clock
        self.monitor = monitor or Monitor(args.smile_threshold)

        self.yaw = 0.0  # 首のコマンド値（度）
        self.pitch = 0.0
        self.body = 0.0  # 体の向き（視野の角度で、右が +）
        self.backs = 0  # 下がった回数。撮影後に同じだけ前に戻る（戻れなければ覚えておく）
        self.expected = 0  # 見渡して数えた人数
        self.legs_ok = True  # 脚の保護が働いたら、その回はもう歩かない
        self.neck_ok = True  # 首が熱で休憩中なら、向きは体で合わせる
        self._moved_at = 0.0  # 最後に体や首を動かし終えた時刻
        self._looked_at = 0.0  # 最後にフレームを見た時刻
        self._no_frame = 0
        self._barker_i = 0
        self._last_group = Group([])
        self._speech = None  # 最後に頼んだセリフ
        self._speech_failed = False
        self._reviewed: set[str] = set()  # この組にもう言った講評
        self._pose_job = None  # 構図合わせ中に頼んだ、AI のポーズの提案
        self._group_id: str | None = None  # いま撮っている組（1 枚目の写真の名前）
        self.director = director
        self.listener = listener  # 「歩いて撮って」を聞く（キーがあるときだけ）
        self.walking = False  # この組は歩いて（下がる・体ごと回る）合わせてよいか。ふだんは首だけ
        self._walk_hinted = False
        self.spoken = 0  # 話し始めたセリフの数（聞き取りが自分の声を捨てるのに使う）
        self._last_seen = None  # (frame, group)
        self.trail = trail

    # ---- 体の基本動作 ----------------------------------------------------

    def say(self, text: str, *, wait: bool = True) -> None:
        """必ず言うセリフ。wait=True なら言い終わるまで待つ。"""
        logger.info("🗣 %s", text)
        self.spoken += 1
        handle = self.robot.say(text)
        if handle is not None:
            self._speech = handle
            if wait:
                handle.join()
                self._check_speech(handle)

    def _check_speech(self, handle) -> None:
        """声が出なかったら（再生や合成の失敗）、1 回だけログに出す。黙ったまま動き続けると気づけないため。"""
        error = getattr(handle, "error", None)
        if error is not None and not self._speech_failed:
            self._speech_failed = True
            logger.error("声が出ていません（%s）。スピーカー（ReSpeaker）の USB と、mode=check の「スピーカー」を確かめてください",
                         error)

    def chat(self, text: str) -> bool:
        """言えたら言う、ひとこと（待たない）。まだ前のセリフを話していたら言わずに捨てる。

        待たずに話すセリフが順番待ちで溜まると、相手がもう動いた後や
        カウントダウンの最中に、古い注意が遅れて流れてしまうため。
        """
        if self._speech is not None and self._speech.is_alive():
            logger.info("🗣（話し中なので省略）%s", text)
            return False
        self.say(text, wait=False)
        return True

    def face(self, name: str) -> None:
        self.robot.set_expression(name)

    def state(self, name: str, detail: str = "") -> None:
        self.monitor.set_state(name, detail)

    def pause(self, seconds: float = 0.3) -> None:
        """その場で待つ（待機姿勢を保ったまま、制御は回し続ける）。"""
        self.robot.run(seconds=seconds)

    def _moved(self) -> None:
        self._moved_at = self.clock()

    def walk(self, motion: str, seconds: float = STEP_SECONDS) -> bool:
        """脚の動きを seconds 秒。SDK の保護で止まったら False を返し、以後この回は歩かない。"""
        legs = motion in LOCOMOTION
        if legs and not self.legs_ok:
            return False
        earlier = self._drain_trips()  # 歩く前に起きていた分（首・待機中の電圧低下など）は脚のせいにしない
        if earlier:
            logger.warning("保護が働いていた（%s の前）: %s", motion, earlier)
        getattr(self.robot, motion)()
        self.robot.run(seconds=seconds)
        self.robot.stop()
        self.robot.run(seconds=0.6)  # 待機姿勢に戻りきるまで
        self._moved()
        trips = self._drain_trips()
        # 腕（手を振る・拍手の腕）の保護なら歩くのは続けてよい。体を支える脚の過負荷と
        # 電源の電圧低下は、手を振っている最中に起きても脚の問題なので、以後は歩かない
        leg_trips = [t for t in trips if leg_trip(t)]
        if trips and not leg_trips:
            logger.warning("腕の保護が働いた（%s 中）。歩くのはそのまま続けます: %s", motion, trips)
            return False
        if leg_trips:
            logger.warning("脚の保護が働いた（%s 中）: %s", motion, trips)
            self.legs_ok = False
            self.face("SURPRISED")
            self.say(L.LEGS_TIRED)
            return False
        return True

    def _drain_trips(self) -> list:
        trips = []
        for name in ("drain_overload_trips", "drain_rail_trips"):
            fn = getattr(self.robot, name, None)
            if fn is not None:
                trips += list(fn())
        return trips

    # 視野の向き（度）と首のコマンド値の換算
    @property
    def neck_h(self) -> float:
        return self.cal.yaw_sign * self.yaw

    @property
    def neck_v(self) -> float:
        return self.cal.pitch_sign * self.pitch

    def point(self, h: float | None = None, v: float | None = None) -> bool:
        """首を、視野の向き (h: 右が +, v: 下が +) へ向ける。範囲外は端で止める。

        首が熱で休憩中なら False（首は SDK が真ん中に戻している）。
        """
        before = (self.yaw, self.pitch)
        if h is not None:
            self.yaw = max(-YAW_LIMIT_DEG, min(YAW_LIMIT_DEG, self.cal.yaw_sign * h))
        if v is not None:
            self.pitch = max(-PITCH_UP_LIMIT_DEG, min(PITCH_DOWN_LIMIT_DEG, self.cal.pitch_sign * v))
        travel = max(abs(self.yaw - before[0]), abs(self.pitch - before[1]))
        from palmimo_sdk import NeckPitchDegrees, NeckYawDegrees

        ok = self.robot.look(NeckPitchDegrees(self.pitch), NeckYawDegrees(self.yaw))
        if not ok:
            self.yaw = self.pitch = 0.0  # 休憩中は SDK が首を真ん中に固定する
            if self.neck_ok:
                logger.warning("首が熱で休憩中。向きは体で合わせる")
                self.chat(L.NECK_HOT)
            self.neck_ok = False
            travel = max(abs(before[0]), abs(before[1]))  # SDK が真ん中へ戻すぶん
        # 首は SDK の中で 1 フレーム 15 tick（約 79°/秒）ずつ近づく。動き終わるまで待ってから見る
        self.robot.run(seconds=NECK_SETTLE_S + travel / NECK_DEG_PER_S)
        self._moved()
        return ok

    def turn(self, deg: float, *, undo: bool = False) -> float:
        """体ごと視野を deg 度（右が +）回す。実際に回ったと見込む角度を返す。

        体ごと回るのは歩くのと同じ。「歩いて撮って」と言われた組でなければ回らない（undo は、回った分を戻すとき）。
        """
        if not undo:
            self.check_walk_request()
        if abs(deg) < 2.0 or not self.legs_ok or not (self.walking or undo):
            return 0.0
        seconds = min(2.0, max(MIN_TURN_SECONDS, abs(deg) / self.cal.rotate_deg_per_s))
        rightward = (deg > 0) == (self.cal.rotate_sign > 0)
        self.walk("rotate_right" if rightward else "rotate_left", seconds)
        moved = (1 if deg > 0 else -1) * seconds * self.cal.rotate_deg_per_s
        self.body += moved  # 保護で途中で止まっても、回り始めてはいるので見込みで数える
        return moved

    def snap(self):
        """首や体を動かし終えた後に届いたフレーム。動いた直後なら 1 枚読み捨てる（ブレ防止）。"""
        # カメラ（V4L2）には数枚ぶん古いフレームが溜まっていることがあり、届いた時刻は露光より遅れる。
        # 動いた直後は溜まっている分を読み捨てて、動き終わってから写したものだけで判断する
        skip = STALE_FRAMES if self._moved_at > self._looked_at else 0
        frame = self.feed.fresh(after=self._moved_at, skip=skip)
        self._looked_at = self.clock()
        if frame is None:
            self._no_frame += 1
            if self._no_frame == 3:
                logger.error("カメラからフレームが届かない")
                self.face("SAD")
                self.chat(L.NO_CAMERA)
        else:
            self._no_frame = 0
        return frame

    def look(self, *, expressions: bool = False) -> tuple[Group, object]:
        frame = self.snap()
        if frame is None:
            return Group([]), None
        group = self.finder.find(frame, expressions=expressions)
        self.monitor.observe(frame, group)
        self._last_seen = (frame, group)
        return group, frame

    def trace(self, label: str, note: str = "", seen: tuple | None = None) -> None:
        """見たもの（既定は最後に見た 1 枚）を、判断の理由といっしょにデバッグ記録へ残す（--debug のときだけ）。"""
        seen = seen or self._last_seen
        if self.trail is not None and seen is not None and seen[0] is not None:
            frame, group = seen
            self.trail.add(label, frame, group, note, self.args.smile_threshold)

    # ---- 1. 待機と呼び込み ------------------------------------------------

    def wait_for_people(self, min_people: int | None = None) -> Group:
        """min_people 人以上が TRIGGER_SECONDS 映り続けるまで待つ。最後に見えた顔を返す。"""
        need = self.args.min_people if min_people is None else min_people
        self.state("waiting")
        self.face("SMILE")
        since = None
        misses = 0
        idle_from = seen_at = self.clock()
        while True:
            group, _ = self.look()
            now = self.clock()
            if group:
                seen_at = now
                self.follow(group)  # 見えている人のほうを向く
            elif now - seen_at >= SCAN_SECONDS:
                if self.scan():  # 誰も見えない間は、ときどき首を振って探す
                    seen_at = self.clock()
                    continue
                seen_at = self.clock()
            if len(group) >= need:
                since = since if since is not None else now
                misses = 0
                if now - since >= TRIGGER_SECONDS:
                    return group
                idle_from = now
            elif since is not None and misses < 1:
                misses += 1  # 1 フレームだけ見失ったのは検出のゆらぎ。数え直さない
            else:
                since = None
                misses = 0
                if self.args.barker_interval and now - idle_from >= self.args.barker_interval:
                    self.bark()
                    self.state("waiting")
                    idle_from = self.clock()
            self.pause(0.3)

    def follow(self, group: Group) -> None:
        """見えている人たちのまん中へ向く。首で届かなければ体ごと（回りすぎない範囲で）。

        まん中から少しずれているだけなら動かない（ちょこちょこ首を振らない）。
        """
        x0, y0, x1, y1 = group.box
        err_x, err_y = (x0 + x1) / 2 - 0.5, (y0 + y1) / 2 - TARGET_CY
        move_x, move_y = abs(err_x) > FOLLOW_DEADBAND, abs(err_y) > FOLLOW_DEADBAND and self.neck_ok
        if not (move_x or move_y):
            return
        h = self.neck_h + err_x * self.cal.hfov * AIM_GAIN if move_x else self.neck_h
        v = self.neck_v + err_y * self.cal.vfov * AIM_GAIN if move_y else None
        beyond = abs(h) > YAW_LIMIT_DEG or not self.neck_ok
        if move_x and beyond and abs(self.body + h - self.neck_h) <= BODY_LIMIT_DEG:
            self.aim_at(h, v)  # 首の先にいる人へは体ごと
        else:
            self.point(h, v)

    def scan(self) -> bool:
        """首を左右いっぱいに振って人を探し、見つけたらそちらを向く。見つかったら True。"""
        if not self.neck_ok:
            return False
        start = self.neck_h
        for h in (-YAW_LIMIT_DEG, YAW_LIMIT_DEG):
            self.point(h, None)
            group, _ = self.look()
            if group:
                logger.info("首を %+.0f° に振ったら %d 人見つけた", h, len(group))
                self.trace("scan-found", f"首 {h:+.0f}° で {len(group)} 人")
                self.follow(group)
                return True
        self.point(start, None)
        return False

    def bark(self) -> None:
        """誰もいないときの呼び込み。見回して（見つけたらそちらを向いて）、声をかけて、手を振る。"""
        self.state("barking")
        self.face("HAPPY")
        self.scan()
        self.chat(L.BARKER[self._barker_i % len(L.BARKER)])
        self._barker_i += 1
        self.walk("wave", 2.5)
        self.face("SMILE")

    def wait_until_gone(self) -> None:
        """撮った組がいなくなるまで待つ（同じ組を延々と撮らないため）。"""
        self.state("waiting", "次の方を待っています")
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
                    self.say(L.REARM)
                    return
            self.pause(0.5)

    # ---- 2. 構図合わせ -----------------------------------------------------

    def survey(self) -> tuple[int, float, float] | None:
        """首を左右に振ってグループ全体を見渡す。

        画面の端で見切れた顔は検出されないので、1 か所から見ただけでは全員かどうか
        分からない。3 方向から見て、(人数, 左端, 右端) を体の正面を 0 とした視野の角度で返す。
        人数は、方向ごとに見えた顔を角度で突き合わせ、同じ人を 1 回だけ数えたもの。
        首が休憩中なら、正面だけで数える。誰もいなければ None。
        """
        self.state("surveying")
        self.face("THINKING")
        seen: list[tuple[float, float]] = []  # (顔の左端, 右端) の角度
        hfov = self.cal.hfov
        views: list[Group] = []
        for h in (-SURVEY_DEG, 0.0, SURVEY_DEG) if self.neck_ok else (0.0,):
            self.point(h, None)
            group, _ = self.look()
            views.append(group)
            self.trace(f"survey{h:+.0f}", f"首 {self.neck_h:+.0f}° から {len(group)} 人")
            for f in group.faces:
                seen.append((self.neck_h + (f.x0 - 0.5) * hfov, self.neck_h + (f.x1 - 0.5) * hfov))
        if len(views) == 3 and neck_did_not_move(views):
            # 首を左右に 44° 振ったのに、顔が画面の同じところにいる = 首が実際には動いていない
            # （引っかかっている・サーボが応えていない）。同じ人を 3 回数えないよう、正面だけで数え、
            # 以後は体で向きを合わせる
            logger.error("首を振っても映像が変わりません。首が動いていないようなので、体で向きを合わせます")
            self.trace("neck-stuck", "首を振っても顔の位置が変わらない")
            self.neck_ok = False
            self.yaw = 0.0  # 首は命令どおりには向いていない。見えているのは正面（体の向き）とみなす
            seen = [((f.x0 - 0.5) * hfov, (f.x1 - 0.5) * hfov) for f in views[1].faces]
        if not seen:
            return None
        count = count_people(seen)
        left, right = min(a for a, _ in seen), max(b for _, b in seen)
        logger.info("見渡し: %d 人, 左右 %.1f°〜%.1f°", count, left, right)
        return count, left, right

    def level(self, group: Group) -> None:
        """見つけた顔の高さに首を合わせる（机の上から立っている人を見上げるときなど）。"""
        if not group:
            return
        _, y0, _, y1 = group.box
        err_y = (y0 + y1) / 2 - TARGET_CY
        if abs(err_y) > 0.08:
            self.point(None, self.neck_v + err_y * self.cal.vfov * AIM_GAIN)

    def compose(self, trigger: Group | None = None) -> bool:
        self.state("composing")
        self.face("HAPPY")
        self.say(L.GATHER)
        self.pause(2.0)  # 集まる時間
        if trigger is not None:
            self.level(trigger)

        # 見渡して、入りきるまで下がる
        usable = self.cal.hfov * (1 - 2 * MARGIN_X)
        while True:
            seen = self.survey()
            if seen is None:
                self.face("SAD")
                self.say(L.NOBODY)
                return False
            self.expected, left, right = seen
            fits = right - left <= usable
            self.trace("survey-result", f"{self.expected} 人、幅 {right - left:.0f}°（入るのは {usable:.0f}° まで）"
                       + ("" if fits else " → 下がる"))
            if fits or not self.step_back():
                break
        self.state("composing", f"{self.expected} 人")
        self.aim_at((left + right) / 2, None)
        self.chat(L.counted(self.expected))
        self._pose_job = self._ai_start("start_pose", self.snap(), self.expected)  # 構図を直している間に AI が考える
        self.check_light()

        deadline = self.clock() + self.args.compose_timeout
        good = misses = squeeze_asks = 0
        last_nag = -1e9
        nags: dict[str, int] = {}

        while self.clock() < deadline:
            group, _ = self.look()
            if not group:
                misses += 1
                if misses >= 5:
                    self.trace("lost", "5 回続けて誰も見えない")
                    self.face("SAD")
                    self.say(L.NOBODY)
                    return False
                self.pause(0.3)
                continue
            misses = 0
            x0, y0, x1, y1 = group.box
            width = x1 - x0

            # 入りきらない（または見渡したときより少ない = 誰か見切れている）→ 下がる。下がれないなら寄ってもらう
            if width > 1 - 2 * MARGIN_X or len(group) < self.expected:
                good = 0
                if self.step_back():
                    continue
                if squeeze_asks < 2:
                    self.face("SURPRISED")
                    if self.walking:
                        self.say(L.CANT_BACK)
                    else:
                        self.say(L.PLEASE_STEP_BACK if squeeze_asks == 0 else L.SQUEEZE_ALL)
                        self.hint_walk()
                    squeeze_asks += 1
                    self.pause(1.5)
                    continue
                self.expected = len(group)  # 詰めてもらっても入らない。今見えている人で撮る
                if width > 1 - 2 * MARGIN_X:
                    self.trace("composed", "下がれず、詰めてもらっても入りきらない。このまま撮る")
                    return True
                continue

            # 小さく写りすぎ → 前に出る（下がった分まで）
            if width < 0.25 and self.backs > 0 and self.legs_ok:
                good = 0
                self.chat(L.COME_CLOSER)
                if self.walk("forward"):
                    self.backs -= 1
                continue

            # 離れて立っている人がいたら声をかける。撮る前に動いてもらう注意なので、言い終わって
            # 少し待ってから続ける（同じ注意は 2 回まで。しつこくしない）
            if self.clock() - last_nag > 5.0:
                advice = self.spacing_advice(group)
                if advice and nags.get(advice, 0) < 2:
                    nags[advice] = nags.get(advice, 0) + 1
                    self.say(advice)
                    self.pause(2.0)  # 動いてもらう時間
                    last_nag = self.clock()
                    good = 0
                    continue

            # 真ん中に合わせる
            err_x = (x0 + x1) / 2 - 0.5
            err_y = (y0 + y1) / 2 - TARGET_CY
            inside = x0 >= MARGIN_X and x1 <= 1 - MARGIN_X and y0 >= MARGIN_TOP
            if abs(err_x) < 0.06 and (abs(err_y) < 0.08 or not self.neck_ok) and inside:
                good += 1
                if good >= 2:
                    self.trace("composed", f"{len(group)} 人、真ん中に入った")
                    return True
                self.pause(0.3)
                continue
            good = 0
            before = (self.yaw, self.pitch, self.body)
            self.aim_at(self.neck_h + err_x * self.cal.hfov * AIM_GAIN,
                        self.neck_v + err_y * self.cal.vfov * AIM_GAIN)
            if (self.yaw, self.pitch, self.body) == before:
                self.trace("composed", f"首も体もこれ以上動かせない（ずれ 横 {err_x:+.2f} 縦 {err_y:+.2f}）")
                return True

        self.trace("composed", "時間切れ。今の構図で撮る")
        return True

    def aim_at(self, h: float, v: float | None) -> None:
        """視野を h（と v）へ。首で届かない左右は体ごと回す。首が休憩中なら左右は体だけで合わせる。"""
        if not self.neck_ok:
            if abs(h - self.neck_h) > self.cal.hfov * 0.05:
                self.turn(h - self.neck_h)
            return
        if abs(h) > YAW_LIMIT_DEG:
            h -= self.turn(h)  # 首が回りきるなら体ごと向きを変え、首は真ん中寄りに戻す
        self.point(h, v)

    def _listen(self, on: bool) -> None:
        if self.listener is not None:
            self.listener.listen(on)

    def check_walk_request(self) -> bool:
        """「歩いて撮って」が聞こえていたら、この組は歩いて合わせる。"""
        if not self.walking and self.listener is not None and self.listener.heard_walk():
            self.walking = True
            self.trace("walk", "「歩いて撮って」が聞こえた")
            self.face("HAPPY")
            self.say(L.WALK_OK)
        return self.walking

    def hint_walk(self) -> None:
        """入りきらないとき、声で頼めば歩けることを 1 組に 1 回だけ教える（聞けるときだけ）。"""
        if self.listener is not None and self.listener.enabled and not self._walk_hinted:
            self._walk_hinted = True
            self.say(L.WALK_HINT)

    def step_back(self) -> bool:
        """1 歩下がる。歩いてと言われていない・上限に達している・脚の保護が働いたら False。"""
        self.check_walk_request()
        if not self.walking or self.backs >= self.args.max_back_steps or not self.legs_ok:
            return False
        self.face("THINKING")
        self.say(L.STEP_BACK)
        self.backs += 1  # 途中で止まっても下がり始めてはいるので、先に数える（上限を超えない側に倒す）
        return self.walk("backward")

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
                return L.STRAGGLER_LEFT
            if gaps[-1] > max(2.5 * fw, 2.5 * statistics.median(gaps[:-1])):
                return L.STRAGGLER_RIGHT
        if min(gaps) > 2.5 * fw:
            return L.SQUEEZE_ALL if len(faces) > 2 else L.SQUEEZE_TWO
        return None

    def check_light(self) -> None:
        frame = self.snap()
        if frame is not None and photo.brightness(frame) < photo.DARK_LEVEL:
            self.chat(L.DARK)

    # ---- 3. 撮影 -----------------------------------------------------------

    def shoot(self, pose: str | None = None, *, smile: bool | None = None) -> Shot | None:
        """1 枚撮る。pose があれば、そのポーズを頼んでから撮る。

        smile: 全員の笑顔を待つか。既定は「お題が無いときだけ待つ」（変顔やびっくり顔でも撮れるように）。
        """
        if smile is None:
            smile = not pose
        self.state("shooting")
        if pose:
            self.face("IDEA")
            self.say(pose)
            self.pause(POSE_SECONDS)
        best: tuple[float, Group, object] | None = None
        blinks = BlinkBaseline()
        for attempt in range(self.args.max_retakes + 1):
            take = self._take(blinks, first=attempt == 0, smile=smile)
            if take is None:
                break
            if best is None or take[0] > best[0]:
                best = take
            ts, group, tframe = take
            missing = self.expected - len(group)
            self.trace(f"take{attempt + 1}", f"点数 {ts:.1f}、{len(group)}/{self.expected} 人、目つぶり {group.closed_eyes}",
                       seen=(tframe, group))
            if group.closed_eyes == 0 and missing <= 0:
                break
            if attempt < self.args.max_retakes:
                self.face("SURPRISED")
                if group.closed_eyes:
                    self.say(L.RETAKE_BLINK)
                else:
                    self.say(L.RETAKE_MISSING)

        if best is None:
            self.face("SAD")
            self.say(L.CAMERA_TROUBLE)
            return None
        s, group, frame = best
        if photo.free_mb(self.photo_dir) < photo.FULL_DISK_MB:
            logger.error("空き容量が %.0f MB しかないので保存しません", photo.free_mb(self.photo_dir))
            self.face("SAD")
            self.say(L.DISK_FULL)
            return None
        if self.args.stamp:
            frame = photo.stamp(frame, photo.date_label())
        path = photo.save(frame, self.photo_dir)
        photo.purge(self.photo_dir, getattr(self.args, "keep_hours", 0.0))
        logger.info("保存: %s（%d 人, 笑顔 %.2f, 目つぶり %d, 点数 %.1f）",
                    path.name, len(group), group.mean_smile, group.closed_eyes, s)
        self.monitor.shot(path.name, len(group), group.mean_smile, group.closed_eyes)
        photo.write_note(path, group=self._group_id or path.stem, pose=pose)
        self._group_id = self._group_id or path.stem  # この組の写真は、1 枚目の名前でまとめる
        return Shot(path, group, s, frame)

    def _take(self, blinks: BlinkBaseline, *, first: bool, smile: bool = True) -> tuple[float, Group, object] | None:
        """カウントダウン → 笑顔待ち → シャッター。採点がいちばん高いフレームを返す。"""
        self.face("HAPPY")
        if first:
            self.say(L.READY if smile else L.POSE_GO)
            for word, expr in L.COUNTDOWN:
                t = self.clock()
                self.face(expr)
                self.say(word)
                # 声が短くても（出なくても）、数える間隔は保つ
                self.pause(max(0.0, COUNT_SECONDS - (self.clock() - t)))
        else:
            self.say(L.AGAIN)

        # 全員が笑って目を開けるのを待つ。急かしても止まらずに見続ける。
        # 表情モデルが使えない機械では待たない（笑顔度がいつも 0 なので、待っても時間切れになるだけ）
        expressive = getattr(self.finder, "expressions_available", True)
        deadline = self.clock() + (self.args.smile_timeout if expressive and smile else 0.0)
        nagged = False
        group = Group([])
        while self.clock() < deadline:
            group, _ = self.look(expressions=True)
            blinks.learn(group)
            group = blinks.adjust(group)
            if (group and group.min_smile >= self.args.smile_threshold and group.closed_eyes == 0
                    and len(group) >= self.expected):
                break
            if not nagged and self.clock() > deadline - self.args.smile_timeout / 2:
                self.face("LAUGH")
                self.chat(L.MORE_SMILE)
                nagged = True
            self.pause(0.05)
        logger.info("笑顔: %s", [round(f.smile, 2) for f in group.faces])

        # 「チーズ」と言っている間も撮り続け、いちばん良い 1 枚を選ぶ
        self.face("HEART")
        if self._speech is not None and self._speech.is_alive():
            self.robot.stop_speech()  # 「もっと笑って」の途中でも、シャッターの合図を優先する
        self.say(L.CHEESE, wait=False)
        t0 = self.clock()
        best = None
        while self.clock() - t0 < self.args.shutter_window:
            group, frame = self.look(expressions=True)
            group = blinks.adjust(group)
            if frame is not None:
                s = photo.score(group, frame, self.expected)
                if best is None or s > best[0]:
                    best = (s, group, frame)
            self.pause(0.05)
        return best

    # ---- 4. 片付け ---------------------------------------------------------

    def celebrate(self, shot: Shot) -> None:
        self.state("celebrating")
        self.face("LOVE")
        n = len(shot.group)
        self.say(L.done(n, shot.group.mean_smile >= 0.7))
        self.walk("clap", 3.0)

    def _ai_start(self, what: str, frame, people: int):
        """AI に考え始めてもらう（待たない）。AI が無い・フレームが無いときは None。"""
        if self.director is None or not self.director.enabled or frame is None:
            return None
        return getattr(self.director, what)(frame, people)

    def _ai_wait(self, job):
        """AI の答えを待つ。待っている間もロボットの制御は回し続ける（表情・首の保護・姿勢）。"""
        if job is None:
            return None
        while not job.done():
            self.pause(0.2)
        return job.take()

    def review(self, shot: Shot, job=None) -> Review:
        """撮った写真の講評を言う。AI があれば AI、なければ写真の数値から。次のポーズの提案も返す。

        job は先に頼んでおいた AI の講評（拍手している間に考えてもらう）。
        """
        g = shot.group
        if job is not None and not job.done():
            self.face("THINKING")
        review = self._ai_wait(job)
        if review is None:
            cx = statistics.mean(f.cx for f in g.faces) - 0.5 if g.faces else 0.5
            bright = photo.brightness(shot.frame) if shot.frame is not None else 128.0
            review = review_offline(len(g), g.mean_smile, g.closed_eyes, bright, cx, self._reviewed)
        self._reviewed.add(review.good_point)
        photo.write_note(shot.path, caption=review.good_point)
        self.face("HAPPY")
        self.say(review.good_point)
        self.trace("review", review.good_point + (f" / 次: {review.next_pose}" if review.next_pose else ""))
        return review

    def suggest_pose(self):
        """撮る前に、AI に「撮りたいイメージ」に近づくポーズを 1 つ考えてもらう（AI があるときだけ）。Pose か None。"""
        job = self._pose_job or self._ai_start("start_pose", self.snap(), self.expected)
        self._pose_job = None
        if job is None:
            return None
        if not job.done():
            self.face("THINKING")
            self.chat(L.THINK_POSE)
        pose = self._ai_wait(job)
        if pose:
            self.trace("pose", pose.advice + ("" if pose.smile else "（笑顔は待たない）"))
        return pose

    def photo_session(self) -> list[Shot]:
        """1 組ぶんの撮影: 1 枚目 → 講評 → ポーズを変えて shots 枚まで。"""
        self._reviewed: set[str] = set()
        self._group_id = None
        idea = self.suggest_pose()
        shot = self.shoot(idea.advice, smile=idea.smile) if idea else self.shoot()
        if not shot:
            return []
        shots = [shot]
        job = self._ai_start("start_review", shot.frame, len(shot.group))  # 拍手している間に AI が講評を考える
        self.celebrate(shot)
        review = self.review(shot, job)
        for k in range(1, max(1, getattr(self.args, "shots", 1))):
            pose = review.next_pose or L.POSES[(k - 1) % len(L.POSES)]
            if len(self.look()[0]) < self.args.min_people:
                break  # もう行ってしまった
            extra = self.shoot(pose=pose)
            if not extra:
                break
            shots.append(extra)
            job = self._ai_start("start_review", extra.frame, len(extra.group))
            self.face("LOVE")
            self.walk("nod", 1.6)
            review = self.review(extra, job)
        if len(shots) > 1:
            self.say(L.shots_done(len(shots)))
        return shots

    def go_home(self) -> None:
        """もとの場所・向きへ。下がったのは回った後なので、先に（回ったままの向きで）前へ戻り、
        それから向きを戻す。逆の順だと、回った角度のぶん横にずれていく。"""
        self.return_position()
        self.face_front()

    def return_position(self) -> None:
        """下がった分だけ前へ戻る（向きはそのまま。撮った組のほうを見たまま）。"""
        while self.backs > 0 and self.legs_ok:
            if not self.walk("forward"):
                break
            self.backs -= 1
        if self.backs > 0:
            logger.warning("元の位置に %d 歩ぶん戻れていない（次の回はその分だけ下がれる回数が減る）", self.backs)

    def face_front(self) -> None:
        """首を真ん中へ、体をもとの向きへ。"""
        self.point(0.0, 0.0)
        # 1 回の turn は 2 秒まで。大きく回っていたら何回かに分けて戻す。いちばん短い回転
        # （0.3 秒）の半分より小さいずれは、回すとかえって行き過ぎるのでそのままにする
        enough = max(2.0, 0.5 * MIN_TURN_SECONDS * self.cal.rotate_deg_per_s)
        for _ in range(4):
            if abs(self.body) < enough or not self.turn(-self.body, undo=True):
                break

    def session(self) -> None:
        """1 組ぶん: 待つ → 構図 → 撮影 → 片付け → いなくなるのを待つ。"""
        self.walking = self._walk_hinted = False  # 新しい組。ふだんは歩かずに首だけで合わせる
        self._listen(True)
        trigger = self.wait_for_people()
        self.legs_ok = True  # 新しい回。前の回で引っかかっていても、もう一度だけ試す
        self.neck_ok = True
        composed = self.compose(trigger)
        self._listen(False)
        if composed:
            if self.photo_session():
                self.face("HAPPY")
                self.say(L.QR_GUIDE)
        # 撮った組のほうを向いたまま、いなくなるのを待つ。先に正面へ戻ると、横にいた組が
        # 見えなくなって「もういない」と思い、同じ組を見つけ直して撮り続けてしまう
        self.return_position()
        self.face("SMILE")
        self.chat(L.NEXT)
        self.wait_until_gone()
        self.face_front()
        self.walking = False
        if self.listener is not None:
            self.listener.forget()  # 前の組の「歩いて」を次の組に持ち越さない

    def loop(self) -> None:
        failures = 0
        while True:
            try:
                self.session()
                failures = 0
            except Exception:
                failures += 1
                logger.exception("撮影の途中でエラー（%d 回目）", failures)
                if failures >= MAX_FAILURES:
                    raise
                self.recover()

    def recover(self) -> None:
        """エラーのあと、できる範囲で元の姿勢に戻す。ここで失敗しても次の回に進む。"""
        self.state("error")
        try:
            self.robot.stop()
            self.face("SAD")
            self.say(L.RECOVER)
            self.go_home()
        except Exception:
            logger.exception("立て直しにも失敗")

    # ---- キャリブレーション --------------------------------------------------

    def calibrate(self) -> Calibration:
        """正面に立った 1 人の顔を手がかりに、画角と首・体の回る向きを測る。"""
        self.state("calibrating")
        self.face("THINKING")
        self.say(L.CALIB_START)
        self.point(0.0, 0.0)
        self.wait_for_people(min_people=1)  # 本番用に min_people を 3 にしていても 1 人で測れる
        self.state("calibrating")

        def where() -> tuple[float, float]:
            xs, ys = [], []
            for _ in range(3):
                group, _ = self.look()
                f = group.largest()
                if f is not None:
                    xs.append(f.cx)
                    ys.append(f.cy)
            if not xs:
                raise RuntimeError(L.CALIB_LOST)
            return statistics.median(xs), statistics.median(ys)

        before = self.cal
        self.cal = Calibration()  # 測っている間は首のコマンド値をそのまま使う（符号 +1）
        try:
            cal = self._measure(where)
        except Exception:
            self.cal = before
            self.point(0.0, 0.0)
            raise
        except BaseException:
            self.cal = before  # 「停止」を受けたら動かない。待機姿勢へは park が戻す
            raise
        self.point(0.0, 0.0)
        self.cal = cal
        logger.info("キャリブレーション結果: %s", cal)
        self.face("HAPPY")
        self.say(L.calib_done(cal.hfov, cal.vfov))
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
                raise RuntimeError(L.calib_still(label))
        cal.yaw_sign = sign_from_shift(*yaw_runs[0])
        cal.hfov = statistics.mean(fov_from_shift(d, s) for d, s in yaw_runs)
        cal.pitch_sign = sign_from_shift(*pitch_runs[0])
        cal.vfov = statistics.mean(fov_from_shift(d, s) for d, s in pitch_runs)

        problems = []
        if not 30 <= cal.hfov <= 130:
            problems.append(f"横の画角 {cal.hfov:.0f}°")
        if not 20 <= cal.vfov <= 110:
            problems.append(f"縦の画角 {cal.vfov:.0f}°")
        if problems:
            raise RuntimeError(L.calib_odd("、".join(problems)))

        self._measure_rotation(cal, where)
        return cal

    def _measure_rotation(self, cal: Calibration, where) -> None:
        """体の回転: rotate_right で何度、どちらへ回るか。測れなくても推測値のまま続ける。"""
        x0, _ = where()
        turned = self.walk("rotate_right", CALIB_TURN_SECONDS)
        stopped = False
        try:
            if not turned:
                logger.warning("体を回せなかったので、回転は推測値のままにします")
                return
            try:
                x1, _ = where()
            except RuntimeError:
                logger.warning("体を回したら顔が画面から出たので、回転は推測値のままにします")
                return
            shift = x1 - x0
            if abs(shift) < 0.02:
                logger.warning("体を回しても顔が動かなかったので、回転は推測値のままにします")
                return
            cal.rotate_sign = 1 if shift < 0 else -1
            cal.rotate_deg_per_s = abs(shift) * cal.hfov / CALIB_TURN_SECONDS
        except BaseException as e:
            stopped = not isinstance(e, Exception)  # 「停止」を受けたら、戻すためでも歩かない
            raise
        finally:
            if turned and not stopped:
                self.walk("rotate_left", CALIB_TURN_SECONDS)  # 元の向きへ
