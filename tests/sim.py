"""テスト用の「ロボット + カメラ + 顔検出」をまとめた小さな世界。

人は角度（度、右が +、下が +）で置く。ロボットが下がると見かけの角度と顔の大きさが縮み、
首や体を回すと視野が動く。フレームの端で見切れた顔は検出されない（本物の YuNet と同じ）。
モデルもハードも要らないので、ふるまいのロジックだけを素早く確かめられる。
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from dataclasses import dataclass, field

import numpy as np

from vision import Face, Group


@dataclass
class Person:
    h: float  # 左右の角度
    v: float = -5.0  # 上下の角度（少し上）
    smile: float = 0.9
    blink: float = 0.0  # 目つぶり度。blink_until までこの値
    blink_until: float = 0.0
    blink_fn: object = None  # world -> 目つぶり度。あればこちらを使う（「チーズの瞬間だけ」など）


class Speech:
    """SpeechHandle の代わり。止められたら（stop_speech）その時点で終わる。"""

    def __init__(self, world, end):
        self.world, self.end = world, end

    def is_alive(self):
        return self.world.t < min(self.end, self.world._speech_end)

    def join(self, timeout=None):
        self.world.t = max(self.world.t, min(self.end, self.world._speech_end))


@dataclass
class World:
    people: list[Person]
    face_deg: float = 7.0  # 顔の見かけの幅（距離 1 のとき）
    hfov: float = 60.0
    vfov: float = 45.0
    yaw_sign: int = 1
    pitch_sign: int = 1
    rotate_sign: int = 1
    rotate_rate: float = 40.0  # 度/秒
    brightness: int = 130
    trip_on: str | None = None  # この動きをすると脚の保護が働く
    neck_locked: bool = False  # 首が熱で休憩中
    camera_dead: bool = False
    leg_trip_in_gesture: bool = False  # 手を振っている最中に、体を支える脚が過負荷になる

    t: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    body: float = 0.0
    dist: float = 1.0
    motion: str | None = None
    said: list[str] = field(default_factory=list)
    moves: list[str] = field(default_factory=list)
    faces_shown: list[str] = field(default_factory=list)
    fresh_calls: list[int] = field(default_factory=list)
    pending_trips: list[str] = field(default_factory=list)
    stopped_speech: int = 0
    _speech_end: float = 0.0

    # ---- 時計 ----
    def clock(self) -> float:
        return self.t

    # ---- Palmimo の代わり ----
    def say(self, text):
        """話すのに 1 文字 0.1 秒かかる。前のセリフが終わってから話し始める（本物の Speaker と同じ順番待ち）。"""
        self.said.append(text)
        start = max(self.t, self._speech_end)
        self._speech_end = start + 0.1 * len(text)
        return Speech(self, self._speech_end)

    def stop_speech(self):
        self._speech_end = self.t
        self.stopped_speech += 1

    def set_expression(self, name):
        self.faces_shown.append(name)
        return "OK"

    def measure_fps(self, seconds=2.0):
        self.t += seconds
        return 0.0 if self.camera_dead else 15.0

    def look(self, p, y):
        if self.neck_locked:
            self.pitch = self.yaw = 0.0
            return False
        self.pitch, self.yaw = p.value, y.value
        return True

    def drain_overload_trips(self):
        trips, self.pending_trips = self.pending_trips, []
        return trips

    def drain_rail_trips(self):
        return []

    def run(self, seconds=None, steps=None):
        s = seconds or 0.0
        if self.motion is not None and self.motion == self.trip_on:
            channel = "arm" if self.motion in ("wave", "clap") and not self.leg_trip_in_gesture else "leg"
            self.pending_trips.append(SimpleNamespace(motion=self.motion, channel=channel))
            self._integrate(s / 2)  # 半分で止まる
            self.motion = None
            self.t += s
            return
        self._integrate(s)
        self.t += s

    def _integrate(self, s):
        if self.motion == "backward":
            self.dist += 0.5 * s
        elif self.motion == "forward":
            self.dist -= 0.5 * s
        elif self.motion == "rotate_right":
            self.body += self.rotate_sign * self.rotate_rate * s
        elif self.motion == "rotate_left":
            self.body -= self.rotate_sign * self.rotate_rate * s

    def stop(self):
        self.motion = None

    def __getattr__(self, name):  # backward / forward / rotate_* / wave / clap
        if name in {"backward", "forward", "rotate_right", "rotate_left", "wave", "clap", "nod"}:
            def start():
                self.motion = name
                self.moves.append(name)
            return start
        raise AttributeError(name)

    # ---- FrameFeed の代わり ----
    def fresh(self, *, after=None, skip=0, timeout=3.0):
        self.t += 0.05 * (1 + skip)
        self.fresh_calls.append(skip)
        if self.camera_dead:
            return None
        rng = np.random.default_rng(int(self.t * 1000))
        return np.clip(rng.normal(self.brightness, 25, (48, 64, 3)), 0, 255).astype(np.uint8)

    # ---- FaceFinder の代わり ----
    def find(self, frame, *, expressions=False):
        view_h = self.body + self.yaw_sign * self.yaw
        view_v = self.pitch_sign * self.pitch
        half = self.face_deg / 2 / self.dist
        faces = []
        for p in self.people:
            h, v = p.h / self.dist, p.v / self.dist
            x0 = 0.5 + (h - half - view_h) / self.hfov
            x1 = 0.5 + (h + half - view_h) / self.hfov
            y0 = 0.5 + (v - half * 1.2 - view_v) / self.vfov
            y1 = 0.5 + (v + half * 1.2 - view_v) / self.vfov
            if x0 < 0 or x1 > 1 or y0 < 0 or y1 > 1:
                continue  # 見切れた顔は見つからない
            blink = p.blink_fn(self) if p.blink_fn else (p.blink if self.t < p.blink_until else 0.0)
            faces.append(Face(x0, y0, x1, y1, p.smile if expressions else 0.0, blink if expressions else 0.0))
        return Group(sorted(faces, key=lambda f: f.cx))


def args(**over) -> argparse.Namespace:
    base = dict(min_people=1, max_back_steps=3, compose_timeout=25.0, smile_threshold=0.5, smile_timeout=2.0,
                shutter_window=0.3, max_retakes=1, barker_interval=0.0, rearm_seconds=45.0, stamp=False, keep_hours=0.0)
    base.update(over)
    return argparse.Namespace(**base)
