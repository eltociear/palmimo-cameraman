"""いま Palmimo が何をしていて、何を見ているか。ギャラリーの「Palmimo の目」に出す。

カメラマン（メインスレッド）が書き、Web サーバー（別スレッド）が読む。
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path

import cv2

from vision import Group

logger = logging.getLogger("cameraman")

STATES = {
    "starting": ("起動中", "STARTING"),
    "waiting": ("お客さんを待っています", "WAITING"),
    "barking": ("呼び込み中", "CALLING OUT"),
    "surveying": ("見渡し中", "SURVEYING"),
    "composing": ("構図を合わせています", "COMPOSING"),
    "shooting": ("撮影中！", "SHOOTING"),
    "celebrating": ("撮れました！", "DONE"),
    "calibrating": ("キャリブレーション中", "CALIBRATING"),
    "checking": ("点検中", "CHECKING"),
    "checked": ("点検おわり（結果はログと /status.json）", "CHECKED"),
    "error": ("調子が悪いので立て直しています", "RECOVERING"),
}

GREEN, YELLOW, RED = (80, 200, 80), (0, 200, 255), (60, 60, 230)


class Monitor:
    def __init__(self, smile_threshold: float = 0.5) -> None:
        self._lock = threading.Lock()
        self.smile_threshold = smile_threshold
        self.state = "starting"
        self.detail = ""
        self.shots = 0
        self.last_shot: dict | None = None
        self.diagnostics: dict = {}
        self._frame = None
        self._group = Group([])
        self._seen_at = 0.0
        self._jpeg: bytes | None = None
        self._jpeg_at = -1.0

    def set_state(self, state: str, detail: str = "") -> None:
        with self._lock:
            self.state, self.detail = state, detail

    def observe(self, frame, group: Group) -> None:
        with self._lock:
            self._frame, self._group, self._seen_at = frame, group, time.monotonic()

    def shot(self, name: str, people: int, smile: float, closed_eyes: int) -> None:
        with self._lock:
            self.shots += 1
            self.last_shot = {"name": name, "people": people, "smile": round(smile, 2), "closed_eyes": closed_eyes}

    def snapshot(self) -> dict:
        with self._lock:
            label, _ = STATES.get(self.state, (self.state, self.state))
            return {
                "state": self.state,
                "label": label,
                "detail": self.detail,
                "people_in_view": len(self._group),
                "shots": self.shots,
                "last_shot": self.last_shot,
                "diagnostics": self.diagnostics,
            }

    def seen_at(self) -> float:
        with self._lock:
            return self._seen_at

    def live_jpeg(self, width: int = 640) -> bytes | None:
        """最後に見たフレームに顔の枠と状態を描いた JPEG。同じフレームなら作り直さない。"""
        with self._lock:
            if self._frame is None:
                return None
            if self._jpeg_at == self._seen_at:
                return self._jpeg
            frame, group, state, seen_at = self._frame, self._group, self.state, self._seen_at
        img = draw(frame, group, STATES.get(state, ("", state))[1], self.smile_threshold, width)
        ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        jpeg = data.tobytes() if ok else None
        with self._lock:
            self._jpeg, self._jpeg_at = jpeg, seen_at
        return jpeg


def draw(frame, group: Group, caption: str, smile_threshold: float, width: int = 640):
    """顔の枠: 緑 = 笑顔、黄 = まだ、赤 = 目をつぶっている。"""
    h, w = frame.shape[:2]
    scale = width / w
    img = cv2.resize(frame, (width, round(h * scale)), interpolation=cv2.INTER_AREA)
    ih, iw = img.shape[:2]
    for f in group.faces:
        color = RED if f.eyes_closed else GREEN if f.smile >= smile_threshold else YELLOW
        p0, p1 = (round(f.x0 * iw), round(f.y0 * ih)), (round(f.x1 * iw), round(f.y1 * ih))
        cv2.rectangle(img, p0, p1, color, 2)
        if f.smile or f.blink:
            label = "eyes closed" if f.eyes_closed else f"smile {f.smile:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            y = p1[1] + th + 6 if p1[1] + th + 6 < ih else p0[1] - 4  # 枠の下に。はみ出すなら上に
            cv2.rectangle(img, (p0[0], y - th - 4), (p0[0] + tw + 6, y + 3), color, -1)
            cv2.putText(img, label, (p0[0] + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (iw, 24), (0, 0, 0), -1)
    cv2.putText(img, f"{caption}  faces: {len(group)}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class DebugTrail:
    """判断のたびに「何を見て、どう決めたか」を注釈つきの小さな画像で残す（実機確認・不具合調べ用）。

    画像には英数字のラベルと顔の枠、理由（日本語）は一覧の JSON に書く。古いものから消して
    ``limit`` 枚までにする。ギャラリーの ``/debug`` で新しい順に見られる。
    """

    def __init__(self, directory: Path, limit: int = 300) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.limit = limit
        self._lock = threading.Lock()
        self._entries: list[dict] = []
        self._seq = 0
        for old in self.dir.glob("*.jpg"):  # 前回の記録は消す（今回の動きだけを見る）
            old.unlink(missing_ok=True)

    def add(self, label: str, frame, group: Group, note: str, smile_threshold: float = 0.5) -> str:
        label = re.sub(r"[^a-z0-9+-]", "", label.lower())[:24] or "x"
        img = draw(frame, group, label, smile_threshold, width=480)
        ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        with self._lock:
            self._seq += 1
            name = f"{self._seq:06d}-{label}.jpg"
            if ok:
                tmp = self.dir / (name + ".part")
                tmp.write_bytes(data.tobytes())
                os.replace(tmp, self.dir / name)
            self._entries.append({"name": name, "label": label, "note": note, "time": time.strftime("%H:%M:%S"),
                                  "faces": len(group)})
            while len(self._entries) > self.limit:
                gone = self._entries.pop(0)
                (self.dir / gone["name"]).unlink(missing_ok=True)
        logger.debug("記録 %s: %s", name, note)
        return name

    def entries(self) -> list[dict]:
        with self._lock:
            return list(reversed(self._entries))

    def read(self, name: str) -> bytes | None:
        with self._lock:
            if not any(e["name"] == name for e in self._entries):
                return None
        try:
            return (self.dir / name).read_bytes()
        except OSError:
            return None
