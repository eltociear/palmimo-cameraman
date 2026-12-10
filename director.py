"""AI の演出（あってもなくても動く）。

OPENAI_API_KEY があるときだけ、OpenAI のモデルがカメラの映像を見て
- 撮る前: 「撮りたいイメージ」（--style）に近づくポーズを 1 つ提案する
- 撮った後: 良かったところと、次に試すポーズを言う
キーが無い・ネットが無い・遅い（数秒で返ってこない）ときは、通信なしの講評（review_offline）を使う。
撮影の流れは AI を待って止まらない。
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass

import cv2

import lines as L

logger = logging.getLogger("director")

MODEL = "gpt-5.4-mini"  # 画像が読めて速いもの。--model で変えられる
TIMEOUT_S = 10.0  # これ以上かかったら AI の答えは使わない（人を待たせない）
MAX_IMAGE_W = 768  # 送る画像の幅（顔と構図が分かれば十分。通信量と待ち時間を減らす）

SYSTEM = """あなたは「カメラマンPalmimo」。六本足の小さなロボットで、集まった人の記念写真を撮るカメラマンです。
話す言葉はそのまま音声で読み上げます。

話し方:
- かわいく、明るい、やさしいタメ口。1 文で 30 文字以内。記号・絵文字・英字は使わない。
- 容姿・体型・年齢・性別には触れない。ほめるのは表情・ポーズ・並び方・雰囲気だけ。
- 指示は具体的な動作 1 つだけ（例: みんなで手でハートを作ってみて）。危ない動き（ジャンプ、走る、高い所に乗る）は頼まない。
- 写っていないもの・分からないことは言わない。"""

POSE_SCHEMA = {
    "type": "object",
    "properties": {
        "advice": {"type": "string", "description": "撮る直前にみんなへ頼むポーズ 1 つ（30 文字以内）"},
        "smile": {"type": "boolean", "description": "このポーズは笑顔で撮るものか（クール・変顔・びっくり顔などなら false）"},
    },
    "required": ["advice", "smile"],
    "additionalProperties": False,
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "good_point": {"type": "string", "description": "この写真の良かったところ 1 文（30 文字以内）"},
        "next_pose": {"type": "string", "description": "次の 1 枚で試すポーズの頼み方 1 文（30 文字以内）"},
    },
    "required": ["good_point", "next_pose"],
    "additionalProperties": False,
}

DEFAULT_STYLE = "みんなが楽しそうな、自然な記念写真"
MAX_CHARS = 40  # これより長い答えは読み上げが長すぎるので使わない


@dataclass
class Pose:
    advice: str
    smile: bool = True  # 笑顔がそろうのを待つか（クールなポーズや変顔なら待たない）


def _parse_pose(got: dict) -> "Pose | None":
    advice = _short(got.get("advice"))
    return Pose(advice, got.get("smile") is not False) if advice else None


@dataclass
class Review:
    good_point: str
    next_pose: str | None = None


def review_offline(n: int, smile: float, closed_eyes: int, brightness: float, centered: float,
                   used: set[str] | frozenset[str] = frozenset()) -> Review:
    """通信なしの講評。写真の数値（笑顔・目つぶり・明るさ・まん中からのずれ）から、本当のことを 1 つ選ぶ。

    同じ組に同じことを言わないよう、used（もう言った講評）は避ける。
    """
    true = [line for ok, line in (
        (smile >= 0.8, L.REVIEW_SMILE_BIG),
        (closed_eyes == 0 and n > 1, L.REVIEW_EYES_ALL),
        (abs(centered) < 0.05, L.REVIEW_CENTERED),
        (brightness >= 110, L.REVIEW_BRIGHT),
    ) if ok]
    fresh = [line for line in true + L.REVIEW_ANY if line not in used]
    return Review(fresh[0] if fresh else L.REVIEW_ANY[0])


def _short(text: object) -> str | None:
    text = str(text or "").strip()
    return text if 0 < len(text) <= MAX_CHARS else None


def to_jpeg(frame, max_width: int = MAX_IMAGE_W) -> bytes:
    h, w = frame.shape[:2]
    if w > max_width:
        frame = cv2.resize(frame, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError("JPEG にできなかった")
    return buf.tobytes()


def _reasons(model: str) -> bool:
    """考える（reasoning）モデルか。そうでないモデルに reasoning_effort を送ると断られる。"""
    return bool(re.match(r"(gpt-5|o[1-9])", model)) and "chat" not in model


class Director:
    """OpenAI に演出を頼む。キーが無ければ enabled=False（何も送らない）。"""

    def __init__(self, style: str = "", *, model: str = MODEL, client=None, timeout: float = TIMEOUT_S) -> None:
        self.style = style.strip()
        self.model = model.strip() or MODEL
        self.timeout = timeout
        self.client = client
        if self.client is None and os.environ.get("OPENAI_API_KEY"):
            try:
                import openai

                self.client = openai.OpenAI(timeout=timeout, max_retries=0)
            except Exception as e:  # SDK が入っていない等。AI なしで続ける
                logger.warning("AI の演出を使えません（%s）。AI なしで撮ります", e)
        self.failures = 0

    @property
    def enabled(self) -> bool:
        return self.client is not None and self.failures < 3

    def _start(self, prompt: str, frame, schema_name: str, schema: dict, parse) -> "Job | None":
        """画像 1 枚と質問を送り始める（待たない）。答えは Job.wait / Job.take で受け取る。"""
        if not self.enabled:
            return None
        import base64

        data = base64.standard_b64encode(to_jpeg(frame)).decode("ascii")
        job = Job(self, parse)

        extra = {"reasoning_effort": "low"} if _reasons(self.model) else {}

        def call() -> None:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    max_completion_tokens=2000,
                    response_format={"type": "json_schema",
                                     "json_schema": {"name": schema_name, "strict": True, "schema": schema}},
                    messages=[
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
                            {"type": "text", "text": prompt},
                        ]},
                    ],
                    **extra,
                )
                message = response.choices[0].message
                if message.refusal:
                    job.error = "refusal"
                else:
                    job.answer = json.loads(message.content or "")
            except Exception as e:  # ネットワーク・キー・レート制限など。どれでも AI なしで続ける
                job.error = repr(e)
            finally:
                job.finished.set()

        threading.Thread(target=call, daemon=True, name="director").start()
        return job

    def _settle(self, ok: bool, reason: str = "") -> None:
        if ok:
            self.failures = 0
            return
        self.failures += 1
        logger.warning("AI の演出を使わずに続けます（%s）", reason)
        if self.failures >= 3:
            logger.error("AI の演出が 3 回続けて失敗したので、ここからは AI なしで撮ります。OPENAI_API_KEY とネットを確かめてね")

    @staticmethod
    def _prompt(people: int, ask: str, style: str) -> str:
        return f"撮りたい写真のイメージ: {style or DEFAULT_STYLE}\n写っている人数: {people} 人\n{ask}"

    def start_pose(self, frame, people: int) -> "Job | None":
        """撮る直前に頼むポーズ（1 文）を考え始める。"""
        return self._start(self._prompt(people, "このイメージに近づけるために、撮る直前にみんなへ頼むポーズを 1 つ決めてください。",
                                        self.style), frame, "pose", POSE_SCHEMA, _parse_pose)

    def start_review(self, frame, people: int) -> "Job | None":
        """撮った写真の講評を考え始める。"""
        def parse(got):
            good = _short(got.get("good_point"))
            return Review(good, _short(got.get("next_pose"))) if good else None

        return self._start(self._prompt(people, "いま撮った写真です。良かったところと、次の 1 枚で試すポーズを教えてください。",
                                        self.style), frame, "review", REVIEW_SCHEMA, parse)

    def pose(self, frame, people: int) -> str | None:
        job = self.start_pose(frame, people)
        return job.wait() if job else None

    def review(self, frame, people: int) -> Review | None:
        job = self.start_review(frame, people)
        return job.wait() if job else None


class Job:
    """AI への 1 回の問い合わせ。ロボットを止めずに待てるよう、done() で様子を見て take() で受け取る。"""

    def __init__(self, director: Director, parse) -> None:
        self.director, self.parse = director, parse
        self.started = time.monotonic()
        self.finished = threading.Event()
        self.answer: dict | None = None
        self.error: str | None = None
        self._taken = False

    def done(self) -> bool:
        return self.finished.is_set() or time.monotonic() - self.started >= self.director.timeout

    def take(self):
        """答え（使えなければ None）。まだ考え中なら打ち切る。1 回だけ数える。"""
        if self._taken:
            return None
        self._taken = True
        if self.answer is not None:
            value = self.parse(self.answer)
            self.director._settle(True)
            return value
        self.director._settle(False, self.error or f"{self.director.timeout:.0f} 秒で返ってこない")
        return None

    def wait(self):
        self.finished.wait(max(0.0, self.director.timeout - (time.monotonic() - self.started)))
        return self.take()
