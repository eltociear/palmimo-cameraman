"""AI の演出（あってもなくても動く）。

ANTHROPIC_API_KEY があるときだけ、Claude がカメラの映像を見て
- 撮る前: 「撮りたいイメージ」（--style）に近づくポーズを 1 つ提案する
- 撮った後: 良かったところと、次に試すポーズを言う
キーが無い・ネットが無い・遅い（数秒で返ってこない）ときは、通信なしの講評（review_offline）を使う。
撮影の流れは AI を待って止まらない。
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass

import cv2

import lines as L

logger = logging.getLogger("director")

MODEL = "claude-opus-5-5"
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
    },
    "required": ["advice"],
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

MAX_CHARS = 40  # これより長い答えは読み上げが長すぎるので使わない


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


class Director:
    """Claude に演出を頼む。キーが無ければ enabled=False（何も送らない）。"""

    def __init__(self, style: str = "", *, client=None, timeout: float = TIMEOUT_S) -> None:
        self.style = style.strip()
        self.timeout = timeout
        self.client = client
        if self.client is None and os.environ.get("ANTHROPIC_API_KEY"):
            try:
                import anthropic

                self.client = anthropic.Anthropic(timeout=timeout, max_retries=0)
            except Exception as e:  # SDK が入っていない等。AI なしで続ける
                logger.warning("AI の演出を使えません（%s）。AI なしで撮ります", e)
        self.failures = 0

    @property
    def enabled(self) -> bool:
        return self.client is not None and self.failures < 3

    def _ask(self, prompt: str, frame, schema: dict) -> dict | None:
        """画像 1 枚と質問を送り、JSON で受け取る。timeout 秒で返らなければ None（呼んだ側は待たない）。"""
        if not self.enabled:
            return None
        import base64

        data = base64.standard_b64encode(to_jpeg(frame)).decode("ascii")
        box: dict = {}

        def call() -> None:
            try:
                response = self.client.beta.messages.create(
                    model=MODEL,
                    max_tokens=2000,
                    system=SYSTEM,
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                    output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                    messages=[{"role": "user", "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                        {"type": "text", "text": prompt},
                    ]}],
                )
                if response.stop_reason == "refusal":
                    box["error"] = "refusal"
                    return
                text = next((b.text for b in response.content if b.type == "text"), "")
                box["result"] = json.loads(text)
            except Exception as e:  # ネットワーク・キー・レート制限など。どれでも AI なしで続ける
                box["error"] = repr(e)

        t = threading.Thread(target=call, daemon=True, name="director")
        t.start()
        t.join(self.timeout)
        if "result" in box:
            self.failures = 0
            return box["result"]
        self.failures += 1
        reason = box.get("error", f"{self.timeout:.0f} 秒で返ってこない")
        logger.warning("AI の演出を使わずに続けます（%s）", reason)
        if self.failures >= 3:
            logger.error("AI の演出が 3 回続けて失敗したので、ここからは AI なしで撮ります。ANTHROPIC_API_KEY とネットを確かめてね")
        return None

    def pose(self, frame, people: int) -> str | None:
        """撮る直前に頼むポーズ（1 文）。使えなければ None。"""
        style = self.style or "みんなが楽しそうな、自然な記念写真"
        got = self._ask(f"撮りたい写真のイメージ: {style}\n写っている人数: {people} 人\n"
                        "このイメージに近づけるために、撮る直前にみんなへ頼むポーズを 1 つ決めてください。",
                        frame, POSE_SCHEMA)
        return _short(got.get("advice")) if got else None

    def review(self, frame, people: int) -> Review | None:
        """撮った写真の講評。使えなければ None。"""
        style = self.style or "みんなが楽しそうな、自然な記念写真"
        got = self._ask(f"撮りたい写真のイメージ: {style}\n写っている人数: {people} 人\n"
                        "いま撮った写真です。良かったところと、次の 1 枚で試すポーズを教えてください。",
                        frame, REVIEW_SCHEMA)
        if not got:
            return None
        good = _short(got.get("good_point"))
        return Review(good, _short(got.get("next_pose"))) if good else None
