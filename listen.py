"""「歩いて写真撮って」を聞き取る（OPENAI_API_KEY があるときだけ）。

Palmimo はふだん歩かずに、首（カメラ）だけで構図を合わせる。お客さんが「歩いて撮って」と
言ったときだけ、その組は後ろに下がったり体ごと回ったりして合わせる。

聞くのは、人を待っている間と構図を合わせている間だけ（active）。マイクで数秒ずつ録り、
- Palmimo 自身が話している間に録った分は捨てる（自分の声を聞かない）
- 静かな分は送らない（声のありそうな分だけ）
声のありそうな分だけを OpenAI の文字起こしに送り、「歩」を含む言葉が聞こえたら覚えておく。
キーが無ければ何も録らないし、何も送らない。
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
import time
import wave

import numpy as np

logger = logging.getLogger("listen")

STT_MODEL = "gpt-4o-mini-transcribe"
CHUNK_SECONDS = 3.0  # 「歩いて写真撮って」がまるごと入る長さ
MIN_RMS = 300  # これより静かな録音は送らない（int16 の RMS。実機で未調整）
#: 「歩いて」「あるいて」「歩きながら」「歩いて撮って」など。文字起こしは漢字にもかなにもなる
WALK_RE = re.compile(r"歩|あるい|あるく|あるき")


def rms(wav: bytes) -> float:
    """WAV（16 bit）の音の大きさ。読めなければ 0。"""
    try:
        with wave.open(io.BytesIO(wav)) as w:
            if w.getsampwidth() != 2:
                return 0.0
            samples = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    except Exception:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0


class Listener:
    """マイクを聞いて「歩いて」を待つ。heard_walk() で 1 回だけ受け取る。

    busy: いま Palmimo が話しているか。said: これまでに話し始めたセリフの数（録っている間に
    話し始めたら、その録音は捨てる）。
    """

    def __init__(self, client, mic, *, model: str = STT_MODEL, chunk: float = CHUNK_SECONDS,
                 busy=lambda: False, said=lambda: 0, min_rms: float = MIN_RMS) -> None:
        self.client, self.mic, self.model, self.chunk = client, mic, model, chunk
        self.busy, self.said, self.min_rms = busy, said, min_rms
        self.active = threading.Event()  # 聞いてよいとき（待っている間・構図合わせの間）
        self._walk = threading.Event()
        self._stop = threading.Event()
        self.failures = 0
        self.sent = 0  # 文字起こしに送った回数（ログ・テスト用）
        self._thread: threading.Thread | None = None

    @classmethod
    def from_env(cls, **kw) -> "Listener | None":
        """OPENAI_API_KEY があれば、ReSpeaker のマイクで聞く Listener を作る。無ければ None。"""
        if not os.environ.get("OPENAI_API_KEY"):
            return None
        try:
            import openai
            from palmimo_sdk import Microphone, MicrophoneConfig

            client = openai.OpenAI(timeout=10, max_retries=0)
            mic = Microphone(MicrophoneConfig(device_name_hint="ReSpeaker"))
        except Exception as e:
            logger.warning("声を聞けません（%s）。歩かずに撮ります", e)
            return None
        return cls(client, mic, **kw)

    @property
    def enabled(self) -> bool:
        return self.failures < 3 and not self._stop.is_set()

    def start(self) -> "Listener":
        self._thread = threading.Thread(target=self._loop, daemon=True, name="listen")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self.active.clear()
        if self._thread is not None:
            self._thread.join(timeout=self.chunk + 6)
        try:
            self.mic.close()
        except Exception:
            pass

    def listen(self, on: bool) -> None:
        (self.active.set if on else self.active.clear)()

    def heard_walk(self) -> bool:
        """「歩いて」が聞こえていたら True（1 回だけ）。"""
        if self._walk.is_set():
            self._walk.clear()
            return True
        return False

    def forget(self) -> None:
        """前の組が言ったことは次の組に持ち越さない。"""
        self._walk.clear()

    def _loop(self) -> None:
        while self.enabled:
            if not self.active.wait(0.5):
                continue
            if self.busy():
                time.sleep(0.2)
                continue
            before = self.said()
            try:
                wav = self.mic.record(self.chunk)
            except Exception as e:  # マイクを他のアプリが使っている等
                wav = None
                logger.debug("録音できない: %s", e)
            if self._stop.is_set():
                return
            if wav is None:
                self._fail("マイクで録音できない")
                time.sleep(1.0)
                continue
            if not self.active.is_set() or self.busy() or self.said() != before:
                continue  # 自分の声が入っているかもしれない
            if rms(wav) < self.min_rms:
                continue  # 静か。送らない
            self.check(wav)

    def check(self, wav: bytes) -> bool:
        """1 回分の録音を文字起こしして、「歩いて」なら覚える。"""
        try:
            self.sent += 1
            text = self.client.audio.transcriptions.create(
                model=self.model, file=("speech.wav", wav, "audio/wav"), language="ja").text or ""
        except Exception as e:
            self._fail(repr(e))
            return False
        self.failures = 0
        if WALK_RE.search(text):
            logger.info("👂「%s」→ 歩いて撮る", text.strip())
            self._walk.set()
            return True
        logger.debug("👂「%s」", text.strip())
        return False

    def _fail(self, reason: str) -> None:
        self.failures += 1
        logger.warning("声を聞けませんでした（%s）", reason)
        if self.failures >= 3:
            logger.error("声の聞き取りが 3 回続けて失敗したので、ここからは聞きません（歩かずに撮ります）")
