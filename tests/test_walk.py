"""ふだんは歩かずに首（カメラ）だけで合わせ、「歩いて撮って」と言われた組だけ歩く。"""

from __future__ import annotations

import io
import time
import wave
from types import SimpleNamespace

import numpy as np

import lines as L
from listen import Listener, rms
from tests.sim import Person, World
from tests.test_cameraman import make

LOCOMOTION = {"backward", "forward", "rotate_left", "rotate_right"}


class HeardListener:
    """「歩いて撮って」がもう聞こえている Listener の代わり。"""

    def __init__(self, heard: bool = True, enabled: bool = True):
        self.heard, self.enabled, self.on = heard, enabled, []

    def listen(self, on):
        self.on.append(on)

    def heard_walk(self):
        heard, self.heard = self.heard, False
        return heard

    def forget(self):
        self.heard = False


def test_by_default_a_wide_group_is_asked_to_step_back_instead_of_walking(tmp_path):
    w = World([Person(a) for a in (-40, -20, 0, 20, 40)])
    m = make(w, tmp_path, max_back_steps=3)
    assert m.compose()
    assert not LOCOMOTION & set(w.moves) and m.backs == 0
    assert L.PLEASE_STEP_BACK in w.said and L.STEP_BACK not in w.said
    assert L.WALK_HINT not in w.said  # 聞けない（キーが無い）なら「歩いてって言って」とは言わない


def test_by_default_the_body_never_turns_only_the_neck(tmp_path):
    w = World([Person(40), Person(46)])  # 首だけでは真ん中に来ない
    m = make(w, tmp_path)
    assert m.compose()
    assert not LOCOMOTION & set(w.moves) and w.body == 0
    w2 = World([Person(-50)])
    m2 = make(w2, tmp_path)
    m2.wait_for_people()
    assert not LOCOMOTION & set(w2.moves)


def test_asked_to_walk_the_group_is_framed_by_walking_then_the_next_group_is_not(tmp_path):
    w = World([Person(a) for a in (-40, -20, 0, 20, 40)])
    m = make(w, tmp_path, max_back_steps=3)
    m.listener = HeardListener()
    m.wait_until_gone = lambda: None
    m.session()
    assert L.WALK_OK in w.said and "backward" in w.moves
    assert w.moves.count("forward") == w.moves.count("backward")  # 撮ったら元の場所へ
    assert m.listener.on[:2] == [True, False]  # 待つ・構図の間だけ聞き、撮影中は聞かない
    assert not m.walking  # 次の組はまた首だけ

    w.moves.clear()
    m.session()
    assert not LOCOMOTION & set(w.moves)


def test_hint_that_you_can_ask_it_to_walk_once_per_group(tmp_path):
    w = World([Person(a) for a in (-60, -30, 0, 30, 60)])
    m = make(w, tmp_path)
    m.listener = HeardListener(heard=False)
    m.compose()
    assert w.said.count(L.WALK_HINT) == 1


def test_qr_guide_after_the_photos(tmp_path):
    w = World([Person(-3), Person(3)])
    m = make(w, tmp_path)
    m.wait_until_gone = lambda: None
    m.session()
    assert L.QR_GUIDE in w.said and w.said.index(L.QR_GUIDE) < w.said.index(L.NEXT)


# ---- 聞き取り（Listener） ----

def wav(amplitude: int, seconds: float = 0.5) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        t = np.arange(int(16000 * seconds))
        f.writeframes((amplitude * np.sin(t / 10)).astype(np.int16).tobytes())
    return buf.getvalue()


class FakeSTT:
    def __init__(self, *texts):
        self.texts, self.calls = list(texts), []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        text = self.texts.pop(0) if self.texts else ""
        if isinstance(text, Exception):
            raise text
        return SimpleNamespace(text=text)


class FakeMic:
    def __init__(self, *clips):
        self.clips = list(clips)

    def record(self, seconds):
        time.sleep(0.01)
        return self.clips.pop(0) if self.clips else wav(0)

    def close(self):
        pass


def test_rms_tells_voice_from_silence():
    assert rms(wav(0)) == 0 and rms(wav(3000)) > 1000 and rms(b"not a wav") == 0


def test_walk_words_are_heard_in_kanji_or_kana_and_other_words_are_not():
    for text, walk in (("歩いて写真撮って", True), ("あるいてとって", True), ("歩きながら撮って", True),
                       ("写真撮って", False), ("ピースしよう", False)):
        stt = FakeSTT(text)
        ear = Listener(stt, FakeMic())
        assert ear.check(wav(3000)) is walk and ear.heard_walk() is walk
    req = stt.calls[0]
    assert req["model"] == "gpt-4o-mini-transcribe" and req["language"] == "ja"
    assert req["file"][0].endswith(".wav")


def test_listener_skips_silence_its_own_voice_and_when_not_listening():
    stt = FakeSTT("歩いて撮って", "歩いて撮って")
    speaking = {"busy": False, "said": 0}
    mic = FakeMic(wav(0), wav(3000))
    ear = Listener(stt, mic, chunk=0.01, busy=lambda: speaking["busy"], said=lambda: speaking["said"])
    ear.start()
    try:
        time.sleep(0.2)
        assert stt.calls == []  # active でなければ録らない
        ear.listen(True)
        deadline = time.time() + 2
        while not ear._walk.is_set() and time.time() < deadline:
            time.sleep(0.02)
        assert len(stt.calls) == 1  # 静かな分は送らず、声の分だけ送った
        assert ear.heard_walk() and not ear.heard_walk()  # 1 回だけ受け取る

        # 録っている間に Palmimo が話し始めたら、その録音は捨てる
        orig = mic.record
        mic.record = lambda s: (speaking.__setitem__("said", speaking["said"] + 1), orig(s))[1]
        time.sleep(0.05)  # 今まさに録っている 1 回（静かな分）が終わってから、声を入れる
        mic.clips = [wav(3000)]
        time.sleep(0.3)
        assert len(stt.calls) == 1
    finally:
        ear.stop()


def test_listener_gives_up_after_three_failures_and_no_key_means_no_listening(monkeypatch):
    stt = FakeSTT(RuntimeError("401"), RuntimeError("401"), RuntimeError("401"))
    ear = Listener(stt, FakeMic())
    for _ in range(3):
        assert not ear.check(wav(3000))
    assert not ear.enabled
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert Listener.from_env() is None
