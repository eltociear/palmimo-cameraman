"""ロボットと同じ環境（aarch64 Linux, Python 3.13, uv.lock どおり）で、ハードなしで動くところを全部通す。

CI の arm64 ランナーで実行する（Pi 5 と同じ CPU の種類・OS）。手元でも `uv run python scripts/smoke_robot_env.py`。
"""

from __future__ import annotations

import importlib.metadata as md
import platform
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def step(name: str) -> None:
    print(f"--- {name}", flush=True)


print("platform:", platform.machine(), platform.system(), sys.version.split()[0])

step("依存の版")
for dist in ("palmimo-sdk", "piper-plus", "onnxruntime", "mediapipe", "opencv-python", "opencv-contrib-python", "numpy", "anthropic"):
    try:
        print(f"  {dist} {md.version(dist)}")
    except md.PackageNotFoundError:
        print(f"  {dist} (なし)")
assert md.version("piper-plus").startswith("1."), "piper-plus 2.x では SDK 0.1.5 の音声が動かない"

step("OpenCV（opencv-python と mediapipe の opencv-contrib-python が同じ cv2 に入る）")
import cv2  # noqa: E402

print("  cv2", cv2.__version__, cv2.__file__)
assert hasattr(cv2, "FaceDetectorYN"), "YuNet が使えない"

step("顔検出と表情（本物のモデル）")
from vision import FaceFinder  # noqa: E402

finder = FaceFinder()
print("  表情モデル:", "使える" if finder.expressions_available else f"使えない（{finder.expression_error}）")
if "--require-expressions" in sys.argv:
    assert finder.expressions_available, "表情モデルを読み込めない"
frame = np.full((1944, 2592, 3), 128, np.uint8)
t = time.monotonic()
g = finder.find(frame, expressions=True)
print(f"  顔なしの 5MP フレーム: {len(g)} 人, {1000 * (time.monotonic() - t):.0f} ms")
# 表情モデルが実際に推論できるか（顔らしい図形を描いて、落ちずに値が返るか）
img = np.full((972, 1296, 3), 200, np.uint8)
cv2.ellipse(img, (648, 486), (120, 160), 0, 0, 360, (150, 180, 220), -1)
for x in (600, 696):
    cv2.circle(img, (x, 440), 12, (40, 40, 40), -1)
cv2.ellipse(img, (648, 560), (50, 20), 0, 0, 180, (60, 60, 160), 6)
if finder.expressions_available:
    print("  表情:", finder._expression(img, 0.4, 0.3, 0.6, 0.7))
print("  find(expressions=True):", finder.find(img, expressions=True))
finder.close()

step("ロボットの部品を組み立てる（つながない）")
import main  # noqa: E402

for res in ("full", "half"):
    robot = main.build_robot(main.parse_args(["--resolution", res]))
    print(f"  {res}: {type(robot).__name__}, camera {robot.camera.config}")

step("日本語の声（SDK の PiperEngine、声のモデルをダウンロード）")
import os  # noqa: E402

import lines as L  # noqa: E402

# 実機と同じ状況: キャッシュは空、GitHub から NLTK のデータは取れない（同梱のものだけで通ること）
os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp()
main.use_bundled_nltk_data()
from palmimo_sdk.io.tts import piper as sdk_piper  # noqa: E402

_real_download = sdk_piper.download_atomic


def _no_nltk_download(url, *a, **k):
    if "nltk_data" in url:
        raise OSError(f"NLTK のダウンロードは禁止（同梱のデータを使うはず）: {url}")
    return _real_download(url, *a, **k)


sdk_piper.download_atomic = _no_nltk_download
PiperEngine = sdk_piper.PiperEngine

with tempfile.TemporaryDirectory() as d:
    t = time.monotonic()
    engine = PiperEngine()  # SDK の既定（Speaker と同じ）: 共有キャッシュに声のモデルを取る
    engine.preflight("ja")
    voice = engine.load_voice("ja")
    print(f"  声のモデル: {time.monotonic() - t:.1f} s")
    for text in (L.GATHER, L.CHEESE, L.done(3, True), L.LEGS_TIRED):
        path = Path(d) / "x.wav"
        t = time.monotonic()
        with wave.open(str(path), "wb") as w:
            voice.synthesize(text, w)
        with wave.open(str(path)) as r:
            a = np.frombuffer(r.readframes(r.getnframes()), np.int16).astype(float)
            secs = r.getnframes() / r.getframerate()
        rms = float(np.sqrt((a ** 2).mean())) if a.size else 0.0
        print(f"  {text} -> {secs:.2f} s の音声, 合成 {time.monotonic() - t:.2f} s, rms {rms:.0f}")
        assert secs > 0.5 and rms > 500, "音声が空か無音"

step("Speaker.open()（robot.connect() の中で声を準備するところ。NLTK は同梱のものだけ）")
from palmimo_sdk import Speaker, SpeakerConfig  # noqa: E402

speaker = Speaker(SpeakerConfig(lang="ja", device_name_hint="ReSpeaker"))
speaker.open()
speaker.close()
print("  OK")

step("Portal と同じ引数で起動の手前まで")
import tomllib  # noqa: E402
import re  # noqa: E402

m = tomllib.loads(Path("palmimo.toml").read_text())
vals = {k: p["default"] for k, p in m["params"].items()}
argv = []
for item in m["command"][2:]:
    name = item[1:-1] if item.startswith("{") and item.endswith("}") else None
    if name in m["params"] and m["params"][name]["type"] == "bool":
        if vals[name]:
            argv.append(m["params"][name]["flag"])
        continue
    argv.append(re.sub(r"\{(\w+)\}", lambda x: "palmimo" if x[1] == "host" else str(vals[x[1]]), item))
print("  ", main.parse_args(argv))

print("ALL OK")
