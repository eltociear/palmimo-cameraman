"""顔と表情の検出。

1. OpenCV の YuNet で顔を探す（小さい顔・大人数に強い）
2. 見つけた顔ごとに切り出して、MediaPipe FaceLandmarker の blendshapes で
   笑顔度と目つぶり度を測る

座標はすべてフレームに対する 0〜1 の正規化値で返す。ロボットの動きを決める側は
ピクセル数を気にしなくていい。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2

MODELS = Path(__file__).parent / "models"
logger = logging.getLogger("cameraman")
YUNET_PATH = MODELS / "face_detection_yunet_2023mar.onnx"
LANDMARKER_PATH = MODELS / "face_landmarker.task"

BLINK_CLOSED = 0.5  # eyeBlink がこれを超えたら「目を閉じている」


@dataclass(frozen=True)
class Face:
    x0: float
    y0: float
    x1: float
    y1: float
    smile: float = 0.0  # 0〜1。mouthSmileLeft/Right の平均。測っていなければ 0
    blink: float = 0.0  # 0〜1。eyeBlinkLeft/Right の大きい方。測っていなければ 0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def eyes_closed(self) -> bool:
        return self.blink > BLINK_CLOSED


@dataclass(frozen=True)
class Group:
    faces: list[Face]  # 画像の左（ロボットから見て左）から順

    def __len__(self) -> int:
        return len(self.faces)

    @property
    def box(self) -> tuple[float, float, float, float]:
        """全員の顔を囲む箱 (x0, y0, x1, y1)。"""
        return (
            min(f.x0 for f in self.faces),
            min(f.y0 for f in self.faces),
            max(f.x1 for f in self.faces),
            max(f.y1 for f in self.faces),
        )

    @property
    def min_smile(self) -> float:
        return min((f.smile for f in self.faces), default=0.0)

    @property
    def mean_smile(self) -> float:
        return sum(f.smile for f in self.faces) / len(self.faces) if self.faces else 0.0

    @property
    def closed_eyes(self) -> int:
        return sum(f.eyes_closed for f in self.faces)

    def largest(self) -> Face | None:
        return max(self.faces, key=lambda f: f.width, default=None)


class FaceFinder:
    def __init__(self, *, proc_width: int = 1296, score_threshold: float = 0.6) -> None:
        import mediapipe as mp  # 重いので使うときだけ読む（テストはこのクラスを使わない）
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        self._proc_width = proc_width
        self._yunet = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), score_threshold, 0.3, 5000)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=3,  # 切り出しにとなりの人が入ることがある。真ん中の顔を選ぶ
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            output_face_blendshapes=True,
        )
        # 表情モデルは Linux（aarch64）では libEGL / libGLESv2 を読み込む。入っていない機械では
        # 読み込めないので、そのときは顔検出だけで動く（笑顔は待たず、目つぶりでは撮り直さない）
        self._landmarker = None
        self.expression_error: str | None = None
        try:
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        except (OSError, RuntimeError) as e:
            self.expression_error = str(e)
            logger.error("笑顔・目つぶりのモデルを読み込めませんでした（%s）。顔検出だけで撮ります。"
                         "直すには Palmimo で: sudo apt install -y libegl1 libgles2", e)

    @property
    def expressions_available(self) -> bool:
        return self._landmarker is not None

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()

    def find(self, frame, *, expressions: bool = False) -> Group:
        """顔を探す。``expressions=True`` なら笑顔度と目つぶり度も測る（顔ごとに少し重い）。"""
        h, w = frame.shape[:2]
        scale = min(1.0, self._proc_width / w)
        small = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
        sh, sw = small.shape[:2]
        self._yunet.setInputSize((sw, sh))
        _, dets = self._yunet.detect(small)

        faces: list[Face] = []
        for d in [] if dets is None else dets:
            x, y, bw, bh = (float(v) for v in d[:4])
            x0, y0, x1, y1 = max(0.0, x / sw), max(0.0, y / sh), min(1.0, (x + bw) / sw), min(1.0, (y + bh) / sh)
            smile, blink = (self._expression(frame, x0, y0, x1, y1) if expressions and self._landmarker is not None
                            else (0.0, 0.0))
            faces.append(Face(x0, y0, x1, y1, smile, blink))
        return Group(sorted(faces, key=lambda f: f.cx))

    def _expression(self, frame, x0: float, y0: float, x1: float, y1: float) -> tuple[float, float]:
        """顔のまわりを広めに切り出して、(笑顔度, 目つぶり度) を測る。"""
        h, w = frame.shape[:2]
        mx, my = (x1 - x0) * 0.4, (y1 - y0) * 0.4
        cx0, cy0 = int(max(0.0, x0 - mx) * w), int(max(0.0, y0 - my) * h)
        cx1, cy1 = int(min(1.0, x1 + mx) * w), int(min(1.0, y1 + my) * h)
        crop = frame[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            return 0.0, 0.0
        if crop.shape[1] < 256:  # 小さすぎる顔は拡大してから
            k = 256 / crop.shape[1]
            crop = cv2.resize(crop, (256, round(crop.shape[0] * k)), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not result.face_blendshapes:
            return 0.0, 0.0
        # 切り出しの中の、検出した顔の位置（＝真ん中あたり）にいちばん近い顔
        tx = ((x0 + x1) / 2 * w - cx0) / max(1, cx1 - cx0)
        ty = ((y0 + y1) / 2 * h - cy0) / max(1, cy1 - cy0)

        def off(i: int) -> float:
            pts = result.face_landmarks[i]
            mx = sum(q.x for q in pts) / len(pts)
            my = sum(q.y for q in pts) / len(pts)
            return (mx - tx) ** 2 + (my - ty) ** 2

        best = min(range(len(result.face_blendshapes)), key=off) if result.face_landmarks else 0
        s = {c.category_name: c.score for c in result.face_blendshapes[best]}
        smile = (s.get("mouthSmileLeft", 0.0) + s.get("mouthSmileRight", 0.0)) / 2
        blink = max(s.get("eyeBlinkLeft", 0.0), s.get("eyeBlinkRight", 0.0))
        return smile, blink
