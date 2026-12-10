"""実機ごとに違う値（カメラの画角、首と体を回したときに視野がどちらへ動くか）。

`--mode calibrate` で測って `calibration.json` に保存し、通常モードはそれを読む。
測っていなければ下の既定値（推測）で動く。
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger("cameraman")


@dataclass
class Calibration:
    hfov: float = 65.0  # 横の画角（度）
    vfov: float = 50.0  # 縦の画角（度）
    yaw_sign: int = 1  # yaw を + にしたとき視野が右へ動くなら +1、左なら -1
    pitch_sign: int = 1  # pitch を + にしたとき視野が下へ動くなら +1、上なら -1
    rotate_sign: int = 1  # rotate_right で視野が右へ動くなら +1、左なら -1
    rotate_deg_per_s: float = 30.0  # その場回転の速さ（度/秒）
    measured: bool = False

    @classmethod
    def load(cls, path: Path) -> Calibration:
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            logger.info("キャリブレーション未実施。推測値で動きます（--mode calibrate で測れます）")
            return cls()
        except (OSError, ValueError) as e:
            logger.warning("キャリブレーションを読めなかったので推測値で動きます: %s", e)
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        cal = cls(**known)
        logger.info("キャリブレーション: %s", cal)
        return cal

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2))
        tmp.replace(path)


def fov_from_shift(turn_deg: float, shift: float) -> float:
    """首を turn_deg 度振ったら、顔がフレーム幅の shift だけ動いた → 画角（度）。"""
    return abs(turn_deg) / abs(shift)


def sign_from_shift(turn_deg: float, shift: float) -> int:
    """視野が + 方向（右・下）へ動くと、写っている顔は逆（左・上）へ動く。"""
    return 1 if (-shift / turn_deg) > 0 else -1
