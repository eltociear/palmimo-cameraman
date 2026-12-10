"""写真の良し悪しの採点と、保存。"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2

from vision import Group

DARK_LEVEL = 60  # 平均の明るさ（0〜255）がこれ未満なら暗い


def sharpness(frame) -> float:
    """ブレ・ピンぼけの少なさ。ラプラシアンの分散（大きいほどくっきり）。"""
    gray = cv2.cvtColor(_small(frame), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness(frame) -> float:
    return float(cv2.cvtColor(_small(frame), cv2.COLOR_BGR2GRAY).mean())


def score(group: Group, frame, expected: int) -> float:
    """集合写真としての点数。優先順は「全員写っている > 目をつぶっていない > 笑顔 > くっきり」。"""
    present = min(len(group), expected) if expected else len(group)
    missing = max(0, expected - len(group))
    smile = (group.min_smile + group.mean_smile) / 2 if group else 0.0
    crisp = min(1.0, sharpness(frame) / 300.0)
    return 10.0 * present - 10.0 * missing - 6.0 * group.closed_eyes + 3.0 * smile + 0.5 * crisp


def stamp(frame, text: str):
    """右下に小さく文字を入れる（記念写真らしく）。元の配列は変えない。"""
    out = frame.copy()
    h, w = out.shape[:2]
    scale = max(0.6, w / 1600)
    thick = max(1, round(scale * 2))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    org = (w - tw - round(24 * scale), h - base - round(20 * scale))
    cv2.putText(out, text, (org[0] + thick, org[1] + thick), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


THUMB_WIDTH = 480


def save(frame, photo_dir: Path) -> Path:
    """重ならない名前で、書き終わってから見えるように保存する（ギャラリーが書きかけを配らない）。

    一覧用の小さいサムネイルも ``thumbs/`` に作る。スマホで一覧を開くたびに
    何枚もの 5MP 写真を読み込ませないため。
    """
    photo_dir.mkdir(parents=True, exist_ok=True)
    base = time.strftime("%Y%m%d-%H%M%S")
    path = photo_dir / f"{base}.jpg"
    n = 2
    while path.exists():
        path = photo_dir / f"{base}-{n}.jpg"
        n += 1
    _write_jpeg(_small(frame, THUMB_WIDTH), thumb_path(path), 80)  # 先にサムネイル。一覧に出た時点で必ずある
    _write_jpeg(frame, path, 92)
    return path


def thumb_path(photo: Path) -> Path:
    return photo.parent / "thumbs" / photo.name


def purge(photo_dir: Path, keep_hours: float) -> int:
    """keep_hours より古い写真（とサムネイル）を消す。0 なら何もしない。消した枚数を返す。"""
    if keep_hours <= 0:
        return 0
    limit = time.time() - keep_hours * 3600
    removed = 0
    for p in photo_dir.glob("*.jpg"):
        try:
            if p.stat().st_mtime < limit:
                p.unlink()
                thumb_path(p).unlink(missing_ok=True)
                removed += 1
        except FileNotFoundError:
            pass
    return removed


def _write_jpeg(frame, path: Path, quality: int) -> None:
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG にできなかった")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data.tobytes())
    os.replace(tmp, path)


def _small(frame, width: int = 640):
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    return cv2.resize(frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


