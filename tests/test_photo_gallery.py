from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request

import numpy as np
import pytest

import photo
from gallery import serve
from vision import Face, Group


def noisy(level=130, spread=40, shape=(480, 640, 3)):
    rng = np.random.default_rng(0)
    return np.clip(rng.normal(level, spread, shape), 0, 255).astype(np.uint8)


def test_score_prefers_everyone_then_open_eyes_then_smiles():
    frame = noisy()
    two_smiling = Group([Face(0, 0, .1, .1, smile=.9), Face(.5, 0, .6, .1, smile=.9)])
    one_missing = Group([Face(0, 0, .1, .1, smile=1.0)])
    blinking = Group([Face(0, 0, .1, .1, smile=1.0), Face(.5, 0, .6, .1, smile=1.0, blink=.9)])
    serious = Group([Face(0, 0, .1, .1, smile=.1), Face(.5, 0, .6, .1, smile=.1)])
    s = {k: photo.score(g, frame, 2) for k, g in
         dict(two_smiling=two_smiling, one_missing=one_missing, blinking=blinking, serious=serious).items()}
    assert s["two_smiling"] > s["serious"] > s["blinking"]
    assert s["serious"] > s["one_missing"]


def test_sharpness_and_brightness():
    sharp = noisy()
    blurred = __import__("cv2").GaussianBlur(sharp, (21, 21), 0)
    assert photo.sharpness(sharp) > photo.sharpness(blurred)
    assert photo.brightness(noisy(level=30, spread=5)) < photo.DARK_LEVEL < photo.brightness(noisy())


def test_save_never_overwrites(tmp_path):
    a = photo.save(noisy(), tmp_path)
    b = photo.save(noisy(), tmp_path)
    assert a != b and a.exists() and b.exists()
    assert not list(tmp_path.glob("*.part"))


def test_stamp_keeps_original():
    frame = noisy()
    before = frame.copy()
    out = photo.stamp(frame, "Palmimo  2026.12.10")
    assert (frame == before).all() and not (out == before).all()


@pytest.fixture
def server(tmp_path):
    (tmp_path / "photos").mkdir()
    photo.save(noisy(), tmp_path / "photos")
    (tmp_path / "secret.txt").write_text("nope")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = serve(tmp_path / "photos", port, f"http://127.0.0.1:{port}/")
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def test_gallery_serves_page_list_qr_and_photo(server):
    status, ctype, body = get(server + "/")
    assert status == 200 and "html" in ctype and "qr.svg" in body.decode()
    names = json.loads(get(server + "/photos.json")[2])
    assert len(names) == 1
    status, ctype, body = get(server + "/" + names[0])
    assert ctype == "image/jpeg" and body[:2] == b"\xff\xd8"
    status, ctype, body = get(server + "/qr.svg")
    assert ctype == "image/svg+xml" and b"xmlns" in body


@pytest.mark.parametrize("path", ["/../secret.txt", "/..%2fsecret.txt", "/x/", "/secret.txt", "/sub/a.jpg"])
def test_gallery_refuses_everything_else(server, path):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server + path)
    assert e.value.code == 404
