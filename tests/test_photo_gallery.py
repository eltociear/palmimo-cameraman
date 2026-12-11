from __future__ import annotations

import json
import time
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


def test_save_makes_a_thumbnail_and_purge_removes_old(tmp_path):
    import os
    import time

    p = photo.save(noisy(), tmp_path)
    thumb = photo.thumb_path(p)
    assert thumb.exists() and thumb.stat().st_size < p.stat().st_size
    assert photo.purge(tmp_path, 0) == 0  # 0 は消さない
    old = time.time() - 3 * 3600
    os.utime(p, (old, old))
    keep = photo.save(noisy(), tmp_path)
    assert photo.purge(tmp_path, 2) == 1
    assert not p.exists() and not thumb.exists() and keep.exists()


def test_monitor_draws_boxes_and_reports():
    from status import Monitor

    m = Monitor(0.5)
    assert m.live_jpeg() is None
    m.set_state("composing", "3 人")
    m.observe(noisy(), Group([Face(.1, .1, .3, .4, smile=.9), Face(.5, .1, .7, .4, blink=.9)]))
    jpeg = m.live_jpeg()
    assert jpeg[:2] == b"\xff\xd8" and m.live_jpeg() is jpeg  # 同じフレームは作り直さない
    snap = m.snapshot()
    assert snap["label"] == "構図を合わせています" and snap["people_in_view"] == 2


@pytest.fixture
def server(tmp_path):
    from status import Monitor

    (tmp_path / "photos").mkdir()
    photo.save(noisy(), tmp_path / "photos")
    (tmp_path / "secret.txt").write_text("nope")
    monitor = Monitor()
    monitor.set_state("waiting")
    monitor.observe(noisy(), Group([Face(.1, .1, .3, .4, smile=.9)]))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = serve(tmp_path / "photos", port, f"http://127.0.0.1:{port}/", monitor)
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()


def test_gallery_serves_thumbnails_status_and_live_view(server):
    name = json.loads(get(server + "/photos.json")[2])[0]
    status, ctype, body = get(server + "/thumbs/" + name)
    assert ctype == "image/jpeg" and body[:2] == b"\xff\xd8"
    s = json.loads(get(server + "/status.json")[2])
    assert s["state"] == "waiting" and s["people_in_view"] == 1
    with urllib.request.urlopen(server + "/live.mjpg", timeout=5) as r:
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        head = r.read(200)
        assert head.startswith(b"--frame\r\nContent-Type: image/jpeg")
        length = int(head.split(b"Content-Length: ")[1].split(b"\r\n")[0])
        body_start = head.index(b"\r\n\r\n") + 4
        rest = r.read(body_start + length + 9 - len(head))  # 1 枚ぶん + 区切り
        # 映像が止まっていても（次のフレームが来なくても）、1 枚目のすぐ後に区切りが届く
        assert (head + rest)[body_start + length:].startswith(b"\r\n--frame")


def test_gallery_stops_even_while_someone_watches_live(tmp_path):
    import threading

    from status import Monitor

    monitor = Monitor()
    monitor.observe(noisy(), Group([]))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = serve(tmp_path, port, "http://x/", monitor)
    r = urllib.request.urlopen(f"http://127.0.0.1:{port}/live.mjpg", timeout=5)
    r.read(10)
    done = threading.Event()
    threading.Thread(target=lambda: (srv.shutdown(), done.set()), daemon=True).start()
    assert done.wait(5)
    r.close()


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


@pytest.mark.parametrize("path", ["/../secret.txt", "/..%2fsecret.txt", "/x/", "/secret.txt", "/sub/a.jpg",
                                  "/thumbs/", "/thumbs/../secret.txt", "/a.jpg", "/thumbs/x.jpg.part"])
def test_gallery_refuses_everything_else(server, path):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server + path)
    assert e.value.code == 404


def test_names_keep_order_even_when_the_clock_is_wrong(tmp_path, monkeypatch):
    import time as _time

    a = photo.save(noisy(), tmp_path)
    real = _time.localtime
    monkeypatch.setattr(photo.time, "localtime", lambda *x: real(0))  # 1970 年に戻った
    b = photo.save(noisy(), tmp_path)
    assert b.name.startswith("0002-photo") and photo.date_label() == "Palmimo"
    assert sorted(tmp_path.glob("*.jpg"), key=photo.sort_key, reverse=True)[0] == b
    assert a.name.startswith("0001-")


def test_full_disk_skips_saving(tmp_path, monkeypatch):
    from cameraman import Cameraman
    from tests.sim import Person, World, args

    w = World([Person(0)])
    m = Cameraman(w, w, w, tmp_path, args(), clock=w.clock)
    m.compose()
    monkeypatch.setattr(photo, "free_mb", lambda d: 10.0)
    assert m.shoot() is None
    assert not list(tmp_path.glob("*.jpg")) and any("いっぱい" in s for s in w.said)


def test_qr_text_is_printable():
    from gallery import qr_text

    text = qr_text("http://192.168.0.42:8080/")
    assert text.count("\n") > 10 and "█" in text


def test_head_is_refused(server):
    req = urllib.request.Request(server + "/photos.json", method="HEAD")
    try:
        urllib.request.urlopen(req, timeout=5)
        raise AssertionError("HEAD が通った")
    except urllib.error.HTTPError as e:
        assert e.code == 405


def test_qr_and_url_follow_the_address_the_page_was_opened_with(server):
    req = urllib.request.Request(server + "/", headers={"Host": "10.1.2.3:8080"})
    page = urllib.request.urlopen(req, timeout=5).read().decode()
    assert "http://10.1.2.3:8080/" in page
    bad = urllib.request.Request(server + "/", headers={"Host": "<script>x"})
    assert "<script>x" not in urllib.request.urlopen(bad, timeout=5).read().decode()


def test_silent_client_does_not_hold_a_thread_forever(server, monkeypatch):
    import socket as _s
    from urllib.parse import urlparse

    import gallery

    monkeypatch.setattr(gallery._Handler, "timeout", 1)

    u = urlparse(server)
    c = _s.create_connection((u.hostname, u.port))
    c.settimeout(30)
    t0 = time.monotonic()
    assert c.recv(10) == b""  # 何も送らない相手は、サーバー側のタイムアウトで切られる
    assert time.monotonic() - t0 < 10
    c.close()


def test_album_is_cached_until_photos_or_notes_change(tmp_path, monkeypatch):
    import numpy as np

    import gallery
    import photo

    frame = np.zeros((90, 160, 3), np.uint8)
    p1 = photo.save(frame, tmp_path)
    reads = []
    orig = gallery.read_note
    monkeypatch.setattr(gallery, "read_note", lambda p: (reads.append(p), orig(p))[1])
    a = gallery.album_json(tmp_path)
    b = gallery.album_json(tmp_path)
    assert a == b and len(reads) == 1  # 2 回目はメモを読まない
    photo.write_note(p1, caption="いいね")
    assert "いいね" in gallery.album_json(tmp_path).decode()
    photo.save(frame, tmp_path)
    assert len(json.loads(gallery.album_json(tmp_path))) == 2


def test_zip_has_every_photo(tmp_path):
    import io
    import urllib.request
    import zipfile

    import numpy as np

    import photo
    from gallery import serve

    frame = np.zeros((90, 160, 3), np.uint8)
    names = [photo.save(frame, tmp_path).name for _ in range(3)]
    srv = serve(tmp_path, 0, "http://x/")
    try:
        data = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/photos.zip").read()
    finally:
        srv.shutdown()
    z = zipfile.ZipFile(io.BytesIO(data))
    assert z.namelist() == names and z.testzip() is None
    assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())


def test_palmimo_eye_view_shows_the_share_qr_big(server):
    """「Palmimo の目」を開くと、映像の横に写真を見る QR を大きく出す（展示のモニターに映しておける）。"""
    page = get(server + "/")[2].decode()
    live = page[page.index('<div id="live">'):]
    live = live[:live.index("</div></div>")]
    assert 'class="share"' in live and 'src="qr.svg"' in live
    assert get(server + "/qr.svg")[1].startswith("image/svg")
