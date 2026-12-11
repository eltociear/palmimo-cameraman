"""撮った写真を同じ LAN のスマホから見られるようにする、読み取り専用の小さな Web サーバー。

* `/`                 写真一覧。最新の 1 枚を大きく出し、新しい写真が来たら自動で足す（ページの再読み込みはしない）
* `/photos.json`      写真の名前の一覧（新しい順）
* `/status.json`      いま何をしているか、何人見えているか
* `/live.mjpg`        「Palmimo の目」: 見ている映像に顔の枠を描いたもの（開いている間だけ配信）
* `/qr.svg`           このページの URL の QR コード。1 人が開いて画面を見せれば、ほかの人も読み取れる
* `/<名前>.jpg`       写真そのもの
* `/thumbs/<名前>.jpg` 一覧用の小さい写真
"""

from __future__ import annotations

import functools
import html
import io
import json
import os
import re
import socket
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import segno

from photo import read_note, sort_key
from status import Monitor

PHOTO_NAME = re.compile(r"^/(thumbs/)?[0-9]{4,6}-([0-9]{8}-[0-9]{6}|photo)\.jpg$")
LIVE_FPS = 5

PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="only light"><meta name="darkreader-lock"><!-- 強制ダークモードや Dark Reader で QR が暗くなって読めなくならないように -->
<title>Palmimo カメラマン</title>
<style>
body{color-scheme:only light;font-family:system-ui,sans-serif;margin:0;padding:16px;background:#faf7f0;color:#222;max-width:1100px;margin-inline:auto}
header{display:flex;gap:16px;align-items:center;justify-content:space-between;margin-bottom:12px}
h1{font-size:1.25rem;margin:0}
header p{margin:4px 0 0;color:#666;font-size:.9rem}
.qr{width:112px;height:112px;flex:none;background:#fff;border-radius:8px;padding:6px}
.url{font-size:.8rem;color:#666;word-break:break-all}
#bar{display:flex;gap:12px;align-items:center;background:#fff;border-radius:8px;padding:8px 12px;margin-bottom:12px;box-shadow:0 1px 3px #0002;font-size:.9rem}
#state{font-weight:600}
#bar button{margin-left:auto;border:1px solid #b5651d;background:#fff;color:#b5651d;border-radius:6px;padding:4px 10px;font:inherit;cursor:pointer}
#live{display:none;margin-bottom:12px}
#live .row{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
#live img{width:100%;max-width:640px;border-radius:8px;background:#000}
#live .share{flex:none;text-align:center;background:#fff;border-radius:12px;padding:12px;box-shadow:0 1px 3px #0002}
#live .share img{width:220px;height:220px;max-width:none;background:#fff;border-radius:0}
#live .share b{display:block;font-size:1rem;margin-top:6px;color:#b5651d}
#live p{font-size:.8rem;color:#666;margin:4px 0 0}
#hero img{width:100%;border-radius:10px;box-shadow:0 2px 8px #0003}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px;margin-top:14px}
figure{margin:0;background:#fff;border-radius:8px;overflow:hidden;box-shadow:0 1px 3px #0002}
img{display:block;width:100%}
figcaption{padding:6px 10px;font-size:.8rem;display:flex;justify-content:space-between;gap:8px}
figcaption .say{color:#444}
figcaption a{white-space:nowrap}
figcaption .say:empty{display:none}
figure .pose{padding:6px 10px 0;font-size:.75rem;color:#b5651d}
figure .pose:empty{display:none}
h2{font-size:.95rem;margin:18px 0 0;color:#555}
.all{text-align:center;margin:24px 0 8px;font-size:.85rem}
a{color:#b5651d}
.empty{color:#888;padding:40px 0;text-align:center}
</style></head><body>
<header>
  <div><h1>📸 Palmimo カメラマン</h1>
  <p>長押し（PC は右クリック）か「保存」で写真を保存できます。新しい写真は自動で出てきます。</p>
  <p class="url">__URL__</p></div>
  <img class="qr" src="qr.svg" alt="このページの QR コード">
</header>
<div id="bar"><span id="state">…</span><span id="people"></span><button id="eye" type="button">Palmimo の目を見る</button></div>
<div id="live"><div class="row"><img id="liveimg" alt="Palmimo が見ている映像">
<div class="share"><img src="qr.svg" alt="写真を見る QR コード"><b>📱 写真はこの QR から</b></div></div>
<p>枠の色: 緑 = 笑顔、黄 = まだ、赤 = 目をつぶっている</p></div>
<div id="hero"></div>
<div id="grid"></div>
<p class="all"><a href="photos.zip" download>写真をぜんぶまとめて保存（zip）</a></p>
<script>
let shown = "";
function el(tag, cls, text) {  // 文字は textContent で入れる（ひとことは AI が書くことがあるので HTML にしない）
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function fig(p, big) {
  const f = el("figure"), a = el("a"), img = el("img");
  a.href = p.name; img.src = big ? p.name : "thumbs/" + p.name; img.loading = "lazy"; img.alt = p.caption || "";
  a.appendChild(img); f.appendChild(a);
  f.appendChild(el("div", "pose", p.pose ? "お題: " + p.pose.replace(/^つぎは、?/, "") : ""));
  const cap = el("figcaption"), save = el("a", "", "保存");
  save.href = p.name; save.download = p.name;
  cap.append(el("span", "say", p.caption || ""), save);
  f.appendChild(cap);
  return f;
}
async function refresh() {
  try {
    const album = await (await fetch("album.json", {cache: "no-store"})).json();
    const key = JSON.stringify(album);
    if (key === shown) return;
    shown = key;
    const hero = document.getElementById("hero"), grid = document.getElementById("grid");
    hero.replaceChildren(); grid.replaceChildren();
    if (!album.length) { hero.appendChild(el("p", "empty", "まだ写真はありません。Palmimo の前に並んでみてください！")); return; }
    hero.appendChild(fig(album[0], true));
    // 同じ組の写真をまとめる（新しい組から）
    const groups = [];
    album.forEach(p => { const g = groups[groups.length - 1]; if (g && g.id === p.group) g.items.push(p); else groups.push({id: p.group, items: [p]}); });
    const total = groups.length;
    groups.forEach((g, i) => {
      const items = i === 0 ? g.items.slice(1) : g.items;
      if (!items.length) return;
      grid.appendChild(el("h2", "", `${total - i} 組目` + (g.items.length > 1 ? `（${g.items.length} 枚）` : "")));
      const box = el("div", "grid");
      items.forEach(p => box.appendChild(fig(p, false)));
      grid.appendChild(box);
    });
  } catch (e) { /* ロボットが再起動中など。次の回で取り直す */ }
}
async function status() {
  try {
    const s = await (await fetch("status.json", {cache: "no-store"})).json();
    document.getElementById("state").textContent = (s.label || "") + (s.detail ? "（" + s.detail + "）" : "");
    document.getElementById("people").textContent = s.people_in_view ? `${s.people_in_view} 人見えています` : "";
  } catch (e) { document.getElementById("state").textContent = "つながっていません"; }
}
document.getElementById("eye").onclick = () => {
  const live = document.getElementById("live"), img = document.getElementById("liveimg"), btn = document.getElementById("eye");
  const open = live.style.display !== "block";
  live.style.display = open ? "block" : "none";
  img.src = open ? "live.mjpg?" + Date.now() : "";  // 閉じたら配信も止める（ロボットの負担を減らす）
  btn.textContent = open ? "閉じる" : "Palmimo の目を見る";
};
refresh(); status(); setInterval(refresh, 3000); setInterval(status, 1000);
</script>
</body></html>"""


def lan_address() -> str | None:
    """この機械の LAN 側の IP アドレス（スマホからつなぐ先）。パケットは送らない。"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # 経路を引くだけ（TEST-NET なので実際には届かない）
            return s.getsockname()[0]
    except OSError:
        return None


def page_url(host: str, port: int) -> str:
    """スマホで開く URL。.local などの名前はスマホで引けないことがあるので IP を優先する。"""
    ip = lan_address()
    return f"http://{ip or host}:{port}/"


DEBUG_NAME = re.compile(r"^/debug/[0-9]{6}-[a-z0-9+-]{1,24}\.jpg$")
DEBUG_PAGE = """<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Palmimo の判断の記録</title>
<style>body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:12px}
h1{font-size:1.1rem}.e{display:flex;gap:12px;align-items:flex-start;border-bottom:1px solid #333;padding:8px 0}
.e img{width:320px;max-width:50vw;border-radius:4px}.t{font-size:.8rem;color:#999}.l{font-weight:bold}</style></head>
<body><h1>Palmimo の判断の記録（新しい順・3 秒ごとに更新）</h1><div id="list"></div>
<script>
let shown = "";
async function load() {
  const r = await fetch("debug.json", {cache: "no-store"}); const es = await r.json();
  const key = es.map(e => e.name).join(); if (key === shown) return; shown = key;
  const list = document.getElementById("list"); list.textContent = "";
  for (const e of es) {
    const d = document.createElement("div"); d.className = "e";
    const img = document.createElement("img"); img.src = "debug/" + e.name; img.loading = "lazy";
    const t = document.createElement("div");
    const l = document.createElement("div"); l.className = "l"; l.textContent = e.label;
    const n = document.createElement("div"); n.textContent = e.note;
    const m = document.createElement("div"); m.className = "t"; m.textContent = e.time + " ・ 顔 " + e.faces;
    t.append(l, n, m); d.append(img, t); list.append(d);
  }
}
load(); setInterval(load, 3000);
</script></body></html>"""
HOST_HEADER = re.compile(r"^[A-Za-z0-9.\-]+(:[0-9]{1,5})?$")


@functools.lru_cache(maxsize=8)
def _qr_cached(url: str) -> bytes:
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=4, border=1)  # 単体の .svg として配る（xmlns 付き）
    return buf.getvalue()


class _Handler(SimpleHTTPRequestHandler):
    url = ""
    # 寝てしまったスマホや、つないだまま何も送らない相手でスレッドが埋まらないように
    timeout = 15
    monitor: Monitor | None = None
    trail = None  # DebugTrail（--debug のときだけ）
    live = True  # 「Palmimo の目」を配るか
    stopping: threading.Event = threading.Event()

    def do_HEAD(self) -> None:  # noqa: N802
        self.send_error(405)  # GET の決まった道すじ以外では、ファイルの有無も教えない

    def page_address(self) -> str:
        """QR に入れる URL。このページを開けた住所（Host）はその LAN で届くので、それを優先する。

        起動時に調べた IP は、Wi-Fi が後からつながったり、Pi が自分でアクセスポイントに
        なっていたりすると、スマホから届かないことがある。
        """
        host = self.headers.get("Host", "")
        if HOST_HEADER.match(host) and not host.split(":")[0] in ("localhost", "127.0.0.1"):
            return f"http://{host}/"
        return self.url

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            page = PAGE.replace("__URL__", html.escape(self.page_address()))
            if not self.live:
                page = page.replace('<button id="eye"', '<button hidden id="eye"')
            return self._send(page.encode(), "text/html; charset=utf-8")
        if path == "/photos.json":
            names = [p.name for p in sorted(Path(self.directory).glob("*.jpg"), key=sort_key, reverse=True)]
            return self._send(json.dumps(names).encode(), "application/json")
        if path == "/photos.zip":
            return self._zip()
        if path == "/album.json":
            return self._send(album_json(Path(self.directory)), "application/json; charset=utf-8")
        if path == "/status.json":
            data = self.monitor.snapshot() if self.monitor else {}
            return self._send(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")
        if path == "/qr.svg":
            return self._send(_qr_cached(self.page_address()), "image/svg+xml")
        if path == "/live.mjpg":
            return self._live() if self.live else self.send_error(404)
        if self.trail is not None and path == "/debug":
            return self._send(DEBUG_PAGE.encode(), "text/html; charset=utf-8")
        if self.trail is not None and path == "/debug.json":
            return self._send(json.dumps(self.trail.entries(), ensure_ascii=False).encode(), "application/json; charset=utf-8")
        if self.trail is not None and DEBUG_NAME.match(path):
            data = self.trail.read(path.rsplit("/", 1)[1])
            return self._send(data, "image/jpeg") if data else self.send_error(404)
        if not PHOTO_NAME.match(path):
            self.send_error(404)
            return None
        self.path = path
        return super().do_GET()

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _zip(self) -> None:
        """撮った写真を全部まとめた zip（主催者が最後に持ち帰る用）。

        JPEG はもう縮まないので無圧縮で、写真を 1 枚ずつ流す（5MP × 何百枚でもメモリを使わない）。
        """
        import zipfile

        class _Out(io.RawIOBase):  # zipfile は書き込み先に tell() を求める。数えるだけの包み
            def __init__(self, w):
                self.w, self.n = w, 0

            def writable(self):
                return True

            def write(self, b):
                self.w.write(b)
                self.n += len(b)
                return len(b)

            def tell(self):
                return self.n

        photos = sorted(Path(self.directory).glob("*.jpg"), key=sort_key)
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", 'attachment; filename="palmimo-photos.zip"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            with zipfile.ZipFile(_Out(self.wfile), "w", zipfile.ZIP_STORED) as z:
                for p in photos:
                    try:
                        z.write(p, p.name)
                    except FileNotFoundError:  # 途中で古い写真が自動で消された
                        pass
        except (BrokenPipeError, ConnectionResetError):
            pass  # スマホがダウンロードをやめた

    def _live(self) -> None:
        """見ている間だけ、最大 LIVE_FPS 枚/秒で配る。新しいフレームが無ければ送らない。"""
        if self.monitor is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last, sent_at = -1.0, 0.0
        try:
            self.wfile.write(b"--frame\r\n")
            while not self.stopping.is_set():
                seen = self.monitor.seen_at()
                # ブラウザ（Chrome）は次の 1 枚が届き始めるまで前の 1 枚を描かない。
                # Palmimo が止まっていて同じフレームのままでも、1 秒ごとに送り直して見えるようにする
                if seen != last or time.monotonic() - sent_at >= 1.0:
                    jpeg = self.monitor.live_jpeg()
                    if jpeg:
                        self.wfile.write(b"Content-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode()
                                         + b"\r\n\r\n" + jpeg + b"\r\n--frame\r\n")
                        self.wfile.flush()
                        sent_at = time.monotonic()
                    last = seen
                time.sleep(1 / LIVE_FPS)
        except (BrokenPipeError, ConnectionResetError):
            pass  # 見ていた人がページを閉じた

    def list_directory(self, path):  # ディレクトリ一覧は出さない
        self.send_error(404)
        return None

    def log_message(self, fmt: str, *args) -> None:  # アクセスログで Portal のログを埋めない
        pass


class Gallery(ThreadingHTTPServer):
    daemon_threads = True  # 配信中の接続があっても止められるように

    def __init__(self, addr, handler, stopping: threading.Event):
        super().__init__(addr, handler)
        self._stopping = stopping

    def shutdown(self) -> None:
        self._stopping.set()
        super().shutdown()
        self.server_close()


_album_lock = threading.Lock()
_album_cache: dict[Path, tuple[tuple, bytes]] = {}


def _dir_stamp(d: Path) -> tuple:
    try:
        return d.stat().st_mtime_ns, len(os.listdir(d))
    except OSError:
        return 0, 0


def album_json(photo_dir: Path) -> bytes:
    """写真とメモの一覧（新しい順）。スマホが何台も 3 秒ごとに読むので、フォルダが変わったときだけ作り直す。

    写真の追加・削除は写真フォルダの、メモの書き換え（os.replace）は notes フォルダの更新時刻が変わる。
    """
    stamp = (_dir_stamp(photo_dir), _dir_stamp(photo_dir / "notes"))
    with _album_lock:
        hit = _album_cache.get(photo_dir)
        if hit and hit[0] == stamp:
            return hit[1]
    album = []
    for p in sorted(photo_dir.glob("*.jpg"), key=sort_key, reverse=True):
        note = read_note(p)
        album.append({"name": p.name, "group": str(note.get("group", p.stem)),
                      "caption": str(note.get("caption", ""))[:80], "pose": str(note.get("pose", ""))[:80]})
    body = json.dumps(album, ensure_ascii=False).encode()
    with _album_lock:
        _album_cache[photo_dir] = (stamp, body)
    return body


def qr_text(url: str) -> str:
    """ログ画面に出せる文字の QR コード（Portal のログを見せれば、最初の 1 人も読み取れる）。"""
    buf = io.StringIO()
    segno.make(url, error="m").terminal(out=buf, compact=True)
    return buf.getvalue()


def serve(photo_dir: Path, port: int, url: str, monitor: Monitor | None = None, *,
          trail=None, live: bool = True) -> Gallery:
    photo_dir.mkdir(parents=True, exist_ok=True)
    stopping = threading.Event()
    handler = type("Handler", (_Handler,), {"url": url, "monitor": monitor, "stopping": stopping,
                                            "trail": trail, "live": live})
    server = Gallery(("0.0.0.0", port), partial(handler, directory=str(photo_dir)), stopping)
    threading.Thread(target=server.serve_forever, name="gallery", daemon=True).start()
    return server
