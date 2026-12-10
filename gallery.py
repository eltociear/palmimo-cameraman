"""撮った写真を同じ LAN のスマホから見られるようにする、読み取り専用の小さな Web サーバー。

* `/`            写真一覧。最新の 1 枚を大きく出し、新しい写真が来たら自動で足す（ページの再読み込みはしない）
* `/photos.json` 写真の名前の一覧（新しい順）
* `/qr.svg`      このページの URL の QR コード。1 人が開いて画面を見せれば、ほかの人も読み取れる
* `/<名前>.jpg`  写真そのもの
"""

from __future__ import annotations

import html
import io
import json
import socket
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import segno

PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Palmimo カメラマン</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;padding:16px;background:#faf7f0;color:#222;max-width:1100px;margin-inline:auto}
header{display:flex;gap:16px;align-items:center;justify-content:space-between;margin-bottom:16px}
h1{font-size:1.25rem;margin:0}
header p{margin:4px 0 0;color:#666;font-size:.9rem}
.qr{width:112px;height:112px;flex:none;background:#fff;border-radius:8px;padding:6px}
.url{font-size:.8rem;color:#666;word-break:break-all}
#hero img{width:100%;border-radius:10px;box-shadow:0 2px 8px #0003}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px;margin-top:14px}
figure{margin:0;background:#fff;border-radius:8px;overflow:hidden;box-shadow:0 1px 3px #0002}
img{display:block;width:100%}
figcaption{padding:6px 10px;font-size:.8rem;display:flex;justify-content:space-between}
a{color:#b5651d}
.empty{color:#888;padding:40px 0;text-align:center}
</style></head><body>
<header>
  <div><h1>📸 Palmimo カメラマン</h1>
  <p>長押し（PC は右クリック）か「保存」で写真を保存できます。新しい写真は自動で出てきます。</p>
  <p class="url">__URL__</p></div>
  <img class="qr" src="qr.svg" alt="このページの QR コード">
</header>
<div id="hero"></div>
<div class="grid" id="grid"></div>
<script>
let shown = "";
function fig(name) {
  const f = document.createElement("figure");
  f.innerHTML = `<a href="${name}"><img src="${name}" loading="lazy" alt=""></a>` +
    `<figcaption><span>${name.replace(".jpg", "")}</span><a href="${name}" download>保存</a></figcaption>`;
  return f;
}
async function refresh() {
  try {
    const names = await (await fetch("photos.json", {cache: "no-store"})).json();
    const key = names.join("|");
    if (key === shown) return;
    shown = key;
    const hero = document.getElementById("hero"), grid = document.getElementById("grid");
    hero.replaceChildren(); grid.replaceChildren();
    if (!names.length) { hero.innerHTML = '<p class="empty">まだ写真はありません。Palmimo の前に並んでみてください！</p>'; return; }
    hero.appendChild(fig(names[0]));
    names.slice(1).forEach(n => grid.appendChild(fig(n)));
  } catch (e) { /* ロボットが再起動中など。次の回で取り直す */ }
}
refresh(); setInterval(refresh, 3000);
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


class _Handler(SimpleHTTPRequestHandler):
    url = ""
    qr_svg = b""

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(PAGE.replace("__URL__", html.escape(self.url)).encode(), "text/html; charset=utf-8")
        if path == "/photos.json":
            names = [p.name for p in sorted(Path(self.directory).glob("*.jpg"), reverse=True)]
            return self._send(json.dumps(names).encode(), "application/json")
        if path == "/qr.svg":
            return self._send(self.qr_svg, "image/svg+xml")
        if not path.lower().endswith(".jpg") or "/" in path[1:]:
            self.send_error(404)
            return None
        return super().do_GET()

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def list_directory(self, path):  # ディレクトリ一覧は出さない
        self.send_error(404)
        return None

    def log_message(self, fmt: str, *args) -> None:  # アクセスログで Portal のログを埋めない
        pass


def serve(photo_dir: Path, port: int, url: str) -> ThreadingHTTPServer:
    photo_dir.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=4, border=1)  # 単体の .svg として配る（xmlns 付き）
    qr = buf.getvalue()
    handler = type("Handler", (_Handler,), {"url": url, "qr_svg": qr})
    server = ThreadingHTTPServer(("0.0.0.0", port), partial(handler, directory=str(photo_dir)))
    threading.Thread(target=server.serve_forever, name="gallery", daemon=True).start()
    return server
