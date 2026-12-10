"""撮った写真を同じ LAN のスマホから見られるようにする、読み取り専用の小さな Web サーバー。"""

from __future__ import annotations

import html
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="10">
<title>Palmimo カメラマン</title>
<style>
body{{font-family:system-ui,sans-serif;margin:0;padding:16px;background:#faf7f0;color:#222}}
h1{{font-size:1.2rem;margin:0 0 4px}} p{{margin:0 0 16px;color:#666;font-size:.9rem}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}}
figure{{margin:0;background:#fff;border-radius:8px;overflow:hidden;box-shadow:0 1px 3px #0002}}
img{{width:100%;display:block}} figcaption{{padding:6px 10px;font-size:.85rem;display:flex;justify-content:space-between}}
</style></head><body>
<h1>📸 Palmimo カメラマン</h1>
<p>{count} 枚。長押し（PC は右クリック）で保存できます。10 秒ごとに更新します。</p>
<div class="grid">{items}</div>
</body></html>"""

ITEM = '<figure><a href="{src}"><img src="{src}" loading="lazy" alt="{name}"></a><figcaption><span>{name}</span><a href="{src}" download>保存</a></figcaption></figure>'


class _Handler(SimpleHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            photos = sorted(Path(self.directory).glob("*.jpg"), reverse=True)
            items = "".join(ITEM.format(src=html.escape(p.name), name=html.escape(p.stem)) for p in photos)
            body = PAGE.format(count=len(photos), items=items or "<p>まだ写真はありません。</p>").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self.path.lower().endswith(".jpg"):
            self.send_error(404)
            return
        super().do_GET()

    def list_directory(self, path):  # ディレクトリ一覧は出さない
        self.send_error(404)
        return None

    def log_message(self, fmt: str, *args) -> None:  # アクセスログで Portal のログを埋めない
        pass


def serve(photo_dir: Path, port: int) -> ThreadingHTTPServer:
    photo_dir.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("0.0.0.0", port), partial(_Handler, directory=str(photo_dir)))
    threading.Thread(target=server.serve_forever, name="gallery", daemon=True).start()
    return server
