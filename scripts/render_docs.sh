#!/bin/sh
# README の絵（docs/*.png）を docs/src/*.html から作り直す。Chrome（または Chromium）がいる。
#   ギャラリーの絵は、写真の入ったフォルダーを渡すとそのギャラリーを写す。写真は rig で撮れる:
#   uv run python scripts/rig.py --face tests/fixtures/face.jpg --people=-7,0,7 --mode run --cycle 50,15 \
#       --seconds 170 -- --shots 2 --rearm-seconds 20 --data-dir /tmp/cam
#   scripts/render_docs.sh /tmp/cam/photos
set -eu
cd "$(dirname "$0")/.."
CHROME=${CHROME:-$(ls -d "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary" 2>/dev/null | head -1)}
[ -n "$CHROME" ] || CHROME=$(command -v chromium || command -v google-chrome)
shot() { "$CHROME" --headless=new --hide-scrollbars --window-size="$1" --virtual-time-budget=5000 \
  --screenshot="$PWD/docs/$2" "file://$PWD/docs/src/$3" 2>/dev/null; }
for l in ja en; do
  shot 1280,640 "hero-$l.png" "hero.html?lang=$l"
  shot 1280,330 "flow-$l.png" "flow.html?lang=$l"
done
if [ $# -ge 1 ]; then
  uv run python -c "import sys,time; from pathlib import Path; from gallery import serve; \
serve(Path(sys.argv[1]), 8099, 'http://192.168.1.42:8088/'); time.sleep(30)" "$1" &
  sleep 3
  for l in ja en; do shot 1100,780 "gallery-$l.png" "phone.html?lang=$l&src=http://127.0.0.1:8099/"; done
  kill $! 2>/dev/null || true
fi
ls -la docs/*.png
