"""実機の点検（--mode check）: 部品を 1 つずつ動かして、ちゃんと動くかを確かめる。

本番の前に 1 回。声に出しながら進めるので、そばで聞いて・見ていればよい。結果は Portal のログと
ギャラリーの ``/status.json``（diagnostics.check）に出る。目で確かめる項目（顔の表示、声が
聞こえたか、首の向き）は「見てね」と言うだけで、合否はつけない。
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass

import photo

logger = logging.getLogger("cameraman")


@dataclass
class Item:
    name: str
    ok: bool | None  # None = 目で見て確かめる項目
    detail: str


def run_check(man) -> list[Item]:
    items: list[Item] = []

    def add(name: str, ok: bool | None, detail: str) -> None:
        items.append(Item(name, ok, detail))
        mark = {True: "OK ", False: "NG ", None: "目視"}[ok]
        logger.info("点検 [%s] %s: %s", mark, name, detail)

    man.state("checking")

    # 1. スピーカー
    handle = man.robot.say("てんけんを始めるね！ わたしの声、聞こえてるかな？")
    if handle is None:
        add("スピーカー", False, "スピーカーがつながっていない（SDK が None を返した）")
    else:
        handle.join()
        err = getattr(handle, "error", None)
        add("スピーカー", err is None, "話せた（聞こえたか耳で確かめてね）" if err is None else f"話せなかった: {err}")

    # 2. 顔の表示
    replies = []
    for name in ("HAPPY", "SURPRISED", "LOVE", "SMILE"):
        replies.append(man.robot.set_expression(name))
        man.pause(0.6)
    if all(r is None for r in replies):
        add("顔の表示", False, "ディスプレイがつながっていない")
    else:
        add("顔の表示", None, "にこにこ → びっくり → ハート → にっこり と変わったか見てね")

    # 3. カメラ
    fps = man.feed.measure_fps(2.0)
    frame = man.feed.fresh(timeout=3.0)
    if frame is None:
        add("カメラ", False, "フレームが届かない。ほかのアプリがカメラを使っていないか確かめてね")
    else:
        h, w = frame.shape[:2]
        add("カメラ", fps >= 2.0, f"{w}×{h}、{fps:.1f} 枚/秒" + ("" if fps >= 2.0 else "（遅い。resolution を half に）"))
        light = photo.brightness(frame)
        add("明るさ", light >= photo.DARK_LEVEL, f"平均 {light:.0f}/255" + ("" if light >= photo.DARK_LEVEL else "（暗い）"))

    # 3.5 表情モデル（笑顔・目つぶり）
    if getattr(man.finder, "expressions_available", True):
        add("表情モデル", True, "笑顔・目つぶりを判定できる")
    else:
        add("表情モデル", False, "読み込めない（顔検出だけで撮る）。Palmimo で sudo apt install -y libegl1 libgles2 を実行してね: "
            + str(getattr(man.finder, "expression_error", "")))

    # 4. 顔の検出（前に誰かいれば）
    man.say("だれか、わたしの前に立ってみて！")
    man.pause(1.0)
    t0 = time.monotonic()
    group, frame = man.look(expressions=True)
    ms = (time.monotonic() - t0) * 1000
    man.trace("check-face", f"{len(group)} 人、{ms:.0f} ms")
    if frame is None:
        add("顔の検出", False, "フレームが無い")
    elif not group:
        add("顔の検出", None, f"誰も見つからなかった（前に人がいたなら NG）。{ms:.0f} ms")
    else:
        f = group.largest()
        add("顔の検出", True, f"{len(group)} 人、笑顔 {f.smile:.2f}、目つぶり {f.blink:.2f}、{ms:.0f} ms")

    # 5. 首: 左右と上下に振る。顔が見えていれば、思った向きに動いたかも確かめる
    man.say("首を動かすね。右、左、上、下の順だよ")
    for label, h, v in (("右", 12.0, None), ("左", -12.0, None), ("上", 0.0, -10.0), ("下", 0.0, 10.0)):
        before = group.largest() if group else None
        ok = man.point(h, v if v is not None else 0.0)
        g2, _ = man.look()
        man.trace(f"check-neck-{['r', 'l', 'u', 'd'][['右', '左', '上', '下'].index(label)]}", f"首を{label}へ")
        if not ok:
            add(f"首（{label}）", False, "首が熱で休憩中（SDK がコマンドを受け付けない）")
            break
        after = g2.largest() if g2 else None
        if before is not None and after is not None:
            shift = (after.cx - before.cx) if v is None else (after.cy - before.cy)
            # 視野を右（下）へ向けたら、顔は画面の左（上）へ動くはず
            expect = -1 if (h if v is None else v) > 0 else 1
            right = shift * expect > 0.01
            add(f"首（{label}）", right, f"顔が {shift:+.3f} 動いた" + ("" if right else "（向きが逆かも。calibrate してね）"))
        else:
            add(f"首（{label}）", None, f"{label}を向いたか見てね（顔が見えないので自動では確かめられない）")
        group = g2
    man.point(0.0, 0.0)

    # 6. 脚（下がってよいときだけ）
    if man.args.max_back_steps > 0:
        man.say("ちょっとだけ後ろに下がって、もどるね。まわりを空けてね！")
        man.pause(1.0)
        back = man.walk("backward")
        fwd = man.walk("forward") if back else False
        if back and fwd:
            add("脚", True, "1 歩下がって戻れた（保護は働かなかった）")
        else:
            add("脚", False, "保護が働いた。机の上で脚が引っかかっていないか、電源が弱くないか確かめてね")
    else:
        add("脚", None, "max_back_steps が 0 なので歩かない")

    # 7. キャリブレーション
    add("キャリブレーション", man.cal.measured or None,
        f"横の画角 {man.cal.hfov:.0f}°" if man.cal.measured else "まだ測っていない（mode=calibrate を 1 回やってね）")

    # 8. 写真の保存とギャラリー
    frame = man.feed.fresh(timeout=3.0)
    if frame is not None:
        path = photo.save(photo.stamp(frame, "Palmimo  check"), man.photo_dir)
        man.monitor.shot(path.name, len(group), 0.0, 0)
        add("保存", True, f"{path.name} を保存。スマホのギャラリーに出たか見てね")
    else:
        add("保存", False, "フレームが無いので保存できない")

    bad = [i for i in items if i.ok is False]
    man.monitor.diagnostics["check"] = [asdict(i) for i in items]
    if bad:
        man.face("SAD")
        man.say(f"てんけんおわり！ うまくいかないところが{len(bad)}こあったよ。ログを見てね")
    else:
        man.face("HAPPY")
        man.say("てんけんおわり！ ぜんぶばっちりだよ！")
    logger.info("点検の結果: %d 項目中 NG %d、目視 %d", len(items), len(bad), sum(i.ok is None for i in items))
    return items
