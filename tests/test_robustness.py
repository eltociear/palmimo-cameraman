"""実機で起きうる「うまくいかない」ときのふるまい。"""

from __future__ import annotations

import pytest

from calibration import Calibration
from cameraman import STALE_FRAMES
from tests.sim import Person, World
from tests.test_cameraman import make


def test_leg_trip_stops_walking_for_the_session(tmp_path):
    w = World([Person(a) for a in (-40, -20, 0, 20, 40)], trip_on="backward")
    m = make(w, tmp_path, max_back_steps=3, walking=True)
    m.compose()
    assert w.moves.count("backward") == 1  # 1 回引っかかったら、もう下がらない
    assert not m.legs_ok and m.backs == 1  # 途中で止まっても 1 歩と数える（上限を超えない側）
    assert any("足に負担" in s for s in w.said)
    w.trip_on = None
    m.go_home()
    assert "forward" not in w.moves  # 引っかかった回は歩いて戻らない
    assert m.backs == 1  # 戻れなかった分は覚えておく


def test_unreturned_steps_count_against_the_next_session(tmp_path):
    w = World([Person(a) for a in (-40, -20, 0, 20, 40)])
    m = make(w, tmp_path, max_back_steps=3, walking=True)
    m.backs = 2  # 前の回で 2 歩戻れなかった
    m.compose()
    assert w.moves.count("backward") == 1  # 合計 3 歩まで


def test_neck_lock_aims_with_the_body(tmp_path):
    w = World([Person(18), Person(24)], neck_locked=True)
    m = make(w, tmp_path, walking=True)
    assert m.compose()
    assert not m.neck_ok and any("首がちょっと熱い" in s for s in w.said)
    assert {"rotate_right"} & set(w.moves)
    g = w.find(w.fresh())
    x0, _, x1, _ = g.box
    assert abs((x0 + x1) / 2 - 0.5) < 0.1
    m.go_home()
    assert w.body == pytest.approx(0.0, abs=2.0)


def test_error_in_one_session_is_recovered(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("顔ディスプレイが一瞬切れた")
        raise KeyboardInterrupt  # 2 回目で止める（テストを終わらせるため）

    m.session = flaky
    with pytest.raises(KeyboardInterrupt):
        m.loop()
    assert calls["n"] == 2 and any("やり直すね" in s for s in w.said)


def test_repeated_errors_stop_the_app(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path)

    def broken():
        raise RuntimeError("ずっと壊れている")

    m.session = broken
    with pytest.raises(RuntimeError):
        m.loop()
    assert sum("やり直すね" in s for s in w.said) == 2  # 3 回目で止める


def test_dead_camera_is_announced_once(tmp_path):
    w = World([], camera_dead=True)
    m = make(w, tmp_path)
    for _ in range(10):
        m.look()
    assert sum("カメラが映らない" in s for s in w.said) == 1


def test_discards_one_frame_after_moving(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path)
    m.point(10.0, 0.0)
    m.look()
    m.look()
    assert w.fresh_calls[-2:] == [STALE_FRAMES, 0]  # 動いた直後だけ、溜まっている古いフレームを読み捨てる


def test_levels_to_people_above_before_surveying(tmp_path):
    w = World([Person(-4, v=-14), Person(4, v=-14)])  # 机の上から見上げる位置
    m = make(w, tmp_path)
    trigger = m.wait_for_people()
    assert m.compose(trigger)
    _, y0, _, y1 = w.find(w.fresh()).box
    assert abs((y0 + y1) / 2 - 0.40) < 0.1


def test_calibration_survives_losing_the_face_during_rotation(tmp_path):
    w = World([Person(0, v=0)], hfov=40, vfov=30, rotate_rate=80)  # 速く回って画面から出る
    m = make(w, tmp_path, cal=Calibration())
    cal = m.calibrate()
    assert cal.hfov == pytest.approx(40, rel=0.05)
    assert cal.rotate_deg_per_s == Calibration().rotate_deg_per_s  # 推測値のまま
    assert w.body == pytest.approx(0.0, abs=1.0)  # 回したら必ず戻す


def test_calibration_returns_to_heading_even_when_it_fails(tmp_path):
    w = World([Person(0, v=0)])
    m = make(w, tmp_path, cal=Calibration())
    orig = m._measure_rotation

    def boom(cal, where):
        orig(cal, where)
        raise RuntimeError("途中で失敗")

    m._measure_rotation = boom
    with pytest.raises(RuntimeError):
        m.calibrate()
    assert w.body == pytest.approx(0.0, abs=1.0) and m.yaw == 0.0


def test_survey_detects_a_neck_that_does_not_actually_move(tmp_path):
    """首の命令は通るのに実際には動かない（引っかかっている）と、同じ人を 3 回数えて下がり続ける。"""
    w = World([Person(-10), Person(0), Person(10)])
    m = make(w, tmp_path)
    w.look = lambda p, y: True  # 命令は受け付けるが首は動かない
    count, left, right = m.survey()
    assert count == 3 and not m.neck_ok
    assert abs((left + right) / 2) < 3  # 角度は正面基準（最後に命令した首の向きで数えない）


def test_countdown_keeps_its_pace_even_when_speech_is_instant(tmp_path):
    from cameraman import COUNT_SECONDS

    w = World([Person(0, smile=0.9)])
    m = make(w, tmp_path)
    m.compose()
    times = []
    orig = w.say

    def timed(text):
        times.append((text, w.t))
        h = orig(text)
        w._speech_end = w.t  # 声が一瞬で終わる（スピーカーが鳴らない）
        return h

    w.say = timed
    m.shoot()
    counts = [t for text, t in times if text in ("さん", "にー", "いち")]
    assert len(counts) == 3 and min(b - a for a, b in zip(counts, counts[1:])) >= COUNT_SECONDS - 1e-9


def test_speech_failure_is_logged_once(tmp_path, caplog):
    import logging

    w = World([Person(0)])
    m = make(w, tmp_path)
    w.say = lambda text: type("H", (), {"join": lambda self, t=None: None, "is_alive": lambda self: False,
                                         "error": RuntimeError("aplay exited 1")})()
    with caplog.at_level(logging.ERROR, logger="cameraman"):
        m.say("いち")
        m.say("にー")
    assert sum("声が出ていません" in r.message for r in caplog.records) == 1


def test_photo_folder_deleted_during_the_event(tmp_path):
    """会場で写真フォルダごと消されても、次の 1 枚はフォルダを作り直して撮れる。"""
    import shutil

    d = tmp_path / "photos"
    w = World([Person(0, smile=0.9)])
    m = make(w, d)
    m.compose()
    assert m.shoot()
    shutil.rmtree(d)
    assert m.shoot() and len(list(d.glob("*.jpg"))) == 1
