from __future__ import annotations

import pytest

from calibration import Calibration
from cameraman import Cameraman
from tests.sim import Person, World, args


def make(world: World, tmp_path, cal: Calibration | None = None, **over) -> Cameraman:
    if cal is None:
        cal = Calibration(hfov=world.hfov, vfov=world.vfov, yaw_sign=world.yaw_sign, pitch_sign=world.pitch_sign,
                          rotate_sign=world.rotate_sign, rotate_deg_per_s=world.rotate_rate)
    return Cameraman(world, world, world, tmp_path, args(**over), cal, clock=world.clock)


def all_inside(world: World) -> int:
    return len(world.find(world.fresh()))


def test_centers_an_off_center_group(tmp_path):
    w = World([Person(18), Person(26), Person(34)])  # 右に寄っていて、正面からは 1 人見切れる
    m = make(w, tmp_path)
    assert m.compose()
    assert m.expected == 3
    g = w.find(w.fresh())
    assert len(g) == 3
    x0, _, x1, _ = g.box
    assert abs((x0 + x1) / 2 - 0.5) < 0.06


def test_backs_up_until_a_wide_group_fits_then_returns(tmp_path):
    w = World([Person(a) for a in (-40, -20, 0, 20, 40)])
    m = make(w, tmp_path)
    assert m.compose()
    assert m.backs >= 1 and all_inside(w) == 5
    m.go_home()
    assert m.backs == 0 and w.dist == pytest.approx(1.0)


def test_never_backs_up_more_than_allowed(tmp_path):
    w = World([Person(a) for a in (-60, -30, 0, 30, 60)])
    m = make(w, tmp_path, max_back_steps=1)
    m.compose()
    assert w.moves.count("backward") == 1
    assert any("ぎゅっと寄って" in s for s in w.said)


def test_turns_body_when_neck_cannot_reach(tmp_path):
    w = World([Person(40), Person(46)])  # 首だけでは真ん中に来ない
    m = make(w, tmp_path)
    assert m.compose()
    assert "rotate_right" in w.moves
    m.go_home()
    assert w.body == pytest.approx(0.0, abs=2.0)  # 帰るときに向きも戻す


def test_handles_reversed_neck_and_rotation(tmp_path):
    """首・体の回る向きが逆の機体でも、キャリブレーション値に従えば合わせられる。"""
    w = World([Person(18), Person(26), Person(34)], yaw_sign=-1, pitch_sign=-1, rotate_sign=-1)
    m = make(w, tmp_path)
    assert m.compose()
    assert all_inside(w) == 3


def test_asks_straggler_to_move_in(tmp_path):
    w = World([Person(-30), Person(0), Person(5)])
    m = make(w, tmp_path)
    m.compose()
    assert any("向かって左の方" in s for s in w.said)


def test_gives_up_when_everyone_leaves(tmp_path):
    w = World([])
    m = make(w, tmp_path)
    assert not m.compose()
    assert any("誰もいなくなっちゃった" in s for s in w.said)


def test_shoot_saves_best_photo(tmp_path):
    w = World([Person(-5), Person(5)])
    m = make(w, tmp_path)
    m.compose()
    shot = m.shoot()
    assert shot is not None and shot.path.exists() and len(shot.group) == 2
    assert not list(tmp_path.glob("*.part"))


def test_retakes_when_someone_blinks(tmp_path):
    w = World([Person(-5), Person(5, blink=0.9, blink_until=1e9)])
    m = make(w, tmp_path, max_retakes=1)
    m.compose()
    w.people[1].blink_until = w.t + 2.5  # 1 枚目の間だけ目をつぶる（笑顔待ちが時間切れになるまで）
    shot = m.shoot()
    assert any("目をつぶっちゃった" in s for s in w.said)
    assert shot.group.closed_eyes == 0


def test_does_not_retake_forever(tmp_path):
    w = World([Person(-5), Person(5, blink=0.9, blink_until=1e9)])
    m = make(w, tmp_path, max_retakes=2)
    m.compose()
    shot = m.shoot()
    assert sum("目をつぶっちゃった" in s for s in w.said) == 2
    assert shot is not None  # 最後は一番ましな 1 枚を残す


def test_nags_for_smiles_without_blocking(tmp_path):
    w = World([Person(0, smile=0.1)])
    m = make(w, tmp_path, smile_timeout=2.0)
    m.compose()
    m.shoot()
    assert any("もっと笑って" in s for s in w.said)


def test_waits_for_group_to_leave_before_next(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path, rearm_seconds=10.0)
    m.wait_until_gone()
    assert w.t >= 10.0 and any("もう一枚撮りますか" in s for s in w.said)

    w2 = World([Person(0)])
    m2 = make(w2, tmp_path)
    w2.people.clear()
    m2.wait_until_gone()
    assert w2.t < 5.0


def test_barker_calls_out_when_nobody_is_around(tmp_path):
    w = World([])
    m = make(w, tmp_path, barker_interval=5.0)
    orig = w.find

    def arrive_later(frame, **kw):  # 20 秒後に人が来る
        if w.t > 20 and not w.people:
            w.people.append(Person(0))
        return orig(frame, **kw)

    w.find = arrive_later
    m.wait_for_people()
    assert "wave" in w.moves and any("写真" in s for s in w.said)


def test_trigger_needs_people_to_stay(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path)
    m.wait_for_people()
    assert w.t >= 1.5  # 通りすがりで撮り始めない


@pytest.mark.parametrize("signs", [(1, 1, 1), (-1, -1, -1), (1, -1, -1)])
def test_calibration_measures_fov_and_signs(tmp_path, signs):
    ys, ps, rs = signs
    w = World([Person(0, v=0)], hfov=72, vfov=54, yaw_sign=ys, pitch_sign=ps, rotate_sign=rs, rotate_rate=35)
    m = make(w, tmp_path, cal=Calibration())  # 何も知らない状態から
    cal = m.calibrate()
    assert cal.measured
    assert cal.hfov == pytest.approx(72, rel=0.05)
    assert cal.vfov == pytest.approx(54, rel=0.05)
    assert (cal.yaw_sign, cal.pitch_sign, cal.rotate_sign) == (ys, ps, rs)
    assert cal.rotate_deg_per_s == pytest.approx(35, rel=0.1)
    assert w.body == pytest.approx(0.0, abs=1.0)  # 回した分は戻す


def test_calibration_refuses_when_neck_does_not_move(tmp_path):
    w = World([Person(0, v=0)])
    w.look = lambda p, y: True  # 首が熱で動かない
    m = make(w, tmp_path, cal=Calibration())
    before = m.cal
    with pytest.raises(RuntimeError, match="首"):
        m.calibrate()
    assert m.cal is before


def test_calibration_round_trips(tmp_path):
    cal = Calibration(hfov=70.5, yaw_sign=-1, measured=True)
    cal.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json") == cal
    assert Calibration.load(tmp_path / "missing.json") == Calibration()
    (tmp_path / "bad.json").write_text("{")
    assert Calibration.load(tmp_path / "bad.json") == Calibration()


def test_counts_everyone_across_survey_views(tmp_path):
    """1 方向からは 3 人しか見えなくても、見渡した合計で 5 人と数える。"""
    from cameraman import count_people

    assert count_people([(-1, 1), (-0.8, 1.2), (5, 7), (5.1, 7.1), (20, 22)]) == 3
    w = World([Person(a) for a in (-40, -20, 0, 20, 40)])
    m = make(w, tmp_path, max_back_steps=0)
    assert m.survey()[0] == 5


def _row(*xs, w=0.05):
    from vision import Face, Group

    return Group([Face(x, 0.3, x + w, 0.4) for x in xs])


@pytest.mark.parametrize("xs, expect", [
    ((0.10, 0.40, 0.47, 0.54), "向かって左"),   # 左端だけ離れている
    ((0.20, 0.27, 0.34, 0.70), "向かって右"),   # 右端だけ離れている
    ((0.10, 0.35, 0.60, 0.85), "みなさん"),     # 全員ばらけている
    ((0.20, 0.60), "おふたり"),
    ((0.30, 0.37, 0.44, 0.51), None),           # 肩を並べている
    ((0.40,), None),
])
def test_spacing_advice(xs, expect):
    advice = Cameraman.spacing_advice(_row(*xs))
    assert (advice is None) if expect is None else (expect in advice)
