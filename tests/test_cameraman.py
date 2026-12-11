from __future__ import annotations

import pytest

from calibration import Calibration
from cameraman import Cameraman
from tests.sim import Person, World, args


def make(world: World, tmp_path, cal: Calibration | None = None, *, walking: bool = False, **over) -> Cameraman:
    if cal is None:
        cal = Calibration(hfov=world.hfov, vfov=world.vfov, yaw_sign=world.yaw_sign, pitch_sign=world.pitch_sign,
                          rotate_sign=world.rotate_sign, rotate_deg_per_s=world.rotate_rate)
    m = Cameraman(world, world, world, tmp_path, args(**over), cal, clock=world.clock)
    m.walking = walking  # 「歩いて撮って」と言われた組（ふだんは歩かずに首だけ）
    return m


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
    m = make(w, tmp_path, walking=True)
    assert m.compose()
    assert m.backs >= 1 and all_inside(w) == 5
    m.go_home()
    assert m.backs == 0 and w.dist == pytest.approx(1.0)


def test_never_backs_up_more_than_allowed(tmp_path):
    w = World([Person(a) for a in (-60, -30, 0, 30, 60)])
    m = make(w, tmp_path, max_back_steps=1, walking=True)
    m.compose()
    assert w.moves.count("backward") == 1
    assert any("ぎゅーっと寄って" in s for s in w.said)


def test_turns_body_when_neck_cannot_reach(tmp_path):
    w = World([Person(40), Person(46)])  # 首だけでは真ん中に来ない
    m = make(w, tmp_path, walking=True)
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
    assert any("向かって左の人" in s for s in w.said)


def test_gives_up_when_everyone_leaves(tmp_path):
    w = World([])
    m = make(w, tmp_path)
    assert not m.compose()
    assert any("どこ行っちゃった" in s for s in w.said)


def test_shoot_saves_best_photo(tmp_path):
    w = World([Person(-5), Person(5)])
    m = make(w, tmp_path)
    m.compose()
    shot = m.shoot()
    assert shot is not None and shot.path.exists() and len(shot.group) == 2
    assert not list(tmp_path.glob("*.part"))


def cheeses(w: World) -> int:
    return sum("チーズ" in x for x in w.said)


def at_shutter(w: World) -> bool:
    """いま「はい、チーズ！」の直後（シャッターを切っている最中）か。"""
    return bool(w.said) and "チーズ" in w.said[-1]


def test_retakes_when_someone_blinks(tmp_path):
    # 1 回目の「チーズ」の瞬間だけ目をつぶる
    w = World([Person(-5), Person(5, blink_fn=lambda w: 0.95 if at_shutter(w) and cheeses(w) == 1 else 0.05)])
    m = make(w, tmp_path, max_retakes=1)
    m.compose()
    shot = m.shoot()
    assert any("目をつぶっちゃった" in s for s in w.said)
    assert shot.group.closed_eyes == 0


def test_does_not_retake_forever(tmp_path):
    # 毎回「チーズ」の瞬間に目をつぶる人
    w = World([Person(-5), Person(5, blink_fn=lambda w: 0.95 if at_shutter(w) else 0.05)])
    m = make(w, tmp_path, max_retakes=2)
    m.compose()
    shot = m.shoot()
    assert sum("目をつぶっちゃった" in s for s in w.said) == 2
    assert shot is not None  # 最後は一番ましな 1 枚を残す


def test_squinting_smiler_is_not_a_blink(tmp_path):
    """笑うと目が細くなる人（ふだんから eyeBlink が高い）は、目つぶり扱いしない。"""
    w = World([Person(-5), Person(5, blink=0.6, blink_until=1e9)])
    m = make(w, tmp_path, max_retakes=1)
    m.compose()
    shot = m.shoot()
    assert not any("目をつぶっちゃった" in s for s in w.said)
    assert shot.group.closed_eyes == 0


def test_squinting_smiler_who_really_blinks_is_caught(tmp_path):
    w = World([Person(-5), Person(5, blink_fn=lambda w: 0.98 if at_shutter(w) and cheeses(w) == 1 else 0.6)])
    m = make(w, tmp_path, max_retakes=1)
    m.compose()
    m.shoot()
    assert any("目をつぶっちゃった" in s for s in w.said)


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
    assert w.t >= 10.0 and any("もう一枚撮る？" in s for s in w.said)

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
    ((0.10, 0.35, 0.60, 0.85), "みんな"),       # 全員ばらけている
    ((0.20, 0.60), "ふたりとも"),
    ((0.30, 0.37, 0.44, 0.51), None),           # 肩を並べている
    ((0.40,), None),
])
def test_spacing_advice(xs, expect):
    advice = Cameraman.spacing_advice(_row(*xs))
    assert (advice is None) if expect is None else (expect in advice)


def test_chatter_is_dropped_instead_of_piling_up(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path)
    m.say("いきますよー！", wait=False)  # まだ話している
    assert not m.chat("ちょっと暗いかも")
    assert "ちょっと暗いかも" not in w.said
    w.t += 5
    assert m.chat("ちょっと暗いかも")


def test_cheese_cuts_off_chatter(tmp_path):
    w = World([Person(0, smile=0.1)])
    m = make(w, tmp_path, smile_timeout=1.0)
    m.compose()
    m.shoot()
    assert w.stopped_speech >= 1  # 「もっと笑って」の途中でもチーズを優先


def test_same_advice_is_given_at_most_twice(tmp_path):
    w = World([Person(-30), Person(0), Person(5)])  # 左の人がずっと離れたまま
    m = make(w, tmp_path, compose_timeout=60)
    m.compose()
    assert 1 <= sum("向かって左の人" in s for s in w.said) <= 2


def test_one_missed_detection_does_not_restart_the_trigger(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path)
    orig = w.find
    calls = {"n": 0}

    def flicker(frame, **kw):  # 3 回に 1 回見失う
        calls["n"] += 1
        return orig(frame, **kw) if calls["n"] % 3 else type(orig(frame, **kw))([])

    w.find = flicker
    m.wait_for_people()
    assert w.t < 4.0  # ゆらぎで延々と待たない


def test_count_people_tolerates_fov_error_but_keeps_huddled_people_apart():
    from cameraman import count_people

    # 同じ 3 人を、画角が 15% ずれた見込みで左右から見た（同じ人が 3° ずれる）
    seen = [(c - 2.3, c + 2.3) for c in (-10, 0, 10)] + [(c + 3.0 - 2.3, c + 3.0 + 2.3) for c in (-10, 0, 10)]
    assert count_people(seen) == 3
    # 頬を寄せて並んだ 2 人（中心が顔幅の 1.1 倍）
    assert count_people([(0, 4.6), (5.1, 9.7)]) == 2


def test_calibration_starts_with_one_person_even_when_min_people_is_higher(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path, min_people=3, mode="calibrate")
    m.calibrate()  # 1 人で始まって終わる（待ち続けない）


def test_stop_during_calibration_does_not_move_afterwards(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path)

    def stopped_midway(where):
        m.point(12.0, 0.0)
        raise KeyboardInterrupt  # Portal の「停止」

    m._measure = stopped_midway
    moves = len(w.moves)
    try:
        m.calibrate()
        raise AssertionError("停止が握りつぶされた")
    except KeyboardInterrupt:
        pass
    assert w.yaw != 0.0 and len(w.moves) == moves  # 首も脚も、もう動かさない（片付けは park に任せる）


def test_stop_during_rotation_measurement_does_not_turn_back(tmp_path):
    from calibration import Calibration

    w = World([Person(0)])
    m = make(w, tmp_path)
    calls = {"n": 0}

    def where():
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return 0.5, 0.5

    try:
        m._measure_rotation(Calibration(), where)
    except KeyboardInterrupt:
        pass
    assert w.moves == ["rotate_right"]


def test_go_home_walks_back_before_turning(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path)
    m.backs, m.body = 2, 90.0
    m.go_home()
    assert m.backs == 0 and abs(m.body) < 7.0  # 2 秒ずつ分けて 90° 戻る（行ったり来たりしない）
    assert len(w.moves) <= 5
    assert w.moves[:2] == ["forward", "forward"] and w.moves[2] == "rotate_left"


def test_gesture_trip_does_not_disable_legs(tmp_path):
    w = World([Person(0)], trip_on="clap")
    m = make(w, tmp_path)
    m.walk("clap", 1.0)
    assert m.legs_ok


def test_leg_trip_during_a_gesture_stops_walking(tmp_path):
    """手を振っている最中でも、体を支える脚が過負荷になったら、その後は歩かない。"""
    w = World([Person(0)], trip_on="wave", leg_trip_in_gesture=True)
    m = make(w, tmp_path)
    m.walk("wave", 2.5)
    assert not m.legs_ok
    assert not m.walk("backward") and "backward" not in w.moves


def test_trip_from_before_a_walk_is_not_blamed_on_the_legs(tmp_path):
    w = World([Person(0)])
    m = make(w, tmp_path)
    w.pending_trips.append("rail sag while idle")
    assert m.walk("backward")
    assert m.legs_ok


def view(w: World) -> float:
    """いまカメラの真ん中が向いている角度（体の正面が 0）。"""
    return w.body + w.yaw_sign * w.yaw


def test_turns_neck_toward_someone_off_to_the_side(tmp_path):
    w = World([Person(18)])
    m = make(w, tmp_path)
    m.wait_for_people()
    assert abs(view(w) - 18) < 8 and w.body == 0  # 首だけで向く


def test_turns_body_toward_someone_beyond_the_neck(tmp_path):
    w = World([Person(-50)])  # 首を振りきっても真ん中に来ない（首 ±25°）
    m = make(w, tmp_path, walking=True)
    m.wait_for_people()
    assert abs(view(w) + 50) < 12 and w.body < -10  # 体ごと向いた


def test_finds_people_outside_the_view_by_scanning(tmp_path):
    w = World([Person(45)])  # 正面からは見えない（画角 ±30°）
    m = make(w, tmp_path, walking=True)
    m.wait_for_people()
    assert abs(view(w) - 45) < 12 and w.t >= 6.0  # 6 秒見えなかったら首を振って探し、見つけて向いた


def test_does_not_fidget_when_people_are_nearly_centered(tmp_path):
    w = World([Person(3)])
    m = make(w, tmp_path)
    m.wait_for_people()
    assert w.yaw == 0 and w.body == 0


def test_does_not_reshoot_a_group_standing_off_to_the_side(tmp_path):
    """横にいた組を撮ったあと、その組のほうを向いたまま「いなくなるのを待つ」。

    先に正面へ戻ると、横の組が見えなくなって「もういない」と思い込み、見つけ直して撮り続けてしまう。
    """
    w = World([Person(40), Person(48)])
    m = make(w, tmp_path, max_back_steps=0)
    seen_while_waiting = []
    m.wait_until_gone = lambda: seen_while_waiting.append(len(m.look()[0]))
    m.session()
    assert len(list(tmp_path.glob("*.jpg"))) == 1
    assert seen_while_waiting == [2]  # 待っている間も、撮った 2 人が見えている
    assert abs(w.body) < 7 and w.yaw == 0  # 待ち終わったら正面へ戻る
