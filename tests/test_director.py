"""ポーズ撮り・講評・AI の演出（OpenAI はにせものの client で代用。通信しない）。"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np

import lines as L
from calibration import Calibration
from cameraman import Cameraman
from director import Director, review_offline
from tests.sim import Person, World, args


class FakeClient:
    """client.chat.completions.create だけある、にせの OpenAI。answers を順に返す。"""

    def __init__(self, *answers, delay: float = 0.0, refusal: str | None = None):
        self.answers = list(answers)
        self.delay = delay
        self.refusal = refusal
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.requests.append(kw)
        answer = self.answers.pop(0) if self.answers else {}  # 頼まれた順に答えを決める（並行でも入れ違わない）
        if self.delay:
            time.sleep(self.delay)
        if isinstance(answer, Exception):
            raise answer
        text = None if self.refusal else json.dumps(answer, ensure_ascii=False)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, refusal=self.refusal))])


def make(world: World, tmp_path, director=None, **over) -> Cameraman:
    cal = Calibration(hfov=world.hfov, vfov=world.vfov, yaw_sign=world.yaw_sign, pitch_sign=world.pitch_sign,
                      rotate_sign=world.rotate_sign, rotate_deg_per_s=world.rotate_rate)
    return Cameraman(world, world, world, tmp_path, args(**over), cal, clock=world.clock, director=director)


FRAME = np.zeros((720, 1280, 3), np.uint8)


def test_pose_shots_offline_take_several_photos_with_poses(tmp_path):
    w = World([Person(-3, smile=0.9), Person(3, smile=0.9)])
    m = make(w, tmp_path, shots=3)
    assert m.compose()
    shots = m.photo_session()
    assert len(shots) == 3 and len(list(tmp_path.glob("*.jpg"))) == 3
    assert L.POSES[0] in w.said and L.POSES[1] in w.said
    assert L.shots_done(3) in w.said
    reviews = [t for t in w.said if t in (L.REVIEW_SMILE_BIG, L.REVIEW_EYES_ALL, L.REVIEW_CENTERED, L.REVIEW_BRIGHT,
                                          *L.REVIEW_ANY)]
    assert len(reviews) == 3 and len(set(reviews)) == 3  # 同じ講評をくり返さない
    assert any(t.startswith("みんな") or "一枚" in t or "まん中" in t or "明る" in t for t in w.said)  # 講評


def test_pose_shot_does_not_wait_for_smiles(tmp_path):
    """変顔やびっくり顔を頼んだのに、笑うまで待って時間切れにならない。"""
    w = World([Person(0, smile=0.0)])
    m = make(w, tmp_path, shots=2, smile_timeout=30.0)
    assert m.compose()
    t0 = w.t
    m.shoot()  # 1 枚目は笑顔を待つ（30 秒で時間切れ）
    first = w.t - t0
    t1 = w.t
    m.shoot(pose=L.POSES[2])
    assert w.t - t1 < first - 20


def test_pose_shots_stop_when_the_group_left(tmp_path):
    w = World([Person(0, smile=0.9)])
    m = make(w, tmp_path, shots=4)
    assert m.compose()
    orig = m.celebrate

    def leave(shot):
        orig(shot)
        w.people.clear()

    m.celebrate = leave
    assert len(m.photo_session()) == 1


def test_ai_pose_and_review_are_spoken_and_drive_the_next_pose(tmp_path):
    client = FakeClient({"advice": "みんなで指でハートを作ってみて", "smile": True},
                        {"good_point": "ハートがそろってかわいい", "next_pose": "つぎは手をつないでみて"},
                        {"good_point": "なかよしな感じが出てる", "next_pose": "つぎは上を見てみて"})
    d = Director("韓国風のおしゃれな写真", client=client)
    w = World([Person(-3, smile=0.9), Person(3, smile=0.9)])
    m = make(w, tmp_path, director=d, shots=2)
    assert m.compose()
    m.photo_session()
    said = w.said
    assert said.index("みんなで指でハートを作ってみて") < said.index("ハートがそろってかわいい") < said.index(
        "つぎは手をつないでみて") < said.index("なかよしな感じが出てる")
    req = client.requests[0]
    assert req["model"] == "gpt-5.4-mini" and req["reasoning_effort"] == "low"
    assert req["response_format"]["json_schema"]["strict"] is True
    assert req["messages"][0]["role"] == "system"
    assert "韓国風" in req["messages"][1]["content"][1]["text"]
    assert req["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_slow_or_failing_ai_falls_back_and_is_switched_off(tmp_path):
    slow = Director("", client=FakeClient({"advice": "おそい"}, delay=1.0), timeout=0.1)
    assert slow.pose(FRAME, 2) is None
    broken = Director("", client=FakeClient(RuntimeError("401"), RuntimeError("401"), RuntimeError("401")))
    for _ in range(3):
        assert broken.review(FRAME, 2) is None
    assert not broken.enabled  # 3 回続けて失敗したら、もう頼まない（毎回 10 秒待たせない）


def test_ai_refusal_or_long_answer_is_not_spoken():
    assert Director("", client=FakeClient({"advice": "x"}, refusal="I can't help with that.")).pose(FRAME, 1) is None
    assert Director("", client=FakeClient({"advice": "あ" * 80})).pose(FRAME, 1) is None


def test_no_key_means_no_ai(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert not Director("なんでも").enabled


def test_offline_review_picks_something_true():
    assert review_offline(3, 0.9, 0, 128, 0.2).good_point == L.REVIEW_SMILE_BIG
    assert review_offline(3, 0.3, 0, 128, 0.2).good_point == L.REVIEW_EYES_ALL
    assert review_offline(1, 0.3, 0, 128, 0.01).good_point == L.REVIEW_CENTERED
    assert review_offline(1, 0.3, 1, 60, 0.3).good_point == L.REVIEW_ANY[0]
    used = {L.REVIEW_SMILE_BIG}
    assert review_offline(3, 0.9, 1, 60, 0.3, used).good_point == L.REVIEW_ANY[0]


def test_real_sdk_builds_the_request_and_parses_the_answer():
    """本物の openai SDK で、リクエストの組み立てと答えの読み取りが通る（ローカルのにせサーバー相手）。"""
    import http.server
    import threading

    import openai

    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            seen["path"] = self.path
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps({
                "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": seen["body"]["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "refusal": None,
                    "content": json.dumps({"advice": "みんなでピースしてみて", "smile": True})}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = openai.OpenAI(api_key="test", base_url=f"http://127.0.0.1:{srv.server_port}/v1", max_retries=0)
        assert Director("", client=client).pose(FRAME, 2).advice == "みんなでピースしてみて"
        # 考えないモデル（gpt-4.1 など）には reasoning_effort を送らない（送ると断られる）
        assert Director("", model="gpt-4.1-mini", client=client).pose(FRAME, 2).smile is True
    finally:
        srv.shutdown()
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer test"
    body = seen["body"]
    assert body["model"] == "gpt-4.1-mini" and "reasoning_effort" not in body
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["name"] == "pose" and fmt["json_schema"]["strict"]
    assert body["messages"][1]["content"][0]["type"] == "image_url"


def test_model_choice_reaches_the_request():
    client = FakeClient({"advice": "ピースして", "smile": True})
    Director("", model="gpt-5.5", client=client).pose(FRAME, 1)
    assert client.requests[0]["model"] == "gpt-5.5" and client.requests[0]["reasoning_effort"] == "low"
    assert Director("", model="  ").model == "gpt-5.4-mini"


def test_robot_keeps_running_while_ai_thinks(tmp_path):
    """AI の答えを待つ間も robot.run を回す（止まった顔・止まった制御にならない）。"""
    client = FakeClient({"advice": "ピースして"}, {"good_point": "いい感じだね", "next_pose": "つぎはピースして"},
                        delay=0.3)
    d = Director("", client=client)
    w = World([Person(0, smile=0.9)])
    m = make(w, tmp_path, director=d)
    assert m.compose()
    shot = m.shoot()
    job = d.start_review(shot.frame, 1)
    runs = []
    orig = w.run
    w.run = lambda *a, **k: (runs.append(1), orig(*a, **k))[1]
    review = m.review(shot, job)
    assert review.good_point == "いい感じだね" and len(runs) > 0


def test_ai_starts_thinking_early(tmp_path):
    """ポーズは構図を直している間に、講評は拍手している間に、AI に頼み始める（人を待たせない）。"""
    client = FakeClient({"advice": "みんなで手をふってみて"},
                        {"good_point": "なかよしだね", "next_pose": "つぎはピースして"})
    asked_at = []
    orig = client.create
    w = World([Person(-3, smile=0.9), Person(3, smile=0.9)])

    def create(**kw):
        asked_at.append(list(w.said))
        return orig(**kw)

    client.chat.completions.create = create
    m = make(w, tmp_path, director=Director("", client=client), shots=1)
    assert m.compose()
    m.photo_session()
    assert L.READY not in asked_at[0]  # ポーズの相談は「いくよー」より前（構図合わせ中）
    assert not any("撮れたよ" in t for t in asked_at[1])  # 講評の相談はシャッターの直後（お祝いと拍手より前）
    assert "みんなで手をふってみて" in w.said and "なかよしだね" in w.said


def test_abandoned_ai_job_counts_once_and_late_answers_are_ignored():
    d = Director("", client=FakeClient({"advice": "おそい"}, delay=0.3), timeout=0.05)
    job = d.start_pose(FRAME, 1)
    assert job.wait() is None and d.failures == 1
    time.sleep(0.4)
    assert job.take() is None and d.failures == 1


def test_gallery_album_groups_pose_shots_and_shows_reviews(tmp_path):
    import json as _json
    import urllib.request

    from gallery import serve

    w = World([Person(-3, smile=0.9), Person(3, smile=0.9)])
    m = make(w, tmp_path, shots=2)
    assert m.compose()
    m.photo_session()
    assert m.compose()
    m.photo_session()
    srv = serve(tmp_path, 0, "http://x/")
    try:
        port = srv.server_address[1]
        album = _json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/album.json").read())
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
    finally:
        srv.shutdown()
    assert len(album) == 4
    groups = [p["group"] for p in album]
    assert groups[0] == groups[1] != groups[2] == groups[3]  # 新しい組から、2 枚ずつ
    assert all(p["caption"] for p in album)
    assert album[0]["pose"] == L.POSES[0] and album[1]["pose"] == ""
    assert "textContent" in page and "innerHTML" not in page  # AI のひとことを HTML として入れない


def test_purge_removes_notes(tmp_path):
    import os

    import photo

    p = photo.save(FRAME, tmp_path)
    photo.write_note(p, caption="x")
    old = time.time() - 7200
    os.utime(p, (old, old))
    assert photo.purge(tmp_path, 1) == 1 and not photo.note_path(p).exists()


def test_ai_cool_pose_does_not_wait_for_smiles(tmp_path):
    """AI が「クールにきめて」と言ったのに、笑うまで待って「もっと笑って」と言わない。"""
    client = FakeClient({"advice": "クールにきめてみて", "smile": False}, {"good_point": "かっこいい"})
    w = World([Person(0, smile=0.0)])
    m = make(w, tmp_path, director=Director("", client=client), shots=1, smile_timeout=30.0)
    assert m.compose()
    t0 = w.t
    m.photo_session()
    assert "クールにきめてみて" in w.said and L.MORE_SMILE not in w.said
    assert w.t - t0 < 30


def test_ai_pose_without_smile_field_still_waits_for_smiles():
    from director import _parse_pose

    assert _parse_pose({"advice": "ピースして"}).smile is True
    assert _parse_pose({"advice": "クールに", "smile": False}).smile is False
    assert _parse_pose({"advice": ""}) is None
