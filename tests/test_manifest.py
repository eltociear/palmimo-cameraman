"""palmimo.toml と main.py の引数がずれていないか（Portal が起動できなくなる事故を防ぐ）。"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import main

MANIFEST = tomllib.loads((Path(__file__).parent.parent / "palmimo.toml").read_text())


def portal_argv(overrides: dict | None = None) -> list[str]:
    """Portal と同じやり方で command に値を差し込む。"""
    params = MANIFEST["params"]
    values = {k: p.get("default") for k, p in params.items()} | (overrides or {})
    argv = []
    for item in MANIFEST["command"][2:]:
        name = item[1:-1] if item.startswith("{") and item.endswith("}") else None
        if name in params and params[name]["type"] == "bool":
            if values[name]:
                argv.append(params[name]["flag"])
            continue
        argv.append(re.sub(r"\{(\w+)\}", lambda m: "palmimo.local" if m[1] == "host" else str(values[m[1]]), item))
    return argv


def test_every_placeholder_is_declared():
    declared = set(MANIFEST["params"]) | {"host", "app_dir"}
    used = set(re.findall(r"\{(\w+)\}", " ".join(MANIFEST["command"]) + MANIFEST.get("url", "")))
    assert used <= declared


def test_defaults_parse():
    args = main.parse_args(portal_argv())
    assert args.mode == "run" and args.stamp is True and args.port == 8088


def test_every_choice_and_flag_parses():
    for name, p in MANIFEST["params"].items():
        for value in p.get("choices", []):
            assert getattr(main.parse_args(portal_argv({name: value})), name) == value
    # bool は true で flag、false で要素ごと消える
    assert main.parse_args(portal_argv({"stamp": False})).stamp is False
    assert main.parse_args(portal_argv({"hide_live": True})).live is False
    assert main.parse_args(portal_argv({"hide_live": False})).live is True
    assert main.parse_args(portal_argv({"debug": True})).debug is True
    assert main.parse_args(portal_argv({"debug": False})).debug is False
    for name, p in MANIFEST["params"].items():
        if p["type"] in ("int", "float"):
            main.parse_args(portal_argv({name: p["min"]}))
            main.parse_args(portal_argv({name: p["max"]}))


def test_only_top_level_keys_the_released_portal_knows():
    """実機の Portal（palmimo-devkit v0.1.5）が知っている項目に、アイコン（thumbnail）とカテゴリー（tags）だけを足す。

    どちらも v0.1.5 より後に追加された項目。Palmimo Apps のページに要るので入れる
    （仕様: 古い Portal で入れられなければ Portal を更新する）。
    """
    released = {"schema", "name", "description", "command", "url", "devices", "env", "params"}
    assert set(MANIFEST) <= released | {"thumbnail", "tags"}, set(MANIFEST) - released


def test_tags_follow_the_spec():
    """仕様: 8 個まで、1〜32 文字、ドットなし、大文字小文字だけ違う重複なし。"""
    tags = MANIFEST["tags"]
    assert 1 <= len(tags) <= 8
    assert all(1 <= len(t) <= 32 and "." not in t and t == t.strip() for t in tags)
    assert len({t.lower() for t in tags}) == len(tags)


def test_thumbnail_is_a_valid_emoji():
    """仕様: 絵文字は 1〜16 コードポイントで ASCII を含まない（画像の拡張子でもない）。"""
    t = MANIFEST["thumbnail"]
    assert 1 <= len(t) <= 16 and all(ord(c) > 127 for c in t)
    assert not t.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))


def test_default_port_does_not_collide_with_the_devkit():
    """80/8080 は Portal、8765 は MCP サーバー、8000 は teleop が使う。"""
    assert MANIFEST["params"]["port"]["default"] not in main.RESERVED_PORTS
    assert main.parse_args([]).port not in main.RESERVED_PORTS


def test_manifest_matches_the_spec_details():
    """v0.1.5 の仕様（doc/reference/app-manifest.md）の細かい決まり。"""
    assert re.fullmatch(r"[a-z][a-z0-9-]{0,39}", MANIFEST["name"])
    assert 1 <= len(MANIFEST["description"]) <= 200
    assert set(MANIFEST["devices"]) <= {"camera", "audio", "motor_display"}
    assert MANIFEST["url"].startswith("http://")
    extra = {"string": {"pattern", "max_length"}, "int": {"min", "max"}, "float": {"min", "max"},
             "enum": {"choices"}, "bool": {"flag"}}
    for name, p in MANIFEST["params"].items():
        assert re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name)
        assert set(p) <= {"type", "default", "description"} | extra[p["type"]], name
        assert "default" in p, f"{name} に既定値がないと、Portal で毎回入力が必要になる"
        if p["type"] == "int":
            assert type(p["default"]) is int and p["min"] <= p["default"] <= p["max"]
        if p["type"] == "float":
            assert type(p["default"]) is float and p["min"] <= p["default"] <= p["max"]
        if p["type"] == "bool":
            assert f"{{{name}}}" in MANIFEST["command"], f"{name} は要素まるごとで使う"


def test_speech_engine_is_importable_the_way_the_sdk_imports_it():
    """SDK 0.1.5 は `from piper import PiperVoice` で音声合成を読み込む。

    piper-plus 2.x ではモジュール名が piper_plus に変わり、onnxruntime も入らず、声が出なくなる。
    """
    import importlib
    import importlib.metadata as md

    importlib.import_module("onnxruntime")
    assert hasattr(importlib.import_module("piper"), "PiperVoice")
    assert hasattr(importlib.import_module("piper.download"), "find_voice")
    assert md.version("piper-plus").startswith("1.")


def test_bundled_nltk_data_satisfies_the_sdk_without_downloading(tmp_path):
    """同梱の NLTK データだけで、SDK の日本語の声の準備（英語の読みのデータの確認）が通る。

    ダウンロードは一切させない（fetch=False）。空のキャッシュ・空の HOME の別プロセスで確かめる。
    """
    import hashlib
    import os
    import subprocess
    import sys

    from palmimo_sdk.io.tts import piper as sdk_piper

    for archive, (_, _, sha256, _) in sdk_piper._NLTK_RESOURCES.items():
        data = (main.NLTK_DIR / archive).read_bytes()
        assert hashlib.sha256(data).hexdigest() == sha256, archive  # SDK が固定しているのと同じファイル

    env = {k: v for k, v in os.environ.items() if k not in ("NLTK_DATA",)}
    env.update(HOME=str(tmp_path), XDG_CACHE_HOME=str(tmp_path / "cache"))
    code = (
        "import main; main.use_bundled_nltk_data();"
        "from palmimo_sdk.io.tts.piper import ensure_nltk_data; ensure_nltk_data(fetch=False);"
        "import g2p_en; print('ok')"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]
    assert "Downloading" not in r.stdout + r.stderr  # g2p_en も読み込み時にダウンロードしない


def test_translations_cover_declared_fields_only():
    """palmimo.toml.i18n.json: 英語は説明・環境変数・パラメーターを全部、キーは宣言したものだけ（仕様: 1 つ 200 文字まで）。"""
    import json

    i18n = json.loads((Path(__file__).resolve().parent.parent / "palmimo.toml.i18n.json").read_text())
    assert i18n["schema"] == 1
    declared = ({"description"} | {f"env.{k}" for k in MANIFEST.get("env", {})}
                | {f"params.{k}" for k in MANIFEST["params"]} | {f"tags.{t.lower()}" for t in MANIFEST.get("tags", [])})
    for locale, texts in i18n["translations"].items():
        assert set(texts) <= declared, (locale, set(texts) - declared)
        assert all(0 < len(v.strip()) and len(v) <= 200 for v in texts.values())
    assert declared - {k for k in declared if k.startswith("tags.")} == set(i18n["translations"]["en"])
