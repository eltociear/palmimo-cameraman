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
    assert args.mode == "run" and args.stamp is True and args.port == 8080


def test_every_choice_and_flag_parses():
    for name, p in MANIFEST["params"].items():
        for value in p.get("choices", []):
            assert getattr(main.parse_args(portal_argv({name: value})), name) == value
    assert main.parse_args(portal_argv({"stamp": False})).stamp is False
    for name, p in MANIFEST["params"].items():
        if p["type"] in ("int", "float"):
            main.parse_args(portal_argv({name: p["min"]}))
            main.parse_args(portal_argv({name: p["max"]}))


def test_only_top_level_keys_the_released_portal_knows():
    """実機の Portal（palmimo-devkit v0.1.5）が知っている項目だけを使う。

    thumbnail と tags は v0.1.5 より後に追加された項目で、v0.1.5 の検証では
    「知らない項目」として起動を拒まれる。
    """
    released = {"schema", "name", "description", "command", "url", "devices", "env", "params"}
    assert set(MANIFEST) <= released, set(MANIFEST) - released
