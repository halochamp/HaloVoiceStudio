#!/usr/bin/env python3
"""Stands in for voice_runner.py in the server tests: same arguments, same stdout protocol, no models.
FAKE_MODE: ok (default) | fail | slow (waits for SIGTERM) | refuse (exit 2 with a readable reason) | english-f5
"""
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
for flag in ("--text-file", "--name", "--engine", "--quality", "--voice", "--design", "--seed", "--speed", "--out-dir", "--voices-dir", "--f5-dir",
             "--omni-python", "--omni-dir", "--c4-python", "--c4-model", "--glossary"):
    ap.add_argument(flag)
a = ap.parse_args()
mode = os.environ.get("FAKE_MODE", "ok")


def say(kind, payload):
    print(f"[voicestudio] {kind} " + (payload if isinstance(payload, str) else json.dumps(payload)), flush=True)


text = Path(a.text_file).read_text(encoding="utf-8")
Path(a.out_dir, "args.json").write_text(json.dumps(vars(a)), encoding="utf-8")
say("progress", {"stage": "read", "done": 0, "total": 0})
say("progress", {"stage": "plan", "done": 0, "total": 3})
if mode == "refuse":
    say("ERROR", "This file is mostly English — the Thai F5 voice cannot read English.")
    sys.exit(2)
if mode == "slow":
    signal.signal(signal.SIGTERM, lambda *_: (say("ERROR", "cancelled"), sys.exit(143)))
    say("progress", {"stage": "synth", "done": 1, "total": 3})
    time.sleep(60)
for i in range(1, 4):
    say("progress", {"stage": "synth", "done": i, "total": 3})
    if mode == "fail" and i == 2:
        print("Traceback (most recent call last): boom", flush=True)
        sys.exit(1)
say("progress", {"stage": "master", "done": 0, "total": 0})
Path(a.out_dir, "audio.m4a").write_bytes(b"\x00\x00\x00\x18ftypM4A fake" + text.encode())
Path(a.out_dir, "report.json").write_text("{}", encoding="utf-8")
say("result", {"duration_sec": 1.5, "stats": {"elapsed_sec": 0.2, "pieces": 3}, "warnings": ["fake warning"], "engine": a.engine})
