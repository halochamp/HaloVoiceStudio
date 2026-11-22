#!/usr/bin/env python3
"""Stands in for engine/music_job.py in the server tests: same arguments, same stdout protocol, no models.
FAKE_MODE: ok (default) | fail | refuse
"""
import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
for flag in ("--text-file", "--name", "--engine", "--out-dir", "--weights-dir", "--run-dir", "--seconds", "--seed", "--language", "--lyrics-file"):
    ap.add_argument(flag)
ap.add_argument("--no-lm", action="store_true")
ap.add_argument("--bits", type=int, default=32)
a = ap.parse_args()
mode = os.environ.get("FAKE_MODE", "ok")


def say(kind, payload):
    print(f"[voicestudio] {kind} " + (payload if isinstance(payload, str) else json.dumps(payload)), flush=True)


Path(a.out_dir, "args.json").write_text(json.dumps({**vars(a), "cache_mib": os.environ.get("VOICESTUDIO_ACE_CACHE_MIB")}), encoding="utf-8")
say("progress", {"stage": "read", "done": 0, "total": 0})
say("progress", {"stage": "load", "done": 0, "total": 0})
if mode == "refuse":
    say("ERROR", "ACE-Step weights are incomplete: fake")
    sys.exit(2)
for pct in (0, 40, 80):
    say("progress", {"stage": "synth", "done": pct, "total": 100})
if mode == "fail":
    print("Traceback (most recent call last): boom", flush=True)
    sys.exit(1)
say("progress", {"stage": "master", "done": 0, "total": 0})
Path(a.out_dir, "audio.m4a").write_bytes(b"\x00\x00\x00\x18ftypM4A fake music")
Path(a.out_dir, "report.json").write_text("{}", encoding="utf-8")
say("result", {"duration_sec": float(a.seconds), "stats": {"elapsed_sec": 3.0, "footprint_peak_gib": 9.9}, "warnings": [], "engine": a.engine})
