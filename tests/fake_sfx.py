#!/usr/bin/env python3
"""Stands in for engine/sfx_job.py in the server tests: same arguments, same stdout protocol, no models."""
import argparse
import json
import os
from pathlib import Path

ap = argparse.ArgumentParser()
for flag in ("--text-file", "--name", "--engine", "--out-dir", "--weights-dir", "--seconds", "--seed", "--steps", "--cfg", "--negative-file"):
    ap.add_argument(flag)
a = ap.parse_args()


def say(kind, payload):
    print(f"[voicestudio] {kind} " + (payload if isinstance(payload, str) else json.dumps(payload)), flush=True)


Path(a.out_dir, "args.json").write_text(json.dumps(vars(a)), encoding="utf-8")
say("progress", {"stage": "read", "done": 0, "total": 0})
say("progress", {"stage": "load", "done": 0, "total": 0})
steps = int(a.steps)
for i in (1, steps // 2, steps):
    say("progress", {"stage": "synth", "done": i, "total": steps})
say("progress", {"stage": "master", "done": 0, "total": 0})
Path(a.out_dir, "audio.m4a").write_bytes(b"\x00\x00\x00\x18ftypM4A fake sfx")
Path(a.out_dir, "report.json").write_text("{}", encoding="utf-8")
say("result", {"duration_sec": float(a.seconds), "stats": {"elapsed_sec": 2.0, "footprint_peak_gib": 8.0}, "warnings": [], "engine": a.engine})
