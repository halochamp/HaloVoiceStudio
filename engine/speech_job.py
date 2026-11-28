#!/usr/bin/env python3
"""ONE HaloVoiceStudio speech job: text -> pieces -> a voice model -> spliced, loudness-mastered m4a.

Run it with the speech env's python (pythainlp, numpy, soundfile, ffmpeg on PATH).  The voice model runs in its own worker
process (worker_f5.py in this env, worker_omni.py in the omnivoice env, worker_confucius4.py in the confucius4 env), so exactly one model is in memory and it leaves RAM when the
job ends.  textprep.py / audio.py carry the text-preparation and audio-mastering logic.

    speech_job.py --text-file script.txt --name script.txt --engine omnivoice --voice default --speed 1.0 --out-dir outputs/<id>
                  --voices-dir voices --f5-dir ~/Models/AudioStudio/f5-th-v2 --omni-python <omnivoice python> --omni-dir ~/Models/AudioStudio/omnivoice
                  [--quality fast|balanced (f5)] [--design "female, young adult" --seed 7]
                  [--c4-python <confucius4 python> --c4-model <repo id or folder of the Confucius4 MLX weights>]   (engine confucius4)

stdout protocol (one line each; everything else is the log):
    [voicestudio] progress {"stage": read|plan|synth|master, "done": n, "total": n}
    [voicestudio] result {"duration_sec": ..., "stats": {...}, "warnings": [...], "engine": ...}
    [voicestudio] ERROR <one line>
Exit 0 done, 2 refused (bad input / missing file), 143 cancelled by SIGTERM, 1 anything else.

Single take per piece (retried while a piece collapses to near-silence).  the earlier pipeline's multi-take pace-outlier selection is NOT copied yet.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import signal
import subprocess
import sys
import time
import traceback
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audio  # noqa: E402
import textprep  # noqa: E402

CANCEL = {"flag": False}
PRESETS = {  # engine/quality -> (nfe, cfg, extra silent retakes)
    "f5-fast": (16, 2.0, 1), "f5-balanced": (32, 2.5, 2), "omnivoice": (32, 2.0, 1),
    "confucius4": (0, 0.0, 1),   # no nfe / cfg / speed controls (the worker ignores them); one silent retake like OmniVoice
}
REF_SECONDS = (2.0, 8.0)  # F5 reference clip length accepted by F5 (and kept for OmniVoice, as the earlier pipeline did)
DESIGN_ANCHOR = {"th": "สวัสดีครับ วันนี้เรามาคุยกันเรื่องการออมเงินกันนะครับ", "en": "Hello, today we are going to talk about saving money."}
SILENT_RETRY_ERROR = "A piece stayed silent after retries"


class Refused(Exception):
    pass


def say(kind: str, payload) -> None:
    print(f"[voicestudio] {kind} " + (payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)), flush=True)


class Worker:
    """One JSON-lines subprocess; every request gets exactly one reply (stderr goes to the job log)."""

    def __init__(self, argv: list[str]):
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr.fileno() if sys.stderr else None,
                                     text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"})

    def call(self, request: dict, timeout: float = 600) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        deadline = time.monotonic() + timeout
        while True:
            if CANCEL["flag"]:
                raise KeyboardInterrupt
            ready, _, _ = select.select([self.proc.stdout], [], [], 0.5)
            if ready:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"the voice worker exited (code {self.proc.poll()}); see run.log")
                return json.loads(line)
            if time.monotonic() > deadline:
                raise RuntimeError("the voice worker did not answer in time")

    def close(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin and not CANCEL["flag"]:  # a cancelled job does not wait for the piece in flight
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
        if self.proc.poll() is None:   # SIGTERM first so the worker can clean up after itself (Confucius4's temp folder), then SIGKILL
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def validate_reference(wav_path: Path, text: str) -> str | None:
    """None when the clip can be a reference, else a one-line reason (the rules F5 needs: mono 16/32-bit WAV of 2-8 s + a transcript)."""
    if not text.strip():
        return "A transcript that matches the audio in the clip is required"
    try:
        with wave.open(str(wav_path), "rb") as clip:
            seconds = clip.getnframes() / float(clip.getframerate())
            if clip.getnchannels() != 1 or clip.getsampwidth() not in (2, 4):
                return "The clip must be a mono 16-bit WAV"
    except (wave.Error, OSError, EOFError):
        return "Could not read the WAV file"
    if not REF_SECONDS[0] <= seconds <= REF_SECONDS[1]:
        return f"The clip must be {REF_SECONDS[0]:.0f}-{REF_SECONDS[1]:.0f} seconds long (got {seconds:.1f})"
    return None


def resolve_voice(voices_dir: Path, voice: str) -> dict:
    folder = voices_dir / voice
    wav_path, txt_path = folder / "ref_voice.wav", folder / "ref_voice.txt"
    try:
        text = txt_path.read_text(encoding="utf-8").strip()
    except OSError:
        raise Refused(f"Voice '{voice}' has no reference clip in {folder}") from None
    if not wav_path.is_file():
        raise Refused(f"Voice '{voice}' has no reference clip in {folder}")
    problem = validate_reference(wav_path, text)
    if problem:
        raise Refused(f"Voice '{voice}': {problem}")
    return {"ref_wav": str(wav_path), "ref_text": text}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--name", default="script.txt")
    ap.add_argument("--engine", required=True, choices=("omnivoice", "f5", "confucius4"))
    ap.add_argument("--quality", default="balanced", choices=("fast", "balanced"))
    ap.add_argument("--voice", default="default")
    ap.add_argument("--design", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=None, help="0.8-1.2; default 1.15 for omnivoice, 1.0 for f5")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--voices-dir", required=True)
    ap.add_argument("--f5-dir", required=True)
    ap.add_argument("--omni-python", required=True)
    ap.add_argument("--omni-dir", required=True)
    ap.add_argument("--c4-python", default="")
    ap.add_argument("--c4-model", default="mlx-community/Confucius4-TTS-mlx-int8")
    ap.add_argument("--glossary", default="")
    args = ap.parse_args()
    started = time.monotonic()
    omni = args.engine == "omnivoice"
    c4 = args.engine == "confucius4"
    if args.speed is None:
        args.speed = 1.15 if omni else 1.0   # owner 2026-11-21 (see server.py ENGINE_DEFAULT_SPEED)
    if c4:
        args.speed = 1.0                     # Confucius4 has no speed control
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "pieces"
    work.mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: CANCEL.update(flag=True))

    worker: Worker | None = None
    try:
        say("progress", {"stage": "read", "done": 0, "total": 0})
        raw = Path(args.text_file).read_bytes()
        text = next((raw.decode(enc) for enc in ("utf-8-sig", "cp874") if _decodes(raw, enc)), raw.decode("utf-8", errors="replace"))
        paragraphs, clean_counts = textprep.clean_document(text, markdown=Path(args.name).suffix.casefold() in {".md", ".markdown"})
        if not paragraphs:
            raise Refused("No speakable text was found in this file")
        thai, latin = textprep.language_mix(paragraphs)
        if latin > thai and args.engine == "f5":  # OmniVoice (and Confucius4) read English themselves; F5 cannot
            raise Refused("This text is mostly English: the Thai F5 voice cannot read English. Use the OmniVoice engine, or translate it to Thai first")
        warnings: list[str] = []
        if clean_counts.get("code_blocks"):
            warnings.append(f"Skipped {clean_counts['code_blocks']} code block(s)")
        if clean_counts.get("urls"):
            warnings.append(f"Removed {clean_counts['urls']} link(s)")

        design = args.design.strip() if omni else ""
        if args.design.strip() and not omni:
            warnings.append(f"Voice design needs OmniVoice; the {args.engine} engine used the chosen voice instead")
        voice = None if design else resolve_voice(Path(args.voices_dir), args.voice)

        glossary = {}
        if args.glossary and Path(args.glossary).is_file():
            try:
                glossary = json.loads(Path(args.glossary).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                warnings.append("glossary.json could not be read and was ignored")
        say("progress", {"stage": "plan", "done": 0, "total": len(paragraphs)})
        # Confucius4 takes whole paragraphs like OmniVoice (its own splitter cuts at . ? ! ; :), so it shares OmniVoice's piece planning
        pieces, prep = textprep.plan_pieces(paragraphs, "f5" if args.engine == "f5" else "omnivoice", glossary)
        if args.engine == "f5" and prep.get("terms"):
            warnings.append(f"{prep['terms']} English word(s) were left as written: the Thai voice may mispronounce them (add them to glossary.json)")
        say("progress", {"stage": "plan", "done": len(paragraphs), "total": len(paragraphs)})

        preset = PRESETS[f"f5-{args.quality}" if args.engine == "f5" else args.engine]
        nfe, cfg, retries = preset
        if omni:
            worker = Worker([args.omni_python, str(HERE / "worker_omni.py"), args.omni_dir])
            if design:
                lang = "th" if thai >= latin else "en"
                loaded = worker.call({"cmd": "load", "design": design, "seed": args.seed, "anchor": DESIGN_ANCHOR[lang],
                                      "anchor_out": str(work / "anchor.wav"), "language": "English" if lang == "en" else None}, timeout=900)
            else:
                loaded = worker.call({"cmd": "load", **voice}, timeout=900)
        elif c4:
            if not args.c4_python:
                raise Refused("The Confucius4 engine needs --c4-python (the confucius4 uv env python)")
            worker = Worker([args.c4_python, str(HERE / "worker_confucius4.py"), args.c4_model])
            loaded = worker.call({"cmd": "load", **voice}, timeout=900)
        else:
            worker = Worker([sys.executable, str(HERE / "worker_f5.py"), args.f5_dir])
            loaded = worker.call({"cmd": "load", **voice}, timeout=900)
        if not loaded.get("ok"):
            raise Refused(f"The voice model could not start: {loaded.get('error')}")

        wavs: list[str] = []
        silent = 0
        for i, piece in enumerate(pieces, 1):
            path = work / f"piece_{i:04d}.wav"
            for attempt in range(retries + 1):
                request = {"cmd": "synth", "text": piece["text"], "out": str(path), "nfe": nfe, "cfg": cfg, "speed": args.speed}
                if piece["language"]:
                    request["language"] = piece["language"]
                reply = worker.call(request)
                if not reply.get("ok"):
                    raise RuntimeError(f"synthesis failed: {reply.get('error')}")
                if reply["peak"] >= audio._SILENCE_PEAK:
                    break
            else:
                silent += 1
                warnings.append(f"{SILENT_RETRY_ERROR}: {piece['text'][:30]}")
            wavs.append(str(path))
            say("progress", {"stage": "synth", "done": i, "total": len(pieces)})
        worker.close()
        worker = None

        say("progress", {"stage": "master", "done": 0, "total": 0})
        assembled = work / "assembled.wav"
        if len(wavs) == 1:
            assembled = Path(wavs[0])
        else:
            audio._concat_wavs([Path(w).read_bytes() for w in wavs], assembled, pause_ms=[textprep.pause_for(p["boundary"]) for p in pieces[:-1]])
        loudness = audio.master_to_m4a(assembled, out_dir / "audio.m4a")
        duration = audio.wav_duration(assembled)
        stats = {"pieces": len(pieces), "chars": sum(len(p["text"]) for p in pieces), "silent_pieces": silent, "prep": prep,
                 "duration_sec": round(duration, 1), "elapsed_sec": round(time.monotonic() - started, 1), "loudness": loudness}
        (out_dir / "report.json").write_text(json.dumps({
            "name": args.name, "engine": args.engine, "quality": args.quality if args.engine == "f5" else None, "voice": args.voice if not design else None,
            "design": design or None, "seed": args.seed if design else None, "speed": args.speed, "nfe": nfe, "cfg": cfg, "stats": stats,
            "warnings": warnings, "clean": clean_counts, "pieces": [{"text": p["text"], "boundary": p["boundary"], "language": p["language"]} for p in pieces],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        for w in work.glob("*.wav"):
            w.unlink()
        work.rmdir()
        say("result", {"duration_sec": round(duration, 2), "stats": stats, "warnings": warnings, "engine": args.engine})
        return 0
    except KeyboardInterrupt:
        say("ERROR", "cancelled")
        return 143
    except Refused as exc:
        say("ERROR", str(exc).replace("\n", " ")[:400])
        return 2
    except Exception as exc:  # noqa: BLE001 - the server shows the one-line reason and keeps the traceback in run.log
        traceback.print_exc()
        say("ERROR", f"{type(exc).__name__}: {exc}"[:400])
        return 1
    finally:
        if worker is not None:
            worker.close()


def _decodes(raw: bytes, encoding: str) -> bool:
    try:
        raw.decode(encoding)
        return True
    except UnicodeDecodeError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
