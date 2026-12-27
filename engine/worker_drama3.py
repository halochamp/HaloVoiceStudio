#!/usr/bin/env python3
"""Drama-3 Thai Max (SanookAi / Fish Audio Drama 3 GGUF on audio.cpp v0.9.7 Metal) worker for HaloVoiceStudio.

JSON-lines protocol on stdin/stdout (identical to worker_omni.py):
  {"cmd": "load", "ref_wav": path?, "ref_text": str?}
  {"cmd": "synth", "text": str, "out": path, "seed": int?, ...}
      -> {"ok": true, "duration": seconds, "peak": int16_peak, "seed": int}
  {"cmd": "quit"}

Runs with pure Python stdlib (no extra conda/uv env required). Normalizes Thai numbers, units, and
homographs via ``<drama3_dir>/scripts/v2_core/thai_frontend.py`` (preserving inline ``[...]`` emotion
tags and ``<|speaker:N|>`` speaker tags), then invokes ``<drama3_dir>/bin/audiocpp_cli --backend metal``.

Measured on Apple M5 Pro (48 GB):
  - Speed: 1.45x - 1.87x realtime (44.1 kHz mono 16-bit WAV)
  - Peak RAM: about 12 GiB with the Max edition (the smaller editions need about the size of their file)
  - Licence: Fish Audio Community License v1.0 (free commercial < USD 500k/yr; show "Built with Fish Audio")
"""
from __future__ import annotations

import array
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
import wave
from pathlib import Path

DEFAULT_DIR = Path.home() / "Models" / "AudioStudio" / "drama3-thai"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import drama3_edition  # noqa: E402  (the edition the user chose in the Models window; read again at every start)

MODEL_FILENAME = drama3_edition.filename()

_ACTIVE_PROC: subprocess.Popen | None = None


def _reply(channel, payload: dict) -> None:
    channel.write(json.dumps(payload, ensure_ascii=False) + "\n")
    channel.flush()


def _handle_sigterm(*_args) -> None:
    global _ACTIVE_PROC
    proc = _ACTIVE_PROC
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    raise SystemExit(143)


def _load_frontend(drama3_dir: Path):
    fe_dir = drama3_dir / "scripts" / "v2_core"
    fe_py = fe_dir / "thai_frontend.py"
    if not fe_py.is_file():
        return None
    if str(fe_dir) not in sys.path:
        sys.path.insert(0, str(fe_dir))
    try:
        import thai_frontend  # type: ignore
        return getattr(thai_frontend, "normalize_for_drama3", None)
    except Exception as exc:
        print(f"worker_drama3: thai_frontend import failed ({type(exc).__name__}: {exc}); using raw text", file=sys.stderr, flush=True)
        return None


def _wav_stats(wav_path: Path) -> tuple[float, int]:
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        nframes = w.getnframes()
        width = w.getsampwidth()
        raw = w.readframes(nframes)
    duration = nframes / float(sr) if sr else 0.0
    if width == 2 and raw:
        samples = array.array("h")
        samples.frombytes(raw)
        if sys.byteorder == "big":
            samples.byteswap()
        peak = max(abs(min(samples)), abs(max(samples)))
    else:
        peak = 0
    return duration, int(peak)


def main() -> int:
    global _ACTIVE_PROC
    signal.signal(signal.SIGTERM, _handle_sigterm)

    drama3_dir = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 and sys.argv[1] else DEFAULT_DIR
    cli = drama3_dir / "bin" / "audiocpp_cli"
    model = drama3_dir / MODEL_FILENAME

    # Reserve original stdout for JSON-lines protocol; redirect print() to stderr.
    proto_out = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1, encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    normalize_fn = None
    ref_wav = ""
    ref_text = ""

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            _reply(proto_out, {"ok": False, "error": f"bad json: {exc}"})
            continue
        cmd = req.get("cmd")
        if cmd == "quit":
            _reply(proto_out, {"ok": True})
            return 0
        if cmd == "load":
            if not cli.is_file():
                _reply(proto_out, {"ok": False, "error": f"audiocpp_cli not found: {cli}"})
                continue
            if not model.is_file():
                _reply(proto_out, {"ok": False, "error": f"Drama-3 Thai Max GGUF not found: {model}"})
                continue
            ref_wav = str(req.get("ref_wav") or "").strip()
            ref_text = str(req.get("ref_text") or "").strip()
            normalize_fn = _load_frontend(drama3_dir)
            _reply(proto_out, {"ok": True, "frontend": normalize_fn is not None})
            continue
        if cmd == "synth":
            try:
                text = str(req.get("text") or "").strip()
                out_path = Path(str(req["out"]))
                if not text:
                    _reply(proto_out, {"ok": False, "error": "empty text"})
                    continue
                if normalize_fn is not None:
                    try:
                        res = normalize_fn(text)
                        norm = getattr(res, "output_text", None)
                        if isinstance(norm, str) and norm.strip():
                            text = norm.strip()
                    except Exception as exc:
                        print(f"worker_drama3: thai_frontend failed ({type(exc).__name__}: {exc}); using raw text", file=sys.stderr, flush=True)
                seed = int(req["seed"]) if req.get("seed") not in (None, "", 0) else (secrets.randbelow(2**31 - 1) + 1)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                argv = [
                    str(cli),
                    "--task", "tts",
                    "--family", "fish_drama3",
                    "--model", str(model),
                    "--backend", "metal",
                    "--seed", str(seed),
                    "--text", text,
                    "--out", str(out_path),
                    "--metrics",
                ]
                if ref_wav and ref_text:
                    argv += ["--voice-ref", ref_wav, "--reference-text", ref_text]
                proc = subprocess.Popen(argv, stdout=sys.stderr, stderr=sys.stderr)
                _ACTIVE_PROC = proc
                rc = proc.wait()
                _ACTIVE_PROC = None
                if rc != 0 or not out_path.is_file():
                    _reply(proto_out, {"ok": False, "error": f"audiocpp_cli exited {rc}"})
                    continue
                duration, peak = _wav_stats(out_path)
                _reply(proto_out, {"ok": True, "duration": round(duration, 3), "peak": peak, "seed": seed})
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                _reply(proto_out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if cmd == "synth_batch":
            try:
                items = list(req.get("items") or [])
                if not items:
                    _reply(proto_out, {"ok": True, "results": []})
                    continue
                norm_lines: list[str] = []
                out_paths: list[Path] = []
                for item in items:
                    text = str(item.get("text") or "").strip()
                    out_p = Path(str(item["out"]))
                    if not text:
                        raise ValueError("empty text in synth_batch")
                    if normalize_fn is not None:
                        try:
                            res = normalize_fn(text)
                            norm = getattr(res, "output_text", None)
                            if isinstance(norm, str) and norm.strip():
                                text = norm.strip()
                        except Exception as exc:
                            print(f"worker_drama3: thai_frontend failed ({type(exc).__name__}: {exc}); using raw text", file=sys.stderr, flush=True)
                    single_line = " ".join(text.splitlines()).strip()
                    norm_lines.append(single_line)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_paths.append(out_p)
                seed = int(req["seed"]) if req.get("seed") not in (None, "", 0) else (secrets.randbelow(2**31 - 1) + 1)
                with tempfile.TemporaryDirectory(prefix="drama3-batch-") as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    batch_txt = tmp_path / "lines.txt"
                    batch_out = tmp_path / "out"
                    batch_out.mkdir()
                    batch_txt.write_text("\n".join(norm_lines) + "\n", encoding="utf-8")
                    argv = [
                        str(cli),
                        "--task", "tts",
                        "--family", "fish_drama3",
                        "--model", str(model),
                        "--backend", "metal",
                        "--seed", str(seed),
                        "--batch-text-file", str(batch_txt),
                        "--out-dir", str(batch_out),
                        "--metrics",
                    ]
                    if ref_wav and ref_text:
                        argv += ["--voice-ref", ref_wav, "--reference-text", ref_text]
                    proc = subprocess.Popen(argv, stdout=sys.stderr, stderr=sys.stderr)
                    _ACTIVE_PROC = proc
                    rc = proc.wait()
                    _ACTIVE_PROC = None
                    if rc != 0:
                        _reply(proto_out, {"ok": False, "error": f"audiocpp_cli batch exited {rc}"})
                        continue
                    results = []
                    for idx, dst in enumerate(out_paths, 1):
                        src = batch_out / f"line_{idx}.wav"
                        if not src.is_file():
                            raise FileNotFoundError(f"audiocpp_cli batch missing output: {src.name}")
                        shutil.move(str(src), str(dst))
                        duration, peak = _wav_stats(dst)
                        results.append({"duration": round(duration, 3), "peak": peak, "out": str(dst)})
                _reply(proto_out, {"ok": True, "results": results, "seed": seed})
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                _reply(proto_out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            continue
        _reply(proto_out, {"ok": False, "error": f"unknown cmd: {cmd}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
