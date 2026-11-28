#!/usr/bin/env python3
"""Confucius4-TTS (NetEase Youdao, Apache-2.0) voice worker for VoiceStudio, MLX port (JSON lines on stdin/stdout).

HaloVoiceStudio's own copy: it imports nothing from any other project.

Run ONLY in the ``confucius4`` env (made by ``./install.sh --confucius4``, mlx-audio 0.6.8):

    confucius4/bin/python worker_confucius4.py [<Hugging Face repo id or local dir of the MLX weights>]

Default weights: ``mlx-community/Confucius4-TTS-mlx-int8`` (2.6 GB, read from the local Hugging Face cache only: nothing is ever
downloaded inside a job; run ``hf download mlx-community/Confucius4-TTS-mlx-int8`` once).  Own process, no TCP port, the model leaves RAM when
the job ends, stdout is the protocol channel only (library prints go to stderr).

Same protocol as VoiceStudio's OmniVoice worker (worker_omni.py) (one JSON object per line, one JSON reply per line):
  {"cmd": "load", "ref_wav": path, "ref_text": str}      the reference clip (zero-shot cloning; ref_text is not needed by this model)
  {"cmd": "synth", "text": str, "out": path, "nfe": int, "cfg": float, "speed": float, "language": "English"?, "seed": int?, "air": bool?}
      reply: {"ok": true, "duration": seconds, "peak": int16 peak (the jobs treat a take below ~2000 as collapsed to silence), "seed": int}
  {"cmd": "quit"}
``nfe``, ``cfg`` and ``speed`` are accepted and ignored: this model has no such controls (its pace is its own, about 15 % faster
than OmniVoice at speed 1.0).  Output: 24 kHz mono 16-bit WAV (the model makes 22.05 kHz; resampled so every job assembles it like
an OmniVoice piece).

Measured facts this file works around (2026-11-26, Thai, mlx-audio 0.6.8):
  * The model splits text only at ``. ? ! ; :`` (a comma is not a mark) into ~60-125 character segments, one generation each.  A text that is ONE
    sentence longer than 80 tokens is cut every 80 CHARACTERS, in the middle of words: such a sentence is split here at a space with ``;``.
  * Thai is ~1.0 token per character.
  * A reference clip over ~23 s crashed the model, and the authors' reviewers advise under ~8 s: a longer clip is cut to its first 8 s.
  * The vocoder makes NO sound above 8 kHz (measured: 8-10 kHz sits 60 dB under the reference clip and under OmniVoice), which is where Thai
    ส/ซ/ช and the "air" of a voice live: a listener heard it as muffled ("อู้ๆ", 2026-11-26).  ``restore_air`` rebuilds 8-12 kHz by band
    replication (the 6-8 kHz band, the loudest the model still makes, copied up by 2 and 4 kHz as random-phase noise, so it follows the
    voice's own sibilants); on by default, ``"air": false`` in a request or CONFUCIUS4_AIR=0 in the environment turns it off.
  * The seed decides the take: without a seed in the request a random one is used, so a retake of a piece is a different take.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import secrets
import shutil
import signal
import sys
import tempfile
import traceback
import wave

_SAMPLE_RATE = 24000
_MODEL_SR = 22050
_MARKS = ".?!;:"
_MAX_REF_S = 8.0
_ONE_SENTENCE_LIMIT = 80          # tokens; Thai is ~1 token per character
DEFAULT_REPO = "mlx-community/Confucius4-TTS-mlx-int8"


def _reply(channel, payload: dict) -> None:
    channel.write(json.dumps(payload, ensure_ascii=False) + "\n")
    channel.flush()


def _release_gpu_cache() -> None:
    """Low-RAM: give MLX's cached buffers back between pieces."""
    try:
        import gc

        import mlx.core as mx

        gc.collect()
        clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
        if clear:
            clear()
    except Exception:  # noqa: BLE001 - memory hygiene must never fail a synthesis
        pass


def prepare_text(text: str, lang: str = "th") -> str:
    """Make the text safe for the model's own splitter: single spaces, a sentence mark at the end, and no unmarked single sentence
    over 80 characters (it would be cut mid-word): such a sentence is split at spaces with ';' (a mark the model also treats as a
    pause, and which is not read aloud)."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return text
    if text[-1] not in _MARKS:
        text += "."
    if lang != "th":
        return text                                  # English tokens are ~0.3 per character: the 80 character rule does not apply
    body = text[:-1]
    if any(m in body for m in _MARKS) or len(body) <= _ONE_SENTENCE_LIMIT:
        return text
    parts, cur = [], ""
    for word in body.split(" "):
        if cur and len(cur) + 1 + len(word) > _ONE_SENTENCE_LIMIT:
            parts.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    parts.append(cur)
    return "; ".join(parts) + text[-1]


def _read_wav(path: str):
    """float32 mono samples and rate of a WAV (the jobs only hand over WAV clips); other formats go through mlx-audio's loader."""
    import numpy as np

    try:
        with wave.open(path, "rb") as w:
            sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            raw = w.readframes(n)
        if width != 2:
            raise wave.Error("not 16-bit")
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return (a.reshape(-1, ch).mean(axis=1) if ch > 1 else a), sr
    except (wave.Error, EOFError):
        from mlx_audio.utils import load_audio

        return np.asarray(load_audio(path, sample_rate=_SAMPLE_RATE), dtype=np.float32).reshape(-1), _SAMPLE_RATE


def _write_wav(path: str, audio, sr: int) -> None:
    import numpy as np

    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def restore_air(x, sr: int = _SAMPLE_RATE, start: float = 8000.0, g1: float = 2.0, g2: float = 0.55):
    """Rebuild 8-12 kHz (see the module docstring).  Levels tuned on the 'default' reference voice so that 8-10 kHz lands within a few dB of the
    reference clip and of OmniVoice (-24..-28 dB re total) and 10-12 kHz ~11 dB lower; the gains are above 1 because random-phase overlap-add
    loses energy.  x: float32 mono at sr (24 kHz); returns float32, peak-limited to 0.98."""
    import numpy as np
    from scipy.signal import istft, stft

    if len(x) < 4096:
        return x
    n, hop = 1024, 256
    _, _, z = stft(x, fs=sr, nperseg=n, noverlap=n - hop, boundary="zeros", padded=True)
    mag = np.abs(z)
    df = sr / n
    k0, kn, ls = int(round(start / df)), n // 2, int(round(2000.0 / df))
    src = mag[k0 - ls:k0, :]
    hf = np.zeros_like(mag)
    n1 = min(ls, kn + 1 - k0)
    hf[k0:k0 + n1] = g1 * src[:n1]
    k1 = k0 + ls
    n2 = min(ls, kn + 1 - k1)
    if n2 > 0:
        hf[k1:k1 + n2] = g2 * src[:n2]
    hf *= np.clip((kn - np.arange(mag.shape[0])) / 12.0, 0, 1)[:, None]      # fade the last ~280 Hz before Nyquist
    phase = np.exp(2j * np.pi * np.random.default_rng(0).random(hf.shape))
    _, xh = istft(hf * phase, fs=sr, nperseg=n, noverlap=n - hop, boundary=True)
    xh = np.pad(xh, (0, max(0, len(x) - len(xh))))[: len(x)].astype(np.float32)
    y = x.astype(np.float32) + xh
    peak = float(np.abs(y).max())
    return (y / peak * 0.98).astype(np.float32) if peak > 0.98 else y


class Worker:
    def __init__(self, repo: str):
        self.repo = repo
        self.model = None
        self.ref_path: str | None = None
        self._tmp = tempfile.mkdtemp(prefix="confucius4_ref_")
        # one folder per job used to stay in $TMPDIR for good (72 found 2026-11-28): remove it on quit, end of input or SIGTERM
        atexit.register(shutil.rmtree, self._tmp, True)

    def _load_model(self) -> None:
        if self.model is not None:
            return
        os.environ["HF_HUB_OFFLINE"] = "1"           # never download inside a job
        from mlx_audio.tts.utils import load

        try:
            self.model = load(self.repo)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Confucius4 weights not available offline ({type(exc).__name__}: {exc}); "
                               f"run: hf download {self.repo}") from exc

    def load(self, request: dict) -> dict:
        ref = request.get("ref_wav")
        if not ref or not os.path.exists(ref):
            raise ValueError(f"reference clip not found: {ref}")
        self._load_model()
        audio, sr = _read_wav(ref)
        seconds = len(audio) / sr
        if seconds < 1.0:
            raise ValueError(f"reference clip is only {seconds:.1f} s; use 3-8 s of clean speech")
        trimmed = seconds > _MAX_REF_S + 2.0
        if trimmed:                                   # an over-long clip crashed the model: keep the first 8 s
            audio = audio[: int(_MAX_REF_S * sr)]
        self.ref_path = os.path.join(self._tmp, "ref.wav")
        _write_wav(self.ref_path, audio, sr)
        return {"ok": True, "ref_seconds": round(min(seconds, _MAX_REF_S) if trimmed else seconds, 2), "ref_trimmed": trimmed}

    def synth(self, request: dict) -> dict:
        if self.model is None or not self.ref_path:
            raise RuntimeError("send a load command first")
        import numpy as np
        from scipy.signal import resample_poly

        language = str(request.get("language") or "Thai").casefold()
        lang = "en" if language.startswith("en") else "th"
        text = prepare_text(str(request.get("text") or ""), lang)
        if not re.search(r"\w", text):
            raise ValueError("nothing to say in this text")
        out = request["out"]
        seed = request.get("seed")
        seed = secrets.randbelow(2 ** 31 - 64) if seed is None else int(seed)
        result = next(self.model.generate(text, ref_audio=self.ref_path, lang=lang, seed=seed))
        audio = np.array(result.audio).reshape(-1).astype(np.float32)
        audio = resample_poly(audio, _SAMPLE_RATE // 150, _MODEL_SR // 150) if result.sample_rate == _MODEL_SR else audio
        air = bool(request.get("air", os.environ.get("CONFUCIUS4_AIR", "1") != "0"))
        if air:
            audio = restore_air(audio)
        _write_wav(out, audio, _SAMPLE_RATE)
        peak = int(np.abs(np.clip(audio, -1.0, 1.0) * 32767).max()) if len(audio) else 0
        _release_gpu_cache()
        return {"ok": True, "duration": round(len(audio) / _SAMPLE_RATE, 3), "peak": peak, "seed": seed, "air": air, "text_sent": text}


def main() -> int:
    channel = sys.stdout
    sys.stdout = sys.stderr                           # library prints must not corrupt the protocol channel
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # SystemExit runs the atexit clean-up; the default SIGTERM would skip it
    worker = Worker(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REPO)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            cmd = request.get("cmd")
            if cmd == "quit":
                _reply(channel, {"ok": True})
                return 0
            if cmd == "load":
                _reply(channel, worker.load(request))
            elif cmd == "synth":
                _reply(channel, worker.synth(request))
            else:
                _reply(channel, {"ok": False, "error": f"unknown command: {cmd!r}"})
        except Exception as exc:  # noqa: BLE001 - one bad request must not end the worker
            traceback.print_exc(file=sys.stderr)
            _reply(channel, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
