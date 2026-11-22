"""WAV pieces -> one mastered m4a for HaloVoiceStudio's speech jobs.

VENDORED (2026-11-15, verbatim apart from the glue): the splice/pause concatenation from an earlier text-to-speech pipeline and the two-pass
loudness mastering from text_to_speech.py.  Nothing is imported from other projects.
Needs numpy and ffmpeg (/opt/homebrew/bin/ffmpeg).
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

_SILENCE_PEAK = 2000  # int16 peak below this is F5's "collapsed to near-silence" mode (the original tts.py)


def wav_params(wav_bytes: bytes) -> wave._wave_params:
    """Params of a PCM16 WAV (the only thing the workers write); raises on anything else."""
    with wave.open(io.BytesIO(wav_bytes)) as w:
        if w.getsampwidth() != 2 or w.getnframes() <= 0:
            raise RuntimeError("worker returned a WAV that is empty or not 16-bit PCM")
        return w.getparams()


def peak_amplitude(path: str | Path) -> int:
    with wave.open(str(path), "rb") as w:
        frames = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return int(np.max(np.abs(frames.astype(np.int32)))) if frames.size else 0


_SPLICE_FADE_MS = 20.0  # measured: a piece's tail commonly sits at
# non-trivial energy (tens to low-thousands RMS, varies per boundary —
# not decayed to true silence) rather than ending cleanly, because the
# model's estimated generate() duration can end mid-decay of the final
# phoneme. A raw frame join at that point (previous behavior) risks an
# audible click at a piece boundary. The user-reported "cut mid-word"
# symptom itself was a separate text-level bug (chunker._find_break used a
# raw space-position heuristic, false for Thai — fixed 2026-07-12 via
# crfcut sentence tier + newmm word-boundary tier); this fade is a distinct
# audio-splice-quality mitigation, kept regardless.


_EDGE_SILENCE_ABS = 300  # int16 abs amplitude regarded as silence when
# trimming piece edges (~1% FS; measured genuine speech peaks >=10000, the
# model's residual edge noise sits well below this)
_EDGE_KEEP_MS = 40.0  # natural edge retained on each side after a trim so
# the designed pause is added to a consistent tiny remainder, not to a
# random 0-430ms one (measured 2026-07-16: per-call lead-in silence varies
# 76-342ms with no relation to the linguistic boundary — the root of the
# "random pausing" complaint)


def _trim_edge_silence(arr: np.ndarray, framerate: int) -> np.ndarray:
    """Cut leading/trailing silence down to at most _EDGE_KEEP_MS per side."""
    loud = np.flatnonzero(np.abs(arr) > _EDGE_SILENCE_ABS)
    if loud.size == 0:
        return arr
    keep = int(framerate * _EDGE_KEEP_MS / 1000)
    return arr[max(0, loud[0] - keep):min(len(arr), loud[-1] + 1 + keep)]


def _concat_wavs(
    wav_bytes_list: list[bytes], out_path: Path, pause_ms: list[int] | None = None,
) -> None:
    """Concatenate same-format WAV byte strings (all from the same TTS model
    call, so params match) by copying raw frames — avoids adding pydub as a
    dependency of the `mlx` env just for this. Fades each internal splice
    point (see _SPLICE_FADE_MS) to hide the model's non-decayed piece tails.

    `pause_ms` (len == len(wav_bytes_list)-1) switches on designed pausing:
    each piece's edge silence is first trimmed to _EDGE_KEEP_MS, then
    pause_ms[k] of true silence is inserted at splice k — so the audible gap
    at every join is a chosen, boundary-type-dependent constant instead of
    the model's random per-call lead-in. None (default) preserves the
    historical trim-free butt-join exactly."""
    params = wav_params(wav_bytes_list[0])
    n_fade = int(params.framerate * _SPLICE_FADE_MS / 1000)
    arrays = []
    for wb in wav_bytes_list:
        with wave.open(io.BytesIO(wb)) as w:
            candidate = w.getparams()
            if (
                candidate.nchannels, candidate.sampwidth, candidate.framerate,
                candidate.comptype, candidate.compname,
            ) != (
                params.nchannels, params.sampwidth, params.framerate,
                params.comptype, params.compname,
            ):
                raise RuntimeError("companion returned WAV pieces with inconsistent formats")
            arrays.append(np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).copy())
    if pause_ms is not None:
        if len(pause_ms) != len(arrays) - 1:
            raise ValueError("pause_ms must have exactly one entry per splice")
        arrays = [_trim_edge_silence(arr, params.framerate) for arr in arrays]
    for i, arr in enumerate(arrays):
        if len(arr) < n_fade * 2:
            continue
        if i < len(arrays) - 1:
            arr[-n_fade:] = (arr[-n_fade:] * np.linspace(1.0, 0.0, n_fade)).astype(np.int16)
        if i > 0:
            arr[:n_fade] = (arr[:n_fade] * np.linspace(0.0, 1.0, n_fade)).astype(np.int16)
    if pause_ms is not None:
        spliced: list[np.ndarray] = []
        for i, arr in enumerate(arrays):
            spliced.append(arr)
            if i < len(arrays) - 1 and pause_ms[i] > 0:
                spliced.append(np.zeros(int(params.framerate * pause_ms[i] / 1000), dtype=np.int16))
        arrays = spliced
    with wave.open(str(out_path), "wb") as out:
        out.setparams(params)
        out.writeframes(np.concatenate(arrays).tobytes())



# ── mastering (the earlier pipeline text_to_speech.py) ────────────────────────────────────

def _ffmpeg() -> str:
    return shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def wav_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate())


def master_to_m4a(wav_in: Path, m4a_out: Path, *, target_lufs: float = -16.0, true_peak: float = -1.5, rate: int = 24000, channels: int = 1) -> dict:
    """Two-pass EBU R128 loudness normalisation, then AAC.  Falls back to a plain
    encode when the loudness measurement is unusable (silent input)."""
    ffmpeg = _ffmpeg()
    base = f"loudnorm=I={target_lufs}:TP={true_peak}:LRA=11"
    first = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostats", "-i", str(wav_in), "-af", base + ":print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, timeout=600,
    )
    measured = None
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", first.stderr, re.S)
    if match:
        try:
            measured = json.loads(match.group())
            float(measured["input_i"])
        except (ValueError, KeyError):
            measured = None
    info = {"normalised": False}
    if measured and float(measured["input_i"]) > -70:
        flt = (f"{base}:measured_I={measured['input_i']}:measured_LRA={measured['input_lra']}:"
               f"measured_TP={measured['input_tp']}:measured_thresh={measured['input_thresh']}:"
               f"offset={measured['target_offset']}:linear=true")
        info = {"normalised": True, "input_lufs": float(measured["input_i"]), "target_lufs": target_lufs}
    else:
        flt = "anull"
    tmp = m4a_out.with_name(m4a_out.stem + ".part.m4a")
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav_in), "-af", flt,
         "-ar", str(rate), "-ac", str(channels), "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(tmp)],
        check=True, capture_output=True, timeout=900,
    )
    os.replace(tmp, m4a_out)
    return info


