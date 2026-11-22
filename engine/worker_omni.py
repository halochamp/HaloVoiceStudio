#!/usr/bin/env python3
"""OmniVoice (k2-fsa) voice worker for HaloVoiceStudio (JSON lines on stdin/stdout).  Run ONLY in the omnivoice env:

    omnivoice/bin/python worker_omni.py <model dir containing model.safetensors>

Adapted from a small OmniVoice worker (2026-11-15), plus
a voice DESIGN mode.  The weights are CC-BY-NC: personal and non-commercial use only.

Commands (one JSON object per line, one JSON reply per line):
  {"cmd":"load","ref_wav":path,"ref_text":str}                          clone the voice of a reference clip
  {"cmd":"load","design":"female, young adult, low pitch","anchor":str,"seed":int,"anchor_out":path}
        design a voice from traits: one anchor sentence is generated with that seed, then every later piece is cloned from the anchor,
        so the designed voice stays the same across the whole job (a fixed seed alone would still vary per piece)
  {"cmd":"synth","text":str,"out":path,"nfe":int,"cfg":float,"speed":float,"language":"English"?}
  {"cmd":"quit"}
``nfe`` is OmniVoice's num_step and ``cfg`` its guidance_scale.
"""
from __future__ import annotations

import json
import os
import sys
import traceback

_SAMPLE_RATE = 24000


def _reply(channel, payload: dict) -> None:
    channel.write(json.dumps(payload, ensure_ascii=False) + "\n")
    channel.flush()


def _release_gpu_cache() -> None:
    try:
        import gc

        import torch

        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001 - memory hygiene must never fail a synthesis
        pass


def main() -> int:
    if len(sys.argv) != 2 or not os.path.isfile(os.path.join(sys.argv[1], "model.safetensors")):
        sys.stderr.write("usage: worker_omni.py <OmniVoice model dir containing model.safetensors>\n")
        return 2
    channel = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr
    model_dir = os.path.abspath(sys.argv[1])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the weights are local; never reach for the network
    state: dict = {"model": None, "prompt": None}

    def ensure_model() -> None:
        if state["model"] is None:
            import torch
            from omnivoice import OmniVoice

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            dtype = torch.float16 if device == "mps" else torch.float32
            state["model"] = OmniVoice.from_pretrained(model_dir, device_map=device, dtype=dtype)
            state["device"] = device

    def write_wav(pcm, out: str) -> None:
        import numpy as np
        import soundfile as sf

        tmp = out + ".part"
        sf.write(tmp, np.asarray(pcm, dtype=np.float32).reshape(-1), _SAMPLE_RATE, format="WAV", subtype="PCM_16")
        os.replace(tmp, out)

    def load(req: dict) -> dict:
        import torch

        ensure_model()
        if req.get("design"):
            anchor, out = str(req.get("anchor") or "").strip(), str(req.get("anchor_out") or "")
            if not anchor or not out:
                return {"ok": False, "error": "design_needs_anchor"}
            torch.manual_seed(int(req.get("seed") or 0))
            audio = state["model"].generate(text=anchor, instruct=str(req["design"]), language=req.get("language") or None)
            write_wav(audio[0], out)
            ref_wav, ref_text = out, anchor
        else:
            ref_wav, ref_text = str(req.get("ref_wav") or ""), str(req.get("ref_text") or "").strip()
            if not ref_text or not os.path.isfile(ref_wav):
                return {"ok": False, "error": "reference_clip_missing"}
        # encoded once: every piece of the job is cloned from the same prompt, so the voice cannot drift
        state["prompt"] = state["model"].create_voice_clone_prompt(ref_audio=ref_wav, ref_text=ref_text)
        return {"ok": True, "device": state["device"]}

    def synth(req: dict) -> dict:
        import numpy as np

        if state["model"] is None or state["prompt"] is None:
            return {"ok": False, "error": "omnivoice_not_loaded"}
        speed = float(req.get("speed", 1.0))
        audio = state["model"].generate(
            text=str(req["text"]), voice_clone_prompt=state["prompt"],
            num_step=int(req["nfe"]), guidance_scale=float(req.get("cfg", 2.0)),
            speed=None if abs(speed - 1.0) < 1e-6 else speed,  # None = the model's own duration estimate
            language=req.get("language") or None,  # "English" for an English piece; None = language-agnostic (Thai/mixed)
        )
        pcm = np.asarray(audio[0], dtype=np.float32).reshape(-1)
        write_wav(pcm, str(req["out"]))
        peak = int(float(np.max(np.abs(pcm))) * 32767) if pcm.size else 0
        _release_gpu_cache()
        return {"ok": True, "duration": round(len(pcm) / _SAMPLE_RATE, 3), "peak": peak}

    handlers = {"load": load, "synth": synth}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                _reply(channel, {"ok": True})
                return 0
            handler = handlers.get(req.get("cmd"))
            result = handler(req) if handler else {"ok": False, "error": f"unknown_cmd:{req.get('cmd')}"}
        except Exception as exc:  # noqa: BLE001 - a protocol worker must always answer
            traceback.print_exc()
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400]}
        _reply(channel, result)
    return 0  # stdin closed: the parent is gone, release the model


if __name__ == "__main__":
    raise SystemExit(main())
