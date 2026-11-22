#!/usr/bin/env python3
"""F5-TTS-TH-V2 voice worker for HaloVoiceStudio (JSON lines on stdin/stdout).  Run ONLY in the speech env:

    speech/bin/python worker_f5.py <model dir with model_350000.pt, vocab.txt, runtime-cache/>

The model-loading recipe follows the F5-TTS-TH inference code.
Commands: {"cmd":"load","ref_wav":path,"ref_text":str} | {"cmd":"synth","text","out","nfe","cfg","speed"} | {"cmd":"quit"}.
stdout is the protocol channel only; everything F5 prints goes to stderr (the job log).
"""
from __future__ import annotations

import json
import os
import sys
import traceback

_SAMPLE_RATE = 24000
_BATCH_MAX_CHARS = 350  # infer_process(set_max_chars=): well under the CFM 4096-frame clamp (measured 2026-07-16)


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


def _soundfile_load(path: str):
    """Load reference audio without torchaudio's optional torchcodec path."""
    import soundfile as sf
    import torch

    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(samples.T.copy()), sample_rate


def main() -> int:
    if len(sys.argv) != 2 or not os.path.isfile(os.path.join(sys.argv[1], "model_350000.pt")):
        sys.stderr.write("usage: worker_f5.py <F5-TH-V2 dir containing model_350000.pt>\n")
        return 2
    channel = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr
    model_dir = os.path.abspath(sys.argv[1])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    state: dict = {}

    def load(req: dict) -> dict:
        ref_wav, ref_text = str(req.get("ref_wav") or ""), str(req.get("ref_text") or "").strip()
        if not ref_text or not os.path.isfile(ref_wav):
            return {"ok": False, "error": "reference_clip_missing"}
        if "infer" not in state:
            import torch
            from f5_tts_th import utils_infer
            from f5_tts_th.utils_infer import load_model, load_vocoder

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            utils_infer.torchaudio.load = _soundfile_load
            model = load_model(
                {"dim": 1024, "depth": 22, "heads": 16, "ff_mult": 2, "text_dim": 512, "text_mask_padding": True,
                 "conv_layers": 4, "pe_attn_head": None},
                os.path.join(model_dir, "model_350000.pt"), mel_spec_type="vocos",
                vocab_file=os.path.join(model_dir, "vocab.txt"), device=device)
            vocoder = load_vocoder("vocos", device=device, hf_cache_dir=os.path.join(model_dir, "runtime-cache"))
            state.update(infer=utils_infer, model=model, vocoder=vocoder, device=device)
        state["ref"] = state["infer"].preprocess_ref_audio_text(ref_wav, ref_text)
        return {"ok": True, "device": state["device"]}

    def synth(req: dict) -> dict:
        import numpy as np
        import soundfile as sf

        if "ref" not in state:
            return {"ok": False, "error": "f5_not_loaded"}
        ref_audio, ref_text = state["ref"]
        wav, _, _ = state["infer"].infer_process(
            ref_audio, ref_text, str(req["text"]), state["model"], state["vocoder"], mel_spec_type="vocos",
            nfe_step=int(req["nfe"]), speed=float(req.get("speed", 1.0)), cfg_strength=float(req.get("cfg", 2.0)),
            set_max_chars=_BATCH_MAX_CHARS, device=state["device"], use_ipa=True)
        out = str(req["out"])
        tmp = out + ".part"
        sf.write(tmp, wav, _SAMPLE_RATE, format="WAV", subtype="PCM_16")
        os.replace(tmp, out)
        pcm = np.asarray(wav)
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
