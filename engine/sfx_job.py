#!/usr/bin/env python3
"""ONE HaloVoiceStudio sound-effect job: a text prompt -> Stable Audio Open 1.0 (diffusers StableAudioPipeline) -> a loudness-mastered stereo m4a.

Run it with the sao env's python (~/Models/AudioStudio/envs/sao, made with uv; nothing else lives in it).  The weights are the diffusers-format
folder fetched by weights/dl_watchdog_sao.sh; they are only read.  

    sfx_job.py --text-file prompt.txt --out-dir outputs/<id> --weights-dir ~/Models/AudioStudio/stable-audio-open-1.0 --seconds 10 --seed 7
               [--steps 100] [--cfg 7] [--negative-file n.txt]

stdout protocol (same as speech_job.py / music_job.py):
    [voicestudio] progress {"stage": read|load|synth|master, "done": n, "total": n}      synth done/total = diffusion steps
    [voicestudio] result {"duration_sec": ..., "stats": {...}, "warnings": [...], "engine": ...}
    [voicestudio] ERROR <one line>
Exit 0 done, 2 refused (bad input / missing weights), 143 cancelled by SIGTERM, 1 anything else.

Licence: Stability AI Community License (free below US$1M annual revenue, register for commercial use, show "Powered by Stability AI").
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from music_job import Refused, footprint_monitor, say  # noqa: E402  (stdlib-only module: same protocol helpers, no heavy imports)

SECONDS_RANGE = (1.0, 47.0)   # the model's own limit is 47 s
STEPS_RANGE = (10, 200)
REQUIRED = ("model_index.json", "transformer/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors",
            "text_encoder/model.safetensors", "projection_model/diffusion_pytorch_model.safetensors", "tokenizer/tokenizer.json")


def guard_final_step_noise(module):
    """diffusers' CosineDPMSolverMultistepScheduler builds its Brownian tree over [sigma_min, sigma_max] but the last step goes to sigma 0
    (final_sigmas_type "zero"), outside the tree: torchsde walks up its parents until RecursionError (found 2026-11-16, torchsde 0.2.6 + diffusers 0.39,
    same on CPU and MPS, 50 and 100 steps).  In that step the noise is multiplied by sigma_t = 0 (dpm_solver_*_update), so returning zeros is
    exactly the intended value.  Wraps ``module.BrownianTreeNoiseSampler`` and returns the original class (tests restore it)."""
    original = module.BrownianTreeNoiseSampler

    class FinalStepSafe:
        def __init__(self, like, *args, **kwargs):
            self.like = like
            self.inner = original(like, *args, **kwargs)

        def __call__(self, sigma, sigma_next):
            if float(sigma_next) <= 0.0:
                return self.like.new_zeros(self.like.shape)
            return self.inner(sigma, sigma_next)

    module.BrownianTreeNoiseSampler = FinalStepSafe
    return original


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--name", default="prompt.txt")
    ap.add_argument("--engine", default="sao")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--cfg", type=float, default=7.0)
    ap.add_argument("--negative-file", default="")
    return ap.parse_args(argv)


def main() -> int:
    a = parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def cancelled(*_) -> None:
        say("ERROR", "cancelled")
        os._exit(143)

    signal.signal(signal.SIGTERM, cancelled)
    try:
        say("progress", {"stage": "read", "done": 0, "total": 0})
        prompt = Path(a.text_file).read_text(encoding="utf-8").strip()
        negative = Path(a.negative_file).read_text(encoding="utf-8").strip() if a.negative_file else ""
        if not prompt:
            raise Refused("The prompt is empty")
        if not SECONDS_RANGE[0] <= a.seconds <= SECONDS_RANGE[1]:
            raise Refused(f"seconds must be between {SECONDS_RANGE[0]:g} and {SECONDS_RANGE[1]:g}")
        if not STEPS_RANGE[0] <= a.steps <= STEPS_RANGE[1]:
            raise Refused(f"steps must be between {STEPS_RANGE[0]} and {STEPS_RANGE[1]}")
        weights = Path(a.weights_dir)
        missing = [name for name in REQUIRED if not (weights / name).is_file()]
        if missing:
            raise Refused(f"Stable Audio Open weights are incomplete in {weights}: missing {', '.join(missing)}")
        os.environ.update({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})   # local weights: never reach for the network
        peak = footprint_monitor()
        say("progress", {"stage": "load", "done": 0, "total": 0})
        import numpy as np
        import soundfile as sf
        import torch
        from diffusers import StableAudioPipeline
        from diffusers.schedulers import scheduling_cosine_dpmsolver_multistep as cosine_scheduler

        guard_final_step_noise(cosine_scheduler)

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if device == "mps" else torch.float32
        t0 = time.time()
        pipe = StableAudioPipeline.from_pretrained(str(weights), torch_dtype=dtype, local_files_only=True).to(device)
        load_s = time.time() - t0
        rate = int(pipe.vae.sampling_rate)

        def on_step(step: int, _t, _latents) -> None:
            say("progress", {"stage": "synth", "done": step + 1, "total": a.steps})

        say("progress", {"stage": "synth", "done": 0, "total": a.steps})
        t1 = time.time()
        generator = torch.Generator("cpu").manual_seed(a.seed)   # a CPU generator keeps the same seed -> the same noise on every device
        result = pipe(prompt, negative_prompt=negative or None, num_inference_steps=a.steps, guidance_scale=a.cfg, audio_end_in_s=a.seconds,
                      num_waveforms_per_prompt=1, generator=generator, callback=on_step, callback_steps=1)
        gen_s = time.time() - t1
        wave = result.audios[0].float().cpu().numpy()            # (channels, samples)
        wave = wave[:, : int(a.seconds * rate)].T                # trim to the requested length, soundfile wants (samples, channels)
        if not np.isfinite(wave).all() or float(np.abs(wave).max()) < 1e-4:
            raise RuntimeError("The model returned silence or invalid samples (try another seed or prompt)")
        raw = out / "raw.wav"
        sf.write(str(raw), np.clip(wave, -1.0, 1.0), rate, subtype="PCM_16")
        say("progress", {"stage": "master", "done": 0, "total": 0})
        import audio

        info = audio.master_to_m4a(raw, out / "audio.m4a", rate=rate, channels=wave.shape[1])
        duration = audio.wav_duration(raw)
        stats = {"elapsed_sec": round(time.time() - started, 1), "load_sec": round(load_s, 1), "generate_sec": round(gen_s, 1), "device": device,
                 "dtype": str(dtype).replace("torch.", ""), "footprint_peak_gib": round(peak[0], 2), "steps": a.steps, "cfg": a.cfg, "seed": a.seed,
                 "sample_rate": rate, "master": info}
        (out / "report.json").write_text(json.dumps({"engine": a.engine, "prompt": prompt, "negative": negative, "seconds_requested": a.seconds,
                                                     "duration_sec": round(duration, 2), "stats": stats,
                                                     "license": "Stability AI Community License; Powered by Stability AI"}, ensure_ascii=False, indent=1), encoding="utf-8")
        raw.unlink(missing_ok=True)
        say("result", {"duration_sec": round(duration, 2), "stats": stats, "warnings": [], "engine": a.engine})
        return 0
    except Refused as exc:
        say("ERROR", str(exc))
        return 2
    except Exception as exc:  # noqa: BLE001 - one readable line for the job, the traceback goes to the log
        traceback.print_exc()
        say("ERROR", f"{type(exc).__name__}: {exc}"[:400])
        return 1
    finally:
        shutil.rmtree(out / "raw", ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
