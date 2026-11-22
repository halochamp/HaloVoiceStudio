#!/usr/bin/env python3
"""ONE HaloVoiceStudio music job: a text prompt (+ optional lyrics) -> ACE-Step 1.5 -> a loudness-mastered stereo m4a.

Run it with the acestep env's python (~/Models/AudioStudio/envs/acestep, made with uv; nothing else lives in it).  One process holds the
5 Hz language model (MLX) and the DiT (PyTorch MPS); both leave RAM when the job ends.  

    music_job.py --text-file prompt.txt --name prompt.txt --engine acestep --out-dir outputs/<id> --weights-dir ~/Models/AudioStudio/ACE-Step-1.5
                 --run-dir ~/Models/AudioStudio/envs/acestep-ckpt --seconds 30 --seed 7 [--lyrics-file lyrics.txt] [--no-lm] [--language en]

stdout protocol (same as speech_job.py; everything else is the log):
    [voicestudio] progress {"stage": read|load|synth|master, "done": n, "total": n}      synth done/total = percent of the generation
    [voicestudio] result {"duration_sec": ..., "stats": {...}, "warnings": [...], "engine": ...}
    [voicestudio] ERROR <one line>
Exit 0 done, 2 refused (bad input / missing weights), 143 cancelled by SIGTERM, 1 anything else.

Why a separate checkpoint folder (--run-dir): ACE-Step's own start-up copies the repo's modeling_*.py / configuration_*.py over the ones in the
checkpoint folder when they differ (the Hugging Face copies are older).  Doing that inside the downloaded weights folder would change files the
download watchdog verified byte by byte.  So the run dir holds symlinks to the big files and its OWN copies of the small .py/.json files.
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

DIT = "acestep-v15-turbo"
LM = "acestep-5Hz-lm-1.7B"
SECONDS_RANGE = (10.0, 180.0)
STEPS = 8  # turbo is distilled for 8 steps; it has no CFG
LINKED_DIRS = ("vae", "Qwen3-Embedding-0.6B", LM)  # never written by ACE-Step: symlink the whole folder
LINKED_SUFFIXES = (".safetensors", ".pt", ".bin")


class Refused(Exception):
    pass


def say(kind: str, payload) -> None:
    # Leading newline: tqdm (stderr, merged into the same pipe) draws its bar with "\r" and no newline, which would glue itself in front of this
    # line, and the server only reads lines that START with the prefix (found 2026-11-16: sfx progress never reached the page).
    print(f"\n[voicestudio] {kind} " + (payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)), flush=True)


def prepare_run_dir(weights: Path, run_dir: Path) -> Path:
    """Build (or repair) run_dir/ so ACE-Step can find its checkpoints without ever writing into ``weights``.  Idempotent."""
    if not (weights / DIT / "model.safetensors").is_file():
        raise Refused(f"ACE-Step weights are incomplete: {weights / DIT / 'model.safetensors'} is missing")
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in LINKED_DIRS:
        source, link = weights / name, run_dir / name
        if not source.is_dir():
            raise Refused(f"ACE-Step weights are incomplete: {source} is missing")
        if link.is_symlink() and Path(os.readlink(link)) == source:
            continue
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.exists():
            shutil.rmtree(link)
        link.symlink_to(source)
    target = run_dir / DIT
    if target.is_symlink():
        target.unlink()
    target.mkdir(exist_ok=True)
    for source in sorted((weights / DIT).iterdir()):
        dest = target / source.name
        if source.suffix in LINKED_SUFFIXES:
            if dest.is_symlink() and Path(os.readlink(dest)) == source:
                continue
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            dest.symlink_to(source)
        elif not dest.exists() or dest.is_symlink():  # real copy (a symlink here would let a copy write through to the weights)
            if dest.is_symlink():
                dest.unlink()
            shutil.copy2(source, dest)
    for name in ("config.json",):  # the top-level config ACE-Step reads next to the model folders
        if (weights / name).is_file() and not (run_dir / name).is_file():
            shutil.copy2(weights / name, run_dir / name)
    return run_dir


def release_lm_after_planning(llm) -> None:
    """Load the parts one after the other: the 5 Hz language model only plans the song (metadata + audio codes) at the start of
    generate_music, the DiT and the VAE need it no more.  Wrap its one call so that it is unloaded right after it returns, before the DiT
    runs.  Measured 2026-11-16 (20 s clip, LM on): peak 27.78 -> 24.80 GiB, same speed.  Only valid for batch_size 1 (one LM chunk per job):
    a second chunk would find the model gone.  Set VOICESTUDIO_ACE_KEEP_LM=1 to keep it loaded."""
    plan = llm.generate_with_stop_condition

    def planned(*args, **kwargs):
        result = plan(*args, **kwargs)
        llm.unload()
        try:
            import mlx.core as mx

            mx.clear_cache()  # hand the freed MLX buffers back now, not after the cache limit
        except ImportError:
            pass
        say("log", "language model released after planning")
        return result

    llm.generate_with_stop_condition = planned


BITS_CHOICES = (32, 16, 8)   # 32 = ACE-Step as shipped; 16 = float16 model; 8 = float16 model + 8-bit MLX DiT.  4 bit was measured and rejected
QUANT_GROUP = 64


def half_precision_dtype(handler_cls) -> None:
    """Precision, part 1 (--bits 16 and 8): ACE-Step sets the model dtype to float32 on MPS inside initialize_service (the checkpoint is bfloat16).  Turn that one
    assignment into float16 so the PyTorch parts load at half the size.  Tied to the pinned ACE-Step commit: it patches ``handler_cls.dtype``.
    Measured 2026-11-16 (20 s clip, no LM): 25.5 -> 22.5 GiB, no slowdown."""
    import torch

    handler_cls.dtype = property(lambda self: getattr(self, "_half_dtype", torch.float32),
                                 lambda self, value: setattr(self, "_half_dtype", torch.float16 if value == torch.float32 else value))


def quantize_mlx_dit(dit, bits: int = 8) -> dict:
    """Precision, part 2 (--bits 8): the MLX DiT decoder is the model that does the diffusion; quantize its Linear layers to 8 bit (group size 64).
    ACE-Step's own torchao option is switched off on MPS, so this uses mlx.nn.quantize.  Layers whose input size is not a multiple of the
    group size stay as they are.  Measured 2026-11-16: decoder 5.87 -> 1.65 GiB; with part 1, 20 s peak 25.5 -> 18.1 GiB, 180 s with the LM
    31.2 -> 23.4 GiB, same speed; the user judged the sound close to the full-precision one.  4 bit (same test): 17.3 GiB, but the waveform
    drifts far from the original (corr 0.37 vs 0.97) and the level drops, so it is not offered."""
    decoder = getattr(dit, "mlx_decoder", None)
    if decoder is None:
        return {"applied": False, "reason": "ACE-Step runs without its MLX DiT here, there is nothing to quantize"}
    import gc

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    def gib() -> float:
        return sum(value.nbytes for _, value in tree_flatten(decoder.parameters())) / 2 ** 30

    def can_quantize(_path, module) -> bool:
        weight = getattr(module, "weight", None)
        return hasattr(module, "to_quantized") and weight is not None and weight.shape[-1] % QUANT_GROUP == 0

    before = gib()
    nn.quantize(decoder, group_size=QUANT_GROUP, bits=bits, class_predicate=can_quantize)
    mx.eval(decoder.parameters())
    gc.collect()
    mx.clear_cache()  # hand the replaced float buffers back now
    return {"applied": True, "bits": bits, "decoder_gib_before": round(before, 2), "decoder_gib_after": round(gib(), 2)}


def footprint_monitor() -> list[float]:
    """Peak phys_footprint of this process in GiB (what Activity Monitor calls memory), sampled every 50 ms."""
    import ctypes
    import threading

    peak = [0.0]
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    buffer = (ctypes.c_uint64 * 20)()

    def sample() -> None:
        while True:
            if libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(buffer)) == 0:
                peak[0] = max(peak[0], buffer[9] / 2 ** 30)
            time.sleep(0.05)

    threading.Thread(target=sample, daemon=True).start()
    return peak


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--name", default="prompt.txt")
    ap.add_argument("--engine", default="acestep")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--lyrics-file", default="")
    ap.add_argument("--language", default="unknown")
    ap.add_argument("--no-lm", action="store_true", help="skip the language model (less RAM and time, the DiT plans the song alone)")
    ap.add_argument("--bits", type=int, default=32, choices=BITS_CHOICES,
                    help="model precision: 32 as shipped, 16 float16 (about 3 GiB less RAM), 8 float16 + 8-bit DiT (about 6-8 GiB less, same speed)")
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
        caption = Path(a.text_file).read_text(encoding="utf-8").strip()
        lyrics = Path(a.lyrics_file).read_text(encoding="utf-8").strip() if a.lyrics_file else ""
        if not caption:
            raise Refused("The prompt is empty")
        if not SECONDS_RANGE[0] <= a.seconds <= SECONDS_RANGE[1]:
            raise Refused(f"seconds must be between {SECONDS_RANGE[0]:g} and {SECONDS_RANGE[1]:g}")
        run_dir = prepare_run_dir(Path(a.weights_dir), Path(a.run_dir))
        # the weights are local: never let ACE-Step reach for Hugging Face / ModelScope, and use the MLX language model
        os.environ.update({"HF_HUB_OFFLINE": "1", "ACESTEP_CHECKPOINTS_DIR": str(run_dir), "ACESTEP_LM_BACKEND": "mlx",
                           "TOKENIZERS_PARALLELISM": "false", "ACESTEP_PROJECT_ROOT": str(run_dir.parent)})
        peak = footprint_monitor()
        cache_mib = int(os.environ.get("VOICESTUDIO_ACE_CACHE_MIB", "0") or 0)
        if cache_mib > 0:  # low-RAM mode: cap MLX's buffer cache (same lever as HaloVideoStudio low_ram)
            import mlx.core as mx

            mx.set_cache_limit(cache_mib * 2 ** 20)
            say("log", f"low_ram cache_limit_mib={cache_mib}")
        say("progress", {"stage": "load", "done": 0, "total": 0})
        from acestep.handler import AceStepHandler
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        from acestep.model_downloader import check_main_model_exists, check_model_exists
        if a.bits < 32:
            half_precision_dtype(AceStepHandler)

        if not (check_main_model_exists(run_dir) and check_model_exists(DIT, run_dir)):
            raise Refused(f"ACE-Step finds its checkpoints incomplete in {run_dir}; it would try to download them, which HaloVoiceStudio never allows")
        t0 = time.time()
        dit = AceStepHandler()
        message, ok = dit.initialize_service(project_root=str(run_dir.parent), config_path=DIT, device="auto", offload_to_cpu=False)
        if not ok:
            raise RuntimeError(f"DiT did not load: {message}")
        llm = None
        if not a.no_lm:
            from acestep.llm_inference import LLMHandler

            llm = LLMHandler()
            message, ok = llm.initialize(checkpoint_dir=str(run_dir), lm_model_path=LM, backend="mlx", device="auto", offload_to_cpu=False, dtype=None)
            if not ok:
                raise RuntimeError(f"Language model did not load: {message}")
        warnings: list[str] = []
        quant = None
        if a.bits == 8:
            quant = quantize_mlx_dit(dit, bits=8)
            if not quant["applied"]:
                warnings.append(f"8-bit step skipped, running in float16 only ({quant['reason']})")
                say("log", warnings[-1])
        load_s = time.time() - t0
        lm_released = llm is not None and not os.environ.get("VOICESTUDIO_ACE_KEEP_LM")
        if lm_released:
            release_lm_after_planning(llm)

        instrumental = not lyrics
        params = GenerationParams(task_type="text2music", thinking=llm is not None, caption=caption,
                                  lyrics="[Instrumental]" if instrumental else lyrics, instrumental=instrumental,
                                  vocal_language=a.language, duration=a.seconds, inference_steps=STEPS, seed=a.seed)
        config = GenerationConfig(batch_size=1, audio_format="wav", use_random_seed=a.seed < 0, seeds=None if a.seed < 0 else [a.seed])

        def progress(value=0.0, desc=None, **_kw) -> None:
            say("progress", {"stage": "synth", "done": max(0, min(100, int(float(value or 0) * 100))), "total": 100})

        say("progress", {"stage": "synth", "done": 0, "total": 100})
        t1 = time.time()
        result = generate_music(dit, llm, params=params, config=config, save_dir=str(out / "raw"), progress=progress)
        gen_s = time.time() - t1
        if not result.success or not result.audios:
            raise RuntimeError(f"ACE-Step failed: {result.error or result.status_message}")
        raw = Path(result.audios[0]["path"])
        say("progress", {"stage": "master", "done": 0, "total": 0})
        import audio

        info = audio.master_to_m4a(raw, out / "audio.m4a", rate=48000, channels=2)
        duration = audio.wav_duration(raw)
        stats = {"elapsed_sec": round(time.time() - started, 1), "load_sec": round(load_s, 1), "generate_sec": round(gen_s, 1),
                 "footprint_peak_gib": round(peak[0], 2), "lm": not a.no_lm, "lm_released": lm_released, "bits": a.bits, "quant": quant, "steps": STEPS, "seed": a.seed, "master": info}
        (out / "report.json").write_text(json.dumps({"engine": a.engine, "prompt": caption, "lyrics": lyrics, "seconds_requested": a.seconds,
                                                     "duration_sec": round(duration, 2), "stats": stats}, ensure_ascii=False, indent=1), encoding="utf-8")
        shutil.rmtree(out / "raw", ignore_errors=True)
        say("result", {"duration_sec": round(duration, 2), "stats": stats, "warnings": warnings, "engine": a.engine})
        return 0
    except Refused as exc:
        say("ERROR", str(exc))
        return 2
    except Exception as exc:  # noqa: BLE001 - one readable line for the job, the traceback goes to the log
        traceback.print_exc()
        say("ERROR", f"{type(exc).__name__}: {exc}"[:400])
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
