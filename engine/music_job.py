#!/usr/bin/env python3
"""ONE HaloVoiceStudio music job: a text prompt (+ optional lyrics) -> ACE-Step 1.5 -> a loudness-mastered stereo m4a.

Run it with the acestep env's python (~/Models/AudioStudio/envs/acestep, made with uv; nothing else lives in it).
Low-RAM by default, each part loaded when needed and handed back when done:
  stage 1 (its own process): the 5 Hz language model plans the song through ACE-Step's own generate_music, which is stopped right after
          the plan; the process exits, so every byte of the model is back before the DiT loads;
  stage 2 (this process): the DiT, with the plan replayed (ReplayLM).  At 32 bit its layers stay on the SSD and are read one by one
          (music_stream.py; VOICESTUDIO_ACE_SSD=0 = all in RAM); the text encoder is dropped before the diffusion, the DiT and the prompt
          encoders before the VAE decode, which works in small pieces.
Measured 2026-12-31 (peak GiB, 32 bit, the same sound byte for byte): 30 s 29.7 -> 8.8, 240 s more than 40 (stopped) -> 9.0; 600 s 9.8.
VOICESTUDIO_ACE_ONE_PROCESS=1 plans in this process; VOICESTUDIO_ACE_KEEP_PARTS=1
keeps every part loaded (both = the old behaviour, for comparisons).  The same seed does NOT give the same piece twice (the language model's
sampling is not reproducible here: two one-process runs, seed 777, waveform corr 0.03), so compare runs by their plans, not their waveforms.

    music_job.py --text-file prompt.txt --name prompt.txt --engine acestep --out-dir outputs/<id> --weights-dir ~/Models/AudioStudio/ACE-Step-1.5
                 --run-dir ~/Models/AudioStudio/envs/acestep-ckpt --seconds 30 --seed 7 [--lyrics-file lyrics.txt] [--no-lm] [--language en]

stdout protocol (same as speech_job.py; everything else is the log):
    [voicestudio] progress {"stage": read|load|compose|synth|master, "done": n, "total": n}   compose/synth done/total = percent (compose = Stage 1 language model)
    [voicestudio] result {"duration_sec": ..., "stats": {...}, "warnings": [...], "engine": ...}
    [voicestudio] ERROR <one line>
Exit 0 done, 2 refused (bad input / missing weights), 143 cancelled by SIGTERM, 1 anything else.

Why a separate checkpoint folder (--run-dir): ACE-Step's own start-up copies the repo's modeling_*.py / configuration_*.py over the ones in the
checkpoint folder when they differ (the Hugging Face copies are older).  Doing that inside the downloaded weights folder would change files the
download verified byte by byte.  So the run dir holds symlinks to the big files and its OWN copies of the small .py/.json files.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DIT = "acestep-v15-xl-turbo"
LM = "acestep-5Hz-lm-1.7B"
# ACE-Step takes 10-600 s.  The default top stays 180 s (the length measured and listened to); a longer piece needs `VOICESTUDIO_MUSIC_MAX_SECONDS` (hard cap 600)
# AND stays under the memory guard below.
SECONDS_RANGE = (10.0, min(float(os.environ.get("VOICESTUDIO_MUSIC_MAX_SECONDS", "180") or 180), 600.0))
MAX_FOOTPRINT_GIB = float(os.environ.get("VOICESTUDIO_MUSIC_MAX_GIB", "40") or 40)   # sized for a 48 GB Mac: a job that grows past this stops itself
STEPS = 8  # turbo is distilled for 8 steps; it has no CFG
LINKED_DIRS = ("vae", "Qwen3-Embedding-0.6B", LM)  # never written by ACE-Step: symlink the whole folder
LINKED_SUFFIXES = (".safetensors", ".pt", ".bin")


class Refused(Exception):
    pass


def say(kind: str, payload) -> None:
    # Leading newline: tqdm (stderr, merged into the same pipe) draws its bar with "\r" and no newline, which would glue itself in front of this
    # line, and the server only reads lines that START with the prefix (found 2026-11-16: sfx progress never reached the page).
    print(f"\n[voicestudio] {kind} " + (payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)), flush=True)


def resolve_dit(requested: str = "") -> str:
    """acestep-v15-xl-turbo (4B), the model of the Models window."""
    if requested.strip().casefold() not in ("", "xl", "xl-turbo", "4b", DIT):
        raise Refused(f"Unknown ACE-Step model '{requested}': the only one is xl ({DIT})")
    return DIT


def prepare_run_dir(weights: Path, run_dir: Path, dit_name: str = "") -> Path:
    """Build (or repair) run_dir/ so ACE-Step can find its checkpoints without ever writing into ``weights``.  Idempotent."""
    dit_name = resolve_dit(dit_name)
    if not (weights / dit_name / "model.safetensors").is_file():
        raise Refused(f"ACE-Step weights are incomplete: {weights / dit_name / 'model.safetensors'} is missing")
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
    target = run_dir / dit_name
    if target.is_symlink():
        target.unlink()
    target.mkdir(exist_ok=True)
    for source in sorted((weights / dit_name).iterdir()):
        if source.name.startswith("."):
            continue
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


BITS_CHOICES = (32, 16, 8)   # 32 = as shipped (bfloat16 PyTorch part); 16 = bfloat16 PyTorch part + bfloat16 MLX DiT; 8 = that + 8-bit MLX DiT.  4 bit was rejected
QUANT_GROUP = 64


def bfloat16_dtype(handler_cls) -> None:
    """ACE-Step sets the PyTorch model dtype to float32 on MPS inside initialize_service; turn that one assignment into bfloat16, the
    checkpoint's own precision.  Half the size of float32 with the same range: float16 overflowed to all-NaN latents (2026-11-27).  Tied to the
    pinned ACE-Step commit: it patches ``handler_cls.dtype``."""
    import torch

    handler_cls.dtype = property(lambda self: getattr(self, "_bf16_dtype", torch.bfloat16),
                                 lambda self, value: setattr(self, "_bf16_dtype", torch.bfloat16 if value == torch.float32 else value))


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
    """Peak phys_footprint of this process in GiB (what Activity Monitor calls memory), sampled every 50 ms.
    peak[0] = whole job, peak[1] = since the last mark() (one part of the job), peak[2] = latest sample."""
    import ctypes
    import threading

    peak = [0.0, 0.0, 0.0]
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    buffer = (ctypes.c_uint64 * 20)()

    def sample() -> None:
        while True:
            if libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(buffer)) == 0:
                now_gib = buffer[9] / 2 ** 30
                peak[2] = now_gib
                peak[0] = max(peak[0], now_gib)
                peak[1] = max(peak[1], now_gib)
                if peak[0] > MAX_FOOTPRINT_GIB:      # memory guard: stop before the Mac starts swapping (a long piece grows with its length)
                    print(f"\n[voicestudio] ERROR memory guard: this job reached {peak[0]:.1f} GiB, over the {MAX_FOOTPRINT_GIB:g} GiB limit "
                          f"(VOICESTUDIO_MUSIC_MAX_GIB). Ask for a shorter piece or use --bits 8.", flush=True)
                    os._exit(4)
            time.sleep(0.05)

    threading.Thread(target=sample, daemon=True).start()
    return peak


def mark(peak: list[float], parts: dict, name: str) -> None:
    """Close one part of the job: remember its peak, log it, start the next window."""
    time.sleep(0.06)  # one more sample so the window includes the end of the part
    parts[name] = round(peak[1], 2)
    say("log", f"part {name}: peak {peak[1]:.2f} GiB, now {peak[2]:.2f} GiB")
    peak[1] = peak[2]


def build_generation(a: argparse.Namespace, caption: str, lyrics: str, use_lm: bool):
    """The ONE place that builds ACE-Step's request, so Stage 1 (plan) and Stage 2 (sound) ask exactly the same thing."""
    from acestep.inference import GenerationConfig, GenerationParams

    instrumental = not lyrics
    params = GenerationParams(task_type="text2music", thinking=use_lm, caption=caption, lyrics="[Instrumental]" if instrumental else lyrics,
                              instrumental=instrumental, vocal_language=a.language, duration=a.seconds, inference_steps=STEPS, seed=a.seed)
    config = GenerationConfig(batch_size=1, audio_format="wav", use_random_seed=a.seed < 0, seeds=None if a.seed < 0 else [a.seed])
    return params, config


def _canon(kwargs: dict) -> dict:
    """The language-model request as plain JSON (progress callback dropped), so Stage 2 can check it asks what Stage 1 answered."""
    return json.loads(json.dumps({k: v for k, v in kwargs.items() if k != "progress"}, sort_keys=True, default=repr))


class _Planned(Exception):
    """Raised inside generate_music right after the language model answered: Stage 1 stops before any DiT work."""


def report_lm_progress():
    """Stage 1 has no DiT steps to count, so it reports the language model's tokens as "compose" percent (a 600 s song plans for ~90 s).

    ACE-Step's LM calls progress(0.1, "Phase 1 ...") for the metadata and progress(0.5, "Phase 2 ...") for the audio codes, and counts
    tokens only with tqdm bars; phase 1 maps to 0-10 %, phase 2 to 10-100 %.  Returns the callback to pass to generate_music."""
    import acestep.llm_inference as lm_module

    state = {"codes": False, "last": -1}

    def emit(percent: int) -> None:
        percent = max(0, min(100, percent))
        if percent != state["last"]:
            state["last"] = percent
            say("progress", {"stage": "compose", "done": percent, "total": 100})

    def callback(value=0.0, desc=None, **_kw) -> None:
        if float(value or 0) >= 1.0:   # the plan is written; the LM stops before its token budget, so the bars alone end short of 100
            emit(100)
        elif str(desc or "").startswith("Phase 2"):
            state["codes"] = True
            emit(10)

    base = getattr(lm_module, "tqdm", None)
    if base is None:   # another ACE-Step layout: no token count, the phase callback still moves the bar
        emit(0)
        return callback

    class CountingBar(base):
        """tqdm skips update() when it is disabled (no terminal), so the tokens are counted here."""

        def update(self, n=1):
            self._vs_done = getattr(self, "_vs_done", 0) + (n or 0)
            if self.total:
                share = min(1.0, self._vs_done / float(self.total))
                emit(int(10 + 90 * share) if state["codes"] else int(10 * share))
            return super().update(n)

    lm_module.tqdm = CountingBar
    emit(0)
    return callback


def plan_stage(a: argparse.Namespace, caption: str, lyrics: str, run_dir: Path, peak: list[float]) -> dict:
    """Stage 1 (own process): ONLY the 5 Hz language model.  ACE-Step's own generate_music builds the language-model request (sampling settings,
    metadata, seeds), so the plan is the one the one-process run would make; the call is recorded and the run stops before the DiT."""
    from acestep.handler import AceStepHandler
    from acestep.inference import generate_music
    from acestep.llm_inference import LLMHandler

    llm = LLMHandler()
    message, ok = llm.initialize(checkpoint_dir=str(run_dir), lm_model_path=LM, backend="mlx", device="auto", offload_to_cpu=False, dtype=None)
    if not ok:
        raise RuntimeError(f"Language model did not load: {message}")
    real = llm.generate_with_stop_condition
    record: dict = {}

    def recording(**kwargs):
        result = real(**kwargs)
        lm_progress(1.0, "planned")
        record["kwargs"] = _canon(kwargs)
        record["result"] = json.loads(json.dumps({"success": result.get("success", False), "error": result.get("error"),
                                                  "metadata": result.get("metadata") or {}, "audio_codes": result.get("audio_codes") or "",
                                                  "extra_outputs": {"time_costs": (result.get("extra_outputs") or {}).get("time_costs") or {}}},
                                                 ensure_ascii=False, default=repr))
        raise _Planned

    lm_progress = report_lm_progress()
    llm.generate_with_stop_condition = recording
    params, config = build_generation(a, caption, lyrics, use_lm=True)
    # an AceStepHandler that never loads anything: before the language model, generate_music only asks it to prepare_seeds
    try:
        outcome = generate_music(AceStepHandler(), llm, params=params, config=config, save_dir=None, progress=lm_progress)
    except _Planned:   # ACE-Step's generate_music turns exceptions into a failed result; this covers one that does not
        outcome = None
    if "result" not in record:
        raise RuntimeError(f"ACE-Step did not run its language model: {outcome.error or outcome.status_message if outcome else 'no answer'}")
    if not record["result"]["success"]:
        raise RuntimeError(f"Language model failed: {record['result'].get('error')}")
    record["stage1_peak_gib"] = round(peak[0], 2)
    return record


class ReplayLM:
    """Stage 2 stands in for the language model with Stage 1's recorded answer.  It refuses a request that differs from the planned one."""
    llm_initialized = True

    def __init__(self, plan: dict):
        self.plan = plan
        self.used = 0

    def generate_with_stop_condition(self, **kwargs):
        asked = _canon(kwargs)
        if asked != self.plan["kwargs"]:
            diff = sorted(k for k in set(asked) | set(self.plan["kwargs"]) if asked.get(k) != self.plan["kwargs"].get(k))
            raise RuntimeError(f"Stage 2 asked the language model something other than Stage 1 planned (differs in: {', '.join(diff)})")
        self.used += 1
        return self.plan["result"]


KEEP_PARTS = bool(os.environ.get("VOICESTUDIO_ACE_KEEP_PARTS"))   # 1 = keep every part loaded for the whole job (the old behaviour, for comparisons)


def _free_torch() -> None:
    import gc

    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


STREAMED = {"gib": 0.0}   # size of the PyTorch DiT decoder that stream_mlx_dit_conversion emptied


def stream_mlx_dit_conversion(as_bfloat16: bool = False, from_ssd: bool = False) -> bool:
    """Load the DiT so its decoder exists once, in MLX.  ACE-Step loads the whole PyTorch model onto the GPU, then copies every decoder tensor
    into its MLX DiT and keeps both; generation uses only the MLX one.  Two patches, both tied to the pinned ACE-Step commit:
      1. the PyTorch decoder stays on the CPU when ACE-Step moves the model to the GPU (``.to(mps)`` skips it).  Measured 2026-11-27: a decoder
         emptied ON the GPU was not handed back (torch 2.96 GiB in use, Metal driver still 24.25 GiB: PyTorch's MPS heaps stay fragmented);
      2. each decoder tensor is emptied right after it is copied into MLX, so the CPU copy shrinks while the MLX copy grows.
    The PyTorch decoder is then replaced by an empty module (release_torch_decoder); if the MLX DiT fails to initialise, main() stops instead of
    running a half-empty PyTorch decoder.  as_bfloat16 (--bits 16 / 8): build the MLX DiT in bfloat16 instead of float32, half the size;
    the checkpoint IS bfloat16, so the weights are the same numbers.  Measured before these patches (load only): 31.12 GiB.
    Returns False (nothing patched) when this ACE-Step has no MLX DiT."""
    try:
        import mlx.core as mx
        import torch
        import transformers
        from acestep.models.mlx import dit_convert
    except ImportError:
        return False

    real_from_pretrained = transformers.AutoModel.from_pretrained

    def from_pretrained(*args, **kwargs):
        model = real_from_pretrained(*args, **kwargs)
        decoder = getattr(model, "decoder", None)
        if decoder is not None and hasattr(model, "detokenizer"):   # the ACE-Step DiT model (not the text encoder, which loads the same way)
            if from_ssd:
                for tensor in decoder.layers.parameters():
                    STREAMED["gib"] += tensor.numel() * tensor.element_size() / 2 ** 30
                    tensor.data = torch.empty(0, dtype=tensor.dtype)
            object.__setattr__(decoder, "_apply", lambda *_a, **_kw: decoder)   # .to(device / dtype) leaves the decoder on the CPU as loaded
        return model

    transformers.AutoModel.from_pretrained = from_pretrained

    def convert_decoder_weights(pytorch_model):
        decoder = pytorch_model.decoder
        tensors = dict(decoder.named_parameters())
        tensors.update(dict(decoder.named_buffers()))
        weights = []
        for n, key in enumerate(list(decoder.state_dict().keys())):
            tensor = tensors.get(key)
            if tensor is None or "rotary_emb" in key:
                continue
            if from_ssd and key.startswith("layers."):
                continue
            np_val = tensor.detach().cpu().float().numpy()
            new_key = key
            if key.startswith("proj_in.1."):
                new_key = key.replace("proj_in.1.", "proj_in.")
                if new_key.endswith(".weight"):
                    np_val = np_val.swapaxes(1, 2)
            elif key.startswith("proj_out.1."):
                new_key = key.replace("proj_out.1.", "proj_out.")
                if new_key.endswith(".weight"):
                    np_val = np_val.transpose(1, 2, 0)
            array = mx.array(np_val)
            if as_bfloat16:
                array = array.astype(mx.bfloat16)
                mx.eval(array)   # MLX is lazy: without this every float32 source stays alive until the whole decoder is loaded
            weights.append((new_key, array))
            del np_val, array
            STREAMED["gib"] += tensor.numel() * tensor.element_size() / 2 ** 30
            tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)   # this copy is never used again
            if n % 64 == 0 and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        _free_torch()
        return weights

    dit_convert.convert_decoder_weights = convert_decoder_weights
    return True


def release_torch_decoder(dit) -> float:
    """ACE-Step converts the PyTorch DiT decoder into its native MLX decoder and keeps BOTH; generation uses only the MLX one.  Put an empty
    module in its place whose forward refuses with a clear reason (ACE-Step calls the PyTorch decoder only when MLX diffusion fails, and for
    LoRA / lyric scoring, which HaloVoiceStudio does not use).  Measured 2026-11-27 (load only): decoder torch 7.77 GiB bfloat16 + MLX 15.53 GiB float32."""
    import torch

    decoder = getattr(getattr(dit, "model", None), "decoder", None)
    if decoder is None or not (getattr(dit, "use_mlx_dit", False) and getattr(dit, "mlx_decoder", None) is not None):
        return 0.0

    class ReleasedDecoder(torch.nn.Module):
        def forward(self, *_a, **_kw):
            raise RuntimeError("MLX diffusion failed and the PyTorch copy of the DiT was released to save RAM (see the MLX warning above in "
                               "the log); set VOICESTUDIO_ACE_KEEP_PARTS=1 to keep it")

    gib = max(sum(p.numel() * p.element_size() for p in decoder.parameters()) / 2 ** 30, STREAMED["gib"])
    dit.model.decoder = ReleasedDecoder()
    del decoder
    _free_torch()
    return round(gib, 2)


def watch_parts(dit, peak: list[float], parts: dict, released: dict) -> None:
    """Wrap two ACE-Step steps of generate_music to log the memory of each part (conditioning, diffusion, VAE decode) and, at each boundary,
    hand back what the rest of the job no longer needs (one job = one generation): the text encoder once the conditioning is built, the
    MLX DiT once the diffusion is done (the VAE decode, the peak of the job, then runs without it)."""
    def before_diffusion() -> None:
        mark(peak, parts, "conditioning")
        if KEEP_PARTS or getattr(dit, "text_encoder", None) is None:
            return
        released["text_encoder_gib"] = round(sum(p.numel() * p.element_size() for p in dit.text_encoder.parameters()) / 2 ** 30, 2)
        dit.text_encoder = None
        _free_torch()

    def before_vae() -> None:
        mark(peak, parts, "diffusion")
        if KEEP_PARTS or getattr(dit, "mlx_decoder", None) is None:
            return
        import gc

        import mlx.core as mx
        from mlx.utils import tree_flatten

        released["mlx_dit_gib"] = round(sum(v.nbytes for _, v in tree_flatten(dit.mlx_decoder.parameters())) / 2 ** 30, 2)
        dit.mlx_decoder = None
        gc.collect()
        mx.clear_cache()
        for name in ("encoder", "tokenizer", "detokenizer"):   # read the prompt and the lyrics; nothing after the diffusion asks them
            if getattr(dit.model, name, None) is not None:
                setattr(dit.model, name, None)
        _free_torch()

    for method, before, after in (("_mlx_run_diffusion", before_diffusion, None), ("_mlx_vae_decode", before_vae, "vae_decode")):
        real = getattr(dit, method, None)
        if real is None:
            continue

        def wrapped(*args, _real=real, _before=before, _after=after, **kwargs):
            _before()
            result = _real(*args, **kwargs)
            if _after:
                mark(peak, parts, _after)
            return result

        setattr(dit, method, wrapped)


CHILD: dict = {"proc": None}


def run_plan_child(a: argparse.Namespace, plan_path: Path) -> int:
    """Start Stage 1 as its own process and wait.  Its exit frees every byte of the language model before the DiT loads."""
    import subprocess

    cmd = [sys.executable, str(Path(__file__).resolve()), "--text-file", a.text_file, "--name", a.name, "--engine", a.engine,
           "--out-dir", a.out_dir, "--weights-dir", a.weights_dir, "--run-dir", a.run_dir, "--seconds", str(a.seconds), "--seed", str(a.seed),
           "--language", a.language, "--_plan-only", str(plan_path)]
    if a.dit:
        cmd += ["--dit", a.dit]
    if a.lyrics_file:
        cmd += ["--lyrics-file", a.lyrics_file]
    CHILD["proc"] = subprocess.Popen(cmd)
    code = CHILD["proc"].wait()
    CHILD["proc"] = None
    return code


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
    ap.add_argument("--dit", default="", 
                    help="ACE-Step DiT model: acestep-v15-xl-turbo (4B), the only one")
    ap.add_argument("--no-lm", action="store_true", help="skip the language model (less RAM and time, the DiT plans the song alone)")
    ap.add_argument("--bits", type=int, default=32, choices=BITS_CHOICES,
                    help="model precision: 32 as shipped (xl-turbo always bfloat16), 16 bfloat16, 8 bfloat16 + 8-bit MLX DiT")
    ap.add_argument("--_plan-only", default="", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main() -> int:
    a = parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def cancelled(*_) -> None:
        child = CHILD["proc"]
        if child is not None and child.poll() is None:   # outside the server (no process-group kill) the planner must not outlive the job
            child.terminate()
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
        dit_name = resolve_dit(a.dit)
        run_dir = prepare_run_dir(Path(a.weights_dir), Path(a.run_dir), dit_name)
        # the weights are local: never let ACE-Step reach for Hugging Face / ModelScope, and use the MLX language model
        os.environ.update({"HF_HUB_OFFLINE": "1", "ACESTEP_CHECKPOINTS_DIR": str(run_dir), "ACESTEP_LM_BACKEND": "mlx",
                           "TOKENIZERS_PARALLELISM": "false", "ACESTEP_PROJECT_ROOT": str(run_dir.parent)})
        peak = footprint_monitor()
        parts: dict = {}
        cache_mib = int(os.environ.get("VOICESTUDIO_ACE_CACHE_MIB") or (0 if KEEP_PARTS else 128))
        if cache_mib > 0 and importlib.util.find_spec("mlx"):   # MLX kept 22 GiB of used buffers while decoding 28 s of sound
            import mlx.core as mx

            mx.set_cache_limit(cache_mib * 2 ** 20)
            say("log", f"low_ram cache_limit_mib={cache_mib}")

        if a._plan_only:   # this process IS Stage 1
            plan = plan_stage(a, caption, lyrics, run_dir, peak)
            Path(a._plan_only).write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
            return 0

        use_lm = not a.no_lm
        staged = use_lm and not os.environ.get("VOICESTUDIO_ACE_ONE_PROCESS")
        warnings: list[str] = []
        plan = None
        if staged:
            # Low-RAM, part 1: the language model plans in its own process, which exits (all its RAM back) before the DiT loads.
            if a.seed < 0:
                a.seed = random.randrange(2 ** 31)   # both stages must use the same seed
            plan_path = out / ".plan.json"
            say("progress", {"stage": "load", "done": 0, "total": 0})
            say("log", "stage 1: language model plans the song in its own process")
            t_plan = time.time()
            code = run_plan_child(a, plan_path)
            if code != 0:
                if code < 0:   # killed by a signal: it printed no reason of its own
                    say("ERROR", f"the language-model stage was stopped by signal {-code}")
                return code if code > 0 else 1   # the stage printed its own ERROR line; the server keeps the last one, so add none here
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            plan_path.unlink(missing_ok=True)
            parts["stage1_language_model"] = plan.get("stage1_peak_gib")
            say("log", f"stage 1 done in {time.time() - t_plan:.1f}s (peak {plan.get('stage1_peak_gib')} GiB in its own process, now freed)")

        say("progress", {"stage": "load", "done": 0, "total": 0})
        from acestep.handler import AceStepHandler
        from acestep.inference import generate_music
        from acestep import model_downloader
        # ACE-Step counts its 2B model among the parts it cannot start without, and would download it; this studio has the 4B in its place
        model_downloader.MAIN_MODEL_COMPONENTS[:] = [dit_name if name == "acestep-v15-turbo" else name for name in model_downloader.MAIN_MODEL_COMPONENTS]
        # bfloat16, never float16: float16 overflowed to all-NaN latents (measured 2026-11-27, 30 s with lyrics, --bits 8 and 16)
        bfloat16_dtype(AceStepHandler)

        if not model_downloader.check_main_model_exists(run_dir):
            raise Refused(f"ACE-Step finds its checkpoints incomplete in {run_dir}; it would try to download them, which HaloVoiceStudio never allows")
        t0 = time.time()
        # Low-RAM, part 2: the PyTorch DiT decoder stays on the CPU and is emptied while ACE-Step copies it into MLX
        from_ssd = a.bits == 32 and not KEEP_PARTS and os.environ.get("VOICESTUDIO_ACE_SSD", "1") != "0"
        streamed = not KEEP_PARTS and stream_mlx_dit_conversion(as_bfloat16=a.bits < 32, from_ssd=from_ssd)
        if streamed and from_ssd:
            import music_stream

            music_stream.install(str(Path(a.weights_dir) / dit_name / "model.safetensors"))
        dit = AceStepHandler()
        message, ok = dit.initialize_service(project_root=str(run_dir.parent), config_path=dit_name, device="auto", offload_to_cpu=False)
        if not ok:
            raise RuntimeError(f"DiT did not load: {message}")
        if streamed and not (getattr(dit, "use_mlx_dit", False) and getattr(dit, "mlx_decoder", None) is not None):
            raise RuntimeError("ACE-Step's MLX DiT did not start (see the MLX-DiT warning in the log), and the low-RAM load already emptied the "
                               "PyTorch copy; run again with VOICESTUDIO_ACE_KEEP_PARTS=1 to use the PyTorch DiT")
        llm = None
        if use_lm and not staged:
            from acestep.llm_inference import LLMHandler

            llm = LLMHandler()
            message, ok = llm.initialize(checkpoint_dir=str(run_dir), lm_model_path=LM, backend="mlx", device="auto", offload_to_cpu=False, dtype=None)
            if not ok:
                raise RuntimeError(f"Language model did not load: {message}")
        quant = None
        if a.bits == 16 and KEEP_PARTS and getattr(dit, "mlx_decoder", None) is not None:
            import mlx.core as mx

            dit.mlx_decoder.set_dtype(mx.bfloat16)   # ACE-Step builds its MLX DiT in float32 (15.5 GiB); bfloat16 is the checkpoint's own precision
            mx.eval(dit.mlx_decoder.parameters())
            mx.clear_cache()
            quant = {"applied": True, "mlx_dit_dtype": "bfloat16"}
        elif a.bits == 16:
            quant = {"applied": True, "mlx_dit_dtype": "bfloat16"}   # built in bfloat16 by stream_mlx_dit_conversion
        if a.bits == 8:
            quant = quantize_mlx_dit(dit, bits=8)
            if not quant["applied"]:
                warnings.append(f"8-bit step skipped, running in bfloat16 only ({quant['reason']})")
                say("log", warnings[-1])
        # Low-RAM, part 2: drop the PyTorch copy of the DiT decoder (the MLX copy does the diffusion)
        released = {"torch_dit_gib": 0.0 if KEEP_PARTS else release_torch_decoder(dit)}
        if released["torch_dit_gib"]:
            say("log", f"released the PyTorch DiT decoder copy ({released['torch_dit_gib']} GiB); the MLX decoder does the diffusion")
        load_s = time.time() - t0
        mark(peak, parts, "load")
        lm_released = staged or (llm is not None and not os.environ.get("VOICESTUDIO_ACE_KEEP_LM"))
        if llm is not None and lm_released:
            release_lm_after_planning(llm)
        if staged:
            llm = ReplayLM(plan)
        watch_parts(dit, peak, parts, released)
        if not KEEP_PARTS and getattr(dit, "mlx_vae", None) is not None:
            import music_stream

            music_stream.decode_in_pieces(dit)

        params, config = build_generation(a, caption, lyrics, use_lm=use_lm)

        def progress(value=0.0, desc=None, **_kw) -> None:
            say("progress", {"stage": "synth", "done": max(0, min(100, int(float(value or 0) * 100))), "total": 100})

        say("progress", {"stage": "synth", "done": 0, "total": 100})
        t1 = time.time()
        result = generate_music(dit, llm, params=params, config=config, save_dir=str(out / "raw"), progress=progress)
        gen_s = time.time() - t1
        if not result.success or not result.audios:
            raise RuntimeError(f"ACE-Step failed: {result.error or result.status_message}")
        if staged and not llm.used:
            raise RuntimeError("ACE-Step did not use the Stage 1 plan")
        raw = Path(result.audios[0]["path"])
        mark(peak, parts, "save")
        say("progress", {"stage": "master", "done": 0, "total": 0})
        import audio

        info = audio.master_to_m4a(raw, out / "audio.m4a", rate=48000, channels=2)
        duration = audio.wav_duration(raw)
        stats = {"elapsed_sec": round(time.time() - started, 1), "load_sec": round(load_s, 1), "generate_sec": round(gen_s, 1),
                 "footprint_peak_gib": round(max(peak[0], plan.get("stage1_peak_gib") or 0) if plan else peak[0], 2), "parts_peak_gib": parts,
                 "dit": dit_name, "lm": use_lm, "staged": staged, "lm_released": lm_released, "released_gib": released,
                 "bits": a.bits, "quant": quant, "steps": STEPS, "seed": a.seed, "master": info}
        (out / "report.json").write_text(json.dumps({"engine": a.engine, "dit": dit_name, "prompt": caption, "lyrics": lyrics, "seconds_requested": a.seconds,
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
