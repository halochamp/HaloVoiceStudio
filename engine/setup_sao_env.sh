#!/bin/bash
# Rebuilds the isolated Stable Audio Open env HaloVoiceStudio's sound-effect jobs run in (2026-11-16, Python 3.12 from uv).
# Nothing else is installed in it.  Weights are NOT downloaded here (weights/dl_watchdog_sao.sh fetches them; the repo is licence-gated on Hugging Face).
set -euo pipefail
AUDIO="${VOICESTUDIO_AUDIO_MODELS:-$HOME/Models/AudioStudio}"
mkdir -p "$AUDIO/envs"
cd "$AUDIO/envs"
uv venv --python 3.12 sao
# torchsde is required by the scheduler (CosineDPMSolverMultistepScheduler); diffusers 0.39 needs the final-step noise guard in engine/sfx_job.py (KNOWLEDGE.md)
uv pip install --python sao/bin/python "torch>=2.9.1" "diffusers>=0.37.0" "transformers>=4.51.0,<4.58.0" accelerate safetensors scipy soundfile numpy sentencepiece huggingface_hub einops torchsde
