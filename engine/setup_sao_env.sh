#!/bin/bash
# Rebuilds the isolated Stable Audio Open env HaloVoiceStudio's sound-effect jobs run in (2026-11-16, Python 3.12 from uv).
# Nothing else is installed in it.  Weights are not downloaded here (model_manager.py does that).
set -euo pipefail
AUDIO="${VOICESTUDIO_AUDIO_MODELS:-$HOME/Models/AudioStudio}"
ENVS="${VOICESTUDIO_ENVS:-$AUDIO/envs}"
mkdir -p "$ENVS"
cd "$ENVS"
uv venv --allow-existing --python 3.12 sao
# torchsde is required by the scheduler (CosineDPMSolverMultistepScheduler); diffusers 0.39 needs the final-step noise guard in engine/sfx_job.py
uv pip install --python sao/bin/python "torch>=2.9.1" "diffusers>=0.37.0" "transformers>=4.51.0,<4.58.0" accelerate safetensors scipy soundfile numpy sentencepiece huggingface_hub einops torchsde
