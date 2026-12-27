#!/bin/bash
# Rebuilds the isolated ACE-Step 1.5 environment HaloVoiceStudio's music jobs run in (2026-11-16, Python 3.12 from uv).
# Nothing else is installed in it.  Weights are not downloaded here (model_manager.py does that).
set -euo pipefail
ROOT="${VOICESTUDIO_AUDIO_MODELS:-$HOME/Models/AudioStudio}"
# the commit it was built and measured with; the job's low-RAM parts are written for exactly this one
COMMIT=ca1e85fe9430179831e6bc6be790c332190a3866
SRC="$ROOT/src/ACE-Step-1.5"
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null || true)" != "$COMMIT" ]; then
  mkdir -p "$SRC"
  [ -d "$SRC/.git" ] || git -C "$SRC" init --quiet
  git -C "$SRC" fetch --quiet --depth 1 https://github.com/ace-step/ACE-Step-1.5.git "$COMMIT"
  git -C "$SRC" checkout --quiet FETCH_HEAD
fi
ENVS="${VOICESTUDIO_ENVS:-$ROOT/envs}"
mkdir -p "$ENVS"
cd "$ENVS"
uv venv --allow-existing --python 3.12 acestep
# inference dependencies only: no gradio / training / server stack (those only print "not installed" warnings that do not matter)
uv pip install --python acestep/bin/python "torch>=2.9.1" "torchaudio>=2.9.1" torchvision "transformers>=4.51.0,<4.58.0" "diffusers>=0.37.0" safetensors \
  scipy soundfile loguru einops "accelerate>=1.12.0" "numba>=0.63.1" "vector-quantize-pytorch>=1.27.15" "torchao>=0.16.0,<0.17.0" toml \
  "mlx>=0.25.2" "mlx-lm>=0.20.0" xxhash diskcache pytorch-wavelets pywavelets numpy huggingface_hub tokenizers torchcodec
uv pip install --python acestep/bin/python --no-deps -e "$ROOT/src/ACE-Step-1.5"
