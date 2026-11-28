#!/bin/bash
# install.sh — set up HaloVoiceStudio (speech, music, sound effects on Apple MLX/MPS) on an Apple Silicon Mac.
#
#   ./install.sh                    speech only: the OmniVoice env (+ the shared speech env) and the OmniVoice weights (~3 GB)
#   ./install.sh --music            + ACE-Step 1.5 music: its env and weights (~10 GB)
#   ./install.sh --sfx              + Stable Audio Open sound effects: its env and weights (gated: log in to Hugging Face and accept the licence first)
#   ./install.sh --confucius4       + Confucius4-TTS, an optional second speech engine (Apache-2.0): its env and weights (~2.6 GB)
#   ./install.sh --all              speech + music + sfx + Confucius4
#   ./install.sh --no-weights       make the environments only, download nothing
#   ./install.sh --yes              do not ask before downloads
#
# Everything lives outside the repository under ~/Models/AudioStudio (override: VOICESTUDIO_AUDIO_MODELS):
#   envs/speech  envs/omnivoice  envs/confucius4  envs/acestep  envs/sao      weights: omnivoice/  ACE-Step-1.5/  stable-audio-open-1.0/  (Confucius4: Hugging Face cache)
# Nothing is downloaded without your "y" (or --yes).  Never put a Hugging Face token on a command line: use `hf auth login`.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
AUDIO="${VOICESTUDIO_AUDIO_MODELS:-$HOME/Models/AudioStudio}"

SPEECH=1; MUSIC=0; SFX=0; C4=0; WEIGHTS=1; ASSUME_YES=0
for arg in "$@"; do
  case "$arg" in
    --music) MUSIC=1 ;;
    --sfx) SFX=1 ;;
    --confucius4) C4=1 ;;
    --all) MUSIC=1; SFX=1; C4=1 ;;
    --no-weights) WEIGHTS=0 ;;
    --yes|-y) ASSUME_YES=1 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg"; exit 2 ;;
  esac
done
confirm() { [ "$ASSUME_YES" = "1" ] && return 0; read -r -p "$1 [y/N] " a; case "$a" in y|Y|yes) return 0 ;; *) return 1 ;; esac; }

echo "=== [1/5] checking the system ==="
[ "$(uname -s)" = "Darwin" ] || { echo "[error] macOS only."; exit 1; }
[ "$(uname -m)" = "arm64" ] || { echo "[error] Apple Silicon is required; this Mac is $(uname -m)."; exit 1; }
RAM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
echo "macOS on Apple Silicon, ${RAM_GB} GB RAM - OK"
[ "$MUSIC" = "0" ] || [ "$RAM_GB" -ge 32 ] || echo "[warn] ACE-Step music needs about 14-22 GiB while a job runs (use --bits 8 on smaller Macs)."
command -v uv >/dev/null 2>&1 || { echo "[error] uv is required to make the environments:  brew install uv"; exit 1; }
command -v ffmpeg >/dev/null 2>&1 || echo "[warn] ffmpeg not found: speech/music mastering to .m4a needs it:  brew install ffmpeg"

mkdir -p "$AUDIO/envs"
make_env() {   # name python lockfile
  local name="$1" py="$2" lock="$3"
  if [ ! -x "$AUDIO/envs/$name/bin/python" ]; then uv venv --python "$py" "$AUDIO/envs/$name"; fi
  UV_CONCURRENT_DOWNLOADS=2 uv pip install --python "$AUDIO/envs/$name/bin/python" -r "$lock"
}

echo "=== [2/5] speech environments (Python 3.11, pinned) ==="
make_env speech 3.11 requirements-speech.lock.txt
make_env omnivoice 3.11 requirements-omnivoice.lock.txt
"$AUDIO/envs/speech/bin/python" -c "import pythainlp, numpy, soundfile; print('speech env OK')"
"$AUDIO/envs/omnivoice/bin/python" -c "import omnivoice; print('omnivoice env OK')"

if [ "$C4" = "1" ]; then
  make_env confucius4 3.11 requirements-confucius4.lock.txt
  "$AUDIO/envs/confucius4/bin/python" -c "import mlx_audio; print('confucius4 env OK')"
fi

echo "=== [3/5] music / sound-effect environments ==="
if [ "$MUSIC" = "1" ]; then VOICESTUDIO_AUDIO_MODELS="$AUDIO" bash engine/setup_acestep_env.sh; else echo "music: skipped (--music)"; fi
if [ "$SFX" = "1" ]; then VOICESTUDIO_AUDIO_MODELS="$AUDIO" bash engine/setup_sao_env.sh; else echo "sound effects: skipped (--sfx)"; fi

echo "=== [4/5] model weights ==="
if [ "$WEIGHTS" = "0" ]; then
  echo "skipped (--no-weights)"
else
  if [ ! -f "$AUDIO/omnivoice/model.safetensors" ]; then
    echo "OmniVoice (k2-fsa/OmniVoice, about 3 GB, CC-BY-NC 4.0: personal / non-commercial use only)"
    if confirm "Download it into $AUDIO/omnivoice ?"; then
      HF_HUB_DISABLE_XET=1 "$AUDIO/envs/omnivoice/bin/python" -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download('k2-fsa/OmniVoice', local_dir=sys.argv[1]))" "$AUDIO/omnivoice"
    else echo "skipped."; fi
  else echo "OmniVoice weights already in place."; fi
  if [ "$C4" = "1" ]; then
    echo "Confucius4-TTS MLX int8 (mlx-community/Confucius4-TTS-mlx-int8, about 2.6 GB, Apache-2.0) into the Hugging Face cache"
    if confirm "Download it now?"; then
      HF_HUB_DISABLE_XET=1 "$AUDIO/envs/confucius4/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download('mlx-community/Confucius4-TTS-mlx-int8'))"
    else echo "skipped."; fi
  fi
  if [ "$MUSIC" = "1" ] && [ ! -f weights/DONE_audio ]; then
    echo "ACE-Step 1.5 weights (about 10 GB, resumable, sha256-verified)"
    if confirm "Download them now?"; then caffeinate -i bash weights/dl_watchdog_audio.sh; else echo "skipped."; fi
  fi
  if [ "$SFX" = "1" ] && [ ! -f weights/DONE_sao ]; then
    echo "Stable Audio Open 1.0 is gated: open https://huggingface.co/stabilityai/stable-audio-open-1.0, accept the licence, then run  hf auth login"
    if confirm "Download the weights now (needs that login)?"; then caffeinate -i bash weights/dl_watchdog_sao.sh; else echo "skipped."; fi
  fi
fi

echo "=== [5/5] done ==="
echo "F5-TTS-TH-V2 (Thai only) is optional and not downloaded: put its files (model_350000.pt, vocab.txt) in $AUDIO/f5-th-v2 if you have them."
echo "Start it with:  ./start.sh    (or double-click 'Start HaloVoiceStudio.command')  then open http://127.0.0.1:8097"
