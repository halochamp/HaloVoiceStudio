#!/bin/bash
# install.sh — get HaloVoiceStudio ready on an Apple Silicon Mac.
#
#   ./install.sh                  check the system and list the models
#   ./install.sh ID [ID ...]      ... and download models here in the Terminal: drama3-anygpu, omnivoice, ace-step, ...
#
# The easy way to get models is the "โมเดล" button of the page: download, stop, delete, choose. The same from the command line:
#   python3 voicestudio.py models          (then: models download|cancel|delete|use ID)
# Models go to ~/Models/AudioStudio (change it with VOICESTUDIO_AUDIO_MODELS); a download goes on where it stopped, and every big file is checked.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
case "${1:-}" in -h|--help) sed -n '2,9p' install.sh; exit 0 ;; -*) echo "unknown option: $1  (try --help)"; exit 2 ;; esac

echo "=== checking the system ==="
[ "$(uname -s)" = "Darwin" ] || { echo "[error] macOS only."; exit 1; }
[ "$(uname -m)" = "arm64" ] || { echo "[error] Apple Silicon (M1 or newer) is required; this Mac is $(uname -m)."; exit 1; }
RAM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
echo "macOS on Apple Silicon, ${RAM_GB} GB RAM - OK"
PATH="/opt/homebrew/bin:/usr/local/bin:$PATH" command -v ffmpeg >/dev/null 2>&1 || echo "[warn] ffmpeg is not installed (it makes the .m4a files):  brew install ffmpeg"

if [ "$#" -gt 0 ]; then
  echo "=== downloading: $* ==="
  caffeinate -i python3 model_manager.py install "$@"
fi
echo
python3 model_manager.py list
echo
echo "Start it with:  ./start.sh    (or double-click 'Start HaloVoiceStudio.command'). Get models with the button at the top right of the page."
