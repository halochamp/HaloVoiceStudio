#!/bin/bash
# Double-click in Finder: installs HaloVoiceStudio (speech environments + OmniVoice weights; add --music / --sfx in Terminal for the rest).
cd "$(dirname "$0")" || exit 1
./install.sh
echo
read -r -p "Press Return to close this window." _
