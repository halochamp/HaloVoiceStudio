#!/bin/bash
# Double-click in Finder: checks this Mac, gets HaloVoiceStudio ready and opens its page. Models are downloaded with the button on the page.
cd "$(dirname "$0")" || exit 1
./install.sh || { read -r -p "Press Return to close this window." _; exit 1; }
exec ./start.sh
