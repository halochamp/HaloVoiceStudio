#!/bin/bash
# Start the HaloVoiceStudio server (http://127.0.0.1:8097). Safe to run twice: if it is already up, it only opens the page.
#   ./start.sh               start (or reuse) the server and open the browser
#   ./start.sh --no-browser  headless, used by voicestudio.py
# The server is standard-library only, so any python3 works; the voice models run in the uv envs under ~/Models/AudioStudio/envs
# (one process per job, so the models leave RAM when the job ends).
cd "$(dirname "$0")" || exit 1
PORT="${VOICESTUDIO_PORT:-8097}"
URL="http://127.0.0.1:$PORT"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

if lsof -ti "tcp:$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "HaloVoiceStudio is already running at $URL"
  [ "$1" != "--no-browser" ] && open "$URL"
  exit 0
fi

[ "$1" != "--no-browser" ] && (sleep 2; open "$URL") &
exec python3 server.py
