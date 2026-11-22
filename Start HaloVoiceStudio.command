#!/bin/bash
# Double-click in Finder to start HaloVoiceStudio and open it in the browser.
# Keep this Terminal window open while you use it; closing the window stops the server.
cd "$(dirname "$0")" || exit 1
exec ./start.sh
