"""Which Drama-3 Thai edition (gguf file) the voice studio uses: the one the user chose in the Models window (or `models use ID`), else
the first one that is installed. VOICESTUDIO_DRAMA3=max|pro|turbo|anygpu overrides it. Read again at every job, so a switch needs no restart.
Standard library only."""
from __future__ import annotations

import os

import model_manager

FILES = {
    "max": "drama3-thai-max-12gb.gguf",
    "pro": "drama3-thai-pro-8gb.gguf",
    "turbo": "drama3-thai-turbo-8gb.gguf",
    "anygpu": "drama3-thai-anygpu-4gb.gguf",
}
DEFAULT = "max"


def selected() -> str:
    pick = os.environ.get("VOICESTUDIO_DRAMA3") or (model_manager.chosen("drama3") or "").removeprefix("drama3-")
    return pick if pick in FILES else DEFAULT


def filename() -> str:
    return FILES[selected()]
