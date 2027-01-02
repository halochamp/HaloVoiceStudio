#!/usr/bin/env python3
"""VoiceStudio: a local web UI + job queue for voices and sound: Thai/English speech (Drama-3 Thai, OmniVoice), music (ACE-Step 1.5)
and sound effects (Stable Audio Open 1.0); the last two run in their own uv envs once their weights are complete.

Standard library only, binds to 127.0.0.1.  One subprocess per job (engine/speech_job.py, music_job.py, sfx_job.py), so every model leaves RAM
when the job ends; one job at a time.

    python3 server.py            # http://127.0.0.1:8097

Licences carried by the page: OmniVoice weights are CC-BY-NC (non-commercial only); some template voices are personal-use only
(their own voice.json says so); ACE-Step is MIT; Stable Audio Open is under the Stability AI Community License.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import random
import re
import shlex
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import drama3_edition
import idle_exit
import model_list
import model_manager

IDLE = idle_exit.Idle()     # ends the server after 24 hours without use

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = int(os.environ.get("VOICESTUDIO_PORT", "8097"))
OUT = Path(os.environ.get("VOICESTUDIO_OUT", ROOT / "outputs"))
STATIC = ROOT / "index.html"
STATIC_KINDS = {".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".webp": "image/webp"}      # the files in static/
VOICES_DIR = Path(os.environ.get("VOICESTUDIO_VOICES", ROOT / "voices"))          # <id>/ref_voice.wav + ref_voice.txt (+ voice.json)
WATCHDOG = Path(os.environ.get("VOICESTUDIO_WATCHDOG", ROOT / "weights"))   # the lists of every model's files (model_manager.py reads them too)
# Python envs and model WEIGHTS live outside the repository, under ~/Models/AudioStudio (override: VOICESTUDIO_AUDIO_MODELS).
AUDIO_MODELS = Path(os.environ.get("VOICESTUDIO_AUDIO_MODELS", Path.home() / "Models/AudioStudio"))
ENVS = Path(os.environ.get("VOICESTUDIO_ENVS", AUDIO_MODELS / "envs"))
JOB_PYTHON = Path(os.environ.get("VOICESTUDIO_PYTHON", ENVS / "speech/bin/python"))        # runs engine/speech_job.py
OMNI_PYTHON = Path(os.environ.get("VOICESTUDIO_OMNI_PYTHON", ENVS / "omnivoice/bin/python"))   # runs the OmniVoice worker
OMNI_DIR = Path(os.environ.get("VOICESTUDIO_OMNI_DIR", AUDIO_MODELS / "omnivoice"))
DRAMA3_DIR = Path(os.environ.get("VOICESTUDIO_DRAMA3_DIR", AUDIO_MODELS / "drama3-thai"))
ACE_PYTHON = Path(os.environ.get("VOICESTUDIO_ACE_PYTHON", ENVS / "acestep/bin/python"))   # uv env that holds ACE-Step and nothing else
ACE_RUN_DIR = Path(os.environ.get("VOICESTUDIO_ACE_RUN_DIR", AUDIO_MODELS / "envs/acestep-ckpt"))       # symlinks to the weights + its own copies of the .py files
SAO_PYTHON = Path(os.environ.get("VOICESTUDIO_SAO_PYTHON", AUDIO_MODELS / "envs/sao/bin/python"))        # uv env that holds Stable Audio Open and nothing else
SFX_RUNNER = shlex.split(os.environ["VOICESTUDIO_SFX_RUNNER"]) if os.environ.get("VOICESTUDIO_SFX_RUNNER") else [str(SAO_PYTHON), str(ROOT / "engine/sfx_job.py")]
MUSIC_RUNNER = shlex.split(os.environ["VOICESTUDIO_MUSIC_RUNNER"]) if os.environ.get("VOICESTUDIO_MUSIC_RUNNER") else [str(ACE_PYTHON), str(ROOT / "engine/music_job.py")]
RUNNER = shlex.split(os.environ["VOICESTUDIO_RUNNER"]) if os.environ.get("VOICESTUDIO_RUNNER") else [str(JOB_PYTHON), str(ROOT / "engine/speech_job.py")]
SKIP_READY = os.environ.get("VOICESTUDIO_SKIP_READY") == "1"           # tests with a fake runner have no models
# Optional guard: ports of other large local model servers (e.g. an LLM on :8085). Empty by default; with ports set, music jobs are refused while one is open.
BIG_PORTS = [int(p) for p in os.environ.get("VOICESTUDIO_BIG_PORTS", "").split(",") if p.strip()]

DEFAULTS = {"engine": "drama3", "voice": "default", "speed": 1.0}
# Reading speed when none is given, per engine: OmniVoice 1.15 (judged by ear at 1.0 / 1.1 / 1.2: 1.1 a little slow, 1.2 a little fast).
# An explicit speed always wins.
ENGINE_DEFAULT_SPEED = {"drama3": 1.0, "omnivoice": 1.15}   # Drama-3 has no speed control: the job always sends 1.0
SPEED_RANGE = (0.8, 1.2)
MUSIC_SECONDS = (10.0, 180.0)   # ACE-Step takes 10-600 s; the cap keeps one job inside a sensible time on this Mac
MUSIC_DEFAULT_SECONDS = 30.0
MUSIC_CACHE_MIB = int(os.environ.get("VOICESTUDIO_ACE_CACHE_MIB", "128"))   # MLX buffer-cache cap: without it 22 GiB of used buffers stay while the sound is decoded
MUSIC_BITS_CHOICES = (32, 16, 8)   # model precision of ACE-Step (engine/music_job.py): 16 = bfloat16, 8 = bfloat16 + 8-bit DiT (float16 gave NaN with lyrics)
MUSIC_BITS_DEFAULT = int(os.environ.get("VOICESTUDIO_ACE_BITS", "32"))
MUSIC_ALLOW_WITH_BIG = os.environ.get("VOICESTUDIO_MUSIC_WITH_BIG") == "1"   # music needs about 10 GiB (engine/music_job.py): refuse while a big model server from VOICESTUDIO_BIG_PORTS is up unless this is set
SFX_SECONDS = (1.0, 47.0)       # Stable Audio Open's own limit
SFX_DEFAULT_SECONDS = 10.0
SFX_STEPS = (10, 200)
SFX_DEFAULT_STEPS = 100
MAX_PROMPT = 500                # ACE-Step's caption limit is < 512 characters
MAX_LYRICS = 4000
LANG_RE = re.compile(r"^(unknown|[a-z]{2,3})$")
MAX_TEXT = 30000
MAX_NAME = 60
KEEP_JOBS = 300
VOICE_ID_RE = re.compile(r"^[a-z0-9_-]{1,32}$")


# Voice DESIGN (OmniVoice): comma-separated traits, at most one per group (OmniVoice's own vocabulary, omnivoice/utils/voice_design.py).
DESIGN_TRAITS = {
    "gender": ["male", "female"],
    "age": ["child", "teenager", "young adult", "middle-aged", "elderly"],
    "pitch": ["very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"],
    "style": ["whisper"],
    "accent": ["american accent", "british accent", "australian accent", "chinese accent", "canadian accent", "indian accent",
               "korean accent", "portuguese accent", "russian accent", "japanese accent"],
}


# kind: speech, music (ACE-Step) and sfx (Stable Audio Open). An engine is "ready" only when every file of its model is here with its exact
# size (model_manager.py downloads them) AND its Python environment exists.
ENGINES = {
    "drama3": {"kind": "speech", "label": "Drama-3 Thai",
               "about": "Thai + English (44.1 kHz, runs on audio.cpp Metal), clones a reference voice "
                        "and supports inline emotion tags [whispering, tense] / [excited, energetic] / [warm, reflective] and multi-speaker <|speaker:N|>; "
                        "about 1.5-1.8x faster than real time on an M5 Pro; the default engine",
               "license": "Fish Audio Community License v1.0 (free commercial < USD 500k/yr; show 'Built with Fish Audio'; no hosted TTS API)",
               "notice": "Built with Fish Audio"},
    "omnivoice": {"kind": "speech", "label": "OmniVoice",
                  "about": "Thai + English (reads English directly); can also design a voice from traits",
                  "license": "CC-BY-NC 4.0: personal / non-commercial use only"},
    "acestep": {"kind": "music", "label": "ACE-Step 1.5", "about": "text to music (songs, background music); low RAM: about 10 GiB at 32 bit, its layers are read from the SSD",
                "license": "MIT", "manifest": "manifest_audio.txt", "model": "ace-step",
                "dest": AUDIO_MODELS / "ACE-Step-1.5", "runner": ROOT / "engine/music_job.py"},
    "sao": {"kind": "sfx", "label": "Stable Audio Open 1.0", "about": "text to sound effects and ambience, up to 47 s stereo",
            "license": "Stability AI Community License (free below US$1M yearly revenue; show 'Powered by Stability AI')",
            "manifest": "manifest_sao.txt", "model": "stable-audio",
            "dest": AUDIO_MODELS / "stable-audio-open-1.0", "runner": ROOT / "engine/sfx_job.py",
            "notice": "Powered by Stability AI"},
}


class BadRequest(Exception):
    def __init__(self, message: str, hint: str = "", status: int = 400):
        super().__init__(message)
        self.message, self.hint, self.status = message, hint, status


# ── state ────────────────────────────────────────────────────────────────────
JOBS: dict[str, dict] = {}
LOCK = threading.RLock()
QUEUE: "queue.Queue[str]" = queue.Queue()
PROCS: dict[str, subprocess.Popen] = {}
CANCELLED: set[str] = set()
PREFIX = "[voicestudio] "


def now() -> float:
    return time.time()


def port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((HOST, port)) == 0


def not_a_model_server(port: int) -> bool:
    """True when something else holds the port: it answers HTTP 404 on both /health and /v1/models (an unrelated local web server on
    :8080 used to block every order for good).  No answer, or any other answer, counts as a model server: one that is still loading
    does not answer yet and already holds the memory."""
    import urllib.error

    codes = []
    for path in ("/health", "/v1/models"):
        try:
            urllib.request.urlopen(f"http://{HOST}:{port}{path}", timeout=1.0).close()
            return False
        except urllib.error.HTTPError as exc:
            codes.append(exc.code)
        except (OSError, ValueError):
            return False
    return codes == [404, 404]


def big_models_up() -> list[dict]:
    """Large local model servers listening on VOICESTUDIO_BIG_PORTS (none by default). Speech and sound effects never refuse; only music does."""
    found = []
    for port in BIG_PORTS:
        if port_open(port) and not not_a_model_server(port):
            name = ""
            try:
                with urllib.request.urlopen(f"http://{HOST}:{port}/v1/models", timeout=1.5) as resp:
                    name = str(json.load(resp)["data"][0]["id"]).replace("\\", "/").split("/")[-1][:80]
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                pass
            found.append({"port": port, "name": name})
    return found


# ── engines ──────────────────────────────────────────────────────────────────
def read_manifest(path: Path) -> list[dict]:
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split("|")
            if len(parts) == 5:
                rows.append({"path": parts[1], "size": int(parts[2]), "dest": os.path.expanduser(model_list.place(parts[4]))})
    except (OSError, ValueError):
        pass
    return rows


GET_MODEL = "Open Models on the page and press Download, or run: python3 voicestudio.py models download ID"


def engine_state(engine_id: str) -> dict:
    """{"ready": bool, "reason": code, "hint": text}; a slot engine is ready only when its weights are complete AND its runner exists."""
    spec = ENGINES[engine_id]
    if SKIP_READY and spec["kind"] == "speech":
        return {"ready": True, "reason": "skipped (test mode)"}
    if spec["kind"] == "speech":
        checks = [(JOB_PYTHON, "the speech Python environment"),
                  (ROOT / "engine/speech_job.py", "engine/speech_job.py")]
        if engine_id == "drama3":
            checks += [(ROOT / "engine/worker_drama3.py", "engine/worker_drama3.py"),
                       (DRAMA3_DIR / "bin/audiocpp_cli", "the audio.cpp program"),
                       (DRAMA3_DIR / drama3_edition.filename(), f"the Drama-3 Thai model ({drama3_edition.selected()})")]
        else:
            checks += [(OMNI_PYTHON, "the OmniVoice Python environment"), (OMNI_DIR / "model.safetensors", "the OmniVoice weights")]
        if not os.environ.get("VOICESTUDIO_RUNNER"):
            for path, what in checks:
                if not path.is_file():
                    return {"ready": False, "reason": "engine_files_missing", "hint": f"{spec['label']}: {what} is missing. {GET_MODEL} ({path})"}
        return {"ready": True, "reason": "ok"}
    rows = read_manifest(WATCHDOG / spec["manifest"])
    missing = [r["path"] for r in rows if not Path(r["dest"]).is_file() or Path(r["dest"]).stat().st_size != r["size"]]
    if not rows or missing:
        return {"ready": False, "reason": "model_not_installed", "model": spec["model"],
                "hint": f"{spec['label']} is not downloaded, or not completely. {GET_MODEL.replace(' ID', ' ' + spec['model'])}"}
    override, python, env_name = ("VOICESTUDIO_MUSIC_RUNNER", ACE_PYTHON, "acestep") if spec["kind"] == "music" else ("VOICESTUDIO_SFX_RUNNER", SAO_PYTHON, "sao")
    if not os.environ.get(override):
        for path, what in ((python, f"the {env_name} Python environment"), (spec["runner"], f"the {spec['kind']} runner")):
            if not Path(path).is_file():
                return {"ready": False, "reason": "engine_files_missing", "hint": f"{spec['label']}: {what} is missing. {GET_MODEL} ({path})"}
    return {"ready": True, "reason": "ok"}


def default_engine() -> str:
    """The speech engine of an order that names none: Drama-3, or the other one when only that is on this Mac."""
    return next((e for e in (DEFAULTS["engine"], "omnivoice") if engine_state(e)["ready"]), DEFAULTS["engine"])


def list_voices() -> list[dict]:
    rows = [{"id": "default", "label": "เสียงมาตรฐาน", "gender": "", "note": "", "builtin": True}]
    try:
        folders = sorted(d for d in VOICES_DIR.iterdir() if d.is_dir() and VOICE_ID_RE.match(d.name))
    except OSError:
        return rows
    for folder in folders:
        if folder.name == "default" or not (folder / "ref_voice.wav").is_file() or not (folder / "ref_voice.txt").is_file():
            continue
        try:
            meta = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        rows.append({"id": folder.name, "label": str(meta.get("label") or folder.name), "gender": str(meta.get("gender") or ""),
                     "note": str(meta.get("license") or ""), "builtin": False})
    return rows


def status() -> dict:
    with LOCK:
        busy = [j for j in JOBS.values() if j["status"] in ("queued", "running")]
    engines = {}
    for eid, spec in ENGINES.items():
        state = engine_state(eid)
        engines[eid] = {"kind": spec["kind"], "label": spec["label"], "about": spec["about"], "license": spec["license"],
                         "notice": spec.get("notice", ""), **state}
    return {"ok": True, "engines": engines, "defaults": DEFAULTS, "design_traits": DESIGN_TRAITS, "estimates": estimates(), "busy": bool(busy),
            "running_job": next((j["id"] for j in busy if j["status"] == "running"), None),
            "queued": sum(1 for j in busy if j["status"] == "queued"), "big_models_up": big_models_up(),
            "ready": any(e["ready"] for e in engines.values() if e["kind"] == "speech"), "port": PORT}


def estimates() -> dict:
    """Seconds of work per input character, from this machine's own finished jobs (median per engine; includes the model load).
    Rough on purpose: it only warns the user how long a long text will take before they start it."""
    with LOCK:
        done = [j for j in JOBS.values() if j["status"] == "done" and j.get("elapsed_sec") and j["params"].get("text")
                and j["params"].get("engine") in ENGINES]   # old jobs of a removed engine stay on disk (they broke the whole status)
    out: dict[str, dict] = {}
    for engine in {j["params"]["engine"] for j in done}:
        if ENGINES[engine]["kind"] == "music":  # scales with the length of the song, not of the prompt
            rates = sorted(j["elapsed_sec"] / j["params"]["seconds"] for j in done if j["params"]["engine"] == engine and j["params"].get("seconds"))
            if rates:
                out[engine] = {"seconds_per_second": round(rates[len(rates) // 2], 3), "samples": len(rates)}
            continue
        if ENGINES[engine]["kind"] == "sfx":  # Stable Audio Open always denoises a 47 s window and trims it (10 s and 47 s both took ~27 s): cost follows the steps
            rates = sorted(j["elapsed_sec"] / j["params"]["steps"] for j in done if j["params"]["engine"] == engine and j["params"].get("steps"))
            if rates:
                out[engine] = {"seconds_per_step": round(rates[len(rates) // 2], 3), "samples": len(rates)}
            continue
        rates = sorted(j["elapsed_sec"] / len(j["params"]["text"]) for j in done if j["params"]["engine"] == engine)
        out[engine] = {"seconds_per_char": round(rates[len(rates) // 2], 4), "samples": len(rates)}
    return out


def parse_design(raw: object) -> str:
    """'female, young adult' -> the same string, after checking every trait is in OmniVoice's vocabulary with one per group."""
    items = [t.strip().casefold() for t in str(raw or "").split(",") if t.strip()]
    seen: dict[str, str] = {}
    for item in items:
        group = next((g for g, traits in DESIGN_TRAITS.items() if item in traits), None)
        if group is None:
            raise BadRequest(f"Unknown voice trait '{item}'", "Traits (one per group): " + "; ".join(f"{g}: {', '.join(t)}" for g, t in DESIGN_TRAITS.items()))
        if group in seen:
            raise BadRequest(f"Two {group} traits: '{seen[group]}' and '{item}'", "Use at most one trait per group.")
        seen[group] = item
    return ", ".join(items)


# ── requests -> jobs ─────────────────────────────────────────────────────────
def parse_music(body: dict, engine: str) -> dict:
    text = re.sub(r"[ \t]+", " ", str(body.get("text") or "")).strip()
    if not text:
        raise BadRequest("The prompt is required", "Describe the music: style, mood, instruments, tempo. English works best, e.g. 'calm piano, 70 bpm, soft strings'.")
    if len(text) > MAX_PROMPT:
        raise BadRequest(f"The prompt is longer than {MAX_PROMPT} characters", "ACE-Step reads a short caption; put the words to be sung in --lyrics.")
    lyrics = str(body.get("lyrics") or "").strip()
    if len(lyrics) > MAX_LYRICS:
        raise BadRequest(f"The lyrics are longer than {MAX_LYRICS} characters", "Shorten them, or split the song into two jobs.")
    try:
        seconds = float(body.get("seconds", MUSIC_DEFAULT_SECONDS))
    except (TypeError, ValueError):
        raise BadRequest("seconds must be a number", f"{MUSIC_SECONDS[0]:g} to {MUSIC_SECONDS[1]:g}.") from None
    if not MUSIC_SECONDS[0] <= seconds <= MUSIC_SECONDS[1]:
        raise BadRequest(f"seconds must be between {MUSIC_SECONDS[0]:g} and {MUSIC_SECONDS[1]:g}", "A longer piece takes proportionally longer.")
    language = str(body.get("language") or "unknown").strip().casefold()
    if not LANG_RE.match(language):
        raise BadRequest(f"Unknown language '{language}'", "Use a two-letter code such as en, th, ja, zh, or leave it out (the model decides).")
    try:
        seed = int(body["seed"]) if body.get("seed") not in (None, "") else random.randrange(2**31)
    except (TypeError, ValueError):
        raise BadRequest("seed must be a whole number or empty", "For example 7. The language model plans differently every run, so the same seed does not repeat a piece.") from None
    if seed < 0:
        raise BadRequest("seed must not be negative", "Use 0 or a positive whole number, or leave it empty for a random one.")
    try:
        bits = int(body.get("bits") or MUSIC_BITS_DEFAULT)
    except (TypeError, ValueError):
        bits = 0
    if bits not in MUSIC_BITS_CHOICES:
        raise BadRequest(f"bits must be one of {', '.join(map(str, MUSIC_BITS_CHOICES))}",
                         "32 = highest quality and least RAM (default: its layers are read from the SSD), 16 = bfloat16, 8 = bfloat16 + 8-bit DiT: no faster on long songs, about 6 GiB more RAM. 4 bit was tested and drifts too far from the original sound.")
    name = re.sub(r"\s+", " ", str(body.get("name") or "")).strip()[:MAX_NAME]
    return {"engine": engine, "text": text, "lyrics": lyrics, "seconds": round(seconds, 1), "language": language, "seed": seed, "name": name,
            "lm": str(body.get("lm", "true")).casefold() not in ("false", "0", "no"), "bits": bits}


def parse_sfx(body: dict, engine: str) -> dict:
    text = re.sub(r"[ \t]+", " ", str(body.get("text") or "")).strip()
    if not text:
        raise BadRequest("The prompt is required", "Describe the sound in English, e.g. 'heavy rain on a tin roof, distant thunder'.")
    if len(text) > MAX_PROMPT:
        raise BadRequest(f"The prompt is longer than {MAX_PROMPT} characters", "Shorten it: one sound or scene per job.")
    negative = re.sub(r"\s+", " ", str(body.get("negative") or "")).strip()
    if len(negative) > MAX_PROMPT:
        raise BadRequest(f"The negative prompt is longer than {MAX_PROMPT} characters", "Shorten it.")
    try:
        seconds = float(body.get("seconds", SFX_DEFAULT_SECONDS))
    except (TypeError, ValueError):
        raise BadRequest("seconds must be a number", f"{SFX_SECONDS[0]:g} to {SFX_SECONDS[1]:g}.") from None
    if not SFX_SECONDS[0] <= seconds <= SFX_SECONDS[1]:
        raise BadRequest(f"seconds must be between {SFX_SECONDS[0]:g} and {SFX_SECONDS[1]:g}", "Stable Audio Open makes at most 47 seconds per sound.")
    try:
        steps = int(body.get("steps", SFX_DEFAULT_STEPS))
    except (TypeError, ValueError):
        raise BadRequest("steps must be a whole number", f"{SFX_STEPS[0]} to {SFX_STEPS[1]}; 100 is the default.") from None
    if not SFX_STEPS[0] <= steps <= SFX_STEPS[1]:
        raise BadRequest(f"steps must be between {SFX_STEPS[0]} and {SFX_STEPS[1]}", "Fewer steps are faster and rougher.")
    try:
        seed = int(body["seed"]) if body.get("seed") not in (None, "") else random.randrange(2**31)
    except (TypeError, ValueError):
        raise BadRequest("seed must be a whole number or empty", "For example 7. The same seed and prompt give the same sound again.") from None
    if seed < 0:
        raise BadRequest("seed must not be negative", "Use 0 or a positive whole number, or leave it empty for a random one.")
    name = re.sub(r"\s+", " ", str(body.get("name") or "")).strip()[:MAX_NAME]
    return {"engine": engine, "text": text, "negative": negative, "seconds": round(seconds, 1), "steps": steps, "seed": seed, "name": name}


def parse_params(body: dict) -> dict:
    if not isinstance(body, dict):
        raise BadRequest("The request must be a JSON object")
    engine = str(body.get("engine") or default_engine()).strip().casefold()
    if engine not in ENGINES:
        raise BadRequest(f"Unknown engine '{engine}'", "Engines: " + ", ".join(ENGINES))
    spec = ENGINES[engine]
    if spec["kind"] != "speech":
        state = engine_state(engine)
        if not state["ready"]:
            raise BadRequest(f"{spec['label']} is not ready ({state['reason']})", state.get("hint", ""), status=503)
        if spec["kind"] == "music":
            return parse_music(body, engine)
        if spec["kind"] == "sfx":
            return parse_sfx(body, engine)
        raise BadRequest(f"{spec['label']} has no job type yet", "Only speech and music jobs can run.", status=503)
    text = str(body.get("text") or "").strip()
    if not text:
        raise BadRequest("The text is required", "Give the words to read (Thai or English). Both engines read Thai and English.")
    if len(text) > MAX_TEXT:
        raise BadRequest(f"The text is longer than {MAX_TEXT} characters", "Split it into several jobs.")
    voice = str(body.get("voice") or DEFAULTS["voice"]).strip()
    valid_voices = {v["id"] for v in list_voices()}
    if engine == "drama3":
        valid_voices.add("native")
    if voice not in valid_voices:
        raise BadRequest(f"Unknown voice '{voice}'", "List the voices with `voices`: " + ", ".join(sorted(valid_voices)))
    try:
        asked = body.get("speed")
        speed = float(asked) if asked not in (None, "") else ENGINE_DEFAULT_SPEED.get(engine, DEFAULTS["speed"])
    except (TypeError, ValueError):
        raise BadRequest("speed must be a number", "0.8 (slower) to 1.2 (faster); 1.0 is natural.") from None
    if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
        raise BadRequest(f"speed must be between {SPEED_RANGE[0]} and {SPEED_RANGE[1]}", "0.8 (slower) to 1.2 (faster); 1.0 is natural.")
    if engine == "drama3":
        speed = 1.0   # no speed control: one value, so a job never claims a speed the model did not apply
    design = parse_design(body.get("design"))
    if design and engine != "omnivoice":
        raise BadRequest("Voice design needs the OmniVoice engine", "Use --engine omnivoice, or pick a reference voice with --voice.")
    try:
        seed = int(body["seed"]) if body.get("seed") not in (None, "") else random.randrange(2**31)
    except (TypeError, ValueError):
        raise BadRequest("seed must be a whole number or empty", "For example 7. The same seed and traits give a similar voice again.") from None
    if seed < 0:
        raise BadRequest("seed must not be negative", "Use 0 or a positive whole number, or leave it empty for a random one.")
    name = re.sub(r"\s+", " ", str(body.get("name") or "")).strip()[:MAX_NAME]
    return {"engine": engine, "text": text, "voice": voice, "speed": round(speed, 2), "name": name,
            "design": design or None, "seed": seed if design else None,
            "keep_pieces": bool(body.get("keep_pieces"))}


def build_command(job: dict, outdir: Path) -> list[str]:
    p = job["params"]
    if ENGINES[p["engine"]]["kind"] == "sfx":
        cmd = [*SFX_RUNNER, "--text-file", str(outdir / "script.txt"), "--name", (p["name"] or "prompt") + ".txt", "--engine", p["engine"],
               "--out-dir", str(outdir), "--weights-dir", str(ENGINES[p["engine"]]["dest"]), "--seconds", str(p["seconds"]),
               "--seed", str(p["seed"]), "--steps", str(p["steps"])]
        if p["negative"]:
            cmd += ["--negative-file", str(outdir / "negative.txt")]
        return cmd
    if ENGINES[p["engine"]]["kind"] == "music":
        cmd = [*MUSIC_RUNNER, "--text-file", str(outdir / "script.txt"), "--name", (p["name"] or "prompt") + ".txt", "--engine", p["engine"],
               "--out-dir", str(outdir), "--weights-dir", str(ENGINES[p["engine"]]["dest"]), "--run-dir", str(ACE_RUN_DIR),
               "--seconds", str(p["seconds"]), "--seed", str(p["seed"]), "--language", p["language"]]
        if p["lyrics"]:
            cmd += ["--lyrics-file", str(outdir / "lyrics.txt")]
        if not p["lm"]:
            cmd.append("--no-lm")
        if p["bits"] != 32:
            cmd += ["--bits", str(p["bits"])]
        return cmd
    cmd = [*RUNNER, "--text-file", str(outdir / "script.txt"), "--name", (p["name"] or "script") + ".txt", "--engine", p["engine"],
           "--voice", p["voice"], "--speed", str(p["speed"]), "--out-dir", str(outdir), "--voices-dir", str(VOICES_DIR),
           "--omni-python", str(OMNI_PYTHON), "--omni-dir", str(OMNI_DIR), "--drama3-dir", str(DRAMA3_DIR)]
    if p["design"]:
        cmd += ["--design", p["design"], "--seed", str(p["seed"])]
    if p.get("keep_pieces"):
        cmd.append("--keep-pieces")
    return cmd


def public_job(job: dict) -> dict:
    keep = ("id", "status", "stage", "message", "created", "started", "finished", "pieces_done", "pieces", "eta_s", "percent",
            "warnings", "error", "duration_sec", "elapsed_sec", "files", "returncode", "kind")
    out = {k: job.get(k) for k in keep}
    params = dict(job["params"])
    params["chars"] = len(params["text"])
    params["text"] = params["text"][:200]  # the full script is in script.txt
    out["params"] = params
    out["dir"] = str(OUT / job["id"])
    return out


def create_job(params: dict) -> dict:
    state = engine_state(params["engine"])
    if not state["ready"]:
        raise BadRequest(f"{ENGINES[params['engine']]['label']} is not ready ({state['reason']})", state.get("hint", ""), status=503)
    if ENGINES[params["engine"]]["kind"] == "music" and not MUSIC_ALLOW_WITH_BIG:
        up = big_models_up()
        if up:
            raise BadRequest("The big language model is running; music generation needs about 10 GiB on top of it",
                             "Close that server first (or set VOICESTUDIO_MUSIC_WITH_BIG=1 if you know it fits), then submit again. "
                             f"Running: {', '.join(':' + str(m['port']) for m in up)}.", status=409)
    job_id = f"s-{time.strftime('%Y%m%d-%H%M%S')}-{random.randrange(16**4):04x}"
    job = {"id": job_id, "kind": ENGINES[params["engine"]]["kind"], "status": "queued", "stage": "queued", "message": "Waiting in the queue", "params": params,
           "created": now(), "started": None, "finished": None, "pieces_done": 0, "pieces": 0, "eta_s": None, "percent": 0,
           "warnings": [], "error": None, "files": {}, "duration_sec": None, "elapsed_sec": None, "returncode": None, "synth_t0": None}
    with LOCK:
        JOBS[job_id] = job
    folder = OUT / job_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "script.txt").write_text(params["text"], encoding="utf-8")
    if params.get("lyrics"):
        (folder / "lyrics.txt").write_text(params["lyrics"], encoding="utf-8")
    if params.get("negative"):
        (folder / "negative.txt").write_text(params["negative"], encoding="utf-8")
    save_job(job)
    QUEUE.put(job_id)
    prune_jobs()
    return job


def save_job(job: dict) -> None:
    folder = OUT / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "job.json.tmp"
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, folder / "job.json")


def prune_jobs() -> None:
    with LOCK:
        finished = sorted((j for j in JOBS.values() if j["status"] not in ("queued", "running")), key=lambda j: j["created"])
        for job in finished[:-KEEP_JOBS] if len(finished) > KEEP_JOBS else []:
            JOBS.pop(job["id"], None)


def update(job: dict, **changes) -> None:
    with LOCK:
        job.update(changes)


def handle_line(job: dict, line: str) -> None:
    """One line of voice_runner.py's protocol -> job progress."""
    text = line.rstrip()
    if not text.startswith(PREFIX):
        return
    kind, _, rest = text[len(PREFIX):].partition(" ")
    try:
        data = json.loads(rest) if kind in ("progress", "result") else rest
    except ValueError:
        return
    if kind == "progress":
        stage, done, total = data.get("stage"), int(data.get("done") or 0), int(data.get("total") or 0)
        if stage == "synth":
            if job["synth_t0"] is None:
                update(job, synth_t0=time.monotonic())
            elapsed = time.monotonic() - job["synth_t0"]
            eta = int(elapsed / done * (total - done)) if done and total else None
            message = {"music": f"Generating the music: {done}%", "sfx": f"Generating the sound: step {done}/{total}"}.get(job["kind"], f"Reading piece {done}/{total}")
            update(job, stage="synth", pieces_done=done, pieces=total, eta_s=eta, message=message,
                   percent=round(10 + 80 * done / total, 1) if total else 10)
        elif stage == "compose":   # music Stage 1: the language model writes the song plan (~90 s for 600 s)
            if job.get("compose_t0") is None:
                update(job, compose_t0=time.monotonic())
            elapsed = time.monotonic() - job["compose_t0"]
            eta = int(elapsed / done * (total - done)) if done and total else None
            update(job, stage="compose", message=f"Planning the song (language model): {done}%", eta_s=eta,
                   percent=max(job["percent"] or 0, round(5 + 5 * done / total, 1) if total else 5))
        elif stage == "master":
            update(job, stage="master", message="Mastering the loudness and encoding m4a", percent=93, eta_s=None)
        else:
            # never backwards: music's Stage 1 child reports "read" again, and Stage 2 reports "load" after "compose"
            percent = max(job["percent"] or 0, {"read": 2, "prepare": 4, "plan": 6, "resume": 8, "load": 5}.get(stage, job["percent"] or 0))
            update(job, stage=stage or job["stage"], message={"read": "Reading the text", "prepare": "Preparing the text",
                   "plan": "Splitting into pieces", "resume": "Resuming a cached plan", "load": "Loading the models"}.get(stage, stage), percent=percent,
                   pieces=total or job["pieces"])
    elif kind == "result":
        update(job, duration_sec=data.get("duration_sec"), elapsed_sec=(data.get("stats") or {}).get("elapsed_sec"),
               warnings=job["warnings"] + list(data.get("warnings") or []))
    elif kind == "ERROR":
        update(job, error=rest.strip())


def collect_files(outdir: Path) -> dict:
    names = {"audio": "audio.m4a", "report": "report.json", "script": "script.txt", "lyrics": "lyrics.txt", "log": "run.log"}
    return {key: name for key, name in names.items() if (outdir / name).is_file()}


def run_job(job_id: str) -> None:
    with LOCK:
        job = JOBS.get(job_id)
    if job is None or job["status"] != "queued":
        return
    outdir = OUT / job_id
    outdir.mkdir(parents=True, exist_ok=True)
    update(job, status="running", stage="starting", message="Starting the runner", started=now(), percent=1)
    save_job(job)
    log = open(outdir / "run.log", "w", encoding="utf-8")
    tail: list[str] = []
    try:
        proc = subprocess.Popen(build_command(job, outdir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "VOICESTUDIO_ACE_CACHE_MIB": str(MUSIC_CACHE_MIB),
                                                             "PATH": "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")})
    except OSError as exc:
        update(job, status="error", stage="error", error=f"Could not start the runner: {exc}", finished=now())
        log.close()
        save_job(job)
        return
    with LOCK:
        PROCS[job_id] = proc
    assert proc.stdout
    try:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            tail = (tail + [line.rstrip()])[-12:]
            handle_line(job, line)
        code = proc.wait()
    finally:
        proc.stdout.close()  # one pipe per job: leaving it open leaks a descriptor every job in a long-lived server
        log.close()
    with LOCK:
        PROCS.pop(job_id, None)
        cancelled = job_id in CANCELLED
        CANCELLED.discard(job_id)
    files = collect_files(outdir)
    if cancelled:
        update(job, status="cancelled", stage="cancelled", message="Cancelled", eta_s=None, returncode=code, finished=now(), files=files)
    elif code == 0 and "audio" in files:
        update(job, status="done", stage="done", message="Done", percent=100, eta_s=None, returncode=code, finished=now(), files=files)
    else:
        reason = job.get("error") or next((t for t in reversed(tail) if t.strip()), "the runner stopped without a message")
        update(job, status="error", stage="error", message="Failed", error=f"{reason} (exit {code}; see {outdir / 'run.log'})",
               eta_s=None, returncode=code, finished=now(), files=files)
    save_job(job)


def cancel_job(job_id: str) -> dict:
    with LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise BadRequest("Unknown job", status=404)
        if job["status"] == "queued":
            job.update(status="cancelled", stage="cancelled", message="Cancelled", finished=now())
            save_job(job)
            return job
        proc = PROCS.get(job_id)
        if job["status"] != "running" or proc is None:
            return job
        CANCELLED.add(job_id)
    try:
        os.killpg(proc.pid, signal.SIGTERM)  # the runner stops between pieces and closes its model workers; a piece in flight can take a few seconds
    except ProcessLookupError:
        return job

    def hard_kill() -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the whole group: the model worker processes are children of the runner
        except ProcessLookupError:
            pass
    threading.Timer(8.0, hard_kill).start()
    return job


def worker() -> None:
    while True:
        job_id = QUEUE.get()
        try:
            run_job(job_id)
        except Exception as exc:  # noqa: BLE001 - one bad job must not stop the queue
            with LOCK:
                job = JOBS.get(job_id)
            if job:
                update(job, status="error", stage="error", error=f"Internal error: {type(exc).__name__}: {exc}", finished=now())
                save_job(job)


def load_saved_jobs() -> None:
    """The gallery lives in outputs/<id>/job.json; a job that was running when the server died is marked failed."""
    if not OUT.is_dir():
        return
    for folder in sorted(OUT.iterdir()):
        try:
            job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if job.get("status") in ("queued", "running"):
            job.update(status="error", stage="error", message="Failed", error="The server stopped while this job was running", finished=now())
            (folder / "job.json").write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        job.setdefault("synth_t0", None)
        JOBS[job["id"]] = job


def gallery(limit: int = 60) -> list[dict]:
    with LOCK:
        jobs = sorted(JOBS.values(), key=lambda j: j["created"], reverse=True)
    return [public_job(j) for j in jobs if j["status"] == "done"][:limit]


# ── HTTP ─────────────────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    server_version = "VoiceStudio"

    def log_message(self, fmt, *args) -> None:  # noqa: D401 - keep the console quiet
        pass

    def send_json(self, payload, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def send_error_json(self, exc: BadRequest) -> None:
        self.send_json({"ok": False, "error": exc.message, "hint": exc.hint}, exc.status)

    def read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 8 * MAX_TEXT + 4096:  # a Thai character is 6 bytes as a JSON \uXXXX escape (the CLI sends ASCII JSON)
            raise BadRequest("The request is too large", status=413)
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            raise BadRequest("The request body is not valid JSON") from None

    def send_file(self, path: Path) -> None:
        try:
            size = path.stat().st_size
        except OSError:
            self.send_json({"ok": False, "error": "Not found"}, 404)
            return
        kinds = {".m4a": "audio/mp4", ".json": "application/json", ".js": "text/javascript; charset=utf-8", ".txt": "text/plain; charset=utf-8", ".log": "text/plain; charset=utf-8"}
        start, end, status_code = 0, size - 1, 200
        match = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
        if match and (match.group(1) or match.group(2)):
            if match.group(1):
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else size - 1
            else:
                start = max(0, size - int(match.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status_code = 206
        self.send_response(status_code)
        self.send_header("Content-Type", kinds.get(path.suffix, "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status_code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as handle:
                handle.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = handle.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        try:
            if path in ("/", "/index.html"):
                IDLE.used()
                raw = STATIC.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif (kind := STATIC_KINDS.get(Path(path).suffix)) and path == f"/static/{Path(path).name}" and (ROOT / path[1:]).is_file():
                raw = (ROOT / path[1:]).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path == "/api/status":
                self.send_json(status())
            elif path == "/models.js":
                self.send_file(ROOT / "models.js")
            elif path == "/api/models":
                self.send_json(model_manager.overview())
            elif path == "/api/voices":
                self.send_json({"ok": True, "voices": list_voices()})
            elif path == "/api/jobs":
                with LOCK:
                    jobs = sorted(JOBS.values(), key=lambda j: j["created"], reverse=True)[:60]
                self.send_json({"ok": True, "jobs": [public_job(j) for j in jobs]})
            elif path.startswith("/api/jobs/"):
                with LOCK:
                    job = JOBS.get(path.split("/")[3])
                if job is None:
                    raise BadRequest("Unknown job", "Use `voicestudio.py jobs` or `gallery` to list job ids.", 404)
                self.send_json({"ok": True, "job": public_job(job)})
            elif path == "/api/gallery":
                self.send_json({"ok": True, "items": gallery()})
            elif path.startswith("/files/"):
                parts = path.split("/")
                if len(parts) != 4 or not re.fullmatch(r"s-[0-9]{8}-[0-9]{6}-[0-9a-f]{4}", parts[2]) \
                        or parts[3] not in ("audio.m4a", "report.json", "script.txt", "run.log"):
                    raise BadRequest("Not found", status=404)
                self.send_file(OUT / parts[2] / parts[3])
            else:
                raise BadRequest("Not found", status=404)
        except BadRequest as exc:
            self.send_error_json(exc)
        except Exception as exc:  # noqa: BLE001
            self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self) -> None:
        IDLE.used()
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/api/jobs":
                job = create_job(parse_params(self.read_body()))
                self.send_json({"ok": True, "job": public_job(job), "warnings": job["warnings"]})
            elif re.fullmatch(r"/api/jobs/[^/]+/cancel", path):
                self.send_json({"ok": True, "job": public_job(cancel_job(path.split("/")[3]))})
            elif path == "/api/models":
                body = self.read_body()
                if not model_manager.own_page(self.headers):
                    raise BadRequest("Refused: this order came from another page", status=403)
                with LOCK:
                    busy = any(j["status"] in ("queued", "running") for j in JOBS.values())
                answer = model_manager.request(body, busy=busy)
                self.send_json(answer, 200 if answer["ok"] else 409)
            elif path == "/api/quit":
                with LOCK:
                    busy = any(j["status"] == "running" for j in JOBS.values())
                if busy and not self.read_body().get("force"):
                    raise BadRequest("A job is running", "Cancel it first or send {\"force\": true}.", 409)
                self.send_json({"ok": True})
                threading.Timer(0.3, lambda: os._exit(0)).start()
            else:
                raise BadRequest("Not found", status=404)
        except BadRequest as exc:
            self.send_error_json(exc)
        except Exception as exc:  # noqa: BLE001
            self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)


class LocalServer(ThreadingHTTPServer):
    """ThreadingHTTPServer without the host-name lookup: its server_bind() calls socket.getfqdn(), a network (DNS) lookup that can take
    half a minute with a slow resolver; the studio talks to 127.0.0.1 and needs no name."""

    request_queue_size = 128      # a page asks for many files at once; with the usual 5 some were refused and a button was missing

    def server_bind(self) -> None:
        import socketserver

        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = str(self.server_address[0]), int(self.server_address[1])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    load_saved_jobs()
    threading.Thread(target=worker, daemon=True, name="voice-worker").start()
    print(f"HaloVoiceStudio at http://{HOST}:{PORT}  (outputs: {OUT})", flush=True)
    server = LocalServer((HOST, PORT), Handler)
    IDLE.watch(server, lambda: any(j["status"] in ("queued", "running") for j in list(JOBS.values())))
    server.serve_forever()


if __name__ == "__main__":
    main()
