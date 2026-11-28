# HaloVoiceStudio

A local **voice and sound studio** for Apple Silicon: Thai and English **speech** (OmniVoice: clone a reference voice or design one from traits), **music** (ACE-Step 1.5, with or without lyrics)
and **sound effects** (Stable Audio Open 1.0). A web page at `http://127.0.0.1:8097` and a command-line channel (`voicestudio.py`) that an AI agent can use. Everything runs on your Mac.

![HaloVoiceStudio](docs/images/studio.png)

## Features

- **Speech**: OmniVoice reads Thai and English (even mixed), clones the voice of a 2-8 s reference clip, or **designs a voice** from traits (gender, age, pitch, style, accent). Thai numbers are expanded to Thai words, pauses and loudness (-16 LUFS) are handled for you, output is `.m4a`.
  A built-in default voice (an AI-generated reference clip) works out of the box. An optional second engine, **Confucius4-TTS** (Thai + English, Apache-2.0, `./install.sh --confucius4`), has better pacing but a less natural voice in our listening tests, no speed control and no voice design; it is never the default. F5-TTS-TH-V2 (Thai only) is used if you provide its files.
- **Music**: ACE-Step 1.5, 10-180 s clips, instrumental or with lyrics (Thai lyrics work with `--language th`); `--bits 32|16|8` trades quality for RAM; the models load part by part and hand memory back (peak about 14-22 GiB).
- **Sound effects**: Stable Audio Open 1.0, up to 47 s of stereo ambience and effects (8.5 GiB).
- One job at a time, one process per job: every model leaves RAM when its job ends. The CLI prints one JSON object per command and failures carry a `hint`.

## Requirements

- Apple Silicon Mac, macOS, 16 GB RAM for speech (32 GB+ for music), `brew install uv ffmpeg`.
- Disk: about 3 GB for speech, 10 GB more for music, 5 GB more for sound effects.

## Install

```bash
git clone https://github.com/halochamp/HaloVoiceStudio.git
cd HaloVoiceStudio
./install.sh            # speech: two pinned Python 3.11 envs + the OmniVoice weights (~3 GB, asks first)
./install.sh --music    # + ACE-Step env and weights (~10 GB)
./install.sh --sfx      # + Stable Audio Open (gated: accept the licence on Hugging Face and run `hf auth login` first)
./install.sh --confucius4   # + Confucius4-TTS second speech engine (env + ~2.6 GB weights; about 7-9 GiB RAM while a job runs)
```

Environments and weights live outside the repository under `~/Models/AudioStudio`. Nothing is downloaded without your "y". Double-click `Setup HaloVoiceStudio.command` for the speech install.

## Use it

```bash
./start.sh                                   # or "Start HaloVoiceStudio.command"; opens http://127.0.0.1:8097
python3 voicestudio.py say "สวัสดีครับ ยินดีต้อนรับ" --out hello.m4a
python3 voicestudio.py say --file script.md                       # a Markdown file is read as text
python3 voicestudio.py say "..." --design "female, young adult, low pitch" --seed 7
python3 voicestudio.py prep --file script.txt                     # the exact text the voice will read (no GPU)
python3 voicestudio.py music "calm piano, 70 bpm" --seconds 30
python3 voicestudio.py sfx "rain on a tin roof" --seconds 10
python3 voicestudio.py wait <id>     # <= 100 s per call; also: job, jobs, gallery, cancel, voices, engines, status, stop
```

Add your own reference voices as `voices/<id>/ref_voice.wav` (2-8 s, mono) + `ref_voice.txt` (its transcript); they stay on your machine (git-ignored). Thai guide: [`GUIDE_TH.md`](GUIDE_TH.md). Measurements (Thai): [`docs/NOTES_TH.md`](docs/NOTES_TH.md).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `VOICESTUDIO_AUDIO_MODELS` | `~/Models/AudioStudio` | envs and weights folder |
| `VOICESTUDIO_PORT` | `8097` | web page and API port |
| `VOICESTUDIO_OMNI_DIR`, `VOICESTUDIO_F5_DIR` | inside the models folder | weights of the speech engines |
| `VOICESTUDIO_PYTHON`, `VOICESTUDIO_OMNI_PYTHON`, `VOICESTUDIO_C4_PYTHON`, `VOICESTUDIO_ACE_PYTHON`, `VOICESTUDIO_SAO_PYTHON` | inside `envs/` | interpreter of each env |
| `VOICESTUDIO_C4_MODEL` | `mlx-community/Confucius4-TTS-mlx-int8` | Confucius4 weights: a Hugging Face repo id (read from the local cache only) or a folder |
| `VOICESTUDIO_BIG_PORTS` | empty | ports of other large local model servers: music jobs are refused while one is open |

## Tests

`python3 -m unittest discover -s tests` (fake runners: no models, no GPU; tests that need the real envs skip themselves).

## Licence and responsible use

The code is MIT. **OmniVoice's model is CC-BY-NC (non-commercial)**, Confucius4-TTS is Apache-2.0 (its bundled vocoder / speaker-encoder licences are not verified), Stable Audio Open needs the Stability AI Community License (show "Powered by Stability AI"), ACE-Step is MIT: see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
The built-in default voice is an AI-generated reference clip. Only clone a voice with the speaker's consent and label synthetic audio as such.
