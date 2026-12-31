# HaloVoiceStudio

A local **voice and sound studio** for Apple Silicon: Thai and English **speech** (Drama-3 Thai and OmniVoice: clone a reference voice, direct the tone, or design a voice from traits), **music** (ACE-Step 1.5, with or without lyrics)
and **sound effects** (Stable Audio Open 1.0). A web page at `http://127.0.0.1:8097` and a command-line channel (`voicestudio.py`) that an AI agent can use. Everything runs on your Mac.

![HaloVoiceStudio](docs/images/studio.png)

## Features

- **Speech**, two engines. **Drama-3 Thai** (the default) reads Thai and English, clones the voice of a 2-8 s reference clip, follows directions written in the text such as `[whispering, tense]`, and speaks several roles with `<|speaker:1|>`; two editions, Turbo (6.4 GB) and Max (12.7 GB), fit smaller and larger Macs. **OmniVoice** adds a speed control and **designs a voice** from traits (gender, age, pitch, style, accent).
  Thai numbers become Thai words, pauses and loudness (-16 LUFS) are handled for you, output is `.m4a`. A built-in default voice (an AI-generated reference clip) works out of the box.
- **Models window**: download, pause, delete (to the Trash) and choose models with buttons on the page. It shows size, RAM and licence of each one, says which edition fits your Mac, goes on where a download stopped and checks every big file.
- **Music**: ACE-Step 1.5 XL Turbo (4B), 10-180 s clips, instrumental or with lyrics (Thai lyrics work with `--language th`); the models load part by part and the largest one is read from the SSD layer by layer, so a song peaks at about 9 GiB (30-180 s, measured); `--bits 16|8` takes about 15.5 GiB.
- **Sound effects**: Stable Audio Open 1.0, up to 47 s of stereo ambience and effects (8.5 GiB).
- One job at a time, one process per job: every model leaves RAM when its job ends. The CLI prints one JSON object per command and failures carry a `hint`.

![The Models window](docs/images/models.png)

## Requirements

- Apple Silicon Mac, macOS, `brew install uv ffmpeg` (without `uv` the studio keeps its own copy). RAM: 16 GB for Drama-3 Turbo or OmniVoice, 24 GB for music, 32 GB+ for Drama-3 Max.
- Disk: 5-13 GB for speech, 17 GB for music, 6 GB for sound effects. Install only what you use.
- Updating from a version with the 2B music model: the Models window downloads the 4B (10 GB); `~/Models/AudioStudio/ACE-Step-1.5/acestep-v15-turbo` (4.8 GB) is no longer used and can be deleted.

## Install

```bash
git clone https://github.com/halochamp/HaloVoiceStudio.git
cd HaloVoiceStudio
./install.sh            # checks this Mac and lists the models
./start.sh              # opens the page: press "โมเดล" (Models), then "ดาวน์โหลด" (Download)
```

Or double-click `Setup HaloVoiceStudio.command`, which does both. From the command line: `python3 voicestudio.py models`, then `models download|cancel|delete|use ID` (`drama3-max`, `drama3-turbo`, `omnivoice`, `ace-step`, `stable-audio`).
Environments and weights live outside the repository under `~/Models/AudioStudio`. Stable Audio Open is gated: accept its licence on Hugging Face and paste a read token into the window (it is used once and not saved).

## Use it

```bash
./start.sh                                   # or "Start HaloVoiceStudio.command"; opens http://127.0.0.1:8097
python3 voicestudio.py say "สวัสดีครับ ยินดีต้อนรับ" --out hello.m4a
python3 voicestudio.py say --file script.md                       # a Markdown file is read as text
python3 voicestudio.py say "[whispering] เงียบไว้นะ"               # Drama-3: direct the tone
python3 voicestudio.py say "..." --engine omnivoice --design "female, young adult, low pitch" --seed 7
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
| `VOICESTUDIO_DRAMA3_DIR`, `VOICESTUDIO_OMNI_DIR` | inside the models folder | weights of the speech engines |
| `VOICESTUDIO_PYTHON`, `VOICESTUDIO_OMNI_PYTHON`, `VOICESTUDIO_ACE_PYTHON`, `VOICESTUDIO_SAO_PYTHON` | inside `envs/` | interpreter of each env |
| `VOICESTUDIO_DRAMA3` | the edition chosen in the window | `max` or `turbo` for this start only |
| `VOICESTUDIO_BIG_PORTS` | empty | ports of other large local model servers: music jobs are refused while one is open |

## Tests

`python3 -m unittest discover -s tests` (fake runners: no models, no GPU; tests that need the real envs skip themselves).

## Licence and responsible use

The code is MIT. **Drama-3 Thai** is under the Fish Audio Community License (free below its revenue limit; show "Built with Fish Audio"), **OmniVoice's model is CC-BY-NC (non-commercial)**, Stable Audio Open needs the Stability AI Community License (show "Powered by Stability AI"), ACE-Step is MIT: see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
The built-in default voice is an AI-generated reference clip. Only clone a voice with the speaker's consent and label synthetic audio as such.
