# HaloVoiceStudio — notes for coding agents

Local voice and sound studio: web UI + CLI. Standard-library server on **:8097**, one subprocess per job, one job at a time.
Install: `./install.sh [MODEL ID ...]`; models come and go with the page's Models window or `voicestudio.py models` (ask the user before a download: size and licence). Measurements: [`docs/NOTES_TH.md`](docs/NOTES_TH.md) (Thai). Licences: `THIRD_PARTY_LICENSES.md`
(**OmniVoice's model is CC-BY-NC: personal / non-commercial use only**).

## Use it (CLI; every command prints ONE JSON object, errors carry a `hint`)

```bash
python3 voicestudio.py say "text" [--engine drama3|omnivoice] [--voice ID] [--speed 0.8-1.2; OmniVoice only] [--out a.m4a]
python3 voicestudio.py say --file script.txt          # .md is read as Markdown
python3 voicestudio.py prep --file script.txt [--engine drama3|omnivoice]   # the exact text the voice will read (no server/GPU): check before `say`
python3 voicestudio.py say "..." --engine omnivoice --design "female, young adult, low pitch" --seed 7    # voice design
python3 voicestudio.py models [list | download ID | cancel ID | delete ID | use ID]          # delete = to the Trash; use = choose a Drama-3 edition
python3 voicestudio.py wait <id>   # <= 100 s per call; repeat until done / error / cancelled
python3 voicestudio.py job <id> | jobs | gallery | cancel <id> | voices | engines | status | stop
python3 voicestudio.py music "calm piano, 70 bpm" [--seconds 10-180] [--lyrics "..."|--lyrics-file f.txt] [--language en|th] [--seed N] [--fast] [--bits 32|16|8]
python3 voicestudio.py sfx "rain on a tin roof" [--seconds 1-47] [--steps 10-200] [--negative "..."] [--seed N]
```

The server starts by itself (`start.sh --no-browser`). Defaults: engine `drama3` (`omnivoice` when only that is installed), voice `default`. Drama-3 takes directions in the text: `[whispering]`, `<|speaker:1|>`;
Thai numbers are expanded to Thai words automatically. Music prompts work best in English; Stable Audio Open prompts are English.
Output: `outputs/<id>/audio.m4a` (-16 LUFS), `report.json`, `script.txt`, `run.log`.

## Memory (measured on a 48 GB Mac)

Drama-3 Max about 12 GiB (the smaller editions about the size of their file), OmniVoice worker about 3.9 GB; ACE-Step music (XL Turbo, 4B) about 9 GiB at 32 bit (loaded part by part: the language model plans in its own process first; the DiT's layers are read from the SSD, `engine/music_stream.py`), about 15.5 GiB with `--bits 16|8` (bfloat16, all in RAM); Stable Audio Open 8.5 GiB.
`VOICESTUDIO_BIG_PORTS=8085,8080` makes the server refuse music jobs while a large local model server listens there (off by default).

## Layout

- `server.py` HTTP + queue + readiness · `voicestudio.py` CLI · `index.html` (Thai UI) · `start.sh`
- `engine/` the engines, each run in its own uv env: `speech_job.py` (speech env), `worker_drama3.py` (runs audio.cpp's `audiocpp_cli`), `worker_omni.py` (omnivoice env), `textprep.py`, `audio.py`;
  `music_job.py` (acestep env, `setup_acestep_env.sh`), `sfx_job.py` (sao env, `setup_sao_env.sh`)
- `static/` the look: `studio.css` (colours, cards, buttons) and `haloendeavor-logo.svg` are the same in the three Halo*Studio projects: change them together; `en_*.webp` is the mascot (empty page, working page). `server.py` serves only plain file names from it. Tell what the page says in Thai in `models.js` too: `THAI` translates the messages of `model_manager.py`
- `model_manager.py` downloads, deletes and chooses models (page, CLI and install.sh all use it; the same file, `models.js`, `idle_exit.py` and `tests/test_model_manager.py` are in the three Halo*Studio projects: change them together) ·
  `model_list.py` what this studio offers · `weights/manifest_*.txt` `repo@revision|path|size|sha256|place` · `drama3_edition.py` which edition a job uses
- An engine is ready only when every file has its exact size and its env exists. State, logs and the choice: `model_state/` (git-ignored).
- `requirements-speech.lock.txt`, `requirements-omnivoice.lock.txt` pinned envs (Python 3.11)
- Overrides: `VOICESTUDIO_AUDIO_MODELS`, `VOICESTUDIO_ENVS`, `VOICESTUDIO_PYTHON`, `VOICESTUDIO_OMNI_PYTHON`, `VOICESTUDIO_OMNI_DIR`, `VOICESTUDIO_DRAMA3_DIR`, `VOICESTUDIO_DRAMA3`, `VOICESTUDIO_ACE_PYTHON`, `VOICESTUDIO_SAO_PYTHON`,
  `VOICESTUDIO_PORT`, `VOICESTUDIO_OUT`, `VOICESTUDIO_VOICES`, `VOICESTUDIO_ACE_BITS`, `VOICESTUDIO_ACE_KEEP_LM`, `VOICESTUDIO_MUSIC_WITH_BIG=1`
- `voices/<id>/ref_voice.wav + ref_voice.txt (+ voice.json)` your reference voices (git-ignored; 2-8 s mono WAV + transcript)

## Gotchas

- Job stdout protocol: lines `[voicestudio] progress|result|ERROR ...`; the server only parses lines that START with the prefix (tqdm draws with `\r`, so `say()` prints a leading newline).
- ACE-Step rewrites `modeling_*.py` / `configuration_*.py` in its checkpoint folder at start-up: never point it at the verified weights folder (`music_job.py` builds a run dir of symlinks).
- Stable Audio Open's `CosineDPMSolverMultistepScheduler` crashes on its last step; `sfx_job.guard_final_step_noise` returns zero noise there. Do not modify files in the weights folders.
- Tests: `python3 -m unittest discover -s tests` (fake runners, no models; tests that need the real envs skip themselves). Edits to `server.py` / `index.html` need a server restart; edits under `engine/` apply to the next job.
