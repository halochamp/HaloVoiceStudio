# Third-party software and model licences

HaloVoiceStudio's own code is MIT (see `LICENSE`). It contains **no model weights**; it downloads them from Hugging Face when you press Download (or run `models download`).
**You are responsible for following each licence below.**

| Component | Used for | Licence |
|---|---|---|
| **Drama-3 Thai** (`SanookAi/drama-3-thai`, a Thai build of Fish Audio Drama 3; `LICENSE` and `NOTICE.md` are downloaded next to it) | Thai + English speech, voice cloning (default engine) | **Fish Audio Community License 1.0**: free for research, personal use and small businesses below its revenue limit; show **"Built with Fish Audio"**; not for a hosted speech service |
| [audio.cpp](https://github.com/0xShug0/audio.cpp) 0.9.7 | runs Drama-3 on Metal | Apache-2.0 |
| **OmniVoice** weights (`k2-fsa/OmniVoice`) and package | Thai + English speech, voice cloning and voice design | code Apache-2.0; the pre-trained **model is CC-BY-NC** (non-commercial: its training data, e.g. Emilia, forbids commercial use) |
| **ACE-Step 1.5** (`ACE-Step/Ace-Step1.5`; its 4B XL Turbo as the bfloat16 copy `marcorez8/acestep-v15-xl-turbo-bf16`; code `ace-step/ACE-Step-1.5`) | text-to-music | MIT |
| **Stable Audio Open 1.0** (`stabilityai/stable-audio-open-1.0`) | sound effects | **Stability AI Community License**: free below US$1M yearly revenue, commercial use needs registration, show **"Powered by Stability AI"** when results are shown or shared; the repository is gated on Hugging Face |
| `pythainlp`, `torch`, `transformers`, `diffusers`, `mlx`, `numpy`, `soundfile`, `librosa` and others | runtime | MIT / Apache-2.0 / BSD (see each project) |
| ffmpeg (from your system) | loudness mastering, `.m4a` | LGPL/GPL depending on your build |

## Responsible use

Voice cloning can be abused. Only clone a voice with the speaker's consent, label synthetic audio as such, and do not use it to deceive or to
imitate a real person. Reference voices you add (`voices/`) are never committed (the folder is git-ignored); some clips may carry personal-use-only terms.
