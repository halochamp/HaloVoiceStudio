# Third-party software and model licences

HaloVoiceStudio's own code is MIT (see `LICENSE`). It contains **no model weights**; `install.sh` downloads them from Hugging Face on your request.
**You are responsible for following each licence below.**

| Component | Used for | Licence |
|---|---|---|
| **OmniVoice** weights (`k2-fsa/OmniVoice`) and package | Thai + English speech, voice cloning and voice design (default engine) | code Apache-2.0; the pre-trained **model is CC-BY-NC** (non-commercial: its training data, e.g. Emilia, forbids commercial use) |
| **Confucius4-TTS** (`netease-youdao/Confucius4-TTS`; MLX int8 port `mlx-community/Confucius4-TTS-mlx-int8`; package `mlx-audio`) | optional second speech engine (`./install.sh --confucius4`) | model and MLX port **Apache-2.0** (as stated on the Hugging Face model page). Its card names NVIDIA BigVGAN v2 (vocoder), 3D-Speaker CAMPPlus (speaker encoder) and a w2v-bert encoder **without stating their licences; they were not verified here**: check them before commercial use |
| **ACE-Step 1.5** (`ACE-Step/Ace-Step1.5`, code `ace-step/ACE-Step-1.5`) | text-to-music | MIT |
| **Stable Audio Open 1.0** (`stabilityai/stable-audio-open-1.0`) | sound effects | **Stability AI Community License**: free below US$1M yearly revenue, commercial use needs registration, show **"Powered by Stability AI"** when results are shown or shared; the repository is gated on Hugging Face |
| F5-TTS-TH-V2 (optional, not downloaded by this project) | Thai-only speech engine | check the licence of the files you obtained |
| `f5-tts-th`, `pythainlp`, `torch`, `transformers`, `diffusers`, `mlx`, `numpy`, `soundfile`, `librosa` and others | runtime | MIT / Apache-2.0 / BSD (see each project) |
| ffmpeg (from your system) | loudness mastering, `.m4a` | LGPL/GPL depending on your build |

## Responsible use

Voice cloning can be abused. Only clone a voice with the speaker's consent, label synthetic audio as such, and do not use it to deceive or to
imitate a real person. Reference voices you add (`voices/`) are never committed (the folder is git-ignored); some clips may carry personal-use-only terms.
