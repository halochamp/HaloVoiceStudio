"""The models of HaloVoiceStudio (see model_manager.py). Weights and Python environments live in ~/Models/AudioStudio."""
import os
from pathlib import Path

STUDIO = "HaloVoiceStudio"
ROOT = Path(__file__).resolve().parent
AUDIO = Path(os.environ.get("VOICESTUDIO_AUDIO_MODELS", Path.home() / "Models/AudioStudio"))
ENVS = Path(os.environ.get("VOICESTUDIO_ENVS", AUDIO / "envs"))
DRAMA3 = Path(os.environ.get("VOICESTUDIO_DRAMA3_DIR", AUDIO / "drama3-thai"))
OMNI = Path(os.environ.get("VOICESTUDIO_OMNI_DIR", AUDIO / "omnivoice"))

# places in the manifests -> the folders above (the longer ones first)
PLACES = (("~/Models/AudioStudio/drama3-thai", DRAMA3), ("~/Models/AudioStudio/omnivoice", OMNI), ("~/Models/AudioStudio", AUDIO))

TOOLS = [{"name": "ffmpeg", "why": "ใช้ทำไฟล์เสียง .m4a", "how": "brew install ffmpeg"}]


def place(where: str) -> str:
    for known, folder in PLACES:
        if where == known or where.startswith(known + "/"):
            return str(folder) + where[len(known):]
    return where


def python_env(name: str, title: str, size_gb: float, needs: list, lock: str) -> dict:
    return {"kind": "env", "title": title, "path": str(ENVS / name), "size_gb": size_gb, "needs": needs, "run": [
        ["uv", "venv", "--allow-existing", "--python", "3.11", str(ENVS / name)],
        ["uv", "pip", "install", "--python", str(ENVS / name / "bin/python"), "-r", lock]]}


PARTS = {
    "env-speech": python_env("speech", "ชุดโปรแกรมเสียงพูด", 0.2, ["pythainlp", "soundfile.py", "pycrfsuite"], "requirements-speech.lock.txt"),
    "env-omnivoice": python_env("omnivoice", "ชุดโปรแกรม OmniVoice", 1.2, ["omnivoice", "torch"], "requirements-omnivoice.lock.txt"),
    "env-music": {"kind": "env", "title": "ชุดโปรแกรมเพลง", "path": str(ENVS / "acestep"), "size_gb": 1.6, "needs": ["ace_step*", "torch", "mlx"],
                  "run": [["/bin/bash", "engine/setup_acestep_env.sh"]]},
    "env-sfx": {"kind": "env", "title": "ชุดโปรแกรมเสียงประกอบ", "path": str(ENVS / "sao"), "size_gb": 0.9, "needs": ["diffusers", "torchsde", "torch"],
                "run": [["/bin/bash", "engine/setup_sao_env.sh"]]},
    "audiocpp": {"kind": "archive", "title": "audio.cpp (ตัวเดินโมเดล Drama-3)", "size": 42090031,
                 "url": "https://github.com/0xShug0/audio.cpp/releases/download/v0.9.7/audio-v0.9.7-bin-macos-arm64-metal.tar.gz",
                 "sha256": "10a56675e169c68a3c61fbf87d9243e3cb549352e74babc919cdf93ab86f215f",
                 "dest": str(DRAMA3 / "audiocpp.tar.gz"), "unpack": str(DRAMA3 / "bin"),
                 "check": [str(DRAMA3 / "bin/audiocpp_cli")], "remove": [str(DRAMA3 / "bin")]},
    "drama3-text": {"kind": "files", "title": "ตัวเตรียมข้อความไทย", "manifest": "weights/manifest_drama3_text.txt"},
    "omnivoice": {"kind": "files", "title": "โมเดล OmniVoice", "manifest": "weights/manifest_omnivoice.txt"},
    "ace-step": {"kind": "files", "title": "โมเดล ACE-Step", "manifest": "weights/manifest_audio.txt"},
    "stable-audio": {"kind": "files", "title": "โมเดล Stable Audio", "manifest": "weights/manifest_sao.txt", "gated": True},
}

DRAMA3_LICENSE = {"license": "Fish Audio Community License: ใช้ส่วนตัวและเชิงพาณิชย์ขนาดเล็กได้ ต้องแสดง Built with Fish Audio",
                  "license_url": "https://huggingface.co/SanookAi/drama-3-thai", "notice": "Built with Fish Audio"}


def drama3(edition: str, title: str, about: str, ram: float) -> dict:
    PARTS[f"drama3-{edition}"] = {"kind": "files", "title": title, "manifest": f"weights/manifest_drama3_{edition}.txt"}
    return {"id": f"drama3-{edition}", "title": title, "about": about, "choice": "drama3", "ram_gib": ram, "where": "~/Models/AudioStudio/drama3-thai",
            "parts": ["env-speech", "audiocpp", "drama3-text", f"drama3-{edition}"], **DRAMA3_LICENSE}


# The editions that audio.cpp v0.9.7 reads on a Mac. Pro and AnyGPU hold ggml type 45 (Q2_LF) and need their maker's own Windows build.
MODELS = [
    drama3("max", "Drama-3 Thai Max", "เสียงพูดไทย/อังกฤษ คุณภาพสูงสุด", 13),
    drama3("turbo", "Drama-3 Thai Turbo", "เสียงพูดไทย/อังกฤษ รุ่นเล็ก ใช้ RAM ราวครึ่งหนึ่งของ Max งานที่มีจำนวนเงินใช้ Max แม่นกว่า", 7),
    {"id": "omnivoice", "title": "OmniVoice", "about": "เสียงพูดไทย/อังกฤษ ปรับความเร็วได้ และออกแบบเสียงใหม่จากคำบรรยายได้", "ram_gib": 5,
     "parts": ["env-speech", "env-omnivoice", "omnivoice"], "where": "~/Models/AudioStudio/omnivoice",
     "license": "CC-BY-NC 4.0: ห้ามใช้เชิงพาณิชย์", "license_url": "https://huggingface.co/k2-fsa/OmniVoice"},
    {"id": "ace-step", "title": "ACE-Step 1.5 XL Turbo", "about": "สร้างเพลงและดนตรีประกอบจากข้อความ", "ram_gib": 11,
     "parts": ["env-music", "ace-step"], "where": "~/Models/AudioStudio/ACE-Step-1.5",
     "license": "MIT", "license_url": "https://huggingface.co/marcorez8/acestep-v15-xl-turbo-bf16"},
    {"id": "stable-audio", "title": "Stable Audio Open 1.0", "about": "สร้างเสียงประกอบและเสียงบรรยากาศ ยาวไม่เกิน 47 วินาที", "ram_gib": 9, "gated": True,
     "parts": ["env-sfx", "stable-audio"], "where": "~/Models/AudioStudio/stable-audio-open-1.0", "notice": "Powered by Stability AI",
     "license": "Stability AI Community License: ฟรีเมื่อรายได้ต่ำกว่า 1 ล้านดอลลาร์ต่อปี",
     "license_url": "https://huggingface.co/stabilityai/stable-audio-open-1.0"},
]
