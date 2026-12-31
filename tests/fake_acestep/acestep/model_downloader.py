"""Stand-in for the call of acestep.model_downloader that music_job.py uses."""
from pathlib import Path

MAIN_MODEL_COMPONENTS = ["acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B"]   # as in the real one: it insists on the 2B


def _has_weights(folder: Path) -> bool:
    return any(folder.glob("*.safetensors"))


def check_main_model_exists(checkpoints_dir=None):
    return all(_has_weights(Path(checkpoints_dir) / name) for name in MAIN_MODEL_COMPONENTS)
