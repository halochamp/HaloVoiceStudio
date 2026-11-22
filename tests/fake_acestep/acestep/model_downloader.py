from pathlib import Path


def check_main_model_exists(checkpoints_dir=None):
    return all((Path(checkpoints_dir) / name).is_dir() for name in ("vae", "Qwen3-Embedding-0.6B"))


def check_model_exists(model_name, checkpoints_dir=None):
    return (Path(checkpoints_dir) / model_name / "model.safetensors").exists()
