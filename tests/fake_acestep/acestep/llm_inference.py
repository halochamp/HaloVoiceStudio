import json
import os
from pathlib import Path


class tqdm:  # noqa: N801 - the real module does `from tqdm import tqdm` and counts the LM's tokens with it
    def __init__(self, total=None, desc=None, unit=None, disable=False):
        self.total, self.n, self.disable = total, 0, disable

    def update(self, n=1):
        if not self.disable:
            self.n += n

    def close(self):
        pass


class LLMHandler:
    loaded = False

    def generate_with_stop_condition(self, **kw):
        # the real one plans the song and needs the model; the fake fails the same way when it is gone
        if not self.loaded:
            raise RuntimeError("language model is not loaded")
        log = Path(os.environ["FAKE_ACE_LOG"])
        data = json.loads(log.read_text(encoding="utf-8")) if log.is_file() else {}
        data["lm_asked"] = sorted(kw)
        log.write_text(json.dumps(data), encoding="utf-8")
        progress = kw.get("progress") or (lambda *a, **k: None)
        progress(0.1, "Phase 1: Generating CoT metadata (once for all items)...")
        progress(0.5, "Phase 2: Generating audio codes for 1 items...")
        bar = tqdm(total=6, desc="MLX Gen (native)", disable=True)   # disabled like the real one without a terminal; it stops early
        for _ in range(4):                                             # like the real one (measured: 51 of 60 tokens for a 10 s clip)
            bar.update(1)
        bar.close()
        return {"success": True, "metadata": {"bpm": 120, "caption": kw.get("caption")}, "audio_codes": "<|audio_code_7|>"}

    def unload(self):
        self.loaded = False

    def initialize(self, checkpoint_dir, lm_model_path, backend="vllm", **kw):
        if os.environ.get("FAKE_LM_FAIL"):
            return "fake language-model failure", False
        log = Path(os.environ["FAKE_ACE_LOG"])
        data = json.loads(log.read_text(encoding="utf-8")) if log.is_file() else {}
        data.update({"lm": lm_model_path, "backend": backend, "lm_pid": os.getpid()})
        log.write_text(json.dumps(data), encoding="utf-8")
        self.loaded = True
        return "ok", True
