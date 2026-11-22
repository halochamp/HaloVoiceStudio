import json
import os
from pathlib import Path


class LLMHandler:
    loaded = False

    def generate_with_stop_condition(self, **kw):
        # the real one plans the song and needs the model; the fake fails the same way when it is gone
        if not self.loaded:
            raise RuntimeError("language model is not loaded")
        return {"metadata": {}, "audio_codes": ""}

    def unload(self):
        self.loaded = False

    def initialize(self, checkpoint_dir, lm_model_path, backend="vllm", **kw):
        log = Path(os.environ["FAKE_ACE_LOG"])
        data = json.loads(log.read_text(encoding="utf-8"))
        data.update({"lm": lm_model_path, "backend": backend})
        log.write_text(json.dumps(data), encoding="utf-8")
        self.loaded = True
        return "ok", True
