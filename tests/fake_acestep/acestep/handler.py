import json
import os
from pathlib import Path


class AceStepHandler:
    def initialize_service(self, project_root, config_path, device="auto", **kw):
        # what the real one does to the checkpoint folder: rewrite the model's .py with the repo's version
        target = Path(os.environ["ACESTEP_CHECKPOINTS_DIR"]) / config_path / "modeling_acestep_v15_turbo.py"
        target.write_text("# rewritten by ACE-Step start-up\n", encoding="utf-8")
        import torch

        self.dtype = torch.float32  # what the real one does on MPS; --bits 16/8 must turn this assignment into bfloat16
        log = Path(os.environ["FAKE_ACE_LOG"])
        planned = json.loads(log.read_text(encoding="utf-8")) if log.is_file() else {}
        log.write_text(json.dumps({**{k: planned[k] for k in ("lm", "backend", "lm_pid", "lm_asked") if k in planned}, "dit_pid": os.getpid(), "dit": config_path, "offline": os.environ.get("HF_HUB_OFFLINE"),
                                                                "lm_backend": os.environ.get("ACESTEP_LM_BACKEND"), "dtype": str(self.dtype)}), encoding="utf-8")
        return "ok", True

    def prepare_seeds(self, batch_size, seed, use_random_seed):
        return [int(seed)] * batch_size, str(seed)
