import json
import os
from pathlib import Path


class AceStepHandler:
    def initialize_service(self, project_root, config_path, device="auto", **kw):
        # what the real one does to the checkpoint folder: rewrite the model's .py with the repo's version
        target = Path(os.environ["ACESTEP_CHECKPOINTS_DIR"]) / config_path / "modeling_acestep_v15_turbo.py"
        target.write_text("# rewritten by ACE-Step start-up\n", encoding="utf-8")
        import torch

        self.dtype = torch.float32  # what the real one does on MPS; --bits 16/8 must turn this assignment into float16
        Path(os.environ["FAKE_ACE_LOG"]).write_text(json.dumps({"dit": config_path, "offline": os.environ.get("HF_HUB_OFFLINE"),
                                                                "lm_backend": os.environ.get("ACESTEP_LM_BACKEND"), "dtype": str(self.dtype)}), encoding="utf-8")
        return "ok", True
