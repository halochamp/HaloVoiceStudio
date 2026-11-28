import json
import os
import wave
from dataclasses import dataclass, field
from pathlib import Path


class _Bag:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class GenerationParams(_Bag):
    pass


class GenerationConfig(_Bag):
    pass


@dataclass
class Result:
    audios: list = field(default_factory=list)
    status_message: str = ""
    success: bool = True
    error: str = ""


def generate_music(dit, llm, params, config, save_dir=None, progress=None):
    log = Path(os.environ["FAKE_ACE_LOG"])
    if llm is not None and params.thinking:  # the LM plans first, then the DiT runs (the real one passes many more keyword arguments)
        seeds, _ = dit.prepare_seeds(1, params.seed, config.use_random_seed)
        llm.generate_with_stop_condition(caption=params.caption, lyrics=params.lyrics, target_duration=params.duration, seeds=seeds, progress=progress)
    data = json.loads(log.read_text(encoding="utf-8"))
    data["lm_loaded_at_dit"] = bool(llm is not None and getattr(llm, "loaded", False))
    data["llm_type"] = type(llm).__name__ if llm is not None else None
    data["params"] = {k: v for k, v in params.__dict__.items()}
    data["llm_given"] = llm is not None
    log.write_text(json.dumps(data), encoding="utf-8")
    if os.environ.get("FAKE_ACE_FAIL"):
        return Result(success=False, error="fake generation failure")
    progress(0.5, desc="dit")
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    out = Path(save_dir) / "take.wav"
    import math
    import struct
    frames = b"".join(struct.pack("<hh", int(9000 * math.sin(i / 20)), int(9000 * math.sin(i / 23))) for i in range(48000 * 2))
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(frames)
    return Result(audios=[{"path": str(out)}], success=True)
