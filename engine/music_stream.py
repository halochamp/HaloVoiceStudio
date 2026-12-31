"""The music DiT's layers stay on the SSD (the "SSD Stream" way): each is read when its turn comes, widened to 32 bits, used and forgotten.

ACE-Step's checkpoint holds bfloat16, its MLX DiT float32: the same numbers in twice the room (the largest part of a song).
Widening bfloat16 is exact, so the song stays the same byte for byte.  The next layer is read while the GPU works on this one."""
from __future__ import annotations

import json
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor


class LayerFile:
    """The decoder layers of a safetensors file, which must hold bfloat16 only."""

    def __init__(self, path: str):
        import numpy as np

        self._fd = os.open(path, os.O_RDONLY)
        if os.environ.get("VOICESTUDIO_ACE_NOCACHE") == "1":      # measuring only: every byte really comes from the SSD
            import fcntl
            fcntl.fcntl(self._fd, fcntl.F_NOCACHE, 1)
        size = struct.unpack("<Q", os.pread(self._fd, 8, 0))[0]
        header = json.loads(os.pread(self._fd, size, 8))
        self.layers: list[list] = []
        for name, entry in header.items():
            found = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)", name)
            if not found:
                continue
            if entry["dtype"] != "BF16":
                raise ValueError(f"{name} is {entry['dtype']}, not bfloat16")
            index = int(found[1])
            self.layers.extend([] for _ in range(index + 1 - len(self.layers)))
            self.layers[index].append((*entry["data_offsets"], found[2], entry["shape"]))
        self._data = 8 + size
        for parts in self.layers:
            parts.sort()
        self._buffers = [np.empty(max(sum(b - a for a, b, *_ in parts) for parts in self.layers), np.uint8) for _ in range(2)]
        self._pool = ThreadPoolExecutor(1)
        self._ahead: tuple = (None, None)

    def _read(self, index: int, buffer):
        view, at = memoryview(buffer), 0
        for start, end, *_ in self.layers[index]:
            while start < end:
                got = os.preadv(self._fd, [view[at:at + end - start]], self._data + start)
                if got <= 0:
                    raise OSError("the music model's file ended too early")
                start, at = start + got, at + got
        return buffer

    def weights(self, index: int) -> list:
        """[(name, float32 array)] of one layer; starts reading the next one."""
        import mlx.core as mx
        import numpy as np

        expected, future = self._ahead
        buffer = future.result() if future is not None else self._buffers[0]
        if expected != index:
            self._read(index, buffer)
        arrays, at = [], 0
        for start, end, name, shape in self.layers[index]:
            half = mx.array(buffer[at:at + end - start].view(np.uint16).reshape(shape)).view(mx.bfloat16)
            arrays.append((name, half.astype(mx.float32)))
            at += end - start
        mx.eval([v for _, v in arrays])
        other = self._buffers[1] if buffer is self._buffers[0] else self._buffers[0]
        following = (index + 1) % len(self.layers)
        self._ahead = (following, self._pool.submit(self._read, following, other))
        return arrays


def install(path: str) -> None:
    """Patch ACE-Step (pinned commit) before the DiT loads; ``path`` = the DiT's model.safetensors."""
    import mlx.core as mx
    from acestep.models.mlx import dit_convert, dit_model
    from mlx.utils import tree_flatten, tree_unflatten

    source = LayerFile(path)
    layer_call = dit_model.MLXDiTLayer.__call__

    def convert_and_load(pytorch_model, mlx_decoder) -> None:
        if len(mlx_decoder.layers) != len(source.layers):
            raise ValueError(f"the file has {len(source.layers)} layers, the model {len(mlx_decoder.layers)}")
        nothing = mx.zeros((0,))
        for index, layer in enumerate(mlx_decoder.layers):
            names = [name for name, _ in tree_flatten(layer.parameters())]
            if sorted(names) != sorted(p[2] for p in source.layers[index]):
                raise ValueError(f"layer {index} of the file does not match the model")
            layer._streamed = (index, tree_unflatten([(name, nothing) for name in names]))
            layer.update(layer._streamed[1])
        kept = [(k, v) for k, v in dit_convert.convert_decoder_weights(pytorch_model) if not k.startswith("layers.")]
        expected = {k for k, _ in tree_flatten(mlx_decoder.parameters()) if not k.startswith("layers.")}
        if expected != {k for k, _ in kept}:
            raise ValueError(f"weights missing outside the layers: {sorted(expected ^ {k for k, _ in kept})[:4]}")
        mlx_decoder.load_weights(kept, strict=False)
        mx.eval(mlx_decoder.parameters())

    def call(self, hidden_states, *args, cache=None, **kwargs):
        index, empty = self._streamed
        self.update(tree_unflatten(source.weights(index)))
        out = layer_call(self, hidden_states, *args, cache=cache, **kwargs)
        mx.eval(out, *(cache.get(index) if cache is not None and cache.is_updated(index) else ()))
        self.update(empty)
        return out

    dit_convert.convert_and_load = convert_and_load
    dit_model.MLXDiTLayer.__call__ = call


PIECE, OVERLAP = 192, 16      # latent frames (25 a second); the decoder looks about 10 frames to each side


def decode_in_pieces(dit) -> None:
    """ACE-Step picks the size of its sound pieces from the GPU memory macOS reports: at 37.4 GB (macOS 27.2.1; 36 before) it took 1,024
    frames instead of 512 and a one-minute song passed 40 GiB.  A fixed small piece gives the same sound byte for byte."""
    import mlx.core as mx

    def decode_single(latents, decode_fn=None):
        decode_fn = decode_fn or dit._resolve_mlx_decode_fn()
        frames, step, parts = latents.shape[1], PIECE - 2 * OVERLAP, []
        for start in range(0, frames, step):
            end = min(start + step, frames)
            left, right = max(0, start - OVERLAP), min(frames, end + OVERLAP)
            sound = decode_fn(latents[:, left:right])
            rate = sound.shape[1] // (right - left)
            parts.append(mx.contiguous(sound[:, (start - left) * rate:(end - left) * rate]))
            mx.eval(parts[-1])
            del sound
        return mx.concatenate(parts, axis=1)

    dit._mlx_decode_single = decode_single
