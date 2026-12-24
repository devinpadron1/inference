import json
import struct
import numpy as np


def _load_safetensors(path: str) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_start = 8 + header_len

        tensors = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            tensors[name] = np.frombuffer(raw, dtype=np.float32).reshape(info["shape"])

    return tensors


w = _load_safetensors("models/gpt2/model.safetensors")
