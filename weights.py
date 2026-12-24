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

"""
GPT-2 Small (124M) tensor reference:

Embeddings:
  wte.weight                   F32  [50257, 768]
  wpe.weight                   F32  [1024, 768]

Per layer (h.{i}, i = 0..11, 12x):
  h.{i}.ln_1.weight            F32  [768]
  h.{i}.ln_1.bias              F32  [768]
  h.{i}.attn.c_attn.weight     F32  [768, 2304]
  h.{i}.attn.c_attn.bias       F32  [2304]
  h.{i}.attn.c_proj.weight     F32  [768, 768]
  h.{i}.attn.c_proj.bias       F32  [768]
  h.{i}.attn.bias              F32  [1, 1, 1024, 1024]  # causal mask buffer
  h.{i}.ln_2.weight            F32  [768]
  h.{i}.ln_2.bias              F32  [768]
  h.{i}.mlp.c_fc.weight        F32  [768, 3072]
  h.{i}.mlp.c_fc.bias          F32  [3072]
  h.{i}.mlp.c_proj.weight      F32  [3072, 768]
  h.{i}.mlp.c_proj.bias        F32  [768]

Final LayerNorm:
  ln_f.weight                  F32  [768]
  ln_f.bias                    F32  [768]
"""
