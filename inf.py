import json
import struct
import numpy as np

from config import n_head, d_model, d_head, n_layer, ln_eps

# Open a pointer to byte 0 
f = open("models/gpt2/model.safetensors", "rb")

# Read the file header
header_len = struct.unpack("<Q", f.read(8))[0]
header = json.loads(f.read(header_len))

# Print the info of the model
for name, info in sorted(header.items(), key=lambda kv: [int(p) if p.isdigit() else p for p in kv[0].split(".")]):
    if name == "__metadata__":
        continue
    # print(f"{name:30} {info['dtype']:5} {str(info['shape']):15}")

# Load Weights

def load_tensor(param: str):
    h = header[param]
    start = h["data_offsets"][0]
    end = h["data_offsets"][1]

    f.seek(data_start + start)
    raw = f.read(end - start)
    arr = np.frombuffer(raw, dtype=np.float32)
    arr = arr.reshape(h["shape"])

    return arr


data_start = 8 + header_len 

# Token embedding
wte = load_tensor("wte.weight")  

# Position embedding
wpe = load_tensor("wpe.weight")  

# Layer Norm
ln1_w = load_tensor("h.0.ln_1.weight")
ln1_b = load_tensor("h.0.ln_1.bias")

ln2_w = load_tensor("h.0.ln_2.weight")
ln2_b = load_tensor("h.0.ln_2.bias")

# 
c_proj_w = load_tensor("h.0.attn.c_proj.weight")
c_proj_b = load_tensor("h.0.attn.c_proj.bias")

# QKV weights
qkv_w = load_tensor("h.0.attn.c_attn.weight")
q_w, k_w, v_w = np.split(qkv_w, 3, axis=1)
# print(f"q weights shape => {q_w.shape}")

# QKV bias 
qkv_b = load_tensor("h.0.attn.c_attn.bias")
q_b, k_b, v_b = np.split(qkv_b, 3, axis=0)
# print(f"q bias shape    => {q_b.shape}")

prompt = [464, 3797, 3332]  # The cat sat
n = len(prompt)

# Input tensor
# Extract embeddings, add positional sensor 
x = wte[prompt] + wpe[0:n]
# print(f"x{x.shape}")

## LayerNorm

# Variance: average squared distance from the mean
var = x.var(axis=-1, keepdims=True)
m = x.mean(axis=-1, keepdims=True)
x_hat = (x - m) / np.sqrt(var + ln_eps)
x_norm = x_hat * ln1_w + ln1_b

## Attention

out = np.zeros([n, d_model])

# Loop through heads
for st in range(0, d_model, d_head):
    end = st + d_head

    q_ws = q_w[:, st:end]
    k_ws = k_w[:, st:end]
    v_ws = v_w[:, st:end]

    q_bs = q_b[st:end]
    k_bs = k_b[st:end]
    v_bs = v_b[st:end]

    # Query: What am I looking for?
    q_h = x_norm @ q_ws + q_bs

    # Key: What do I advertise?
    k_h = x_norm @ k_ws + k_bs

    # Value: What information do I give you if you pick me?
    v_h = x_norm @ v_ws + v_bs

    # Who to pay attention to
    scores = q_h @ k_h.T
    scores /= np.sqrt(d_head)

    # Mask future values
    mask = np.triu(np.full((n, n), -np.inf), k=1)
    masked = scores + mask

    # Softmax
    exp = np.exp(masked - masked.max(axis=1, keepdims=True))
    attn_weights = exp / exp.sum(axis=1, keepdims=True)

    # Blend values
    out_h = attn_weights @ v_h
    out[:, st:end] = out_h 

attn_out = out @ c_proj_w + c_proj_b
x = x + attn_out