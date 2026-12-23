import json
import struct
import numpy as np

# Load model config (hyperparameters)
with open("models/gpt2/config.json", "r") as cf:
    config = json.load(cf)

n_head = config["n_head"]
d_model = config["n_embd"]
d_head = d_model // n_head
n_layer = config["n_layer"]
ln_eps = config["layer_norm_epsilon"]
print(f"n_head={n_head}, d_model={d_model}, d_head={d_head}, n_layer={n_layer}, ln_eps={ln_eps}\n")

# Open a pointer to byte 0 
f = open("models/gpt2/model.safetensors", "rb")

# Read the file header
header_len = struct.unpack("<Q", f.read(8))[0]
header = json.loads(f.read(header_len))

# Print the info of the model
for name, info in sorted(header.items(), key=lambda kv: [int(p) if p.isdigit() else p for p in kv[0].split(".")]):
    if name == "__metadata__":
        continue
    print(f"{name:30} {info['dtype']:5} {str(info['shape']):15}")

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
print(f"{ln1_w.shape}: ln_1 weights shape")
print(f"{ln1_b.shape}: ln_1 bias shape")

ln2_w = load_tensor("h.0.ln_2.weight")
ln2_b = load_tensor("h.0.ln_2.bias")

# QKV weights
qkv_w = load_tensor("h.0.attn.c_attn.weight")
q_w, k_w, v_w = np.split(qkv_w, 3, axis=1)
print(f"{q_w.shape}: qkv weights shape")

# QKV bias 
qkv_b = load_tensor("h.0.attn.c_attn.bias")
q_b, k_b, v_b = np.split(qkv_b, 3, axis=0)
print(f"{q_b.shape}    : qkv bias shape")

prompt = [464, 3797, 3332]  # The cat sat
n = len(prompt)

# Input tensor
# Extract embeddings, add positional sensor 
x = wte[prompt] + wpe[0:n]
print(f"x{x.shape}")

## LayerNorm

# Variance: average squared distance from the mean
var = x.var(axis=-1, keepdims=True)
m = x.mean(axis=-1, keepdims=True)
x_hat = (x - m) / np.sqrt(var + ln_eps)
x_norm = x_hat * ln1_w + ln1_b

## Attention

for st in range(0, n_head*d_model, d_model):
    end = st + d_model

    # Slice
    x_norm[st,end]
    q_w[st,end]
    q_b[st,end]
    k_w[st,end]
    k_b[st,end]
    v_w[st,end]
    v_b[st,end]

    # Query: What am I looking for?
    Q = x_norm @ q_w + q_b

    # Key: What do I advertise?
    K = x_norm @ k_w + k_b

    # Value: What information do I give you if you pick me?
    V = x_norm @ v_w + v_b


# Who to pay attention to
scores = Q @ K.T
scores /= np.sqrt(d_model)

# Mask future values
mask = np.triu(np.full((n, n), -np.inf), k=1)
masked = scores + mask

# Softmax
exp = np.exp(masked - masked.max(axis=1, keepdims=True))
attn_weights = exp / exp.sum(axis=1, keepdims=True)

# Blend values
out = attn_weights @ V
print(attn_weights)
