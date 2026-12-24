import numpy as np

from config import n_head, d_model, d_head, n_layer, ln_eps
from weights import w


def layer_norm(x, ln_w, ln_b):
    # Variance: average squared distance from the mean
    var = x.var(axis=-1, keepdims=True)
    m = x.mean(axis=-1, keepdims=True)
    x_hat = (x - m) / np.sqrt(var + ln_eps)
    x_norm = x_hat * ln_w + ln_b

    return x_norm


# Token & position embeddings
wte = w["wte.weight"]
wpe = w["wpe.weight"]

# Layer 0 weights
ln1_w = w["h.0.ln_1.weight"]
ln1_b = w["h.0.ln_1.bias"]

ln2_w = w["h.0.ln_2.weight"]
ln2_b = w["h.0.ln_2.bias"]

c_proj_w = w["h.0.attn.c_proj.weight"]
c_proj_b = w["h.0.attn.c_proj.bias"]

c_fc_w = w["h.0.mlp.c_fc.weight"]
c_fc_b = w["h.0.mlp.c_fc.bias"]

c_mlp_proj_w = w["h.0.mlp.c_proj.weight"]
c_mlp_proj_b = w["h.0.mlp.c_proj.bias"]

# QKV weights & bias
q_w, k_w, v_w = np.split(w["h.0.attn.c_attn.weight"], 3, axis=1)
q_b, k_b, v_b = np.split(w["h.0.attn.c_attn.bias"], 3, axis=0)

prompt = [464, 3797, 3332]  # The cat sat
n = len(prompt)

# Input tensor
# Extract embeddings, add positional sensor 
x = wte[prompt] + wpe[0:n]
# print(f"x{x.shape}")

## LayerNorm
x_norm = layer_norm(x, ln1_w, ln1_b)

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

# LayerNorm 2 pass
x_norm = layer_norm(x, ln2_w, ln2_b)

h = x_norm @ c_fc_w + c_fc_b

def gelu(h):
    return 0.5 * h * (1 + np.tanh(np.sqrt(2 / np.pi) * (h + 0.044715 * h**3)))

h = gelu(h)

mlp_out = h @ c_mlp_proj_w + c_mlp_proj_b

x = x + mlp_out