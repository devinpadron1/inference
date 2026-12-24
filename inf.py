import numpy as np
import tiktoken

from config import n_head, d_model, d_head, n_layer, ln_eps
from weights import w


enc = tiktoken.get_encoding("gpt2")


def layer_norm(x, ln_w, ln_b):
    # Variance: average squared distance from the mean
    var = x.var(axis=-1, keepdims=True)
    m = x.mean(axis=-1, keepdims=True)
    x_hat = (x - m) / np.sqrt(var + ln_eps)
    x_norm = x_hat * ln_w + ln_b

    return x_norm


def gelu(h):
    return 0.5 * h * (1 + np.tanh(np.sqrt(2 / np.pi) * (h + 0.044715 * h**3)))


# Token & position embeddings
wte = w["wte.weight"]
wpe = w["wpe.weight"]

prompt = "Hello " 
print(f"input:  '{prompt}'")

ids = enc.encode(prompt)

n = len(ids)

# Input tensor
# Extract embeddings, add positional sensor 
x = wte[ids] + wpe[0:n]
# print(f"x{x.shape}")

for i in range(n_layer):
    ## LayerNorm
    x_norm = layer_norm(x, w[f"h.{i}.ln_1.weight"], w[f"h.{i}.ln_1.bias"])

    ## Attention
    out = np.zeros([n, d_model])

    q_w, k_w, v_w = np.split(w[f"h.{i}.attn.c_attn.weight"], 3, axis=1)
    q_b, k_b, v_b = np.split(w[f"h.{i}.attn.c_attn.bias"], 3, axis=0)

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

    attn_out = out @ w[f"h.{i}.attn.c_proj.weight"] + w[f"h.{i}.attn.c_proj.bias"]

    x = x + attn_out

    # LayerNorm 2 pass
    x_norm = layer_norm(x, w[f"h.{i}.ln_2.weight"], w[f"h.{i}.ln_2.bias"])

    h = x_norm @ w[f"h.{i}.mlp.c_fc.weight"] + w[f"h.{i}.mlp.c_fc.bias"]
    h = gelu(h)

    mlp_out = h @ w[f"h.{i}.mlp.c_proj.weight"] + w[f"h.{i}.mlp.c_proj.bias"]

    x = x + mlp_out

x = layer_norm(x, w["ln_f.weight"], w["ln_f.bias"])

logits = x[-1] @ wte.T
print(f"output: '{enc.decode([np.argmax(logits)])}'")