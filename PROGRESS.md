# GPT-2 inference learning record

Resumed 2026-12-14 from the December 7 transformer forward pass assessment. The notebook already contains attention code. Understanding of that code remains to be checked.

| Skill | Level out of 5 |
| --- | --- |
| Tokenization and embeddings | 3 |
| QKV and causal attention | 3 |
| Multi-head, grouped-query and multi-query attention | 2 |
| Residuals, normalization and MLP | 2 |
| Prefill and decode | 1 |
| Logits and sampling | 0 |
| Mixture of experts | 1 |

Updated 2026-12-23: Independently implemented Layer 0 Pre-LN (`ln_1`), 12-head causal self-attention (column-sliced weights, `/ sqrt(d_head)`, pre-allocated stitched `out`), `c_proj` ($W_O$), and residual addition (`x = x + attn_out`) in `inf.py`. Caught `x.mean()` axis/keepdims causality bug and `d_head` loop step independently. Explained residual stream preservation.

Next: Layer 0 `ln_2` + MLP (`c_fc` -> GELU -> `c_proj`) + second residual, then wrap into a reusable block function across all 12 layers, `ln_f`, and unembedding (`wte.T`) to generate the next token. Revisit learned positional embeddings and pronoun-attention transfer later.

After the forward pass, connect generation to KV caching, memory sizing, GPU performance, engine internals, distributed execution and serving. Use existing topic records for placement.

## Vocabulary
Activations => runtime calculations during the forward pass
Heads =>
Layers => 