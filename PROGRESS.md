# GPT-2 inference learning record

Resumed 2026-12-14 from the December 7 transformer forward pass assessment. The notebook already contains attention code. Understanding of that code remains to be checked.

| Skill | Level out of 5 |
| --- | --- |
| Tokenization and embeddings | 3 |
| QKV and causal attention | 3 |
| Multi-head, grouped-query and multi-query attention | 2 |
| Residuals, normalization and MLP | 3 |
| Prefill and decode | 1 |
| Logits and sampling | 0 |
| Mixture of experts | 1 |

Updated 2026-12-24: Extracted safetensors loader to `weights.py`, refactored `layer_norm` helper, and independently completed Layer 0's `ln_2` -> MLP (`c_fc` -> `gelu_new` -> `c_proj`) -> second residual (`x = x + mlp_out`) in `inf.py`. Explained why `mlp.c_proj` projects 3072 -> 768 to preserve the residual stream across layers.

Next: Loop transformer block across all 12 layers (`h.0..h.11`), apply `ln_f`, unembed with `wte.T`, and predict the next token after `"The cat sat"`. Revisit learned positional embeddings and pronoun-attention transfer later.

After the forward pass, connect generation to KV caching, memory sizing, GPU performance, engine internals, distributed execution and serving. Use existing topic records for placement.

## Vocabulary
Activations => runtime calculations during the forward pass
Heads =>
Layers => 