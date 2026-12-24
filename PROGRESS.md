# GPT-2 inference learning record

Resumed 2026-12-14 from the December 7 transformer forward pass assessment. The notebook already contains attention code. Understanding of that code remains to be checked.

| Skill | Level out of 5 |
| --- | --- |
| Tokenization and embeddings | 3 |
| QKV and causal attention | 3 |
| Multi-head, grouped-query and multi-query attention | 2 |
| Residuals, normalization and MLP | 3 |
| Prefill and decode | 1 |
| Logits and sampling | 2 |
| Mixture of experts | 1 |

Updated 2026-12-24: Completed full 12-layer GPT-2 Small forward pass from scratch in pure NumPy (`inf.py`, `weights.py`, `config.py`): embeddings -> 12x (Pre-LN -> 12-head causal attention -> c_proj -> residual -> Pre-LN -> MLP/GELU -> residual) -> `ln_f` -> `x[-1] @ wte.T` -> `argmax` = `" on"` after `"The cat sat"`.

Next: Autoregressive generation loop (generate multiple tokens), then connect generation to **Prefill vs Decode** and **KV caching** (why recomputing all previous K/V every step wastes compute and memory bandwidth). Revisit learned positional embeddings and pronoun-attention transfer later.

After the forward pass, connect generation to KV caching, memory sizing, GPU performance, engine internals, distributed execution and serving. Use existing topic records for placement.

## Vocabulary
Activations => runtime calculations during the forward pass
Heads =>
Layers => 