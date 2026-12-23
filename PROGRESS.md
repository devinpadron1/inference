# GPT-2 inference learning record

Resumed 2026-12-14 from the December 7 transformer forward pass assessment. The notebook already contains attention code. Understanding of that code remains to be checked.

| Skill | Level out of 5 |
| --- | --- |
| Tokenization and embeddings | 3 |
| QKV and causal attention | 2 |
| Multi-head, grouped-query and multi-query attention | 0 |
| Residuals, normalization and MLP | 0 |
| Prefill and decode | 1 |
| Logits and sampling | 0 |
| Mixture of experts | 1 |

Updated 2026-12-22: Confirmed `Q @ K.T` shape, token-wise independence of QKV projections, Query-Key score relationship, causal masking (no peeking), and why `-inf` is used before softmax (`e^-inf -> 0`). Also passed a float32 weight-sizing warm-up for GPT-2 XL (1.5B -> 6 GB).

Next question pending. If prompt length grows 10x, how much larger does the `Q @ K.T` scores matrix get? Follow with `1/sqrt(d)` scaling, `attn_weights @ V`, and multi-head attention. Revisit learned positional embeddings and pronoun-attention transfer later.

After the forward pass, connect generation to KV caching, memory sizing, GPU performance, engine internals, distributed execution and serving. Use existing topic records for placement.

## Vocabulary
Activations => runtime calculations during the forward pass
Heads =>
Layers => 