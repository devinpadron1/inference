An exercise in inferencing the gpt-2 model.

Inference -> the forward pass - generating the tokens
Serving -> getting those tokens to users (++networking)

## Roadmap

### 1. Get the pieces
- [x] Load the weights: parse safetensors, header → 160 numpy arrays
- [ ] Tokenizer: text ↔ token IDs (BPE). Use `tiktoken.get_encoding("gpt2")`

### 2. The forward pass (text in → next-token scores out)
- [ ] Embeddings: token IDs → vectors, `wte[ids] + wpe[positions]`
- [ ] Small building blocks: layer norm, linear (`x @ W + b`), GELU, softmax
- [ ] Attention: Q, K, V · 12 heads · causal mask
- [ ] One block, then 12: ln → attn → add → ln → mlp → add, looped over `h.0`–`h.11`
- [ ] Output scores: `ln_f`, then × `wte` again → 50,257 scores (one per token)

### 3. Make it talk
- [ ] Generation loop: pick a token (greedy, temperature, top-k), append, repeat
- [ ] Check against a reference: compare my scores to Hugging Face's

### 4. Make it an engine
- [ ] KV cache + measure speed (tokens/sec)
- [ ] Go further: fp16 / quantization, GPU (Metal), batching, a bigger model
