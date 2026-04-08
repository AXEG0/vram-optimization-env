# Model Specs (April 2026)

Architecture details pulled from HuggingFace configs. Used for VRAM calculation and the task generator.

---

## Gemma 4 (April 3, 2026, Apache 2.0)

Hybrid attention: alternating local sliding-window + global full-context layers. E2B uses 4:1 local/global; rest use 5:1. Local layers use GQA; global layers have bigger head_dim and unified KV.

### Variants

| Spec | E2B | E4B | 26B-A4B (MoE) | 31B (Dense) |
|------|-----|-----|---------------|-------------|
| **HuggingFace ID** | `google/gemma-4-E2B` | `google/gemma-4-E4B` | `google/gemma-4-26B-A4B` | `google/gemma-4-31B` |
| **IT variant** | `google/gemma-4-E2B-it` | `google/gemma-4-E4B-it` | `google/gemma-4-26B-A4B-it` | `google/gemma-4-31B-it` |
| **Total params** | 5.1B (2.3B effective) | 8B (4.5B effective) | 25.2B (3.8B active) | 30.7B |
| **hidden_size** | 1536 | 2560 | 2816 | 5376 |
| **num_hidden_layers** | 35 | 42 | 30 | 60 |
| **num_attention_heads** | 8 | 8 | 16 | 32 |
| **num_key_value_heads** | 1 | 2 | 8 | 16 |
| **head_dim** | 256 | 256 | 256 | 256 |
| **global_head_dim** | 512 | 512 | 512 | 512 |
| **num_global_kv_heads** | null | null | 2 | 4 |
| **intermediate_size** | 6144 | 10240 | 2112 | 21504 |
| **vocab_size** | 262144 | 262144 | 262144 | 262144 |
| **max_position_embeddings** | 131072 (128K) | 131072 (128K) | 262144 (256K) | 262144 (256K) |
| **sliding_window** | 512 | 512 | 1024 | 1024 |
| **num_experts** | - | - | 128 | - |
| **top_k_experts** | - | - | 8 | - |
| **dtype** | bfloat16 | bfloat16 | bfloat16 | bfloat16 |
| **Vision encoder** | ~150M params | ~150M params | ~550M params | ~550M params |
| **Modalities** | Text, Image, Audio | Text, Image, Audio | Text, Image | Text, Image |

### Weight sizes

| Model | bf16 (GB) | int8 (est.) | int4 (est.) |
|-------|-----------|-------------|-------------|
| E2B | ~10.2 | ~5.1 | ~2.6 |
| E4B | ~16 | ~8 | ~4 |
| 26B-A4B | ~50.4 | ~25.2 | ~12.6 |
| 31B | ~61.4 | ~30.7 | ~15.4 |

Safetensors are smaller on disk because of K=V weight sharing, but VRAM matches total params (shared weights expand when loaded - this tripped me up). 26B-A4B stores all 128 experts but only activates 8.

### KV cache

Layer pattern: 5 local (sliding) : 1 global (full). Only global layers store the full sequence.

**Local layers** (head_dim=256): KV per token = 2 * num_kv_heads * head_dim * dtype_bytes. Capped at sliding_window (512 or 1024).

**Global layers** (global_head_dim=512): KV per token = 2 * num_global_kv_heads * global_head_dim * dtype_bytes. Scales with full sequence length.

31B at 256K context, bf16:
- 50 local: 50 * 2 * 16 * 256 * 2 * 1024 = ~800 MB (capped)
- 10 global: 10 * 2 * 4 * 512 * 2 * 262144 = ~20.0 GB
- **Total ~20.8 GB** (matches source: 20.78 GiB)

26B-A4B at 256K:
- 25 local: ~200 MB
- 5 global: ~5.0 GB
- **Total ~5.2 GB** (matches: 5.20 GiB)

---

## Qwen 3.5 (February 16, 2026)

Hybrid Gated DeltaNet: 3 linear attention layers then 1 full softmax attention, repeating. The linear layers (Gated DeltaNet) use constant memory - no growing KV cache. Only every 4th layer has a real KV cache.

### Dense models

| Spec | 0.8B | 2B | 4B | 9B | 27B |
|------|------|-----|-----|-----|------|
| **HuggingFace ID** | `Qwen/Qwen3.5-0.8B` | `Qwen/Qwen3.5-2B` | `Qwen/Qwen3.5-4B` | `Qwen/Qwen3.5-9B` | `Qwen/Qwen3.5-27B` |
| **hidden_size** | 1024 | 2048 | 2560 | 4096 | 5120 |
| **num_hidden_layers** | 24 | 24 | 32 | 32 | 64 |
| **num_attention_heads (Q)** | 8 | 8 | 16 | 16 | 24 |
| **num_key_value_heads (KV)** | 2 | 2 | 4 | 4 | 4 |
| **head_dim** | 256 | 256 | 256 | 256 | 256 |
| **intermediate_size** | 3584 | 6144 | 9216 | 12288 | 17408 |
| **linear_num_value_heads** | 16 | 16 | 32 | 32 | 48 |
| **linear_num_key_heads** | 16 | 16 | 16 | 16 | 16 |
| **linear_key/value_head_dim** | 128 | 128 | 128 | 128 | 128 |
| **full_attention_interval** | 4 | 4 | 4 | 4 | 4 |
| **vocab_size** | 248320 | 248320 | 248320 | 248320 | 248320 |
| **max_position_embeddings** | 262144 | 262144 | 262144 | 262144 | 262144 |
| **Extensible context** | 1,010,000 | 1,010,000 | 1,010,000 | 1,010,000 | 1,010,000 |
| **tie_word_embeddings** | true | - | true | false | false |

### MoE models

| Spec | 35B-A3B | 122B-A10B | 397B-A17B |
|------|---------|-----------|-----------|
| **HuggingFace ID** | `Qwen/Qwen3.5-35B-A3B` | `Qwen/Qwen3.5-122B-A10B` | `Qwen/Qwen3.5-397B-A17B` |
| **hidden_size** | 2048 | 3072 | 4096 |
| **num_hidden_layers** | 40 | 48 | 60 |
| **num_attention_heads (Q)** | 16 | 32 | 32 |
| **num_key_value_heads (KV)** | 2 | 2 | 2 |
| **head_dim** | 256 | 256 | 256 |
| **moe_intermediate_size** | 512 | 1024 | 1024 |
| **shared_expert_intermediate_size** | 512 | 1024 | 1024 |
| **num_experts** | 256 | 256 | 512 |
| **num_experts_per_tok** | 8 | 8 | 10 |
| **linear_num_value_heads** | 32 | 64 | 64 |
| **linear_num_key_heads** | 16 | 16 | 16 |
| **linear_key/value_head_dim** | 128 | 128 | 128 |
| **full_attention_interval** | 4 | 4 | 4 |
| **vocab_size** | 248320 | 248320 | 248320 |
| **max_position_embeddings** | 262144 | 262144 | 262144 |

### Weight sizes

| Model | bf16 (GB) | int8 (GB) | int4 (GB) |
|-------|-----------|-----------|-----------|
| 0.8B | ~1.6 | ~0.8 | ~0.4 |
| 2B | ~4 | ~2 | ~1 |
| 4B | ~8 | ~4 | ~2 |
| 9B | ~18 | ~9 | ~4.5 |
| 27B | ~54 | ~27 | ~13.5 |
| 35B-A3B | ~70 | ~35 | ~17.5 |
| 122B-A10B | ~244 | ~122 | ~61 |
| 397B-A17B | ~794 | ~397 | ~199 |

### KV cache

Only 1 in 4 layers has full softmax attention. The rest use Gated DeltaNet (constant-memory, no per-token KV).

Full-attention KV per token (bf16):
```
KV_per_token_per_layer = 2 * num_kv_heads * head_dim * 2_bytes
```

Number of full-attention layers = num_hidden_layers / 4

| Model | Full-attn layers | KV heads | KV/token/layer (bf16) | KV @ 262K (bf16) |
|-------|-----------------|----------|----------------------|------------------|
| 0.8B | 6 | 2 | 2048 B | ~3.0 GiB |
| 2B | 6 | 2 | 2048 B | ~3.0 GiB |
| 4B | 8 | 4 | 4096 B | ~8.0 GiB |
| 9B | 8 | 4 | 4096 B | ~8.0 GiB |
| 27B | 16 | 4 | 4096 B | ~16.0 GiB |
| 35B-A3B | 10 | 2 | 2048 B | ~5.0 GiB |
| 122B-A10B | 12 | 2 | 2048 B | ~6.0 GiB |
| 397B-A17B | 15 | 2 | 2048 B | ~7.5 GiB |

DeltaNet layers have a fixed-size recurrent state (~num_value_heads * value_head_dim * key_head_dim bytes), doesn't grow with sequence length.

---

## Key differences for VRAM planning

| | Gemma 4 | Qwen 3.5 |
|---|---------|----------|
| **Attention** | Hybrid sliding + global (GQA) | Hybrid DeltaNet (linear) + full (GQA) |
| **KV scaling** | Global layers scale with seq_len; local capped at window | Only 25% of layers scale |
| **KV advantage** | Moderate (sliding window caps local) | Strong (75% layers constant-memory) |
| **Max context** | 128K (E2B/E4B), 256K (26B/31B) | 262K native, extensible to 1M |
| **Largest dense** | 31B | 27B |
| **Largest MoE** | 26B total / 3.8B active | 397B total / 17B active |

Sources:
- [HuggingFace Gemma 4 Blog](https://huggingface.co/blog/gemma4)
- [Google Gemma 4 Blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- [Gemma 4 Model Card](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Gemma 4 Architecture & Memory](https://kaitchup.substack.com/p/gemma-4-31b-and-26b-a4b-architecture)
- [Qwen3.5 HuggingFace Collection](https://huggingface.co/collections/Qwen/qwen35)
- [Qwen3.5 GitHub](https://github.com/QwenLM/Qwen3.5)
- [Visual Guide to Gemma 4](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-gemma-4)
