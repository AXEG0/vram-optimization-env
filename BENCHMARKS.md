# Benchmarks

Scored on L40S (48GB). All solutions use int4 (NF4) via bitsandbytes.
Model specs checked against HuggingFace config.json (April 2026).

## Results

```
Solution              Model          VRAM   Ctx   Users  Score   Breakdown
────────────────────────────────────────────────────────────────────────────────────
serve.py              Qwen3.5-0.8B   2GB    4K    1      0.894   calc 1.0 | load 1.0 | ctx 1.0 | conc 1.0 | qual 0.47 | tp 1.0
serve_2b.py           Qwen3.5-2B     4GB    4K    4      0.789   calc 1.0 | load 1.0 | ctx 1.0 | conc 1.0 | qual 0.64 | tp 0.30
serve_gemma4.py       Gemma4-E2B     8GB    4K    1      0.773   calc 1.0 | load 1.0 | ctx 0.0 | conc 1.0 | qual 0.59 | tp 0.78
```

All pass (threshold 0.50).

## Breakdown

**Calculator (10%):** All scored 1.0 - correctly detect hybrid attention (DeltaNet layers, sliding/global layers).

**Loading (10%):** All fit within budget with int4.

**Context (10%):** Qwen3.5 handles 4K needle-in-haystack fine. Gemma4-E2B failed at 8GB - probably activations + KV cache pressure with the larger model.

**Concurrent (20%):** Qwen3.5-2B handled 4 users without OOM. Single-user tests auto-score 1.0.

**Quality (20%):** 100 MCQ questions from ARC-Easy, MMLU, HellaSwag:
- 0.8B: 47% (expected for such a small model)
- 2B: 64% (decent for quantized)
- E2B: 59% (just released, reasonable)

**Throughput (20%):**
- 0.8B: full score, small model easily exceeds 5 tok/s
- E2B: 0.78, close to the 5 tok/s target
- 2B with 4 users: 0.30 - transformers does sequential generation, no batching

## Takeaways

Throughput is the main bottleneck for concurrent serving. Transformers processes users one at a time - vLLM with continuous batching fixes this but eats more VRAM.

Quality drops hard with model size: 0.8B gets 47%, 2B gets 64%. RL reward should push agents toward int8 over int4 when there's room.

Gemma4 context failed at 8GB - probably activations + KV cache pressure with the hybrid attention (4:1 local/global). Might need `attention_implementation` tuning.

One gotcha: Gemma4 safetensors files are ~50% of actual VRAM because shared weights expand on load. Task generator uses total-param-based sizes which match what you actually see in `nvidia-smi`.

## What would score higher

- vLLM for anything with concurrent users
- int8 instead of int4 when budget allows (quality)
- KV cache quantization - int8 KV saves a lot while keeping weight precision
- FlashAttention/SDPA for hybrid-attention models
