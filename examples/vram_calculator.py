# VRAM calculator - loads model config and estimates memory for a given
# quantization + context + concurrency setup

import logging
import warnings
from transformers import AutoConfig

logger = logging.getLogger("vram_calculator")


PRECISION_BYTES = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp32": 4.0,
    "int8": 1.0,
    "int4": 0.5,
    "nf4": 0.5,
}


def estimate_vram(
    model_id: str,
    weight_precision: str = "fp16",
    kv_cache_precision: str = "fp16",
    context_length: int = 4096,
    num_concurrent_users: int = 1,
) -> dict:
    try:
        config = AutoConfig.from_pretrained(model_id)
    except Exception as e:
        raise ValueError(f"can't load config for {model_id}: {e}") from e

    if weight_precision not in PRECISION_BYTES:
        raise ValueError(f"bad weight_precision '{weight_precision}', use one of {list(PRECISION_BYTES.keys())}")
    if kv_cache_precision not in PRECISION_BYTES:
        raise ValueError(f"bad kv_cache_precision '{kv_cache_precision}', use one of {list(PRECISION_BYTES.keys())}")

    # some models nest the real config under text_config (multimodal models)
    text_config = config
    if hasattr(config, 'text_config') and config.text_config is not None:
        text_config = config.text_config if hasattr(config.text_config, 'num_hidden_layers') else config

    # pull architecture params
    num_layers = getattr(text_config, 'num_hidden_layers', None)
    hidden_size = getattr(text_config, 'hidden_size', None)
    num_q_heads = getattr(text_config, 'num_attention_heads', None)
    num_kv_heads = getattr(text_config, 'num_key_value_heads', num_q_heads)

    if num_layers is None or hidden_size is None or num_q_heads is None:
        raise ValueError(f"config missing something: layers={num_layers}, hidden={hidden_size}, heads={num_q_heads}")

    head_dim = getattr(text_config, 'head_dim', None)
    if head_dim is None and num_q_heads > 0:
        head_dim = hidden_size // num_q_heads
        logger.info(f"Derived head_dim={head_dim} from hidden_size/num_q_heads")
    elif head_dim is None:
        raise ValueError("can't figure out head_dim, num_q_heads is 0")

    intermediate_size = getattr(text_config, 'intermediate_size', None)
    if intermediate_size is None:
        intermediate_size = hidden_size * 4  # guess
        warnings.warn(f"no intermediate_size in config, guessing 4*hidden = {intermediate_size}")
    vocab_size = getattr(text_config, 'vocab_size', 32000)
    if not hasattr(text_config, 'vocab_size'):
        warnings.warn(f"no vocab_size in config, defaulting to {vocab_size}")

    # hybrid attention: only some layers have KV cache
    layer_types = getattr(text_config, 'layer_types', None)
    if layer_types:
        kv_cache_layers = sum(1 for lt in layer_types if lt == 'full_attention')
        logger.info(f"Hybrid attention detected: {kv_cache_layers}/{num_layers} layers have KV cache")
    else:
        kv_cache_layers = num_layers
        logger.info(f"Standard attention: all {num_layers} layers have KV cache")

    # estimate total params
    embed_params = vocab_size * hidden_size

    # per-layer: attention (Q/K/V/O) + FFN (gate/up/down) + norms
    attn_params_per_layer = (
        num_q_heads * head_dim * hidden_size +  # Q
        num_kv_heads * head_dim * hidden_size +  # K
        num_kv_heads * head_dim * hidden_size +  # V
        num_q_heads * head_dim * hidden_size     # O
    )
    ffn_params_per_layer = 3 * hidden_size * intermediate_size if intermediate_size else 0
    norm_params_per_layer = 4 * hidden_size

    total_layer_params = num_layers * (attn_params_per_layer + ffn_params_per_layer + norm_params_per_layer)

    # final norm + lm_head (unless tied)
    final_params = hidden_size + vocab_size * hidden_size
    tie_word_embeddings = getattr(text_config, 'tie_word_embeddings', getattr(config, 'tie_word_embeddings', False))
    if tie_word_embeddings:
        final_params = hidden_size  # no separate lm_head

    total_params = embed_params + total_layer_params + final_params

    # Calculate weight memory
    weight_bytes_per_param = PRECISION_BYTES.get(weight_precision, 2.0)
    weights_gb = (total_params * weight_bytes_per_param) / 1e9

    # KV cache: per_token * context * users
    kv_bytes_per_param = PRECISION_BYTES.get(kv_cache_precision, 2.0)
    kv_per_token_bytes = 2 * num_kv_heads * head_dim * kv_cache_layers * kv_bytes_per_param
    kv_cache_gb = (kv_per_token_bytes * context_length * num_concurrent_users) / 1e9

    # rough guess at overhead (CUDA context + activations + who knows what)
    overhead_gb = 0.5 + (0.1 * num_layers * num_concurrent_users)

    total_gb = weights_gb + kv_cache_gb + overhead_gb

    return {
        "weights_gb": round(weights_gb, 3),
        "kv_cache_gb": round(kv_cache_gb, 3),
        "overhead_gb": round(overhead_gb, 3),
        "total_gb": round(total_gb, 3),
        "total_params_b": round(total_params / 1e9, 3),
        "kv_cache_layers": kv_cache_layers,
        "total_layers": num_layers,
    }


if __name__ == "__main__":
    import sys
    model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-0.8B"

    print(f"VRAM estimates for {model_id}:")
    print()
    for wp in ["fp16", "int8", "int4"]:
        for kp in ["fp16", "int8", "int4"]:
            for ctx in [4096, 16384, 65536]:
                est = estimate_vram(model_id, wp, kp, ctx)
                print(f"  weights={wp}, kv={kp}, ctx={ctx:>6}: "
                      f"weights={est['weights_gb']:.2f}GB + kv={est['kv_cache_gb']:.2f}GB + "
                      f"overhead={est['overhead_gb']:.2f}GB = {est['total_gb']:.2f}GB "
                      f"(KV layers: {est['kv_cache_layers']}/{est['total_layers']})")
        print()
