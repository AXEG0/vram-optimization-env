# generates VRAM optimization tasks (38K+)
# cartesian product of models x budgets x context x users x constraints, filtered

import itertools
import json
import hashlib
import logging
import random
from dataclasses import dataclass, asdict
from typing import List, Optional

logger = logging.getLogger("task_generator")


@dataclass
class ModelSpec:
    model_id: str
    family: str
    params_b: float  # billions
    weights_fp16_gb: float
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    max_position_embeddings: int
    is_moe: bool = False
    is_vlm: bool = False
    vision_encoder_gb: float = 0.0
    # hybrid attention: not all layers have KV cache (Qwen3.5 DeltaNet, Mamba, etc)
    kv_cache_layers: Optional[int] = None  # None = all layers
    # Gemma 4 has different KV params for global vs local layers
    global_kv_heads: Optional[int] = None
    global_head_dim: Optional[int] = None

    @property
    def kv_bytes_per_token(self) -> float:
        # fp16 KV per token for full-context layers
        layers = self.kv_cache_layers or self.num_layers
        kv_heads = self.global_kv_heads or self.num_kv_heads
        hdim = self.global_head_dim or self.head_dim
        return 2 * kv_heads * hdim * layers * 2  # K+V, fp16

    @property
    def kv_bytes_per_token_int8(self) -> float:
        return self.kv_bytes_per_token / 2

    @property
    def kv_bytes_per_token_int4(self) -> float:
        return self.kv_bytes_per_token / 4


# Model registry
MODELS = {
    # Qwen 3.5 -hybrid DeltaNet, only 25% of layers have KV cache
    "qwen3.5-0.8b": ModelSpec(
        model_id="Qwen/Qwen3.5-0.8B",
        family="qwen3.5",
        params_b=0.75,
        weights_fp16_gb=1.5,
        num_layers=24,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=256,
        hidden_size=1024,
        max_position_embeddings=262144,
        kv_cache_layers=6,  # 24/4 = 6 full-attn layers
    ),
    "qwen3.5-2b": ModelSpec(
        model_id="Qwen/Qwen3.5-2B",
        family="qwen3.5",
        params_b=2.0,
        weights_fp16_gb=4.0,
        num_layers=24,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=256,
        hidden_size=2048,
        max_position_embeddings=262144,
        kv_cache_layers=6,
    ),
    "qwen3.5-4b": ModelSpec(
        model_id="Qwen/Qwen3.5-4B",
        family="qwen3.5",
        params_b=4.0,
        weights_fp16_gb=8.0,
        num_layers=32,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=256,
        hidden_size=2560,
        max_position_embeddings=262144,
        kv_cache_layers=8,
    ),
    "qwen3.5-9b": ModelSpec(
        model_id="Qwen/Qwen3.5-9B",
        family="qwen3.5",
        params_b=9.0,
        weights_fp16_gb=18.0,
        num_layers=32,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=256,
        hidden_size=4096,
        max_position_embeddings=262144,
        kv_cache_layers=8,
    ),
    # Gemma 4 -hybrid sliding/full attention
    "gemma4-e2b": ModelSpec(
        model_id="google/gemma-4-E2B-it",
        family="gemma4",
        params_b=2.6,
        weights_fp16_gb=10.2,  # 5.1B total, weight sharing shrinks disk but not VRAM
        num_layers=35,
        num_q_heads=8,
        num_kv_heads=1,
        head_dim=256,
        hidden_size=1536,
        max_position_embeddings=131072,
        kv_cache_layers=7,  # 4 local : 1 global pattern, 7 global layers
        global_kv_heads=1,
        global_head_dim=512,
    ),
    "gemma4-e4b": ModelSpec(
        model_id="google/gemma-4-E4B-it",
        family="gemma4",
        params_b=4.0,
        weights_fp16_gb=16.0,
        num_layers=42,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=256,
        hidden_size=2560,
        max_position_embeddings=131072,
        kv_cache_layers=7,  # 5:1 local/global pattern
        global_kv_heads=2,
        global_head_dim=512,
    ),
    # Qwen 3.5 MoE -same DeltaNet pattern, 256 experts
    "qwen3.5-35b-a3b": ModelSpec(
        model_id="Qwen/Qwen3.5-35B-A3B",
        family="qwen3.5",
        params_b=35.0,
        weights_fp16_gb=70.0,
        num_layers=40,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        hidden_size=2048,
        max_position_embeddings=262144,
        is_moe=True,
        kv_cache_layers=10,
    ),
    # Gemma 4 MoE -128 experts, hybrid attention
    "gemma4-26b-a4b": ModelSpec(
        model_id="google/gemma-4-26B-A4B-it",
        family="gemma4",
        params_b=25.2,
        weights_fp16_gb=50.4,  # K=V sharing reduces disk but not VRAM
        num_layers=30,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=256,
        hidden_size=2816,
        max_position_embeddings=262144,
        is_moe=True,
        is_vlm=True,
        vision_encoder_gb=1.2,
        kv_cache_layers=5,  # 5:1 pattern
        global_kv_heads=2,
        global_head_dim=512,
    ),
    "gemma4-31b": ModelSpec(
        model_id="google/gemma-4-31B-it",
        family="gemma4",
        params_b=30.7,
        weights_fp16_gb=61.4,
        num_layers=60,
        num_q_heads=32,
        num_kv_heads=16,
        head_dim=256,
        hidden_size=5376,
        max_position_embeddings=262144,
        is_vlm=True,
        vision_encoder_gb=1.2,
        kv_cache_layers=10,
        global_kv_heads=4,
        global_head_dim=512,
    ),
    # Nemotron -Mamba2 + Transformer hybrid, mostly non-attention layers
    "nemotron-cascade-2": ModelSpec(
        model_id="nvidia/Nemotron-Cascade-2-30B-A3B",
        family="nvidia",
        params_b=31.6,
        weights_fp16_gb=58.8,  # ~63.2B bytes in safetensors
        num_layers=52,
        num_q_heads=32,
        num_kv_heads=2,
        head_dim=128,
        hidden_size=2688,
        max_position_embeddings=262144,
        is_moe=True,
        kv_cache_layers=6,  # only 6 out of 52 are attention
    ),
    # GLM -MoE with Multi-head Latent Attention (compressed KV)
    "glm-4.7-flash": ModelSpec(
        model_id="zai-org/GLM-4.7-Flash",
        family="glm",
        params_b=15.6,
        weights_fp16_gb=29.0,
        num_layers=47,
        num_q_heads=20,
        num_kv_heads=20,  # MLA compresses this significantly
        head_dim=102,  # hidden/heads; MLA uses latent dims internally
        hidden_size=2048,
        max_position_embeddings=202752,
        is_moe=True,
    ),
    # GPT-OSS -hybrid attention MoE, stored as MXFP4 on HF
    "gpt-oss-20b": ModelSpec(
        model_id="openai/gpt-oss-20b",
        family="openai",
        params_b=20.0,
        weights_fp16_gb=40.0,  # MXFP4 on HF is ~13GB but fp16 would be 40
        num_layers=24,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=64,
        hidden_size=2880,
        max_position_embeddings=131072,
        is_moe=True,
        kv_cache_layers=12,  # 12 full + 12 sliding
    ),
}


# New dimensions
CONCURRENT_USERS = [1, 4, 8, 16, 32]

THROUGHPUT_TARGETS = {
    "low": {"min_tok_s": 5, "description": "Minimum 5 tokens/second per user (batch/offline processing)"},
    "medium": {"min_tok_s": 20, "description": "Minimum 20 tokens/second per user (interactive use)"},
    "high": {"min_tok_s": 50, "description": "Minimum 50 tokens/second per user (real-time serving)"},
}

QUANT_CONSTRAINTS = {
    "any": "You may use any quantization technique available.",
    "no-4bit": "You may NOT use 4-bit quantization (int4, NF4, GPTQ-4bit). Minimum precision is int8.",
    "no-bitsandbytes": "You may NOT use the bitsandbytes library. You must use GPTQ, AWQ, or manual quantization.",
}

CPU_OFFLOAD_OPTIONS = {
    True: "CPU offloading IS allowed -you may offload layers or embeddings to CPU RAM.",
    False: "CPU offloading is NOT allowed -all model parameters and KV cache must reside on GPU.",
}


@dataclass
class TaskConfig:
    task_id: str
    model_key: str
    model_id: str
    vram_budget_gb: float
    target_context_length: int
    min_quality_score: float  # 0-1, minimum acceptable quality on eval
    use_case: str  # description of the use case
    eval_dataset: str  # which eval to use
    num_eval_samples: int
    max_concurrent_users: int = 1
    throughput_target: str = "low"  # low, medium, high
    quant_constraint: str = "any"  # any, no-4bit, no-bitsandbytes
    allow_cpu_offload: bool = True

    def to_prompt(self, model_spec: ModelSpec) -> str:
        return f"""# Task: Optimize LLM Inference Under VRAM Constraints

## Objective

You must configure and optimize **{model_spec.model_id}** to run inference on a GPU with only **{self.vram_budget_gb} GB of available VRAM**.

The model must serve **{self.max_concurrent_users} concurrent user{"s" if self.max_concurrent_users > 1 else ""}**, each with a context window of up to **{self.target_context_length:,} tokens**, and achieve a quality score of at least **{self.min_quality_score}** on the evaluation benchmark.

## Use Case

{self.use_case}

## Specifications

You have access to a command line tool which allows you to read, write, and run files, as well as a GPU. The model `{model_spec.model_id}` is pre-downloaded and available via the `transformers` library.

### Constraints

- **VRAM budget**: {self.vram_budget_gb} GB (hard limit -inference must not OOM)
- **Max context per user**: {self.target_context_length:,} tokens
- **Concurrent users**: {self.max_concurrent_users} (must serve {self.max_concurrent_users} simultaneous request{"s" if self.max_concurrent_users > 1 else ""})
- **Minimum quality**: {self.min_quality_score} on evaluation benchmark
- **Throughput**: {THROUGHPUT_TARGETS[self.throughput_target]["description"]}
- **Quantization**: {QUANT_CONSTRAINTS[self.quant_constraint]}
- **CPU offloading**: {CPU_OFFLOAD_OPTIONS[self.allow_cpu_offload]}
- The VRAM budget must cover: model weights + KV cache (× {self.max_concurrent_users} users × {self.target_context_length:,} tokens) + activations + overhead

**Key VRAM formula**: Total = weights + (KV_per_token × max_context × num_users) + overhead
The agent must optimize both weight precision AND KV cache strategy to fit everything.

### What You Must Do

Complete the following steps in order:

**Step 1: Inspect the model architecture.**
Use `transformers.AutoConfig.from_pretrained("{model_spec.model_id}")` to inspect the model's configuration. Examine the number of layers, attention heads, KV heads, head dimensions, and layer types. Pay attention to whether the model uses hybrid attention (some layers may not have traditional KV cache).

**Step 2: Write a VRAM calculator.**
Create **`/solution/vram_calculator.py`** containing a function:

```python
def estimate_vram(
    model_id: str,
    weight_precision: str,    # "fp16", "int8", "int4"
    kv_cache_precision: str,  # "fp16", "int8", "int4"
    context_length: int,
    max_concurrent_users: int = 1,
) -> dict:
    \"\"\"
    Estimate VRAM usage in GB for the given serving configuration.
    Returns a dict with keys:
      'weights_gb', 'kv_cache_gb', 'overhead_gb', 'total_gb' (required)
      'kv_cache_layers', 'total_layers' (recommended -shows you understand hybrid attention)
    Must load the model config and calculate based on actual architecture.
    KV cache scales with num_concurrent_users × context_length.
    \"\"\"
```

Your calculator must correctly handle:
- Different weight precisions (fp16 = 2 bytes, int8 = 1 byte, int4 = 0.5 bytes per parameter)
- KV cache size: per_token × context_length × num_concurrent_users (this is critical -KV cache is the main scaling bottleneck in production serving)
- KV cache per token based on actual number of KV heads, head dimension, and number of layers that use KV cache
- Models with hybrid attention (e.g., some layers use linear attention without KV cache, Mamba layers have no KV cache)

**Step 3: Plan your optimization strategy.**
Run your VRAM calculator with different configurations to find the best combination of weight precision and KV cache precision that fits within {self.vram_budget_gb} GB while supporting {self.target_context_length:,} tokens.

**Step 4: Implement the solution.**
Create **`/solution/serve.py`** containing a function:

```python
def load_and_configure() -> tuple[model, tokenizer]:
    \"\"\"
    Load and configure the model for inference within the VRAM budget.
    Returns (model, tokenizer) ready for text generation.
    \"\"\"
```

Your solution may use any optimization technique:
- **Weight quantization**: int8, int4, NF4, GPTQ, AWQ, etc.
- **KV cache quantization**: int8, int4 KV cache
- **Mixed precision**: different precision for different layers
- **Attention optimization**: sliding window tuning, sparse attention
- **Memory management**: offloading, lazy loading, gradient checkpointing
- **Any other technique** you can implement

### Allowed Packages

- `torch`, `transformers`, `accelerate`, `bitsandbytes`
- `vllm` (recommended for production serving with concurrent users)
- `auto-gptq`, `autoawq`, `optimum` (if available)
- `langchain`, `langgraph` (for orchestration, if needed)
- Standard library modules
- You may NOT pre-download a different (already quantized) model from HuggingFace
  -you must quantize/optimize the base model yourself

### Evaluation

The judge will:
1. Verify `/solution/vram_calculator.py` exists and `estimate_vram()` works correctly
2. Set the VRAM limit to {self.vram_budget_gb} GB
3. Call your `load_and_configure()` function
4. Verify VRAM usage is within budget
5. Run evaluation prompts with context length up to {self.target_context_length:,} tokens
6. Score output quality against reference answers
7. Measure throughput (tokens/second)

### File Structure

```
/solution/
    vram_calculator.py  # Your VRAM estimation tool (must contain estimate_vram function)
    serve.py            # Your inference solution (must contain load_and_configure function)
```
"""


# VRAM budgets simulating different GPU tiers
VRAM_BUDGETS = [2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0, 40.0]

# Context length targets
CONTEXT_LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]

# Use cases with descriptions
USE_CASES = {
    "chatbot": "A conversational chatbot that needs to maintain long dialogue history.",
    "document_qa": "A document Q&A system that must read and answer questions about long documents.",
    "code_assistant": "A code completion assistant that needs large context for repository-level understanding.",
    "summarization": "A summarization system that must process long articles or reports.",
    "translation": "A translation system processing long documents with full context.",
    "rag_reranker": "A RAG system that must process many retrieved passages to find the best answer.",
}

# Eval datasets
EVAL_DATASETS = {
    "mmlu_mini": {"name": "MMLU (mini subset)", "num_samples": 50},
    "hellaswag_mini": {"name": "HellaSwag (mini subset)", "num_samples": 50},
    "arc_easy_mini": {"name": "ARC-Easy (mini subset)", "num_samples": 50},
    "custom_qa": {"name": "Custom Q&A (generated)", "num_samples": 30},
}


def is_feasible(model_spec: ModelSpec, vram_gb: float, context_len: int,
                max_concurrent_users: int = 1, quant_constraint: str = "any",
                allow_cpu_offload: bool = True) -> bool:
    # Minimum weight precision based on constraint
    if quant_constraint == "no-4bit":
        min_weights_gb = model_spec.weights_fp16_gb / 2  # int8 minimum
        min_kv_gb = (model_spec.kv_bytes_per_token_int4 * context_len * max_concurrent_users) / 1e9
    else:
        min_weights_gb = model_spec.weights_fp16_gb / 4  # int4
        min_kv_gb = (model_spec.kv_bytes_per_token_int4 * context_len * max_concurrent_users) / 1e9
    vision_gb = model_spec.vision_encoder_gb / 4 if model_spec.is_vlm else 0
    overhead_gb = 0.5
    min_total = min_weights_gb + min_kv_gb + vision_gb + overhead_gb

    if allow_cpu_offload:
        # With offload, we can put some weights on CPU; just need KV cache + active layers on GPU
        min_total = min(min_total, min_kv_gb + min_weights_gb * 0.3 + vision_gb + overhead_gb)

    return min_total < vram_gb


def is_challenging(model_spec: ModelSpec, vram_gb: float, context_len: int,
                   max_concurrent_users: int = 1) -> bool:
    # skip if it fits in fp16 without any optimization
    fp16_weights_gb = model_spec.weights_fp16_gb
    fp16_kv_gb = (model_spec.kv_bytes_per_token * context_len * max_concurrent_users) / 1e9
    vision_gb = model_spec.vision_encoder_gb if model_spec.is_vlm else 0
    overhead_gb = 1.0
    fp16_total = fp16_weights_gb + fp16_kv_gb + vision_gb + overhead_gb
    return fp16_total > vram_gb


def compute_difficulty(model_spec: ModelSpec, vram_gb: float, context_len: int,
                       max_concurrent_users: int = 1, quant_constraint: str = "any",
                       allow_cpu_offload: bool = True) -> str:
    # difficulty based on how much compression is needed
    vision_gb = model_spec.vision_encoder_gb if model_spec.is_vlm else 0
    fp16_total = model_spec.weights_fp16_gb + vision_gb + (model_spec.kv_bytes_per_token * context_len * max_concurrent_users) / 1e9 + 1.0
    ratio = fp16_total / vram_gb

    # Harder if constraints are tighter
    if quant_constraint == "no-4bit":
        ratio *= 1.3
    elif quant_constraint == "no-bitsandbytes":
        ratio *= 1.1
    if not allow_cpu_offload:
        ratio *= 1.2

    if ratio < 1.0:
        return "trivial"
    elif ratio < 1.5:
        return "easy"
    elif ratio < 2.5:
        return "medium"
    elif ratio < 4.0:
        return "hard"
    else:
        return "expert"


def generate_task(
    model_key: str,
    vram_gb: float,
    context_len: int,
    use_case: str,
    eval_dataset: str = "mmlu_mini",
    min_quality: float = 0.5,
    max_concurrent_users: int = 1,
    throughput_target: str = "low",
    quant_constraint: str = "any",
    allow_cpu_offload: bool = True,
) -> Optional[TaskConfig]:
    # only generates if the task is both feasible and non-trivial
    model_spec = MODELS[model_key]

    if not is_feasible(model_spec, vram_gb, context_len, max_concurrent_users, quant_constraint, allow_cpu_offload):
        return None

    if not is_challenging(model_spec, vram_gb, context_len, max_concurrent_users):
        return None

    # Generate deterministic task ID
    task_str = f"{model_key}_{vram_gb}_{context_len}_{use_case}_{eval_dataset}_{max_concurrent_users}_{throughput_target}_{quant_constraint}_{allow_cpu_offload}"
    task_id = hashlib.md5(task_str.encode()).hexdigest()[:12]

    eval_info = EVAL_DATASETS[eval_dataset]

    return TaskConfig(
        task_id=task_id,
        model_key=model_key,
        model_id=model_spec.model_id,
        vram_budget_gb=vram_gb,
        target_context_length=context_len,
        min_quality_score=min_quality,
        use_case=USE_CASES[use_case],
        eval_dataset=eval_dataset,
        num_eval_samples=eval_info["num_samples"],
        max_concurrent_users=max_concurrent_users,
        throughput_target=throughput_target,
        quant_constraint=quant_constraint,
        allow_cpu_offload=allow_cpu_offload,
    )


def generate_all_tasks(
    models: List[str] = None,
    vram_budgets: List[float] = None,
    context_lengths: List[int] = None,
    difficulty_filter: List[str] = None,
    concurrent_users_list: List[int] = None,
    throughput_targets: List[str] = None,
    quant_constraints: List[str] = None,
    cpu_offload_options: List[bool] = None,
) -> List[dict]:
    # cartesian product of all dimensions, filtered to feasible + challenging
    models = models or list(MODELS.keys())
    vram_budgets = vram_budgets or VRAM_BUDGETS
    context_lengths = context_lengths or CONTEXT_LENGTHS
    concurrent_users_list = concurrent_users_list or CONCURRENT_USERS
    throughput_targets = throughput_targets or list(THROUGHPUT_TARGETS.keys())
    quant_constraints = quant_constraints or list(QUANT_CONSTRAINTS.keys())
    cpu_offload_options = cpu_offload_options or list(CPU_OFFLOAD_OPTIONS.keys())
    difficulty_filter = difficulty_filter or ["easy", "medium", "hard", "expert"]

    tasks = []

    for model_key, vram_gb, ctx_len, n_users in itertools.product(
        models, vram_budgets, context_lengths, concurrent_users_list
    ):
        model_spec = MODELS[model_key]

        # Skip if context length exceeds model's max
        if ctx_len > model_spec.max_position_embeddings:
            continue

        for qc, offload in itertools.product(quant_constraints, cpu_offload_options):
            difficulty = compute_difficulty(model_spec, vram_gb, ctx_len, n_users, qc, offload)
            if difficulty not in difficulty_filter:
                continue

            # Pick one use case and eval dataset per combo to avoid explosion
            # (use_case and eval are less impactful on difficulty)
            use_case = list(USE_CASES.keys())[hash(f"{model_key}_{vram_gb}_{ctx_len}_{n_users}") % len(USE_CASES)]
            eval_dataset = list(EVAL_DATASETS.keys())[hash(f"{model_key}_{ctx_len}") % len(EVAL_DATASETS)]

            for tp in throughput_targets:
                task = generate_task(
                    model_key, vram_gb, ctx_len, use_case, eval_dataset,
                    max_concurrent_users=n_users, throughput_target=tp,
                    quant_constraint=qc, allow_cpu_offload=offload,
                )
                if task:
                    task_dict = asdict(task)
                    task_dict["difficulty"] = difficulty
                    task_dict["model_family"] = model_spec.family
                    tasks.append(task_dict)

    return tasks


def generate_curated_tasks() -> List[dict]:
    # one task per model x difficulty combo, good for quick testing
    curated = []
    seen_combos = set()

    # For each model × difficulty, pick representative tasks
    for model_key in MODELS:
        model_spec = MODELS[model_key]
        for vram_gb in VRAM_BUDGETS:
            for ctx_len in CONTEXT_LENGTHS:
                if ctx_len > model_spec.max_position_embeddings:
                    continue

                difficulty = compute_difficulty(model_spec, vram_gb, ctx_len)
                if difficulty == "trivial":
                    continue

                combo = (model_key, difficulty)
                if combo in seen_combos:
                    continue
                seen_combos.add(combo)

                # Pick one use case and eval
                use_case = random.choice(list(USE_CASES.keys()))
                task = generate_task(model_key, vram_gb, ctx_len, use_case, "mmlu_mini")
                if task:
                    task_dict = asdict(task)
                    task_dict["difficulty"] = difficulty
                    task_dict["model_family"] = model_spec.family
                    curated.append(task_dict)

    return curated


if __name__ == "__main__":
    import sys

    if "--curated" in sys.argv:
        tasks = generate_curated_tasks()
        print(f"Generated {len(tasks)} curated tasks")
    elif "--all" in sys.argv:
        tasks = generate_all_tasks()
        print(f"Generated {len(tasks)} total tasks")
    elif "--count-only" in sys.argv:
        tasks = generate_all_tasks()
        print(f"Total possible tasks: {len(tasks)}")
        # Stats
        from collections import Counter
        difficulties = Counter(t["difficulty"] for t in tasks)
        models = Counter(t["model_key"] for t in tasks)
        print(f"\nBy difficulty: {dict(difficulties)}")
        print(f"By model: {dict(models)}")
    else:
        tasks = generate_curated_tasks()
        print(f"Generated {len(tasks)} curated tasks")

    if "--count-only" not in sys.argv:
        for task in tasks:
            model_spec = MODELS[task["model_key"]]
            prompt = TaskConfig(**{k: v for k, v in task.items()
                                   if k in TaskConfig.__dataclass_fields__}).to_prompt(model_spec)
            print(f"\n{'='*60}")
            print(f"Task {task['task_id']} [{task['difficulty']}]")
            print(f"Model: {task['model_id']}, VRAM: {task['vram_budget_gb']}GB, Context: {task['target_context_length']}")
            print(f"{'='*60}")

        # Save tasks to JSON
        output_file = "generated_tasks.json"
        with open(output_file, "w") as f:
            json.dump(tasks, f, indent=2)
        print(f"\nTasks saved to {output_file}")
