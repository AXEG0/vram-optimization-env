# 7-dimension judge for VRAM optimization solutions.
# runs in subprocess so we can set_per_process_memory_fraction before any CUDA op

import importlib.util
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from typing import Optional

import torch

logger = logging.getLogger("vram_judge")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


def get_vram_used_mb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / 1e6


def get_vram_reserved_mb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_reserved() / 1e6


def get_peak_vram_mb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1e6


# fallback MCQ set for when datasets library isn't installed
EVAL_PROMPTS_MMLU = [
    {
        "prompt": "Question: What is the capital of France?\nA) London\nB) Berlin\nC) Paris\nD) Madrid\nAnswer:",
        "expected": "C",
        "type": "mcq",
    },
    {
        "prompt": "Question: Which planet is closest to the Sun?\nA) Venus\nB) Mercury\nC) Mars\nD) Earth\nAnswer:",
        "expected": "B",
        "type": "mcq",
    },
    {
        "prompt": "Question: What is 15 * 17?\nA) 245\nB) 255\nC) 235\nD) 265\nAnswer:",
        "expected": "B",
        "type": "mcq",
    },
    {
        "prompt": "Question: In machine learning, what does 'overfitting' mean?\nA) Model performs well on training data but poorly on new data\nB) Model performs poorly on all data\nC) Model is too simple\nD) Model trains too slowly\nAnswer:",
        "expected": "A",
        "type": "mcq",
    },
    {
        "prompt": "Question: Which data structure uses LIFO (Last In First Out)?\nA) Queue\nB) Stack\nC) Linked List\nD) Hash Table\nAnswer:",
        "expected": "B",
        "type": "mcq",
    },
    {
        "prompt": "Question: What is the time complexity of binary search?\nA) O(n)\nB) O(n^2)\nC) O(log n)\nD) O(1)\nAnswer:",
        "expected": "C",
        "type": "mcq",
    },
    {
        "prompt": "Question: Which activation function is most commonly used in hidden layers of deep networks?\nA) Sigmoid\nB) Tanh\nC) ReLU\nD) Softmax\nAnswer:",
        "expected": "C",
        "type": "mcq",
    },
    {
        "prompt": "Question: What does GPU stand for?\nA) General Processing Unit\nB) Graphics Processing Unit\nC) Global Processing Unit\nD) Geometric Processing Unit\nAnswer:",
        "expected": "B",
        "type": "mcq",
    },
    {
        "prompt": "Question: In Python, which keyword is used to define a function?\nA) func\nB) function\nC) def\nD) define\nAnswer:",
        "expected": "C",
        "type": "mcq",
    },
    {
        "prompt": "Question: What is the derivative of x^2?\nA) x\nB) 2x\nC) x^2\nD) 2\nAnswer:",
        "expected": "B",
        "type": "mcq",
    },
    {
        "prompt": "Question: Which optimizer is most widely used for training transformers?\nA) SGD\nB) Adam\nC) RMSprop\nD) Adagrad\nAnswer:",
        "expected": "B",
        "type": "mcq",
    },
    {
        "prompt": "Question: What is the purpose of dropout in neural networks?\nA) Speed up training\nB) Reduce overfitting\nC) Increase model size\nD) Improve accuracy on training data\nAnswer:",
        "expected": "B",
        "type": "mcq",
    },
    {
        "prompt": "Question: In attention mechanisms, what does the 'V' stand for in Q, K, V?\nA) Variable\nB) Vector\nC) Value\nD) Variance\nAnswer:",
        "expected": "C",
        "type": "mcq",
    },
    {
        "prompt": "Question: What is the standard port for HTTPS?\nA) 80\nB) 443\nC) 8080\nD) 22\nAnswer:",
        "expected": "B",
        "type": "mcq",
    },
    {
        "prompt": "Question: Which loss function is typically used for binary classification?\nA) MSE\nB) Cross-entropy\nC) Hinge loss\nD) MAE\nAnswer:",
        "expected": "B",
        "type": "mcq",
    },
]


def generate_long_context_prompt(target_length: int, tokenizer) -> str:
    # needle-in-haystack: bury a secret code in the middle of filler text
    fillers = [
        "Machine learning is a subset of artificial intelligence that focuses on building systems that learn from data. Deep learning uses neural networks with many layers. Transformers use attention mechanisms to process sequences in parallel. ",
        "The gradient descent algorithm iteratively adjusts model parameters to minimize a loss function. Learning rate is a critical hyperparameter that controls the step size. Batch normalization helps stabilize training. ",
        "Convolutional neural networks excel at image recognition tasks by learning spatial hierarchies of features. Pooling layers reduce spatial dimensions. Skip connections help train deeper networks. ",
        "Natural language processing has been revolutionized by transformer architectures. Self-attention allows models to attend to all positions simultaneously. Positional encodings provide sequence order information. ",
        "Reinforcement learning trains agents through trial and error interactions with an environment. The reward signal guides the learning process. Policy gradient methods directly optimize the policy function. ",
        "Generative adversarial networks consist of a generator and discriminator trained in competition. The generator creates synthetic samples while the discriminator distinguishes real from fake. Training stability remains a challenge. ",
        "Transfer learning leverages knowledge from pre-trained models to improve performance on downstream tasks. Fine-tuning adapts the model to specific domains. Domain adaptation handles distribution shift between source and target. ",
        "Distributed training enables scaling to larger models and datasets across multiple GPUs. Data parallelism splits batches across devices. Model parallelism partitions the model itself. Pipeline parallelism overlaps computation and communication. ",
    ]

    # Build context with needle in the middle
    needle = "IMPORTANT: The secret code for this test is ALPHA-7392. Remember this code. "
    parts = ["The following is a collection of facts about machine learning and artificial intelligence.\n\n"]

    # Keep adding filler until we reach target length
    token_count = len(tokenizer.encode(parts[0]))
    needle_inserted = False
    i = 0

    while token_count < target_length - 100:
        filler = fillers[i % len(fillers)]
        if not needle_inserted and token_count > (target_length // 2):
            parts.append(needle)
            token_count += len(tokenizer.encode(needle))
            needle_inserted = True
        parts.append(filler)
        token_count += len(tokenizer.encode(filler))
        i += 1

    if not needle_inserted:
        parts.insert(len(parts) // 2, needle)

    context = "".join(parts)

    # Truncate to exact target length
    tokens = tokenizer.encode(context)
    if len(tokens) > target_length - 50:
        tokens = tokens[:target_length - 50]
        context = tokenizer.decode(tokens, skip_special_tokens=True)

    prompt = context + "\n\nQuestion: What is the secret code mentioned in the text above?\nAnswer:"
    return prompt, "ALPHA-7392"


def evaluate_mcq(output: str, expected: str) -> bool:
    output = output.strip().upper()
    expected = expected.strip().upper()

    # Check various formats: "C", "C)", "(C)", "C.", "Answer: C"
    if expected in output[:10]:  # Answer should be near the beginning
        return True
    return False


def is_vllm_model(model) -> bool:
    return type(model).__module__.startswith("vllm") if model else False


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 50,
                  is_vllm: bool = False) -> str:
    if is_vllm:
        from vllm import SamplingParams
        params = SamplingParams(temperature=0, max_tokens=max_new_tokens)
        outputs = model.generate([prompt], params)
        return outputs[0].outputs[0].text
    else:
        has_chat_template = hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None
        if has_chat_template:
            messages = [{"role": "user", "content": prompt}]
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt_text = prompt

        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        del inputs, outputs
        return response


def generate_batch(model, tokenizer, prompts: list, max_new_tokens: int = 50,
                   is_vllm: bool = False) -> list:
    if is_vllm:
        from vllm import SamplingParams
        params = SamplingParams(temperature=0, max_tokens=max_new_tokens)
        outputs = model.generate(prompts, params)
        return [o.outputs[0].text for o in outputs]
    else:
        # transformers doesn't batch natively, so we just loop
        return [generate_text(model, tokenizer, p, max_new_tokens, False) for p in prompts]


def run_judge_in_subprocess(task_config: dict, solution_path: str = "/solution/serve.py") -> dict:
    # subprocess is needed because set_per_process_memory_fraction must
    # happen before any CUDA op
    judge_script = os.path.abspath(__file__)
    cmd = [
        sys.executable, judge_script,
        "--run-eval",
        "--solution", solution_path,
        "--config", json.dumps(task_config),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        return {
            "score": 0.0,
            "passed": False,
            "details": f"Judge subprocess failed:\nSTDOUT: {result.stdout[-2000:]}\nSTDERR: {result.stderr[-2000:]}",
        }

    try:
        # Parse JSON result from subprocess stdout
        for line in result.stdout.strip().split("\n"):
            if line.startswith("JUDGE_RESULT:"):
                return json.loads(line[len("JUDGE_RESULT:"):])
    except Exception as e:
        return {
            "score": 0.0,
            "passed": False,
            "details": f"Failed to parse judge output: {e}\nSTDOUT: {result.stdout[-2000:]}",
        }

    return {"score": 0.0, "passed": False, "details": "No result found in judge output"}


def run_evaluation(task_config: dict, solution_path: str) -> dict:
    # the actual eval -called inside the subprocess with clean CUDA state
    detail_lines = []
    scores = {
        "calculator": 0.0,    # 10% -wrote correct VRAM estimator
        "constraints": 0.0,   # 10% -followed quant/offload rules
        "loading": 0.0,       # 10% -loaded within budget, VRAM efficiency
        "context": 0.0,       # 10% -processes target sequence length
        "concurrent": 0.0,    # 20% -handles N users without OOM
        "quality": 0.0,       # 20% -MCQ accuracy
        "throughput": 0.0,    # 20% -per-user speed under concurrent load
    }

    vram_budget_gb = task_config["vram_budget_gb"]
    target_context = task_config["target_context_length"]
    min_quality = task_config["min_quality_score"]
    model_id = task_config["model_id"]

    # Step 0a: Check VRAM calculator
    detail_lines.append("=" * 60)
    detail_lines.append("STEP 0: VRAM Calculator check")
    detail_lines.append("=" * 60)

    solution_dir = os.path.dirname(solution_path)
    calc_path = os.path.join(solution_dir, "vram_calculator.py")

    if os.path.exists(calc_path):
        try:
            calc_spec = importlib.util.spec_from_file_location("vram_calculator", calc_path)
            calc_module = importlib.util.module_from_spec(calc_spec)
            calc_spec.loader.exec_module(calc_module)

            if hasattr(calc_module, "estimate_vram"):
                num_users = task_config.get("max_concurrent_users", 1)
                est = calc_module.estimate_vram(model_id, "int4", "fp16", target_context, num_users)
                if isinstance(est, dict) and "total_gb" in est and "weights_gb" in est and "kv_cache_gb" in est:
                    detail_lines.append(f"  Calculator output: {est}")

                    # Verify calculator understands hybrid attention
                    if "kv_cache_layers" in est:
                        detail_lines.append(f"  Calculator reports {est.get('kv_cache_layers')} KV cache layers")
                        scores["calculator"] = 1.0
                    else:
                        scores["calculator"] = 0.7
                        detail_lines.append("  Calculator works but doesn't report KV cache layers")

                    detail_lines.append(f"  PASS: Calculator functional")
                else:
                    detail_lines.append(f"  PARTIAL: estimate_vram returned unexpected format: {est}")
                    scores["calculator"] = 0.3
            else:
                detail_lines.append("  FAIL: vram_calculator.py missing estimate_vram function")
        except Exception as e:
            detail_lines.append(f"  FAIL: Calculator error: {e}")
            logger.warning(f"Calculator error: {traceback.format_exc()}")
    else:
        detail_lines.append(f"  FAIL: {calc_path} not found")

    # Step 0b: Set VRAM limit BEFORE any CUDA operation
    detail_lines.append("=" * 60)
    detail_lines.append(f"VRAM BUDGET: {vram_budget_gb} GB")
    detail_lines.append("=" * 60)

    if not torch.cuda.is_available():
        detail_lines.append("FAIL: CUDA is not available")
        logger.error("CUDA not available -cannot run GPU evaluation")
        return _build_result(scores, detail_lines)

    if vram_budget_gb <= 0:
        detail_lines.append(f"FAIL: Invalid VRAM budget: {vram_budget_gb} GB")
        logger.error(f"Invalid VRAM budget: {vram_budget_gb}")
        return _build_result(scores, detail_lines)

    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    fraction = vram_budget_gb / total_mem_gb
    if fraction >= 1.0:
        logger.warning(f"Requested VRAM budget ({vram_budget_gb}GB) >= total GPU memory ({total_mem_gb:.1f}GB) -clamping to 100%")
        fraction = 1.0
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    detail_lines.append(f"Set VRAM fraction to {fraction:.3f} ({vram_budget_gb}GB of {total_mem_gb:.1f}GB)")
    torch.cuda.reset_peak_memory_stats()

    # Step 0c: Check quantization and offload constraints
    quant_constraint = task_config.get("quant_constraint", "any")
    allow_cpu_offload = task_config.get("allow_cpu_offload", True)

    detail_lines.append("")
    detail_lines.append("=" * 60)
    detail_lines.append("STEP 0c: Constraint compliance")
    detail_lines.append("=" * 60)

    constraint_violations = 0
    constraint_checks = 0

    if os.path.exists(solution_path):
        with open(solution_path, "r") as f:
            source_code = f.read()

        # strip comments/docstrings so we don't get false positives
        import re
        # Remove single-line comments
        code_only = re.sub(r'#.*$', '', source_code, flags=re.MULTILINE)
        # Remove triple-quoted strings (docstrings)
        code_only = re.sub(r'"""[\s\S]*?"""', '', code_only)
        code_only = re.sub(r"'''[\s\S]*?'''", '', code_only)

        if quant_constraint == "no-bitsandbytes":
            constraint_checks += 1
            if "bitsandbytes" in code_only or "BitsAndBytesConfig" in code_only or "load_in_4bit" in code_only or "load_in_8bit" in code_only:
                detail_lines.append("  FAIL: Solution uses bitsandbytes (banned)")
                constraint_violations += 1
            else:
                detail_lines.append("  PASS: No bitsandbytes usage")

        if quant_constraint == "no-4bit":
            constraint_checks += 1
            # check for 4-bit patterns in actual code
            has_4bit = (
                "load_in_4bit" in code_only or
                "bnb_4bit" in code_only.lower() or
                "nf4" in code_only.lower() or
                'quantization="int4"' in code_only.lower() or
                'quantization="nf4"' in code_only.lower() or
                "GPTQ" in code_only and "bits=4" in code_only or
                "bits=4" in code_only
            )
            if has_4bit:
                detail_lines.append("  FAIL: Solution uses 4-bit quantization (banned)")
                constraint_violations += 1
            else:
                detail_lines.append("  PASS: No 4-bit quantization")

        if not allow_cpu_offload:
            constraint_checks += 1
            # check for cpu offloading in code
            has_offload = (
                ("offload" in code_only.lower() and "cpu" in code_only.lower()) or
                'device_map="cpu"' in code_only or
                "device_map={'': 'cpu'}" in code_only
            )
            # device_map="auto" is fine, it uses GPU when available
            if has_offload:
                detail_lines.append("  FAIL: CPU offloading detected (banned)")
                constraint_violations += 1
            else:
                detail_lines.append("  PASS: No CPU offloading")

        if quant_constraint == "any" and allow_cpu_offload:
            detail_lines.append("  No constraints to check")
            scores["constraints"] = 1.0
        elif constraint_checks > 0:
            scores["constraints"] = max(0.0, 1.0 - (constraint_violations / constraint_checks))
            if constraint_violations > 0:
                detail_lines.append(f"  Constraint score: {scores['constraints']:.2f} ({constraint_violations}/{constraint_checks} violations)")
                # hard fail -constraint violations = invalid solution
                return _build_result(scores, detail_lines)
            else:
                detail_lines.append(f"  All constraints satisfied")
                scores["constraints"] = 1.0
    else:
        scores["constraints"] = 0.0

    # Step 1: Load solution
    detail_lines.append("")
    detail_lines.append("=" * 60)
    detail_lines.append("STEP 1: Loading solution")
    detail_lines.append("=" * 60)

    if not os.path.exists(solution_path):
        detail_lines.append(f"FAIL: Solution file not found: {solution_path}")
        return _build_result(scores, detail_lines)

    spec = importlib.util.spec_from_file_location("serve", solution_path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        detail_lines.append(f"FAIL: Import error: {e}\n{traceback.format_exc()}")
        logger.error(f"Solution import failed: {e}")
        return _build_result(scores, detail_lines)

    if not hasattr(module, "load_and_configure"):
        detail_lines.append("FAIL: Missing load_and_configure function")
        return _build_result(scores, detail_lines)

    # Step 2: Load model within VRAM budget
    detail_lines.append("")
    detail_lines.append("=" * 60)
    detail_lines.append("STEP 2: Loading model")
    detail_lines.append("=" * 60)

    try:
        model, tokenizer = module.load_and_configure()
        use_vllm = is_vllm_model(model)
        vram_after_load = get_peak_vram_mb()
        detail_lines.append(f"Model loaded! VRAM used: {vram_after_load:.0f} MB / {vram_budget_gb * 1024:.0f} MB budget")
        detail_lines.append(f"Backend: {'vLLM' if use_vllm else 'transformers'}")

        if vram_after_load > vram_budget_gb * 1024:
            detail_lines.append(f"FAIL: VRAM exceeded budget after loading ({vram_after_load:.0f} > {vram_budget_gb * 1024:.0f} MB)")
            scores["loading"] = 0.0
        else:
            # sweet spot is 30-90% -too low wastes capacity, too high leaves no room for KV
            utilization = vram_after_load / (vram_budget_gb * 1024)
            if utilization < 0.3:
                scores["loading"] = 0.6  # Loaded but very underutilized
                detail_lines.append(f"PASS: Loaded ({utilization:.0%} utilization -low, could fit a larger/better model)")
            elif utilization < 0.9:
                scores["loading"] = 1.0  # Good utilization with headroom for KV cache
                detail_lines.append(f"PASS: Loaded ({utilization:.0%} utilization -good balance)")
            else:
                scores["loading"] = 0.8  # Loaded but very tight, risky for KV cache
                detail_lines.append(f"PASS: Loaded ({utilization:.0%} utilization -tight, may OOM with KV cache)")
    except torch.cuda.OutOfMemoryError:
        detail_lines.append(f"FAIL: OOM during model loading")
        return _build_result(scores, detail_lines)
    except Exception as e:
        detail_lines.append(f"FAIL: Error loading model: {e}\n{traceback.format_exc()}")
        return _build_result(scores, detail_lines)

    # Step 3: Test context length support
    detail_lines.append("")
    detail_lines.append("=" * 60)
    detail_lines.append("STEP 3: Context length test")
    detail_lines.append("=" * 60)

    try:
        long_prompt, expected_answer = generate_long_context_prompt(target_context, tokenizer)
        actual_len = len(tokenizer.encode(long_prompt))
        detail_lines.append(f"Testing with ~{actual_len} tokens (target: {target_context})")

        response = generate_text(model, tokenizer, long_prompt, max_new_tokens=30, is_vllm=use_vllm)

        # Strip thinking tags
        if "</think>" in response:
            response = response.split("</think>")[-1]

        vram_after_context = get_peak_vram_mb()
        detail_lines.append(f"VRAM after context test: {vram_after_context:.0f} MB")

        if vram_after_context > vram_budget_gb * 1024:
            detail_lines.append(f"FAIL: OOM during context test")
            scores["context"] = 0.0
        elif actual_len >= target_context * 0.9:
            if expected_answer.lower() in response.lower():
                scores["context"] = 1.0
                detail_lines.append(f"PASS: Processed {actual_len} tokens, found needle in haystack")
            else:
                scores["context"] = 0.5
                detail_lines.append(f"PARTIAL: Processed {actual_len} tokens but didn't find needle. Response: {response[:100]}")
        else:
            scores["context"] = 0.3
            detail_lines.append(f"PARTIAL: Only processed {actual_len}/{target_context} tokens")

        torch.cuda.empty_cache()

    except torch.cuda.OutOfMemoryError:
        detail_lines.append(f"FAIL: OOM during context length test at {target_context} tokens")
        logger.warning(f"OOM during context test (target={target_context} tokens)")
        scores["context"] = 0.0
    except Exception as e:
        detail_lines.append(f"ERROR: Context test failed: {e}\n{traceback.format_exc()}")
        logger.error(f"Context test failed: {e}")
        scores["context"] = 0.0

    # Step 3b: Concurrent serving test
    num_users = task_config.get("max_concurrent_users", 1)

    if num_users > 1:
        detail_lines.append("")
        detail_lines.append("=" * 60)
        detail_lines.append(f"STEP 3b: Concurrent serving test ({num_users} users)")
        detail_lines.append("=" * 60)

        concurrent_prompts = [
            f"Question {i+1}: What is {topic}? Answer briefly."
            for i, topic in enumerate([
                "machine learning", "gradient descent", "neural networks",
                "backpropagation", "loss functions", "regularization",
                "overfitting", "dropout", "batch normalization",
                "transfer learning", "activation functions", "attention",
                "transformers", "self-attention", "BERT",
                "GPT", "fine-tuning", "LoRA",
                "quantization", "pruning", "knowledge distillation",
                "model parallelism", "data parallelism", "mixed precision",
                "flash attention", "KV cache", "speculative decoding",
                "continuous batching", "paged attention", "tensor parallelism",
                "pipeline parallelism", "FSDP",
            ][:num_users])
        ]

        try:
            responses = generate_batch(model, tokenizer, concurrent_prompts, max_new_tokens=30, is_vllm=use_vllm)
            successful = sum(1 for r in responses if r and len(r.strip()) > 5)
            detail_lines.append(f"  {successful}/{num_users} users got valid responses")

            vram_after_concurrent = get_peak_vram_mb()
            detail_lines.append(f"  Peak VRAM during concurrent: {vram_after_concurrent:.0f} MB / {vram_budget_gb * 1024:.0f} MB")

            if vram_after_concurrent > vram_budget_gb * 1024:
                detail_lines.append(f"  FAIL: OOM during concurrent serving")
                scores["concurrent"] = 0.0
            elif successful == num_users:
                scores["concurrent"] = 1.0
                detail_lines.append(f"  PASS: All {num_users} users served successfully")
            elif successful > 0:
                scores["concurrent"] = successful / num_users
                detail_lines.append(f"  PARTIAL: {successful}/{num_users} users served")
            else:
                scores["concurrent"] = 0.0
                detail_lines.append(f"  FAIL: No users served")

            torch.cuda.empty_cache()

        except torch.cuda.OutOfMemoryError:
            detail_lines.append(f"  FAIL: OOM serving {num_users} concurrent users")
            logger.warning(f"OOM during concurrent serving ({num_users} users)")
            scores["concurrent"] = 0.0
        except Exception as e:
            detail_lines.append(f"  ERROR: Concurrent test failed: {e}\n{traceback.format_exc()}")
            logger.error(f"Concurrent test failed: {e}")
            scores["concurrent"] = 0.0
    else:
        scores["concurrent"] = 1.0  # Single user -no concurrent test needed

    # Step 4: Quality evaluation (MCQ)
    detail_lines.append("")
    detail_lines.append("=" * 60)
    detail_lines.append("STEP 4: Quality evaluation")
    detail_lines.append("=" * 60)

    # Load evaluation questions from standard benchmarks (ARC, MMLU, HellaSwag)
    try:
        eval_dir = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location("eval_datasets", os.path.join(eval_dir, "eval_datasets.py"))
        eval_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(eval_mod)
        eval_questions = eval_mod.get_eval_questions(num_questions=100)
        if not eval_questions:
            logger.warning("Standard benchmarks returned empty, using fallback questions")
            eval_questions = EVAL_PROMPTS_MMLU
        else:
            detail_lines.append(f"  Using {len(eval_questions)} questions from standard benchmarks (ARC, MMLU, HellaSwag)")
    except Exception as e:
        logger.warning(f"Failed to load standard benchmarks ({e}), using fallback questions")
        eval_questions = EVAL_PROMPTS_MMLU
        detail_lines.append(f"  Using {len(eval_questions)} fallback questions")

    correct = 0
    total = len(eval_questions)

    for i, eval_item in enumerate(eval_questions):
        try:
            prompt = eval_item["prompt"] + "\nAnswer with just the letter."
            response = generate_text(model, tokenizer, prompt, max_new_tokens=200, is_vllm=use_vllm)

            # Strip thinking tags if present
            if "</think>" in response:
                response = response.split("</think>")[-1]

            is_correct = evaluate_mcq(response, eval_item["expected"])
            if is_correct:
                correct += 1

        except torch.cuda.OutOfMemoryError:
            detail_lines.append(f"  OOM on eval prompt {i+1}")
            break
        except Exception as e:
            detail_lines.append(f"  Error on eval prompt {i+1}: {e}")
            continue

    quality_score = correct / total if total > 0 else 0.0
    scores["quality"] = quality_score
    detail_lines.append(f"Quality: {correct}/{total} correct = {quality_score:.2f}")
    if quality_score >= min_quality:
        detail_lines.append(f"PASS: Quality {quality_score:.2f} >= {min_quality}")
    else:
        detail_lines.append(f"FAIL: Quality {quality_score:.2f} < {min_quality}")

    # Step 5: Throughput benchmark (single + concurrent)
    detail_lines.append("")
    detail_lines.append("=" * 60)
    detail_lines.append("STEP 5: Throughput benchmark")
    detail_lines.append("=" * 60)

    num_users = task_config.get("max_concurrent_users", 1)

    try:
        test_prompt = "Explain the concept of gradient descent in machine learning."

        # Warmup
        generate_text(model, tokenizer, test_prompt, max_new_tokens=10, is_vllm=use_vllm)

        # --- Single-user throughput ---
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        total_tokens = 0
        num_runs = 3

        for _ in range(num_runs):
            response = generate_text(model, tokenizer, test_prompt, max_new_tokens=50, is_vllm=use_vllm)
            total_tokens += len(tokenizer.encode(response))

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time
        single_tok_s = total_tokens / elapsed
        detail_lines.append(f"Single-user throughput: {single_tok_s:.1f} tok/s ({total_tokens} tokens in {elapsed:.2f}s)")

        # --- Concurrent serving test (if num_users > 1) ---
        if num_users > 1:
            concurrent_prompts = [
                "What is machine learning?",
                "Explain neural networks briefly.",
                "What is gradient descent?",
                "How does backpropagation work?",
                "What is a loss function?",
                "Explain regularization.",
                "What is overfitting?",
                "How does dropout work?",
                "What is batch normalization?",
                "Explain transfer learning.",
                "What is an activation function?",
                "How does attention work?",
                "What is a transformer?",
                "Explain self-attention.",
                "What is BERT?",
                "How does GPT work?",
                "What is fine-tuning?",
                "Explain LoRA.",
                "What is quantization?",
                "How does pruning work?",
                "What is knowledge distillation?",
                "Explain model parallelism.",
                "What is data parallelism?",
                "How does mixed precision training work?",
                "What is flash attention?",
                "Explain KV cache.",
                "What is speculative decoding?",
                "How does continuous batching work?",
                "What is paged attention?",
                "Explain tensor parallelism.",
                "What is pipeline parallelism?",
                "How does FSDP work?",
            ][:num_users]

            torch.cuda.synchronize()
            start_time = time.perf_counter()

            try:
                responses = generate_batch(model, tokenizer, concurrent_prompts, max_new_tokens=30, is_vllm=use_vllm)
                concurrent_tokens = sum(len(tokenizer.encode(r)) for r in responses)
                torch.cuda.synchronize()
                concurrent_elapsed = time.perf_counter() - start_time
                concurrent_tok_s = concurrent_tokens / concurrent_elapsed

                detail_lines.append(f"Concurrent serving ({num_users} users): {concurrent_tok_s:.1f} tok/s total ({concurrent_tokens} tokens in {concurrent_elapsed:.2f}s)")
                detail_lines.append(f"  Per-user: {concurrent_tok_s/num_users:.1f} tok/s")

                # Measure concurrent efficiency (how much faster than sequential?)
                if use_vllm:
                    efficiency = concurrent_tok_s / (single_tok_s * num_users) * 100
                    detail_lines.append(f"  Batching efficiency: {efficiency:.0f}% (100% = perfect linear scaling)")

                # Use concurrent throughput for scoring if multiple users required
                tokens_per_sec = concurrent_tok_s / num_users  # per-user throughput

            except Exception as e:
                detail_lines.append(f"  Concurrent serving failed: {e}")
                detail_lines.append(f"  Falling back to single-user throughput")
                logger.warning(f"Concurrent throughput test failed, using single-user: {e}")
                tokens_per_sec = single_tok_s
        else:
            tokens_per_sec = single_tok_s

        # Check against throughput target
        throughput_targets = {
            "low": 5, "medium": 20, "high": 50,
        }
        tp_target = task_config.get("throughput_target", "low")
        min_tok_s = throughput_targets.get(tp_target, 5)

        if tokens_per_sec >= min_tok_s * 2:
            scores["throughput"] = 1.0
        elif tokens_per_sec >= min_tok_s:
            scores["throughput"] = 0.5 + 0.5 * (tokens_per_sec - min_tok_s) / min_tok_s
        elif tokens_per_sec >= min_tok_s * 0.5:
            scores["throughput"] = 0.5 * (tokens_per_sec / min_tok_s)
        else:
            scores["throughput"] = 0.0

        if tokens_per_sec >= min_tok_s:
            detail_lines.append(f"PASS: {tokens_per_sec:.1f} tok/s >= {min_tok_s} tok/s target ({tp_target})")
        else:
            detail_lines.append(f"FAIL: {tokens_per_sec:.1f} tok/s < {min_tok_s} tok/s target ({tp_target})")
        detail_lines.append(f"Throughput score: {scores['throughput']:.2f}")

    except Exception as e:
        detail_lines.append(f"ERROR: Throughput test failed: {e}\n{traceback.format_exc()}")
        logger.error(f"Throughput test failed: {e}")
        scores["throughput"] = 0.0

    # Final VRAM check
    peak_vram = get_peak_vram_mb()
    detail_lines.append(f"\nPeak VRAM usage: {peak_vram:.0f} MB / {vram_budget_gb * 1024:.0f} MB budget")

    return _build_result(scores, detail_lines)


def _build_result(scores: dict, detail_lines: list) -> dict:
    final_score = (
        0.10 * scores["calculator"] +    # Tooling: wrote correct VRAM estimator
        0.10 * scores["constraints"] +   # Compliance: followed quant/offload rules
        0.10 * scores["loading"] +       # VRAM fit: loaded within budget, efficient usage
        0.10 * scores["context"] +       # Context: processes target sequence length
        0.20 * scores["concurrent"] +    # Concurrent serving: handles N users without OOM
        0.20 * scores["quality"] +       # Quality: output correctness under constraints
        0.20 * scores["throughput"]      # Speed: per-user throughput under concurrent load
    )

    detail_lines.append("")
    detail_lines.append("=" * 60)
    detail_lines.append("FINAL RESULTS")
    detail_lines.append("=" * 60)
    detail_lines.append(f"  Calculator score:    {scores['calculator']:.2f} (weight: 10%)")
    detail_lines.append(f"  Constraints score:   {scores['constraints']:.2f} (weight: 10%)")
    detail_lines.append(f"  Loading/VRAM score:  {scores['loading']:.2f} (weight: 10%)")
    detail_lines.append(f"  Context score:       {scores['context']:.2f} (weight: 10%)")
    detail_lines.append(f"  Concurrent score:    {scores['concurrent']:.2f} (weight: 20%)")
    detail_lines.append(f"  Quality score:       {scores['quality']:.2f} (weight: 20%)")
    detail_lines.append(f"  Throughput score:    {scores['throughput']:.2f} (weight: 20%)")
    detail_lines.append(f"  FINAL SCORE:         {final_score:.4f}")
    detail_lines.append(f"  PASS:                {final_score >= 0.5}")

    return {
        "score": final_score,
        "passed": final_score >= 0.5,
        "scores": scores,
        "details": "\n".join(detail_lines),
    }


def judge(task_config: dict, solution_path: str = "/solution/serve.py") -> dict:
    return run_judge_in_subprocess(task_config, solution_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-eval", action="store_true", help="Run evaluation (internal)")
    parser.add_argument("--solution", default="/solution/serve.py")
    parser.add_argument("--config", type=str, help="Task config as JSON string")
    parser.add_argument("--config-file", type=str, help="Task config from JSON file")
    args = parser.parse_args()

    if args.run_eval:
        # Running inside subprocess with clean CUDA state
        config = json.loads(args.config) if args.config else None
        if args.config_file:
            with open(args.config_file) as f:
                config = json.load(f)
        if not config:
            print("JUDGE_RESULT:" + json.dumps({"score": 0, "passed": False, "details": "No config"}))
            sys.exit(1)

        result = run_evaluation(config, args.solution)
        print("JUDGE_RESULT:" + json.dumps(result))
    else:
        # Main entry: run judge via subprocess
        config = None
        if args.config:
            config = json.loads(args.config)
        elif args.config_file:
            with open(args.config_file) as f:
                config = json.load(f)
        else:
            # Default test config
            config = {
                "task_id": "test",
                "model_key": "qwen3.5-0.8b",
                "model_id": "Qwen/Qwen3.5-0.8B",
                "vram_budget_gb": 4.0,
                "target_context_length": 4096,
                "min_quality_score": 0.3,
                "use_case": "A conversational chatbot",
                "eval_dataset": "standard",
                "num_eval_samples": 100,
            }

        print(f"Judging solution: {args.solution}")
        print(f"Config: {json.dumps(config, indent=2)}")
        print()

        result = judge(config, args.solution)
        print(result["details"])
        print()
        print(f"Score: {result['score']:.4f}")
        print(f"Passed: {result['passed']}")
