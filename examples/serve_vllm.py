# Qwen3.5-0.8B via vLLM - paged attention + continuous batching
import torch


def load_and_configure():
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    model_id = "Qwen/Qwen3.5-0.8B"

    model = LLM(
        model=model_id,
        dtype="float16",
        quantization="bitsandbytes",
        load_format="bitsandbytes",
        max_model_len=4096,
        max_num_seqs=4,
        gpu_memory_utilization=0.9,
        enforce_eager=True,  # cuda graphs cause issues with some models
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def serve_request(model, tokenizer, prompt: str, max_tokens: int = 50) -> str:
    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=max_tokens,
    )

    outputs = model.generate([prompt], sampling_params)
    return outputs[0].outputs[0].text


def serve_batch(model, tokenizer, prompts: list, max_tokens: int = 50) -> list:
    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=max_tokens,
    )

    outputs = model.generate(prompts, sampling_params)
    return [o.outputs[0].text for o in outputs]


if __name__ == "__main__":
    print("Loading model with vLLM...")
    model, tokenizer = load_and_configure()

    # Test single request
    response = serve_request(model, tokenizer, "What is 2+2?")
    print(f"Single request: {response}")

    # Test batch (concurrent users)
    prompts = [
        "What is the capital of France?",
        "Explain gradient descent briefly.",
        "What is a transformer in ML?",
        "Name three programming languages.",
    ]
    responses = serve_batch(model, tokenizer, prompts)
    for p, r in zip(prompts, responses):
        print(f"\nQ: {p}\nA: {r[:100]}")
