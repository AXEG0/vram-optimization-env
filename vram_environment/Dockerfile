FROM nvidia/cuda:12.6.0-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv python3-dev git \
    && rm -rf /var/lib/apt/lists/*

# ML stack + serving
RUN pip3 install --no-cache-dir --break-system-packages \
    torch \
    transformers \
    accelerate \
    bitsandbytes \
    huggingface_hub \
    safetensors \
    vllm \
    langchain \
    langchain-community \
    langchain-openai \
    langgraph \
    langgraph-prebuilt

# strip out anything the agent shouldn't have
RUN rm -f /usr/bin/apt /usr/bin/apt-get /usr/bin/dpkg \
    /usr/bin/wget /usr/bin/curl /usr/bin/nc \
    /usr/bin/ssh /usr/bin/scp 2>/dev/null || true

COPY judge.py /environment/judge.py
COPY task_generator.py /environment/task_generator.py

RUN mkdir -p /solution /workspace /home/ubuntu/.cache && \
    chown -R ubuntu:ubuntu /solution /workspace /home/ubuntu

# grab configs so the agent doesn't need internet for AutoConfig
RUN python3 -c "from transformers import AutoConfig; AutoConfig.from_pretrained('Qwen/Qwen3.5-0.8B')" 2>/dev/null || true
RUN python3 -c "from transformers import AutoConfig; AutoConfig.from_pretrained('Qwen/Qwen3.5-2B')" 2>/dev/null || true

USER ubuntu
WORKDIR /workspace

CMD ["python3", "/environment/judge.py", "--solution", "/solution/serve.py"]
