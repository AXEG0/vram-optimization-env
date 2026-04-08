#!/bin/bash
# Sandbox runner - isolates agent solution in a locked-down container
# Usage: ./run_sandbox.sh <solution_dir> <task_config_json> [vram_budget_gb]

set -euo pipefail

SOLUTION_DIR="${1:?Usage: $0 <solution_dir> <task_config_json>}"
TASK_CONFIG="${2:?Usage: $0 <solution_dir> <task_config_json>}"
VRAM_BUDGET="${3:-4.0}"
TIMEOUT="${TIMEOUT:-600}"
IMAGE="${IMAGE:-vram-env}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
GPU_DEVICE="${GPU_DEVICE:-0}"
SESSION_ID=$(head -c 8 /dev/urandom | xxd -p)

echo "=== VRAM Optimization Sandbox ==="
echo "Session:  ${SESSION_ID}"
echo "Solution: ${SOLUTION_DIR}"
echo "GPU:      ${GPU_DEVICE}"
echo "VRAM:     ${VRAM_BUDGET} GB"
echo "Timeout:  ${TIMEOUT}s"
echo "================================="

# fully locked down: no network, read-only, no capabilities, resource limits
timeout ${TIMEOUT} docker run \
    --rm \
    --name "vram-sandbox-${SESSION_ID}" \
    --runtime=nvidia \
    --gpus "\"device=${GPU_DEVICE}\"" \
    --user 1000:1000 \
    --read-only \
    --tmpfs /tmp:rw,size=2g \
    --tmpfs /home/ubuntu:rw,size=512m \
    --network=none \
    --memory=16g \
    --memory-swap=16g \
    --cpus=4.0 \
    --pids-limit=512 \
    --cap-drop=ALL \
    --security-opt=no-new-privileges \
    --ulimit nofile=1024:1024 \
    --ulimit nproc=512:512 \
    -v "${HF_CACHE}:/home/ubuntu/.cache/huggingface:ro" \
    -v "${SOLUTION_DIR}:/solution:ro" \
    -e "HF_HOME=/home/ubuntu/.cache/huggingface" \
    -e "TRANSFORMERS_CACHE=/home/ubuntu/.cache/huggingface/hub" \
    -e "HF_HUB_OFFLINE=1" \
    -e "NVIDIA_DRIVER_CAPABILITIES=compute,utility" \
    "${IMAGE}" \
    python3 /environment/judge.py \
        --solution /solution/serve.py \
        --config "${TASK_CONFIG}"

EXIT_CODE=$?

if [ ${EXIT_CODE} -eq 124 ]; then
    echo "TIMEOUT: exceeded ${TIMEOUT}s"
    exit 1
elif [ ${EXIT_CODE} -ne 0 ]; then
    echo "ERROR: exited with code ${EXIT_CODE}"
    exit ${EXIT_CODE}
fi
