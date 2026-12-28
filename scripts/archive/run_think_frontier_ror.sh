#!/usr/bin/env bash
# Track 2 v2 ("Holy Shit" Upgrade): Qwen3.5-9B Thinking + Decoupled Frontier Direct Reader ROR GRPO
#
# Upgrades over our v1 9B Self-ROR ablation:
#   1. Decoupled Calibrated Frontier Direct Reader (`accounts/fireworks/models/deepseek-v4p1-flash-1214`)
#      during BOTH RL training and q4_test evaluation (eliminates 9B Self-Reader overconfidence!)
#   2. Thinking Enabled (`--enable-thinking`, 3072 tokens news/reddit, 4096 tokens science, strict </think> check)
#   3. Batched Online ROR GRPO: 80 updates x 4 domain-balanced questions x G=8 = 2,560 rollouts
#      (3.2x more rollouts and 4x lower gradient variance than v1, pure on-policy mu=1, kl_beta=0.02, cosine LR)
#   4. Matched q4_test evaluation at n=600 (200/domain, strict superset of v1's n=300 seed=42!)
set -euo pipefail

cd /root/lateral_RL
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs checkpoints data
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Load FIREWORKS_API_KEY from .env if not already exported
if [ -z "${FIREWORKS_API_KEY:-}" ] && [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
if [ -z "${FIREWORKS_API_KEY:-}" ]; then
  echo "FATAL: FIREWORKS_API_KEY is required for decoupled frontier Direct Reader!"
  exit 1
fi

MODEL="${DA_MODEL:-Qwen/Qwen3.5-9B}"
READER_URL="${READER_URL:-https://api.fireworks.ai/inference/v1}"
READER_MODEL="${READER_MODEL:-accounts/fireworks/models/deepseek-v4p1-flash-1214}"
EVAL_SAMPLES="${EVAL_SAMPLES:-600}"
RL_STEPS="${RL_STEPS:-80}"
Q_PER_STEP="${Q_PER_STEP:-4}"
GROUP_SIZE="${GROUP_SIZE:-8}"
LR="${LR:-1.5e-5}"
KL_BETA="${KL_BETA:-0.02}"

kill_vllm() {
  echo "[da-think] Cleaning up vLLM / GPU processes..."
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | xargs -r kill -9 2>/dev/null || true
  fuser -k -9 8000/tcp 2>/dev/null || true
  sleep 3
}

wait_port() {
  local port="$1"
  local log_file="$2"
  local pid="$3"
  echo "[da-think] Waiting for vLLM on :$port (timeout=600s, log: $log_file)..."
  for i in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
      echo "[da-think] vLLM :$port READY after $((i * 2))s!"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[da-think] ERROR: vLLM :$port exited early! Tail:"
      tail -n 50 "$log_file"
      return 1
    fi
    if (( i % 20 == 0 )); then
      echo "[da-think] :$port starting ($((i * 2))s): $(tail -n 1 "$log_file" 2>/dev/null | cut -c1-120)"
    fi
    sleep 2
  done
  echo "[da-think] ERROR: vLLM :$port timed out!"
  tail -n 50 "$log_file"
  return 1
}

trap kill_vllm EXIT

# Detect GPU layout (2x GPU dedicated vs 1x 80GB+ colocated) + verify real CUDA context init
systemctl start nvidia-fabricmanager 2>/dev/null || true
NUM_GPUS=$(.venv/bin/python -c "import torch; n=torch.cuda.device_count(); assert n>=1, f'CUDA failed: {n}'; _ = torch.zeros(1, device='cuda'); print(n)")
echo "[da-think] Detected ${NUM_GPUS} CUDA GPU(s) (CUDA init OK)"
if [ "$NUM_GPUS" -ge 2 ]; then
  VLLM_GPU=0
  TRAIN_GPU=1
  VLLM_MEM=0.88
else
  VLLM_GPU=0
  TRAIN_GPU=0
  VLLM_MEM=0.42
fi
echo "[da-think] Layout: VLLM_GPU=${VLLM_GPU} (mem=${VLLM_MEM}), TRAIN_GPU=${TRAIN_GPU}"

# Ensure pyarrow + dataset parquet splits exist
.venv/bin/python -c "import pyarrow" 2>/dev/null || uv pip install --python .venv/bin/python pyarrow
if [ ! -f "data/decision_assistants/news/q4_test.parquet" ]; then
  .venv/bin/python -m decision_assistant.data.ingest
fi

# Start persistent vLLM server for 9B (8192 context for thinking + prompt; cap max-num-seqs for GDN/Mamba blocks on H100)
kill_vllm
CUDA_VISIBLE_DEVICES="$VLLM_GPU" VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 .venv/bin/vllm serve "$MODEL" \
  --enable-lora --max-lora-rank 16 --max-loras 4 --language-model-only \
  --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization "$VLLM_MEM" \
  --port 8000 > logs/vllm_da_think.log 2>&1 &
VLLM_PID=$!
wait_port 8000 logs/vllm_da_think.log "$VLLM_PID"

# ==============================================================================
# STAGE 0: Qwen3.5-9B Base (Thinking=True) on q4_test (n=600, DS4.1 Reader)
# ==============================================================================
echo "========================================================================"
echo "[STAGE 0] Eval Qwen3.5-9B Base (Thinking=True) on q4_test (n=${EVAL_SAMPLES})"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
  --label Qwen35_9B_Think_Base \
  --forecaster-url http://127.0.0.1:8000 --forecaster-model "$MODEL" \
  --reader-url "$READER_URL" --reader-model "$READER_MODEL" \
  --enable-thinking --forecast-temp 0.6 --forecast-max-tokens 3072 --science-max-tokens 4096 \
  --domains news,reddit,science --split q4_test --max-samples "$EVAL_SAMPLES" --seed 42 \
  --workers 16 --resume --out logs/da_9b_Think_Base_q4_ds41reader.jsonl

# ==============================================================================
# STAGE 1: Online Frontier-Reader ROR GRPO (Thinking=True, 80x4x8 = 2,560 rollouts)
# ==============================================================================
echo "========================================================================"
echo "[STAGE 1] Online Frontier-Reader ROR GRPO (${RL_STEPS} steps x Q=${Q_PER_STEP} x G=${GROUP_SIZE})"
echo "========================================================================"
if [ ! -f "checkpoints/ror_da_9b_think_fw_ror/final/adapter_model.safetensors" ]; then
  CUDA_VISIBLE_DEVICES="$TRAIN_GPU" .venv/bin/python -m decision_assistant.training.ror_grpo \
    --run-tag da_9b_think_fw_ror \
    --model "$MODEL" \
    --vllm-url http://127.0.0.1:8000 \
    --reader-url "$READER_URL" --reader-model "$READER_MODEL" \
    --enable-thinking \
    --max-new-tokens 3072 --science-max-new-tokens 4096 --max-seq-len 5120 \
    --steps "$RL_STEPS" --questions-per-step "$Q_PER_STEP" --group-size "$GROUP_SIZE" \
    --lr "$LR" --warmup-steps 6 --kl-beta "$KL_BETA" --mu 1 \
    --save-every 20 --seed 42
fi

# ==============================================================================
# STAGE 2: Final Eval Qwen3.5-9B Think + Frontier-ROR on q4_test (n=600)
# ==============================================================================
echo "========================================================================"
echo "[STAGE 2] Eval Qwen3.5-9B Think + Frontier-ROR on q4_test (n=${EVAL_SAMPLES})"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
  --label Qwen35_9B_Think_FW_ROR \
  --forecaster-url http://127.0.0.1:8000 --forecaster-model "$MODEL" \
  --forecaster-adapter checkpoints/ror_da_9b_think_fw_ror/final \
  --reader-url "$READER_URL" --reader-model "$READER_MODEL" \
  --enable-thinking --forecast-temp 0.6 --forecast-max-tokens 3072 --science-max-tokens 4096 \
  --domains news,reddit,science --split q4_test --max-samples "$EVAL_SAMPLES" --seed 42 \
  --workers 16 --resume --out logs/da_9b_Think_FW_ROR_q4_ds41reader.jsonl

# ==============================================================================
# STAGE 3: Paired Statistical Comparisons
# ==============================================================================
echo "========================================================================"
echo "[STAGE 3] Paired Statistical Comparisons (q4_test)"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
  --compare logs/da_9b_Think_Base_q4_ds41reader.jsonl logs/da_9b_Think_FW_ROR_q4_ds41reader.jsonl
if [ -f "logs/da_9b_Base_q4_ds41reader.jsonl" ]; then
  .venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
    --compare logs/da_9b_Base_q4_ds41reader.jsonl logs/da_9b_Think_Base_q4_ds41reader.jsonl
fi
if [ -f "logs/da_9b_SFT_ROR_q4_ds41reader.jsonl" ]; then
  .venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
    --compare logs/da_9b_SFT_ROR_q4_ds41reader.jsonl logs/da_9b_Think_FW_ROR_q4_ds41reader.jsonl
fi
echo "[da-think COMPLETE]"
