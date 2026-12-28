#!/usr/bin/env bash
# Track 2 v3: Qwen3.5-9B Thinking (20K token headroom across ALL domains) +
#             Calibrated Thinking-Reader Online ROR GRPO (zero truncation wall!)
#
# Key fixes over v2:
#   1. 20,480 generation tokens across news, reddit, AND science (max_model_len=24576)
#      -> eliminates the 60% Base truncation & 92% early-RL truncation overconfidence confound.
#   2. Chunked lm_head logprobs + mandatory 20,480-token VRAM preflight BEFORE step 1.
#   3. Thinking-enabled calibrated RL training Reader (Fireworks DeepSeek-V4.1-Flash thinking
#      or Gemini 2.5 Flash thinking if GEMINI_API_KEY / READER_URL is set).
#   4. Deeper LoRA (r=32, alpha=64), 80 steps x Q=4 x G=8 = 2,560 rollouts.
#   5. Final q4_test (n=600) forecasts saved cleanly for exact paper-matched local
#      rescoring via Codex (`gpt-6.2-sol`, reasoning_effort="high").
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs checkpoints

if [ -f ".env" ]; then
  set -a
  source .env
  set +a
fi

MODEL="Qwen/Qwen3.5-9B"
# Auto-select Gemini 3.8 Flash thinking Reader (r=0.986 vs gpt-6.2-sol high!) if GEMINI_API_KEY is set
GEMINI_KEY="${GEMINI_API_KEY:-${GEMINIT_API_KEY:-}}"
if [ -n "$GEMINI_KEY" ] && [ -z "${READER_URL:-}" ]; then
  READER_URL="https://generativelanguage.googleapis.com/v1beta/openai"
  READER_MODEL="${READER_MODEL:-gemini-3.8-flash}"
  READER_API_KEY="$GEMINI_KEY"
else
  READER_URL="${READER_URL:-https://api.fireworks.ai/inference/v1}"
  READER_MODEL="${READER_MODEL:-accounts/fireworks/models/deepseek-v4p1-flash-1214}"
  READER_API_KEY="${READER_API_KEY:-${FIREWORKS_API_KEY:-}}"
fi

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-20480}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
EVAL_SAMPLES="${EVAL_SAMPLES:-600}"
RL_STEPS="${RL_STEPS:-80}"
Q_PER_STEP="${Q_PER_STEP:-4}"
GROUP_SIZE="${GROUP_SIZE:-8}"
LORA_R="${LORA_R:-32}"
LR="${LR:-2e-5}"
KL_BETA="${KL_BETA:-0.02}"

if [ -z "$READER_API_KEY" ]; then
  echo "[da-v3 ERROR] READER_API_KEY / FIREWORKS_API_KEY not set in .env!" >&2
  exit 1
fi

kill_vllm() {
  echo "[da-v3] Cleaning up vLLM / GPU processes..."
  pkill -9 -f "vllm serve" 2>/dev/null || true
  pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
  sleep 2
}

wait_port() {
  local port="$1" logf="$2" pid="$3" waited=0
  echo "[da-v3] Waiting for vLLM on :${port} (timeout=600s, log: ${logf})..."
  while [ "$waited" -lt 600 ]; do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[da-v3] vLLM :${port} READY after ${waited}s!"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[da-v3 ERROR] vLLM exited early! Tail of ${logf}:" >&2
      tail -n 60 "$logf" >&2 || true
      exit 1
    fi
    if [ $((waited % 40)) -eq 0 ] && [ "$waited" -gt 0 ]; then
      echo "[da-v3] :${port} starting (${waited}s): $(tail -n 1 "$logf" 2>/dev/null | cut -c1-140)"
    fi
    sleep 2
    waited=$((waited + 2))
  done
  echo "[da-v3 ERROR] Timed out waiting for vLLM :${port}" >&2
  tail -n 60 "$logf" >&2 || true
  exit 1
}

trap kill_vllm EXIT

# Verify real CUDA context init
GPU_COUNT=$(.venv/bin/python -c "import torch; n=torch.cuda.device_count(); torch.zeros(1, device='cuda'); print(n)")
echo "[da-v3] Detected ${GPU_COUNT} CUDA GPU(s) (CUDA init OK) | MAX_NEW_TOKENS=${MAX_NEW_TOKENS} MAX_MODEL_LEN=${MAX_MODEL_LEN}"
if [ "$GPU_COUNT" -ge 2 ]; then
  VLLM_GPU=0
  TRAIN_GPU=1
  VLLM_MEM=0.88
else
  VLLM_GPU=0
  TRAIN_GPU=0
  VLLM_MEM=0.40
fi
echo "[da-v3] Layout: VLLM_GPU=${VLLM_GPU} (mem=${VLLM_MEM}), TRAIN_GPU=${TRAIN_GPU}"

.venv/bin/python -c "import pyarrow" 2>/dev/null || uv pip install --python .venv/bin/python pyarrow
if [ ! -f "data/decision_assistants/news/q4_test.parquet" ]; then
  .venv/bin/python -m decision_assistant.data.ingest
fi

# Start persistent vLLM server with 24,576 context + rank-32 LoRA support
kill_vllm
CUDA_VISIBLE_DEVICES="$VLLM_GPU" VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 .venv/bin/vllm serve "$MODEL" \
  --enable-lora --max-lora-rank "$LORA_R" --max-loras 4 --language-model-only \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 32 --gpu-memory-utilization "$VLLM_MEM" \
  --port 8000 > logs/vllm_da_v3_20k.log 2>&1 &
VLLM_PID=$!
wait_port 8000 logs/vllm_da_v3_20k.log "$VLLM_PID"

# ==============================================================================
# STAGE 0: Qwen3.5-9B Think Base (20K budget across ALL domains) on q4_test (n=600)
# ==============================================================================
echo "========================================================================"
echo "[STAGE 0] Eval Qwen3.5-9B Think Base (20K headroom, n=${EVAL_SAMPLES})"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
  --label Qwen35_9B_v3_Think20K_Base \
  --forecaster-url http://127.0.0.1:8000 --forecaster-model "$MODEL" \
  --reader-url "$READER_URL" --reader-model "$READER_MODEL" --reader-api-key "$READER_API_KEY" \
  --enable-thinking --reader-thinking --reader-max-tokens 8192 \
  --forecast-temp 0.6 --forecast-max-tokens "$MAX_NEW_TOKENS" \
  --domains news,reddit,science --split q4_test --max-samples "$EVAL_SAMPLES" --seed 42 \
  --workers 16 --resume --out logs/da_9b_v3_20k_Base_q4.jsonl

# ==============================================================================
# STAGE 1: Online Thinking-Reader ROR GRPO (20K headroom + VRAM preflight)
# ==============================================================================
echo "========================================================================"
echo "[STAGE 1] Online Thinking-Reader ROR GRPO (${RL_STEPS} x Q=${Q_PER_STEP} x G=${GROUP_SIZE}, 20K cap)"
echo "========================================================================"
if [ ! -f "checkpoints/ror_da_9b_v3_20k/final/adapter_model.safetensors" ]; then
  CUDA_VISIBLE_DEVICES="$TRAIN_GPU" .venv/bin/python -m decision_assistant.training.ror_grpo \
    --run-tag da_9b_v3_20k \
    --model "$MODEL" \
    --vllm-url http://127.0.0.1:8000 \
    --reader-url "$READER_URL" --reader-model "$READER_MODEL" --reader-api-key "$READER_API_KEY" \
    --enable-thinking --reader-thinking --reader-max-tokens 8192 \
    --lora-r "$LORA_R" \
    --max-new-tokens "$MAX_NEW_TOKENS" --max-seq-len "$MAX_MODEL_LEN" \
    --preflight-seq-len "$MAX_NEW_TOKENS" \
    --steps "$RL_STEPS" --questions-per-step "$Q_PER_STEP" --group-size "$GROUP_SIZE" \
    --lr "$LR" --warmup-steps 6 --kl-beta "$KL_BETA" --mu 1 \
    --save-every 20 --seed 42
fi

# ==============================================================================
# STAGE 2: Final Eval Qwen3.5-9B v3 20K + ROR on q4_test (n=600)
# ==============================================================================
echo "========================================================================"
echo "[STAGE 2] Eval Qwen3.5-9B v3 20K + ROR (n=${EVAL_SAMPLES})"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
  --label Qwen35_9B_v3_Think20K_ROR \
  --forecaster-url http://127.0.0.1:8000 --forecaster-model "$MODEL" \
  --forecaster-adapter checkpoints/ror_da_9b_v3_20k/final \
  --reader-url "$READER_URL" --reader-model "$READER_MODEL" --reader-api-key "$READER_API_KEY" \
  --enable-thinking --reader-thinking --reader-max-tokens 8192 \
  --forecast-temp 0.6 --forecast-max-tokens "$MAX_NEW_TOKENS" \
  --domains news,reddit,science --split q4_test --max-samples "$EVAL_SAMPLES" --seed 42 \
  --workers 16 --resume --out logs/da_9b_v3_20k_ROR_q4.jsonl

# ==============================================================================
# STAGE 3: Paired Comparison (training Reader; exact gpt-6.2-sol high runs locally via Codex)
# ==============================================================================
echo "========================================================================"
echo "[STAGE 3] Paired Comparison (Training Reader, n=${EVAL_SAMPLES})"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
  --compare logs/da_9b_v3_20k_Base_q4.jsonl logs/da_9b_v3_20k_ROR_q4.jsonl

echo "[da-v3 COMPLETE]"
