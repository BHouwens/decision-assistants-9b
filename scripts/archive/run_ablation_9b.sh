#!/usr/bin/env bash
# Track 2 (BYR-663..666): Full 4-Arm Qwen/Qwen3.5-9B Decision Assistant Ablation on Verda
# Supports 2x A100 80GB (GPU0=vLLM, GPU1=PyTorch) OR 1x A100 80GB (colocated GPU0).
#
# Arms evaluated on 300 matched held-out q4_test scenarios (~840 MCQs, exact shash42 Brier Skill):
#   1. Qwen3.5-9B Base            (BYR-663)
#   2. Qwen3.5-9B rewrite-SFT     (BYR-664: 150 train.parquet self_rewrite seeds, 2 epochs LoRA)
#   3. Qwen3.5-9B Base + ROR GRPO (BYR-665 Arm A: 100 steps pure online Self-ROR RL, no SFT)
#   4. Qwen3.5-9B SFT  + ROR GRPO (BYR-665 Arm B: 100 steps online Self-ROR RL from rewrite-SFT)
#   5. Paired permutation & 95% bootstrap CI comparisons across all 4 arms (BYR-666)
set -euo pipefail

cd /root/lateral_RL
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs checkpoints data
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODEL="${DA_MODEL:-Qwen/Qwen3.5-9B}"
EVAL_SAMPLES="${EVAL_SAMPLES:-300}"
SEED_COUNT="${SEED_COUNT:-150}"
RL_STEPS="${RL_STEPS:-100}"
GROUP_SIZE="${GROUP_SIZE:-8}"

kill_vllm() {
  echo "[da-9b] Cleaning up vLLM / GPU processes..."
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | xargs -r kill -9 2>/dev/null || true
  fuser -k -9 8000/tcp 2>/dev/null || true
  sleep 3
}

wait_port() {
  local port="$1"
  local log_file="$2"
  local pid="$3"
  echo "[da-9b] Waiting for vLLM on :$port (timeout=600s, log: $log_file)..."
  for i in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
      echo "[da-9b] vLLM :$port READY after $((i * 2))s!"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[da-9b] ERROR: vLLM :$port exited early! Tail:"
      tail -n 50 "$log_file"
      return 1
    fi
    if (( i % 20 == 0 )); then
      echo "[da-9b] :$port starting ($((i * 2))s): $(tail -n 1 "$log_file" 2>/dev/null | cut -c1-120)"
    fi
    sleep 2
  done
  echo "[da-9b] ERROR: vLLM :$port timed out!"
  tail -n 50 "$log_file"
  return 1
}

trap kill_vllm EXIT

# Ensure fabric manager & detect GPU count (1 vs 2 GPUs)
systemctl start nvidia-fabricmanager 2>/dev/null || true
NUM_GPUS=$(.venv/bin/python -c "import torch; n=torch.cuda.device_count(); assert n>=1, f'CUDA failed: {n}'; print(n)")
echo "[da-9b] Detected ${NUM_GPUS} CUDA GPU(s)"
if [ "$NUM_GPUS" -ge 2 ]; then
  VLLM_GPU=0
  TRAIN_GPU=1
  VLLM_MEM=0.85
else
  VLLM_GPU=0
  TRAIN_GPU=0
  VLLM_MEM=0.40
fi
echo "[da-9b] Layout: VLLM_GPU=${VLLM_GPU} (mem=${VLLM_MEM}), TRAIN_GPU=${TRAIN_GPU}"

# Ensure pyarrow + dataset parquet splits exist
.venv/bin/python -c "import pyarrow" 2>/dev/null || uv pip install --python .venv/bin/python pyarrow
if [ ! -f "data/decision_assistants/news/q4_test.parquet" ]; then
  .venv/bin/python -m decision_assistant.data.ingest
fi

# Start persistent vLLM server for 9B (supports up to 4 hot-loaded LoRA adapters + Base Reader!)
kill_vllm
CUDA_VISIBLE_DEVICES="$VLLM_GPU" VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 .venv/bin/vllm serve "$MODEL" \
  --enable-lora --max-lora-rank 16 --max-loras 4 --language-model-only \
  --max-model-len 8192 --gpu-memory-utilization "$VLLM_MEM" \
  --port 8000 > logs/vllm_da_9b.log 2>&1 &
VLLM_PID=$!
wait_port 8000 logs/vllm_da_9b.log "$VLLM_PID"

# ==============================================================================
# STAGE 0 (BYR-663): Qwen3.5-9B Base Baseline on q4_test (300 scenarios)
# ==============================================================================
echo "========================================================================"
echo "[STAGE 0 / BYR-663] Eval Qwen3.5-9B Base on q4_test (n=${EVAL_SAMPLES})"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
  --label Qwen35_9B_Base \
  --forecaster-url http://127.0.0.1:8000 --forecaster-model "$MODEL" \
  --reader-url http://127.0.0.1:8000 --reader-model "$MODEL" \
  --domains news,reddit,science --split q4_test --max-samples "$EVAL_SAMPLES" --seed 42 \
  --workers 12 --resume --out logs/da_9b_Base_q4.jsonl

# ==============================================================================
# STAGE 1 (BYR-664): Calibrated rewrite.txt Self-Distill Seeds + Gentle LoRA SFT
# ==============================================================================
echo "========================================================================"
echo "[STAGE 1A / BYR-664] Generating ${SEED_COUNT} rewrite.txt SFT seeds (train only)"
echo "========================================================================"
if [ ! -f "data/da_sft_seed_9b.jsonl" ]; then
  .venv/bin/python -m decision_assistant.data.generate_sft_seeds \
    --mode self_rewrite --domains news,reddit,science --count "$SEED_COUNT" --seed 42 \
    --draft-url http://127.0.0.1:8000 --draft-model "$MODEL" \
    --teacher-url http://127.0.0.1:8000 --teacher-model "$MODEL" \
    --reader-url http://127.0.0.1:8000 --reader-model "$MODEL" \
    --min-brier-skill 0.30 --workers 12 \
    --out data/da_sft_seed_9b.jsonl
fi

echo "========================================================================"
echo "[STAGE 1B / BYR-664] Training Stage-1 Gentle LoRA SFT (2 epochs, lr=2e-5)"
echo "========================================================================"
if [ ! -f "checkpoints/da_sft_seed_9b/adapter_model.safetensors" ]; then
  CUDA_VISIBLE_DEVICES="$TRAIN_GPU" .venv/bin/python -m decision_assistant.training.sft \
    --seed data/da_sft_seed_9b.jsonl --model "$MODEL" \
    --out checkpoints/da_sft_seed_9b --epochs 2 --lr 2e-5 --grad-accum 8 --max-seq-len 4096
fi

echo "========================================================================"
echo "[STAGE 1C / BYR-664] Eval Qwen3.5-9B rewrite-SFT on q4_test (n=${EVAL_SAMPLES})"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
  --label Qwen35_9B_SFT \
  --forecaster-url http://127.0.0.1:8000 --forecaster-model "$MODEL" \
  --forecaster-adapter checkpoints/da_sft_seed_9b \
  --reader-url http://127.0.0.1:8000 --reader-model "$MODEL" \
  --domains news,reddit,science --split q4_test --max-samples "$EVAL_SAMPLES" --seed 42 \
  --workers 12 --resume --out logs/da_9b_SFT_q4.jsonl

# ==============================================================================
# STAGE 2A (BYR-665 Arm A): Pure Online Self-ROR GRPO from Base (NO SFT)
# ==============================================================================
echo "========================================================================"
echo "[STAGE 2A / BYR-665] Pure Online Self-ROR GRPO from Base (${RL_STEPS} steps, G=${GROUP_SIZE})"
echo "========================================================================"
if [ ! -f "checkpoints/ror_da_9b_base_ror/final/adapter_model.safetensors" ]; then
  CUDA_VISIBLE_DEVICES="$TRAIN_GPU" .venv/bin/python -m decision_assistant.training.ror_grpo \
    --run-tag da_9b_base_ror --model "$MODEL" \
    --vllm-url http://127.0.0.1:8000 \
    --reader-url http://127.0.0.1:8000 --reader-model "$MODEL" \
    --steps "$RL_STEPS" --group-size "$GROUP_SIZE" --lr 1.5e-5 --warmup-steps 5 \
    --kl-beta 0.02 --mu 2 --save-every 25 --seed 42
fi

# ==============================================================================
# STAGE 2B (BYR-665 Arm B): Online Self-ROR GRPO from rewrite-SFT (SFT Jump-Starter!)
# ==============================================================================
echo "========================================================================"
echo "[STAGE 2B / BYR-665] Online Self-ROR GRPO from rewrite-SFT (${RL_STEPS} steps, G=${GROUP_SIZE})"
echo "========================================================================"
if [ ! -f "checkpoints/ror_da_9b_sft_ror/final/adapter_model.safetensors" ]; then
  CUDA_VISIBLE_DEVICES="$TRAIN_GPU" .venv/bin/python -m decision_assistant.training.ror_grpo \
    --run-tag da_9b_sft_ror --model "$MODEL" \
    --resume-from checkpoints/da_sft_seed_9b \
    --vllm-url http://127.0.0.1:8000 \
    --reader-url http://127.0.0.1:8000 --reader-model "$MODEL" \
    --steps "$RL_STEPS" --group-size "$GROUP_SIZE" --lr 1.5e-5 --warmup-steps 5 \
    --kl-beta 0.02 --mu 2 --save-every 25 --seed 42
fi

# ==============================================================================
# STAGE 3 (BYR-666): Final Paired q4_test Evaluation & Significance Tests
# ==============================================================================
echo "========================================================================"
echo "[STAGE 3A / BYR-666] Eval Base+ROR on q4_test (n=${EVAL_SAMPLES})"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
  --label Qwen35_9B_Base_ROR \
  --forecaster-url http://127.0.0.1:8000 --forecaster-model "$MODEL" \
  --forecaster-adapter checkpoints/ror_da_9b_base_ror/final \
  --reader-url http://127.0.0.1:8000 --reader-model "$MODEL" \
  --domains news,reddit,science --split q4_test --max-samples "$EVAL_SAMPLES" --seed 42 \
  --workers 12 --resume --out logs/da_9b_Base_ROR_q4.jsonl

echo "========================================================================"
echo "[STAGE 3B / BYR-666] Eval SFT+ROR on q4_test (n=${EVAL_SAMPLES})"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator \
  --label Qwen35_9B_SFT_ROR \
  --forecaster-url http://127.0.0.1:8000 --forecaster-model "$MODEL" \
  --forecaster-adapter checkpoints/ror_da_9b_sft_ror/final \
  --reader-url http://127.0.0.1:8000 --reader-model "$MODEL" \
  --domains news,reddit,science --split q4_test --max-samples "$EVAL_SAMPLES" --seed 42 \
  --workers 12 --resume --out logs/da_9b_SFT_ROR_q4.jsonl

echo "========================================================================"
echo "[STAGE 3C / BYR-666] Paired Statistical Comparisons (q4_test, n=${EVAL_SAMPLES})"
echo "========================================================================"
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator --compare logs/da_9b_Base_q4.jsonl logs/da_9b_SFT_q4.jsonl
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator --compare logs/da_9b_Base_q4.jsonl logs/da_9b_Base_ROR_q4.jsonl
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator --compare logs/da_9b_Base_q4.jsonl logs/da_9b_SFT_ROR_q4.jsonl
.venv/bin/python -m decision_assistant.evaluation.ror_evaluator --compare logs/da_9b_Base_ROR_q4.jsonl logs/da_9b_SFT_ROR_q4.jsonl

kill_vllm
echo "========================================================================"
echo "[ALL COMPLETE] Track 2 (9B Decision Assistant 4-Arm Ablation) Finished!"
echo "========================================================================"
