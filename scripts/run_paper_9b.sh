#!/usr/bin/env bash
# Run from a machine with a local vLLM server. No resource provisioning.
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
py="$PWD/.venv/bin/python"
ref="$PWD/vendor/decision-assistants"
sft=checkpoints/da_sft_seed_9b
model=Qwen/Qwen3.5-9B
run="${RUN_NAME:-da_9b_paper_v1}"
out="logs/$run"
train_url=http://127.0.0.1:8101
eval_url=http://127.0.0.1:8102
gemini_key="${GEMINI_API_KEY:-${GEMINIT_API_KEY:-}}"
gemini_url="${READER_URL:-https://generativelanguage.googleapis.com/v1beta/openai}"
gemini_model="${READER_MODEL:-gemini-3.8-flash}"
train_reader_thinking="${TRAIN_READER_THINKING:-0}"
eval_reader_thinking="${EVAL_READER_THINKING:-0}"
rl_steps="${RL_STEPS:-80}"
q_per_step="${Q_PER_STEP:-4}"
group_size="${GROUP_SIZE:-8}"
warmup_steps="${WARMUP_STEPS:-6}"
save_every="${SAVE_EVERY:-1}"
eval_max_samples="${EVAL_MAX_SAMPLES:-600}"
eval_workers="${EVAL_WORKERS:-24}"
mode="${1:-help}"

train_reader_args() {
  if curl -fsS "$train_url/health" >/dev/null 2>&1; then
    echo "Using paper training reader service at $train_url" >&2
    TRAIN_READER_FLAGS=(--paper-url "$train_url")
  elif [[ -n $gemini_key ]]; then
    if [[ $train_reader_thinking == 1 ]]; then
      echo "Using Gemini training reader ($gemini_model, thinking=ON) with paper IPO loss" >&2
      TRAIN_READER_FLAGS=(--ipo --reader-url "$gemini_url" --reader-model "$gemini_model"
        --reader-api-key "$gemini_key" --reader-thinking --reader-max-tokens 8192)
    else
      echo "Using Gemini training reader ($gemini_model, thinking=low) with paper IPO loss" >&2
      TRAIN_READER_FLAGS=(--ipo --reader-url "$gemini_url" --reader-model "$gemini_model"
        --reader-api-key "$gemini_key" --reader-max-tokens 4096)
    fi
  else
    echo "Start serve-train (OPENROUTER_API_KEY) or set GEMINI_API_KEY in .env" >&2
    exit 1
  fi
}

eval_reader_args() {
  if curl -fsS "$eval_url/health" >/dev/null 2>&1; then
    echo "Using paper eval reader service at $eval_url" >&2
    EVAL_READER_FLAGS=(--paper-url "$eval_url")
  elif [[ -n $gemini_key ]]; then
    if [[ $eval_reader_thinking == 1 ]]; then
      echo "Using Gemini eval reader ($gemini_model, thinking=ON)" >&2
      EVAL_READER_FLAGS=(--reader-url "$gemini_url" --reader-model "$gemini_model"
        --reader-api-key "$gemini_key" --reader-thinking --reader-max-tokens 8192)
    else
      echo "Using Gemini eval reader ($gemini_model, thinking=low)" >&2
      EVAL_READER_FLAGS=(--reader-url "$gemini_url" --reader-model "$gemini_model"
        --reader-api-key "$gemini_key" --reader-max-tokens 4096)
    fi
  else
    echo "Start serve-eval (OPENAI_EVAL_KEY_FILE) or set GEMINI_API_KEY in .env" >&2
    exit 1
  fi
}

case "$mode" in
  serve-model)
    export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
    vllm_mem="${VLLM_MEM:-0.88}"
    exec .venv/bin/vllm serve "$model" --host 127.0.0.1 --port 8000 --enable-lora \
      --max-loras 8 --max-lora-rank 16 --language-model-only --generation-config vllm \
      --max-model-len 32768 --max-num-seqs 32 --gpu-memory-utilization "$vllm_mem" ;;
  serve-train|serve-eval)
    mkdir -p "$out"
    if [[ $mode == serve-train ]]; then
      : "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY for the training reader}"
      port=8101
      config="$ref/training/qwen/rewards/haiku.json"
    else
      : "${OPENAI_EVAL_KEY_FILE:?Set OPENAI_EVAL_KEY_FILE to the evaluation key file}"
      export OPENAI_EVAL_KEY_FILE="$("$py" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve(strict=True))' "$OPENAI_EVAL_KEY_FILE")"
      port=8102
      config="$PWD/$out/reader.json"
      "$py" -c 'import json,sys; print(json.dumps([json.load(open(sys.argv[1]))]))' \
        "$ref/evaluation/configs/qwen.json" > "$config"
    fi
    usage="$PWD/$out/$mode.usage.jsonl"
    cd "$ref"
    exec "$py" -m evaluation.run serve "$config" --port "$port" --usage-log "$usage" ;;
  smoke)
    curl -fsS http://127.0.0.1:8000/v1/models >/dev/null
    train_reader_args
    eval_reader_args
    [[ -s $sft/adapter_model.safetensors ]] || { echo "Missing $sft" >&2; exit 1; }
    smoke_tag="${run}_smoke"
    smoke_out="logs/$smoke_tag"
    rm -rf "checkpoints/ror_$smoke_tag" "$smoke_out" "logs/train_ror_${smoke_tag}_metrics.jsonl"
    mkdir -p "$smoke_out"
    echo "[smoke 1/3] 1-step IPO train + 18K VRAM preflight (warm-started from sft)"
    "$py" -m decision_assistant.training.ror_grpo --run-tag "$smoke_tag" --model "$model" \
      "${TRAIN_READER_FLAGS[@]}" --resume-from "$sft" --enable-thinking --temperature 1 --mu 1 --kl-beta 0 \
      --max-new-tokens 8192 --science-max-new-tokens 16384 --max-seq-len 32768 --preflight-seq-len 18432 \
      --steps 1 --questions-per-step 2 --group-size 4 --warmup-steps 1 \
      --lr 0.00001 --save-every 1 --seed 42
    echo "[smoke 2/3] Verify --resume-training continues cleanly from step_001 -> step 2"
    "$py" -m decision_assistant.training.ror_grpo --run-tag "$smoke_tag" --model "$model" \
      "${TRAIN_READER_FLAGS[@]}" --resume-from "$sft" --resume-training --enable-thinking --temperature 1 --mu 1 --kl-beta 0 \
      --max-new-tokens 8192 --science-max-new-tokens 16384 --max-seq-len 32768 \
      --steps 2 --questions-per-step 2 --group-size 4 --warmup-steps 1 \
      --lr 0.00001 --save-every 1 --seed 42
    echo "[smoke 3/3] Eval 6 q4_test scenarios on base, sft, and smoke checkpoint"
    for arm in base sft smoke; do
      case "$arm" in
        base) adapter="" ;;
        sft) adapter="$sft" ;;
        smoke) adapter="checkpoints/ror_$smoke_tag/final" ;;
      esac
      extra=()
      if [[ -n $adapter ]]; then extra=(--forecaster-adapter "$adapter"); fi
      "$py" -m decision_assistant.evaluation.ror_evaluator --label "$arm" --forecaster-model "$model" \
        "${EVAL_READER_FLAGS[@]}" --forecaster-api-key EMPTY --enable-thinking --forecast-temp 1 --forecast-top-p 1 \
        --forecast-max-tokens 8192 --science-max-tokens 16384 --retry-max-tokens 20480 \
        --split q4_test --max-samples 6 --seed 42 --workers 6 --resume \
        --out "$smoke_out/$arm.jsonl" "${extra[@]}"
    done
    "$py" -m decision_assistant.evaluation.ror_evaluator --compare "$smoke_out/base.jsonl" "$smoke_out/sft.jsonl"
    "$py" -m decision_assistant.evaluation.ror_evaluator --compare "$smoke_out/sft.jsonl" "$smoke_out/smoke.jsonl"
    echo "[smoke OK] All end-to-end checks passed." ;;
  train)
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    [[ -f data/decision_assistants/news/q4_test.parquet ]] || "$py" -m decision_assistant.data.ingest
    curl -fsS http://127.0.0.1:8000/v1/models >/dev/null
    train_reader_args
    [[ -s $sft/adapter_model.safetensors ]] || { echo "Missing $sft" >&2; exit 1; }
    for arm in direct supervised; do
      tag="${run}_$arm"
      extra=()
      if [[ $arm == supervised ]]; then extra=(--resume-from "$sft"); fi
      if [[ -s checkpoints/ror_$tag/final/adapter_model.safetensors ]]; then continue; fi
      "$py" -m decision_assistant.training.ror_grpo --run-tag "$tag" --model "$model" \
        "${TRAIN_READER_FLAGS[@]}" --resume-training --enable-thinking --temperature 1 --mu 1 --kl-beta 0 \
        --max-new-tokens 8192 --science-max-new-tokens 16384 --max-seq-len 32768 --preflight-seq-len 18432 \
        --steps "$rl_steps" --questions-per-step "$q_per_step" --group-size "$group_size" --warmup-steps "$warmup_steps" \
        --lr 0.00001 --save-every "$save_every" --seed 42 "${extra[@]}"
    done ;;
  eval)
    [[ -f data/decision_assistants/news/q4_test.parquet ]] || "$py" -m decision_assistant.data.ingest
    curl -fsS http://127.0.0.1:8000/v1/models >/dev/null
    eval_reader_args
    mkdir -p "$out"
    for arm in ${EVAL_ARMS:-base direct sft supervised}; do
      case "$arm" in
        base) adapter="" ;;
        sft) adapter="$sft" ;;
        *) adapter="checkpoints/ror_${run}_$arm/final" ;;
      esac
      extra=()
      if [[ -n $adapter ]]; then
        [[ -s $adapter/adapter_model.safetensors ]] || { echo "Missing $adapter" >&2; exit 1; }
        extra=(--forecaster-adapter "$adapter")
      fi
      "$py" -m decision_assistant.evaluation.ror_evaluator --label "$arm" --forecaster-model "$model" \
        "${EVAL_READER_FLAGS[@]}" --forecaster-api-key EMPTY --enable-thinking --forecast-temp 1 --forecast-top-p 1 \
        --forecast-max-tokens 8192 --science-max-tokens 16384 --retry-max-tokens 20480 \
        --split q4_test --max-samples "$eval_max_samples" --seed 42 --workers "$eval_workers" --resume \
        --out "$out/$arm.jsonl" "${extra[@]}"
    done
    bash scripts/run_paper_9b.sh compare ;;
  compare)
    for pair in "base direct" "base sft" "sft direct" "sft supervised" "direct supervised"; do
      read -r a b <<< "$pair"
      [[ -s "$out/$a.jsonl" && -s "$out/$b.jsonl" ]] || continue
      "$py" -m decision_assistant.evaluation.ror_evaluator --compare "$out/$a.jsonl" "$out/$b.jsonl"
    done ;;
  *) echo "Usage: bash scripts/run_paper_9b.sh {serve-model|serve-train|serve-eval|smoke|train|eval|compare}" ;;
esac
