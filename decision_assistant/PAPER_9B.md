# Decision Assistants with Qwen3.5-9B

The [runner](run_da_9b_paper.sh) uses four checkpoints. The primary comparison for the supervised step is **direct versus supervised**. Both receive the same number of reinforcement updates on the same scenarios. Supervised training adds examples and compute, so this measures the effect of adding that step at a fixed reinforcement budget.

| Output | Starting point | Reinforcement updates |
| --- | --- | ---: |
| base | Original Qwen3.5-9B | 0 |
| sft | Existing supervised checkpoint, 111 rewritten examples over two passes | 0 |
| direct | Original Qwen3.5-9B | 80 |
| supervised | Same supervised checkpoint as sft | 80 |

## Reference and differences

Use the [authors' repository](https://github.com/shash42/decision-assistants/tree/55670f55706b0ce41052d969a1f9a5d55d8ac514) at `vendor/decision-assistants`. This is a separate checkout. The runner reads its training and evaluation reader configurations directly.

- Each update uses 4 questions and 8 sampled replies per question over 80 updates (`RL_STEPS`, `Q_PER_STEP`, `GROUP_SIZE` are env-overridable). That is 2,560 generated replies per training path (scaled from the paper's cluster batch of 32×16×600 for single-node feasibility). The authors' training service uses Claude Haiku 5.5 to read the forecast and assess its writing (or `gemini-3.8-flash` via `GEMINI_API_KEY` when `serve-train` is not running). Each flagged issue subtracts 0.01 from the training reward. The logged Brier Skill measures forecast accuracy before that deduction.
- Both paths use the token loss from `training/qwen/objective.py` with the probabilities returned by the sampling server. An invalid reply receives the lowest valid reward for that question minus 0.25. An entirely invalid group gets zero rewards. Training uses the extra fixed shuffle for science only.
- The model is Qwen3.5-9B with rank-16 low-rank adapters (small trainable weight updates). The authors used Qwen4-35B and a distributed training system. This implementation keeps the local trainer, averages the loss over sampled tokens, uses its cosine learning rate schedule and clips the gradient norm at 1. The supervised checkpoint came from the earlier non-thinking setup. All four evaluation paths enable reasoning.
- Evaluation defaults to 600 fourth-quarter test scenarios (`EVAL_MAX_SAMPLES=600`, 200 per domain; set `EVAL_MAX_SAMPLES=0` for all 1,950), in frozen option order. When using the Gemini fallback reader, reader thinking defaults to off (`TRAIN_READER_THINKING=0`, `EVAL_READER_THINKING=0`). The first generation limit is 8,192 tokens for news and Reddit and 16,384 for science. The two retries allow 20,480 each, an intentional increase over the reference configuration. Each retry generates a new answer.
- Report first-attempt and final completion rates alongside accuracy. A missing reasoning terminator, empty answer or abnormal stop fails the attempt. After three failures the scenario stays in the completion denominator and receives no score. Reader failures retry the same forecast. Paired comparisons use only scenarios scored on both sides. Different completion rates can still change which scenarios enter each comparison.

## Running later

The runner has no default training action. Use a Linux machine with two suitable GPUs sharing a filesystem and shared memory. The model server needs vLLM with dynamic adapter loading, completion token IDs and sampled log probabilities. The learner needs PyTorch, Transformers with Qwen3.5 support, PEFT, Accelerate and PyArrow. Install the reference reader dependencies in the same project environment with `uv pip install --python .venv/bin/python -r vendor/decision-assistants/requirements.txt fastapi uvicorn`. Supply the local dataset under `data/decision_assistants` and the existing adapter under `checkpoints/da_sft_seed_9b`.

Run each service in its own terminal from the project root. Export `OPENROUTER_API_KEY` for the training service and `OPENAI_EVAL_KEY_FILE` pointing to a private key file for evaluation. Both require access to the named models. The services bind to localhost. Training and evaluation make paid requests.

```bash
CUDA_VISIBLE_DEVICES=0 bash decision_assistant/run_da_9b_paper.sh serve-model
bash decision_assistant/run_da_9b_paper.sh serve-train
bash decision_assistant/run_da_9b_paper.sh serve-eval
```

With the services running, verify everything end-to-end with `smoke`, then execute `train` and `eval` in sequence.

```bash
CUDA_VISIBLE_DEVICES=1 bash decision_assistant/run_da_9b_paper.sh smoke
CUDA_VISIBLE_DEVICES=1 bash decision_assistant/run_da_9b_paper.sh train
bash decision_assistant/run_da_9b_paper.sh eval
```

Training checkpoints after every update with optimizer state (pruning non-milestone intermediates while retaining milestone adapters every 20 updates), skips completed arms, and resumes from the latest `step_XXX` checkpoint if interrupted. Evaluation resumes under `logs/da_9b_paper_v1/`. Use `bash decision_assistant/run_da_9b_paper.sh compare` to repeat comparisons from those files. Use a fresh run name and restart the model server if changing weights or settings. Earlier experiments have separate output paths.
