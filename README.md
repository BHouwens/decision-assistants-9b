# Decision Assistants — Qwen3.5-9B Single-Node Replication & SFT vs. RL Study

A single-node, 2-GPU replication and post-training study of the **Decision Assistants** framework using **`Qwen3.5-9B`** with rank-16 LoRA adapters, `vLLM` dynamic adapter serving, and online reader-scored reinforcement learning (IPO / GRPO).

This repository isolates the **direct RL vs. SFT warm-start** question on a small open-weight model (`9B`) under realistic single-node compute constraints, evaluated directly against the official benchmark (`q4_test`, identical Brier Skill formula) from [shash42/decision-assistants](https://github.com/shash42/decision-assistants/tree/55670f55706b0ce41052d969a1f9a5d55d8ac514).

---

## Preliminary Results (`q4_test` — Brier Skill & Top-1 Accuracy)

Side-by-side comparison against the official paper models in `vendor/decision-assistants/logs/main-results/benchmark.csv` (same `q4_test` dataset and Brier Skill formula):

| Model | Overall BS (Top-1) | News BS (Top-1) | Reddit BS (Top-1) | Science BS (Top-1) |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen3.5-9B (direct)` *(ours, 80-step IPO RL)* | `+0.158` (41.1%) | `+0.170` (40.8%) | `+0.113` (33.8%) | `+0.190` (48.7%) |
| `Qwen3.5-9B (base)` *(ours, 0 RL)* | `+0.171` (41.4%) | `+0.189` (41.6%) | `+0.181` (37.1%) | `+0.142` (45.4%) |
| `Qwen3.5-9B (sft)` *(ours, 111-ex SFT)* | **`+0.215`** (40.7%) | **`+0.245`** (40.7%) | **`+0.220`** (37.8%) | `+0.179` (43.5%) |
| `Inkling 2 Mini` *(paper base)* | `+0.225` (40.5%) | `+0.251` (39.4%) | `+0.183` (33.2%) | `+0.242` (48.9%) |
| `Qwen 4 35B` *(paper base)* | `+0.228` (41.4%) | `+0.198` (38.7%) | `+0.187` (34.7%) | `+0.299` (50.8%) |
| `Haiku 5.5` *(frontier)* | `+0.259` (43.4%) | `+0.234` (39.6%) | `+0.168` (34.6%) | `+0.374` (56.0%) |
| `Sonnet 5.5` *(frontier)* | `+0.314` (47.7%) | `+0.290` (45.1%) | `+0.212` (36.7%) | `+0.440` (61.5%) |
| `Inkling 2 Mini (Ours)` *(paper RL)* | `+0.351` (47.1%) | `+0.345` (45.6%) | `+0.309` (44.1%) | `+0.398` (51.7%) |
| `Qwen 4 35B (Ours)` *(paper RL)* | `+0.360` (50.8%) | `+0.368` (50.2%) | `+0.326` (47.8%) | `+0.388` (54.3%) |
| `Opus 5.5` *(frontier)* | `+0.365` (51.7%) | `+0.346` (49.0%) | `+0.242` (39.4%) | `+0.506` (66.8%) |
| `Astra 6.3` *(frontier)* | `+0.421` (54.2%) | `+0.387` (50.6%) | `+0.312` (45.4%) | `+0.565` (66.6%) |

### Key Takeaways
1. **111-example SFT alone punches far above 9B scale:** Two passes over 111 rewritten examples (`Qwen3.5-9B sft`, zero RL) lift overall Brier Skill from **`+0.171` → `+0.215`**, surpassing both **Qwen 4 35B base** and **Haiku 5.5** on News (`+0.245` vs. `+0.198` / `+0.234`) and Reddit (`+0.220` vs. `+0.187` / `+0.168`).
2. **Anemic single-node rollout budget (0.8% of paper scale):** The official paper ran **600 steps × 32 questions × 16 rollouts = 307,200 rollouts** on a **35B** model. Our single-node 9B pilot ran **80 steps × 4 questions × 8 rollouts = 2,560 rollouts** (**0.8%** of the paper's rollout budget). At that budget, unwarmed direct IPO RL (`Qwen3.5-9B direct`) improved Science (`+0.142` → `+0.190`) but regressed overall (`+0.171` → `+0.158`) via News/Reddit calibration drop.
3. **Next experiments:** Matched `SFT + RL` (`supervised` arm), larger rollout budgets, and scaling from `9B` → `27B` to separate unwarmed-RL rigidity from rollout-budget and batch-size starvation.

---

## Architecture & Repository Layout

```text
decision-assistants-9b/
├── README.md                          # Overview, q4_test results table, quickstart
├── docs/
│   ├── PAPER_9B.md                    # Experimental protocol, reference differences, runbook
│   └── reference/
│       ├── Decision_Assistants.pdf             # Original paper
│       └── Decision_Assistants_Supplement.pdf  # Original paper supplement
├── scripts/
│   ├── run_paper_9b.sh                # Main 4-arm matched runner (base, sft, direct, supervised)
│   └── archive/                       # Earlier pilot & ablation runners
│       ├── run_ablation_9b.sh
│       ├── run_think_frontier_ror.sh
│       └── run_v3_20k.sh
├── decision_assistant/
│   ├── data/
│   │   ├── ingest.py                  # Dataset ingestion into local parquet splits
│   │   └── generate_sft_seeds.py      # SFT seed generation (strictly train split)
│   ├── evaluation/
│   │   ├── ror_evaluator.py           # Brier Skill + writing-flag evaluator & paired comparison
│   │   ├── paper_reader.py            # Bridge to upstream paper reader configs
│   │   └── rescore.py                 # Offline rescoring with reader
│   └── training/
│       ├── sft.py                     # Supervised LoRA warm-start trainer
│       ├── ror_grpo.py                # 2-GPU online IPO/GRPO RL trainer
│       └── fireworks.py               # Hosted Fireworks training runner
└── vendor/
    └── decision-assistants/           # Git submodule pinned to shash42/decision-assistants@55670f5
```

---

## Quickstart (2-GPU Linux Machine)

### 1. Clone With Upstream Reference Submodule
This repo pins the authors' repository (`shash42/decision-assistants` at commit `55670f5`) as a git submodule at `vendor/decision-assistants`:

```bash
git clone --recurse-submodules <this-repo-url>
# Or, if already cloned:
git submodule update --init --recursive
```

### 2. Environment Setup
Install PyTorch, `vLLM` (with dynamic LoRA adapter loading), `transformers` (with Qwen3.5 support), `peft`, `accelerate`, `pyarrow`, and the reference reader dependencies into `.venv`:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r vendor/decision-assistants/requirements.txt fastapi uvicorn
# Plus your CUDA-matched torch, vllm, transformers, peft, accelerate, pyarrow
```

### 3. Ingest Data & Configure Keys
```bash
.venv/bin/python -m decision_assistant.data.ingest
```
Export `OPENROUTER_API_KEY` (for `serve-train`) and `OPENAI_EVAL_KEY_FILE` (for `serve-eval`), or set `GEMINI_API_KEY` for the `gemini-3.8-flash` fallback reader.

### 4. Run Services & Training
See `docs/PAPER_9B.md` for full details. In separate terminals from the repo root:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_paper_9b.sh serve-model
bash scripts/run_paper_9b.sh serve-train
bash scripts/run_paper_9b.sh serve-eval
```

Then run smoke verification, training, evaluation, and paired comparison:

```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/run_paper_9b.sh smoke
CUDA_VISIBLE_DEVICES=1 bash scripts/run_paper_9b.sh train
bash scripts/run_paper_9b.sh eval
bash scripts/run_paper_9b.sh compare
```

---

## Attribution
Built on the benchmark, evaluation framework, and problem formulation from [shash42/decision-assistants](https://github.com/shash42/decision-assistants).
