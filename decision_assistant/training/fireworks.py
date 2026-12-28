#!/usr/bin/env python3
"""Fireworks Serverless Training (Free or Paid Tier) Decision Assistant Runner.

Runs an end-to-end Decision Assistant SFT-Boost + Online Self-ROR RL experiment on Fireworks
using `FiretitanServiceClient` / `ServiceClient` (`training_tier="free"` on `inkling-2-small`
or `glm-5p3-flash`, or `training_tier="paid"` on smaller models like `Qwen3.5-9B` / `Qwen3-4B`).

Because all sampling uses checkpoints from the active run (Step-0 frozen snapshot for Base eval
and Direct Reader v6, plus `kind="inflight"` snapshots during RL), BOTH trainer tokens AND
rollout/reader sampling are $0 on `training_tier="free"`!

Phases:
  0. Eval Base (Step-0 snapshot) on matched `q4_test` scenarios
  1. Optional Stage-1 Calibrated `rewrite.txt` SFT Boost strictly on `train.parquet` (<= 2026-06-30)
     + Eval SFT on the exact same `q4_test` scenarios
  2. Online Self-ROR RL (`ppo` loss, exact `shash42` Brier Skill + `ForecastGRPO` relative malformed penalty)
  3. Eval Final RL checkpoint on `q4_test` + paired permutation p-values & 95% bootstrap CIs

Usage:
  # $0 offline CPU dry-run:
  .venv/bin/python decision_assistant/train_fireworks_da.py --dry-run --eval-samples 12 --sft-count 6 --rl-steps 3 --group-size 4

  # Real $0 Fireworks Free-Tier run on Inkling-2-Small (SFT-Boost + 40-step ROR RL):
  .venv/bin/python decision_assistant/train_fireworks_da.py \
      --run-tag inkling2_sft_ror --training-tier free \
      --base-model accounts/fireworks/models/inkling-2-small \
      --tokenizer-model thinkingmachines/Inkling-2-Small \
      --eval-samples 60 --sft-count 48 --sft-epochs 1 --rl-steps 40 --group-size 8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision_assistant.data.generate_sft_seeds import OFFICIAL_REWRITE_TEMPLATE
from decision_assistant.evaluation.ror_evaluator import (
    build_dimensions,
    build_forecast_messages,
    build_reader_messages,
    compare_runs,
    resume_records,
    sample_key,
    dimension_id,
    level_letter,
    load_samples,
    parse_and_score_reader_reply,
    strip_think_block,
    summarize_records,
)
from decision_assistant.training.ror_grpo import compute_group_rewards_and_advantages


def load_dotenv(env_path: Path = ROOT / ".env") -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def extract_visible_text(raw_text: str) -> str:
    """Extract visible final text for Inkling-2 (`<|content_text|>...<|end_message|>`) or Qwen/GLM (`</think>`)."""
    if "<|content_text|>" in raw_text:
        # Take the final content_text block (after any <|content_thinking|> block)
        part = raw_text.rsplit("<|content_text|>", 1)[-1]
        for stop_tok in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
            if stop_tok in part:
                part = part.split(stop_tok, 1)[0]
        return part.strip()
    if "<|content_thinking|>" in raw_text:
        # Thinking never closed into content_text -> empty (treated as truncated/invalid)
        return ""
    return strip_think_block(raw_text)


def render_prompt_ids(tokenizer: Any, messages: list[dict[str, str]], effort: float | None = None) -> list[int]:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if effort is not None:
        try:
            text = tokenizer.apply_chat_template(messages, reasoning_effort=effort, **kwargs)
        except TypeError:
            text = tokenizer.apply_chat_template(messages, **kwargs)
    else:
        text = tokenizer.apply_chat_template(messages, **kwargs)
    return list(tokenizer.encode(text, add_special_tokens=False))


def render_sft_ids_and_mask(
    tokenizer: Any, messages: list[dict[str, str]], max_seq_len: int, effort: float | None = None
) -> tuple[list[int], list[float]]:
    prompt_ids = render_prompt_ids(tokenizer, messages[:1], effort=effort)
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
    if effort is not None:
        try:
            full_text = tokenizer.apply_chat_template(messages, reasoning_effort=effort, **kwargs)
        except TypeError:
            full_text = tokenizer.apply_chat_template(messages, **kwargs)
    else:
        full_text = tokenizer.apply_chat_template(messages, **kwargs)
    full_ids = list(tokenizer.encode(full_text, add_special_tokens=False))
    prefix = min(len(prompt_ids), len(full_ids))
    mask = [0.0] * prefix + [1.0] * (len(full_ids) - prefix)
    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        mask = mask[:max_seq_len]
    return full_ids, mask


class FireworksSamplerWrapper:
    """Thin wrapper over `FiretitanSamplingClient` (or mock in `--dry-run`)."""

    def __init__(self, sampler: Any, tokenizer: Any, *, effort: float | None = 0.2, dry_run: bool = False):
        self.sampler = sampler
        self.tokenizer = tokenizer
        self.effort = effort
        self.dry_run = dry_run

    def sample_group(
        self,
        messages: list[dict[str, str]],
        *,
        num_samples: int = 1,
        temperature: float = 0.0,
        max_tokens: int = 1536,
        seed: int = 42,
    ) -> tuple[list[int], list[dict[str, Any]]]:
        if self.dry_run:
            rng = random.Random(seed)
            prompt_ids = [1, 2, 3, 4, 5]
            seqs = []
            for i in range(num_samples):
                txt = (
                    f"Calibrated forecast #{i}: the primary outcome carries roughly {45 + (i*7)%35}% probability, "
                    f"while the secondary alternative carries approximately {35 - (i*5)%20}% with residual tail risk."
                )
                toks = [10 + i, 11, 12, 13]
                lps = [-0.5 - 0.1 * i, -0.4, -0.3, -0.2]
                seqs.append({"tokens": toks, "logprobs": lps, "raw_text": txt, "visible": txt, "truncated": False})
            return prompt_ids, seqs

        from fireworks.training.sdk import types

        prompt_ids = render_prompt_ids(self.tokenizer, messages, effort=self.effort)
        model_in = types.ModelInput.from_ints(prompt_ids)
        stop = [self.tokenizer.eos_token] if self.tokenizer.eos_token else None
        params = types.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95 if temperature > 0 else 1.0,
            stop=stop,
        )
        resp = self.sampler.sample(prompt=model_in, num_samples=num_samples, sampling_params=params).result()
        seqs = []
        for seq in resp.sequences:
            toks = list(seq.tokens)
            lps = [float(x) for x in (seq.logprobs or [0.0] * len(toks))]
            raw = self.tokenizer.decode(toks, skip_special_tokens=False)
            vis = extract_visible_text(raw)
            stop_reason = str(getattr(seq, "stop_reason", "") or "").lower()
            truncated = ("length" in stop_reason) or (len(toks) >= max_tokens)
            seqs.append({"tokens": toks, "logprobs": lps, "raw_text": raw, "visible": vis, "truncated": truncated})
        return prompt_ids, seqs


def score_forecast_with_sampler(
    row: dict[str, Any],
    visible_forecast: str,
    reader_sampler: FireworksSamplerWrapper,
    *,
    seed: int = 42,
    reader_max_tokens: int = 1024,
) -> tuple[dict[str, Any], bool]:
    dims = build_dimensions(row, seed=seed)
    if reader_sampler.dry_run:
        rng = random.Random(seed + abs(hash(visible_forecast)) % 10000)
        claims = []
        for idx, dim in enumerate(dims):
            n = len(dim["levels"])
            ws = [rng.uniform(0.1, 1.0) for _ in range(n)]
            ws[dim["levels"].index(dim["truth"])] += rng.uniform(0.2, 1.3)
            s = sum(ws)
            claims.append({"claim": dimension_id(idx), "probabilities": {level_letter(i): round(w / s, 4) for i, w in enumerate(ws)}})
        return parse_and_score_reader_reply(json.dumps({"claims": claims}), dims)

    r_msgs = build_reader_messages(
        domain=row["domain"],
        background=str(row.get("background") or ""),
        question=str(row.get("question") or ""),
        prediction=visible_forecast,
        dimensions=dims,
    )
    _, seqs = reader_sampler.sample_group(r_msgs, num_samples=1, temperature=0.0, max_tokens=reader_max_tokens)
    raw = seqs[0]["visible"] or seqs[0]["raw_text"]
    scored, ok = parse_and_score_reader_reply(raw, dims)
    if not ok:
        # One clean retry at temperature=0.2 so a rare Reader JSON blip doesn't corrupt RL rewards
        _, seqs2 = reader_sampler.sample_group(r_msgs, num_samples=1, temperature=0.2, max_tokens=reader_max_tokens)
        raw2 = seqs2[0]["visible"] or seqs2[0]["raw_text"]
        scored2, ok2 = parse_and_score_reader_reply(raw2, dims)
        if ok2:
            return scored2, True
    return scored, ok


def evaluate_q4(
    label: str,
    rows: list[dict[str, Any]],
    forecaster: FireworksSamplerWrapper,
    reader: FireworksSamplerWrapper,
    out_path: Path,
    *,
    forecast_max_tokens: int,
    reader_max_tokens: int,
    workers: int,
    seed: int,
) -> list[dict[str, Any]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_map = {}
    if out_path.exists():
        done_map = resume_records(out_path, rows)
        print(f"[{label}] Resuming eval: {len(done_map)}/{len(rows)} already done in {out_path}", flush=True)

    todo = [(i, r) for i, r in enumerate(rows) if sample_key(r) not in done_map]
    records = list(done_map.values())
    t0 = time.monotonic()

    def _eval_one(i: int, row: dict[str, Any]) -> dict[str, Any]:
        f_msgs = build_forecast_messages(
            domain=row["domain"],
            decision_date=str(row.get("forecast_date") or ""),
            background=str(row.get("background") or ""),
            question=str(row.get("question") or ""),
        )
        _, seqs = forecaster.sample_group(f_msgs, num_samples=1, temperature=0.0, max_tokens=forecast_max_tokens, seed=seed + i)
        vis = seqs[0]["visible"] or seqs[0]["raw_text"].strip()
        scored, ok = score_forecast_with_sampler(row, vis, reader, seed=seed + i, reader_max_tokens=reader_max_tokens)
        return {
            "sample_id": row["sample_id"],
            "split": row["split"],
            "domain": row["domain"],
            "forecast_date": str(row.get("forecast_date") or ""),
            "forecast": vis,
            "forecast_words": len(vis.split()),
            "n_mcqs": len(scored["dimensions"]),
            "reader_valid": ok,
            "mean_brier_skill": scored["mean_brier_skill"],
            "mean_uniform_chance": scored["mean_uniform_chance"],
            "mean_top1": scored["mean_top1"],
            "dimensions": scored["dimensions"],
        }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_eval_one, i, r) for i, r in todo]
        for done_n, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if done_n % 15 == 0 or done_n == len(todo):
                print(
                    f"[{label}] {len(records)}/{len(rows)} scored ({time.monotonic()-t0:.1f}s) | "
                    f"latest={rec['domain']} BS={rec['mean_brier_skill']:+.3f} Top1={rec['mean_top1']:.2f}",
                    flush=True,
                )

    summarize_records(records, label)
    return records


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Fireworks Serverless Training (Free/Paid) Decision Assistant Runner.")
    ap.add_argument("--run-tag", default="inkling2_sft_ror")
    ap.add_argument("--base-model", default="accounts/fireworks/models/inkling-2-small")
    ap.add_argument("--tokenizer-model", default="thinkingmachines/Inkling-2-Small")
    ap.add_argument("--training-tier", default="free", choices=["free", "paid"])
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--effort", type=float, default=0.2, help="Reasoning effort for Inkling-2 (0.2=low, 0.7=medium)")
    ap.add_argument("--domains", default="news,reddit,science")
    ap.add_argument("--eval-samples", type=int, default=60)
    ap.add_argument("--sft-count", type=int, default=48, help="Number of train.parquet rewrite.txt SFT seeds (0 to skip SFT)")
    ap.add_argument("--sft-epochs", type=int, default=1)
    ap.add_argument("--sft-batch-size", type=int, default=8)
    ap.add_argument("--sft-lr", type=float, default=5e-5)
    ap.add_argument("--rl-steps", type=int, default=40)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--rl-lr", type=float, default=5e-5)
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--loss-fn", default="ppo", choices=["ppo", "importance_sampling", "cispo", "dapo", "gspo"])
    ap.add_argument("--forecast-max-tokens", type=int, default=3072)
    ap.add_argument("--reader-max-tokens", type=int, default=1536)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    q4_rows = load_samples(domains, "q4_test", args.eval_samples, seed=args.seed)
    train_pool = load_samples(domains, "train", max(args.sft_count + args.rl_steps * 2, 300), seed=args.seed)
    for row in train_pool:
        if str(row.get("forecast_date") or "") > "2026-06-30":
            raise RuntimeError(f"LEAKAGE BLOCKED: {row['sample_id']}")

    base_out = ROOT / "logs" / f"da_fw_{args.run_tag}_base_q4.jsonl"
    sft_out = ROOT / "logs" / f"da_fw_{args.run_tag}_sft_q4.jsonl"
    final_out = ROOT / "logs" / f"da_fw_{args.run_tag}_final_q4.jsonl"
    metrics_out = ROOT / "logs" / f"train_da_fw_{args.run_tag}_metrics.jsonl"
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    svc = None
    tc = None
    tokenizer = None
    safe_tag = re.sub(r"[^a-z0-9-]+", "-", args.run_tag.lower()).strip("-")[:36] or "run"
    try:
        if not args.dry_run:
            api_key = os.environ.get("FIREWORKS_API_KEY", "").strip()
            if not api_key:
                raise SystemExit("Missing FIREWORKS_API_KEY in environment or .env!")
            from transformers import AutoTokenizer
            from fireworks.training.sdk import ServiceClient, types

            print(f"[fw-da] Loading tokenizer {args.tokenizer_model} ...", flush=True)
            try:
                tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model, local_files_only=True)
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model)

            print(f"[fw-da] Connecting to Fireworks Serverless Training ({args.base_model}, tier={args.training_tier}) ...", flush=True)
            svc = ServiceClient(api_key=api_key)
            tc = svc.create_lora_training_client(
                base_model=args.base_model,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                training_tier=args.training_tier,
            )
            print(f"[fw-da] Connected! Getting initial Step-0 frozen snapshot (also serves as $0 Direct Reader)...", flush=True)
            raw_init_sampler = tc.save_weights_and_get_sampling_client(name=f"{safe_tag}-step0")
        else:
            raw_init_sampler = None

        init_sampler = FireworksSamplerWrapper(raw_init_sampler, tokenizer, effort=args.effort, dry_run=args.dry_run)
        reader_sampler = FireworksSamplerWrapper(raw_init_sampler, tokenizer, effort=0.0, dry_run=args.dry_run)

        # ====================================================================
        # PHASE 0: Base Eval on q4_test
        # ====================================================================
        print(f"\n=== [PHASE 0] Eval Base ({args.base_model}) on q4_test (n={len(q4_rows)}) ===", flush=True)
        evaluate_q4(
            f"{args.run_tag}_Base",
            q4_rows,
            init_sampler,
            reader_sampler,
            base_out,
            forecast_max_tokens=args.forecast_max_tokens,
            reader_max_tokens=args.reader_max_tokens,
            workers=args.workers,
            seed=args.seed,
        )

        # ====================================================================
        # PHASE 1: Optional Stage-1 Calibrated rewrite.txt SFT Boost
        # ====================================================================
        active_sampler = init_sampler
        if args.sft_count > 0:
            sft_rows = train_pool[: args.sft_count]
            print(f"\n=== [PHASE 1A] Generating {len(sft_rows)} rewrite.txt SFT seeds (train only, $0) ===", flush=True)
            sft_pairs: list[list[dict[str, str]]] = []

            def _make_seed(i: int, row: dict[str, Any]) -> list[dict[str, str]] | None:
                f_msgs = build_forecast_messages(
                    domain=row["domain"],
                    decision_date=str(row.get("forecast_date") or ""),
                    background=str(row.get("background") or ""),
                    question=str(row.get("question") or ""),
                )
                _, d_seqs = init_sampler.sample_group(f_msgs, num_samples=1, temperature=0.7, max_tokens=args.forecast_max_tokens, seed=args.seed + i)
                draft = d_seqs[0]["visible"] or d_seqs[0]["raw_text"].strip()
                rw_prompt = OFFICIAL_REWRITE_TEMPLATE.format(
                    effect_question=f_msgs[0]["content"],
                    decision_date=str(row.get("forecast_date") or ""),
                    original=draft,
                    reference=str(row.get("reference_answer") or "").strip(),
                )
                _, r_seqs = init_sampler.sample_group([{"role": "user", "content": rw_prompt}], num_samples=1, temperature=0.4, max_tokens=args.forecast_max_tokens, seed=args.seed + 1000 + i)
                rewritten = r_seqs[0]["visible"] or r_seqs[0]["raw_text"].strip()
                if not rewritten or len(rewritten.split()) < 10:
                    return None
                return [f_msgs[0], {"role": "assistant", "content": rewritten}]

            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                for fut in as_completed([ex.submit(_make_seed, i, r) for i, r in enumerate(sft_rows)]):
                    pair = fut.result()
                    if pair is not None:
                        sft_pairs.append(pair)
            print(f"[PHASE 1A] Collected {len(sft_pairs)}/{len(sft_rows)} calibrated rewrite seeds.", flush=True)

            print(f"\n=== [PHASE 1B] Running Stage-1 LoRA SFT ({args.sft_epochs} ep, lr={args.sft_lr}) ===", flush=True)
            rng = random.Random(args.seed)
            for ep in range(1, args.sft_epochs + 1):
                rng.shuffle(sft_pairs)
                for b_start in range(0, len(sft_pairs), args.sft_batch_size):
                    batch = sft_pairs[b_start : b_start + args.sft_batch_size]
                    if not args.dry_run:
                        from fireworks.training.sdk import types

                        datums = []
                        for pair in batch:
                            ids, mask = render_sft_ids_and_mask(tokenizer, pair, args.max_seq_len, effort=args.effort)
                            if len(ids) < 2 or sum(mask[1:]) <= 0:
                                continue
                            datums.append(
                                types.Datum(
                                    model_input=types.ModelInput.from_ints(ids[:-1]),
                                    loss_fn_inputs={
                                        "target_tokens": types.TensorData(data=ids[1:], dtype="int64"),
                                        "weights": types.TensorData(data=mask[1:], dtype="float32"),
                                    },
                                )
                            )
                        if datums:
                            fb = tc.forward_backward(datums, "cross_entropy").result()
                            tc.optim_step(types.AdamParams(learning_rate=args.sft_lr, grad_clip_norm=1.0)).result()
                            print(f"  [SFT ep {ep}] batch={len(datums)} metrics={getattr(fb, 'metrics', {})}", flush=True)
                    else:
                        print(f"  [SFT dry-run ep {ep}] batch={len(batch)}", flush=True)

            if not args.dry_run:
                raw_sft_sampler = tc.save_weights_and_get_sampling_client(name=f"{safe_tag}-after-sft")
                active_sampler = FireworksSamplerWrapper(raw_sft_sampler, tokenizer, effort=args.effort, dry_run=False)
            print(f"\n=== [PHASE 1C] Eval after SFT Boost on q4_test (n={len(q4_rows)}) ===", flush=True)
            evaluate_q4(
                f"{args.run_tag}_SFT",
                q4_rows,
                active_sampler,
                reader_sampler,
                sft_out,
                forecast_max_tokens=args.forecast_max_tokens,
                reader_max_tokens=args.reader_max_tokens,
                workers=args.workers,
                seed=args.seed,
            )

        # ====================================================================
        # PHASE 2: Online Self-ROR RL (PPO / GRPO Advantages)
        # ====================================================================
        if args.rl_steps > 0:
            rl_pool = train_pool[args.sft_count :]
            rng = random.Random(args.seed + 7)
            rng.shuffle(rl_pool)
            print(f"\n=== [PHASE 2] Online Self-ROR RL ({args.rl_steps} steps, G={args.group_size}, loss={args.loss_fn}) ===", flush=True)
            for step in range(1, args.rl_steps + 1):
                row = rl_pool[(step - 1) % len(rl_pool)]
                t_step = time.monotonic()
                cur_lr = args.rl_lr * min(1.0, step / float(max(1, args.warmup_steps)))
                f_msgs = build_forecast_messages(
                    domain=row["domain"],
                    decision_date=str(row.get("forecast_date") or ""),
                    background=str(row.get("background") or ""),
                    question=str(row.get("question") or ""),
                )
                prompt_ids, seqs = active_sampler.sample_group(
                    f_msgs, num_samples=args.group_size, temperature=1.0, max_tokens=args.forecast_max_tokens, seed=args.seed + step * 100
                )

                def _grade_seq(idx: int, seq: dict[str, Any]) -> tuple[float, bool, float]:
                    if seq["truncated"] or not seq["visible"]:
                        return 0.0, False, 0.0
                    scored, ok = score_forecast_with_sampler(
                        row, seq["visible"], reader_sampler, seed=args.seed + step * 100 + idx, reader_max_tokens=args.reader_max_tokens
                    )
                    return scored["mean_brier_skill"], ok, scored["mean_top1"]

                with ThreadPoolExecutor(max_workers=max(1, len(seqs))) as ex:
                    graded = list(ex.map(lambda p: _grade_seq(p[0], p[1]), enumerate(seqs)))
                raw_bs = [g[0] for g in graded]
                valids = [g[1] for g in graded]
                top1s = [g[2] for g in graded]
                rewards, advs, std_r = compute_group_rewards_and_advantages(raw_bs, valids)

                did_update = False
                if any(abs(a) > 1e-6 for a in advs):
                    if not args.dry_run:
                        from fireworks.training.sdk import types

                        datums = []
                        for seq, adv in zip(seqs, advs):
                            if abs(adv) <= 1e-6 or not seq["tokens"]:
                                continue
                            full_ids = prompt_ids + seq["tokens"]
                            if len(full_ids) > args.max_seq_len:
                                keep_resp = args.max_seq_len - len(prompt_ids)
                                if keep_resp <= 1:
                                    continue
                                full_ids = full_ids[: args.max_seq_len]
                                resp_lps = seq["logprobs"][:keep_resp]
                            else:
                                resp_lps = seq["logprobs"]
                            n_pad = len(prompt_ids) - 1
                            n_resp = len(full_ids) - len(prompt_ids)
                            datums.append(
                                types.Datum(
                                    model_input=types.ModelInput.from_ints(full_ids[:-1]),
                                    loss_fn_inputs={
                                        "target_tokens": types.TensorData(data=full_ids[1:], dtype="int64"),
                                        "logprobs": types.TensorData(data=[0.0] * n_pad + list(resp_lps[:n_resp]), dtype="float32"),
                                        "advantages": types.TensorData(data=[0.0] * n_pad + [float(adv)] * n_resp, dtype="float32"),
                                    },
                                )
                            )
                        if datums:
                            tc.forward_backward(datums, args.loss_fn).result()
                            tc.optim_step(types.AdamParams(learning_rate=cur_lr, grad_clip_norm=1.0)).result()
                            raw_next = tc.save_weights_and_get_sampling_client(name=f"{safe_tag}-s{step}")
                            active_sampler = FireworksSamplerWrapper(raw_next, tokenizer, effort=args.effort, dry_run=False)
                            did_update = True
                    else:
                        did_update = True

                valid_bs = [b for b, ok in zip(raw_bs, valids) if ok]
                mean_bs = sum(valid_bs) / max(1, len(valid_bs))
                mean_t1 = sum(t for t, ok in zip(top1s, valids) if ok) / max(1, len(valid_bs))
                rec = {
                    "step": step,
                    "sample_id": row["sample_id"],
                    "domain": row["domain"],
                    "lr": round(cur_lr, 8),
                    "valid_n": sum(valids),
                    "group_size": args.group_size,
                    "mean_brier_skill": round(mean_bs, 4),
                    "mean_top1": round(mean_t1, 4),
                    "reward_std": round(std_r, 4),
                    "updated": did_update,
                    "step_sec": round(time.monotonic() - t_step, 2),
                }
                with metrics_out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[fw-rl {step:>3}/{args.rl_steps}] {row['domain']:<7} | valid={rec['valid_n']}/{args.group_size} | "
                    f"BS={mean_bs:+.4f} (std={std_r:.3f}) Top1={100*mean_t1:4.1f}% upd={did_update} ({rec['step_sec']}s)",
                    flush=True,
                )

            # ====================================================================
            # PHASE 3: Final Eval & Paired Statistical Comparisons
            # ====================================================================
            if not args.dry_run:
                raw_final = tc.save_weights_and_get_sampling_client(name=f"{safe_tag}-final")
                active_sampler = FireworksSamplerWrapper(raw_final, tokenizer, effort=args.effort, dry_run=False)
            print(f"\n=== [PHASE 3] Eval Final ({args.run_tag}) on q4_test (n={len(q4_rows)}) ===", flush=True)
            evaluate_q4(
                f"{args.run_tag}_Final",
                q4_rows,
                active_sampler,
                reader_sampler,
                final_out,
                forecast_max_tokens=args.forecast_max_tokens,
                reader_max_tokens=args.reader_max_tokens,
                workers=args.workers,
                seed=args.seed,
            )

            print("\n=== PAIRED STATISTICAL COMPARISONS ===", flush=True)
            if args.sft_count > 0 and sft_out.exists():
                compare_runs(base_out, sft_out, seed=args.seed)
                compare_runs(sft_out, final_out, seed=args.seed)
            compare_runs(base_out, final_out, seed=args.seed)
    finally:
        if tc is not None:
            try:
                tc.unload_model().result()
            except Exception as exc:
                print(f"[fw-da warn] unload_model error: {exc}", flush=True)
        if svc is not None:
            print("[fw-da] Deleting serverless training session & closing cleanly...", flush=True)
            try:
                svc.delete_training_session()
            except Exception as exc:
                print(f"[fw-da warn] delete_training_session error: {exc}", flush=True)
            try:
                svc.close()
            except Exception as exc:
                print(f"[fw-da warn] close error: {exc}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
