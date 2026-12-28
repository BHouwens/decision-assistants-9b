#!/usr/bin/env python3
"""BYR-664: Stage-1 Gentle LoRA SFT Jump-Starter for 9B Decision Assistant.

Trains a lightweight LoRA adapter (1-2 epochs, lr=2e-5) on calibrated forecasts produced by
`decision_assistant/generate_sft_seeds.py` (strictly `train` split <= 2026-06-30).
Computes 512-token chunked cross-entropy strictly over assistant tokens (user prompt masked out).

Usage:
  # $0 CPU dry-run verification:
  .venv/bin/python decision_assistant/train_sft_da.py --seed data/da_sft_seed_dryrun.jsonl --dry-run

  # Real 1x A100 LoRA SFT on Qwen/Qwen3.5-9B:
  .venv/bin/python decision_assistant/train_sft_da.py \
      --seed data/da_sft_seed_v1.jsonl --model Qwen/Qwen3.5-9B \
      --out checkpoints/da_sft_seed_9b --epochs 2 --lr 2e-5
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def load_and_verify_da_seeds(seed_path: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in seed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"No records found in {seed_path}")
    for i, r in enumerate(records):
        if r.get("split") != "train":
            raise RuntimeError(f"LEAKAGE BLOCKED at line {i+1}: split={r.get('split')!r} != 'train'")
        fdate = str(r.get("forecast_date") or "")
        if fdate > "2026-06-30":
            raise RuntimeError(f"LEAKAGE BLOCKED at line {i+1}: forecast_date={fdate} > 2026-06-30")
        msgs = r.get("messages") or []
        if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            raise ValueError(f"Invalid 2-turn chat messages at line {i+1}")
    return records


def build_single_turn_ids_and_mask(tokenizer: Any, messages: list[dict[str, str]], max_seq_len: int) -> tuple[list[int], list[int]]:
    try:
        prompt_str = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    except TypeError:
        prompt_str = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
        full_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    full_ids = tokenizer.encode(full_str, add_special_tokens=False)
    prefix_len = min(len(prompt_ids), len(full_ids))
    loss_mask = [0] * prefix_len + [1] * (len(full_ids) - prefix_len)
    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        loss_mask = loss_mask[:max_seq_len]
    return full_ids, loss_mask


def chunked_sft_loss(model: Any, ids_t: Any, mask_t: Any, chunk_size: int = 512) -> tuple[Any, int]:
    import torch
    import torch.nn.functional as F

    out = model(input_ids=ids_t, use_cache=False)
    logits = out.logits[:, :-1, :]
    targets = ids_t[:, 1:]
    t_len = logits.shape[1]

    total_nll = None
    total_toks = 0
    for start in range(0, t_len, chunk_size):
        end = min(start + chunk_size, t_len)
        m_chunk = mask_t[start:end]
        n_chunk = int((m_chunk > 0.5).sum().item())
        if n_chunk == 0:
            continue
        ce = F.cross_entropy(logits[0, start:end, :].float(), targets[0, start:end], reduction="none")
        chunk_sum = (ce * m_chunk).sum()
        total_nll = chunk_sum if total_nll is None else (total_nll + chunk_sum)
        total_toks += n_chunk

    if total_nll is None or total_toks == 0:
        return torch.tensor(0.0, device=ids_t.device, requires_grad=True), 0
    return total_nll / float(total_toks), total_toks


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-1 Gentle LoRA SFT for Decision Assistant.")
    ap.add_argument("--seed", default=str(ROOT / "data" / "da_sft_seed_v1.jsonl"))
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "da_sft_seed_9b"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--seed-rng", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    records = load_and_verify_da_seeds(Path(args.seed))
    by_dom: dict[str, int] = {}
    for r in records:
        by_dom[r["domain"]] = by_dom.get(r["domain"], 0) + 1
    print(f"[da-sft] Loaded {len(records)} verified train-only traces (ZERO q3/q4 leakage): {by_dom}", flush=True)

    if args.dry_run:
        asst_words = sum(len(r["messages"][1]["content"].split()) for r in records)
        usr_words = sum(len(r["messages"][0]["content"].split()) for r in records)
        est_steps = (len(records) * args.epochs + args.grad_accum - 1) // args.grad_accum
        print(
            f"[da-sft DRY-RUN OK] avg_prompt_words={usr_words/len(records):.1f} | "
            f"avg_forecast_words={asst_words/len(records):.1f} | est_opt_steps={est_steps}",
            flush=True,
        )
        return 0

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = None
    last_err: Exception | None = None
    for trc in (False, True):
        for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
            try:
                if cls_name == "AutoModelForCausalLM":
                    cls = AutoModelForCausalLM
                else:
                    from transformers import AutoModelForImageTextToText
                    cls = AutoModelForImageTextToText
                base = cls.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=trc)
                print(f"[da-sft] Loaded via {cls_name} (trc={trc}): {type(base).__name__}", flush=True)
                break
            except Exception as exc:
                last_err = exc
        if base is not None:
            break
    if base is None:
        raise RuntimeError(f"Failed to load {args.model}: {last_err}")

    base.config.use_cache = False
    target_modules = [t.strip() for t in args.lora_targets.split(",") if t.strip()]
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(base, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed_rng)
    device = next(model.parameters()).device

    opt_steps = 0
    for ep in range(1, args.epochs + 1):
        order = list(records)
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        ep_losses: list[float] = []
        for idx, rec in enumerate(order, 1):
            ids, mask = build_single_turn_ids_and_mask(tokenizer, rec["messages"], args.max_seq_len)
            ids_t = torch.tensor([ids], dtype=torch.long, device=device)
            mask_t = torch.tensor(mask[1:], dtype=torch.float32, device=device)
            loss, n_toks = chunked_sft_loss(model, ids_t, mask_t)
            if n_toks > 0:
                (loss / float(args.grad_accum)).backward()
                ep_losses.append(float(loss.item()))
                accum += 1
            if accum >= args.grad_accum or idx == len(order):
                if accum > 0:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_steps += 1
                    accum = 0
        mean_loss = sum(ep_losses) / max(1, len(ep_losses))
        print(f"[da-sft] Epoch {ep}/{args.epochs} | mean_ce={mean_loss:.4f} | opt_steps={opt_steps}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "da_sft_meta.json").write_text(
        json.dumps({"model": args.model, "seed": args.seed, "n_records": len(records), "epochs": args.epochs, "lr": args.lr, "opt_steps": opt_steps, "elapsed_sec": round(time.monotonic() - t0, 1)}, indent=2)
    )
    print(f"[da-sft DONE] Saved adapter to {out_dir} in {time.monotonic()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
