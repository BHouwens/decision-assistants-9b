#!/usr/bin/env python3
"""BYR-664: Calibrated SFT Jump-Starter Seed Generator for 9B Decision Assistant.

Aligned with `shash42/decision-assistants/training/supervised/`:
  Their baseline ablation (`logs/comparison-to-training-baselines/scores.json`) proved:
    - Naive Reference SFT collapses calibration (0.228 -> 0.030, -0.198!)
    - Direct Haiku SFT slightly hurts calibration (0.228 -> 0.215, -0.013)
    - ONLY Reference-Aware Calibrated Rewrite (`rewrite.txt`) IMPROVES over Base (0.228 -> 0.252, +0.024)

This script supports BOTH seed-generation modes strictly on `train.parquet` (<= 2026-06-30, ZERO q3/q4 leakage):
  1. `--mode self_rewrite` (RECOMMENDED):
       Generates an unprivileged draft forecast, then rewrites it with the exact official
       `rewrite.txt` prompt (aligning probability mass toward reality while preserving
       apriori uncertainty and epistemic humility).
  2. `--mode teacher_reject`:
       Generates unprivileged forecasts from a strong teacher (e.g. Fireworks Kimi/DeepSeek),
       scores them with the frozen Direct Reader, and keeps only traces with
       `brier_skill >= --min-brier-skill`.

Usage:
  # $0 CPU dry-run verification:
  .venv/bin/python decision_assistant/generate_sft_seeds.py --dry-run --count 12 --out data/da_sft_seed_dryrun.jsonl

  # Real seed generation (self_rewrite using local vLLM or Fireworks):
  .venv/bin/python decision_assistant/generate_sft_seeds.py \
      --mode self_rewrite --count 120 \
      --draft-url http://127.0.0.1:8000 --draft-model Qwen/Qwen3.5-9B \
      --teacher-url https://api.fireworks.ai/inference/v1 --teacher-model accounts/fireworks/models/kimi-k2p5 \
      --out data/da_sft_seed_v1.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision_assistant.evaluation.ror_evaluator import (
    OpenAIChatClient,
    build_dimensions,
    build_forecast_messages,
    build_reader_messages,
    load_samples,
    parse_and_score_reader_reply,
    strip_think_block,
)

# Exact official reference-aware rewrite prompt from shash42/decision-assistants/training/supervised/rewrite.txt
OFFICIAL_REWRITE_TEMPLATE = """Effect question:
{effect_question}

Decision date: {decision_date}

Your original answer:
{original}

Reference answer:
{reference}

Revise your original answer while maintaining its calibrated style and level of abstraction, but aligning it to what makes the outcomes in the reference answer most probable. That said, keep your writing direct, natural, human-like, simple to understand, and epistemically humble, not overconfident.

- Preserve uncertainty around other plausible outcomes, especially those you considered likely in your original answer. Instead of mentioning them as generic caveats added on later, directly state their relative likelihoods as alternatives in the reference answer.
- Do not take over specific details from the reference that could not have been reasoned about apriori given the effect question. Yet, your prediction should indicate towards the outcomes of the reference answer being likely, with appropriate generalization such that it could be arrived at from reasoning about the effect question apriori.

Write this as your concise calibrated prediction to the effect question as you would on {decision_date} without the hindsight information. Return only the revised answer, without mentioning the decision date, reference, original or the revision process."""


def generate_one_seed(
    row: dict[str, Any],
    *,
    mode: str,
    draft_client: OpenAIChatClient | None,
    teacher_client: OpenAIChatClient | None,
    reader_client: OpenAIChatClient | None,
    min_brier_skill: float,
    dry_run: bool,
    seed: int,
    idx: int,
) -> dict[str, Any] | None:
    fdate = str(row.get("forecast_date") or "")
    if fdate > "2026-06-30":
        raise RuntimeError(f"DATA LEAKAGE BLOCKED: sample {row['sample_id']} has forecast_date={fdate} > 2026-06-30!")

    domain = row["domain"]
    bg = str(row.get("background") or "")
    q = str(row.get("question") or "")
    ref = str(row.get("reference_answer") or "").strip()
    public_msgs = build_forecast_messages(domain=domain, decision_date=fdate, background=bg, question=q)
    dims = build_dimensions(row, seed=seed)

    if dry_run:
        rng = random.Random(seed + idx)
        final_forecast = (
            f"Based on the available context, the primary outcome is moderately likely (~55-65%), "
            f"with a meaningful ~25-35% chance of an alternative resolution and ~10% residual tail risk."
        )
        bs = round(rng.uniform(0.32, 0.72), 4)
        reader_ok = True
    elif mode == "self_rewrite":
        assert draft_client is not None and teacher_client is not None
        draft_raw = draft_client.chat(public_msgs, temperature=0.7, max_tokens=1024, disable_thinking=True)
        draft = strip_think_block(draft_raw) or draft_raw.strip()
        rw_content = OFFICIAL_REWRITE_TEMPLATE.format(
            effect_question=public_msgs[0]["content"],
            decision_date=fdate,
            original=draft,
            reference=ref,
        )
        rw_raw = teacher_client.chat([{"role": "user", "content": rw_content}], temperature=0.4, max_tokens=1024, disable_thinking=True)
        final_forecast = strip_think_block(rw_raw) or rw_raw.strip()
        if reader_client is not None and dims:
            r_msgs = build_reader_messages(domain=domain, background=bg, question=q, prediction=final_forecast, dimensions=dims)
            r_raw = reader_client.chat(r_msgs, temperature=0.0, max_tokens=1024, disable_thinking=True)
            scored, reader_ok = parse_and_score_reader_reply(r_raw, dims)
            bs = scored["mean_brier_skill"]
        else:
            bs = 0.0
            reader_ok = True
    else:  # teacher_reject
        assert teacher_client is not None and reader_client is not None
        t_raw = teacher_client.chat(public_msgs, temperature=0.7, max_tokens=1536)
        final_forecast = strip_think_block(t_raw) or t_raw.strip()
        r_msgs = build_reader_messages(domain=domain, background=bg, question=q, prediction=final_forecast, dimensions=dims)
        r_raw = reader_client.chat(r_msgs, temperature=0.0, max_tokens=1024)
        scored, reader_ok = parse_and_score_reader_reply(r_raw, dims)
        bs = scored["mean_brier_skill"]

    if not final_forecast or len(final_forecast.split()) < 15:
        return None
    if reader_client is not None or dry_run:
        if (not reader_ok) or (bs < min_brier_skill):
            return None

    return {
        "sample_id": row["sample_id"],
        "domain": domain,
        "split": "train",
        "forecast_date": fdate,
        "mode": mode,
        "brier_skill": bs,
        "messages": [
            public_msgs[0],
            {"role": "assistant", "content": final_forecast},
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate calibrated Decision Assistants SFT seeds strictly from train.parquet.")
    ap.add_argument("--mode", default="self_rewrite", choices=["self_rewrite", "teacher_reject"])
    ap.add_argument("--domains", default="news,reddit,science")
    ap.add_argument("--count", type=int, default=120, help="Number of train scenarios to process")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-brier-skill", type=float, default=0.30, help="Minimum Reader Brier Skill filter (when reader enabled)")
    ap.add_argument("--draft-url", default="http://127.0.0.1:8000")
    ap.add_argument("--draft-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--draft-api-key", default=os.environ.get("FIREWORKS_API_KEY", "EMPTY"))
    ap.add_argument("--teacher-url", default="https://api.fireworks.ai/inference/v1")
    ap.add_argument("--teacher-model", default="accounts/fireworks/models/kimi-k2p5")
    ap.add_argument("--teacher-api-key", default=os.environ.get("FIREWORKS_API_KEY", "EMPTY"))
    ap.add_argument("--reader-url", default=None, help="Optional Reader URL to filter seeds by Brier Skill")
    ap.add_argument("--reader-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--reader-api-key", default=os.environ.get("FIREWORKS_API_KEY", "EMPTY"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="data/da_sft_seed_v1.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    rows = load_samples(domains, "train", args.count, seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    draft_client = None if args.dry_run else OpenAIChatClient(args.draft_url, args.draft_model, args.draft_api_key)
    teacher_client = None if args.dry_run else OpenAIChatClient(args.teacher_url, args.teacher_model, args.teacher_api_key)
    reader_client = None
    if not args.dry_run and (args.reader_url or args.mode == "teacher_reject"):
        r_url = args.reader_url or args.draft_url
        reader_client = OpenAIChatClient(r_url, args.reader_model, args.reader_api_key)

    t0 = time.monotonic()
    kept: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [
            ex.submit(
                generate_one_seed,
                row,
                mode=args.mode,
                draft_client=draft_client,
                teacher_client=teacher_client,
                reader_client=reader_client,
                min_brier_skill=args.min_brier_skill,
                dry_run=args.dry_run,
                seed=args.seed,
                idx=i,
            )
            for i, row in enumerate(rows)
        ]
        for done_n, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            if rec is not None:
                kept.append(rec)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            if done_n % 20 == 0 or done_n == len(rows):
                print(
                    f"[da-seed] {done_n}/{len(rows)} processed | kept={len(kept)} | elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

    by_dom: dict[str, int] = {}
    for r in kept:
        by_dom[r["domain"]] = by_dom.get(r["domain"], 0) + 1
    avg_bs = sum(r["brier_skill"] for r in kept) / max(1, len(kept))
    print(f"[da-seed DONE] Wrote {len(kept)} verified train-only seeds to {out_path} | domains={by_dom} | mean_bs={avg_bs:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
