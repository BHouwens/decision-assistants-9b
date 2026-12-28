#!/usr/bin/env python3
"""Re-score saved Decision Assistant forecast JSONL logs with a stronger Direct Reader.

Takes existing `logs/da_9b_{Base,SFT,Base_ROR,SFT_ROR}_q4.jsonl` files (zero retraining,
zero re-forecasting!) and scores the exact same saved forecast prose against the exact
same seeded `q4_test` MCQ dimensions using a stronger, calibrated external Direct Reader
(e.g. Fireworks `accounts/fireworks/models/qwen3p8-max` or `deepseek-v4p1-flash-1214`).

Usage:
  .venv/bin/python decision_assistant/rescore_with_reader.py \
      --reader-url https://api.fireworks.ai/inference/v1 \
      --reader-model accounts/fireworks/models/deepseek-v4p1-flash-1214 \
      --tag fw_ds41 \
      --inputs logs/da_9b_Base_q4.jsonl logs/da_9b_SFT_q4.jsonl logs/da_9b_Base_ROR_q4.jsonl logs/da_9b_SFT_ROR_q4.jsonl
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision_assistant.evaluation.ror_evaluator import (
    build_dimensions,
    build_reader_messages,
    compare_runs,
    complete_forecast,
    SampleKey,
    read_records,
    resume_records,
    sample_key,
    load_samples,
    parse_and_score_reader_reply,
    strip_think_block,
    summarize_records,
)


def load_dotenv(env_path: Path = ROOT / ".env") -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def call_reader_api(
    base_url: str,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 1200,
    disable_thinking: bool = True,
) -> str:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        payload["reasoning_effort"] = "none"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "lateral-rl-rescore/1.0",
        },
        method="POST",
    )
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            return strip_think_block(content)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 400 and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=dict(req.header_items()),
                    method="POST",
                )
                continue
            last_err = RuntimeError(f"HTTP {exc.code}: {body[:300]}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise last_err from exc
        except Exception as exc:
            last_err = exc
            if attempt < 4:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(f"Reader API error: {exc}") from exc
    raise RuntimeError(f"Reader API failed: {last_err}")


def call_reader_codex(
    model: str,
    messages: list[dict[str, str]],
    *,
    reasoning_effort: str = "high",
    timeout: int = 240,
) -> str:
    """Invoke local `codex exec` (ChatGPT/Codex subscription) as a pure Direct Reader (no tools)."""
    prompt = "\n\n".join(m["content"] for m in messages)
    full_prompt = (
        "Do NOT call any tools, shell commands, or inspect any files. "
        "Read the prompt below and return ONLY the requested JSON object.\n\n"
        + prompt
    )
    last_err: Exception | None = None
    for attempt in range(4):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(prefix="codex_reader_", suffix=".txt", dir="/tmp", delete=False) as tf:
                tmp_path = Path(tf.name)
            cmd = [
                "codex",
                "exec",
                "--ephemeral",
                "--ignore-user-config",
                "--ignore-rules",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "-C",
                "/tmp",
                "-m",
                model,
                "-c",
                f'model_reasoning_effort="{reasoning_effort}"',
                "-o",
                str(tmp_path),
                "-",
            ]
            proc = subprocess.run(
                cmd,
                input=full_prompt,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            out_txt = tmp_path.read_text(encoding="utf-8", errors="replace").strip() if tmp_path.exists() else ""
            if proc.returncode == 0 and out_txt:
                return strip_think_block(out_txt)
            err_tail = (proc.stderr or proc.stdout or "")[-400:]
            last_err = RuntimeError(f"codex exit={proc.returncode}: {err_tail}")
            if attempt < 3:
                time.sleep(3.0 * (attempt + 1))
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(3.0 * (attempt + 1))
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    raise RuntimeError(f"Codex reader failed: {last_err}")


def rescore_file(
    in_path: Path,
    out_path: Path,
    row_by_id: dict[SampleKey, tuple[int, dict[str, Any]]],
    *,
    backend: str,
    reader_url: str,
    reader_model: str,
    api_key: str,
    reasoning_effort: str,
    workers: int,
    seed: int,
    max_tokens: int,
    disable_thinking: bool,
    limit: int = 0,
) -> list[dict[str, Any]]:
    orig_recs = list(read_records(in_path).values())
    if limit > 0 and limit < len(orig_recs):
        # Domain-balanced subset when --limit is passed
        by_dom: dict[str, list[dict[str, Any]]] = {}
        for r in orig_recs:
            by_dom.setdefault(r["domain"], []).append(r)
        per_dom = max(1, limit // max(1, len(by_dom)))
        orig_recs = [r for dom in sorted(by_dom) for r in by_dom[dom][:per_dom]]
    done_map = {}
    if out_path.exists():
        done_map = resume_records(out_path, orig_recs)
        print(f"[{in_path.stem}] Resuming: {len(done_map)}/{len(orig_recs)} already rescored in {out_path}", flush=True)

    todo = [r for r in orig_recs if sample_key(r) not in done_map]
    results = [done_map[sample_key(r)] for r in orig_recs if sample_key(r) in done_map]
    t0 = time.monotonic()

    def _call(r_msgs: list[dict[str, str]], temp: float) -> str:
        if backend == "codex":
            return call_reader_codex(reader_model, r_msgs, reasoning_effort=reasoning_effort)
        return call_reader_api(
            reader_url,
            reader_model,
            api_key,
            r_msgs,
            temperature=temp,
            max_tokens=max_tokens,
            disable_thinking=disable_thinking,
        )

    def _score_one(rec: dict[str, Any]) -> dict[str, Any]:
        if not complete_forecast(rec):
            return {**rec, "error": "Incomplete forecast", "forecast": "", "dimensions": [],
                    "reader_valid": False, "mean_brier_skill": None, "mean_top1": None}
        idx, row = row_by_id[sample_key(rec)]
        dims = build_dimensions(row, seed=seed + idx)
        r_msgs = build_reader_messages(
            domain=row["domain"],
            background=str(row.get("background") or ""),
            question=str(row.get("question") or ""),
            prediction=str(rec.get("forecast") or ""),
            dimensions=dims,
        )
        raw = _call(r_msgs, 0.0)
        scored, ok = parse_and_score_reader_reply(raw, dims)
        if not ok:
            raw2 = _call(r_msgs, 0.2)
            scored2, ok2 = parse_and_score_reader_reply(raw2, dims)
            if ok2:
                scored, ok = scored2, True
        out = dict(rec, split=row["split"])
        out["reader_model"] = f"{backend}:{reader_model}" if backend == "codex" else reader_model
        out["reader_reasoning_effort"] = reasoning_effort if backend == "codex" else ("none" if disable_thinking else "enabled")
        out["n_mcqs"] = len(scored["dimensions"])
        out["reader_valid"] = ok
        out["mean_brier_skill"] = scored["mean_brier_skill"]
        out["mean_uniform_chance"] = scored["mean_uniform_chance"]
        out["mean_top1"] = scored["mean_top1"]
        out["dimensions"] = scored["dimensions"]
        return out

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_score_one, r) for r in todo]
        for done_n, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            results.append(rec)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if done_n % 25 == 0 or done_n == len(todo):
                print(
                    f"  [{in_path.stem}] {len(results)}/{len(orig_recs)} rescored ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    confs = [d["top_conf"] for r in results for d in r.get("dimensions", []) if "top_conf" in d]
    gt90 = sum(1 for p in confs if p >= 0.90) / max(1, len(confs))
    print(f"  [{in_path.stem}] mean_top_conf={statistics.mean(confs) if confs else float('nan'):.3f} | pct(>=0.90)={100*gt90:.1f}%", flush=True)
    summarize_records(results, f"{in_path.stem} [Reader={reader_model.split('/')[-1]}]")
    return results


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Re-score saved Decision Assistant JSONL logs with a stronger Direct Reader.")
    ap.add_argument("--backend", choices=("api", "codex"), default="api")
    ap.add_argument("--reader-url", default="https://api.fireworks.ai/inference/v1")
    ap.add_argument("--reader-model", default="accounts/fireworks/models/deepseek-v4p1-flash-1214")
    ap.add_argument("--reasoning-effort", default="high", help="Codex reasoning effort (high/medium/low)")
    ap.add_argument("--api-key-env", default="FIREWORKS_API_KEY")
    ap.add_argument("--tag", default="strong_reader")
    ap.add_argument("--domains", default="news,reddit,science")
    ap.add_argument("--eval-samples", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0, help="Optional domain-balanced subset size (0 = all rows in input)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--allow-thinking", action="store_true")
    ap.add_argument("--inputs", nargs="+", required=True)
    args = ap.parse_args()

    api_key = ""
    if args.backend == "api":
        api_key = os.environ.get(args.api_key_env, "").strip()
        if not api_key:
            raise SystemExit(f"Missing {args.api_key_env} in env or .env!")

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    q4_rows = load_samples(domains, "q4_test", args.eval_samples, seed=args.seed)
    row_by_id = {sample_key(r): (i, r) for i, r in enumerate(q4_rows)}

    out_paths: list[Path] = []
    for raw_p in args.inputs:
        in_p = Path(raw_p)
        out_p = in_p.with_name(f"{in_p.stem}_{args.tag}.jsonl")
        rescore_file(
            in_p,
            out_p,
            row_by_id,
            backend=args.backend,
            reader_url=args.reader_url,
            reader_model=args.reader_model,
            api_key=api_key,
            reasoning_effort=args.reasoning_effort,
            workers=args.workers,
            seed=args.seed,
            max_tokens=args.max_tokens,
            disable_thinking=not args.allow_thinking,
            limit=args.limit,
        )
        out_paths.append(out_p)

    if len(out_paths) >= 2:
        print("\n=== PAIRED STATISTICAL COMPARISONS (STRONG READER) ===", flush=True)
        base_p = out_paths[0]
        for other_p in out_paths[1:]:
            compare_runs(base_p, other_p, seed=args.seed)
        if len(out_paths) >= 4:
            compare_runs(out_paths[2], out_paths[3], seed=args.seed)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
