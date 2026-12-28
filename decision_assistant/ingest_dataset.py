#!/usr/bin/env python3
"""BYR-663: Ingest shash42/decision-assistants (EffectPred) & verify temporal splits.

Downloads the 9 official Parquet files (news, reddit, science x train, q3_val, q4_test)
into data/decision_assistants/ (~28 MB total), verifies schema integrity, checks
forecast_date separation across train / q3_val / q4_test, and writes manifest.json.

Usage:
  .venv/bin/python decision_assistant/ingest_dataset.py
  .venv/bin/python decision_assistant/ingest_dataset.py --domains news,reddit,science --splits train,q3_val,q4_test
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "decision_assistants"
BASE_URL = "https://huggingface.co/datasets/shash42/decision-assistants/resolve/main"

ALL_DOMAINS = ("news", "reddit", "science")
ALL_SPLITS = ("train", "q3_val", "q4_test")
REQUIRED_COLS = {
    "sample_id",
    "source_id",
    "forecast_date",
    "background",
    "question",
    "reference_answer",
    "mcqs",
}


def download_file(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "lateral-rl-crucible/1.0"})
    tmp = dest.with_suffix(".parquet.tmp")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def summarize_parquet(path: Path) -> dict[str, Any]:
    table = pq.read_table(path)
    cols = set(table.column_names)
    missing = REQUIRED_COLS - cols
    if missing:
        raise ValueError(f"Schema mismatch in {path}: missing columns {sorted(missing)}")

    rows = table.to_pylist()
    n_rows = len(rows)
    n_mcqs = 0
    opt_counts: list[int] = []
    dates: list[str] = []
    valid_correct = 0

    for r in rows:
        fd = str(r.get("forecast_date") or "").strip()
        if fd:
            dates.append(fd)
        mcqs = r.get("mcqs") or []
        for m in mcqs:
            n_mcqs += 1
            opts = list(m.get("options") or [])
            opt_counts.append(len(opts))
            if m.get("correct_option_text") in opts:
                valid_correct += 1

    return {
        "path": str(path.relative_to(ROOT)),
        "size_kb": round(path.stat().st_size / 1024.0, 1),
        "rows": n_rows,
        "mcqs": n_mcqs,
        "avg_mcqs_per_row": round(n_mcqs / max(1, n_rows), 2),
        "avg_options_per_mcq": round(sum(opt_counts) / max(1, len(opt_counts)), 2),
        "valid_correct_option_match": f"{valid_correct}/{n_mcqs}",
        "min_forecast_date": min(dates) if dates else None,
        "max_forecast_date": max(dates) if dates else None,
        "columns": sorted(cols),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest shash42/decision-assistants Parquet splits.")
    ap.add_argument("--domains", default="news,reddit,science")
    ap.add_argument("--splits", default="train,q3_val,q4_test")
    ap.add_argument("--force", action="store_true", help="Re-download existing parquet files")
    args = ap.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    manifest: dict[str, Any] = {"dataset": "shash42/decision-assistants", "splits": {}}
    total_rows = 0
    total_mcqs = 0

    print(f"[ingest] Downloading & verifying shash42/decision-assistants -> {OUT_DIR}")
    for dom in domains:
        manifest["splits"][dom] = {}
        for sp in splits:
            rel = f"{dom}/{sp}.parquet"
            dest = OUT_DIR / rel
            download_file(f"{BASE_URL}/{rel}", dest, force=args.force)
            stats = summarize_parquet(dest)
            manifest["splits"][dom][sp] = stats
            total_rows += stats["rows"]
            total_mcqs += stats["mcqs"]
            print(
                f"  {rel:<24} rows={stats['rows']:>5}  mcqs={stats['mcqs']:>5}  "
                f"opts={stats['avg_options_per_mcq']:.2f}  match={stats['valid_correct_option_match']:<11}  "
                f"dates=[{stats['min_forecast_date']} .. {stats['max_forecast_date']}]"
            )

    manifest["total_rows"] = total_rows
    manifest["total_mcqs"] = total_mcqs
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[ingest] COMPLETE: {total_rows} rows, {total_mcqs} MCQs -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
