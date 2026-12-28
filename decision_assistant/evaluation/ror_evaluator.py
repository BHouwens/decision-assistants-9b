#!/usr/bin/env python3
"""BYR-663: Official-Aligned Reader Outcome Rewards (ROR) & Brier Skill Evaluator.

Aligned 1-to-1 with `shash42/decision-assistants` (`evaluation/forecast.py`,
`evaluation/probabilities.py`, `evaluation/metrics.py`):
  - Exact official Forecaster prompt (`Today is {decision_date}. Do not question the premise...`)
  - Exact official Direct Reader prompt (`claim_probabilities_direct_v6`), scoring ALL claims
    (C1..Cm) of a scenario in a single Reader call with deterministic option permutations
  - Exact official Brier Skill metric (`2 * p_truth - sum(p_i^2)` in [-1, 1], uniform = 1/K),
    plus `spread_brier_skill`, `rescaled` over-sum repair, tie-aware `top_1_credit`, and ECE
  - Directly comparable against `vendor/decision-assistants/logs/main-results/benchmark.csv`
    (e.g. Qwen4 35B Base = 0.228 -> Ours = 0.360, Opus 5.5 = 0.365, Astra 6.3 = 0.421)

Usage:
  # $0 CPU dry-run smoke test on real local parquet data:
  .venv/bin/python decision_assistant/ror_evaluator.py --dry-run --split q4_test --max-samples 20 --out logs/da_dryrun.jsonl

  # Real 9B Base baseline on local/remote vLLM server:
  .venv/bin/python decision_assistant/ror_evaluator.py \
      --label Qwen35_9B_Base \
      --forecaster-url http://127.0.0.1:8000 --forecaster-model Qwen/Qwen3.5-9B \
      --reader-url http://127.0.0.1:8000 --reader-model Qwen/Qwen3.5-9B \
      --domains news,reddit,science --split q4_test --max-samples 150 \
      --out logs/da_9b_Base_q4.jsonl

  # Paired statistical comparison of two runs (bootstrap 95% CI + exact permutation p-value):
  .venv/bin/python decision_assistant/ror_evaluator.py --compare logs/da_9b_Base_q4.jsonl logs/da_9b_ROR_q4.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "decision_assistants"

# ---------------------------------------------------------------------------
# Exact official prompts from shash42/decision-assistants
# ---------------------------------------------------------------------------
CALIBRATED_LINE = "Do not question the premise, provide a calibrated prediction."

DIRECT_READER_INSTRUCTIONS = """Instructions:
1. Represent the beliefs expressed in the prediction. Do NOT make your own prediction, or judge whether the analyst is correct.
2. Use what the prediction states or directly implies, including its qualifications and uncertainty. For prose, interpret the confidence expressed in the wording and use that to assign probabilities as a human collaborator would interpret them.
3. If the prediction neither addresses a downstream question nor directly implies an answer, split the full probability mass equally across its listed options. With K options, assign 1/K to each, including any "none of the above," "nothing happens," or similar option.
4. For each downstream question, distribute all probability across the listed options. Their probabilities must sum to 1.
5. Return every downstream question and every listed option exactly once. Use each question's ID (C1, C2, ...) as its "claim" value. Use finite numbers between 0 and 1. You will be graded on a proper scoring rule (Brier skill score).

Return strict JSON only, with one entry per downstream question in order. Replace each <number> with a probability:
{schema}
"""

_DIRECT_READER_SETTINGS = {
    "science": "about the outcome of a scientific experiment, and a prediction made about the outcome",
    "news": "about the effects of an action or decision reported in the news, and a prediction made about those effects",
    "reddit": "a person asked about a decision they faced, described in their Reddit post, and a prediction made about what followed",
}


def build_forecast_messages(*, domain: str, decision_date: str, background: str, question: str) -> list[dict[str, str]]:
    """Exact official forecast prompt (`evaluation/forecast.py`)."""
    heading = "Background:" if domain == "science" else f"Situation as of {decision_date}:"
    prompt = (
        f"\nToday is {decision_date}.\n{CALIBRATED_LINE}\n{heading}\n"
        f"{background.strip()}\n\nQuestion:\n{question.strip()}"
    )
    return [{"role": "user", "content": prompt}]


def dimension_id(index: int) -> str:
    return f"C{index + 1}"


def level_letter(index: int) -> str:
    return "abcdefghij"[index]


CATCH_ALL = "None of the above"


def build_dimensions(row: dict[str, Any], seed: int = 42, shuffle: bool = False) -> list[dict[str, Any]]:
    """Convert a parquet row's `mcqs` list into official `dimensions` (`evaluation/cases.py`).

    Matches official `case_from_parquet` (default `shuffle=False` preserves the dataset's
    frozen option order with `CATCH_ALL` pinned last; when `shuffle=True`, pins `CATCH_ALL` last).
    """
    sample_id = str(row.get("sample_id", ""))
    dims: list[dict[str, Any]] = []
    for idx, mcq in enumerate(row.get("mcqs") or []):
        opts = [str(o) for o in (mcq.get("options") or [])]
        truth = str(mcq.get("correct_option_text", ""))
        if not opts or truth not in opts:
            continue
        if shuffle:
            named = [o for o in opts if o != CATCH_ALL]
            catch = [o for o in opts if o == CATCH_ALL]
            rng = random.Random(f"{seed}:{sample_id}:{idx}")
            rng.shuffle(named)
            ordered = named + catch
        else:
            ordered = list(opts)
        dims.append({
            "mcq_id": str(mcq.get("mcq_id", f"{sample_id}:{idx}")),
            "claim": str(mcq.get("question", "")).strip(),
            "levels": ordered,
            "truth": truth,
        })
    return dims


def build_reader_messages(
    *, domain: str, background: str, question: str, prediction: str, dimensions: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Exact official direct reader prompt (`evaluation/direct_mapping.py` + `probabilities.py`, v6).

    Crucial official parity (`direct_mapping.py` lines 29-30):
      - For `science`: `background` is placed in `Background:\n{background}\n\n`.
      - For `news` & `reddit`: `background` is prepended directly onto `Original effect question`.
    """
    claims = "\n".join(
        f"{dimension_id(idx)}. {dim['claim']}\n"
        + "\n".join(f"    {level_letter(i)}) {lvl}" for i, lvl in enumerate(dim["levels"]))
        for idx, dim in enumerate(dimensions)
    )
    entries = []
    for idx, dim in enumerate(dimensions):
        opts = ", ".join(f'"{level_letter(i)}": <number>' for i in range(len(dim["levels"])))
        entries.append(f'{{"claim": "{dimension_id(idx)}", "probabilities": {{{opts}}}}}')
    schema = '{"claims": [' + ", ".join(entries) + "]}"
    if domain == "science":
        bg_block = f"Background:\n{background.strip()}\n\n"
        eff_question = question.strip()
    else:
        bg_block = ""
        eff_question = f"{background.strip()}\n\n{question.strip()}" if background.strip() else question.strip()
    setting = _DIRECT_READER_SETTINGS.get(domain, _DIRECT_READER_SETTINGS["news"])
    content = (
        f"I will provide you with a question {setting}. Based only on the given prediction, "
        f"assign probabilities to the options of each downstream multiple-choice question below.\n\n"
        f"{bg_block}Original effect question:\n{eff_question}\n\n"
        f"Prediction:\n{prediction.strip()}\n\n"
        f"Downstream questions:\n{claims}\n\n"
        + DIRECT_READER_INSTRUCTIONS.format(schema=schema)
    )
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------------------
# Exact official metrics & JSON parsing from shash42/decision-assistants
# ---------------------------------------------------------------------------
def brier_skill(probabilities: dict[str, float], correct: str) -> float:
    """Official Decision Assistants Brier Skill = 1 - multiclass_brier = 2*p_true - sum(p_i^2) in [-1, 1]."""
    return 2.0 * probabilities[correct] - sum(v * v for v in probabilities.values())


def top_1_credit(probabilities: dict[str, float], correct: str) -> float:
    """Tie-aware top-1 accuracy credit (`evaluation/metrics.py`)."""
    best = max(probabilities.values())
    return (1.0 / sum(1 for p in probabilities.values() if p == best)) if probabilities[correct] == best else 0.0


def parse_final_json_object(raw_text: str, expected_key: str = "claims") -> dict[str, Any]:
    decoder = json.JSONDecoder()
    payloads: list[dict[str, Any]] = []
    for match in re.finditer(r"\{", raw_text):
        try:
            payload, _ = decoder.raw_decode(raw_text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and expected_key in payload:
            payloads.append(payload)
    if not payloads:
        raise ValueError(f"Expected a JSON object containing '{expected_key}'.")
    return payloads[-1]


def parse_and_score_reader_reply(
    raw_text: str, dimensions: list[dict[str, Any]], *, spread_unassigned: bool = True
) -> tuple[dict[str, Any], bool]:
    """Parse reader JSON (official >1 rescaling; optional <1 uniform spreading) and score all claims."""
    if not dimensions:
        return {"dimensions": [], "mean_brier_skill": None, "mean_uniform_chance": None, "mean_top1": None}, False
    try:
        obj = parse_final_json_object(raw_text, "claims")
        entries = obj.get("claims")
        if not isinstance(entries, list) or len(entries) != len(dimensions):
            raise ValueError("Claim count mismatch.")
        by_id: dict[str, Any] = {}
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("claim"), str):
                raise ValueError("Invalid claim entry.")
            by_id[entry["claim"]] = entry.get("probabilities")

        scored_dims: list[dict[str, Any]] = []
        for idx, dim in enumerate(dimensions):
            cid = dimension_id(idx)
            values = by_id.get(cid)
            letters = [level_letter(i) for i in range(len(dim["levels"]))]
            if not isinstance(values, dict) or set(values) != set(letters):
                raise ValueError(f"Missing/extra letters for {cid}")
            nums = [float(values[l]) for l in letters]
            if any(not math.isfinite(p) or p < 0.0 for p in nums):
                raise ValueError(f"Invalid probability value in {cid}")
            tot = math.fsum(nums)
            # Official rescaling if > 1; uniform mass spreading if < 1 (eval=True, RL train=False)
            if tot > 1.0:
                nums = [p / tot for p in nums]
            elif spread_unassigned and tot < 1.0:
                rem = (1.0 - tot) / len(nums)
                nums = [p + rem for p in nums]
            marginal = {lvl: p for lvl, p in zip(dim["levels"], nums, strict=True)}
            bs = brier_skill(marginal, dim["truth"])
            t1 = top_1_credit(marginal, dim["truth"])
            p_max = max(marginal.values())
            scored_dims.append({
                "mcq_id": dim["mcq_id"],
                "n_options": len(dim["levels"]),
                "p_truth": marginal[dim["truth"]],
                "brier_skill": bs,
                "uniform_chance": 1.0 / len(dim["levels"]),
                "top1": t1,
                "top_conf": p_max,
            })
        return {
            "dimensions": scored_dims,
            "mean_brier_skill": sum(d["brier_skill"] for d in scored_dims) / len(scored_dims),
            "mean_uniform_chance": sum(d["uniform_chance"] for d in scored_dims) / len(scored_dims),
            "mean_top1": sum(d["top1"] for d in scored_dims) / len(scored_dims),
        }, True
    except Exception:
        # Malformed reader reply -> uniform fallback flagged valid=False
        scored_dims = []
        for dim in dimensions:
            n = len(dim["levels"])
            marginal = {lvl: 1.0 / n for lvl in dim["levels"]}
            scored_dims.append({
                "mcq_id": dim["mcq_id"],
                "n_options": n,
                "p_truth": 1.0 / n,
                "brier_skill": 1.0 / n,
                "uniform_chance": 1.0 / n,
                "top1": 1.0 / n,
                "top_conf": 1.0 / n,
            })
        return {
            "dimensions": scored_dims,
            "mean_brier_skill": sum(d["brier_skill"] for d in scored_dims) / len(scored_dims),
            "mean_uniform_chance": sum(d["uniform_chance"] for d in scored_dims) / len(scored_dims),
            "mean_top1": sum(d["top1"] for d in scored_dims) / len(scored_dims),
        }, False


def strip_think_block(text: str) -> str:
    """Keep only the visible final forecast after </think> if present (matches paper)."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1].strip()
    return text.strip()


def compute_ece(pairs: list[tuple[float, float]], n_bins: int = 10) -> float:
    if not pairs:
        return 0.0
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for conf, acc in pairs:
        idx = min(n_bins - 1, max(0, int(conf * n_bins)))
        bins[idx].append((conf, acc))
    n = len(pairs)
    ece = 0.0
    for b in bins:
        if not b:
            continue
        avg_c = sum(c for c, _ in b) / len(b)
        avg_a = sum(a for _, a in b) / len(b)
        ece += (len(b) / n) * abs(avg_c - avg_a)
    return ece


def load_dotenv(env_path: Path = ROOT / ".env") -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP client (vLLM or Fireworks / OpenRouter)
# ---------------------------------------------------------------------------
class OpenAIChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout: int = 1200,
        max_concurrency: int = 12,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._is_fireworks = "fireworks.ai" in self.base_url.lower()
        self._is_gemini = "generativelanguage.googleapis.com" in self.base_url.lower()
        self._sem = threading.Semaphore(max(1, max_concurrency)) if (self._is_gemini or self._is_fireworks) else None

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1536,
        disable_thinking: bool = False,
        enable_thinking: bool | None = None,
        top_p: float = 0.95,
        require_stop: bool = False,
    ) -> str:
        if self.base_url.endswith(("/v1", "/openai")):
            url = f"{self.base_url}/chat/completions"
        else:
            url = f"{self.base_url}/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if temperature > 0.0:
            payload["top_p"] = top_p
        want_disable = disable_thinking or (enable_thinking is False)
        want_enable = (enable_thinking is True) and not disable_thinking
        if self._is_fireworks:
            if want_disable:
                payload["reasoning_effort"] = "none"
        elif self._is_gemini:
            if want_disable:
                # Gemini 3.x Flash rejects "none"/"minimal" with HTTP 400; "low" is the fastest supported level.
                payload["reasoning_effort"] = "low"
            elif want_enable:
                payload["reasoning_effort"] = "medium"
        else:
            if want_disable:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            elif want_enable:
                payload["chat_template_kwargs"] = {"enable_thinking": True}
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "lateral-rl-da/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_err: Exception | None = None
        for attempt in range(7):
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            try:
                if self._sem is not None:
                    with self._sem:
                        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                            data = json.loads(resp.read().decode("utf-8"))
                else:
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                if require_stop and choice.get("finish_reason") not in ("stop", "end_turn"):
                    raise ValueError(f"Incomplete reply: {choice.get('finish_reason')}")
                msg = choice["message"]
                content = str(msg.get("content") or "")
                rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                if rc and "</think>" not in content:
                    return f"<think>\n{rc}\n</think>\n\n{content}"
                return content
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code == 400 and "reasoning_effort" in payload:
                    payload.pop("reasoning_effort", None)
                    continue
                if exc.code == 400 and "chat_template_kwargs" in payload:
                    payload.pop("chat_template_kwargs", None)
                    continue
                last_err = RuntimeError(f"HTTP {exc.code}: {body[:300]}")
                wait = min(45.0, (2.5 ** attempt) + random.uniform(0.5, 2.0)) if exc.code == 429 else 2.0 * (attempt + 1)
                time.sleep(wait)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Chat request to {url} failed after 7 attempts: {last_err}")


SampleKey = tuple[str, str, str]


def sample_key(row: dict[str, Any]) -> SampleKey:
    split = row.get("split")
    if not split:
        # Older forecasts saved the date but omitted the dataset split.
        date = str(row.get("forecast_date") or "")[:10]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            raise ValueError(f"Missing split and forecast date for {row['sample_id']}")
        split = "train" if date < "2026-07-01" else "q3_val" if date < "2026-10-01" else "q4_test"
    return split, row["domain"], row["sample_id"]


def read_records(path: Path) -> dict[SampleKey, dict[str, Any]]:
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            key = sample_key(rec)
            if key in records:
                raise ValueError(f"Duplicate scenario {key} in {path}")
            records[key] = rec
    return records


def resume_records(path: Path, rows: list[dict[str, Any]]) -> dict[SampleKey, dict[str, Any]]:
    records = read_records(path)
    extra = records.keys() - {sample_key(r) for r in rows}
    if extra:
        raise ValueError(f"{path} contains {len(extra)} scenarios outside this selection. Use a separate output file.")
    return records


def load_samples(domains: list[str], split: str, max_samples: int, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic seeded hash sampling per domain (matches `teacher_prompt.sample_cases`)."""
    per_domain = max_samples // len(domains) if max_samples > 0 else 0
    rem = max_samples % len(domains) if max_samples > 0 else 0
    out: list[dict[str, Any]] = []
    seen = set()
    for i, dom in enumerate(domains):
        p = DATA_DIR / dom / f"{split}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run decision_assistant/ingest_dataset.py first.")
        rows = pq.read_table(p).to_pylist()
        rows.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['sample_id']}".encode()).digest())
        take = per_domain + (i < rem) if max_samples > 0 else len(rows)
        selected = 0
        for r in rows:
            if selected >= take:
                break
            r.update(domain=dom, split=split)
            key = sample_key(r)
            if key in seen:
                raise ValueError(f"Duplicate scenario {key} in dataset")
            seen.add(key)
            if not build_dimensions(r):
                print(f"Skipping {key}: no scorable questions")
                continue
            out.append(r)
            selected += 1
    if not out:
        raise ValueError(f"No scorable scenarios in {split} for {domains}")
    return out


def complete_forecast(record: dict[str, Any]) -> bool:
    return bool(record.get("forecast", "").strip() and record.get("think_closed", True)
                and not record.get("error") and "<think>" not in record["forecast"])


def scored_forecast(record: dict[str, Any]) -> bool:
    return complete_forecast(record) and bool(record.get("reader_valid", True)) and record.get("mean_brier_skill") is not None


def eval_one_row(
    row: dict[str, Any],
    *,
    forecaster: OpenAIChatClient | None,
    reader: OpenAIChatClient | None,
    dry_run: bool,
    forecast_temp: float,
    forecast_max_tokens: int,
    science_max_tokens: int,
    reader_max_tokens: int,
    reader_thinking: bool,
    forecast_only: bool,
    enable_thinking: bool,
    seed: int,
    rng_seed: int,
    retry_max_tokens: int = 0,
    forecast_top_p: float = 0.95,
    paper_url: str | None = None,
    saved_forecast: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if saved_forecast and paper_url:
        from decision_assistant.evaluation.paper_reader import score_evaluation
        return score_evaluation(paper_url, row, saved_forecast)
    dims = build_dimensions(row, seed=seed)
    domain = row["domain"]
    bg = str(row.get("background") or "")
    q = str(row.get("question") or "")
    fdate = str(row.get("forecast_date") or "")
    f_max_tok = science_max_tokens if (domain == "science" and science_max_tokens > 0) else forecast_max_tokens
    think_words = 0
    think_closed = True

    if dry_run:
        rng = random.Random(rng_seed)
        forecast_raw = (
            f"<think>Analyzing {domain} base rates.</think>\n\n[dry-run forecast for {row['sample_id']}] Likely primary outcome with calibrated uncertainty."
            if enable_thinking
            else f"[dry-run forecast for {row['sample_id']}] Likely primary outcome with calibrated uncertainty."
        )
        think_closed = ("</think>" in forecast_raw) if enable_thinking else True
        think_words = len(forecast_raw.split("</think>")[0].split()) if "</think>" in forecast_raw else 0
        forecast = strip_think_block(forecast_raw)
        mock_claims = []
        for idx, dim in enumerate(dims):
            n = len(dim["levels"])
            weights = [rng.uniform(0.1, 1.0) for _ in range(n)]
            t_idx = dim["levels"].index(dim["truth"])
            weights[t_idx] += rng.uniform(0.2, 1.2)
            s = sum(weights)
            probs_map = {level_letter(i): round(w / s, 4) for i, w in enumerate(weights)}
            mock_claims.append({"claim": dimension_id(idx), "probabilities": probs_map})
        reader_raw = json.dumps({"claims": mock_claims})
    else:
        assert forecaster is not None
        f_msgs = build_forecast_messages(domain=domain, decision_date=fdate, background=bg, question=q)
        failures = []
        for attempt in range(3):
            cap = max(f_max_tok, retry_max_tokens) if attempt else f_max_tok
            try:
                forecast_raw = forecaster.chat(
                    f_msgs, temperature=forecast_temp, max_tokens=cap, top_p=forecast_top_p,
                    disable_thinking=not enable_thinking, enable_thinking=enable_thinking, require_stop=True,
                )
                think_closed = "</think>" in forecast_raw
                forecast = strip_think_block(forecast_raw)
                if (enable_thinking and not think_closed) or "<think>" in forecast or not forecast:
                    raise ValueError("Missing complete visible forecast")
                break
            except ValueError as exc:
                failures.append(str(exc))
        else:
            return {"sample_id": row["sample_id"], "split": row["split"], "domain": domain,
                    "forecast_date": fdate, "forecast": "", "think_closed": False,
                    "enable_thinking": enable_thinking, "error": failures[-1], "forecast_failures": failures}
        if think_closed:
            think_words = len(forecast_raw.rsplit("</think>", 1)[0].replace("<think>", "").split())
        think_closed = True

    record = {
        "sample_id": row["sample_id"], "split": row["split"], "domain": domain,
        "forecast_date": fdate, "forecast": forecast, "forecast_words": len(forecast.split()),
        "think_words": think_words, "think_closed": think_closed, "enable_thinking": enable_thinking,
        "forecast_failures": [] if dry_run else failures, "forecast_cap": f_max_tok if dry_run else cap,
        "n_mcqs": len(dims),
    }
    if forecast_only:
        return record
    if paper_url and not dry_run:
        from decision_assistant.evaluation.paper_reader import score_evaluation
        return score_evaluation(paper_url, row, record)
    if not dry_run:
        assert reader is not None
        r_msgs = build_reader_messages(domain=domain, background=bg, question=q, prediction=forecast, dimensions=dims)
        reader_raw = reader.chat(
            r_msgs,
            temperature=0.0,
            max_tokens=reader_max_tokens,
            disable_thinking=not reader_thinking,
            enable_thinking=reader_thinking,
        )

    scored, reader_ok = parse_and_score_reader_reply(reader_raw, dims)
    return {
        **record,
        "reader_valid": reader_ok,
        "mean_brier_skill": scored["mean_brier_skill"],
        "mean_uniform_chance": scored["mean_uniform_chance"],
        "mean_top1": scored["mean_top1"],
        "dimensions": scored["dimensions"],
    }


def summarize_records(records: list[dict[str, Any]], label: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"DECISION ASSISTANTS ROR SUMMARY: {label} (n={len(records)} forecasts)")
    print(f"Metric: Official shash42 Brier Skill = 2*p_truth - sum(p_i^2) in [-1, 1]")
    print(f"{'=' * 74}")
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_dom.setdefault(r["domain"], []).append(r)

    for dom, recs in list(by_dom.items()) + [("OVERALL", records)]:
        completed = sum(map(complete_forecast, recs))
        first = sum(complete_forecast(r) and not r.get("forecast_failures") for r in recs)
        print(f"  {dom} completed={completed}/{len(recs)} ({completed/len(recs):.1%}) first_attempt={first}")
        bad_r = sum(complete_forecast(r) and r.get("reader_valid") is False for r in recs)
        recs = list(filter(scored_forecast, recs))
        if not recs:
            continue
        bs_vals = [r["mean_brier_skill"] for r in recs]
        unif_vals = [r["mean_uniform_chance"] for r in recs]
        t1_vals = [r["mean_top1"] for r in recs]
        ece_pairs = [(d["top_conf"], d["top1"]) for r in recs for d in r.get("dimensions", [])]
        mean_bs = sum(bs_vals) / max(1, len(bs_vals))
        se_bs = math.sqrt(sum((x - mean_bs) ** 2 for x in bs_vals) / max(1, len(bs_vals) * (len(bs_vals) - 1))) if len(bs_vals) > 1 else 0.0
        mean_u = sum(unif_vals) / max(1, len(unif_vals))
        mean_t1 = sum(t1_vals) / max(1, len(t1_vals))
        ece = compute_ece(ece_pairs)
        print(
            f"  {dom:<8} (n={len(recs):>4}) | BrierSkill={mean_bs:+.4f} +/-{se_bs:.4f} (unif={mean_u:.3f}) | "
            f"Top1={100*mean_t1:5.1f}% | ECE={ece:.4f} | bad_reader={bad_r}"
        )


def compare_runs(path_a: Path, path_b: Path, n_perm: int = 10000, seed: int = 42) -> None:
    recs_a = read_records(path_a)
    recs_b = read_records(path_b)
    for path, records in ((path_a, recs_a), (path_b, recs_b)):
        print(f"{path.name}: completed={sum(map(complete_forecast, records.values()))}/{len(records)} "
              f"scored={sum(map(scored_forecast, records.values()))}")
    common = sorted(k for k in recs_a.keys() & recs_b.keys()
                    if scored_forecast(recs_a[k]) and scored_forecast(recs_b[k]))
    if not common:
        raise SystemExit("No paired complete scores between the two eval JSONL files!")

    diffs_bs = [recs_b[k]["mean_brier_skill"] - recs_a[k]["mean_brier_skill"] for k in common]
    diffs_t1 = [recs_b[k]["mean_top1"] - recs_a[k]["mean_top1"] for k in common]
    mean_a = sum(recs_a[k]["mean_brier_skill"] for k in common) / len(common)
    mean_b = sum(recs_b[k]["mean_brier_skill"] for k in common) / len(common)
    obs_diff = sum(diffs_bs) / len(diffs_bs)

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs_bs) / len(diffs_bs)
        if abs(s) >= abs(obs_diff) - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_perm + 1)

    boot = sorted(
        sum(diffs_bs[rng.randrange(len(diffs_bs))] for _ in range(len(diffs_bs))) / len(diffs_bs)
        for _ in range(2000)
    )
    ci_lo, ci_hi = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]
    t1_a = 100.0 * sum(recs_a[k]["mean_top1"] for k in common) / len(common)
    t1_b = 100.0 * sum(recs_b[k]["mean_top1"] for k in common) / len(common)
    t1_delta = 100.0 * sum(diffs_t1) / len(diffs_t1)

    print(f"\n{'=' * 74}")
    print(f"PAIRED COMPARISON (n={len(common)} matched scenarios)")
    print(f"  Arm A: {path_a.name:<34} BrierSkill={mean_a:+.4f} | Top1={t1_a:5.1f}%")
    print(f"  Arm B: {path_b.name:<34} BrierSkill={mean_b:+.4f} | Top1={t1_b:5.1f}%")
    print(f"  Delta (B - A): {obs_diff:+.4f}  95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]  paired perm p={p_val:.4f}  | Top1 {t1_delta:+.1f}pp")
    print(f"{'=' * 74}")


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Official-aligned Decision Assistants ROR Evaluator.")
    ap.add_argument("--label", default="model")
    ap.add_argument("--domains", default="news,reddit,science")
    ap.add_argument("--split", default="q4_test", choices=["train", "q3_val", "q4_test"])
    ap.add_argument("--max-samples", type=int, default=150, help="Total samples across domains (0 = full split)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--forecaster-url", default="http://127.0.0.1:8000")
    ap.add_argument("--forecaster-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--forecaster-adapter", default=None, help="Optional LoRA adapter dir to hot-load on vLLM forecaster")
    ap.add_argument("--forecaster-api-key", default=os.environ.get("FIREWORKS_API_KEY", "EMPTY"))
    ap.add_argument("--reader-url", default="http://127.0.0.1:8000")
    ap.add_argument("--reader-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--reader-api-key", default=os.environ.get("FIREWORKS_API_KEY", "EMPTY"))
    ap.add_argument("--paper-url", help="Reference evaluation service launched by the paper runner")
    ap.add_argument("--forecast-top-p", type=float, default=0.95)
    ap.add_argument("--retry-max-tokens", type=int, default=0)
    ap.add_argument("--forecast-temp", type=float, default=0.0)
    ap.add_argument("--forecast-max-tokens", type=int, default=2048)
    ap.add_argument("--science-max-tokens", type=int, default=0, help="Optional larger max_tokens for science domain (0 = same as --forecast-max-tokens)")
    ap.add_argument("--enable-thinking", action="store_true", help="Enable model <think> reasoning before visible forecast")
    ap.add_argument("--reader-max-tokens", type=int, default=1024)
    ap.add_argument("--reader-thinking", action="store_true", help="Allow Reader model to think")
    ap.add_argument("--forecast-only", action="store_true", help="Only generate/save forecasts (score later via rescore_with_reader.py)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="logs/da_eval.jsonl")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--compare", nargs=2, metavar=("ARM_A_JSONL", "ARM_B_JSONL"))
    args = ap.parse_args()

    if args.compare:
        compare_runs(Path(args.compare[0]), Path(args.compare[1]), seed=args.seed)
        return 0

    if args.paper_url:
        import sys
        sys.path.insert(0, str(ROOT))
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    rows = load_samples(domains, args.split, args.max_samples, seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_map = {}
    retry_reader = {}
    pending_path = out_path.with_suffix(".pending_reader.jsonl")
    if args.resume and (out_path.exists() or pending_path.exists()):
        if out_path.exists():
            done_map = resume_records(out_path, rows)
            if any(r.get("enable_thinking") != args.enable_thinking for r in done_map.values()):
                raise ValueError("Thinking setting changed. Use a new output file.")
            if args.paper_url and any(r.get("paper_run") != args.label for r in done_map.values()):
                raise ValueError("Different evaluation protocol or checkpoint. Use a new output file.")
        kept = {k: r for k, r in done_map.items()
                if (complete_forecast(r) if args.forecast_only else scored_forecast(r))}
        if args.paper_url:
            # A failed forecast already used its three attempts. Resuming must not
            # give an earlier arm extra chances to finish.
            kept.update((k, r) for k, r in done_map.items() if r.get("error"))
            if pending_path.exists():
                for k, r in resume_records(pending_path, rows).items():
                    if k not in kept and complete_forecast(r):
                        retry_reader[k] = r
            for k, r in done_map.items():
                if k not in kept and complete_forecast(r) and r.get("reader_error"):
                    retry_reader[k] = r
            if retry_reader:
                ptmp = pending_path.with_suffix(".pending_reader.tmp")
                ptmp.write_text("".join(json.dumps(r) + "\n" for r in retry_reader.values()), encoding="utf-8")
                ptmp.replace(pending_path)
        if out_path.exists() and len(kept) != len(done_map):
            tmp = out_path.with_suffix(".resume.tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in kept.values()), encoding="utf-8")
            tmp.replace(out_path)
            done_map = kept
        print(f"[{args.label}] Resuming: {len(done_map)}/{len(rows)} already done in {out_path} ({len(retry_reader)} saved forecasts queued for reader retry)", flush=True)
    else:
        if out_path.exists():
            out_path.unlink()
        if pending_path.exists():
            pending_path.unlink()

    todo = [(i, r) for i, r in enumerate(rows) if sample_key(r) not in done_map]
    forecaster_model = args.forecaster_model
    loaded_lora_name: str | None = None
    loaded_vllm_base: str | None = None
    if not args.dry_run and args.forecaster_adapter:
        adapter_path = str(Path(args.forecaster_adapter).resolve())
        lora_name = f"da_eval_{Path(adapter_path).parent.name}_{Path(adapter_path).name}_{os.getpid()}"
        base_vllm = args.forecaster_url.rstrip("/")
        if base_vllm.endswith("/v1"):
            base_vllm = base_vllm[:-3]
        req = urllib.request.Request(
            f"{base_vllm}/v1/load_lora_adapter",
            data=json.dumps({"lora_name": lora_name, "lora_path": adapter_path}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if "already been loaded" not in body:
                raise RuntimeError(f"Failed to load LoRA adapter {lora_name} from {adapter_path}: HTTP {exc.code} {body}") from exc
        print(f"[{args.label}] Hot-loaded vLLM LoRA forecaster: {lora_name} <- {adapter_path}", flush=True)
        forecaster_model = lora_name
        loaded_lora_name = lora_name
        loaded_vllm_base = base_vllm

    forecaster = None if args.dry_run else OpenAIChatClient(args.forecaster_url, forecaster_model, args.forecaster_api_key)
    reader = None if (args.dry_run or args.forecast_only) else OpenAIChatClient(args.reader_url, args.reader_model, args.reader_api_key)

    t0 = time.monotonic()
    records = list(done_map.values())
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {
                ex.submit(
                    eval_one_row,
                    r,
                    forecaster=forecaster,
                    reader=reader,
                    dry_run=args.dry_run,
                    forecast_temp=args.forecast_temp,
                    forecast_top_p=args.forecast_top_p,
                    paper_url=args.paper_url,
                    saved_forecast=retry_reader.get(sample_key(r)),
                    retry_max_tokens=args.retry_max_tokens,
                    forecast_max_tokens=args.forecast_max_tokens,
                    science_max_tokens=args.science_max_tokens,
                    reader_max_tokens=args.reader_max_tokens,
                    reader_thinking=args.reader_thinking,
                    forecast_only=args.forecast_only,
                    enable_thinking=args.enable_thinking,
                    seed=args.seed,
                    rng_seed=args.seed + i,
                ): sample_key(r)
                for i, r in todo
            }
            for done_n, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                if args.paper_url:
                    rec["paper_run"] = args.label
                records.append(rec)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                if done_n % 25 == 0 or done_n == len(todo):
                    elapsed = time.monotonic() - t0
                    print(
                        f"[{args.label}] {len(records)}/{len(rows)} scored ({elapsed:.1f}s) | "
                        f"latest={rec['domain']} completed={complete_forecast(rec)}",
                        flush=True,
                    )
        if pending_path.exists():
            pending_path.unlink()
    finally:
        if loaded_lora_name and loaded_vllm_base:
            try:
                ureq = urllib.request.Request(
                    f"{loaded_vllm_base}/v1/unload_lora_adapter",
                    data=json.dumps({"lora_name": loaded_lora_name}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(ureq, timeout=30) as resp:
                    resp.read()
            except Exception:
                pass

    if records:
        summarize_records(records, args.label)
    if args.paper_url and (not any(map(complete_forecast, records)) or any(r.get("reader_error") for r in records)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
