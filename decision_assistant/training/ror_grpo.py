#!/usr/bin/env python3
"""BYR-665: Online Reader Outcome Rewards (ROR) GRPO Trainer for 9B Decision Assistant.

Trains `Qwen/Qwen3.5-9B` (either directly from Base OR warm-started from `checkpoints/da_sft_seed_9b`
via `--resume-from`) using strictly `train.parquet` (<= 2026-06-30) and exact `shash42/decision-assistants`
scoring:
  - Single-turn rollout generation of `G` calibrated forecasts via live vLLM LoRA hot-reload
    (PID-scoped `/dev/shm/live_da_lora_{pid}_v{n}` so stale adapters never collide)
  - Parallel frozen Direct Reader scoring (`claim_probabilities_direct_v6`):
      * Self-ROR mode ($0 API cost): point `--reader-url` at the same vLLM server with
        `--reader-model Qwen/Qwen3.5-9B` (base weights, LoRA disabled!)
      * External-Reader mode: point `--reader-url` at a second GPU or Fireworks/OpenRouter API
  - Exact official Brier Skill reward (`2*p_truth - sum(p_i^2)` in [-1, 1])
  - Exact official `ForecastGRPO` relative malformed penalty (`min(valid_rewards) - 0.25`)
    for truncated, empty, or unclosed-`<think>` replies
  - Clipped GRPO surrogate + free `disable_adapter()` KL penalty + LR warmup + checkpointing

Usage:
  # $0 CPU dry-run verification:
  .venv/bin/python decision_assistant/train_ror_grpo.py --dry-run --steps 4 --group-size 4 --run-tag dryrun

  # Real 1x or 2x A100 Self-ROR GRPO (SFT-Boost arm):
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python decision_assistant/train_ror_grpo.py \
      --run-tag da_9b_sft_ror \
      --model Qwen/Qwen3.5-9B \
      --resume-from checkpoints/da_sft_seed_9b \
      --vllm-url http://127.0.0.1:8000 \
      --reader-url http://127.0.0.1:8000 --reader-model Qwen/Qwen3.5-9B \
      --steps 120 --group-size 8 --lr 1.5e-5 --kl-beta 0.02 --mu 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision_assistant.evaluation.paper_reader import paper_case, paper_score
from decision_assistant.evaluation.ror_evaluator import (
    OpenAIChatClient,
    build_dimensions,
    build_forecast_messages,
    build_reader_messages,
    dimension_id,
    level_letter,
    load_dotenv,
    load_samples,
    parse_and_score_reader_reply,
    strip_think_block,
)


def compute_group_rewards_and_advantages(
    raw_scores: list[float],
    format_valids: list[bool],
    reader_failed: list[bool] | None = None,
) -> tuple[list[float], list[float], float]:
    """Exact official `ForecastGRPO` relative malformed penalty + group-normalized advantages.

    Rollouts whose external reader failed after retries (`reader_failed=True`) are excluded from
    the group statistics and receive advantage 0.0 so they neither crash training nor falsely
    penalize a valid forecast as malformed.
    """
    r_fail = reader_failed if reader_failed is not None else [False] * len(raw_scores)
    valid_vals = [r for r, ok, rf in zip(raw_scores, format_valids, r_fail) if ok and not rf]
    penalty = (min(valid_vals) - 0.25) if valid_vals else 0.0
    rewards = [0.0 if rf else (r if ok else penalty) for r, ok, rf in zip(raw_scores, format_valids, r_fail)]
    active = [r for r, rf in zip(rewards, r_fail) if not rf]
    if not active:
        return rewards, [0.0 for _ in rewards], 0.0
    mean_r = sum(active) / len(active)
    var_r = sum((r - mean_r) ** 2 for r in active) / len(active)
    std_r = math.sqrt(var_r)
    if std_r < 1e-6:
        advs = [0.0 for _ in rewards]
    else:
        advs = [0.0 if rf else (r - mean_r) / (std_r + 1e-8) for r, rf in zip(rewards, r_fail)]
    return rewards, advs, std_r


class DryRunDAPolicy:
    def __init__(self, seed: int = 42, enable_thinking: bool = False):
        self.rng = random.Random(seed)
        self.enable_thinking = enable_thinking
        self.step_num = 0

    def sync_to_vllm(self) -> None:
        pass

    def cleanup_vllm(self) -> None:
        pass

    def load_trainer_state(self, state_path: Path) -> dict[str, Any]:
        if state_path.exists():
            data = json.loads(state_path.read_text(encoding="utf-8"))
            self.step_num = int(data.get("step", 0))
            return data
        return {}

    def generate_group(self, messages: list[dict[str, str]], group_size: int, max_new_tokens: int) -> list[dict[str, Any]]:
        out = []
        for i in range(group_size):
            if i == 0 and self.step_num % 2 == 0:
                out.append({"text": "<think>unclosed reasoning without final answer", "truncated": True})
            else:
                body = f"Likely outcome #{i} with ~{40 + i*10}% probability; alternative carries ~{60 - i*10}%."
                text = f"<think>\nWeighing base rates for option #{i}.\n</think>\n\n{body}" if self.enable_thinking else body
                out.append({"text": text, "truncated": False})
        return out

    def update_batch(
        self,
        batch_items: list[tuple[list[dict[str, str]], list[str], list[float]]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.step_num += 1
        all_advs = [a for _, _, advs in batch_items for a in advs]
        return {
            "loss": round(-sum(all_advs) * 0.01, 4),
            "kl_mean": 0.0015,
            "grad_norm": 0.35 if any(abs(a) > 1e-6 for a in all_advs) else 0.0,
        }

    def update(self, messages: list[dict[str, str]], replies: list[str], advantages: list[float], **kwargs: Any) -> dict[str, Any]:
        return self.update_batch([(messages, replies, advantages)], **kwargs)

    def save_checkpoint(self, out_dir: Path, *, trainer_state: dict[str, Any] | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {"step": self.step_num, **(trainer_state or {})}
        (out_dir / "dry_run_meta.json").write_text(json.dumps(meta, indent=2))


class TorchLoRARORPolicy:
    """Single-GPU PyTorch LoRA learner + vLLM hot-reloaded rollout sampler."""

    def __init__(
        self,
        model_id: str,
        *,
        vllm_url: str,
        lr: float = 1.5e-5,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_targets: list[str] | None = None,
        temperature: float = 1.0,
        max_seq_len: int = 4096,
        enable_thinking: bool = False,
        resume_from: str | None = None,
        paper: bool = False,
    ):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.paper = paper
        self.model_id = model_id
        self.vllm_url = vllm_url.rstrip("/")
        self.temperature = temperature
        self.max_seq_len = max_seq_len
        self.enable_thinking = enable_thinking
        self._vllm_lora_ver = 0
        self._vllm_active_model = model_id
        self._vllm_prev_adapter: str | None = None
        self._vllm_prev_dir: Path | None = None
        self._adapter_dirty = bool(resume_from)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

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
                    base = cls.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=trc)
                    print(f"[da-ror] Loaded via {cls_name} (trc={trc}): {type(base).__name__}", flush=True)
                    break
                except Exception as exc:
                    last_err = exc
            if base is not None:
                break
        if base is None:
            raise RuntimeError(f"Failed to load {model_id}: {last_err}")

        base.config.use_cache = False
        if "Qwen3_5" in type(base).__name__ or "qwen3_5" in model_id.lower():
            fla_ok = hub_kernels_ok = conv_ok = False
            try:
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
                fla_ok = True
            except Exception:
                pass
            try:
                import kernels  # noqa: F401
                hub_kernels_ok = True
            except Exception:
                pass
            try:
                from causal_conv1d import causal_conv1d_fn  # noqa: F401
                conv_ok = True
            except Exception:
                pass
            print(
                f"[da-ror] Qwen3.5 fast kernels: fla={fla_ok}, hf_kernels={hub_kernels_ok}, causal_conv1d={conv_ok}",
                flush=True,
            )
            if not (fla_ok or hub_kernels_ok):
                print(
                    "[da-ror WARNING] Missing fast DeltaNet kernels — training will fall back to slow PyTorch loops! "
                    "Install flash-linear-attention + fla-core (or HF kernels).",
                    flush=True,
                )
        if resume_from:
            print(f"[da-ror] Warm-starting LoRA from {resume_from}", flush=True)
            self.model = PeftModel.from_pretrained(base, resume_from, is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=lora_targets or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            self.model = get_peft_model(base, lora_cfg)
        self.model.enable_input_require_grads()
        self.model.print_trainable_parameters()
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    def _vllm_post(self, endpoint: str, payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.vllm_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}

    def sync_to_vllm(self) -> None:
        if not self._adapter_dirty:
            return
        self._vllm_lora_ver += 1
        adapter_name = f"live_da_lora_{os.getpid()}_v{self._vllm_lora_ver}"
        shm_dir = Path(f"/dev/shm/{adapter_name}")
        if shm_dir.exists():
            shutil.rmtree(shm_dir)
        self.model.save_pretrained(shm_dir)
        self._vllm_post("/v1/load_lora_adapter", {"lora_name": adapter_name, "lora_path": str(shm_dir)}, timeout=60)
        if self._vllm_prev_adapter:
            try:
                self._vllm_post("/v1/unload_lora_adapter", {"lora_name": self._vllm_prev_adapter}, timeout=30)
            except Exception:
                pass
        if self._vllm_prev_dir and self._vllm_prev_dir.exists():
            shutil.rmtree(self._vllm_prev_dir, ignore_errors=True)
        self._vllm_prev_adapter = adapter_name
        self._vllm_prev_dir = shm_dir
        self._vllm_active_model = adapter_name
        self._adapter_dirty = False
        print(f"  [da-ror hot-reload] active={adapter_name}", flush=True)

    def cleanup_vllm(self) -> None:
        """Unload any active live LoRA adapter from vLLM and remove its /dev/shm directory."""
        if self._vllm_prev_adapter:
            try:
                self._vllm_post("/v1/unload_lora_adapter", {"lora_name": self._vllm_prev_adapter}, timeout=30)
            except Exception:
                pass
            self._vllm_prev_adapter = None
        if self._vllm_prev_dir and self._vllm_prev_dir.exists():
            shutil.rmtree(self._vllm_prev_dir, ignore_errors=True)
            self._vllm_prev_dir = None
        self._vllm_active_model = self.model_id

    def generate_group(self, messages: list[dict[str, str]], group_size: int, max_new_tokens: int) -> list[dict[str, Any]]:
        self.sync_to_vllm()
        if self.paper:
            # Use sampled IDs and their actual log probabilities, including the stop token.
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            prefix = self.tokenizer.encode(prompt, add_special_tokens=False)
            if len(prefix) + max_new_tokens > self.max_seq_len:
                raise ValueError("Prompt plus generation exceeds training context")
            data = self._vllm_post("/v1/completions", {
                "model": self._vllm_active_model, "prompt": prefix, "n": group_size,
                "temperature": 1.0, "top_p": 1.0, "max_tokens": max_new_tokens,
                "logprobs": 1, "return_token_ids": True, "add_special_tokens": False,
            }, timeout=7200)
            out = []
            for choice in data["choices"]:
                ids = choice.get("token_ids")
                lp_obj = choice.get("logprobs") or {}
                probs = lp_obj.get("token_logprobs")
                if (
                    not ids
                    or not probs
                    or len(ids) != len(probs)
                    or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in probs)
                ):
                    raise ValueError(
                        f"Missing or misaligned sampler log probabilities (ids={len(ids or [])}, probs={len(probs or [])})"
                    )
                text = self.tokenizer.decode(ids, skip_special_tokens=False)
                if self.tokenizer.eos_token:
                    text = text.removesuffix(self.tokenizer.eos_token)
                out.append(dict(text=text, truncated=choice["finish_reason"] != "stop",
                                prefix=prefix, ids=ids, sampler=probs))
            if len(out) != group_size:
                raise ValueError("Incomplete rollout group")
            return out
        payload = {
            "model": self._vllm_active_model,
            "messages": messages,
            "n": group_size,
            "temperature": self.temperature,
            "top_p": 0.95,
            "max_tokens": max_new_tokens,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        data = self._vllm_post("/v1/chat/completions", payload, timeout=600)
        out = []
        for choice in data["choices"]:
            msg = choice["message"]
            text = str(msg.get("content") or "")
            rc = str(msg.get("reasoning_content") or "")
            if rc and "</think>" not in text:
                text = f"<think>\n{rc}\n</think>\n\n{text}"
            truncated = (choice.get("finish_reason") == "length")
            out.append({"text": text, "truncated": truncated})
        return out

    def _encode_pair(
        self, messages: list[dict[str, str]], reply: str, *, truncated: bool = False
    ) -> tuple[list[int], list[int]]:
        """Token-exact encoding matching vLLM's sampled completion.

        Avoids Qwen3.5's Jinja template injecting synthetic `\\n</think>\\n\\n` or `<|im_end|>`
        into truncated / unclosed `<think>` rollouts during GRPO backward.
        """
        try:
            prompt_str = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking
            )
        except TypeError:
            prompt_str = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        body = reply
        if self.enable_thinking:
            if prompt_str.endswith("<think>\n") and body.startswith("<think>\n"):
                body = body[len("<think>\n") :]
            elif prompt_str.endswith("<think>") and body.startswith("<think>"):
                body = body[len("<think>") :]
        eos = self.tokenizer.eos_token or "<|im_end|>"
        suffix = "" if truncated else f"{eos}\n"
        full_str = prompt_str + body + suffix
        p_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        f_ids = self.tokenizer.encode(full_str, add_special_tokens=False)
        prefix = min(len(p_ids), len(f_ids))
        mask = [0] * prefix + [1] * (len(f_ids) - prefix)
        if len(f_ids) > self.max_seq_len:
            f_ids = f_ids[: self.max_seq_len]
            mask = mask[: self.max_seq_len]
        return f_ids, mask

    def _chunked_token_logprobs(self, ids_t: Any, mask_t: Any, chunk_size: int = 512) -> Any:
        """Compute token logprobs WITHOUT materializing full [1, T, vocab_size] logits (safe up to 24K tokens!)."""
        torch = self.torch
        targets = ids_t[:, 1:]
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        backbone = getattr(base, "model", None)
        lm_head = getattr(base, "lm_head", None)

        if backbone is not None and lm_head is not None:
            # Backbone runs through active LoRA layers (and respects disable_adapter()) without computing vocab logits.
            hidden = backbone(input_ids=ids_t, use_cache=False).last_hidden_state[:, :-1, :]
            t_len = hidden.shape[1]
            logps = []
            for start in range(0, t_len, chunk_size):
                end = min(start + chunk_size, t_len)
                m = mask_t[start:end]
                if int((m > 0.5).sum().item()) == 0:
                    logps.append(torch.zeros(end - start, device=ids_t.device, dtype=torch.float32))
                    continue
                def selected_logprobs(h, target):
                    lp = torch.log_softmax(lm_head(h).float(), dim=-1)
                    return lp.gather(-1, target.unsqueeze(-1)).squeeze(-1)

                # Recompute logits during backward to bound memory on long replies.
                args = (hidden[0, start:end], targets[0, start:end])
                if torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    tok_lp = checkpoint(selected_logprobs, *args, use_reentrant=False)
                else:
                    tok_lp = selected_logprobs(*args)
                logps.append(tok_lp)
            return torch.cat(logps, dim=0)

        out = self.model(input_ids=ids_t, use_cache=False)
        logits = out.logits[:, :-1, :]
        t_len = logits.shape[1]
        logps = []
        for start in range(0, t_len, chunk_size):
            end = min(start + chunk_size, t_len)
            m = mask_t[start:end]
            if int((m > 0.5).sum().item()) == 0:
                logps.append(torch.zeros(end - start, device=ids_t.device, dtype=torch.float32))
                continue
            lp = torch.log_softmax(logits[0, start:end, :].float(), dim=-1)
            tok_lp = lp.gather(-1, targets[0, start:end].unsqueeze(-1)).squeeze(-1)
            logps.append(tok_lp)
        return torch.cat(logps, dim=0)

    def preflight_vram(self, seq_len: int) -> None:
        """Verify 1 forward+backward step at `seq_len` fits in VRAM before launching RL."""
        if seq_len <= 0:
            return
        torch = self.torch
        device = next(self.model.parameters()).device
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        ids_t = torch.randint(10, 1000, (1, seq_len), dtype=torch.long, device=device)
        if self.paper:
            mask_t = torch.arange(seq_len - 1, device=device) >= min(512, seq_len - 2)
        else:
            mask_t = torch.zeros(seq_len - 1, dtype=torch.float32, device=device)
            mask_t[min(512, seq_len - 2) :] = 1.0
        self.model.train()
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.optimizer.zero_grad(set_to_none=True)
        lp = self._chunked_token_logprobs(ids_t, mask_t)
        loss = -lp[mask_t if self.paper else (mask_t > 0.5)].mean()
        loss.backward()
        self.optimizer.zero_grad(set_to_none=True)
        self.model.gradient_checkpointing_disable()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        torch.cuda.empty_cache()
        print(f"[da-ror preflight OK] seq_len={seq_len} forward+backward passed in {time.monotonic()-t0:.1f}s (peak={peak_gb:.1f} GB)", flush=True)

    def _paper_update(self, batch_items):
        """Token loss from training/qwen/objective.py, averaged over sampled tokens."""
        torch = self.torch
        device = next(self.model.parameters()).device
        active_pairs = [
            (gen, adv)
            for _, gens, advantages in batch_items
            for gen, adv in zip(gens, advantages, strict=True)
            if not gen.get("reader_failed")
        ]
        count = sum(len(gen["ids"]) for gen, _ in active_pairs)
        if count == 0:
            return dict(loss=0.0, masked_fraction=0.0, grad_norm=0.0)
        self.model.train()
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.optimizer.zero_grad(set_to_none=True)
        total = masked = 0
        for gen, adv in active_pairs:
            ids = torch.tensor([gen["prefix"] + gen["ids"]], device=device)
            mask = torch.arange(ids.size(1) - 1, device=device) >= len(gen["prefix"]) - 1
            policy = self._chunked_token_logprobs(ids, mask)[mask]
            sampler = torch.tensor(gen["sampler"], dtype=torch.float32, device=device)
            delta = policy - sampler
            change = torch.exp(torch.maximum(policy, sampler)) * -torch.expm1(-delta.abs())
            keep = change <= 0.2
            log_ratio = delta[keep]
            bounded = log_ratio.detach().clamp(math.log(0.1), math.log(10.0))
            ratio = (bounded + (log_ratio - log_ratio.detach())).exp()
            loss = (-adv * ratio.sum() + 0.001 * delta.square().sum()) / count
            loss.backward()
            total += loss.item()
            masked += (~keep).sum().item()
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.model.gradient_checkpointing_disable()
        self._adapter_dirty = True
        return dict(loss=total, masked_fraction=masked / count, grad_norm=float(norm))

    def update_batch(
        self,
        batch_items: list[tuple[list[dict[str, str]], list[dict[str, Any]], list[float]]],
        *,
        eps_low: float = 0.2,
        eps_high: float = 0.28,
        kl_beta: float = 0.02,
        mu: int = 1,
    ) -> dict[str, Any]:
        torch = self.torch
        if self.paper:
            return self._paper_update(batch_items)
        if not any(abs(a) > 1e-6 for _, _, advs in batch_items for a in advs):
            return {"loss": 0.0, "kl_mean": 0.0, "grad_norm": 0.0}

        device = next(self.model.parameters()).device
        cached = []
        self.model.eval()
        with torch.no_grad():
            for messages, gens, advantages in batch_items:
                for gen, adv in zip(gens, advantages):
                    if abs(adv) <= 1e-6:
                        continue
                    rep = gen["text"] if isinstance(gen, dict) else str(gen)
                    trunc = bool(gen.get("truncated", False)) if isinstance(gen, dict) else False
                    ids, mask = self._encode_pair(messages, rep, truncated=trunc)
                    ids_t = torch.tensor([ids], dtype=torch.long, device=device)
                    mask_t = torch.tensor(mask[1:], dtype=torch.float32, device=device)
                    if int((mask_t > 0.5).sum().item()) == 0:
                        continue
                    lp_old = self._chunked_token_logprobs(ids_t, mask_t).detach()
                    with self.model.disable_adapter():
                        lp_ref = self._chunked_token_logprobs(ids_t, mask_t).detach()
                    cached.append((ids_t, mask_t, lp_old, lp_ref, float(adv)))

        if not cached:
            return {"loss": 0.0, "kl_mean": 0.0, "grad_norm": 0.0}

        self.model.train()
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        last_loss, last_kl, last_gn = 0.0, 0.0, 0.0
        for _ in range(mu):
            self.optimizer.zero_grad(set_to_none=True)
            tot_loss = 0.0
            tot_kl = 0.0
            denom = float(len(cached))
            for ids_t, mask_t, lp_old, lp_ref, adv in cached:
                lp_new = self._chunked_token_logprobs(ids_t, mask_t)
                m = mask_t > 0.5
                log_ratio = (lp_new[m] - lp_old[m]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                adv_t = torch.tensor(adv, device=device, dtype=torch.float32)
                clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
                pg_loss = -torch.minimum(ratio * adv_t, clipped * adv_t).mean()
                log_r_ref = (lp_ref[m] - lp_new[m]).clamp(-10.0, 10.0)
                kl = (torch.exp(log_r_ref) - log_r_ref - 1.0).mean()
                loss = (pg_loss + kl_beta * kl) / denom
                loss.backward()
                tot_loss += float(loss.item())
                tot_kl += float(kl.item()) / denom
            gn = float(torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0))
            self.optimizer.step()
            last_loss, last_kl, last_gn = tot_loss, tot_kl, gn

        self.model.gradient_checkpointing_disable()
        self._adapter_dirty = True
        return {"loss": round(last_loss, 5), "kl_mean": round(last_kl, 5), "grad_norm": round(last_gn, 4)}

    def update(
        self,
        messages: list[dict[str, str]],
        replies: list[str],
        advantages: list[float],
        *,
        eps_low: float = 0.2,
        eps_high: float = 0.28,
        kl_beta: float = 0.02,
        mu: int = 2,
    ) -> dict[str, Any]:
        return self.update_batch(
            [(messages, replies, advantages)],
            eps_low=eps_low,
            eps_high=eps_high,
            kl_beta=kl_beta,
            mu=mu,
        )

    def save_checkpoint(self, out_dir: Path, *, trainer_state: dict[str, Any] | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir)
        self.tokenizer.save_pretrained(out_dir)
        if trainer_state is not None:
            payload = {**trainer_state, "optimizer": self.optimizer.state_dict()}
            tmp = out_dir / "trainer_state.pt.tmp"
            self.torch.save(payload, tmp)
            tmp.replace(out_dir / "trainer_state.pt")

    def load_trainer_state(self, state_path: Path) -> dict[str, Any]:
        if not state_path.exists():
            return {}
        state = self.torch.load(state_path, map_location="cpu", weights_only=False)
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        return state


def find_latest_step_checkpoint(ckpt_root: Path, *, dry_run: bool = False) -> tuple[int, Path] | None:
    if not ckpt_root.exists():
        return None
    marker = "dry_run_meta.json" if dry_run else "adapter_model.safetensors"
    candidates: list[tuple[int, int, Path]] = []
    for p in ckpt_root.iterdir():
        if p.is_dir() and p.name.startswith("step_"):
            suffix = p.name[len("step_") :]
            if suffix.isdigit() and (p / marker).is_file():
                has_state = 1 if (dry_run or (p / "trainer_state.pt").is_file()) else 0
                candidates.append((has_state, int(suffix), p))
    if not candidates:
        return None
    _, step_num, best_path = max(candidates, key=lambda item: (item[0], item[1]))
    return step_num, best_path


def prune_old_step_checkpoints(
    ckpt_root: Path, current_step: int, *, milestone_every: int = 20, keep_last: int = 6
) -> None:
    """Keep the latest `keep_last` steps (for safe live backup without races) plus lightweight milestones."""
    if not ckpt_root.exists():
        return
    min_keep = max(1, current_step - max(1, keep_last) + 1)
    for p in ckpt_root.iterdir():
        if not (p.is_dir() and p.name.startswith("step_")):
            continue
        suffix = p.name[len("step_") :]
        if not suffix.isdigit():
            continue
        step_num = int(suffix)
        if step_num >= min_keep:
            continue
        if milestone_every > 0 and step_num % milestone_every == 0:
            # Keep the lightweight LoRA adapter at milestones, drop heavy old optimizer state
            old_state = p / "trainer_state.pt"
            if old_state.exists():
                old_state.unlink(missing_ok=True)
        else:
            shutil.rmtree(p, ignore_errors=True)


def score_group_with_reader(
    row: dict[str, Any],
    generations: list[dict[str, Any]],
    *,
    reader: OpenAIChatClient | None,
    dry_run: bool,
    reader_max_tokens: int,
    reader_thinking: bool,
    enable_thinking: bool,
    seed: int,
    step: int,
    paper_url: str | None = None,
) -> tuple[list[float], list[bool], list[float], list[bool]]:
    case = paper_case(row, train=True) if paper_url else None
    dims = build_dimensions(row, seed=0, shuffle=(row["domain"] == "science"))
    domain = row["domain"]
    bg = str(row.get("background") or "")
    q = str(row.get("question") or "")

    def _score_one(idx: int, gen: dict[str, Any]) -> tuple[float, bool, float, bool]:
        text = gen["text"]
        truncated = bool(gen.get("truncated"))
        if truncated:
            gen["invalid_reason"] = "truncated"
            return 0.0, False, 0.0, False
        if not text.strip():
            gen["invalid_reason"] = "empty_reply"
            return 0.0, False, 0.0, False
        # Official ForecastGRPO check: when thinking is enabled, require a closed </think>
        if enable_thinking and "</think>" not in text:
            gen["invalid_reason"] = "unclosed_think"
            return 0.0, False, 0.0, False
        if "<think>" in text and "</think>" not in text:
            gen["invalid_reason"] = "unclosed_think"
            return 0.0, False, 0.0, False
        visible = strip_think_block(text)
        if not visible or "<think>" in visible:
            gen["invalid_reason"] = "empty_after_think"
            return 0.0, False, 0.0, False
        if paper_url and not dry_run:
            try:
                result = paper_score(paper_url, case, visible, train=True, retries=4)
            except (OSError, ValueError) as exc:
                gen["reader_failed"] = True
                gen["reader_error_type"] = "reader_http"
                gen["reader_error"] = str(exc)
                print(f"  [da-ror WARN] reader failed on {row['sample_id']} rollout #{idx}: {exc}", flush=True)
                return 0.0, True, 0.0, True
            gen["brier_skill"] = result["score"]
            return result["reward"], True, result["metrics"]["top_1_accuracy"], False
        if dry_run:
            rng = random.Random(seed * 1000 + step * 31 + idx)
            mock_claims = []
            for c_i, dim in enumerate(dims):
                n = len(dim["levels"])
                ws = [rng.uniform(0.1, 1.0) for _ in range(n)]
                ws[dim["levels"].index(dim["truth"])] += rng.uniform(0.1, 1.3)
                s = sum(ws)
                mock_claims.append({"claim": dimension_id(c_i), "probabilities": {level_letter(j): round(w / s, 4) for j, w in enumerate(ws)}})
            r_raw = json.dumps({"claims": mock_claims})
        else:
            assert reader is not None
            r_msgs = build_reader_messages(domain=domain, background=bg, question=q, prediction=visible, dimensions=dims)
            try:
                r_raw = reader.chat(
                    r_msgs,
                    temperature=0.0,
                    max_tokens=reader_max_tokens,
                    disable_thinking=not reader_thinking,
                    enable_thinking=reader_thinking,
                )
            except Exception as exc:
                gen["reader_failed"] = True
                gen["reader_error_type"] = "reader_http"
                gen["reader_error"] = str(exc)
                print(f"  [da-ror WARN] reader failed on {row['sample_id']} rollout #{idx}: {exc}", flush=True)
                return 0.0, True, 0.0, True
        scored, ok = parse_and_score_reader_reply(strip_think_block(r_raw), dims, spread_unassigned=False)
        if not ok and not dry_run and reader is not None:
            try:
                r_raw2 = reader.chat(
                    r_msgs,
                    temperature=0.2,
                    max_tokens=reader_max_tokens,
                    disable_thinking=not reader_thinking,
                    enable_thinking=reader_thinking,
                )
                scored2, ok2 = parse_and_score_reader_reply(strip_think_block(r_raw2), dims, spread_unassigned=False)
                if ok2:
                    scored, ok = scored2, True
            except Exception as exc2:
                gen["reader_retry_error"] = str(exc2)
        if not ok:
            gen["reader_failed"] = True
            gen["reader_error_type"] = "reader_json_parse"
            gen["reader_error"] = f"Unparseable reader JSON: {strip_think_block(r_raw)[:240]}"
            print(f"  [da-ror WARN] reader JSON parse failed on {row['sample_id']} rollout #{idx}", flush=True)
            return 0.0, True, 0.0, True
        return scored["mean_brier_skill"], True, scored["mean_top1"], False

    with ThreadPoolExecutor(max_workers=max(1, len(generations))) as ex:
        results = list(ex.map(lambda p: _score_one(p[0], p[1]), enumerate(generations)))
    raw_scores = [r[0] for r in results]
    valids = [r[1] for r in results]
    top1s = [r[2] for r in results]
    reader_failed = [r[3] for r in results]
    return raw_scores, valids, top1s, reader_failed


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="BYR-665: Online ROR GRPO Trainer for Decision Assistants.")
    ap.add_argument("--run-tag", default="da_9b_ror")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--paper-url", help="Authors' training evaluator service. Enables their IPO token loss.")
    ap.add_argument("--ipo", action="store_true", help="Enable paper IPO token loss + vLLM /v1/completions sampler logprobs with any reader.")
    ap.add_argument("--resume-from", default=None, help="Optional Stage-1 SFT LoRA adapter dir")
    ap.add_argument("--resume-training", action="store_true", help="Resume from latest saved step_XXX checkpoint in checkpoints/ror_<run-tag>")
    ap.add_argument("--domains", default="news,reddit,science")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--questions-per-step", type=int, default=1, help="Questions accumulated per optimizer update (batching)")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--mu", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--enable-thinking", action="store_true", help="Enable model <think> reasoning during rollouts & GRPO")
    ap.add_argument("--lora-r", type=int, default=16, help="LoRA rank (default 16; 32/64 for deeper adaptation)")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--science-max-new-tokens", type=int, default=0, help="Optional larger max_new_tokens for science (0 = same)")
    ap.add_argument("--reader-max-tokens", type=int, default=1024)
    ap.add_argument("--reader-thinking", action="store_true", help="Allow Reader model to think (matches paper high-effort reader)")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--preflight-seq-len", type=int, default=0, help="Optional synthetic forward+backward VRAM check before step 1")
    ap.add_argument("--save-every", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    ap.add_argument("--reader-url", default="http://127.0.0.1:8000")
    ap.add_argument("--reader-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--reader-api-key", default=os.environ.get("FIREWORKS_API_KEY", "EMPTY"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    use_ipo = bool(args.paper_url or args.ipo)
    if use_ipo and (not args.enable_thinking or args.mu != 1 or args.temperature != 1):
        ap.error("Paper/IPO training requires --enable-thinking --mu 1 --temperature 1")
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    need_rows = max(args.steps * args.questions_per_step * 2, 900)
    raw_pool = load_samples(domains, "train", max_samples=need_rows, seed=args.seed)
    for row in raw_pool:
        if str(row.get("forecast_date") or "") > "2026-06-30":
            raise RuntimeError(f"LEAKAGE BLOCKED: {row['sample_id']}")
    # Domain-balanced interleaved schedule so multi-question batches cover all domains evenly
    rng = random.Random(args.seed)
    by_dom: dict[str, list[dict[str, Any]]] = {d: [] for d in domains}
    for r in raw_pool:
        by_dom[r["domain"]].append(r)
    for d in domains:
        rng.shuffle(by_dom[d])
    pool: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_dom.values()), default=0)
    for i in range(max_len):
        for d in domains:
            if i < len(by_dom[d]):
                pool.append(by_dom[d][i])

    ckpt_root = ROOT / "checkpoints" / f"ror_{args.run_tag}"
    metrics_path = ROOT / "logs" / f"train_ror_{args.run_tag}_metrics.jsonl"
    errors_path = ROOT / "logs" / f"train_ror_{args.run_tag}_errors.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    def _log_error(record: dict[str, Any]) -> None:
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}
        with errors_path.open("a", encoding="utf-8") as ef:
            ef.write(json.dumps(entry) + "\n")

    q_per_step = max(1, args.questions_per_step)
    start_step = 0
    cursor = 0
    resume_adapter = args.resume_from
    resume_state_path: Path | None = None
    if args.resume_training:
        latest = find_latest_step_checkpoint(ckpt_root, dry_run=args.dry_run)
        if latest is not None:
            start_step, step_dir = latest
            resume_adapter = str(step_dir)
            resume_state_path = step_dir / ("dry_run_meta.json" if args.dry_run else "trainer_state.pt")
            cursor = start_step * q_per_step
            print(f"[da-ror] Resuming training from {step_dir} (step={start_step}/{args.steps})", flush=True)
            if metrics_path.exists():
                kept_lines = []
                for line in metrics_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        if int(json.loads(line).get("step", 0)) <= start_step:
                            kept_lines.append(line)
                    except json.JSONDecodeError:
                        continue
                metrics_path.write_text("".join(l + "\n" for l in kept_lines), encoding="utf-8")
        elif metrics_path.exists():
            metrics_path.unlink()
        if latest is None and errors_path.exists():
            errors_path.unlink()
    else:
        if metrics_path.exists():
            metrics_path.unlink()
        if errors_path.exists():
            errors_path.unlink()

    if args.dry_run:
        policy: Any = DryRunDAPolicy(seed=args.seed, enable_thinking=args.enable_thinking)
        if resume_state_path is not None:
            st = policy.load_trainer_state(resume_state_path)
            cursor = int(st.get("cursor", cursor))
        reader = None
    else:
        policy = TorchLoRARORPolicy(
            args.model,
            vllm_url=args.vllm_url,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            temperature=args.temperature,
            max_seq_len=args.max_seq_len,
            enable_thinking=args.enable_thinking,
            resume_from=resume_adapter,
            paper=use_ipo,
        )
        if resume_state_path is not None and resume_state_path.exists():
            st = policy.load_trainer_state(resume_state_path)
            for key, expected in (
                ("model", args.model),
                ("domains", domains),
                ("seed", args.seed),
                ("questions_per_step", q_per_step),
                ("group_size", args.group_size),
            ):
                if key in st and st[key] != expected:
                    raise ValueError(f"Resume mismatch for {key}: checkpoint has {st[key]!r}, got {expected!r}")
            cursor = int(st.get("cursor", cursor))
        if args.preflight_seq_len > 0:
            policy.preflight_vram(args.preflight_seq_len)
        reader = OpenAIChatClient(args.reader_url, args.reader_model, args.reader_api_key)

    print(
        f"[da-ror] Starting {args.run_tag} | model={args.model} | resume={resume_adapter} | "
        f"thinking={args.enable_thinking} | steps={start_step + 1}..{args.steps} x Q={q_per_step} x G={args.group_size} "
        f"({args.steps * q_per_step * args.group_size} total rollouts) | lr={args.lr} kl_beta={args.kl_beta} mu={args.mu} | "
        f"reader={args.paper_url or args.reader_model}",
        flush=True,
    )
    t_start = time.monotonic()
    try:
        for step in range(start_step + 1, args.steps + 1):
            step_rows = [pool[(cursor + j) % len(pool)] for j in range(q_per_step)]
            cursor += q_per_step

            # Linear warmup -> cosine decay down to 0.15 * lr
            if not args.dry_run and args.steps > 1:
                if args.warmup_steps > 0 and step <= args.warmup_steps:
                    cur_lr = args.lr * (0.1 + 0.9 * (step / float(args.warmup_steps)))
                else:
                    rem = max(1, args.steps - args.warmup_steps)
                    prog = min(1.0, max(0.0, (step - args.warmup_steps) / float(rem)))
                    cur_lr = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in policy.optimizer.param_groups:
                    pg["lr"] = cur_lr
            else:
                cur_lr = args.lr

            t_step = time.monotonic()
            # Sync weights ONCE before parallel multi-question generation
            policy.sync_to_vllm()

            def _rollout_and_score(j_row: tuple[int, dict[str, Any]]) -> dict[str, Any]:
                j, row = j_row
                f_msgs = build_forecast_messages(
                    domain=row["domain"],
                    decision_date=str(row.get("forecast_date") or ""),
                    background=str(row.get("background") or ""),
                    question=str(row.get("question") or ""),
                )
                max_tok = (
                    args.science_max_new_tokens
                    if (row["domain"] == "science" and args.science_max_new_tokens > 0)
                    else args.max_new_tokens
                )
                gens = policy.generate_group(f_msgs, args.group_size, max_tok)
                raw_bs, valids, top1s, r_failed = score_group_with_reader(
                    row,
                    gens,
                    reader=reader,
                    dry_run=args.dry_run,
                    reader_max_tokens=args.reader_max_tokens,
                    reader_thinking=args.reader_thinking,
                    enable_thinking=args.enable_thinking,
                    seed=args.seed,
                    step=step * 100 + j,
                    paper_url=args.paper_url,
                )
                rewards, advs, std_r = compute_group_rewards_and_advantages(raw_bs, valids, r_failed)
                return {
                    "row": row,
                    "f_msgs": f_msgs,
                    "gens": gens,
                    "raw_bs": [g.get("brier_skill", b) for g, b in zip(gens, raw_bs)],
                    "valids": valids,
                    "r_failed": r_failed,
                    "top1s": top1s,
                    "advs": advs,
                    "std_r": std_r,
                }

            if q_per_step == 1:
                q_results = [_rollout_and_score((0, step_rows[0]))]
            else:
                with ThreadPoolExecutor(max_workers=min(4, q_per_step) if use_ipo else q_per_step) as ex:
                    q_results = list(ex.map(_rollout_and_score, enumerate(step_rows)))

            # Persist structured error records for every reader error or invalid rollout
            n_trunc = 0
            n_unclosed = 0
            for qr in q_results:
                sid = qr["row"]["sample_id"]
                dom = qr["row"]["domain"]
                for r_idx, gen in enumerate(qr["gens"]):
                    reason = gen.get("invalid_reason")
                    if reason == "truncated":
                        n_trunc += 1
                    elif reason == "unclosed_think":
                        n_unclosed += 1
                    if gen.get("reader_failed"):
                        _log_error({
                            "step": step,
                            "sample_id": sid,
                            "domain": dom,
                            "rollout_idx": r_idx,
                            "error_type": gen.get("reader_error_type", "reader_error"),
                            "message": gen.get("reader_error", ""),
                            **({"retry_error": gen["reader_retry_error"]} if gen.get("reader_retry_error") else {}),
                        })
                    elif reason:
                        _log_error({
                            "step": step,
                            "sample_id": sid,
                            "domain": dom,
                            "rollout_idx": r_idx,
                            "error_type": reason,
                            "message": f"Invalid rollout ({reason})",
                        })

            # Circuit breaker: abort cleanly (resumable!) if reader service is systematically failing
            n_fmt_valid = sum(ok for qr in q_results for ok in qr["valids"])
            n_reader_err = sum(rf for qr in q_results for rf in qr["r_failed"])
            if n_fmt_valid > 0 and n_reader_err > max(2, int(0.25 * n_fmt_valid)):
                msg = (
                    f"Reader circuit breaker tripped at step {step}: {n_reader_err}/{n_fmt_valid} valid rollouts failed reader scoring. "
                    f"Check reader service/API credits and rerun with --resume-training."
                )
                _log_error({"step": step, "error_type": "circuit_breaker", "message": msg})
                raise RuntimeError(msg)

            batch_items = [
                (qr["f_msgs"], qr["gens"], qr["advs"])
                for qr in q_results
            ]
            t_upd = time.monotonic()
            upd = policy.update_batch(batch_items, kl_beta=args.kl_beta, mu=args.mu)
            upd_sec = round(time.monotonic() - t_upd, 2)

            all_scored_valid = [ok and not rf for qr in q_results for ok, rf in zip(qr["valids"], qr["r_failed"])]
            valid_bs = [
                b for qr in q_results
                for b, ok, rf in zip(qr["raw_bs"], qr["valids"], qr["r_failed"])
                if ok and not rf
            ]
            valid_t1 = [
                t for qr in q_results
                for t, ok, rf in zip(qr["top1s"], qr["valids"], qr["r_failed"])
                if ok and not rf
            ]
            mean_bs = sum(valid_bs) / max(1, len(valid_bs))
            mean_t1 = sum(valid_t1) / max(1, len(valid_t1))
            mean_std = sum(qr["std_r"] for qr in q_results) / max(1, len(q_results))
            dom_tag = ",".join(qr["row"]["domain"][:3] for qr in q_results[:4])
            if len(q_results) > 4:
                dom_tag += f"+{len(q_results) - 4}"
            rec = {
                "step": step,
                "sample_ids": [qr["row"]["sample_id"] for qr in q_results],
                "domains": [qr["row"]["domain"] for qr in q_results],
                "lr": round(cur_lr, 8),
                "valid_n": sum(all_scored_valid),
                "trunc_n": n_trunc,
                "unclosed_think_n": n_unclosed,
                "reader_err_n": n_reader_err,
                "total_n": len(all_scored_valid),
                "mean_brier_skill": round(mean_bs, 4),
                "mean_top1": round(mean_t1, 4),
                "reward_std": round(mean_std, 4),
                "loss": upd["loss"],
                **({"masked_fraction": upd["masked_fraction"]} if "masked_fraction" in upd else {"kl_mean": upd["kl_mean"]}),
                "grad_norm": upd["grad_norm"],
                "upd_sec": upd_sec,
                "step_sec": round(time.monotonic() - t_step, 2),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {step:>3}/{args.steps}] {dom_tag:<15} | valid={rec['valid_n']:>3}/{rec['total_n']} "
                f"(r_err={n_reader_err}) | BS={mean_bs:+.4f} (std={mean_std:.3f}) Top1={100*mean_t1:4.1f}% | "
                f"loss={upd['loss']:.4f} gn={upd['grad_norm']:.3f} lr={cur_lr:.1e} ({rec['step_sec']}s, upd={upd_sec}s)",
                flush=True,
            )
            if args.save_every > 0 and step % args.save_every == 0:
                policy.save_checkpoint(
                    ckpt_root / f"step_{step:03d}",
                    trainer_state={
                        "step": step,
                        "cursor": cursor,
                        "model": args.model,
                        "domains": domains,
                        "seed": args.seed,
                        "questions_per_step": q_per_step,
                        "group_size": args.group_size,
                    },
                )
                prune_old_step_checkpoints(ckpt_root, step, milestone_every=20)

        policy.save_checkpoint(
            ckpt_root / "final",
            trainer_state={
                "step": args.steps,
                "cursor": cursor,
                "model": args.model,
                "domains": domains,
                "seed": args.seed,
                "questions_per_step": q_per_step,
                "group_size": args.group_size,
            },
        )
        print(f"[da-ror DONE] Finished {args.steps} steps in {time.monotonic()-t_start:.1f}s -> {ckpt_root / 'final'}", flush=True)
    except Exception as exc:
        import traceback
        _log_error({
            "step": locals().get("step", start_step),
            "error_type": "fatal_exception",
            "message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-2000:],
        })
        raise
    finally:
        policy.cleanup_vllm()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
