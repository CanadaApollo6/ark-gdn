#!/usr/bin/env python3
"""Path A Language Model Trainer (Colab A100/H100 & Local RTX 3090).

Streams tokenized FineWeb-Edu (or reads a local uint16/uint32 token bin) and trains
any ArkGDNConfig preset (tiny / 150m / 400m) with BF16 AMP, gradient accumulation,
cosine LR, AdaptiveBudgetController, and periodic checkpointing + router telemetry.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from ark_gdn.config import ArkGDNConfig
from ark_gdn.distill import export_for_m3tis
from ark_gdn.model import ArkGDNForCausalLM
from ark_gdn.routing import AdaptiveBudgetController


def stream_hf_tokens(
    dataset_name: str,
    dataset_config: str | None,
    tokenizer_name: str,
    seq_len: int,
    batch_size: int,
    split: str = "train",
) -> Iterator[torch.Tensor]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    ds = load_dataset(dataset_name, dataset_config, split=split, streaming=True)

    buf: list[int] = []
    batch: list[list[int]] = []
    while True:
        for row in ds:
            text = row.get("text") or ""
            if not text:
                continue
            buf.extend(tok.encode(text, add_special_tokens=False))
            buf.append(eos)
            while len(buf) >= seq_len:
                batch.append(buf[:seq_len])
                buf = buf[seq_len:]
                if len(batch) == batch_size:
                    yield torch.tensor(batch, dtype=torch.long)
                    batch = []


def stream_bin_tokens(path: Path, seq_len: int, batch_size: int, seed: int = 0) -> tuple[Iterator[torch.Tensor], int]:
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    max_tok = int(arr.max()) if len(arr) > 0 else 0
    rng = np.random.default_rng(seed)
    max_start = len(arr) - seq_len - 1
    assert max_start > 0, f"token file {path} shorter than seq_len={seq_len}"

    def _gen() -> Iterator[torch.Tensor]:
        while True:
            starts = rng.integers(0, max_start, size=batch_size)
            batch = np.stack([arr[s : s + seq_len].astype(np.int64) for s in starts])
            yield torch.from_numpy(batch)

    return _gen(), max_tok


def main() -> None:
    p = argparse.ArgumentParser(description="Path A Ark-GDN Language Model Trainer")
    p.add_argument("--preset", default="150m", choices=["tiny", "150m", "400m"])
    p.add_argument("--mixer", default="ark_gdn", choices=["ark_gdn", "ark_v1", "gdn_hybrid", "gdn_only", "full_attn"])
    p.add_argument("--kv-budget", type=float, default=0.10)
    p.add_argument("--router-loss-mode", default="gdn_residual_kl", choices=["gdn_residual_kl", "actual_gdn_kl"])
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--token-bin", type=str, default=None, help="Optional local uint16 token memmap file")
    p.add_argument("--vocab-size", type=int, default=None, help="Override vocab size (validated against --token-bin)")
    p.add_argument("--save-dir", type=str, default="checkpoints/path_a")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--keep-last-ckpts", type=int, default=2, help="Max step_*.pt checkpoints to keep (0 = keep all)")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False) if args.resume else None
    start_step = int(resume_ckpt["step"]) if resume_ckpt is not None else 0

    if args.token_bin:
        data_iter, max_tok = stream_bin_tokens(
            Path(args.token_bin), args.seq_len, args.batch_size, seed=args.seed + start_step
        )
        vocab_size = args.vocab_size if args.vocab_size is not None else max(32_000, max_tok + 1)
        if max_tok >= vocab_size:
            raise ValueError(
                f"token file {args.token_bin} contains token id {max_tok} >= vocab_size={vocab_size}; "
                f"pass --vocab-size {max_tok + 1} or larger"
            )
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        vocab_size = args.vocab_size if args.vocab_size is not None else len(tok)
        data_iter = stream_hf_tokens(
            args.dataset, args.dataset_config, args.tokenizer, args.seq_len, args.batch_size
        )
        if start_step > 0:
            skip_batches = start_step * args.grad_accum
            print(f"Advancing HF stream by {skip_batches} micro-batches to match step {start_step}...")
            for _ in range(skip_batches):
                next(data_iter)

    cfg = ArkGDNConfig.preset(
        args.preset,
        vocab_size=vocab_size,
        mixer_type=args.mixer,
        target_kv_budget=args.kv_budget,
        router_loss_mode=args.router_loss_mode,
        max_position_embeddings=max(args.seq_len * 4, 8_192),
    )
    model = ArkGDNForCausalLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.preset} ({args.mixer}) | params={n_params/1e6:.2f}M | device={device} | seq_len={args.seq_len}")

    opt = torch.optim.AdamW(model.param_groups(weight_decay=args.weight_decay), lr=args.lr, betas=(0.9, 0.95))
    ctrl = AdaptiveBudgetController(
        target_linear_fraction=cfg.target_linear_fraction,
        lambda_budget=cfg.budget_lambda_init,
        lr=cfg.budget_lambda_lr,
        lambda_max=cfg.budget_lambda_max,
    )

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
        opt.load_state_dict(resume_ckpt["opt"])
        ctrl.lambda_budget = float(resume_ckpt["lambda_budget"])
        ctrl.ema_shortfall = float(resume_ckpt.get("ema_shortfall", 0.0))
        ctrl.initialized = bool(resume_ckpt.get("ctrl_initialized", True))
        print(f"Resumed from {args.resume} at step {start_step} (lambda={ctrl.lambda_budget:.3f})")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(save_dir / "config.json")

    model.train()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    t_log = time.perf_counter()

    for step in range(start_step + 1, args.max_steps + 1):
        if step <= args.warmup_steps:
            lr = args.lr * (step / max(args.warmup_steps, 1))
        else:
            prog = (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
            lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        lm_acc = 0.0
        aux_acc = 0.0
        lin_acc = []

        for _ in range(args.grad_accum):
            ids = next(data_iter).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    ids,
                    labels=ids,
                    lambda_budget=ctrl.lambda_budget,
                    compute_aux=True,
                )
                assert out.total_loss is not None
                loss = out.total_loss / args.grad_accum
            loss.backward()
            if out.lm_loss is not None:
                lm_acc += float(out.lm_loss.item()) / args.grad_accum
            if out.approx_loss is not None:
                aux_acc += float(out.approx_loss.item()) / args.grad_accum
            if out.realized_linear_fraction is not None:
                lin_acc.append(out.realized_linear_fraction)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        realized_kv = 1.0 - (sum(lin_acc) / len(lin_acc)) if lin_acc else 1.0
        if lin_acc:
            ctrl.step(sum(lin_acc) / len(lin_acc))

        if step % args.log_every == 0 or step == 1:
            dt = time.perf_counter() - t_log
            tok_s = (tokens_per_step * (1 if step == 1 else args.log_every)) / max(dt, 1e-6)
            ppl = math.exp(min(lm_acc, 20.0))
            print(
                f"step {step:6d}/{args.max_steps} | lm={lm_acc:.4f} ppl={ppl:6.2f} aux={aux_acc:.4f} | "
                f"kv={100*realized_kv:5.1f}% lam={ctrl.lambda_budget:5.2f} | "
                f"lr={lr:.2e} gnorm={grad_norm:.2f} | {tok_s:,.0f} tok/s"
            )
            t_log = time.perf_counter()

        if step % args.save_every == 0 or step == args.max_steps:
            ckpt_path = save_dir / f"step_{step:06d}.pt"
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "lambda_budget": ctrl.lambda_budget,
                    "ema_shortfall": ctrl.ema_shortfall,
                    "ctrl_initialized": ctrl.initialized,
                    "router_stats": model.collect_router_stats(),
                },
                ckpt_path,
            )
            if args.keep_last_ckpts > 0:
                ckpts = sorted(save_dir.glob("step_*.pt"))
                for old in ckpts[: -args.keep_last_ckpts]:
                    old.unlink(missing_ok=True)
            export_for_m3tis(model, save_dir / "latest_m3tis")
            (save_dir / "router_stats.json").write_text(json.dumps(model.collect_router_stats(), indent=2) + "\n")
            print(f"Saved checkpoint {ckpt_path} + M3TiS export in {save_dir / 'latest_m3tis'}")


if __name__ == "__main__":
    main()
