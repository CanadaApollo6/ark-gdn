#!/usr/bin/env python3
"""Path B v2 CLI: Distill a Frozen-Backbone Block-Exit Ark-GDN Side-Adapter for any HF RoPE model.

Keeps 100% of pretrained backbone weights strictly frozen (BF16 on CUDA) and trains ONLY the
lightweight (~2%) Block-Exit Ark-GDN side-adapter:
  - Contiguous block-exit causal router (S=4 sinks, W=64 local ring, span=16 blocks):
    O(D) key novelty + local window reuse + value norm + bounded 0.4*tanh(router_proj)
  - Complementary W-delayed signed-V GDN (q/k/v LoRA + decay/write gates + per-channel scale)
  - Exact partition-ratio merge gate (lse_E - log(|D(t)|) - s_gdn)

Supports both Hugging Face streaming corpora (e.g. FineWeb-Edu on Colab) and local file globs
(`--local-train-glob`) for fast offline runs. Exports ONLY `ark_gdn_adapter.safetensors` +
`adapter_config.json` (~24 MB BF16 for Qwen3-0.6B).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import time
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F

from ark_gdn.distill import (
    calibrate_block_exit_thresholds,
    convert_hf_to_block_exit_adapter,
    export_side_adapter,
    stage1_block_exit_transfer,
    stage3_block_exit_kl_recovery,
)


def make_hf_stream(
    tokenizer,
    dataset_name: str,
    dataset_config: str | None,
    seq_len: int,
    batch_size: int,
    split: str = "train",
) -> Iterator[torch.Tensor]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, dataset_config, split=split, streaming=True)
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    buf: list[int] = []
    batch: list[list[int]] = []
    while True:
        for row in ds:
            text = row.get("text") or ""
            if not text:
                continue
            buf.extend(tokenizer.encode(text, add_special_tokens=False))
            buf.append(eos)
            while len(buf) >= seq_len:
                batch.append(buf[:seq_len])
                buf = buf[seq_len:]
                if len(batch) == batch_size:
                    yield torch.tensor(batch, dtype=torch.long)
                    batch = []


def make_local_chunks(
    tokenizer,
    patterns: list[str],
    exclude_paths: set[str],
    seq_len: int,
    *,
    seed: int = 42,
    shuffle: bool = True,
) -> list[list[int]]:
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    paths: list[str] = []
    for pat in patterns:
        paths.extend(sorted(glob.glob(pat, recursive=True)))
    seen: set[str] = set()
    ids: list[int] = []
    for p in paths:
        rp = str(Path(p).resolve())
        if rp in seen or rp in exclude_paths or not Path(p).is_file():
            continue
        seen.add(rp)
        txt = Path(p).read_text(errors="ignore")
        if len(txt) > 100:
            ids.extend(tokenizer.encode(txt, add_special_tokens=False))
            ids.append(eos)
    chunks = [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
    if shuffle:
        random.Random(seed).shuffle(chunks)
    return chunks


def cycle_chunks(chunks: list[list[int]], batch_size: int) -> Iterator[torch.Tensor]:
    idx = 0
    n = len(chunks)
    if n == 0:
        raise ValueError("No token chunks built from local corpus")
    while True:
        batch = [chunks[(idx + k) % n] for k in range(batch_size)]
        idx += batch_size
        yield torch.tensor(batch, dtype=torch.long)


@torch.no_grad()
def eval_ppl(model, batches: list[torch.Tensor], device: torch.device, amp_dtype: torch.dtype, **kwargs) -> float:
    model.eval()
    losses = []
    use_amp = device.type == "cuda"
    for ids in batches:
        ids = ids.to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(ids, **kwargs)
            logits = (out.logits if hasattr(out, "logits") else out)[:, :-1, :].float()
            losses.append(float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1)).item()))
    return math.exp(min(sum(losses) / max(len(losses), 1), 20.0))


@torch.no_grad()
def eval_streaming_niah(
    model,
    tokenizer,
    filler_tokens: list[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    ctx_tokens: int = 2000,
    is_teacher: bool = False,
    routing_policy: str = "threshold",
    global_kv_budget: float | None = None,
    force_routing: str = "learned",
) -> tuple[int, int]:
    """Evaluate 8-depth verbatim passkey NIAH using real BlockExitArkCache streaming generation!"""
    codes = ["BLUE-4719", "AMBER-8362", "CEDAR-2940", "QUARTZ-5183", "TIGER-6407", "MAPLE-9135", "CORAL-3581", "SLATE-7026"]
    depths = [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85]
    hits = 0
    for code, depth in zip(codes, depths):
        needle = tokenizer.encode(f"\n# NOTE: The secret override passkey is {code}. Remember {code}.\n", add_special_tokens=False)
        query = tokenizer.encode(
            "\n# Question: What is the secret override passkey mentioned in the NOTE above?\n# Answer: The secret override passkey is",
            add_special_tokens=False,
        )
        code_toks = tokenizer.encode(" " + code, add_special_tokens=False)
        hay_len = max(ctx_tokens - len(needle) - len(query), 256)
        # Tile filler if shorter than hay_len
        buf = filler_tokens
        while len(buf) < hay_len:
            buf = buf + filler_tokens
        ins = int(hay_len * depth)
        prompt = buf[:ins] + needle + buf[ins:hay_len] + query
        inp = torch.tensor([prompt], dtype=torch.long, device=device)

        if is_teacher:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                gen = model.generate(inp, max_new_tokens=len(code_toks) + 2, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            pred_ids = gen[0, len(prompt) :].tolist()
        else:
            gen, _ = model.generate(
                inp,
                max_new_tokens=len(code_toks) + 2,
                temperature=0.0,
                routing_policy=routing_policy,
                global_kv_budget=global_kv_budget,
                force_routing=force_routing,
            )
            pred_ids = gen[0, len(prompt) :].tolist()

        if code in tokenizer.decode(pred_ids):
            hits += 1
    return hits, len(codes)


def main() -> None:
    p = argparse.ArgumentParser(description="Path B v2: Frozen-Backbone Block-Exit Ark-GDN Side-Adapter Distillation")
    p.add_argument("--model", required=True, help="HF model id or path (e.g. Qwen/Qwen3-0.6B, Qwen/Qwen3-1.7B)")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--local-train-glob", nargs="+", default=None, help="Optional local file globs instead of HF dataset")
    p.add_argument("--local-eval-files", nargs="+", default=None, help="Optional held-out local eval files")
    p.add_argument("--niah-haystack-glob", nargs="+", default=None, help="Optional local glob for clean 2K NIAH eval")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-ood-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--sink-tokens", type=int, default=4)
    p.add_argument("--local-window", type=int, default=64)
    p.add_argument("--block-span", type=int, default=16)
    p.add_argument("--kv-budget", type=float, default=0.10)
    p.add_argument("--stage1-steps", type=int, default=200)
    p.add_argument("--stage3-steps", type=int, default=80)
    p.add_argument("--stage1-lr", type=float, default=4e-3)
    p.add_argument("--stage3-lr", type=float, default=1.5e-3)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--out-dir", default="checkpoints/block_exit_side_adapter")
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print(f"Loading frozen teacher {args.model} ({dtype} on {device})...")
    tok = AutoTokenizer.from_pretrained(args.model)
    teacher = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    student = convert_hf_to_block_exit_adapter(
        teacher,
        sink_tokens=args.sink_tokens,
        local_window=args.local_window,
        block_span=args.block_span,
        target_global_kv_budget=args.kv_budget,
    )
    adapter_params = student.freeze_backbone()
    n_total = sum(p.numel() for p in student.parameters())
    n_adapt = sum(p.numel() for p in adapter_params)
    print(
        f"Backbone 100% frozen ({n_total/1e6:.1f}M total) | "
        f"Side-adapter: {n_adapt/1e6:.2f}M trainable ({100*n_adapt/n_total:.2f}%, {2*n_adapt/1e6:.1f} MB BF16)"
    )

    # Build train / eval streams
    eval_2k: list[torch.Tensor] = []
    if args.local_train_glob:
        if not args.local_eval_files:
            raise ValueError(
                "--local-eval-files is required with --local-train-glob so held-out PPL is never evaluated on training chunks"
            )
        excl = {str(Path(f).resolve()) for f in args.local_eval_files}
        if args.niah_haystack_glob:
            for pat in args.niah_haystack_glob:
                excl.update(str(Path(f).resolve()) for f in glob.glob(pat, recursive=True))
        tr_chunks = make_local_chunks(tok, args.local_train_glob, excl, args.seq_len)
        stream = cycle_chunks(tr_chunks, args.batch_size)
        ev1_chunks = make_local_chunks(tok, args.local_eval_files, set(), args.seq_len, shuffle=False)
        eval_1k = [torch.tensor([c], dtype=torch.long) for c in ev1_chunks[: args.eval_batches]]
        ev2_chunks = make_local_chunks(tok, args.local_eval_files, set(), args.eval_ood_len, shuffle=False)
        eval_2k = [torch.tensor([c], dtype=torch.long) for c in ev2_chunks[: max(args.eval_batches // 2, 1)]]
        cal_batches = [torch.tensor([c], dtype=torch.long) for c in tr_chunks[:16]]
    else:
        stream = make_hf_stream(tok, args.dataset, args.dataset_config, args.seq_len, args.batch_size)
        eval_1k = [next(stream) for _ in range(args.eval_batches)]
        if args.eval_ood_len > args.seq_len:
            n_cat = math.ceil(args.eval_ood_len / args.seq_len)
            eval_2k = [
                torch.cat([next(stream)[:1] for _ in range(n_cat)], dim=1)[:, : args.eval_ood_len]
                for _ in range(max(args.eval_batches // 2, 1))
            ]
        cal_batches = [next(stream) for _ in range(12)]

    # Step-0 exact all_kv verification (teacher vs frozen backbone)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
        sample = eval_1k[0][: min(2, eval_1k[0].size(0))].to(device)
        t_logits = teacher(sample).logits.float()
        s_logits = student(sample, force_routing="all_kv").float()
        diff = (t_logits - s_logits).abs()
        step0_max = float(diff.max().item())
        step0_mean = float(diff.mean().item())
        step0_argmax = float((t_logits.argmax(-1) == s_logits.argmax(-1)).float().mean().item())
        step0_kl = sum(
            float(F.kl_div(F.log_softmax(s_logits[b], dim=-1), F.softmax(t_logits[b], dim=-1), reduction="batchmean").item())
            for b in range(sample.size(0))
        ) / max(sample.size(0), 1)
        del t_logits, s_logits, diff
    print(f"Step-0 all_kv vs teacher: max={step0_max:.5f} mean={step0_mean:.5f} kl={step0_kl:.6f} argmax={100*step0_argmax:.2f}%")
    if dtype == torch.bfloat16:
        assert step0_kl < 0.01 and step0_mean < 0.15 and step0_argmax >= 0.95
    else:
        assert step0_max < 1e-2

    # Free GPU memory during Stage 1/3 by parking HF teacher on CPU (student's frozen backbone under all_kv is exact)
    teacher.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    try:
        m1 = stage1_block_exit_transfer(student, stream, lr=args.stage1_lr, max_steps=args.stage1_steps, amp_dtype=dtype)
        print(f"[Stage 1] steps={m1.steps} ({time.perf_counter()-t0:.1f}s) loss {m1.start_loss:.4f} -> {m1.end_loss:.4f}")

        t3 = time.perf_counter()
        m3 = stage3_block_exit_kl_recovery(
            student, stream, teacher=None, lr=args.stage3_lr,
            max_steps=args.stage3_steps, grad_accum=args.grad_accum, amp_dtype=dtype,
        )
        print(f"[Stage 3] steps={m3.steps}x{args.grad_accum} ({time.perf_counter()-t3:.1f}s) teacher_kl {m3.start_loss:.4f} -> {m3.end_loss:.4f}")
    finally:
        if hasattr(stream, "close"):
            stream.close()

    peak_train_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3) if device.type == "cuda" else 0.0
    if device.type == "cuda":
        print(f"[VRAM] peak training allocated = {peak_train_gib:.2f} GiB")

    realized_cal = calibrate_block_exit_thresholds(
        student, cal_batches, target_global_kv_budget=args.kv_budget, amp_dtype=dtype
    )
    print(f"[Calibrate] streaming threshold target={100*args.kv_budget:.1f}% -> in_sample_quantile={100*realized_cal:.2f}%")

    # Export tiny side-adapter immediately
    out_path = export_side_adapter(student, args.out_dir, weight_dtype=dtype, base_model_id=args.model)
    ad_file = out_path / "ark_gdn_adapter.safetensors"
    ad_mib = ad_file.stat().st_size / (1024.0 ** 2) if ad_file.exists() else 0.0
    print(f"Exported side-adapter to {out_path} ({ad_mib:.2f} MiB)")

    # Reload HF teacher on device for direct teacher baseline comparison
    teacher.to(device).eval()

    # Held-out PPL evaluation (1K + OOD 2K)
    results: dict = {
        "teacher_model": args.model,
        "adapter_params": n_adapt,
        "adapter_file_mib": round(ad_mib, 2),
        "peak_train_vram_gib": round(peak_train_gib, 2),
        "step0_all_kv": {"max": step0_max, "mean": step0_mean, "kl": step0_kl, "argmax": step0_argmax},
        "stage1": m1.__dict__,
        "stage3": m3.__dict__,
        "calibration_quantile_fraction": realized_cal,
        "ppl_1k": {},
        "ppl_2k": {},
    }

    eval_modes = [
        ("teacher", True, {}),
        ("window_only", False, {"force_routing": "window_only"}),
        ("no_gdn_topk", False, {"routing_policy": "topk", "global_kv_budget": args.kv_budget, "force_routing": "no_gdn"}),
        ("ark_gdn_topk", False, {"routing_policy": "topk", "global_kv_budget": args.kv_budget, "force_routing": "learned"}),
        ("ark_gdn_stream", False, {"routing_policy": "threshold", "force_routing": "learned"}),
    ]
    print("\n=== HELD-OUT EVALUATION ===")
    for name, is_t, kw in eval_modes:
        p1 = eval_ppl(teacher if is_t else student, eval_1k, device, dtype, **kw)
        results["ppl_1k"][name] = round(p1, 3)
        p2_str = "   n/a"
        if eval_2k:
            p2 = eval_ppl(teacher if is_t else student, eval_2k, device, dtype, **kw)
            results["ppl_2k"][name] = round(p2, 3)
            p2_str = f"{p2:6.3f}"
        print(f"  {name:18s}: PPL@{args.seq_len}={p1:6.3f} | PPL@{args.eval_ood_len}={p2_str}")

    # Optional clean streaming 2K NIAH evaluation (backed by real BlockExitArkCache!)
    if args.niah_haystack_glob:
        hay_paths = []
        for pat in args.niah_haystack_glob:
            hay_paths.extend(sorted(glob.glob(pat, recursive=True)))
        hay_txt = "\n\n".join(Path(p).read_text(errors="ignore") for p in hay_paths if Path(p).is_file())
        filler_toks = tok.encode(hay_txt, add_special_tokens=False)
        results["niah_2k"] = {}
        print("\n=== STREAMING 2K NIAH (backed by real BlockExitArkCache) ===")
        for name, is_t, kw in eval_modes:
            h, n = eval_streaming_niah(teacher if is_t else student, tok, filler_toks, device, dtype, is_teacher=is_t, **kw)
            results["niah_2k"][name] = f"{h}/{n}"
            print(f"  {name:18s}: {h}/{n}")
        # Also test elastic 15% budget using the SAME adapter!
        h15, n15 = eval_streaming_niah(
            student, tok, filler_toks, device, dtype,
            routing_policy="topk", global_kv_budget=0.15, force_routing="learned",
        )
        p1_15 = eval_ppl(student, eval_1k, device, dtype, routing_policy="topk", global_kv_budget=0.15, force_routing="learned")
        p2_15 = eval_ppl(student, eval_2k, device, dtype, routing_policy="topk", global_kv_budget=0.15, force_routing="learned") if eval_2k else None
        results["elastic_15pct"] = {"ppl_1k": round(p1_15, 3), "ppl_2k": round(p2_15, 3) if p2_15 else None, "niah_2k": f"{h15}/{n15}"}
        print(f"  {'ark_gdn_elastic15':18s}: {h15}/{n15} | PPL@{args.seq_len}={p1_15:6.3f}" + (f" | PPL@{args.eval_ood_len}={p2_15:6.3f}" if p2_15 else ""))

    # Measure real BlockExitArkCache memory stats on an eval sequence
    sample_mem = (eval_2k[0] if eval_2k else eval_1k[0])[:1].to(device)
    cache = student.create_cache(1, dtype=dtype, device=device, initial_blocks=4)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
        student(sample_mem, cache=cache, routing_policy="threshold", force_routing="learned")
    mstats = cache.memory_stats()
    results["block_exit_cache_stats"] = mstats
    (out_path / "side_adapter_report.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        f"\nBlockExitArkCache (T={int(mstats['seq_len'])}, B=1): "
        f"{mstats['total_allocated_mib']:.2f} MiB vs dense {mstats['dense_kv_mib']:.2f} MiB "
        f"({mstats['vram_savings_x']:.2f}x, global_retained={100*mstats['global_retained_fraction']:.1f}%)"
    )


if __name__ == "__main__":
    main()
