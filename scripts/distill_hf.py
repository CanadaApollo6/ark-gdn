#!/usr/bin/env python3
"""Path B CLI: Convert a pretrained HF RoPE Transformer (Llama / Qwen2 / Qwen3) to Ark-GDN.

Runs the 3-stage MOHAWK/RAD-style distillation pipeline:
  Stage 1: Per-layer GDN attention transfer (MLPs + base Q/K/V/O frozen).
  Stage 2: Per-token router + log-mass gate calibration to target_kv_budget (default 10%).
  Stage 3: End-to-end KL + CE recovery against the frozen original teacher.

Verifies step-0 all_kv RoPE parity (exact in FP32, KL/argmax-gated in BF16) before training,
reports perplexity + PagedArkCache VRAM savings after conversion, and exports a clean M3TiS
safetensors directory.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F

from ark_gdn.distill import (
    convert_hf_causal_lm,
    export_for_m3tis,
    stage1_gdn_transfer,
    stage2_router_calibration,
    stage3_e2e_recovery,
)


def make_text_batches(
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


@torch.no_grad()
def eval_ppl(model, batches: list[torch.Tensor], device: torch.device, amp_dtype: torch.dtype, **kwargs) -> float:
    model.eval()
    losses = []
    use_amp = device.type == "cuda"
    for ids in batches:
        ids = ids.to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(ids, **kwargs)
            logits = out.logits[:, :-1, :].float()
            targets = ids[:, 1:]
            losses.append(float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)).item()))
    return math.exp(min(sum(losses) / max(len(losses), 1), 20.0))


def main() -> None:
    p = argparse.ArgumentParser(description="Path B: Distill a pretrained HF CausalLM into Ark-GDN")
    p.add_argument("--model", required=True, help="HF model id or local path (e.g. Qwen/Qwen3-0.6B or Qwen/Qwen3-1.7B)")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--kv-budget", type=float, default=0.10)
    p.add_argument("--gdn-lora-rank", type=int, default=32)
    p.add_argument("--stage1-steps", type=int, default=300)
    p.add_argument("--stage2-steps", type=int, default=300)
    p.add_argument("--stage3-steps", type=int, default=300)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--unfreeze-mlp-stage3", action="store_true")
    p.add_argument("--out-dir", default="checkpoints/path_b_ark_gdn")
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print(f"Loading teacher {args.model} ({dtype} on {device})...")
    tok = AutoTokenizer.from_pretrained(args.model)
    teacher = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    student = convert_hf_causal_lm(
        teacher,
        target_kv_budget=args.kv_budget,
        gdn_lora_rank=args.gdn_lora_rank,
    )

    stream = make_text_batches(tok, args.dataset, args.dataset_config, args.seq_len, args.batch_size)
    eval_set = [next(stream) for _ in range(args.eval_batches)]

    # Verify step-0 RoPE exactness under force_routing="all_kv".
    # Under BF16 autocast, individual logit tails on real models have ~1.5-4.0 BF16 noise and
    # ~2% near-tie argmax flips (the teacher's own FP32 vs BF16 noise floor on Qwen3-0.6B is
    # max=1.85, mean=0.040, argmax=97.95%, KL=0.00074). Gate BF16 on token-mean KL + mean abs
    # logit diff, and gate FP32 on max abs logit diff.
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
        sample = eval_set[0][: min(2, eval_set[0].size(0))].to(device)
        t_logits = teacher(sample).logits.float()
        s_logits = student(sample, force_routing="all_kv").logits.float()
        diff = (t_logits - s_logits).abs()
        step0_max = float(diff.max().item())
        step0_mean = float(diff.mean().item())
        step0_argmax = float((t_logits.argmax(dim=-1) == s_logits.argmax(dim=-1)).float().mean().item())
        kl_sum = 0.0
        for b in range(sample.size(0)):
            kl_sum += float(
                F.kl_div(
                    F.log_softmax(s_logits[b], dim=-1),
                    F.softmax(t_logits[b], dim=-1),
                    reduction="batchmean",
                ).item()
            )
        step0_kl = kl_sum / max(sample.size(0), 1)
        del t_logits, s_logits, diff
    teacher_ppl = eval_ppl(teacher, eval_set, device, dtype)
    print(
        f"Step-0 all_kv vs teacher: max={step0_max:.5f} mean={step0_mean:.5f} "
        f"kl={step0_kl:.6f} argmax={100*step0_argmax:.2f}% | teacher PPL: {teacher_ppl:.3f}"
    )
    if dtype == torch.bfloat16:
        assert step0_kl < 0.01 and step0_mean < 0.15 and step0_argmax >= 0.95, (
            f"Step-0 BF16 parity failed: kl={step0_kl:.6f}, mean={step0_mean:.5f}, argmax={step0_argmax:.4f}"
        )
    else:
        assert step0_max < 1e-2, f"Step-0 FP32 parity failed: max={step0_max:.5f}"
    step0_diff = step0_max

    try:
        m1 = stage1_gdn_transfer(student, stream, max_steps=args.stage1_steps, amp_dtype=dtype)
        print(f"[Stage 1] steps={m1.steps} loss {m1.start_loss:.4f} -> {m1.end_loss:.4f}")

        m2 = stage2_router_calibration(student, stream, max_steps=args.stage2_steps, amp_dtype=dtype)
        print(f"[Stage 2] steps={m2.steps} loss {m2.start_loss:.4f} -> {m2.end_loss:.4f} | kv={100*m2.realized_kv_fraction:.1f}%")

        m3 = stage3_e2e_recovery(
            student, stream, teacher=teacher, max_steps=args.stage3_steps,
            unfreeze_mlp=args.unfreeze_mlp_stage3, amp_dtype=dtype,
        )
        print(f"[Stage 3] steps={m3.steps} loss {m3.start_loss:.4f} -> {m3.end_loss:.4f} | kv={100*m3.realized_kv_fraction:.1f}%")
    finally:
        if hasattr(stream, "close"):
            stream.close()

    # Export immediately after stage 3 so distilled weights are safe even if a late eval fails.
    out_path = export_for_m3tis(student, args.out_dir)
    print(f"Exported M3TiS checkpoint to {out_path}")

    student.reset_router_stats()
    student_ppl = eval_ppl(student, eval_set, device, dtype, force_routing="learned")
    learned_router_stats = student.collect_router_stats()
    student_rec_ppl = eval_ppl(student, eval_set, device, dtype, force_routing="all_recurrent")

    # Measure PagedArkCache real memory on eval batch
    cache = student.create_cache(1, dtype=dtype, device=device, initial_blocks=4)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
        student(eval_set[0][:1].to(device), cache=cache)
    mstats = cache.memory_stats()

    report = {
        "teacher_model": args.model,
        "step0_all_kv_max_diff": step0_diff,
        "step0_all_kv_mean_diff": step0_mean,
        "step0_all_kv_kl": step0_kl,
        "step0_all_kv_argmax_match": step0_argmax,
        "teacher_ppl": teacher_ppl,
        "student_ark_gdn_ppl": student_ppl,
        "student_all_recurrent_ppl": student_rec_ppl,
        "stage1": m1.__dict__,
        "stage2": m2.__dict__,
        "stage3": m3.__dict__,
        "paged_cache_stats": mstats,
        "router_stats": learned_router_stats,
    }
    (out_path / "distill_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTeacher PPL: {teacher_ppl:.3f} | Ark-GDN PPL: {student_ppl:.3f} | All-Rec PPL: {student_rec_ppl:.3f}")
    print(
        f"PagedArkCache: {mstats['total_allocated_mib']:.2f} MiB vs dense {mstats['dense_kv_mib']:.2f} MiB "
        f"({mstats['compression_vs_dense']:.2f}x, retained={100*mstats['retained_fraction']:.1f}%)"
    )


if __name__ == "__main__":
    main()
