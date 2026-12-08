#!/usr/bin/env python3
"""Path A Bakeoff: Leak-Free Vectorized Multi-Key Associative Recall (MQAR / NIAH-MK).

Tests true key-value binding through distractor haystacks with zero process-of-elimination
leakage (answer tokens are never revealed in the query suffix; a fixed placeholder token
occupies each answer slot in `input_ids`) and prints the exact no-binding Bayes floor
(`100 / num_pairs`%) beside ID and OOD accuracy.

Compares:
  - ark_gdn       (Ark v2: continuous GDN + packed RoPE/FoX exponential + log-mean-exp gate + residual-KL router)
  - ark_gdn_excl  (Ark v2 ablation with exclusive beta*(1-keep_mask) GDN masking)
  - ark_v1        (Ark v1: 1+elu scalar linear + packed FoX exponential + KL router)
  - gdn_hybrid    (1:4 GDN:Attention layer hybrid)
  - gdn_only      (pure GDN with width-4 causal ShortConv)
  - full_attn     (standard RoPE GQA Transformer)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ark_gdn.config import ArkGDNConfig, MixerType
from ark_gdn.model import ArkGDNForCausalLM
from ark_gdn.routing import AdaptiveBudgetController

TOK_QUERY = 2
TOK_ANS_PLACEHOLDER = 3
KEY_START = 16


def make_multikey_batch(
    batch_size: int,
    seq_len: int,
    num_pairs: int,
    num_queries: int,
    key_count: int,
    val_count: int,
    vocab_size: int,
    device: torch.device,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a leak-free vectorized multi-key associative recall batch (zero GPU syncs).

    Each pair uses a distinct key from `[KEY_START, KEY_START + key_count)` and a distinct
    value from `[val_start, val_start + val_count)`. Query triples in the suffix have the form
    `(TOK_QUERY, queried_key_m, TOK_ANS_PLACEHOLDER)` in `input_ids`, while `labels` puts
    `target_val_m` at the placeholder slot. Because no target value is revealed in the query
    suffix, earlier queries cannot rule out values for later queries: the exact no-binding
    Bayes floor (even knowing all `num_pairs` values present in the haystack) is `1 / num_pairs`.
    """
    val_start = KEY_START + key_count
    noise_start = val_start + val_count
    query_region = 3 * num_queries
    haystack_len = seq_len - query_region
    assert haystack_len >= 2 * num_pairs, "seq_len too short for num_pairs and num_queries"
    assert num_pairs <= key_count and num_pairs <= val_count, "num_pairs exceeds key/val vocab"
    assert num_queries <= num_pairs, "num_queries exceeds num_pairs"
    assert noise_start < vocab_size, "vocab_size too small for key_count + val_count + distractors"

    input_ids = torch.randint(
        noise_start, vocab_size, (batch_size, seq_len), device=device, generator=generator
    )
    labels = torch.full((batch_size, seq_len), -100, device=device, dtype=torch.long)
    needle_mask = torch.zeros((batch_size, seq_len), device=device, dtype=torch.bool)

    keys = (
        torch.rand((batch_size, key_count), device=device, generator=generator).argsort(dim=-1)[:, :num_pairs]
        + KEY_START
    )
    vals = (
        torch.rand((batch_size, val_count), device=device, generator=generator).argsort(dim=-1)[:, :num_pairs]
        + val_start
    )

    num_slots = haystack_len // 2
    slots = (
        torch.rand((batch_size, num_slots), device=device, generator=generator)
        .argsort(dim=-1)[:, :num_pairs]
        .sort(dim=-1)
        .values
        * 2
    )
    b_idx = torch.arange(batch_size, device=device).unsqueeze(1)
    input_ids[b_idx, slots] = keys
    input_ids[b_idx, slots + 1] = vals
    needle_mask[b_idx, slots] = True
    needle_mask[b_idx, slots + 1] = True

    q_pick = torch.rand((batch_size, num_pairs), device=device, generator=generator).argsort(dim=-1)[:, :num_queries]
    q_keys = keys.gather(1, q_pick)
    q_vals = vals.gather(1, q_pick)
    q_pos = haystack_len + torch.arange(num_queries, device=device).unsqueeze(0) * 3
    input_ids[b_idx, q_pos] = TOK_QUERY
    input_ids[b_idx, q_pos + 1] = q_keys
    input_ids[b_idx, q_pos + 2] = TOK_ANS_PLACEHOLDER
    labels[b_idx, q_pos + 2] = q_vals
    return input_ids, labels, needle_mask


@torch.no_grad()
def evaluate_recall(
    model: ArkGDNForCausalLM,
    *,
    num_batches: int,
    batch_size: int,
    seq_len: int,
    num_pairs: int,
    num_queries: int,
    key_count: int,
    val_count: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    force_routing: str = "learned",
    seed: int = 1234,
) -> dict[str, float]:
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    correct = 0
    total = 0
    lin_fracs = []
    needle_kept = 0.0
    needle_cnt = 0.0
    noise_kept = 0.0
    noise_cnt = 0.0
    use_amp = device.type == "cuda"

    for _ in range(num_batches):
        ids, labels, needle_mask = make_multikey_batch(
            batch_size, seq_len, num_pairs, num_queries, key_count, val_count,
            model.config.vocab_size, device, generator=g,
        )
        captured_masks: list[torch.Tensor] = []
        hooks = []
        if force_routing == "learned":
            def _make_hook(buf):
                def _hook(_mod, _inp, out):
                    if hasattr(out, "keep_mask") and out.keep_mask is not None:
                        buf.append(out.keep_mask.detach())
                return _hook
            for blk in model.layers:
                if blk.mixer.has_router:
                    hooks.append(blk.mixer.register_forward_hook(_make_hook(captured_masks)))

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(ids, force_routing=force_routing)  # type: ignore[arg-type]

        for h in hooks:
            h.remove()

        preds = out.logits[:, :-1, :].argmax(dim=-1)
        tgt = labels[:, 1:]
        mask = tgt != -100
        correct += int((preds[mask] == tgt[mask]).sum().item())
        total += int(mask.sum().item())
        if out.realized_linear_fraction is not None:
            lin_fracs.append(out.realized_linear_fraction)

        if captured_masks:
            km = torch.stack(captured_masks, dim=0).float().mean(dim=(0, 3))
            hay_len = seq_len - 3 * num_queries
            nm = needle_mask[:, :hay_len]
            km_h = km[:, :hay_len]
            needle_kept += float(km_h[nm].sum().item())
            needle_cnt += float(nm.sum().item())
            noise_kept += float(km_h[~nm].sum().item())
            noise_cnt += float((~nm).sum().item())

    if lin_fracs:
        kv_pct = 100.0 * (1.0 - (sum(lin_fracs) / len(lin_fracs)))
    else:
        kv_layers = sum(1 for blk in model.layers if blk.mixer.mixer_type == "full_attn")
        kv_pct = 100.0 * kv_layers / max(len(model.layers), 1)
    return {
        "acc_pct": 100.0 * correct / max(total, 1),
        "no_binding_floor_pct": 100.0 / num_pairs,
        "kv_pct": kv_pct,
        "needle_kv_pct": 100.0 * needle_kept / max(needle_cnt, 1.0) if needle_cnt > 0 else 100.0,
        "noise_kv_pct": 100.0 * noise_kept / max(noise_cnt, 1.0) if noise_cnt > 0 else 100.0,
    }


def run_arm(
    arm_name: str,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if arm_name == "ark_gdn_excl":
        mixer_type: MixerType = "ark_gdn"
        excl = True
    else:
        mixer_type = arm_name  # type: ignore[assignment]
        excl = args.gdn_exclusive_mask

    cfg = ArkGDNConfig.preset(
        args.preset,
        vocab_size=args.vocab_size,
        mixer_type=mixer_type,
        pos_encoding=args.pos_encoding,
        gdn_exclusive_mask=excl,
        target_kv_budget=args.kv_budget,
        router_loss_mode=args.router_loss_mode,
        num_aux_queries=args.aux_queries,
        max_position_embeddings=max(args.eval_len, args.seq_len) + 64,
    )
    model = ArkGDNForCausalLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.param_groups(weight_decay=0.01), lr=args.lr)
    ctrl = AdaptiveBudgetController(
        target_linear_fraction=cfg.target_linear_fraction,
        lambda_budget=cfg.budget_lambda_init,
        lr=cfg.budget_lambda_lr,
        lambda_max=cfg.budget_lambda_max,
    )

    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda"
    t0 = time.perf_counter()

    model.train()
    for step in range(1, args.steps + 1):
        warm = max(args.steps // 10, 1)
        if step <= warm:
            lr_mult = step / warm
        else:
            prog = (step - warm) / max(args.steps - warm, 1)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        ids, labels, _ = make_multikey_batch(
            args.batch_size, args.seq_len, args.num_pairs, args.num_queries,
            args.key_count, args.val_count, cfg.vocab_size, device,
        )
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(
                ids,
                labels=labels,
                lambda_budget=ctrl.lambda_budget,
                compute_aux=True,
            )
            assert out.total_loss is not None
            loss = out.total_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if out.realized_linear_fraction is not None:
            ctrl.step(out.realized_linear_fraction)

        if step % max(args.steps // 5, 1) == 0 or step == args.steps:
            kv_str = (
                f"kv={100.0 * (1.0 - out.realized_linear_fraction):5.1f}%"
                if out.realized_linear_fraction is not None
                else "kv=  n/a"
            )
            lm_v = float(out.lm_loss.item()) if out.lm_loss is not None else 0.0
            aux_v = float(out.approx_loss.item()) if out.approx_loss is not None else 0.0
            print(f"  [{arm_name:12s} s={seed}] step {step:4d}/{args.steps} | lm={lm_v:.4f} aux={aux_v:.4f} {kv_str} lam={ctrl.lambda_budget:.2f}")

    elapsed = time.perf_counter() - t0

    id_res = evaluate_recall(
        model, num_batches=args.eval_batches, batch_size=args.batch_size,
        seq_len=args.seq_len, num_pairs=args.num_pairs, num_queries=args.num_queries,
        key_count=args.key_count, val_count=args.val_count, device=device, amp_dtype=amp_dtype,
    )
    ood_res = evaluate_recall(
        model, num_batches=args.eval_batches, batch_size=args.batch_size,
        seq_len=args.eval_len, num_pairs=args.eval_pairs, num_queries=args.num_queries,
        key_count=args.key_count, val_count=args.val_count, device=device, amp_dtype=amp_dtype,
    )

    model.eval()
    g_mem = torch.Generator(device=device).manual_seed(999)
    mem_ids, _, _ = make_multikey_batch(
        1, args.eval_len, args.eval_pairs, args.num_queries,
        args.key_count, args.val_count, cfg.vocab_size, device, generator=g_mem,
    )
    cache = model.create_cache(1, dtype=amp_dtype, device=device, initial_blocks=4)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        model(mem_ids, cache=cache)
    mstats = cache.memory_stats()

    acc_all_rec = None
    acc_all_kv = None
    if mixer_type in ("ark_gdn", "ark_v1"):
        acc_all_rec = evaluate_recall(
            model, num_batches=args.eval_batches, batch_size=args.batch_size,
            seq_len=args.seq_len, num_pairs=args.num_pairs, num_queries=args.num_queries,
            key_count=args.key_count, val_count=args.val_count, device=device, amp_dtype=amp_dtype,
            force_routing="all_recurrent",
        )["acc_pct"]
        acc_all_kv = evaluate_recall(
            model, num_batches=args.eval_batches, batch_size=args.batch_size,
            seq_len=args.seq_len, num_pairs=args.num_pairs, num_queries=args.num_queries,
            key_count=args.key_count, val_count=args.val_count, device=device, amp_dtype=amp_dtype,
            force_routing="all_kv",
        )["acc_pct"]

    return {
        "arm": arm_name,
        "seed": seed,
        "mixer_type": mixer_type,
        "gdn_exclusive_mask": excl,
        "pos_encoding": cfg.pos_encoding,
        "params": n_params,
        "train_sec": round(elapsed, 2),
        "acc_id_pct": round(id_res["acc_pct"], 2),
        "floor_id_pct": round(id_res["no_binding_floor_pct"], 2),
        "kv_id_pct": round(id_res["kv_pct"], 2),
        "needle_kv_pct": round(id_res["needle_kv_pct"], 2),
        "noise_kv_pct": round(id_res["noise_kv_pct"], 2),
        "acc_ood_pct": round(ood_res["acc_pct"], 2),
        "floor_ood_pct": round(ood_res["no_binding_floor_pct"], 2),
        "kv_ood_pct": round(ood_res["kv_pct"], 2),
        "acc_all_recurrent_pct": round(acc_all_rec, 2) if acc_all_rec is not None else None,
        "acc_all_kv_pct": round(acc_all_kv, 2) if acc_all_kv is not None else None,
        "cache_total_mib": round(mstats["total_allocated_mib"], 3),
        "cache_dense_mib": round(mstats["dense_kv_mib"], 3),
        "cache_ratio_vs_dense": round(mstats["compression_vs_dense"], 3),
    }


def _avg_opt(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r[key] is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def main() -> None:
    p = argparse.ArgumentParser(description="Path A Leak-Free Multi-Key Associative Recall Bakeoff")
    p.add_argument(
        "--arms",
        nargs="+",
        default=["ark_gdn", "ark_gdn_excl", "ark_v1", "gdn_hybrid", "gdn_only", "full_attn"],
    )
    p.add_argument("--preset", default="tiny", choices=["tiny", "150m"])
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--num-pairs", type=int, default=8)
    p.add_argument("--num-queries", type=int, default=8)
    p.add_argument("--key-count", type=int, default=32)
    p.add_argument("--val-count", type=int, default=32)
    p.add_argument("--vocab-size", type=int, default=256)
    p.add_argument("--eval-len", type=int, default=256)
    p.add_argument("--eval-pairs", type=int, default=12)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--kv-budget", type=float, default=0.18)
    p.add_argument("--pos-encoding", default="rope", choices=["rope", "fox", "nope"])
    p.add_argument("--gdn-exclusive-mask", action="store_true", help="Force exclusive beta*(1-r) masking on ark_gdn")
    p.add_argument("--aux-queries", type=int, default=16)
    p.add_argument("--router-loss-mode", default="gdn_residual_kl", choices=["gdn_residual_kl", "actual_gdn_kl"])
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    id_floor = 100.0 / args.num_pairs
    ood_floor = 100.0 / args.eval_pairs
    print(
        f"Device: {device} | train T={args.seq_len} ({args.num_pairs} pairs, floor={id_floor:.1f}%, B={args.batch_size}) | "
        f"OOD T={args.eval_len} ({args.eval_pairs} pairs, floor={ood_floor:.1f}%) | "
        f"kv_budget={args.kv_budget:.0%} | pos={args.pos_encoding} | seeds={args.seeds}"
    )

    results: list[dict] = []
    for arm in args.arms:
        for seed in args.seeds:
            print(f"\n=== Running {arm} (seed={seed}) ===")
            results.append(run_arm(arm, seed, args, device))

    print("\n" + "=" * 140)
    print(
        f"{'Arm':12s} | {'Seed':>4s} | {'Pos':4s} | {'ID Acc':>7s} (flr) | {'OOD Acc':>7s} (flr) | {'KV Kept':>7s} | "
        f"{'NeedleKV':>8s} | {'NoiseKV':>7s} | {'All-Rec':>7s} | {'All-KV':>7s} | {'Time':>6s}"
    )
    print("-" * 140)
    for r in results:
        rec = f"{r['acc_all_recurrent_pct']:6.1f}%" if r["acc_all_recurrent_pct"] is not None else "    n/a"
        akv = f"{r['acc_all_kv_pct']:6.1f}%" if r["acc_all_kv_pct"] is not None else "    n/a"
        nkv = f"{r['needle_kv_pct']:7.1f}%" if r["mixer_type"] in ("ark_gdn", "ark_v1") else "     n/a"
        dkv = f"{r['noise_kv_pct']:6.1f}%" if r["mixer_type"] in ("ark_gdn", "ark_v1") else "    n/a"
        print(
            f"{r['arm']:12s} | {r['seed']:4d} | {r['pos_encoding']:4s} | "
            f"{r['acc_id_pct']:6.1f}% ({r['floor_id_pct']:4.1f}) | {r['acc_ood_pct']:6.1f}% ({r['floor_ood_pct']:4.1f}) | "
            f"{r['kv_id_pct']:6.1f}% | {nkv} | {dkv} | {rec} | {akv} | {r['train_sec']:5.1f}s"
        )

    summary = []
    if len(args.seeds) > 1:
        print("-" * 140)
        print(f"Mean across {len(args.seeds)} seeds ({args.seeds}):")
        for arm in args.arms:
            rows = [r for r in results if r["arm"] == arm]
            s = {
                "arm": arm,
                "pos_encoding": rows[0]["pos_encoding"],
                "params": rows[0]["params"],
                "acc_id_pct": round(sum(r["acc_id_pct"] for r in rows) / len(rows), 2),
                "acc_ood_pct": round(sum(r["acc_ood_pct"] for r in rows) / len(rows), 2),
                "kv_id_pct": round(sum(r["kv_id_pct"] for r in rows) / len(rows), 2),
                "needle_kv_pct": round(sum(r["needle_kv_pct"] for r in rows) / len(rows), 2),
                "noise_kv_pct": round(sum(r["noise_kv_pct"] for r in rows) / len(rows), 2),
                "acc_all_recurrent_pct": _avg_opt(rows, "acc_all_recurrent_pct"),
                "acc_all_kv_pct": _avg_opt(rows, "acc_all_kv_pct"),
                "train_sec": round(sum(r["train_sec"] for r in rows) / len(rows), 2),
            }
            summary.append(s)
            rec = f"{s['acc_all_recurrent_pct']:6.1f}%" if s["acc_all_recurrent_pct"] is not None else "    n/a"
            akv = f"{s['acc_all_kv_pct']:6.1f}%" if s["acc_all_kv_pct"] is not None else "    n/a"
            nkv = f"{s['needle_kv_pct']:7.1f}%" if rows[0]["mixer_type"] in ("ark_gdn", "ark_v1") else "     n/a"
            dkv = f"{s['noise_kv_pct']:6.1f}%" if rows[0]["mixer_type"] in ("ark_gdn", "ark_v1") else "    n/a"
            print(
                f"{s['arm']:12s} | mean | {s['pos_encoding']:4s} | "
                f"{s['acc_id_pct']:6.1f}% ({id_floor:4.1f}) | {s['acc_ood_pct']:6.1f}% ({ood_floor:4.1f}) | "
                f"{s['kv_id_pct']:6.1f}% | {nkv} | {dkv} | {rec} | {akv} | {s['train_sec']:5.1f}s"
            )
    print("=" * 140)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        payload = {"seeds": args.seeds, "runs": results, "summary": summary}
        Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
