#!/usr/bin/env python3
"""Benchmark PagedArkCache real VRAM savings and decode speed vs dense 100% KV cache.

Directly addresses goombalab/ark's StaticArkCache limitation (which preallocates 100%
of max_seq_len) by measuring real allocated VRAM and Triton paged decode latency
from 2K to 64K tokens at 10% KV retention on RTX 3090 / Colab GPUs.
"""
from __future__ import annotations

import argparse
import time

import torch

from ark_gdn.block_exit import BlockExitArkCache, BlockExitConfig
from ark_gdn.cache import PagedArkCache
from ark_gdn.gdn_branch import gdn_decode_step


def bench_context(
    seq_len: int,
    *,
    batch_size: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_retention: float,
    decode_steps: int,
    device: torch.device,
) -> dict:
    dtype = torch.bfloat16
    cache = PagedArkCache(
        num_layers=num_layers,
        batch_size=batch_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=32,
        dtype=dtype,
        device=device,
        initial_blocks=4,
    )

    # Populate each layer with ~kv_retention retained entries (heterogeneous per KV head!)
    rng = torch.Generator(device=device).manual_seed(42)
    for l in range(num_layers):
        # Simulate learned head specialization: half the heads retain 1.5x, half retain 0.5x
        head_rates = torch.linspace(0.5, 1.5, num_kv_heads, device=device) * kv_retention
        kv_lens = (head_rates.unsqueeze(0).expand(batch_size, -1) * seq_len).round().to(torch.int32).clamp(0, seq_len)
        max_n = int(kv_lens.max().item())
        k_pack = torch.randn((batch_size, num_kv_heads, max_n, head_dim), device=device, dtype=dtype, generator=rng)
        v_pack = torch.randn((batch_size, num_kv_heads, max_n, head_dim), device=device, dtype=dtype, generator=rng)
        assert cache.kv_layers[l] is not None
        cache.kv_layers[l].append_packed_prefill(k_pack, v_pack, kv_lens)
        cache.recurrent_states[l] = torch.zeros(
            (batch_size, num_kv_heads, head_dim, head_dim), device=device, dtype=torch.float32
        )
    cache.seq_len = seq_len
    stats = cache.memory_stats()

    # Time single-layer combined (GDN update + PagedArkCache decode attention) vs full dense decode attention
    q = torch.randn((batch_size, 1, num_heads, head_dim), device=device, dtype=dtype)
    k = torch.randn((batch_size, 1, num_kv_heads, head_dim), device=device, dtype=dtype)
    v = torch.randn((batch_size, 1, num_kv_heads, head_dim), device=device, dtype=dtype)
    g = -torch.rand((batch_size, 1, num_kv_heads), device=device, dtype=torch.float32) * 0.1
    beta = torch.sigmoid(torch.randn((batch_size, 1, num_kv_heads), device=device, dtype=dtype))
    keep = torch.zeros((batch_size, 1, num_kv_heads), device=device, dtype=torch.bool)
    kv0 = cache.kv_layers[0]
    st0 = cache.recurrent_states[0]
    assert kv0 is not None and isinstance(st0, torch.Tensor)

    # Warmup
    for _ in range(10):
        _, st0 = gdn_decode_step(q, k, v, g, beta, keep, st0)
        kv0.decode_attention(q.transpose(1, 2))
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(decode_steps):
        _, st0 = gdn_decode_step(q, k, v, g, beta, keep, st0)
        kv0.decode_attention(q.transpose(1, 2))
    torch.cuda.synchronize()
    ark_ms = 1000.0 * (time.perf_counter() - t0) / decode_steps

    # Compare against fair GQA dense SDPA at same seq_len and same num_kv_heads
    k_dense = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), device=device, dtype=dtype)
    v_dense = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), device=device, dtype=dtype)
    q_bh = q.transpose(1, 2)
    for _ in range(10):
        torch.nn.functional.scaled_dot_product_attention(q_bh, k_dense, v_dense, enable_gqa=True)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(decode_steps):
        torch.nn.functional.scaled_dot_product_attention(q_bh, k_dense, v_dense, enable_gqa=True)
    torch.cuda.synchronize()
    dense_ms = 1000.0 * (time.perf_counter() - t0) / decode_steps

    del cache, k_dense, v_dense
    torch.cuda.empty_cache()

    return {
        "seq_len": seq_len,
        "retained_pct": 100.0 * stats["retained_fraction"],
        "ark_mib": stats["total_allocated_mib"],
        "dense_mib": stats["dense_kv_mib"],
        "vram_savings_x": stats["dense_kv_mib"] / max(stats["total_allocated_mib"], 1e-6),
        "ark_layer_ms": ark_ms,
        "dense_layer_ms": dense_ms,
        "attn_speedup_x": dense_ms / max(ark_ms, 1e-6),
    }


def bench_block_exit_context(
    seq_len: int,
    *,
    batch_size: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_retention: float,
    decode_steps: int,
    device: torch.device,
) -> dict:
    dtype = torch.bfloat16
    cfg = BlockExitConfig(
        vocab_size=1024,
        hidden_size=num_heads * head_dim,
        intermediate_size=num_heads * head_dim * 2,
        num_hidden_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sink_tokens=4,
        local_window=64,
        block_span=16,
        target_global_kv_budget=kv_retention,
        kv_block_size=32,
    )
    cache = BlockExitArkCache(cfg, batch_size=batch_size, dtype=dtype, device=device, initial_blocks=4)
    evicted_n = max(seq_len - cfg.sink_tokens - cfg.local_window, 0)
    rng = torch.Generator(device=device).manual_seed(42)
    for l in range(num_layers):
        lc = cache.layers[l]
        lc.sink_len = min(cfg.sink_tokens, seq_len)
        lc.ring_count = min(cfg.local_window, max(seq_len - lc.sink_len, 0))
        head_rates = torch.linspace(0.5, 1.5, num_kv_heads, device=device) * kv_retention
        kv_lens = (head_rates.unsqueeze(0).expand(batch_size, -1) * evicted_n).round().to(torch.int32).clamp(0, evicted_n)
        max_n = int(kv_lens.max().item())
        if max_n > 0:
            k_pack = torch.randn((batch_size, num_kv_heads, max_n, head_dim), device=device, dtype=dtype, generator=rng)
            v_pack = torch.randn((batch_size, num_kv_heads, max_n, head_dim), device=device, dtype=dtype, generator=rng)
            lc.global_kv.append_packed_prefill(k_pack, v_pack, kv_lens)
    cache.seq_len = seq_len
    stats = cache.memory_stats()

    # Time single-layer combined (sink+ring base + paged global decode + GDN update) vs fair GQA dense SDPA
    q = torch.randn((batch_size, 1, num_heads, head_dim), device=device, dtype=dtype)
    k = torch.randn((batch_size, 1, num_kv_heads, head_dim), device=device, dtype=dtype)
    v = torch.randn((batch_size, 1, num_kv_heads, head_dim), device=device, dtype=dtype)
    g = -torch.rand((batch_size, 1, num_kv_heads), device=device, dtype=torch.float32) * 0.1
    beta = torch.sigmoid(torch.randn((batch_size, 1, num_kv_heads), device=device, dtype=dtype))
    keep = torch.zeros((batch_size, 1, num_kv_heads), device=device, dtype=torch.bool)
    lc0 = cache.layers[0]
    q_bh = q.transpose(1, 2)
    k_base = torch.cat([lc0.sink_k, lc0.ring_k_exp], dim=2)
    v_base = torch.cat([lc0.sink_v, lc0.ring_v], dim=2)

    for _ in range(10):
        _, lc0.gdn_state = gdn_decode_step(q, k, v, g, beta, keep, lc0.gdn_state)
        torch.nn.functional.scaled_dot_product_attention(q_bh, k_base, v_base, enable_gqa=True)
        lc0.global_kv.decode_attention(q_bh)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(decode_steps):
        _, lc0.gdn_state = gdn_decode_step(q, k, v, g, beta, keep, lc0.gdn_state)
        torch.nn.functional.scaled_dot_product_attention(q_bh, k_base, v_base, enable_gqa=True)
        lc0.global_kv.decode_attention(q_bh)
    torch.cuda.synchronize()
    ark_ms = 1000.0 * (time.perf_counter() - t0) / decode_steps

    k_dense = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), device=device, dtype=dtype)
    v_dense = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), device=device, dtype=dtype)
    for _ in range(10):
        torch.nn.functional.scaled_dot_product_attention(q_bh, k_dense, v_dense, enable_gqa=True)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(decode_steps):
        torch.nn.functional.scaled_dot_product_attention(q_bh, k_dense, v_dense, enable_gqa=True)
    torch.cuda.synchronize()
    dense_ms = 1000.0 * (time.perf_counter() - t0) / decode_steps

    del cache, k_dense, v_dense, k_base, v_base
    torch.cuda.empty_cache()

    return {
        "seq_len": seq_len,
        "retained_pct": 100.0 * stats["global_retained_fraction"],
        "ark_mib": stats["total_allocated_mib"],
        "dense_mib": stats["dense_kv_mib"],
        "vram_savings_x": stats["vram_savings_x"],
        "ark_layer_ms": ark_ms,
        "dense_layer_ms": dense_ms,
        "attn_speedup_x": dense_ms / max(ark_ms, 1e-6),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark PagedArkCache / BlockExitArkCache VRAM and Decode Latency")
    p.add_argument("--cache-type", choices=["paged", "block_exit"], default="paged")
    p.add_argument("--lengths", nargs="+", type=int, default=[2048, 8192, 16384, 32768, 65536])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--layers", type=int, default=28, help="Default matches 2B model (28L, 20Q/4KV, d=128)")
    p.add_argument("--heads", type=int, default=20)
    p.add_argument("--kv-heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--kv-retention", type=float, default=0.10)
    p.add_argument("--decode-steps", type=int, default=50)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "bench_cache_vram.py requires a CUDA GPU"
    bench_fn = bench_block_exit_context if args.cache_type == "block_exit" else bench_context
    label = "BlockExitArkCache" if args.cache_type == "block_exit" else "PagedArkCache"
    lat_note = (
        " (latency = attn+GDN kernels only, excluding eager Python ring/router overhead)"
        if args.cache_type == "block_exit"
        else ""
    )
    lat_col = "Kern ms/L" if args.cache_type == "block_exit" else "Ark ms/L"
    print(
        f"[{label}] GPU: {torch.cuda.get_device_name(0)} | B={args.batch_size} L={args.layers} "
        f"H={args.heads}/{args.kv_heads} D={args.head_dim} | retention={args.kv_retention:.0%}{lat_note}\n"
    )
    print(
        f"{'Context':>8s} | {'Ark-GDN MiB':>11s} | {'Dense MiB':>10s} | {'VRAM Gain':>9s} | "
        f"{lat_col:>9s} | {'Dense ms/L':>10s} | {'Kern Gain':>9s}"
    )
    print("-" * 82)
    for seq_len in args.lengths:
        r = bench_fn(
            seq_len,
            batch_size=args.batch_size,
            num_layers=args.layers,
            num_heads=args.heads,
            num_kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            kv_retention=args.kv_retention,
            decode_steps=args.decode_steps,
            device=device,
        )
        print(
            f"{r['seq_len']:8d} | {r['ark_mib']:11.2f} | {r['dense_mib']:10.2f} | "
            f"{r['vram_savings_x']:8.2f}x | {r['ark_layer_ms']:9.3f} | "
            f"{r['dense_layer_ms']:10.3f} | {r['attn_speedup_x']:8.2f}x"
        )


if __name__ == "__main__":
    main()
