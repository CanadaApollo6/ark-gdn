import torch

from ark_gdn.cache import PagedArkCache, PagedLayerKV

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32


def test_paged_decode_attention_matches_pytorch_reference() -> None:
    """Triton PagedLayerKV decode matches exact PyTorch fallback with variable per-head lengths."""
    torch.manual_seed(3)
    B, H_q, H_kv, D = 2, 8, 2, 64
    kv = PagedLayerKV(B, H_kv, D, block_size=32, dtype=DTYPE, device=DEVICE, store_log_f=True, initial_blocks=2)

    # Heterogeneous lengths including 0, partial block (13), exact block (32), and multi-block (95)
    lens = torch.tensor([[0, 13], [32, 95]], device=DEVICE, dtype=torch.int32)
    max_n = int(lens.max().item())
    k_pack = torch.randn((B, H_kv, max_n, D), device=DEVICE, dtype=DTYPE)
    v_pack = torch.randn((B, H_kv, max_n, D), device=DEVICE, dtype=DTYPE)
    lf_pack = -torch.rand((B, H_kv, max_n), device=DEVICE, dtype=torch.float32).cumsum(dim=-1) * 0.05
    kv.append_packed_prefill(k_pack, v_pack, lens, log_f_pack=lf_pack)

    # Append 3 more decode steps dynamically (crossing block boundaries)
    for _ in range(3):
        k1 = torch.randn((B, 1, H_kv, D), device=DEVICE, dtype=DTYPE)
        v1 = torch.randn((B, 1, H_kv, D), device=DEVICE, dtype=DTYPE)
        keep = torch.tensor([[[True, False]], [[True, True]]], device=DEVICE)
        lf1 = (lf_pack[:, :, -1:] - 0.1).transpose(1, 2)
        kv.append_decode_step(k1, v1, keep, log_f_cur=lf1)

    q = torch.randn((B, H_q, 1, D), device=DEVICE, dtype=DTYPE)
    lf_q = torch.full((B, H_kv, 1), -5.0, device=DEVICE, dtype=torch.float32)

    o_tri, lse_tri = kv.decode_attention(q, log_f_q=lf_q, use_triton=True)
    o_ref, lse_ref = kv.decode_attention(q, log_f_q=lf_q, use_triton=False)

    assert torch.allclose(o_tri.float(), o_ref.float(), atol=5e-3, rtol=5e-3)
    assert torch.allclose(lse_tri, lse_ref, atol=5e-3, rtol=5e-3)


def test_paged_cache_delivers_real_vram_compression_at_10pct_retention() -> None:
    """Unlike StaticArkCache (100% preallocation), PagedArkCache stays <20% of dense KV at 10% retention."""
    B, L, H_kv, D, T = 2, 8, 4, 64, 4096
    cache = PagedArkCache(L, B, H_kv, D, block_size=32, dtype=DTYPE, device=DEVICE, initial_blocks=4)
    for l in range(L):
        lens = torch.full((B, H_kv), int(0.10 * T), device=DEVICE, dtype=torch.int32)
        k_p = torch.zeros((B, H_kv, int(0.10 * T), D), device=DEVICE, dtype=DTYPE)
        v_p = torch.zeros((B, H_kv, int(0.10 * T), D), device=DEVICE, dtype=DTYPE)
        assert cache.kv_layers[l] is not None
        cache.kv_layers[l].append_packed_prefill(k_p, v_p, lens)
        cache.recurrent_states[l] = torch.zeros((B, H_kv, D, D), device=DEVICE, dtype=torch.float32)
    cache.seq_len = T

    stats = cache.memory_stats()
    assert 0.09 <= stats["retained_fraction"] <= 0.11
    # Allocated KV + FP32 GDN state must be far below dense KV (well under 0.25x at 4K)
    assert stats["compression_vs_dense"] < 0.25, f"expected real compression, got {stats}"
