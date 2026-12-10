import json
import math

import pytest
import torch
import torch.nn as nn

from ark_gdn.block_exit import (
    BlockExitArkGDNForCausalLM,
    BlockExitConfig,
    _base_local_sink_attention_prefill,
    _decayed_evicted_count,
)
from ark_gdn.distill import (
    calibrate_block_exit_thresholds,
    convert_hf_to_block_exit_adapter,
    export_side_adapter,
    load_side_adapter,
    stage1_block_exit_transfer,
    stage3_block_exit_kl_recovery,
)
from ark_gdn.layer import RotaryEmbedding

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tiny_block_exit_model(*, seed: int = 7, dtype: torch.dtype = torch.float32) -> BlockExitArkGDNForCausalLM:
    torch.manual_seed(seed)
    cfg = BlockExitConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        rope_theta=10_000.0,
        sink_tokens=4,
        local_window=32,
        block_span=8,
        default_router_threshold=0.5,
        gdn_q_lora_rank=16,
        gdn_k_lora_rank=16,
        gdn_v_lora_rank=8,
        kv_block_size=16,
    )
    model = BlockExitArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=dtype)
    # Use standard Transformer embedding scale (0.02) and non-zero adapter weights so every branch is exercised
    with torch.no_grad():
        nn.init.normal_(model.embed_tokens.weight, std=0.02)
        for blk in model.layers:
            m = blk.mixer
            m.q_rec_lora_b.weight.normal_(0.0, 0.05)
            m.k_rec_lora_b.weight.normal_(0.0, 0.05)
            m.v_rec_lora_b.weight.normal_(0.0, 0.05)
            m.router_proj.weight.normal_(0.0, 0.1)
            m.mass_proj.weight.normal_(0.0, 0.1)
            m.mass_proj.bias.fill_(-0.2)
    return model.eval()


def test_base_local_sink_attention_matches_dense_reference_across_chunks() -> None:
    """Chunked O(T*(S+W)) base attention + win_mid matches exact dense [T, T] masked softmax."""
    torch.manual_seed(3)
    B, H_q, H_kv, T, D = 2, 4, 2, 310, 32
    S, W, B_span = 4, 32, 8
    W_obs = W - B_span
    win_min_d = 4
    G = H_q // H_kv

    q = torch.randn(B, H_q, T, D, device=DEVICE)
    k = torch.randn(B, H_kv, T, D, device=DEVICE)
    v = torch.randn(B, H_kv, T, D, device=DEVICE)

    o_got, lse_got, wmid_got = _base_local_sink_attention_prefill(
        q, k, v, sink_tokens=S, local_window=W, win_min_d=win_min_d, win_obs_w=W_obs, chunk_size=64
    )

    pos = torch.arange(T, device=DEVICE)
    dist = pos.unsqueeze(1) - pos.unsqueeze(0)
    is_sink = pos.unsqueeze(0) < S
    valid = (dist >= 0) & (is_sink | (dist < W))
    k_rep = k.repeat_interleave(G, dim=1)
    v_rep = v.repeat_interleave(G, dim=1)
    sc = (torch.matmul(q, k_rep.transpose(-2, -1)) * (D ** -0.5)).masked_fill(~valid, -math.inf)
    lse_ref = torch.logsumexp(sc, dim=-1)
    p_ref = torch.softmax(sc, dim=-1)
    o_ref = torch.matmul(p_ref, v_rep)

    obs_band = (dist >= win_min_d) & (dist < W_obs) & (~is_sink)
    p_kv = p_ref.view(B, H_kv, G, T, T).mean(dim=2)
    wmid_ref = (p_kv * obs_band.unsqueeze(0).unsqueeze(0).float()).sum(dim=2)

    assert (o_got - o_ref).abs().max().item() < 1e-5
    assert (lse_got - lse_ref).abs().max().item() < 1e-5
    assert (wmid_got - wmid_ref).abs().max().item() < 1e-5


@pytest.mark.parametrize(
    "t_prefill,t_decode",
    [
        (2, 50),   # Prefill ends INSIDE sink prefix (< S=4)
        (14, 42),  # Prefill ends INSIDE initial ring fill (S < T_p < S + W)
        (41, 23),  # Prefill ends MID-BLOCK (T_p - W = 9 inside block 0 [4..11]!)
        (68, 20),  # Multi-block prefill + multi-block decode
    ],
)
def test_block_exit_prefill_plus_decode_matches_full_forward_fp32(t_prefill: int, t_decode: int) -> None:
    """Exact prefill + autoregressive decode parity across sink, ring, mid-block, and multi-block splits."""
    model = _tiny_block_exit_model(seed=17, dtype=torch.float32)
    B = 2
    ids = torch.randint(0, 128, (B, t_prefill + t_decode), device=DEVICE)

    with torch.no_grad():
        full_logits = model(ids, routing_policy="threshold", force_routing="learned")

        cache = model.create_cache(B, dtype=torch.float32, device=DEVICE, initial_blocks=4)
        pre_logits = model(ids[:, :t_prefill], cache=cache, routing_policy="threshold", force_routing="learned")
        dec_steps = []
        for t in range(t_prefill, t_prefill + t_decode):
            dec_steps.append(model(ids[:, t : t + 1], cache=cache, routing_policy="threshold", force_routing="learned"))
        cat_logits = torch.cat([pre_logits, *dec_steps], dim=1)

    max_err = (full_logits - cat_logits).abs().max().item()
    assert max_err < 1e-4, f"Prefill({t_prefill})+Decode({t_decode}) mismatch: max_err={max_err}"


@pytest.mark.parametrize("force_routing", ["learned", "all_kv", "window_only", "no_gdn"])
def test_block_exit_bf16_cuda_prefill_plus_decode_parity(force_routing: str) -> None:
    if DEVICE.type != "cuda":
        pytest.skip("CUDA required for BF16 fla + Triton paged decode parity")
    model = _tiny_block_exit_model(seed=23, dtype=torch.bfloat16)
    B, t_p, t_d = 2, 43, 21  # Mid-block split under BF16 fla + Triton!
    ids = torch.randint(0, 128, (B, t_p + t_d), device=DEVICE)

    full_cache = model.create_cache(B, dtype=torch.bfloat16, device=DEVICE, initial_blocks=4)
    cache = model.create_cache(B, dtype=torch.bfloat16, device=DEVICE, initial_blocks=4)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        full_logits = model(ids, cache=full_cache, routing_policy="threshold", force_routing=force_routing).float()  # type: ignore[arg-type]
        pre = model(ids[:, :t_p], cache=cache, routing_policy="threshold", force_routing=force_routing)  # type: ignore[arg-type]
        decs = [
            model(ids[:, t : t + 1], cache=cache, routing_policy="threshold", force_routing=force_routing)  # type: ignore[arg-type]
            for t in range(t_p, t_p + t_d)
        ]
        cat_logits = torch.cat([pre, *decs], dim=1).float()

    assert torch.isfinite(cat_logits).all()
    rel_l2 = (full_logits - cat_logits).norm().item() / full_logits.norm().clamp_min(1e-6).item()
    kv_exact = all(
        torch.equal(lc_a.global_kv.kv_lens, lc_b.global_kv.kv_lens)
        for lc_a, lc_b in zip(full_cache.layers, cache.layers)
    )
    if force_routing in ("all_kv", "window_only"):
        assert kv_exact, f"BF16 {force_routing} retained KV counts diverged"
        assert rel_l2 < 0.015, f"BF16 parity failed ({force_routing}): rel_l2={rel_l2:.5f}"
    else:
        # In BF16, near-threshold block scores can flip across prefill vs decode rounding;
        # when retained counts match, logits must agree tightly in relative L2.
        tol = 0.02 if kv_exact else 0.15
        assert rel_l2 < tol, f"BF16 parity failed ({force_routing}, kv_exact={kv_exact}): rel_l2={rel_l2:.5f}"


def test_rotary_embedding_device_normalization_does_not_double() -> None:
    """Regression test: passing indexless torch.device('cuda') must not exponentially double cache."""
    if DEVICE.type != "cuda":
        pytest.skip("CUDA required")
    rope = RotaryEmbedding(head_dim=32, max_position_embeddings=256).to(DEVICE)
    for _ in range(10):
        c, s = rope(64, device=torch.device("cuda"))
        assert c.shape == (64, 32) and s.shape == (64, 32)
    assert rope._cached_len == 256


def test_block_exit_side_adapter_hf_frozen_backbone_distill_and_export(tmp_path) -> None:
    """Convert tiny HF Qwen3 -> Block-Exit Side-Adapter: verify 100% frozen backbone, Stage 1+3, calibration, export/reload."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(11)
    hf_cfg = transformers.Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        rope_theta=10_000.0,
        tie_word_embeddings=True,
    )
    dtype = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32
    teacher = transformers.Qwen3ForCausalLM(hf_cfg).to(device=DEVICE, dtype=dtype).eval()
    student = convert_hf_to_block_exit_adapter(
        teacher,
        sink_tokens=4,
        local_window=32,
        block_span=8,
        target_global_kv_budget=0.20,
        gdn_q_lora_rank=16,
        gdn_k_lora_rank=16,
        gdn_v_lora_rank=8,
    )

    # 1. Step-0 exact all_kv parity with teacher
    sample = torch.randint(0, 256, (2, 80), device=DEVICE)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(DEVICE.type == "cuda")):
        t_out = teacher(sample).logits.float()
        s_out = student(sample, force_routing="all_kv").float()
    assert (t_out - s_out).abs().mean().item() < 0.02

    # Snapshot frozen backbone weights before distillation
    backbone_before = {
        n: p.detach().clone()
        for n, p in student.named_parameters()
        if not p.requires_grad
    }
    adapter_before_gdn = student.layers[0].mixer.q_rec_lora_b.weight.detach().clone()
    adapter_before_v = student.layers[0].mixer.v_rec_lora_b.weight.detach().clone()
    adapter_before_alog = student.layers[0].mixer.A_log.detach().clone()

    def batches(n: int, seed: int):
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        for _ in range(n):
            yield torch.randint(0, 256, (2, 80), device=DEVICE, generator=g)

    # 2. Stage 1 + Stage 3 + Threshold Calibration
    m1 = stage1_block_exit_transfer(student, batches(8, 1), lr=5e-3, max_steps=8, amp_dtype=dtype)
    assert m1.steps == 8
    m3 = stage3_block_exit_kl_recovery(
        student, batches(8, 2), teacher=teacher, lr=2e-3, max_steps=4, grad_accum=2, amp_dtype=dtype
    )
    assert m3.steps == 4
    realized = calibrate_block_exit_thresholds(student, batches(4, 3), target_global_kv_budget=0.20, amp_dtype=dtype)
    assert 0.05 <= realized <= 0.45

    # 3. Verify 100% of backbone weights remained BIT-IDENTICAL and adapter weights updated!
    for n, p in student.named_parameters():
        if n in backbone_before:
            assert torch.equal(p.detach(), backbone_before[n]), f"Frozen backbone weight mutated: {n}"
    assert (student.layers[0].mixer.q_rec_lora_b.weight - adapter_before_gdn).abs().max().item() > 0.0
    assert (student.layers[0].mixer.v_rec_lora_b.weight - adapter_before_v).abs().max().item() > 0.0
    assert (student.layers[0].mixer.A_log - adapter_before_alog).abs().max().item() > 0.0

    # 4. Export ONLY the lightweight side-adapter and reload onto a fresh converted copy!
    ad_dir = export_side_adapter(student, tmp_path / "side_adapter", weight_dtype=torch.float32, base_model_id="tiny-qwen3")
    meta = json.loads((ad_dir / "adapter_config.json").read_text())
    assert meta["adapter_type"] == "block_exit_ark_gdn"
    assert meta["m3tis_adapter_version"] == 2
    assert meta["base_model_id"] == "tiny-qwen3"

    fresh = convert_hf_to_block_exit_adapter(
        teacher,
        sink_tokens=4,
        local_window=32,
        block_span=8,
        target_global_kv_budget=0.20,
        gdn_q_lora_rank=16,
        gdn_k_lora_rank=16,
        gdn_v_lora_rank=8,
    )
    load_side_adapter(fresh, ad_dir)
    student.eval()
    fresh.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(DEVICE.type == "cuda")):
        a = student(sample, routing_policy="threshold", force_routing="learned").float()
        b = fresh(sample, routing_policy="threshold", force_routing="learned").float()
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_block_exit_cache_memory_compression_at_4k() -> None:
    """BlockExitArkCache allocates dynamically and compresses real memory > 4x vs dense at T=4096."""
    cfg = BlockExitConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        max_position_embeddings=8192,
        sink_tokens=4,
        local_window=64,
        block_span=16,
        target_global_kv_budget=0.10,
        kv_block_size=32,
    )
    dtype = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32
    model = BlockExitArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=dtype).eval()
    ids = torch.randint(0, 128, (2, 4096), device=DEVICE)
    cache = model.create_cache(2, dtype=dtype, device=DEVICE, initial_blocks=4)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(DEVICE.type == "cuda")):
        _ = model(ids, cache=cache, routing_policy="topk", global_kv_budget=0.10)
    stats = cache.memory_stats()
    assert stats["seq_len"] == 4096.0
    assert stats["vram_savings_x"] > 4.0, f"Expected >4x compression at 4K, got {stats}"
    assert 0.08 <= stats["global_retained_fraction"] <= 0.14


def test_decayed_evicted_count_matches_sequential_and_saturates() -> None:
    """Chunked _decayed_evicted_count matches step-by-step recurrence without overflow and stays bounded."""
    torch.manual_seed(11)
    B, T, H = 2, 173, 4
    # Span both very slow decay (-0.002) and extreme fast decay (-45.0)
    g = (-torch.tensor([0.002, 0.05, 0.5, 45.0], device=DEVICE).view(1, 1, H) * torch.rand(B, T, H, device=DEVICE)).requires_grad_(True)
    u = (torch.rand(B, T, H, device=DEVICE) > 0.2).float()

    d_chunk, d_final = _decayed_evicted_count(g, u, chunk_size=32)
    d_chunk.sum().backward()
    assert g.grad is not None and torch.isfinite(g.grad).all()

    ref = torch.zeros((B, H, T), device=DEVICE, dtype=torch.float32)
    cur = torch.zeros((B, H), device=DEVICE, dtype=torch.float32)
    for t in range(T):
        cur = cur * torch.exp(g[:, t, :].clamp(min=-80.0)) + u[:, t, :]
        ref[:, :, t] = cur

    assert torch.isfinite(d_chunk).all()
    assert torch.allclose(d_chunk, ref, atol=1e-4, rtol=1e-5)
    assert torch.allclose(d_final, ref[:, :, -1], atol=1e-4, rtol=1e-5)
    # Fast-decay head (h=3) stays bounded near <= 1.0 even after 173 steps
    assert d_final[:, 3].max().item() < 1.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for mixed BF16/FP32 check")
def test_mixed_dtype_inference_without_autocast() -> None:
    """BF16 backbone + FP32 side-adapter runs cleanly on CUDA even when caller omits autocast."""
    model = _tiny_block_exit_model(seed=19, dtype=torch.bfloat16)
    for p in model.freeze_backbone():
        p.data = p.data.float()
    model.eval()

    ids = torch.randint(0, 128, (1, 96), device=DEVICE)
    cache = model.create_cache(1, dtype=torch.bfloat16, device=DEVICE)
    with torch.no_grad():
        logits_p = model(ids[:, :80], cache=cache, routing_policy="threshold")
        logits_d = model(ids[:, 80:81], cache=cache, routing_policy="threshold")
    assert torch.isfinite(logits_p).all()
    assert torch.isfinite(logits_d).all()


def test_block_exit_guards_decode_policy_stage1_empty_drop_and_config_mismatch(tmp_path) -> None:
    """Verify API guards: cached topk decode raises, Stage 1 with zero dropped blocks stays finite, adapter config mismatch raises."""
    model = _tiny_block_exit_model(seed=23, dtype=torch.float32)
    ids = torch.randint(0, 128, (1, 44), device=DEVICE)

    # 1. Single-token cached decode must reject routing_policy='topk' instead of silently ignoring it
    cache = model.create_cache(1, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        _ = model(ids[:, :40], cache=cache, routing_policy="threshold")
    with pytest.raises(ValueError, match="routing_policy='threshold'"):
        model(ids[:, 40:41], cache=cache, routing_policy="topk")

    # 2. Stage 1 with T = S + W + block_span (only 1 decided block, k_blks = 1 -> 0 dropped blocks) must stay finite
    T_one_blk = model.config.sink_tokens + model.config.local_window + model.config.block_span
    short_batch = torch.randint(0, 128, (1, T_one_blk), device=DEVICE)
    m1 = stage1_block_exit_transfer(model, [short_batch], lr=1e-3, max_steps=1)
    assert math.isfinite(m1.end_loss)

    # 3. load_side_adapter must reject a config mismatch in sink_tokens / local_window / block_span
    ad_dir = export_side_adapter(model, tmp_path / "ad_guard", weight_dtype=torch.float32)
    wrong_cfg = BlockExitConfig(**{**model.config.to_dict(), "block_span": 4})
    wrong_model = BlockExitArkGDNForCausalLM(wrong_cfg).to(DEVICE)
    with pytest.raises(ValueError, match="block_span"):
        load_side_adapter(wrong_model, ad_dir)


def test_block_exit_gradient_checkpointing_matches_exact_grads() -> None:
    """Gradient checkpointing produces identical logits and adapter gradients even when backbone & embeddings are frozen."""
    m_ref = _tiny_block_exit_model(seed=31, dtype=torch.float32)
    m_ckpt = _tiny_block_exit_model(seed=31, dtype=torch.float32)
    m_ref.freeze_backbone()
    m_ckpt.freeze_backbone()
    m_ckpt.set_gradient_checkpointing(True)
    m_ref.train()
    m_ckpt.train()

    ids = torch.randint(0, 128, (2, 72), device=DEVICE)
    out_ref = m_ref(ids, routing_policy="topk", global_kv_budget=0.20, force_routing="learned")
    out_ckpt = m_ckpt(ids, routing_policy="topk", global_kv_budget=0.20, force_routing="learned")
    assert torch.allclose(out_ref, out_ckpt, atol=1e-5, rtol=1e-5)

    out_ref.pow(2).mean().backward()
    out_ckpt.pow(2).mean().backward()

    checked = 0
    for (n, p_ref), (_, p_ckpt) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
        if not p_ref.requires_grad:
            assert p_ref.grad is None and p_ckpt.grad is None
            continue
        if p_ref.grad is None:
            assert p_ckpt.grad is None
            continue
        assert p_ckpt.grad is not None, f"Missing checkpointed grad for {n}"
        assert torch.allclose(p_ref.grad, p_ckpt.grad, atol=1e-5, rtol=1e-4), (
            f"Grad mismatch on {n}: max={(p_ref.grad - p_ckpt.grad).abs().max().item():.2e}"
        )
        checked += 1
    assert checked >= 12


def test_stage1_and_stage3_callbacks_and_resume_start_step(tmp_path) -> None:
    """Verify start_step skip/resume, on_step_end callbacks, and atomic checkpoint overwrite."""
    model = _tiny_block_exit_model(seed=37, dtype=torch.float32)
    batches = [torch.randint(0, 128, (1, 64), device=DEVICE) for _ in range(10)]

    s1_steps: list[int] = []
    batch_iter = iter(batches)
    m1 = stage1_block_exit_transfer(
        model, batch_iter, lr=2e-3, max_steps=3, start_step=1, on_step_end=lambda s, _: s1_steps.append(s)
    )
    assert m1.steps == 2 and s1_steps == [2, 3]
    # Verify Stage 1 pulled exactly (max_steps - start_step) = 2 batches, leaving 8 untouched
    assert sum(1 for _ in batch_iter) == 8

    # start_step >= max_steps is a clean no-op
    m1_done = stage1_block_exit_transfer(model, batches, max_steps=3, start_step=3)
    assert m1_done.steps == 0

    s3_steps: list[int] = []
    m3 = stage3_block_exit_kl_recovery(
        model, batches, teacher=None, lr=1e-3, max_steps=4, grad_accum=1, start_step=2,
        on_step_end=lambda s, _: s3_steps.append(s),
    )
    assert m3.steps == 2 and s3_steps == [3, 4]

    # Atomic export overwrites cleanly with no leftover .tmp files
    ad_dir = export_side_adapter(model, tmp_path / "atomic_ad", weight_dtype=torch.float32)
    ad_dir = export_side_adapter(model, tmp_path / "atomic_ad", weight_dtype=torch.float32)
    assert not list(ad_dir.glob("*.tmp"))
    load_side_adapter(model, ad_dir)


def test_distill_side_adapter_hf_stream_resume_skip_and_state_validation() -> None:
    """Verify HF stream token skipping prevents replay on resume and mismatched resume settings raise."""
    import importlib.util
    from collections import deque
    import itertools
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "distill_side_adapter",
        Path(__file__).resolve().parents[1] / "scripts" / "distill_side_adapter.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Simulate uninterrupted Stage 1 (2 steps x B=1 x T=4) + Stage 3 (3 steps x ga=2 x B=1 x T=6)
    tok_full = iter(range(10_000))
    s1_full = mod.stream_token_batches(tok_full, 4, 1)
    s3_full = mod.stream_token_batches(tok_full, 6, 1)
    full_s1 = [next(s1_full) for _ in range(2)]
    full_s3 = [next(s3_full) for _ in range(6)]

    # Resume after s1_start=2, s3_start=1 (grad_accum=2 -> 2 micro-batches = 12 tokens already done)
    tok_res = iter(range(10_000))
    deque(itertools.islice(tok_res, 2 * 1 * 4), maxlen=0)
    s3_res = mod.stream_token_batches(tok_res, 6, 1, skip_tokens=1 * 2 * 1 * 6)
    res_s3 = [next(s3_res) for _ in range(4)]
    assert all(torch.equal(a, b) for a, b in zip(full_s3[2:], res_s3))

    # 1b. Verify BOS-prefixed stream skipping consumes (seq_len - 1) body tokens per sequence
    tok_bos_full = iter(range(100, 10_000))
    bos_s1 = mod.stream_token_batches(tok_bos_full, 4, 1, bos_token_id=2)
    bos_s3 = mod.stream_token_batches(tok_bos_full, 6, 1, bos_token_id=2)
    b_full_s1 = [next(bos_s1) for _ in range(2)]
    b_full_s3 = [next(bos_s3) for _ in range(4)]
    assert all(int(x[0, 0].item()) == 2 and x.shape == (1, 4) for x in b_full_s1)
    assert all(int(x[0, 0].item()) == 2 and x.shape == (1, 6) for x in b_full_s3)

    tok_bos_res = iter(range(100, 10_000))
    deque(itertools.islice(tok_bos_res, 2 * 1 * 3), maxlen=0)
    bos_s3_res = mod.stream_token_batches(tok_bos_res, 6, 1, skip_tokens=1 * 2 * 1 * 5, bos_token_id=2)
    b_res_s3 = [next(bos_s3_res) for _ in range(2)]
    assert all(torch.equal(a, b) for a, b in zip(b_full_s3[2:], b_res_s3))

    # 2. Resume state validation rejects changed niah_mix_prob / seq_len / stage3_seq_len / kv_budget / batch_size / grad_accum
    saved = {
        "teacher_model": "Qwen/Qwen3-1.7B",
        "seq_len": 1024,
        "stage3_seq_len": 2048,
        "niah_mix_prob": 0.0,
        "kv_budget": 0.10,
        "batch_size": 1,
        "grad_accum": 4,
    }
    base_kw = dict(
        model_id="Qwen/Qwen3-1.7B", seq_len=1024, stage3_seq_len=2048,
        niah_mix_prob=0.0, kv_budget=0.10, batch_size=1, grad_accum=4,
    )
    mod._validate_resume_state(saved, **base_kw)
    for bad_kw in (
        {"niah_mix_prob": 0.10},
        {"seq_len": 512},
        {"stage3_seq_len": 4096},
        {"kv_budget": 0.15},
        {"batch_size": 2},
        {"grad_accum": 8},
        {"model_id": "Qwen/Qwen3-4B"},
    ):
        kw = dict(base_kw)
        kw.update(bad_kw)
        with pytest.raises(ValueError, match="mismatch"):
            mod._validate_resume_state(saved, **kw)


def test_gemma3_hybrid_conversion_step0_parity_and_pipeline(tmp_path) -> None:
    """Gemma 3 (5:1 sliding/global, +1 RMSNorm, sqrt(H) embed scale, 4 norms, GeGLU, split linear RoPE) parity & pipeline."""
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    torch.manual_seed(42)
    gcfg = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        query_pre_attn_scalar=48,  # intentionally != head_dim to verify attn_scale wiring
        sliding_window=16,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1_000_000.0},
        },
        hidden_activation="gelu_pytorch_tanh",
        tie_word_embeddings=True,
    )
    hf_teacher = Gemma3ForCausalLM(gcfg).to(DEVICE).eval()
    # Perturb Gemma3RMSNorm weights away from 0 so 1.0 + weight is genuinely exercised
    with torch.no_grad():
        for m in hf_teacher.modules():
            if type(m).__name__ == "Gemma3RMSNorm":
                m.weight.normal_(0.0, 0.1)

    student = convert_hf_to_block_exit_adapter(
        hf_teacher,
        sink_tokens=4,
        local_window=24,
        block_span=8,
        target_global_kv_budget=0.25,
        gdn_q_lora_rank=16,
        gdn_k_lora_rank=16,
        gdn_v_lora_rank=8,
        kv_block_size=8,
    )
    student.eval()

    # Only the 1 global layer carries side-adapter parameters; 5 sliding layers have zero adapter params
    assert sum(1 for blk in student.layers if blk.mixer.is_sliding_only) == 5
    assert sum(1 for blk in student.layers if not blk.mixer.is_sliding_only) == 1
    ad_keys = student.adapter_state_dict()
    assert ad_keys and all(k.startswith("layers.5.mixer.") for k in ad_keys)

    # 1. Step-0 exact all_kv parity over T = 64 > sliding_window (16), plus last_only=True match
    ids = torch.randint(0, 256, (1, 64), device=DEVICE)
    with torch.no_grad():
        t_logits = hf_teacher(ids).logits
        s_logits = student(ids, force_routing="all_kv")
        s_last = student(ids, force_routing="all_kv", last_only=True)
    max_diff = (t_logits - s_logits).abs().max().item()
    assert max_diff < 1e-4, f"Gemma 3 step-0 all_kv parity mismatch: max_diff={max_diff:.2e}"
    assert s_last.shape == (1, 1, 256) and torch.allclose(s_last, s_logits[:, -1:, :], atol=1e-6)

    # 2. Exact prefill == autoregressive decode parity across both sliding-window and Block-Exit layers
    prompt_len = 52
    with torch.no_grad():
        full_logits = student(ids, routing_policy="threshold", force_routing="learned")
        cache = student.create_cache(1, dtype=torch.float32, device=DEVICE, initial_blocks=4)
        pre_logits = student(ids[:, :prompt_len], cache=cache, routing_policy="threshold", force_routing="learned")
        dec_steps = [pre_logits]
        for t in range(prompt_len, ids.shape[1]):
            dec_steps.append(student(ids[:, t : t + 1], cache=cache, routing_policy="threshold", force_routing="learned"))
        stream_logits = torch.cat(dec_steps, dim=1)
    parity_diff = (full_logits - stream_logits).abs().max().item()
    assert parity_diff < 1e-4, f"Gemma 3 prefill vs decode parity mismatch: max_diff={parity_diff:.2e}"

    stats = cache.memory_stats()
    assert stats["seq_len"] == 64.0 and stats["dense_kv_mib"] > 0.0

    # 3. Full Stage 1 -> Stage 3 (with gradient checkpointing) -> Calibrate -> Export/Reload
    batches = [torch.randint(0, 256, (1, 64), device=DEVICE) for _ in range(4)]
    m1 = stage1_block_exit_transfer(student, batches, lr=2e-3, max_steps=2)
    assert math.isfinite(m1.end_loss)

    student.set_gradient_checkpointing(True)
    m3 = stage3_block_exit_kl_recovery(student, batches, teacher=None, lr=1e-3, max_steps=2, grad_accum=1)
    student.set_gradient_checkpointing(False)
    assert math.isfinite(m3.end_loss)

    realized = calibrate_block_exit_thresholds(student, batches[:2], target_global_kv_budget=0.25)
    assert 0.0 <= realized <= 1.0

    ad_dir = export_side_adapter(student, tmp_path / "gemma3_ad", weight_dtype=torch.float32)
    student2 = convert_hf_to_block_exit_adapter(
        hf_teacher,
        sink_tokens=4,
        local_window=24,
        block_span=8,
        target_global_kv_budget=0.25,
        gdn_q_lora_rank=16,
        gdn_k_lora_rank=16,
        gdn_v_lora_rank=8,
        kv_block_size=8,
    )
    load_side_adapter(student2, ad_dir)
    student.eval()
    student2.eval()
    with torch.no_grad():
        assert torch.allclose(
            student(ids, routing_policy="threshold"),
            student2(ids, routing_policy="threshold"),
            atol=1e-5,
            rtol=1e-5,
        )


def test_gemma3_conditional_generation_unwrap_and_softcap_guard() -> None:
    """Verify multimodal Gemma3ForConditionalGeneration text-tower unwrapping and softcap guard."""
    from transformers import Gemma3Config, Gemma3ForCausalLM, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig

    torch.manual_seed(43)
    tcfg = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=16,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1_000_000.0},
        },
        hidden_activation="gelu_pytorch_tanh",
        tie_word_embeddings=True,
    )
    vcfg = SiglipVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, image_size=14, patch_size=14
    )
    mm_teacher = Gemma3ForConditionalGeneration(Gemma3Config(text_config=tcfg, vision_config=vcfg, mm_tokens_per_image=1)).to(DEVICE).eval()
    student = convert_hf_to_block_exit_adapter(
        mm_teacher,
        sink_tokens=4,
        local_window=24,
        block_span=8,
        gdn_q_lora_rank=16,
        gdn_k_lora_rank=16,
        gdn_v_lora_rank=8,
    ).eval()

    ids = torch.randint(0, 256, (1, 48), device=DEVICE)
    with torch.no_grad():
        max_diff = (mm_teacher(ids).logits - student(ids, force_routing="all_kv")).abs().max().item()
    assert max_diff < 1e-4, f"Gemma3ForConditionalGeneration step-0 mismatch: max_diff={max_diff:.2e}"

    # Softcapping guard (e.g. Gemma 2) must raise clearly instead of silently diverging
    softcap_cfg = Gemma3TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        attn_logit_softcapping=50.0,
    )
    softcap_model = Gemma3ForCausalLM(softcap_cfg).to(DEVICE).eval()
    with pytest.raises(ValueError, match="softcapping"):
        convert_hf_to_block_exit_adapter(softcap_model)


def test_mix_synthetic_retrieval_early_depth_and_multi_needle() -> None:
    """Multi-needle retrieval mixing covers early depths (< 0.08*T) and never emits orphan recalls."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "distill_side_adapter", Path(__file__).resolve().parents[1] / "scripts" / "distill_side_adapter.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class ByteTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(text.encode("ascii"))

        def decode(self, ids: list[int]) -> str:
            return bytes(ids).decode("ascii", errors="ignore")

    tok = ByteTok()
    T = 4096
    raw = [torch.full((1, T), ord("."), dtype=torch.long) for _ in range(30)]
    mixed = list(mod.mix_synthetic_retrieval(iter(raw), tok, prob=1.0, min_distance=80, max_needles=3, chain_prob=0.0, seed=7))
    saw_early = False
    saw_multi = False
    for batch in mixed:
        txt = tok.decode(batch[0].tolist())
        rec_positions = []
        idx = 0
        recs: dict[str, str] = {}
        while True:
            pos = txt.find("[RECORD] Entry ", idx)
            if pos == -1:
                break
            rec_positions.append(pos)
            key = txt[pos + 15 : pos + 19]
            val = txt[pos + 28 : pos + 32]
            recs[key] = val
            idx = pos + 1
        assert recs, "expected at least one [RECORD]"
        if min(rec_positions) < int(0.08 * T):
            saw_early = True
        if len(recs) >= 2:
            saw_multi = True
        l_idx = 0
        n_lookups = 0
        while True:
            pos = txt.find("[LOOKUP] Entry ", l_idx)
            if pos == -1:
                break
            n_lookups += 1
            key = txt[pos + 15 : pos + 19]
            val = txt[pos + 28 : pos + 32]
            assert recs.get(key) == val, f"orphan or mismatched lookup: {key}={val} vs {recs}"
            l_idx = pos + 1
        assert n_lookups >= 1
    assert saw_early, "expected early-depth (< 0.08*T) needle placements"
    assert saw_multi, "expected multi-needle placements with max_needles=3"


def test_share_backbone_zero_copy_qwen3_and_gemma3() -> None:
    """share_backbone=True reuses frozen projections in-place with zero double-scaling on Gemma 3."""
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(11)
    qcfg = Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=False,
    )
    qt = Qwen3ForCausalLM(qcfg).to(DEVICE).eval()
    qs = convert_hf_to_block_exit_adapter(
        qt, sink_tokens=4, local_window=24, block_span=8,
        gdn_q_lora_rank=16, gdn_k_lora_rank=16, gdn_v_lora_rank=8, share_backbone=True,
    ).eval()
    assert qs.layers[0].mixer.q_proj is qt.model.layers[0].self_attn.q_proj
    assert qs.layers[0].mlp is qt.model.layers[0].mlp
    assert qs.embed_tokens.weight.data_ptr() == qt.model.embed_tokens.weight.data_ptr()
    ids = torch.randint(0, 256, (1, 48), device=DEVICE)
    with torch.no_grad():
        assert (qt(ids).logits - qs(ids, force_routing="all_kv")).abs().max().item() < 1e-4

    gcfg = Gemma3TextConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1_000_000.0},
        },
        hidden_activation="gelu_pytorch_tanh", tie_word_embeddings=True,
    )
    gt = Gemma3ForCausalLM(gcfg).to(DEVICE).eval()
    gs = convert_hf_to_block_exit_adapter(
        gt, sink_tokens=4, local_window=24, block_span=8,
        gdn_q_lora_rank=16, gdn_k_lora_rank=16, gdn_v_lora_rank=8, share_backbone=True,
    ).eval()
    assert gs.embed_tokens.weight.data_ptr() == gt.model.embed_tokens.weight.data_ptr()
    with torch.no_grad():
        max_d = (gt(ids).logits - gs(ids, force_routing="all_kv")).abs().max().item()
    assert max_d < 1e-4, f"Gemma 3 share_backbone step-0 mismatch (double embed scale?): {max_d:.2e}"


def test_mix_synthetic_retrieval_single_mention_chains_and_no_leakage() -> None:
    """chain_prob=1.0 injects spaced 3-hop single-mention alias chains with zero eval-template leakage."""
    import importlib.util
    import re
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "distill_side_adapter", Path(__file__).resolve().parents[1] / "scripts" / "distill_side_adapter.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class ByteTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(text.encode("ascii"))

        def decode(self, ids: list[int]) -> str:
            return bytes(ids).decode("ascii", errors="ignore")

    tok = ByteTok()
    T = 1024
    raw = [torch.full((1, T), ord("."), dtype=torch.long) for _ in range(24)]
    mixed = list(mod.mix_synthetic_retrieval(iter(raw), tok, prob=1.0, min_distance=80, max_needles=3, chain_prob=1.0, seed=19))
    forbidden = ("TRACE", "REGISTRY", "passkey", "VAR_", "NODE_", "REG_", "SLOT_")
    chains_checked = 0
    for batch in mixed:
        txt = tok.decode(batch[0].tolist())
        for bad in forbidden:
            assert bad not in txt, f"Eval template leaked into synthetic train batch: {bad!r}"
        # Find the 4 injected lines (3 hops + 1 tail eval)
        lines = [(m.start(), m.group(1)) for m in re.finditer(r"\n([^\n]+)\n", txt)]
        assert len(lines) == 4, f"Expected 3 hops + 1 recall, got {lines}"
        positions = [p for p, _ in lines]
        for p0, p1 in zip(positions, positions[1:]):
            assert p1 - p0 >= 80, f"Hop spacing {p1 - p0} < min_distance=80 in {lines}"
        chains_checked += 1
    assert chains_checked == 24


def test_router_sem_scale_roundtrip_and_legacy_compat(tmp_path) -> None:
    """export_side_adapter persists V3 router fields; legacy v1 configs restore tanh / 0.4 / hnov=0."""
    m = _tiny_block_exit_model(seed=13)
    assert m.config.router_sem_mode == "zscore"
    assert m.config.router_sem_scale == 0.6
    assert m.config.router_hnov_scale == 0.5
    out_dir = export_side_adapter(m, tmp_path / "new_v1", weight_dtype=torch.float32)
    meta = json.loads((out_dir / "adapter_config.json").read_text())
    assert meta["router_sem_mode"] == "zscore"
    assert meta["router_sem_scale"] == 0.6
    assert meta["router_hnov_scale"] == 0.5

    # Loading into a model with different initial router fields restores the exported values
    m2 = _tiny_block_exit_model(seed=14)
    m2.config.router_sem_mode = "tanh"
    m2.config.router_sem_scale = 0.9
    m2.config.router_hnov_scale = 0.0
    load_side_adapter(m2, out_dir)
    assert m2.config.router_sem_mode == "zscore"
    assert m2.config.router_sem_scale == 0.6
    assert m2.config.router_hnov_scale == 0.5
    assert m2.layers[0].mixer.config.router_hnov_scale == 0.5

    # Removing V3 fields simulates legacy v1 exports -> restores tanh / 0.4 / hnov=0.0 cleanly
    for k in ("router_sem_mode", "router_sem_scale", "router_hnov_scale"):
        meta.pop(k, None)
    (out_dir / "adapter_config.json").write_text(json.dumps(meta))
    m3 = _tiny_block_exit_model(seed=15)
    load_side_adapter(m3, out_dir)
    assert m3.config.router_sem_mode == "tanh"
    assert m3.config.router_sem_scale == 0.4
    assert m3.config.router_hnov_scale == 0.0
    assert m3.layers[0].mixer.config.router_sem_mode == "tanh"
    # Re-exporting a legacy tanh/0.4/0.0 adapter writes m3tis_adapter_version == 1
    leg_dir = export_side_adapter(m3, tmp_path / "leg_v1", weight_dtype=torch.float32)
    assert json.loads((leg_dir / "adapter_config.json").read_text())["m3tis_adapter_version"] == 1


def test_stage1_router_zscore_centered_bce_converges() -> None:
    """Shift-invariant centered BCE + causal z_rp trains router_proj cleanly with bounded stat weights."""
    m = _tiny_block_exit_model(seed=21, dtype=torch.float32)
    with torch.no_grad():
        for blk in m.layers:
            blk.mixer.router_proj.weight.zero_()
            blk.mixer.router_proj.bias.zero_()
    torch.manual_seed(22)
    b0 = torch.randint(0, m.config.vocab_size, (1, 128), device=DEVICE)
    batches = [b0] * 12
    metrics = stage1_block_exit_transfer(m, batches, lr=4e-3, max_steps=12)
    assert math.isfinite(metrics.end_loss)
    assert metrics.end_loss < metrics.start_loss

    m.eval()
    with torch.no_grad():
        x = m._embed(b0)
        for blk in m.layers:
            assert float(blk.mixer.router_proj.weight.norm().item()) > 0.0
            ws = blk.mixer.router_stat_weights
            assert float(ws[:, 0].min().item()) >= 0.3 - 1e-6 and float(ws[:, 0].max().item()) <= 2.0 + 1e-6
            assert float(ws[:, 1:].min().item()) >= 0.0 and float(ws[:, 1:].max().item()) <= 1.5 + 1e-6
            h = blk.attn_norm(x)
            raw_rp = blk.mixer.router_proj(h).float()
            assert torch.isfinite(raw_rp).all()
            assert float(raw_rp.std().item()) > 1e-4
            x = blk(x, rotary=m.rotary, force_routing="all_kv")


def test_qwen35_moe_hybrid_step0_parity_streaming_and_pipeline(tmp_path) -> None:
    """Qwen3.5 MoE / Ornith (3:1 native GDN + gated partial-RoPE full attn, +1 RMSNorm, MoE) parity & pipeline."""
    from transformers import AutoModelForImageTextToText
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig

    torch.manual_seed(71)
    tcfg = Qwen3_5MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
        tie_word_embeddings=False,
    )
    vcfg = {"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64}
    hf_teacher = AutoModelForImageTextToText.from_config(
        Qwen3_5MoeConfig(text_config=tcfg.to_dict(), vision_config=vcfg)
    ).to(DEVICE).eval()
    # Perturb zero-centered Qwen3_5MoeRMSNorm weights away from 0 so 1.0 + weight is genuinely exercised
    with torch.no_grad():
        for mod in hf_teacher.modules():
            if type(mod).__name__ == "Qwen3_5MoeRMSNorm":
                mod.weight.normal_(0.0, 0.1)

    teacher_snapshot = {k: v.detach().clone() for k, v in hf_teacher.named_parameters()}

    student = convert_hf_to_block_exit_adapter(
        hf_teacher,
        sink_tokens=4,
        local_window=24,
        block_span=8,
        target_global_kv_budget=0.25,
        gdn_q_lora_rank=16,
        gdn_k_lora_rank=16,
        gdn_v_lora_rank=8,
        kv_block_size=8,
    )
    student.eval()

    assert student.config.rotary_dim == 8
    assert student.config.attn_output_gate is True
    assert student.config.layer_types == ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    assert sum(1 for blk in student.layers if blk.mixer.is_native_recurrent) == 3
    assert sum(1 for blk in student.layers if blk.mixer.is_adapted) == 1

    # Only layer 3 (full_attention) carries trainable/exported side-adapter params; zero native GDN A_log/dt_bias leak
    ad_keys = student.adapter_state_dict()
    assert ad_keys and all(k.startswith("layers.3.mixer.") for k in ad_keys)
    trainable_names = [n for n, p in student.named_parameters() if p.requires_grad]
    assert trainable_names and all(n.startswith("layers.3.mixer.") for n in trainable_names)
    assert not any("native_recurrent" in n for n in trainable_names)

    # 1. Step-0 exact all_kv parity vs untouched HF Qwen3_5MoeForConditionalGeneration
    ids = torch.randint(0, 256, (1, 64), device=DEVICE)
    with torch.no_grad():
        t_logits = hf_teacher(ids).logits
        s_logits = student(ids, force_routing="all_kv")
        s_last = student(ids, force_routing="all_kv", last_only=True)
    max_diff = (t_logits - s_logits).abs().max().item()
    assert max_diff < 1e-4, f"Qwen3.5 MoE step-0 all_kv parity mismatch: max_diff={max_diff:.2e}"
    assert s_last.shape == (1, 1, 256) and torch.allclose(s_last, s_logits[:, -1:, :], atol=1e-6)

    # 2. Exact FP32 prefill == autoregressive decode streaming parity across native GDN + Block-Exit eviction
    prompt_len = 48
    with torch.no_grad():
        full_logits = student(ids, routing_policy="threshold", force_routing="learned")
        cache = student.create_cache(1, dtype=torch.float32, device=DEVICE, initial_blocks=4)
        assert cache.hf_cache is not None
        pre_logits = student(ids[:, :prompt_len], cache=cache, routing_policy="threshold", force_routing="learned")
        dec_steps = [pre_logits]
        for t in range(prompt_len, ids.shape[1]):
            dec_steps.append(student(ids[:, t : t + 1], cache=cache, routing_policy="threshold", force_routing="learned"))
        stream_logits = torch.cat(dec_steps, dim=1)
    parity_diff = (full_logits - stream_logits).abs().max().item()
    # HF's own fla Triton chunked-vs-recurrent linear_attention has ~1e-4 TF32 drift on CUDA
    assert parity_diff < 5e-4, f"Qwen3.5 MoE prefill vs decode parity mismatch: max_diff={parity_diff:.2e}"

    # Verify the adapted full_attention layer (layer 3) itself has strict < 1e-4 prefill == decode parity
    h3 = torch.randn(1, 64, 64, device=DEVICE, dtype=torch.float32)
    with torch.no_grad():
        c3 = student.create_cache(1, dtype=torch.float32, device=DEVICE, initial_blocks=4)
        o_full = student.layers[3].mixer(h3, rotary=student.rotary, routing_policy="threshold", force_routing="learned")
        o_pre = student.layers[3].mixer(
            h3[:, :prompt_len], rotary=student.rotary, cache=c3, routing_policy="threshold", force_routing="learned"
        )
        c3.seq_len = prompt_len
        o_dec = [o_pre]
        for t in range(prompt_len, 64):
            o_dec.append(
                student.layers[3].mixer(
                    h3[:, t : t + 1], rotary=student.rotary, cache=c3, routing_policy="threshold", force_routing="learned"
                )
            )
            c3.seq_len += 1
        o_stream = torch.cat(o_dec, dim=1)
    l3_diff = (o_full - o_stream).abs().max().item()
    assert l3_diff < 1e-4, f"Adapted Qwen3.5 full_attention layer prefill vs decode mismatch: max_diff={l3_diff:.2e}"

    stats = cache.memory_stats()
    assert stats["seq_len"] == 64.0
    assert stats["native_recurrent_state_mib"] > 0.0
    assert stats["dense_kv_mib"] > 0.0
    assert stats["total_allocated_mib"] > 0.0

    # 3. Full Stage 1 -> Stage 3 (with gradient checkpointing) -> Calibrate -> Export/Reload
    batches = [torch.randint(0, 256, (1, 64), device=DEVICE) for _ in range(4)]
    m1 = stage1_block_exit_transfer(student, batches, lr=2e-3, max_steps=2)
    assert math.isfinite(m1.end_loss)

    student.set_gradient_checkpointing(True)
    m3 = stage3_block_exit_kl_recovery(student, batches, teacher=None, lr=1e-3, max_steps=2, grad_accum=1)
    student.set_gradient_checkpointing(False)
    assert math.isfinite(m3.end_loss)

    realized = calibrate_block_exit_thresholds(student, batches[:2], target_global_kv_budget=0.25)
    assert 0.0 <= realized <= 1.0

    # 4. Frozen backbone (including all 3 native GDN layers and MoE experts) stays 100% bit-identical
    for k, orig in teacher_snapshot.items():
        cur = dict(hf_teacher.named_parameters())[k]
        assert torch.equal(orig, cur), f"Frozen Qwen3.5 MoE backbone parameter mutated: {k}"

    # 5. Export (v2) + reload parity + mismatch guard
    ad_dir = export_side_adapter(student, tmp_path / "qwen35_moe_ad", weight_dtype=torch.float32)
    meta = json.loads((ad_dir / "adapter_config.json").read_text())
    assert meta["m3tis_adapter_version"] == 2
    assert meta["rotary_dim"] == 8
    assert meta["attn_output_gate"] is True
    assert meta["layer_types"] == ["linear_attention", "linear_attention", "linear_attention", "full_attention"]

    student2 = convert_hf_to_block_exit_adapter(
        hf_teacher,
        sink_tokens=4,
        local_window=24,
        block_span=8,
        target_global_kv_budget=0.25,
        gdn_q_lora_rank=16,
        gdn_k_lora_rank=16,
        gdn_v_lora_rank=8,
        kv_block_size=8,
    )
    load_side_adapter(student2, ad_dir)
    student.eval()
    student2.eval()
    with torch.no_grad():
        assert torch.allclose(
            student(ids, routing_policy="threshold"),
            student2(ids, routing_policy="threshold"),
            atol=1e-5,
            rtol=1e-5,
        )

    bad_meta = dict(meta)
    bad_meta["rotary_dim"] = 16
    (ad_dir / "adapter_config.json").write_text(json.dumps(bad_meta))
    with pytest.raises(ValueError, match="rotary_dim"):
        load_side_adapter(student2, ad_dir)

    # S4: legacy adapter_config.json omitting Qwen3.5 fields must also be rejected
    legacy_meta = {k: v for k, v in meta.items() if k not in ("rotary_dim", "attn_output_gate", "layer_types")}
    (ad_dir / "adapter_config.json").write_text(json.dumps(legacy_meta))
    with pytest.raises(ValueError, match="rotary_dim|attn_output_gate|layer_types"):
        load_side_adapter(student2, ad_dir)

    # S3: rejected topk decode must not mutate native recurrent hf_cache before raising
    with torch.no_grad():
        c_clean = student.create_cache(1, dtype=torch.float32, device=DEVICE, initial_blocks=4)
        c_dirty = student.create_cache(1, dtype=torch.float32, device=DEVICE, initial_blocks=4)
        student(ids[:, :prompt_len], cache=c_clean, routing_policy="threshold", force_routing="learned")
        student(ids[:, :prompt_len], cache=c_dirty, routing_policy="threshold", force_routing="learned")
        with pytest.raises(ValueError, match="threshold"):
            student(ids[:, prompt_len : prompt_len + 1], cache=c_dirty, routing_policy="topk", force_routing="learned")
        assert c_dirty.seq_len == prompt_len
        out_clean = student(ids[:, prompt_len : prompt_len + 1], cache=c_clean, routing_policy="threshold", force_routing="learned")
        out_after = student(ids[:, prompt_len : prompt_len + 1], cache=c_dirty, routing_policy="threshold", force_routing="learned")
        assert torch.equal(out_clean, out_after), "Rejected topk decode mutated native recurrent cache!"

    # S1: native recurrent forward accepts transformers 5.8.x positional (hidden_states, cache_params) signature
    orig_nr = student.layers[0].mixer.native_recurrent
    class _Legacy58Recurrent(torch.nn.Module):
        def forward(self, hidden_states, cache_params=None):
            return hidden_states
    student.layers[0].mixer.native_recurrent = _Legacy58Recurrent()
    try:
        with torch.no_grad():
            _ = student(ids[:, :8], force_routing="all_kv")
    finally:
        student.layers[0].mixer.native_recurrent = orig_nr


def test_qwen35_dense_for_causal_lm_step0_and_streaming(tmp_path) -> None:
    """Dense Qwen3.5 (e.g. Qwen3.8-27B) step-0 all_kv parity, streaming parity, and _load_hf_teacher without accelerate."""
    import importlib.util
    from pathlib import Path
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    torch.manual_seed(73)
    tcfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
        tie_word_embeddings=False,
    )
    hf_teacher = AutoModelForCausalLM.from_config(tcfg).to(DEVICE).eval()
    with torch.no_grad():
        for mod in hf_teacher.modules():
            if type(mod).__name__ == "Qwen3_5RMSNorm":
                mod.weight.normal_(0.0, 0.1)

    # S2: _load_hf_teacher loads local checkpoint cleanly without requiring accelerate
    ckpt_dir = tmp_path / "qwen35_ckpt"
    hf_teacher.save_pretrained(ckpt_dir)
    spec = importlib.util.spec_from_file_location(
        "distill_side_adapter", Path(__file__).resolve().parents[1] / "scripts" / "distill_side_adapter.py"
    )
    assert spec is not None and spec.loader is not None
    dsa_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dsa_mod)
    reloaded = dsa_mod._load_hf_teacher(str(ckpt_dir), dtype=torch.float32, load_in_4bit=False)
    assert type(reloaded).__name__ == "Qwen3_5ForCausalLM"
    del reloaded

    # S5: positional BlockExitConfig keeps layer_sliding_windows at its legacy index
    cfg_pos = BlockExitConfig(
        256, 64, 128, 2, 4, 2, 16, 1024, 1e6, 1e-6, True, False, True, 1.0, None, "silu", False, 1.0, None, [16, None]
    )
    assert cfg_pos.layer_sliding_windows == [16, None] and cfg_pos.rotary_dim is None

    student = convert_hf_to_block_exit_adapter(
        hf_teacher,
        sink_tokens=4,
        local_window=24,
        block_span=8,
        target_global_kv_budget=0.25,
        gdn_q_lora_rank=16,
        gdn_k_lora_rank=16,
        gdn_v_lora_rank=8,
        kv_block_size=8,
    ).eval()

    ids = torch.randint(0, 256, (1, 64), device=DEVICE)
    with torch.no_grad():
        t_logits = hf_teacher(ids).logits
        s_logits = student(ids, force_routing="all_kv")
        assert (t_logits - s_logits).abs().max().item() < 1e-4

        full_logits = student(ids, routing_policy="threshold", force_routing="learned")
        cache = student.create_cache(1, dtype=torch.float32, device=DEVICE, initial_blocks=4)
        pre = student(ids[:, :48], cache=cache, routing_policy="threshold", force_routing="learned")
        dec = [pre] + [
            student(ids[:, t : t + 1], cache=cache, routing_policy="threshold", force_routing="learned")
            for t in range(48, 64)
        ]
        stream_logits = torch.cat(dec, dim=1)
        assert (full_logits - stream_logits).abs().max().item() < 5e-4
