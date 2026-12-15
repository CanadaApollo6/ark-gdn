from __future__ import annotations

import json
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ark_gdn import (
    BlockExitArkGDNForCausalLM,
    BlockExitConfig,
    compute_teacher_tlce_weights,
    find_bf16_moe_router_params,
    inject_mixed_boundary_repetitions,
    sadl_capacity_diagnostics,
    stage3b_kl_anchored_sft,
)
from ark_gdn.distill import (
    _snapshot_frozen_digests,
    _with_frozen_router_snapshot,
    chunked_logit_kl,
    convert_hf_to_block_exit_adapter,
    export_side_adapter,
    load_side_adapter,
    quantize_moe_experts_int4,
    stage1_block_exit_transfer,
    stage3_block_exit_kl_recovery,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tiny_block_exit_model(*, seed: int = 11, dtype: torch.dtype = torch.float32) -> BlockExitArkGDNForCausalLM:
    torch.manual_seed(seed)
    cfg = BlockExitConfig(
        vocab_size=96,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rope_theta=10_000.0,
        sink_tokens=4,
        local_window=24,
        block_span=8,
        default_router_threshold=0.5,
        gdn_q_lora_rank=12,
        gdn_k_lora_rank=12,
        gdn_v_lora_rank=8,
        kv_block_size=16,
    )
    model = BlockExitArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=dtype)
    with torch.no_grad():
        nn.init.normal_(model.embed_tokens.weight, std=0.05)
        for blk in model.layers:
            m = blk.mixer
            m.q_rec_lora_b.weight.normal_(0.0, 0.05)
            m.k_rec_lora_b.weight.normal_(0.0, 0.05)
            m.v_rec_lora_b.weight.normal_(0.0, 0.05)
            m.router_proj.weight.normal_(0.0, 0.1)
            m.mass_proj.weight.normal_(0.0, 0.1)
            m.mass_proj.bias.fill_(-0.2)
    return model


class _FakeQuantLinear(nn.Linear):
    """Quantized nn.Linear subclass that must NEVER be unfrozen by MoE router detection."""

    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__(in_f, out_f, bias=False)
        self.qweight = torch.randint(-8, 7, (out_f, in_f), dtype=torch.int8)


class _SyntheticMoEMLP(nn.Module):
    """Minimal MoE FFN with BF16/FP32 router `gate`, frozen 3D BF16 experts, and INT8 quantized buffers."""

    def __init__(self, hidden: int, inter: int, num_experts: int = 4) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
        self.quant_probe = _FakeQuantLinear(hidden, num_experts)
        # Frozen 3D BF16 expert weights + frozen INT8 quantized buffer
        self.expert_w1 = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.05)
        self.expert_w2 = nn.Parameter(torch.randn(num_experts, inter, hidden) * 0.05)
        self.register_buffer("gu_q", torch.randint(-120, 120, (num_experts, hidden, inter // 2), dtype=torch.int8))
        self.register_buffer("dn_s", torch.ones(num_experts, hidden, dtype=torch.bfloat16) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Soft top-2 routing through `gate` so router weights receive clean gradients
        probs = F.softmax(self.gate(x.to(self.gate.weight.dtype)), dim=-1)  # [B, T, E]
        h_exp = torch.einsum("bth,ehi->btei", x.float(), self.expert_w1.float())
        h_act = F.silu(h_exp)
        y_exp = torch.einsum("btei,eih->bteh", h_act, self.expert_w2.float())
        # Include quantized buffer checksum-protected contribution (constant scaling)
        q_scale = self.dn_s.float().mean()
        out = torch.einsum("bte,bteh->bth", probs.float(), y_exp) * (1.0 + 0.01 * q_scale)
        return out.to(x.dtype)


def test_chunked_logit_kl_weighted_forward_and_backward_matches_reference() -> None:
    torch.manual_seed(0)
    B, T, V = 2, 19, 37
    s1 = torch.randn(B, T, V, device=DEVICE, dtype=torch.float32, requires_grad=True)
    s2 = s1.detach().clone().requires_grad_(True)
    t = torch.randn(B, T, V, device=DEVICE, dtype=torch.float32)
    w = torch.rand(B, T, device=DEVICE, dtype=torch.float32) * 4.0 + 0.25
    labels = torch.randint(0, V, (B, T), device=DEVICE)
    labels[:, :6] = -100  # Prompt-masked SFT labels

    # Dense FP32 reference
    log_q = F.log_softmax(s1, dim=-1)
    p = F.softmax(t, dim=-1)
    kl_tok = F.kl_div(log_q, p, reduction="none").sum(dim=-1)
    ref_kl = (kl_tok * w).sum() / w.sum()
    ce_targets = torch.full_like(labels, -100)
    ce_targets[:, :-1] = labels[:, 1:]
    ref_ce = F.nll_loss(log_q.reshape(-1, V), ce_targets.reshape(-1), ignore_index=-100)
    ref_loss = 0.7 * ref_kl + 1.3 * ref_ce
    ref_loss.backward()

    got_loss = chunked_logit_kl(
        s2,
        t,
        labels=labels,
        kl_weight=0.7,
        ce_weight=1.3,
        token_weights=w,
        chunk_tokens=7,
    )
    got_loss.backward()

    assert torch.allclose(got_loss, ref_loss, atol=1e-5, rtol=1e-5)
    assert s1.grad is not None and s2.grad is not None
    assert (s2.grad - s1.grad).abs().max().item() < 1e-5

    # Uniform ones matches unweighted chunked_logit_kl
    s_unw = s1.detach().clone().requires_grad_(True)
    s_one = s1.detach().clone().requires_grad_(True)
    l_unw = chunked_logit_kl(s_unw, t, labels=None, kl_weight=1.0, chunk_tokens=7)
    l_one = chunked_logit_kl(
        s_one, t, labels=None, kl_weight=1.0, token_weights=torch.ones(B, T, device=DEVICE), chunk_tokens=7
    )
    l_unw.backward()
    l_one.backward()
    assert torch.allclose(l_unw, l_one, atol=1e-6)
    assert (s_unw.grad - s_one.grad).abs().max().item() < 1e-6  # type: ignore[operator]

    # Validation rejects negative, zero-sum, non-finite, or shape-mismatched weights
    with pytest.raises(ValueError):
        chunked_logit_kl(s2.detach(), t, token_weights=-torch.ones(B, T, device=DEVICE))
    with pytest.raises(ValueError):
        chunked_logit_kl(s2.detach(), t, token_weights=torch.zeros(B, T, device=DEVICE))
    with pytest.raises(ValueError):
        chunked_logit_kl(s2.detach(), t, token_weights=torch.ones(B, T + 1, device=DEVICE))


def test_compute_teacher_tlce_weights_upweights_long_range_copy_tokens_only() -> None:
    B, T, V, W = 2, 20, 16, 8
    input_ids = torch.arange(T, device=DEVICE).unsqueeze(0).expand(B, T) % V
    full_logits = torch.zeros(B, T, V, device=DEVICE)
    local_logits = torch.zeros(B, T, V, device=DEVICE)

    # 1. Inside local window (pos 3 < W=8): huge gap MUST stay 1.0
    t_in = int(input_ids[0, 4].item())
    full_logits[0, 3, t_in] = 8.0

    # 2. Outside local window, sub-threshold (pos 10, delta ~ 0.6 <= 1.0): MUST stay 1.0
    t_sub = int(input_ids[0, 11].item())
    full_logits[0, 10, t_sub] = 0.7

    # 3. Outside local window, above threshold and below cap (pos 12): exact exp(Delta) in (1.0, 5.0)
    t_mid = int(input_ids[0, 13].item())
    full_logits[0, 12, t_mid] = 1.6

    # 4. Outside local window, huge gap (pos 15): clamped to max_weight=5.0 without overflow
    t_big = int(input_ids[1, 16].item())
    full_logits[1, 15, t_big] = 80.0

    # 5. Final position T-1 (pos 19): no next token -> MUST stay 1.0
    full_logits[:, T - 1, 0] = 50.0

    weights = compute_teacher_tlce_weights(
        full_logits,
        local_logits,
        input_ids,
        local_window=W,
        threshold=1.0,
        max_weight=5.0,
        chunk_tokens=5,
    )
    assert weights.shape == (B, T)
    assert torch.isfinite(weights).all()
    assert torch.all(weights[:, :W] == 1.0)
    assert float(weights[0, 10].item()) == 1.0
    assert torch.all(weights[:, T - 1] == 1.0)

    # Verify exact analytical exp(Delta) at pos 12
    lp_f = F.log_softmax(full_logits[0, 12], dim=-1)[t_mid]
    lp_l = F.log_softmax(local_logits[0, 12], dim=-1)[t_mid]
    expected_mid = math.exp(float((lp_f - lp_l).item()))
    assert 1.0 < expected_mid < 5.0
    assert abs(float(weights[0, 12].item()) - expected_mid) < 1e-5
    assert abs(float(weights[1, 15].item()) - 5.0) < 1e-5

    with pytest.raises(ValueError):
        compute_teacher_tlce_weights(full_logits, local_logits, input_ids, local_window=W, threshold=-0.1)
    with pytest.raises(ValueError):
        compute_teacher_tlce_weights(full_logits, local_logits, input_ids, local_window=W, max_weight=0.5)


def test_inject_mixed_boundary_repetitions_mixes_boundaries_and_positions() -> None:
    g_data = torch.Generator().manual_seed(42)
    B, T = 200, 320
    ids = torch.randint(4, 100, (B, T), generator=g_data)
    # Place sentence-end tokens every 17 positions so both boundary and non-boundary starts exist
    ids[:, 10::17] = 2
    orig = ids.clone()

    # 1. Default 10% ratio across 200 sequences, non-mutating and exact 64-tok copy spans
    aug, mask = inject_mixed_boundary_repetitions(
        ids,
        ratio=0.10,
        span_len=64,
        min_gap=64,
        sentence_end_ids=(2, 3),
        generator=torch.Generator().manual_seed(7),
    )
    assert torch.equal(ids, orig), "inject_mixed_boundary_repetitions must never mutate input"
    row_counts = mask.sum(dim=1)
    n_aug = int((row_counts > 0).sum().item())
    assert 8 <= n_aug <= 38, f"expected ~10% of 200 sequences augmented, got {n_aug}"
    assert set(row_counts.tolist()).issubset({0, 64})

    # 2. With ratio=1.0, verify BOTH sentence-aligned and arbitrary boundaries + early/mid/late dsts
    aug_all, mask_all = inject_mixed_boundary_repetitions(
        ids[:80],
        ratio=1.0,
        span_len=64,
        min_gap=64,
        sentence_end_ids=(2, 3),
        generator=torch.Generator().manual_seed(123),
    )
    assert torch.all(mask_all.sum(dim=1) == 64)
    sent_aligned = 0
    arb_aligned = 0
    dst_starts: list[int] = []
    for b in range(80):
        dst = int(mask_all[b].nonzero(as_tuple=True)[0][0].item())
        dst_starts.append(dst)
        copied = aug_all[b, dst : dst + 64]
        # Locate exact source span strictly before dst - min_gap
        matched_srcs = [
            s
            for s in range(0, dst - 64 - 64 + 1)
            if torch.equal(aug_all[b, s : s + 64], copied)
        ]
        assert matched_srcs, f"row {b}: copied span at dst={dst} not found before dst-min_gap"
        if any(s > 0 and int(aug_all[b, s - 1].item()) in (2, 3) for s in matched_srcs):
            sent_aligned += 1
        else:
            arb_aligned += 1

    assert sent_aligned >= 15 and arb_aligned >= 15, (
        f"expected mixed sentence ({sent_aligned}) and arbitrary ({arb_aligned}) boundaries"
    )
    # Destination positions must span early, mid, and late parts of [128, 256]
    assert min(dst_starts) < 155 and max(dst_starts) > 225

    # 3. Deterministic reproducibility and short-sequence / zero-ratio no-ops
    aug_a, mask_a = inject_mixed_boundary_repetitions(
        ids[:16], ratio=0.5, span_len=64, min_gap=64, sentence_end_ids=(2,), generator=torch.Generator().manual_seed(99)
    )
    aug_b, mask_b = inject_mixed_boundary_repetitions(
        ids[:16], ratio=0.5, span_len=64, min_gap=64, sentence_end_ids=(2,), generator=torch.Generator().manual_seed(99)
    )
    assert torch.equal(aug_a, aug_b) and torch.equal(mask_a, mask_b)

    short_aug, short_mask = inject_mixed_boundary_repetitions(ids[:4, :100], ratio=1.0, span_len=64, min_gap=64)
    assert torch.equal(short_aug, ids[:4, :100]) and not short_mask.any()


def test_stage1_and_stage3_teacher_tlce_with_sadl_diagnostics() -> None:
    student = _tiny_block_exit_model(seed=19, dtype=torch.float32)
    student.freeze_backbone()
    frozen_before = _snapshot_frozen_digests(student)

    g = torch.Generator().manual_seed(5)
    base_batches = [torch.randint(0, 96, (2, 72), generator=g) for _ in range(10)]
    rep_batches = [
        inject_mixed_boundary_repetitions(b, ratio=1.0, span_len=16, min_gap=24, generator=g)[0]
        for b in base_batches
    ]

    m1 = stage1_block_exit_transfer(
        student,
        rep_batches[:4],
        lr=3e-3,
        max_steps=4,
        sadl_diag_every=2,
    )
    assert m1.steps == 4
    assert len(m1.sadl_history) == 2
    for row in m1.sadl_history:
        assert 0.0 <= row["k_exc"] <= 1.0
        assert 0.0 <= row["centered_energy_fraction"] <= 1.0
        assert 0.0 <= row["k_tr"] <= 1.0

    fixed_batch = rep_batches[0]
    m3 = stage3_block_exit_kl_recovery(
        student,
        [fixed_batch] * 8,
        lr=3e-3,
        max_steps=4,
        grad_accum=2,
        teacher_tlce=True,
        tlce_threshold=0.25,
        tlce_max_weight=5.0,
        sadl_diag_every=2,
    )
    assert m3.steps == 4
    assert math.isfinite(m3.start_loss) and math.isfinite(m3.end_loss)
    assert m3.end_loss < m3.start_loss
    assert [int(r["step"]) for r in m3.sadl_history] == [2, 4]
    for row in m3.sadl_history:
        assert 0.0 <= row["k_exc"] <= 1.0 and 0.0 <= row["k_tr"] <= 1.0

    # Frozen backbone remained 100% SHA-256 bit-exact across Stage 1 + Stage 3 TLCE
    student.freeze_backbone()
    assert _snapshot_frozen_digests(student) == frozen_before


def test_stage3b_kl_anchored_sft_masked_labels_and_bf16_moe_router_coadaptation() -> None:
    student = _tiny_block_exit_model(seed=23, dtype=torch.float32)
    cfg = student.config
    # Replace dense MLPs with synthetic MoE blocks containing BF16 router, 3D BF16 experts, and INT8 buffers
    for blk in student.layers:
        moe = _SyntheticMoEMLP(cfg.hidden_size, cfg.intermediate_size, num_experts=4).to(DEVICE)
        moe.gate.weight.data = moe.gate.weight.data.to(torch.bfloat16)
        moe.expert_w1.data = moe.expert_w1.data.to(torch.bfloat16)
        moe.expert_w2.data = moe.expert_w2.data.to(torch.bfloat16)
        blk.mlp = moe

    # Router detector must select ONLY unquantized 2D MoE `mlp.gate.weight`, never experts/quant/shared/mixer
    detected = find_bf16_moe_router_params(student)
    detected_names = [name for name, _ in detected]
    assert detected_names == ["layers.0.mlp.gate.weight", "layers.1.mlp.gate.weight"]

    orig_gates = {name: p.detach().clone() for name, p in detected}
    orig_gdn = {
        name: p.detach().clone()
        for name, p in student.named_parameters()
        if "q_rec_lora_b" in name
    }

    # Verify _with_frozen_router_snapshot temporarily restores original routers and restores live weights after
    p0 = detected[0][1]
    snap = [(p0, orig_gates["layers.0.mlp.gate.weight"].clone())]
    with torch.no_grad():
        p0.add_(1.0)
    mutated_copy = p0.detach().clone()
    with _with_frozen_router_snapshot(snap):
        assert torch.equal(p0.detach(), orig_gates["layers.0.mlp.gate.weight"])
    assert torch.equal(p0.detach(), mutated_copy)
    with torch.no_grad():
        p0.copy_(orig_gates["layers.0.mlp.gate.weight"])

    # Prepare SFT (input_ids, masked_labels) batches where prompt tokens [0..24) are masked with -100
    g = torch.Generator().manual_seed(31)
    sft_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(12):
        ids = torch.randint(0, cfg.vocab_size, (2, 72), generator=g)
        labels = ids.clone()
        labels[:, :24] = -100
        sft_batches.append((ids, labels))

    metrics = stage3b_kl_anchored_sft(
        student,
        sft_batches,
        lr=3e-3,
        max_steps=6,
        grad_accum=2,
        kl_weight=1.0,
        ce_weight=0.5,
        unfreeze_moe_routers=True,
        teacher_tlce=True,
        tlce_threshold=0.5,
        tlce_max_weight=5.0,
        verify_frozen_checksums=True,
        sadl_diag_every=3,
    )
    assert metrics.stage == "stage3b_kl_anchored_sft"
    assert metrics.steps == 6
    assert math.isfinite(metrics.start_loss) and math.isfinite(metrics.end_loss)
    assert metrics.end_loss < metrics.start_loss
    assert [int(r["step"]) for r in metrics.sadl_history] == [3, 6]

    # Verify BOTH GDN side-adapter AND BF16 MoE routers actually updated
    gate_deltas = [
        float((p.detach().float() - orig_gates[name].float()).abs().max().item())
        for name, p in detected
    ]
    gdn_deltas = [
        float((p.detach().float() - orig_gdn[name].float()).abs().max().item())
        for name, p in student.named_parameters()
        if name in orig_gdn
    ]
    assert max(gate_deltas) > 0.0, "unfreeze_moe_routers=True must update BF16 MoE router weights"
    assert max(gdn_deltas) > 0.0, "stage3b must update GDN side-adapter weights"

    # Negative check: verify checksum guard raises RuntimeError if a frozen expert buffer is tampered with
    def _tamper_on_step(step: int, _loss: float) -> None:
        if step == 1:
            student.layers[0].mlp.gu_q[0, 0, 0] ^= 1  # type: ignore[index]

    with pytest.raises(RuntimeError, match="Frozen backbone/expert parameter"):
        stage3b_kl_anchored_sft(
            student,
            sft_batches[:2],
            lr=1e-3,
            max_steps=1,
            grad_accum=1,
            unfreeze_moe_routers=True,
            verify_frozen_checksums=True,
            on_step_end=_tamper_on_step,
        )


def test_sadl_capacity_diagnostics_detects_dc_and_rank_collapse() -> None:
    torch.manual_seed(7)
    N, D = 2048, 32

    # 1. Healthy isotropic zero-mean representations
    h_good = torch.randn(N, D, device=DEVICE)
    d_good = sadl_capacity_diagnostics(h_good, snr=10.0)
    assert d_good["centered_energy_fraction"] > 0.95
    assert d_good["k_exc"] > 0.70
    assert d_good["dc_collapse_warning"] == 0.0
    assert d_good["rank_collapse_warning"] == 0.0

    # 2. Exact positive-scale invariance (FP64 exact + FP32 rounding bound)
    d_scaled_f32 = sadl_capacity_diagnostics(h_good * 37.5, snr=10.0)
    assert abs(d_scaled_f32["k_exc"] - d_good["k_exc"]) < 1e-6
    assert abs(d_scaled_f32["centered_energy_fraction"] - d_good["centered_energy_fraction"]) < 1e-6
    d_scaled_f64 = sadl_capacity_diagnostics(h_good.double() * 37.5, snr=10.0)
    assert abs(d_scaled_f64["k_exc"] - d_good["k_exc"]) < 1e-12
    assert abs(d_scaled_f64["centered_energy_fraction"] - d_good["centered_energy_fraction"]) < 1e-12

    # 3. Injected DC-offset collapse (high mean offset + tiny variance)
    h_dc = 25.0 * torch.ones(N, D, device=DEVICE) + 0.01 * torch.randn(N, D, device=DEVICE)
    d_dc = sadl_capacity_diagnostics(h_dc, snr=10.0)
    assert d_dc["centered_energy_fraction"] < 1e-3
    assert d_dc["k_exc"] < 0.05
    assert d_dc["dc_collapse_warning"] == 1.0
    assert d_dc["rank_collapse_warning"] == 1.0

    # 4. Injected rank-1 collapse (zero mean, single direction)
    u = torch.randn(N, 1, device=DEVICE)
    u = u - u.mean(dim=0, keepdim=True)
    v = torch.randn(1, D, device=DEVICE)
    h_r1 = u @ v
    d_r1 = sadl_capacity_diagnostics(h_r1, snr=10.0)
    assert d_r1["centered_energy_fraction"] > 0.99
    assert d_r1["k_exc"] < 0.08
    assert d_r1["dc_collapse_warning"] == 0.0
    assert d_r1["rank_collapse_warning"] == 1.0

    # 5. Transfer capacity k_tr via regularized CCA (aligned vs independent vs collapsed)
    q_mat, _ = torch.linalg.qr(torch.randn(D, D, device=DEVICE))
    z_aligned = h_good @ q_mat + 0.01 * torch.randn(N, D, device=DEVICE)
    z_indep = torch.randn(N, D, device=DEVICE)

    d_aligned = sadl_capacity_diagnostics(h_good, z_aligned, snr=10.0)
    d_indep = sadl_capacity_diagnostics(h_good, z_indep, snr=10.0)
    d_r1_z = sadl_capacity_diagnostics(h_r1, z_aligned, snr=10.0)
    d_const_z = sadl_capacity_diagnostics(torch.ones(N, D, device=DEVICE), z_aligned, snr=10.0)

    assert d_aligned["k_tr"] > 0.95
    assert d_indep["k_tr"] < 0.12
    assert d_aligned["k_tr"] > d_indep["k_tr"] + 0.80
    assert d_r1_z["k_tr"] < 0.05
    assert d_const_z["k_tr"] == 0.0

    # 6. S7 regression: true scale invariance at tiny positive scale (1e-4 and 1e-30)
    for tiny in (1e-4, 1e-30):
        d_tiny = sadl_capacity_diagnostics(h_good.double() * tiny, z_aligned.double() * tiny, snr=10.0)
        assert abs(d_tiny["k_exc"] - d_good["k_exc"]) < 1e-12
        assert abs(d_tiny["centered_energy_fraction"] - d_good["centered_energy_fraction"]) < 1e-12
        assert abs(d_tiny["k_tr"] - d_aligned["k_tr"]) < 1e-12
        assert d_tiny["dc_collapse_warning"] == 0.0
        assert d_tiny["rank_collapse_warning"] == 0.0


def test_r2_s1_real_qwen35_moe_topk_router_detection_and_coadaptation(tmp_path) -> None:
    """S1 + S8: Converted Qwen3.5-MoE with Qwen3_5MoeTopKRouter & INT4 experts detects routers, trains, and roundtrips."""
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    torch.manual_seed(101)
    hf_cfg = Qwen3_5MoeTextConfig(
        vocab_size=96,
        hidden_size=64,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["full_attention", "full_attention"],
        max_position_embeddings=256,
    )
    hf_model = Qwen3_5MoeForCausalLM(hf_cfg).to(dtype=torch.bfloat16)
    quantize_moe_experts_int4(hf_model, device=torch.device("cpu"), group_size=32)
    student = convert_hf_to_block_exit_adapter(
        hf_model,
        sink_tokens=4,
        local_window=24,
        block_span=8,
        gdn_q_lora_rank=12,
        gdn_k_lora_rank=12,
        gdn_v_lora_rank=8,
        kv_block_size=16,
        share_backbone=True,
    )

    detected = find_bf16_moe_router_params(student)
    assert [n for n, _ in detected] == ["layers.0.mlp.gate.weight", "layers.1.mlp.gate.weight"]

    orig_gates = {n: p.detach().clone() for n, p in detected}
    ids = torch.randint(0, 96, (2, 48))
    labels = ids.clone()
    labels[:, :16] = -100

    metrics = stage3b_kl_anchored_sft(
        student,
        [(ids, labels)] * 4,
        lr=5e-3,
        max_steps=2,
        grad_accum=2,
        kl_weight=1.0,
        ce_weight=1.0,
        unfreeze_moe_routers=True,
        verify_frozen_checksums=True,
    )
    assert metrics.steps == 2
    assert math.isfinite(metrics.end_loss)
    deltas = [float((p.detach().float() - orig_gates[n].float()).abs().max().item()) for n, p in detected]
    assert max(deltas) > 0.0, "Qwen3_5MoeTopKRouter gates must receive nonzero updates"

    # S8: Export & reload onto a fresh converted copy preserves exact logits (0.0 diff in FP32)
    export_dir = export_side_adapter(student, tmp_path / "qwen35_adapter", weight_dtype=torch.float32)
    assert (export_dir / "moe_routers.safetensors").exists()

    torch.manual_seed(101)
    hf_model2 = Qwen3_5MoeForCausalLM(hf_cfg).to(dtype=torch.bfloat16)
    quantize_moe_experts_int4(hf_model2, device=torch.device("cpu"), group_size=32)
    student2 = convert_hf_to_block_exit_adapter(
        hf_model2,
        sink_tokens=4,
        local_window=24,
        block_span=8,
        gdn_q_lora_rank=12,
        gdn_k_lora_rank=12,
        gdn_v_lora_rank=8,
        kv_block_size=16,
        share_backbone=True,
    )
    load_side_adapter(student2, export_dir)

    student.eval()
    student2.eval()
    with torch.no_grad():
        out1 = student(ids, routing_policy="topk", force_routing="learned")
        out2 = student2(ids, routing_policy="topk", force_routing="learned")
    assert torch.equal(out1, out2)
    for (n1, p1), (n2, p2) in zip(find_bf16_moe_router_params(student), find_bf16_moe_router_params(student2)):
        assert n1 == n2 and torch.equal(p1, p2)


def test_r2_s2_s3_router_safety_aliases_quant_dense_and_fp16() -> None:
    """S2 + S3: Reject tied backbone aliases, dense mlp.gate, param-level quant_state, FP16, and deduplicate shared gates."""

    class _DenseWithGate(nn.Module):
        def __init__(self, h: int) -> None:
            super().__init__()
            self.gate = nn.Linear(h, 4, bias=False)

    class _MockMoEBlock(nn.Module):
        def __init__(self, h: int, dtype: torch.dtype = torch.float32) -> None:
            super().__init__()
            self.experts = nn.ModuleList([nn.Linear(h, h, bias=False)])
            self.gate = nn.Linear(h, 4, bias=False).to(dtype=dtype)

    class _TestModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(4, 16)
            self.layers = nn.ModuleList(
                [
                    nn.ModuleDict({"mlp": _DenseWithGate(16)}),          # 0: dense (not MoE) -> REJECT
                    nn.ModuleDict({"mlp": _MockMoEBlock(16, torch.float16)}),  # 1: FP16 -> REJECT (S3)
                    nn.ModuleDict({"mlp": _MockMoEBlock(16, torch.bfloat16)}), # 2: tied to embed -> REJECT (S2)
                    nn.ModuleDict({"mlp": _MockMoEBlock(16, torch.bfloat16)}), # 3: param-level quant_state -> REJECT
                    nn.ModuleDict({"mlp": _MockMoEBlock(16, torch.bfloat16)}), # 4: valid shared A
                    nn.ModuleDict({"mlp": _MockMoEBlock(16, torch.bfloat16)}), # 5: valid shared B (same Parameter as 4)
                    nn.ModuleDict({"mlp": _MockMoEBlock(16, torch.float32)}),  # 6: valid FP32
                ]
            )
            # Tie layer 2 gate directly to embed_tokens.weight
            self.layers[2]["mlp"].gate.weight = self.embed_tokens.weight  # type: ignore[index]
            # Attach parameter-level quant_state to layer 3 gate
            self.layers[3]["mlp"].gate.weight.quant_state = {"bits": 4}  # type: ignore[index,attr-defined]
            # Share one parameter across layers 4 and 5
            self.layers[5]["mlp"].gate.weight = self.layers[4]["mlp"].gate.weight  # type: ignore[index]

    m = _TestModel()
    found = find_bf16_moe_router_params(m)
    names = [n for n, _ in found]
    ids = [id(p) for _, p in found]
    assert names == ["layers.4.mlp.gate.weight", "layers.6.mlp.gate.weight"]
    assert len(set(ids)) == len(ids), "shared MoE router parameter must be deduplicated by identity"


def test_r2_s4_s5_s6_grad_accum_short_seq_all_masked_tlce_and_extreme_weights(tmp_path) -> None:
    """S4 + S5 + S6 + S8 + extreme-weight overflow + failing-callback checksum guard."""
    # 1. Extreme finite token_weights (1e38) must not overflow forward or backward
    torch.manual_seed(0)
    s = torch.randn(2, 12, 16, dtype=torch.float32, requires_grad=True)
    t = torch.randn(2, 12, 16, dtype=torch.float32)
    w_huge = torch.full((2, 12), 1e38, dtype=torch.float32)
    loss_huge = chunked_logit_kl(s, t, token_weights=w_huge, chunk_tokens=5)
    loss_huge.backward()
    assert torch.isfinite(loss_huge) and s.grad is not None and torch.isfinite(s.grad).all()

    # 2. S4: Splitting an unbalanced masked SFT batch (1 vs 47 supervised tokens) across grad_accum=2
    #    must produce identical loss and identical parameter updates to single-batch grad_accum=1.
    def _make_pair():
        m = _tiny_block_exit_model(seed=55, dtype=torch.float32).to("cpu")
        for blk in m.layers:
            blk.mlp = _SyntheticMoEMLP(m.config.hidden_size, m.config.intermediate_size, num_experts=4)
        return m

    m_full = _make_pair()
    m_acc = _make_pair()
    m_acc.load_state_dict(m_full.state_dict())

    g = torch.Generator().manual_seed(77)
    ids_0 = torch.randint(0, 96, (1, 48), generator=g)
    lbl_0 = torch.full_like(ids_0, -100)
    lbl_0[:, -1] = ids_0[:, -1]  # 1 supervised token
    ids_1 = torch.randint(0, 96, (1, 48), generator=g)
    lbl_1 = ids_1.clone()        # 47 supervised tokens

    ids_cat = torch.cat([ids_0, ids_1], dim=0)
    lbl_cat = torch.cat([lbl_0, lbl_1], dim=0)

    met_full = stage3b_kl_anchored_sft(
        m_full,
        [(ids_cat, lbl_cat)],
        lr=1e-2,
        max_steps=1,
        grad_accum=1,
        kl_weight=1.0,
        ce_weight=1.0,
        teacher_tlce=True,
        tlce_threshold=0.1,
        unfreeze_moe_routers=True,
    )
    met_acc = stage3b_kl_anchored_sft(
        m_acc,
        [(ids_0, lbl_0), (ids_1, lbl_1)],
        lr=1e-2,
        max_steps=1,
        grad_accum=2,
        kl_weight=1.0,
        ce_weight=1.0,
        teacher_tlce=True,
        tlce_threshold=0.1,
        unfreeze_moe_routers=True,
    )
    assert abs(met_full.end_loss - met_acc.end_loss) < 1e-5
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_acc.named_parameters()):
        assert n1 == n2
        assert (p1 - p2).abs().max().item() < 1e-5, f"grad_accum diverged on {n1}"

    # 3. S8 FP32 export/reload parity after Stage 3b MoE router co-adaptation
    ad_dir = export_side_adapter(m_full, tmp_path / "fp32_ad", weight_dtype=torch.float32)
    m_reloaded = _make_pair()
    load_side_adapter(m_reloaded, ad_dir)
    m_full.eval()
    m_reloaded.eval()
    with torch.no_grad():
        l1 = m_full(ids_cat, routing_policy="topk", force_routing="learned")
        l2 = m_reloaded(ids_cat, routing_policy="topk", force_routing="learned")
    assert (l1 - l2).abs().max().item() == 0.0

    # 4. S5: Short sequences (T <= S + W = 28) do not crash, and CE-only all-masked steps skip Adam momentum
    m_short = _tiny_block_exit_model(seed=61, dtype=torch.float32).to("cpu")
    for short_t in (1, 16, 28):
        short_ids = torch.randint(0, 96, (1, short_t))
        met_s = stage3b_kl_anchored_sft(
            m_short,
            [(short_ids, short_ids)],
            lr=1e-3,
            max_steps=1,
            grad_accum=1,
            kl_weight=1.0,
            ce_weight=1.0,
            unfreeze_moe_routers=False,
        )
        assert met_s.steps == 1 and math.isfinite(met_s.end_loss)

    # CE-only step 1 builds Adam momentum, step 2 is all-masked -> step 2 must NOT mutate params
    long_ids = torch.randint(0, 96, (1, 48))
    all_masked = torch.full_like(long_ids, -100)
    snap_after_step1: dict[str, torch.Tensor] = {}

    def _capture_step1(step: int, _loss: float) -> None:
        if step == 1:
            for n, p in m_short.named_parameters():
                if p.requires_grad:
                    snap_after_step1[n] = p.detach().clone()

    stage3b_kl_anchored_sft(
        m_short,
        [(long_ids, long_ids), (long_ids, all_masked)],
        lr=1e-2,
        max_steps=2,
        grad_accum=1,
        kl_weight=0.0,
        ce_weight=1.0,
        on_step_end=_capture_step1,
    )
    for n, p in m_short.named_parameters():
        if n in snap_after_step1:
            assert torch.equal(p.detach(), snap_after_step1[n]), f"all-masked CE-only step mutated {n}"

    # 5. S6: External non-BlockExit teacher with teacher_tlce=True without local_teacher must raise ValueError
    class _ExternalTeacher(nn.Module):
        def __init__(self, vocab: int) -> None:
            super().__init__()
            self.vocab = vocab

        def forward(self, x: torch.Tensor):
            return type("Out", (), {"logits": torch.zeros(x.shape[0], x.shape[1], self.vocab, device=x.device)})()

    ext_t = _ExternalTeacher(96)
    with pytest.raises(ValueError, match="local_teacher"):
        stage3_block_exit_kl_recovery(m_short, [long_ids], teacher=ext_t, teacher_tlce=True, max_steps=1, grad_accum=1)
    with pytest.raises(ValueError, match="local_teacher"):
        stage3b_kl_anchored_sft(m_short, [(long_ids, long_ids)], teacher=ext_t, teacher_tlce=True, max_steps=1, grad_accum=1)
    # Providing matching local_teacher succeeds cleanly
    met_ext = stage3_block_exit_kl_recovery(
        m_short, [long_ids], teacher=ext_t, local_teacher=ext_t, teacher_tlce=True, max_steps=1, grad_accum=1
    )
    assert met_ext.steps == 1

    # 6. Failing callback still triggers frozen checksum check in finally:
    def _tamper_and_fail(_step: int, _loss: float) -> None:
        with torch.no_grad():
            m_short.embed_tokens.weight[0, 0] += 1.0
        raise ValueError("callback exploded")

    with pytest.raises(RuntimeError, match="Frozen backbone/expert parameter"):
        stage3b_kl_anchored_sft(
            m_short,
            [(long_ids, long_ids)],
            lr=1e-3,
            max_steps=1,
            grad_accum=1,
            verify_frozen_checksums=True,
            on_step_end=_tamper_and_fail,
        )


def test_r3_regressions_s2_s4_s5_s6_s7_s8(tmp_path) -> None:
    """Round 3 regressions for S4 overflow, S2 shared-module/storage/buffer aliases, S5 mixed momentum,
    S6 teacher window resolution, S7 near-DC FP64 scale invariance, and S8 callback export + atomic load."""
    from ark_gdn.distill import _resolve_tlce_local_window

    # 1. S4: Extreme finite tlce_max_weight=1e38 must stay finite in Stage 3 & KL-only Stage 3b (grad_accum=1 & 2)
    m_ov = _tiny_block_exit_model(seed=81, dtype=torch.float32).to("cpu")
    ids_a = torch.randint(0, 96, (1, 48))
    ids_b = torch.randint(0, 96, (1, 48))
    met_s3_1 = stage3_block_exit_kl_recovery(
        m_ov, [ids_a], lr=1e-3, max_steps=1, grad_accum=1, teacher_tlce=True, tlce_threshold=0.0, tlce_max_weight=1e38
    )
    met_s3_2 = stage3_block_exit_kl_recovery(
        m_ov,
        [ids_a, ids_b],
        lr=1e-3,
        max_steps=1,
        grad_accum=2,
        teacher_tlce=True,
        tlce_threshold=0.0,
        tlce_max_weight=1e38,
    )
    met_s3b_kl = stage3b_kl_anchored_sft(
        m_ov,
        [(ids_a, ids_a), (ids_b, ids_b)],
        lr=1e-3,
        max_steps=1,
        grad_accum=2,
        kl_weight=1.0,
        ce_weight=0.0,
        teacher_tlce=True,
        tlce_threshold=0.0,
        tlce_max_weight=1e38,
    )
    assert math.isfinite(met_s3_1.end_loss) and math.isfinite(met_s3_2.end_loss) and math.isfinite(met_s3b_kl.end_loss)
    for n, p in m_ov.named_parameters():
        assert torch.isfinite(p).all(), f"nonfinite parameter {n} after 1e38 TLCE step"

    # 2. S2: Shared gate module accepted once; distinct storage-sharing param & frozen-buffer alias rejected
    class _MoEB(nn.Module):
        def __init__(self, h: int, gate: nn.Module | None = None) -> None:
            super().__init__()
            self.experts = nn.ModuleList([nn.Linear(h, h, bias=False)])
            self.gate = gate if gate is not None else nn.Linear(h, 4, bias=False)

    shared_gate_mod = nn.Linear(16, 4, bias=False)
    shared_storage = torch.randn(8, 16)
    buf_storage = torch.randn(4, 16)

    class _AliasModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("frozen_buf", buf_storage)
            self.other_view = nn.Parameter(shared_storage[4:])
            self.layers = nn.ModuleList(
                [
                    nn.ModuleDict({"mlp": _MoEB(16, gate=shared_gate_mod)}),  # 0: shared gate module A
                    nn.ModuleDict({"mlp": _MoEB(16, gate=shared_gate_mod)}),  # 1: shared gate module B
                    nn.ModuleDict({"mlp": _MoEB(16)}),                        # 2: distinct param sharing storage
                    nn.ModuleDict({"mlp": _MoEB(16)}),                        # 3: param sharing buffer storage
                ]
            )
            self.layers[2]["mlp"].gate.weight = nn.Parameter(shared_storage[:4])  # type: ignore[index]
            self.layers[3]["mlp"].gate.weight = nn.Parameter(buf_storage)  # type: ignore[index]

    found_alias = find_bf16_moe_router_params(_AliasModel())
    assert [n for n, _ in found_alias] == ["layers.0.mlp.gate.weight"]

    # 3. S5: Mixed [long all-masked, short bypass supervised] CE-only step must not drift via Adam momentum
    m_mix = _tiny_block_exit_model(seed=83, dtype=torch.float32).to("cpu")
    long_ids = torch.randint(0, 96, (1, 48))
    long_masked = torch.full_like(long_ids, -100)
    short_ids = torch.randint(0, 96, (1, 16))  # <= S+W=28 -> adapter bypassed
    snap1: dict[str, torch.Tensor] = {}

    def _snap_step1(step: int, _loss: float) -> None:
        if step == 1:
            for n, p in m_mix.named_parameters():
                if p.requires_grad:
                    snap1[n] = p.detach().clone()

    stage3b_kl_anchored_sft(
        m_mix,
        [(long_ids, long_ids), (long_ids, long_ids), (long_ids, long_masked), (short_ids, short_ids)],
        lr=1e-2,
        max_steps=2,
        grad_accum=2,
        kl_weight=0.0,
        ce_weight=1.0,
        on_step_end=_snap_step1,
    )
    for n, p in m_mix.named_parameters():
        if n in snap1:
            assert torch.equal(p.detach(), snap1[n]), f"S5 mixed unsupervised+bypass step drifted {n}"

    # 4. S6: External BlockExit teacher uses teacher's local_window (12), not student's (24)
    t_cfg = BlockExitConfig(
        vocab_size=96,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        sink_tokens=4,
        local_window=12,
        block_span=4,
        gdn_q_lora_rank=12,
        gdn_k_lora_rank=12,
        gdn_v_lora_rank=8,
        kv_block_size=16,
    )
    t_ext = BlockExitArkGDNForCausalLM(t_cfg).to("cpu")
    assert _resolve_tlce_local_window(m_mix, t_ext, None) == 12

    # 5. S7: Near-DC FP64 `1 ± 1e-12` scaled by 5 stays scale-invariant; genuinely constant stays 0.0
    torch.manual_seed(91)
    noise = torch.randn(512, 16, dtype=torch.float64) * 1e-12
    q_orth, _ = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64))
    h_ndc = 1.0 + noise
    z_ndc = 1.0 + noise @ q_orth
    d1 = sadl_capacity_diagnostics(h_ndc, z_ndc, snr=10.0)
    d5 = sadl_capacity_diagnostics(h_ndc * 5.0, z_ndc * 5.0, snr=10.0)
    assert d1["k_tr"] > 0.99 and d5["k_tr"] > 0.99
    assert abs(d1["k_tr"] - d5["k_tr"]) < 1e-3
    d_const = sadl_capacity_diagnostics(torch.full((64, 16), 3.7, dtype=torch.float64), z_ndc[:64], snr=10.0)
    assert d_const["k_exc"] == 0.0 and d_const["centered_energy_fraction"] == 0.0 and d_const["k_tr"] == 0.0

    # 6. S8: Mid-training on_step_end export persists co-adapted routers AND rejected load does not mutate config
    m_cb = _tiny_block_exit_model(seed=93, dtype=torch.float32).to("cpu")
    for blk in m_cb.layers:
        blk.mlp = _SyntheticMoEMLP(m_cb.config.hidden_size, m_cb.config.intermediate_size, num_experts=4)
    cb_dir = tmp_path / "mid_ckpt"

    def _export_on_step1(step: int, _loss: float) -> None:
        if step == 1:
            export_side_adapter(m_cb, cb_dir, weight_dtype=torch.float32)

    stage3b_kl_anchored_sft(
        m_cb,
        [(long_ids, long_ids)],
        lr=5e-3,
        max_steps=1,
        grad_accum=1,
        unfreeze_moe_routers=True,
        on_step_end=_export_on_step1,
    )
    assert (cb_dir / "moe_routers.safetensors").exists(), "mid-training callback export must include moe_routers"

    m_cb_reload = _tiny_block_exit_model(seed=93, dtype=torch.float32).to("cpu")
    for blk in m_cb_reload.layers:
        blk.mlp = _SyntheticMoEMLP(m_cb_reload.config.hidden_size, m_cb_reload.config.intermediate_size, num_experts=4)
    load_side_adapter(m_cb_reload, cb_dir)
    m_cb.eval()
    m_cb_reload.eval()
    with torch.no_grad():
        assert torch.equal(
            m_cb(long_ids, routing_policy="topk", force_routing="learned"),
            m_cb_reload(long_ids, routing_policy="topk", force_routing="learned"),
        )

    # Corrupt router sidecar & change router_sem_mode in adapter_config.json -> failed load must NOT mutate config/logits
    from safetensors.torch import save_file

    bad_dir = tmp_path / "bad_ckpt"
    export_side_adapter(m_cb, bad_dir, weight_dtype=torch.float32)
    cfg_p = bad_dir / "adapter_config.json"
    meta = json.loads(cfg_p.read_text())
    meta["router_sem_mode"] = "tanh"
    meta["router_sem_scale"] = 0.99
    cfg_p.write_text(json.dumps(meta))
    save_file({"layers.0.mlp.gate.weight": torch.zeros(99, 99)}, str(bad_dir / "moe_routers.safetensors"))

    orig_mode = m_cb_reload.config.router_sem_mode
    orig_scale = m_cb_reload.config.router_sem_scale
    with torch.no_grad():
        before_logits = m_cb_reload(long_ids, routing_policy="topk", force_routing="learned").clone()
    with pytest.raises(ValueError):
        load_side_adapter(m_cb_reload, bad_dir)
    assert m_cb_reload.config.router_sem_mode == orig_mode
    assert m_cb_reload.config.router_sem_scale == orig_scale
    with torch.no_grad():
        after_logits = m_cb_reload(long_ids, routing_policy="topk", force_routing="learned")
    assert torch.equal(before_logits, after_logits)

    # 7. S8 main adapter shape mismatch (rank 4 and rank 1 into rank 12) must reject before mutating anything
    for bad_rank in (4, 1):
        bad_cfg = BlockExitConfig(
            vocab_size=96,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=2,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            max_position_embeddings=256,
            sink_tokens=4,
            local_window=24,
            block_span=8,
            gdn_q_lora_rank=bad_rank,
            gdn_k_lora_rank=bad_rank,
            gdn_v_lora_rank=bad_rank,
            kv_block_size=16,
        )
        bad_m = BlockExitArkGDNForCausalLM(bad_cfg).to("cpu")
        bad_rank_dir = tmp_path / f"bad_rank_{bad_rank}"
        export_side_adapter(bad_m, bad_rank_dir, weight_dtype=torch.float32)
        with pytest.raises(ValueError, match="shape"):
            load_side_adapter(m_cb_reload, bad_rank_dir)
        assert m_cb_reload.config.router_sem_mode == orig_mode
        with torch.no_grad():
            assert torch.equal(
                before_logits, m_cb_reload(long_ids, routing_policy="topk", force_routing="learned")
            )

    # 8. S6 explicit BlockExit local_teacher forces window_only identically to implicit teacher window_only
    for ga in (1, 2):
        m_loc_a = _tiny_block_exit_model(seed=95, dtype=torch.float32).to("cpu")
        m_loc_b = _tiny_block_exit_model(seed=95, dtype=torch.float32).to("cpu")
        m_loc_b.load_state_dict(m_loc_a.state_dict())
        seq_list = [ids_a] if ga == 1 else [ids_a, ids_b]
        r_imp = stage3_block_exit_kl_recovery(
            m_loc_a, seq_list, teacher=t_ext, local_teacher=None, teacher_tlce=True, tlce_threshold=0.0, max_steps=1, grad_accum=ga
        )
        r_exp = stage3_block_exit_kl_recovery(
            m_loc_b, seq_list, teacher=t_ext, local_teacher=t_ext, teacher_tlce=True, tlce_threshold=0.0, max_steps=1, grad_accum=ga
        )
        assert abs(r_imp.end_loss - r_exp.end_loss) < 1e-7

        m_loc_c = _tiny_block_exit_model(seed=95, dtype=torch.float32).to("cpu")
        m_loc_d = _tiny_block_exit_model(seed=95, dtype=torch.float32).to("cpu")
        m_loc_d.load_state_dict(m_loc_c.state_dict())
        pair_list = [(x, x) for x in seq_list]
        r3b_imp = stage3b_kl_anchored_sft(
            m_loc_c, pair_list, teacher=t_ext, local_teacher=None, teacher_tlce=True, tlce_threshold=0.0, max_steps=1, grad_accum=ga
        )
        r3b_exp = stage3b_kl_anchored_sft(
            m_loc_d, pair_list, teacher=t_ext, local_teacher=t_ext, teacher_tlce=True, tlce_threshold=0.0, max_steps=1, grad_accum=ga
        )
        assert abs(r3b_imp.end_loss - r3b_exp.end_loss) < 1e-7

    # 9. S7: Orthogonal signals sharing constant 3.7 column give 0.0 before & after scaling by 5,
    #    and finite 1e308-scaled inputs stay exact without overflow or Cholesky error.
    t_idx = torch.arange(512, dtype=torch.float64)
    col_c = torch.full((512, 1), 3.7, dtype=torch.float64)
    h_orth = torch.cat([torch.sin(t_idx * (2.0 * math.pi / 512.0)).unsqueeze(1), col_c], dim=1)
    z_orth = torch.cat([torch.cos(t_idx * (2.0 * math.pi / 512.0)).unsqueeze(1), col_c], dim=1)
    d_o1 = sadl_capacity_diagnostics(h_orth, z_orth, snr=10.0)
    d_o5 = sadl_capacity_diagnostics(h_orth * 5.0, z_orth * 5.0, snr=10.0)
    assert d_o1["k_tr"] < 1e-12 and d_o5["k_tr"] < 1e-12

    h_base = torch.randn(256, 16, dtype=torch.float64)
    h_base = h_base / h_base.abs().max()
    z_base = h_base @ q_orth
    d_unit = sadl_capacity_diagnostics(h_base, z_base, snr=10.0)
    d_huge = sadl_capacity_diagnostics(h_base * 1e308, z_base * 1e308, snr=10.0)
    assert abs(d_huge["k_exc"] - d_unit["k_exc"]) < 1e-12
    assert abs(d_huge["centered_energy_fraction"] - d_unit["centered_energy_fraction"]) < 1e-12
    assert abs(d_huge["k_tr"] - d_unit["k_tr"]) < 1e-12
