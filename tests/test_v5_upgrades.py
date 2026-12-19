"""Ark-GDN V5 tests: residual SiLU MLP router, lag-1 Bayesian prior z-score, 2-token carry bridge,
Householder allow_neg_eigval GDN, value-impact oracle + ListNet KL, Stage-3 router co-training,
two-pass calibration, m3tis_adapter_version=3 export/load, and CLI resume/eval guards."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from ark_gdn.block_exit import (
    BlockExitArkGDNForCausalLM,
    BlockExitConfig,
    _running_zscore_causal_lag1_prior,
    _step_running_zscore_lag1_prior,
)
from ark_gdn.distill import (
    _chunked_value_impact_oracle,
    calibrate_block_exit_thresholds,
    export_side_adapter,
    load_side_adapter,
    stage1_block_exit_transfer,
    stage3_block_exit_kl_recovery,
    stage3b_kl_anchored_sft,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _v5_cfg(**overrides) -> BlockExitConfig:
    defaults = dict(
        vocab_size=97,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        sink_tokens=4,
        local_window=16,
        block_span=4,
        target_global_kv_budget=0.25,
        router_sem_mode="zscore",
        router_sem_scale=0.6,
        router_hnov_scale=0.5,
        gdn_q_lora_rank=12,
        gdn_k_lora_rank=12,
        gdn_v_lora_rank=8,
        kv_block_size=8,
        qk_norm=True,
        attn_output_gate=True,
        router_mlp_rank=16,
        router_prior_count=16.0,
        router_block_carry=0.25,
        allow_neg_eigval=True,
    )
    defaults.update(overrides)
    return BlockExitConfig(**defaults)


def _init_nonzero_v5_adapters(model: BlockExitArkGDNForCausalLM, *, seed: int = 17) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        nn.init.normal_(model.embed_tokens.weight, std=0.05)
        for blk in model.layers:
            m = blk.mixer
            if not m.is_adapted:
                continue
            m.q_rec_lora_b.weight.normal_(0.0, 0.05)
            m.k_rec_lora_b.weight.normal_(0.0, 0.05)
            m.v_rec_lora_b.weight.normal_(0.0, 0.05)
            m.router_proj.weight.normal_(0.0, 0.1)
            if m.router_mlp_a is not None and m.router_mlp_b is not None:
                m.router_mlp_a.weight.normal_(0.0, 0.1)
                m.router_mlp_b.weight.normal_(0.0, 0.1)
            if m.router_blk_prior_mean is not None and m.router_blk_prior_std is not None:
                m.router_blk_prior_mean.normal_(0.1, 0.2)
                m.router_blk_prior_std.fill_(0.7)
            m.router_threshold.fill_(0.15)
            m.mass_proj.weight.normal_(0.0, 0.1)
            m.mass_proj.bias.fill_(-0.2)
            if m.has_integral_state:
                m.integral_gate_proj.weight.normal_(0.0, 0.1)


def _prefill_then_decode_logits(
    model: BlockExitArkGDNForCausalLM,
    ids: torch.Tensor,
    split: int,
    *,
    force_routing: str = "learned",
) -> tuple[torch.Tensor, object]:
    cache = model.create_cache(ids.shape[0], dtype=torch.float32, device=ids.device, initial_blocks=4)
    out_pf = model(ids[:, :split], cache=cache, routing_policy="threshold", force_routing=force_routing)
    chunks = [out_pf]
    for pos in range(split, ids.shape[1]):
        chunks.append(model(ids[:, pos : pos + 1], cache=cache, routing_policy="threshold", force_routing=force_routing))
    return torch.cat(chunks, dim=1), cache


def test_v5_config_validation() -> None:
    cfg = _v5_cfg()
    assert cfg.router_mlp_rank == 16
    assert cfg.router_prior_count == 16.0
    assert cfg.router_block_carry == 0.25
    assert cfg.allow_neg_eigval is True

    with pytest.raises(ValueError, match="router_mlp_rank"):
        _v5_cfg(router_mlp_rank=-1)
    with pytest.raises(ValueError, match="router_mlp_rank"):
        _v5_cfg(router_mlp_rank=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="router_prior_count"):
        _v5_cfg(router_prior_count=-0.5)
    with pytest.raises(ValueError, match="router_prior_count"):
        _v5_cfg(router_prior_count=float("nan"))
    with pytest.raises(ValueError, match="router_prior_count"):
        _v5_cfg(router_prior_count=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="router_block_carry"):
        _v5_cfg(router_block_carry=-0.1)
    with pytest.raises(ValueError, match="router_block_carry"):
        _v5_cfg(router_block_carry=float("inf"))
    with pytest.raises(ValueError, match="router_block_carry"):
        _v5_cfg(router_block_carry=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="allow_neg_eigval"):
        _v5_cfg(allow_neg_eigval=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("with_reader_and_integral", [False, True])
def test_v5_prefill_decode_exact_parity_all_features(with_reader_and_integral: bool) -> None:
    torch.manual_seed(23)
    extra = (
        dict(num_hidden_layers=3, keep_reader_layers=(1,), use_integral_state=True, integral_layers=(2,))
        if with_reader_and_integral
        else dict(num_hidden_layers=2)
    )
    cfg = _v5_cfg(**extra)
    model = BlockExitArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=torch.float32).eval()
    _init_nonzero_v5_adapters(model, seed=29)

    # Verify b_proj bias init == -1.0 when allow_neg_eigval=True (vs PyTorch uniform init near 0 when False)
    assert torch.allclose(model.layers[0].mixer.b_proj.bias, torch.full_like(model.layers[0].mixer.b_proj.bias, -1.0))
    v4_model = BlockExitArkGDNForCausalLM(_v5_cfg(allow_neg_eigval=False))
    assert not torch.allclose(v4_model.layers[0].mixer.b_proj.bias, torch.full_like(v4_model.layers[0].mixer.b_proj.bias, -1.0))

    ids = torch.randint(0, cfg.vocab_size, (2, 48), device=DEVICE)
    with torch.no_grad():
        full_logits = model(ids, routing_policy="threshold", force_routing="learned")
        # Test pre-sink (2), in-window (14), exact first eviction (21), mid-block (23), exact block boundary (28), multi-block (35)
        for split in (2, 14, 21, 23, 28, 35):
            stream_logits, cache = _prefill_then_decode_logits(model, ids, split=split)
            max_diff = (full_logits - stream_logits).abs().max().item()
            assert max_diff < 1e-4, f"V5 prefill/decode mismatch at split={split}: max_diff={max_diff}"
            assert cache.layers[0].prev_blk_tail is not None
            assert cache.layers[0].allocated_bytes() > 0


def test_v5_lag1_prior_eliminates_early_depth_blindspot() -> None:
    # Block 0 and Block 1 both have strong positive scores (+3.0); background prior is mean=0.0, std=0.5.
    scores = torch.tensor([[[3.0, 2.8, 0.0, 0.1, -0.1, 0.0]]], dtype=torch.float32)  # [B=1, H=1, N=6]
    prior_mean = torch.tensor([0.0], dtype=torch.float32)
    prior_std = torch.tensor([0.5], dtype=torch.float32)

    z_batch, b_sum, b_sq, b_cnt = _running_zscore_causal_lag1_prior(scores, prior_mean, prior_std, 16.0)
    # Block 0 must be z = clamp((3.0 - 0.0) / 0.5, -4, 4) = 4.0 (NOT 0.0 as in V4 inclusive z-score!)
    assert abs(float(z_batch[0, 0, 0].item()) - 4.0) < 1e-5
    # And an unclamped early block (1.2 -> z = 2.4) matches exact (1.2 - 0.0) / 0.5 = 2.4!
    z_unclamped, *_ = _running_zscore_causal_lag1_prior(
        torch.tensor([[[1.2]]], dtype=torch.float32), prior_mean, prior_std, 16.0
    )
    assert abs(float(z_unclamped[0, 0, 0].item()) - 2.4) < 1e-5
    # Block 1 must NOT be self-suppressed by Block 0 (still well above threshold 1.25)
    assert float(z_batch[0, 0, 1].item()) > 2.5

    # Stepwise recurrence must match vectorized lag-1 prior bit-for-bit (within FP32 eps)
    s_acc = torch.zeros((1, 1), dtype=torch.float32)
    sq_acc = torch.zeros((1, 1), dtype=torch.float32)
    cnt = 0
    z_steps = []
    for i in range(scores.shape[-1]):
        zi, s_acc, sq_acc, cnt = _step_running_zscore_lag1_prior(
            scores[:, :, i], s_acc, sq_acc, cnt, prior_mean, prior_std, 16.0
        )
        z_steps.append(zi)
    z_seq = torch.stack(z_steps, dim=-1)
    assert (z_batch - z_seq).abs().max().item() < 1e-6
    assert (b_sum - s_acc).abs().max().item() < 1e-6
    assert (b_sq - sq_acc).abs().max().item() < 1e-6
    assert b_cnt == cnt == 6

    # End-to-end _score_and_mask_blocks comparison: V4 blocks block-0 promotion at thr=1.25; V5 promotes it.
    cfg_v4 = _v5_cfg(router_prior_count=0.0, router_block_carry=0.0, router_mlp_rank=0, allow_neg_eigval=False)
    cfg_v5 = _v5_cfg(router_prior_count=16.0, router_block_carry=0.0, router_mlp_rank=0, allow_neg_eigval=False)
    m4 = BlockExitArkGDNForCausalLM(cfg_v4).layers[0].mixer
    m5 = BlockExitArkGDNForCausalLM(cfg_v5).layers[0].mixer
    with torch.no_grad():
        m4.router_threshold.fill_(1.25)
        m5.router_threshold.fill_(1.25)
        m4.router_stat_weights[:, 1].zero_()
        m5.router_stat_weights[:, 1].zero_()
        m5.router_blk_prior_mean.zero_()
        m5.router_blk_prior_std.fill_(0.5)
    T = cfg_v5.sink_tokens + cfg_v5.local_window + 3 * cfg_v5.block_span
    partial = torch.zeros((1, cfg_v5.num_kv_heads, T), dtype=torch.float32)
    # Needle in block 0: positions [S .. S+3]
    partial[:, :, cfg_v5.sink_tokens : cfg_v5.sink_tokens + cfg_v5.block_span] = 3.0
    win_mid = torch.zeros_like(partial)

    keep4, z4, *_ = m4._score_and_mask_blocks(partial, win_mid, routing_policy="threshold", global_kv_budget=None)
    keep5, z5, *_ = m5._score_and_mask_blocks(partial, win_mid, routing_policy="threshold", global_kv_budget=None)
    assert float(z4[0, 0, 0].item()) == 0.0
    assert not bool(keep4[0, 0, cfg_v5.sink_tokens].item())
    assert float(z5[0, 0, 0].item()) > 3.5
    assert bool(keep5[0, 0, cfg_v5.sink_tokens].item())


def test_v5_block_carry_bridges_boundary_straddle() -> None:
    cfg = _v5_cfg(router_prior_count=0.0, router_block_carry=0.25, router_mlp_rank=0, allow_neg_eigval=False)
    m = BlockExitArkGDNForCausalLM(cfg).layers[0].mixer
    with torch.no_grad():
        m.router_stat_weights[:, 1].zero_()
    S, W, B_span = cfg.sink_tokens, cfg.local_window, cfg.block_span
    T = S + W + 3 * B_span
    partial = torch.zeros((1, cfg.num_kv_heads, T), dtype=torch.float32)
    # Block 0 has a strong spike (+4.0) on its very last token (S + 3), straddling into block 1
    partial[:, :, S + B_span - 1] = 4.0
    # Block 1 has negative tail (-3.0) which MUST clamp to 0.0 carry into block 2
    partial[:, :, S + B_span : S + 2 * B_span] = -3.0
    # Block 2 has base score 0.5
    partial[:, :, S + 2 * B_span : S + 3 * B_span] = 0.5
    win_mid = torch.zeros_like(partial)

    _, raw_blk, *_, last_tail = m._score_and_mask_blocks(
        partial, win_mid, routing_policy="threshold", global_kv_budget=None, return_raw_blk_scores=True
    )
    # Block 0: top2([0, 0, 0, 4]) = (4 + 0)/2 = 2.0, prev_tail = 0 -> 2.0
    assert abs(float(raw_blk[0, 0, 0].item()) - 2.0) < 1e-5
    # Block 1: base -3.0 + 0.25 * clamp_min(max(0, 4.0), 0) = -3.0 + 1.0 = -2.0
    assert abs(float(raw_blk[0, 0, 1].item()) - (-2.0)) < 1e-5
    # Block 2: base 0.5 + 0.25 * clamp_min(-3.0, 0.0) = 0.5
    assert abs(float(raw_blk[0, 0, 2].item()) - 0.5) < 1e-5
    assert abs(float(last_tail[0, 0].item()) - 0.5) < 1e-5


def test_v5_value_impact_oracle_downranks_low_norm_quasi_sink() -> None:
    torch.manual_seed(7)
    B, H_q, H_kv, T, D = 1, 4, 2, 40, 16
    S, W = 4, 12
    q = torch.zeros((B, H_q, T, D), device=DEVICE)
    k = torch.zeros((B, H_kv, T, D), device=DEVICE)
    v = torch.ones((B, H_kv, T, D), device=DEVICE) * 0.25

    # Two old keys at j=6 (quasi-sink with tiny ||v||) and j=10 (needle with large ||v||)
    # Both receive identical high dot-product from query t=30!
    k[:, :, 6, 0] = 4.0
    k[:, :, 10, 0] = 4.0
    q[:, :, 30, 0] = 4.0
    v[:, :, 6, :] = 0.01  # low-norm quasi-sink punctuation dump
    v[:, :, 10, :] = 2.0  # high-impact semantic needle

    imp_unw = _chunked_value_impact_oracle(
        q, k, v, sink_tokens=S, local_window=W, scale=D**-0.5, value_weighted=False, chunk_q=7
    )
    imp_val = _chunked_value_impact_oracle(
        q, k, v, sink_tokens=S, local_window=W, scale=D**-0.5, value_weighted=True, chunk_q=7
    )
    # Without value weighting, j=6 and j=10 are tied
    assert abs(float(imp_unw[0, 0, 6].item()) - float(imp_unw[0, 0, 10].item())) < 1e-6
    # With value weighting, j=10 massively dominates j=6 (4.0 / 0.1 = 40x)
    assert float(imp_val[0, 0, 10].item()) > 10.0 * float(imp_val[0, 0, 6].item())

    # Query weights upweight the retrieval query t=30 relative to an unweighted query t=35
    k[:, :, 14, 1] = 4.0
    q[:, :, 35, 1] = 4.0
    v[:, :, 14, :] = 2.0
    qw = torch.ones((B, T), device=DEVICE)
    qw[:, 30] = 4.0
    imp_qw = _chunked_value_impact_oracle(
        q, k, v, sink_tokens=S, local_window=W, scale=D**-0.5, query_weights=qw, value_weighted=True, chunk_q=7
    )
    imp_no_qw = _chunked_value_impact_oracle(
        q, k, v, sink_tokens=S, local_window=W, scale=D**-0.5, query_weights=None, value_weighted=True, chunk_q=7
    )
    # Query t=30 got weight 4.0 so j=10 importance scales by exact 4.0x while j=14 (query t=35, weight 1.0) is unchanged
    assert abs(float(imp_qw[0, 0, 10].item()) / float(imp_no_qw[0, 0, 10].item()) - 4.0) < 1e-5
    assert abs(float(imp_qw[0, 0, 14].item()) - float(imp_no_qw[0, 0, 14].item())) < 1e-6

    # Chunked oracle matches chunk_q >= T (dense) identically
    imp_dense = _chunked_value_impact_oracle(
        q, k, v, sink_tokens=S, local_window=W, scale=D**-0.5, query_weights=qw, value_weighted=True, chunk_q=1024
    )
    assert (imp_qw - imp_dense).abs().max().item() < 1e-6


def test_v5_stage1_value_oracle_listnet_and_mlp_grads() -> None:
    torch.manual_seed(31)
    cfg = _v5_cfg()
    model = BlockExitArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=torch.float32)
    m0 = model.layers[0].mixer
    # Snapshot initial params
    mlp_a_0 = m0.router_mlp_a.weight.detach().clone()
    mlp_b_0 = m0.router_mlp_b.weight.detach().clone()
    prior_m_0 = m0.router_blk_prior_mean.detach().clone()
    prior_s_0 = m0.router_blk_prior_std.detach().clone()
    thr_0 = m0.router_threshold.detach().clone()

    batches = [torch.randint(0, cfg.vocab_size, (2, 48), device=DEVICE) for _ in range(3)]
    metrics = stage1_block_exit_transfer(
        model,
        batches,
        lr=1e-2,
        max_steps=2,
        value_weighted_oracle=True,
        router_listnet_weight=0.5,
    )
    assert metrics.steps == 2
    assert math.isfinite(metrics.end_loss)
    # Residual MLP router must receive gradients and update (even from zero-init router_mlp_b!)
    assert not torch.equal(m0.router_mlp_b.weight, mlp_b_0), "router_mlp_b must update in Stage 1"
    assert not torch.equal(m0.router_mlp_a.weight, mlp_a_0), "router_mlp_a must update by step 2 in Stage 1"
    # Stage-2 calibrated stats must NEVER be mutated by AdamW in Stage 1
    assert torch.equal(m0.router_blk_prior_mean, prior_m_0)
    assert torch.equal(m0.router_blk_prior_std, prior_s_0)
    assert torch.equal(m0.router_threshold, thr_0)


def test_v5_stage3_router_cotraining_and_stage3b_freeze() -> None:
    torch.manual_seed(41)
    cfg = _v5_cfg(num_hidden_layers=2)
    model = BlockExitArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=torch.float32)
    _init_nonzero_v5_adapters(model, seed=43)
    batches = [torch.randint(0, cfg.vocab_size, (2, 48), device=DEVICE) for _ in range(4)]

    # 1. With router_loss_weight == 0.0, ALL router params stay strictly frozen
    r_snap_0 = {
        k: v.detach().clone()
        for k, v in model.named_parameters()
        if any(s in k for s in ("router_proj", "router_mlp_", "router_stat_weights", "router_threshold", "router_blk_prior_"))
    }
    m3_off = stage3_block_exit_kl_recovery(
        model,
        batches[:1],
        teacher=None,
        lr=5e-3,
        max_steps=1,
        grad_accum=1,
        router_loss_weight=0.0,
    )
    assert m3_off.steps == 1
    for k, old in r_snap_0.items():
        assert torch.equal(dict(model.named_parameters())[k], old), f"{k} changed when router_loss_weight=0"

    # 2. With router_loss_weight > 0.0 + grad_checkpointing + teacher_tlce + round-robin (1 layer/step over 2 steps)
    model.set_gradient_checkpointing(True)
    try:
        r_snap_1 = {k: v.detach().clone() for k, v in model.named_parameters()}
        m3_on = stage3_block_exit_kl_recovery(
            model,
            batches[:2],
            teacher=None,
            lr=1e-2,
            max_steps=2,
            grad_accum=1,
            teacher_tlce=True,
            tlce_threshold=0.0,
            router_loss_weight=0.25,
            router_layers_per_step=1,
            value_weighted_oracle=True,
            router_listnet_weight=0.5,
        )
        assert m3_on.steps == 2 and math.isfinite(m3_on.end_loss)
        # Both layer 0 and layer 1 routers should have been hit by round-robin across 2 steps
        for lid in (0, 1):
            m = model.layers[lid].mixer
            assert not torch.equal(m.router_proj.weight, r_snap_1[f"layers.{lid}.mixer.router_proj.weight"])
            assert not torch.equal(m.router_mlp_b.weight, r_snap_1[f"layers.{lid}.mixer.router_mlp_b.weight"])
            # Calibrated stats stay frozen
            assert torch.equal(m.router_threshold, r_snap_1[f"layers.{lid}.mixer.router_threshold"])
            assert torch.equal(m.router_blk_prior_mean, r_snap_1[f"layers.{lid}.mixer.router_blk_prior_mean"])
            assert torch.equal(m.router_blk_prior_std, r_snap_1[f"layers.{lid}.mixer.router_blk_prior_std"])
            # Stat weights stay clamped within [0.3..2.0, 0..1.5, 0..1.5]
            assert (m.router_stat_weights[:, 0] >= 0.3 - 1e-6).all() and (m.router_stat_weights[:, 0] <= 2.0 + 1e-6).all()
            assert (m.router_stat_weights[:, 1] >= -1e-6).all() and (m.router_stat_weights[:, 1] <= 1.5 + 1e-6).all()
            assert (m.router_stat_weights[:, 2] >= -1e-6).all() and (m.router_stat_weights[:, 2] <= 1.5 + 1e-6).all()

        # 3. Stage 3b keeps router_mlp_* and router_blk_prior_* strictly frozen
        s3b_snap = {
            k: v.detach().clone()
            for k, v in model.named_parameters()
            if any(s in k for s in ("router_proj", "router_mlp_", "router_stat_weights", "router_threshold", "router_blk_prior_"))
        }
        m3b = stage3b_kl_anchored_sft(
            model,
            batches[:1],
            teacher=None,
            lr=5e-3,
            max_steps=1,
            grad_accum=1,
            kl_weight=1.0,
            ce_weight=0.5,
        )
        assert m3b.steps == 1 and math.isfinite(m3b.end_loss)
        for k, old in s3b_snap.items():
            assert torch.equal(dict(model.named_parameters())[k], old), f"Stage 3b mutated {k}"
    finally:
        model.set_gradient_checkpointing(False)


def test_v5_two_pass_calibration_and_v3_export_load_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(53)
    cfg = _v5_cfg()
    model = BlockExitArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=torch.float32).eval()
    _init_nonzero_v5_adapters(model, seed=59)

    cal_batches = [torch.randint(0, cfg.vocab_size, (2, 56), device=DEVICE) for _ in range(3)]
    realized = calibrate_block_exit_thresholds(model, cal_batches, target_global_kv_budget=0.25)
    assert 0.10 <= realized <= 0.50
    for blk in model.layers:
        m = blk.mixer
        assert torch.isfinite(m.router_blk_prior_mean).all()
        assert torch.isfinite(m.router_blk_prior_std).all()
        assert (m.router_blk_prior_std >= 0.05 - 1e-6).all()
        assert torch.isfinite(m.router_threshold).all()

    # Export in BF16 and verify m3tis_adapter_version=3 + FP32 prior/threshold retention
    ad_v3 = tmp_path / "adapter_v3"
    export_side_adapter(model, ad_v3, weight_dtype=torch.bfloat16)
    meta = json.loads((ad_v3 / "adapter_config.json").read_text())
    assert meta["m3tis_adapter_version"] == 3
    assert meta["router_mlp_rank"] == 16
    assert abs(float(meta["router_prior_count"]) - 16.0) < 1e-6
    assert abs(float(meta["router_block_carry"]) - 0.25) < 1e-6
    assert meta["allow_neg_eigval"] is True

    from safetensors.torch import load_file

    st_sd = load_file(str(ad_v3 / "ark_gdn_adapter.safetensors"))
    assert st_sd["layers.0.mixer.router_blk_prior_mean"].dtype == torch.float32
    assert st_sd["layers.0.mixer.router_blk_prior_std"].dtype == torch.float32
    assert st_sd["layers.0.mixer.router_threshold"].dtype == torch.float32
    assert st_sd["layers.0.mixer.router_mlp_a.weight"].dtype == torch.bfloat16
    assert st_sd["layers.0.mixer.router_mlp_b.weight"].dtype == torch.bfloat16

    # Export in FP32 and verify bit-identical load_side_adapter roundtrip
    ad_v3_f32 = tmp_path / "adapter_v3_f32"
    export_side_adapter(model, ad_v3_f32, weight_dtype=torch.float32)
    clone = BlockExitArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=torch.float32).eval()
    clone.load_state_dict(model.state_dict())
    # Scramble adapter weights on clone before loading
    with torch.no_grad():
        for k in clone.adapter_state_dict():
            dict(clone.named_parameters())[k].zero_()
    load_side_adapter(clone, ad_v3_f32)
    probe = torch.randint(0, cfg.vocab_size, (1, 48), device=DEVICE)
    with torch.no_grad():
        assert (model(probe, routing_policy="threshold") - clone(probe, routing_policy="threshold")).abs().max().item() < 1e-6

    # Verify mismatch guards reject every V5 config difference without mutating target model
    for bad_field, bad_val in (
        ("router_mlp_rank", 0),
        ("router_prior_count", 0.0),
        ("router_block_carry", 0.0),
        ("allow_neg_eigval", False),
    ):
        bad_model = BlockExitArkGDNForCausalLM(_v5_cfg(**{bad_field: bad_val})).to(device=DEVICE)
        before_w = bad_model.layers[0].mixer.router_threshold.detach().clone()
        with pytest.raises(ValueError, match=bad_field):
            load_side_adapter(bad_model, ad_v3_f32)
        assert torch.equal(bad_model.layers[0].mixer.router_threshold, before_w)

    # Legacy V4 model (no V5 features, zscore/hnov) exports version 2; pure v1 (tanh/no-hnov/no-gate) exports version 1
    v4_only = BlockExitArkGDNForCausalLM(
        _v5_cfg(router_mlp_rank=0, router_prior_count=0.0, router_block_carry=0.0, allow_neg_eigval=False)
    )
    ad_v2 = tmp_path / "adapter_v2"
    export_side_adapter(v4_only, ad_v2, weight_dtype=torch.float32)
    assert json.loads((ad_v2 / "adapter_config.json").read_text())["m3tis_adapter_version"] == 2

    v1_only = BlockExitArkGDNForCausalLM(
        _v5_cfg(
            router_sem_mode="tanh",
            router_sem_scale=0.4,
            router_hnov_scale=0.0,
            attn_output_gate=False,
            router_mlp_rank=0,
            router_prior_count=0.0,
            router_block_carry=0.0,
            allow_neg_eigval=False,
        )
    )
    ad_v1 = tmp_path / "adapter_v1"
    export_side_adapter(v1_only, ad_v1, weight_dtype=torch.float32)
    assert json.loads((ad_v1 / "adapter_config.json").read_text())["m3tis_adapter_version"] == 1


def test_v5_cli_resume_and_eval_conv_kwargs() -> None:
    distill_cli = _load_script_module("scripts/distill_side_adapter.py", "distill_side_adapter_v5_test")
    eval_cli = _load_script_module("scripts/eval_long_context.py", "eval_long_context_v5_test")

    base_state = {
        "teacher_model": "Qwen/Qwen3-4B",
        "seq_len": 2048,
        "stage3_seq_len": 4096,
        "niah_mix_prob": 0.2,
        "kv_budget": 0.10,
        "batch_size": 1,
        "grad_accum": 4,
        "router_sem_mode": "zscore",
        "router_sem_scale": 0.6,
        "router_hnov_scale": 0.5,
        "router_mlp_rank": 64,
        "router_prior_count": 16.0,
        "router_block_carry": 0.25,
        "allow_neg_eigval": True,
        "value_weighted_oracle": True,
        "router_listnet_weight": 0.5,
        "stage3_router_weight": 0.15,
        "stage3_router_layers": 4,
    }
    base_kwargs = dict(
        model_id="Qwen/Qwen3-4B",
        seq_len=2048,
        stage3_seq_len=4096,
        niah_mix_prob=0.2,
        kv_budget=0.10,
        batch_size=1,
        grad_accum=4,
        router_sem_mode="zscore",
        router_sem_scale=0.6,
        router_hnov_scale=0.5,
        router_mlp_rank=64,
        router_prior_count=16.0,
        router_block_carry=0.25,
        allow_neg_eigval=True,
        value_weighted_oracle=True,
        router_listnet_weight=0.5,
        stage3_router_weight=0.15,
        stage3_router_layers=4,
    )
    # Matching state passes
    distill_cli._validate_resume_state(base_state, **base_kwargs)

    # Every V5 mismatch raises ValueError
    for field, wrong in (
        ("router_mlp_rank", 0),
        ("router_prior_count", 0.0),
        ("router_block_carry", 0.0),
        ("allow_neg_eigval", False),
        ("value_weighted_oracle", False),
        ("router_listnet_weight", 0.0),
        ("stage3_router_weight", 0.0),
        ("stage3_router_layers", 2),
    ):
        kw = dict(base_kwargs)
        kw[field] = wrong
        with pytest.raises(ValueError, match=field):
            distill_cli._validate_resume_state(base_state, **kw)

    # _build_eval_conv_kwargs parses v3 metadata accurately and defaults legacy v1/v2 cleanly
    v3_meta = {
        "sink_tokens": 4,
        "local_window": 256,
        "block_span": 16,
        "target_global_kv_budget": 0.10,
        "gdn_q_lora_rank": 64,
        "gdn_k_lora_rank": 64,
        "gdn_v_lora_rank": 64,
        "router_mlp_rank": 64,
        "router_prior_count": 16.0,
        "router_block_carry": 0.25,
        "allow_neg_eigval": True,
    }
    conv_v3 = eval_cli._build_eval_conv_kwargs(v3_meta)
    assert conv_v3["router_mlp_rank"] == 64
    assert conv_v3["router_prior_count"] == 16.0
    assert conv_v3["router_block_carry"] == 0.25
    assert conv_v3["allow_neg_eigval"] is True

    conv_v1 = eval_cli._build_eval_conv_kwargs({"sink_tokens": 4, "local_window": 256, "block_span": 16})
    assert "router_mlp_rank" not in conv_v1
    assert "router_prior_count" not in conv_v1
    assert "router_block_carry" not in conv_v1
    assert "allow_neg_eigval" not in conv_v1

    # N4: legacy resume with stage3_router_weight=0 ignores unused stage3_router_layers
    v4_state = {k: v for k, v in base_state.items() if not k.startswith(("router_mlp", "router_prior", "router_block", "allow_neg", "value_weighted", "router_listnet", "stage3_router"))}
    v4_kw = dict(base_kwargs)
    v4_kw.update(
        router_mlp_rank=0,
        router_prior_count=0.0,
        router_block_carry=0.0,
        allow_neg_eigval=False,
        value_weighted_oracle=False,
        router_listnet_weight=0.0,
        stage3_router_weight=0.0,
        stage3_router_layers=8,
    )
    distill_cli._validate_resume_state(v4_state, **v4_kw)

    # N5: eval_long_context rejects NaN / float32 overflow / float32 underflow
    for bad_f in (float("nan"), float("inf"), 1e39, 1e-50):
        with pytest.raises(ValueError, match="router_prior_count"):
            eval_cli._build_eval_conv_kwargs({"router_prior_count": bad_f})
        with pytest.raises(ValueError, match="router_block_carry"):
            eval_cli._build_eval_conv_kwargs({"router_block_carry": bad_f})


def test_v5_load_side_adapter_strict_m3tis_parity_and_empty_calib(tmp_path):
    """S1 + N2 + N3: strict m3tis_adapter_version / f32 / non-finite prior checks without mutation,
    empty calibration error when router_prior_count > 0, and deterministic Stage-3 cursor on resume."""
    import json
    from safetensors.torch import load_file, save_file

    # 1. BlockExitConfig rejects f32 overflow/underflow
    for bad_f in (1e39, 1e-50):
        with pytest.raises(ValueError, match="float32"):
            _v5_cfg(router_prior_count=bad_f)
        with pytest.raises(ValueError, match="float32"):
            _v5_cfg(router_block_carry=bad_f)

    # 2. Export a healthy V5 v3 adapter
    cfg = _v5_cfg(num_hidden_layers=2)
    src = BlockExitArkGDNForCausalLM(cfg).eval()
    ad_dir = tmp_path / "v5_good"
    export_side_adapter(src, ad_dir)
    good_meta = json.loads((ad_dir / "adapter_config.json").read_text())
    good_sd = load_file(str(ad_dir / "ark_gdn_adapter.safetensors"))

    dst = BlockExitArkGDNForCausalLM(cfg).eval()
    orig_w = dst.layers[0].mixer.router_proj.weight.detach().clone()

    # 2a. Bad m3tis_adapter_version (1, 2, 4, None, missing with V5 fields) must all fail cleanly
    for label, mod_meta in (
        ("v1_with_v5", {**good_meta, "m3tis_adapter_version": 1}),
        ("v2_with_v5", {**good_meta, "m3tis_adapter_version": 2}),
        ("v4_unsupported", {**good_meta, "m3tis_adapter_version": 4}),
        ("v0_unsupported", {**good_meta, "m3tis_adapter_version": 0}),
        ("v_null", {**good_meta, "m3tis_adapter_version": None}),
        ("v_missing_with_v5", {k: v for k, v in good_meta.items() if k != "m3tis_adapter_version"}),
        ("prior_overflow", {**good_meta, "router_prior_count": 1e39}),
        ("prior_underflow", {**good_meta, "router_prior_count": 1e-50}),
        ("carry_overflow", {**good_meta, "router_block_carry": 1e39}),
        ("carry_underflow", {**good_meta, "router_block_carry": 1e-50}),
    ):
        d_bad = tmp_path / f"bad_{label}"
        d_bad.mkdir()
        (d_bad / "adapter_config.json").write_text(json.dumps(mod_meta))
        save_file(good_sd, str(d_bad / "ark_gdn_adapter.safetensors"))
        with pytest.raises(ValueError):
            load_side_adapter(dst, d_bad)
        assert torch.equal(dst.layers[0].mixer.router_proj.weight, orig_w), f"mutated weights on {label}"

    # 2b. Non-finite prior mean/std or threshold must fail WITHOUT mutating any weight
    for bad_key, bad_val in (
        ("layers.0.mixer.router_blk_prior_mean", float("nan")),
        ("layers.0.mixer.router_blk_prior_std", float("inf")),
        ("layers.0.mixer.router_threshold", float("nan")),
    ):
        d_nan = tmp_path / f"nan_{bad_key.split('.')[-1]}"
        d_nan.mkdir()
        (d_nan / "adapter_config.json").write_text(json.dumps(good_meta))
        bad_sd = {k: v.clone() for k, v in good_sd.items()}
        bad_sd[bad_key].fill_(bad_val)
        save_file(bad_sd, str(d_nan / "ark_gdn_adapter.safetensors"))
        with pytest.raises(ValueError, match="non-finite"):
            load_side_adapter(dst, d_nan)
        assert torch.equal(dst.layers[0].mixer.router_proj.weight, orig_w), f"mutated weights on {bad_key}"

    # 3. N2: calibrate_block_exit_thresholds raises if all sequences have T <= S + W when router_prior_count > 0
    short_batch = torch.randint(0, cfg.vocab_size, (1, cfg.sink_tokens + cfg.local_window))
    with pytest.raises(ValueError, match="cannot calibrate V5 Bayesian priors"):
        calibrate_block_exit_thresholds(dst, [short_batch])

    # 4. N3: Stage 3 round-robin cursor advances deterministically with start_step
    cfg4 = _v5_cfg(num_hidden_layers=4)
    torch.manual_seed(42)
    m_res = BlockExitArkGDNForCausalLM(cfg4)
    t_res = BlockExitArkGDNForCausalLM(cfg4).eval()
    t_res.load_state_dict(m_res.state_dict())
    b_res = [torch.randint(0, cfg4.vocab_size, (1, 160)) for _ in range(4)]
    w_before = [blk.mixer.router_mlp_b.weight.detach().clone() for blk in m_res.layers]
    # start_step=2, max_steps=3, grad_accum=1, router_layers_per_step=1 -> cursor=(2*1*1)%4 = layer 2!
    stage3_block_exit_kl_recovery(
        m_res,
        b_res,
        teacher=t_res,
        lr=1e-2,
        max_steps=3,
        start_step=2,
        grad_accum=1,
        router_loss_weight=0.5,
        router_layers_per_step=1,
    )
    changed = [not torch.equal(blk.mixer.router_mlp_b.weight, wb) for blk, wb in zip(m_res.layers, w_before)]
    assert changed == [False, False, True, False], f"expected only layer 2 co-trained on start_step=2, got {changed}"


def test_v5_1_defaults_and_v3_export(tmp_path: Path):
    """V5.1 --v5 defaults disable OOD-prone MLP & prose prior while keeping carry, Householder GDN & v3 export."""
    import argparse
    import importlib.util
    from safetensors.torch import load_file

    cli_path = Path(__file__).resolve().parents[1] / "scripts" / "distill_side_adapter.py"
    spec = importlib.util.spec_from_file_location("distill_cli_v51", cli_path)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    def _ns(**over):
        base = dict(
            v5=True,
            router_mlp_rank=None,
            router_prior_count=None,
            router_block_carry=None,
            allow_neg_eigval=None,
            value_weighted_oracle=None,
            router_listnet_weight=None,
            stage3_router_weight=None,
            stage3_router_layers=4,
        )
        base.update(over)
        return argparse.Namespace(**base)

    # Default --v5 -> V5.1 (Householder allow_neg_eigval=True on top of V4's domain-general router)
    assert cli._resolve_v5_flags(_ns()) == (0, 0.0, 0.0, True, False, 0.0, 0.0, 4)
    # Explicit opt-in still enables any V5 experimental router knob
    assert cli._resolve_v5_flags(
        _ns(
            router_mlp_rank=64,
            router_prior_count=16.0,
            router_block_carry=0.25,
            value_weighted_oracle=True,
            router_listnet_weight=0.5,
            stage3_router_weight=0.15,
        )
    ) == (64, 16.0, 0.25, True, True, 0.5, 0.15, 4)
    # Without --v5 -> pure V4 defaults
    assert cli._resolve_v5_flags(_ns(v5=False)) == (0, 0.0, 0.0, False, False, 0.0, 0.0, 4)

    # V5.1 config exports m3tis_adapter_version == 3 with no router_mlp / prior tensors and round-trips cleanly
    cfg = _v5_cfg(router_mlp_rank=0, router_prior_count=0.0, router_block_carry=0.0, allow_neg_eigval=True)
    m = BlockExitArkGDNForCausalLM(cfg)
    out_dir = tmp_path / "v51_export"
    export_side_adapter(m, out_dir)
    meta = json.loads((out_dir / "adapter_config.json").read_text())
    assert meta["m3tis_adapter_version"] == 3
    assert meta["router_mlp_rank"] == 0
    assert meta["router_prior_count"] == 0.0
    assert meta["router_block_carry"] == 0.0
    assert meta["allow_neg_eigval"] is True
    sd = load_file(str(out_dir / "ark_gdn_adapter.safetensors"))
    assert not any("router_mlp" in k or "router_blk_prior" in k for k in sd)

    dst = BlockExitArkGDNForCausalLM(cfg)
    load_side_adapter(dst, out_dir)
    assert torch.equal(dst.layers[0].mixer.router_proj.weight, m.layers[0].mixer.router_proj.weight)
