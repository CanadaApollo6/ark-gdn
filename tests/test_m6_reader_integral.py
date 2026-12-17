"""Milestone #6 tests: Selective Full-Softmax Reader layers & Integral DeltaNet slow EMA state (`arXiv:2611.32063`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from ark_gdn.block_exit import BlockExitArkGDNForCausalLM, BlockExitConfig
from ark_gdn.distill import (
    calibrate_block_exit_thresholds,
    convert_hf_to_block_exit_adapter,
    export_side_adapter,
    load_side_adapter,
    stage1_block_exit_transfer,
    stage3_block_exit_kl_recovery,
)
from ark_gdn.gdn_branch import integral_gdn_decode_step, integral_gdn_prefill


def _tiny_cfg(**overrides) -> BlockExitConfig:
    defaults = dict(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        sink_tokens=4,
        local_window=12,
        block_span=4,
        target_global_kv_budget=0.25,
        router_sem_mode="zscore",
        router_sem_scale=0.6,
        router_hnov_scale=0.5,
        gdn_q_lora_rank=8,
        gdn_k_lora_rank=8,
        gdn_v_lora_rank=8,
        kv_block_size=8,
        qk_norm=True,
        attn_output_gate=True,
    )
    defaults.update(overrides)
    return BlockExitConfig(**defaults)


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


def test_config_validation_reader_and_integral() -> None:
    cfg = _tiny_cfg(keep_reader_layers=[3, 1, 1], use_integral_state=True, integral_layers=[2, 2])
    assert cfg.keep_reader_layers == (1, 3)
    assert cfg.integral_layers == (2,)
    assert not cfg.layer_uses_integral_state(0)
    assert not cfg.layer_uses_integral_state(1)
    assert cfg.layer_uses_integral_state(2)
    assert not cfg.layer_uses_integral_state(3)

    cfg_all_int = _tiny_cfg(keep_reader_layers=(1,), use_integral_state=True)
    assert cfg_all_int.layer_uses_integral_state(0)
    assert not cfg_all_int.layer_uses_integral_state(1)
    assert cfg_all_int.layer_uses_integral_state(2)
    assert cfg_all_int.layer_uses_integral_state(3)

    # Rejects keeping every full_attention layer (0 adapted layers left)
    with pytest.raises(ValueError, match="zero adapted"):
        _tiny_cfg(keep_reader_layers=(0, 1, 2, 3))

    # Rejects invalid types / out of range
    with pytest.raises(ValueError):
        _tiny_cfg(keep_reader_layers=(True,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _tiny_cfg(keep_reader_layers="01")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _tiny_cfg(keep_reader_layers=(4,))
    with pytest.raises(ValueError):
        _tiny_cfg(keep_reader_layers=(-1,))

    # Rejects non-bool use_integral_state (S2)
    with pytest.raises(ValueError, match="use_integral_state must be a bool"):
        _tiny_cfg(use_integral_state="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="use_integral_state must be a bool"):
        _tiny_cfg(use_integral_state=1)  # type: ignore[arg-type]

    # Rejects inconsistent sliding_attention vs layer_sliding_windows metadata (S3)
    with pytest.raises(ValueError, match="requires a non-None layer_sliding_windows"):
        _tiny_cfg(
            layer_types=["sliding_attention", "full_attention", "full_attention", "full_attention"],
            layer_sliding_windows=None,
        )
    with pytest.raises(ValueError, match="requires a non-None layer_sliding_windows"):
        _tiny_cfg(
            layer_types=["sliding_attention", "full_attention", "full_attention", "full_attention"],
            layer_sliding_windows=[None, None, None, None],
        )
    with pytest.raises(ValueError, match="only valid when layer_types"):
        _tiny_cfg(
            layer_types=["full_attention", "full_attention", "full_attention", "full_attention"],
            layer_sliding_windows=[16, None, None, None],
        )

    # Rejects integral_layers when use_integral_state=False
    with pytest.raises(ValueError, match="use_integral_state=False"):
        _tiny_cfg(use_integral_state=False, integral_layers=(0,))

    # Rejects overlap between integral_layers and keep_reader_layers
    with pytest.raises(ValueError, match="overlaps keep_reader_layers"):
        _tiny_cfg(keep_reader_layers=(1,), use_integral_state=True, integral_layers=(1,))

    # Rejects targeting linear_attention or sliding_attention layers
    with pytest.raises(ValueError, match="full_attention"):
        _tiny_cfg(
            layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
            keep_reader_layers=(0,),
        )
    with pytest.raises(ValueError, match="full_attention"):
        _tiny_cfg(
            layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
            use_integral_state=True,
            integral_layers=(2,),
        )
    with pytest.raises(ValueError, match="sliding_window"):
        _tiny_cfg(
            layer_sliding_windows=[16, None, 16, None],
            keep_reader_layers=(0,),
        )
    with pytest.raises(ValueError, match="sliding_window"):
        _tiny_cfg(
            layer_sliding_windows=[16, None, 16, None],
            use_integral_state=True,
            integral_layers=(2,),
        )


def test_keep_reader_layers_architecture_and_parity() -> None:
    torch.manual_seed(11)
    cfg = _tiny_cfg(keep_reader_layers=(1, 3))
    model = BlockExitArkGDNForCausalLM(cfg).eval()
    model.freeze_backbone()

    assert model.layers[0].mixer.is_adapted and not model.layers[0].mixer.is_kept_reader
    assert model.layers[1].mixer.is_kept_reader and not model.layers[1].mixer.is_adapted
    assert model.layers[2].mixer.is_adapted and not model.layers[2].mixer.is_kept_reader
    assert model.layers[3].mixer.is_kept_reader and not model.layers[3].mixer.is_adapted

    adapter_keys = set(model.adapter_state_dict().keys())
    assert any(k.startswith("layers.0.mixer.") for k in adapter_keys)
    assert any(k.startswith("layers.2.mixer.") for k in adapter_keys)
    assert not any(k.startswith("layers.1.mixer.") for k in adapter_keys)
    assert not any(k.startswith("layers.3.mixer.") for k in adapter_keys)

    # Kept Reader layer matches dense all_kv output identically
    x_probe = torch.randn(2, 30, cfg.hidden_size)
    with torch.no_grad():
        r_learned = model.layers[1].mixer(x_probe, rotary=model.rotary, force_routing="learned")
        r_all_kv = model.layers[1].mixer(x_probe, rotary=model.rotary, force_routing="all_kv")
    assert torch.allclose(r_learned, r_all_kv, atol=1e-6)

    # Give non-trivial adapter weights so GDN & router actively contribute on adapted layers
    with torch.no_grad():
        for idx in (0, 2):
            m = model.layers[idx].mixer
            m.router_threshold.fill_(0.0)
            m.mass_proj.bias.fill_(0.0)
            m.q_rec_lora_b.weight.normal_(std=0.05)
            m.k_rec_lora_b.weight.normal_(std=0.05)
            m.v_rec_lora_b.weight.normal_(std=0.05)

    ids = torch.randint(0, cfg.vocab_size, (2, 38))
    with torch.no_grad():
        full_logits = model(ids, routing_policy="threshold", force_routing="learned")
        for split in (2, 8, 16, 22, 30):
            stream_logits, cache = _prefill_then_decode_logits(model, ids, split=split)
            max_diff = (full_logits - stream_logits).abs().max().item()
            assert max_diff < 1e-4, f"keep_reader prefill+decode mismatch at split={split}: {max_diff}"

        # Inspect cache layout & memory stats
        assert cache.layers[1].is_kept_reader and cache.layers[1].gdn_state is None
        assert cache.layers[1].global_kv is not None
        assert int(cache.layers[1].global_kv.kv_lens[0, 0].item()) == ids.shape[1]
        stats = cache.memory_stats()
        assert stats["global_paged_kv_mib"] > 0.0
        assert 0.0 <= stats["global_retained_fraction"] <= 1.0


def test_keep_reader_layers_distill_and_export_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(22)
    cfg = _tiny_cfg(keep_reader_layers=(1,))
    student = BlockExitArkGDNForCausalLM(cfg)
    student.freeze_backbone()

    # Snapshot kept-reader backbone weights before distillation
    reader_before = {k: v.detach().clone() for k, v in student.layers[1].state_dict().items()}
    batches = [torch.randint(0, cfg.vocab_size, (2, 32)) for _ in range(4)]

    m1 = stage1_block_exit_transfer(student, batches[:2], lr=5e-3, max_steps=2)
    assert m1.steps == 2 and math.isfinite(m1.end_loss)
    m3 = stage3_block_exit_kl_recovery(student, batches[2:], lr=3e-3, max_steps=2, grad_accum=1)
    assert m3.steps == 2 and math.isfinite(m3.end_loss)
    ret = calibrate_block_exit_thresholds(student, batches[:2])
    assert 0.0 <= ret <= 1.0

    for k, v_prev in reader_before.items():
        assert torch.equal(student.layers[1].state_dict()[k], v_prev), f"Kept Reader param {k} mutated!"

    ad_dir = export_side_adapter(student, tmp_path / "reader_adapter", weight_dtype=torch.float32)
    meta = json.loads((ad_dir / "adapter_config.json").read_text())
    assert meta["keep_reader_layers"] == [1]
    assert meta["m3tis_adapter_version"] == 2

    # Roundtrip into fresh clone with same backbone
    clone = BlockExitArkGDNForCausalLM(cfg)
    clone.load_state_dict(student.state_dict())
    with torch.no_grad():
        for p in clone.adapter_state_dict().values():
            p.zero_()
    load_side_adapter(clone, ad_dir)
    student.eval()
    clone.eval()
    probe = torch.randint(0, cfg.vocab_size, (1, 30))
    with torch.no_grad():
        assert (student(probe) - clone(probe)).abs().max().item() < 1e-6

    # Mismatch rejection leaves target completely untouched
    wrong_model = BlockExitArkGDNForCausalLM(_tiny_cfg(keep_reader_layers=(2,)))
    wrong_model.config.router_sem_scale = 0.77
    snap = {k: v.detach().clone() for k, v in wrong_model.state_dict().items()}
    with pytest.raises(ValueError, match="keep_reader_layers"):
        load_side_adapter(wrong_model, ad_dir)
    assert wrong_model.config.router_sem_scale == pytest.approx(0.77)
    for k, v_prev in snap.items():
        assert torch.equal(wrong_model.state_dict()[k], v_prev)

    # Missing adapter_config.json rejected when keep_reader_layers is set
    (ad_dir / "adapter_config.json").unlink()
    with pytest.raises(ValueError, match="missing adapter_config.json"):
        load_side_adapter(clone, ad_dir)


def test_convert_hf_with_keep_reader_and_integral() -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(33)
    hf_cfg = Qwen3Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    hf_model = Qwen3ForCausalLM(hf_cfg).eval()
    student = convert_hf_to_block_exit_adapter(
        hf_model,
        sink_tokens=4,
        local_window=12,
        block_span=4,
        gdn_q_lora_rank=8,
        gdn_k_lora_rank=8,
        gdn_v_lora_rank=8,
        keep_reader_layers=[1],
        use_integral_state=True,
        integral_layers=[2],
    ).eval()

    assert student.layers[0].mixer.is_adapted and not student.layers[0].mixer.has_integral_state
    assert student.layers[1].mixer.is_kept_reader and not student.layers[1].mixer.is_adapted
    assert student.layers[2].mixer.is_adapted and student.layers[2].mixer.has_integral_state
    assert student.layers[3].mixer.is_adapted and not student.layers[3].mixer.has_integral_state

    # Verify integral adapter params are FP32 and trainable while backbone is frozen
    trainable = {n: p for n, p in student.named_parameters() if p.requires_grad}
    assert "layers.2.mixer.integral_lambda_logit" in trainable
    assert "layers.2.mixer.integral_gate_proj.weight" in trainable
    assert "layers.2.mixer.integral_gate_proj.bias" in trainable
    assert "layers.2.mixer.integral_scale" in trainable
    assert all(p.dtype == torch.float32 for p in trainable.values())
    assert not any(n.startswith("layers.1.mixer.") for n in trainable)

    ids = torch.randint(0, hf_cfg.vocab_size, (2, 24))
    with torch.no_grad():
        hf_logits = hf_model(ids).logits
        st_logits = student(ids, force_routing="all_kv")
    assert (hf_logits - st_logits).abs().max().item() < 1e-4


@pytest.mark.parametrize("allow_neg_eigval", [False, True])
def test_integral_gdn_prefill_vs_decode_parity_and_slow_ema_retention(allow_neg_eigval: bool) -> None:
    torch.manual_seed(44)
    B, T, H_q, H_kv, D = 2, 20, 4, 2, 8
    q = torch.randn(B, T, H_q, D)
    k = torch.randn(B, T, H_kv, D)
    v = torch.randn(B, T, H_kv, D)
    g = -torch.rand(B, T, H_kv) * 0.4
    beta = torch.sigmoid(torch.randn(B, T, H_kv))
    keep_mask = torch.rand(B, T, H_kv) < 0.3
    lam = torch.tensor([0.05, 0.01], dtype=torch.float32)

    o_gdn_pf, o_int_pf, final_pf = integral_gdn_prefill(
        q, k, v, g, beta, lam, keep_mask=keep_mask, output_final_state=True, allow_neg_eigval=allow_neg_eigval
    )
    assert final_pf is not None
    state = (torch.zeros(B, H_kv, D, D), torch.zeros(B, H_kv, D, D))
    og_steps, oi_steps = [], []
    for t in range(T):
        og, oi, state = integral_gdn_decode_step(
            q[:, t : t + 1],
            k[:, t : t + 1],
            v[:, t : t + 1],
            g[:, t : t + 1],
            beta[:, t : t + 1],
            lam,
            keep_mask=keep_mask[:, t : t + 1],
            state=state,
            allow_neg_eigval=allow_neg_eigval,
        )
        og_steps.append(og)
        oi_steps.append(oi)

    assert (o_gdn_pf - torch.cat(og_steps, dim=1)).abs().max().item() < 1e-5
    assert (o_int_pf - torch.cat(oi_steps, dim=1)).abs().max().item() < 1e-5
    assert (final_pf[0] - state[0]).abs().max().item() < 1e-5
    assert (final_pf[1] - state[1]).abs().max().item() < 1e-5

    # Slow EMA state X_t retains early writes orders of magnitude longer than fast S_t under heavy decay
    T_long = 32
    k0 = torch.zeros(1, T_long, 1, D)
    v0 = torch.zeros(1, T_long, 1, D)
    k0[0, 0, 0, 0] = 1.0
    v0[0, 0, 0, 1] = 1.0
    q0 = k0[:, 0:1].expand(1, T_long, 1, D).clone()
    g_fast = torch.full((1, T_long, 1), -1.0)
    b_once = torch.zeros(1, T_long, 1)
    b_once[0, 0, 0] = 1.0
    lam_slow = torch.tensor([1.0 / 32.0])
    o_fast, o_slow, _ = integral_gdn_prefill(q0, k0, v0, g_fast, b_once, lam_slow)
    fast_final = o_fast[0, -1, 0, 1].abs().item()
    slow_final = o_slow[0, -1, 0, 1].abs().item()
    assert fast_final < 1e-10
    assert slow_final > 1e-3
    assert slow_final > fast_final * 1e6


@pytest.mark.parametrize(
    "keep_reader_layers,integral_layers",
    [
        ((), ()),
        ((0,), (2,)),
    ],
)
def test_integral_state_block_exit_parity_training_and_export(
    tmp_path: Path,
    keep_reader_layers: tuple[int, ...],
    integral_layers: tuple[int, ...],
) -> None:
    torch.manual_seed(55)
    cfg = _tiny_cfg(
        keep_reader_layers=keep_reader_layers,
        use_integral_state=True,
        integral_layers=integral_layers,
    )
    model = BlockExitArkGDNForCausalLM(cfg)
    model.freeze_backbone()

    # Give non-trivial integral gate & lambda so both fast S and slow X actively affect logits
    with torch.no_grad():
        for blk in model.layers:
            m = blk.mixer
            if not m.is_adapted:
                continue
            m.router_threshold.fill_(0.0)
            m.mass_proj.bias.fill_(0.0)
            m.q_rec_lora_b.weight.normal_(std=0.05)
            m.k_rec_lora_b.weight.normal_(std=0.05)
            m.v_rec_lora_b.weight.normal_(std=0.05)
            if m.has_integral_state:
                m.integral_lambda_logit.fill_(-2.0)
                m.integral_gate_proj.weight.normal_(std=0.1)
                m.integral_gate_proj.bias.fill_(0.5)

    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 38))
    with torch.no_grad():
        full_logits = model(ids, routing_policy="threshold", force_routing="learned")
        for split in (2, 10, 16, 21, 31):
            stream_logits, cache = _prefill_then_decode_logits(model, ids, split=split)
            max_diff = (full_logits - stream_logits).abs().max().item()
            assert max_diff < 1e-4, f"integral prefill+decode mismatch at split={split}: {max_diff}"

        # Verify cache state accounting matches exact layer layout
        expected_state_matrices = 0
        for idx, lc in enumerate(cache.layers):
            if idx in keep_reader_layers:
                assert lc.is_kept_reader and lc.gdn_state is None and lc.integral_state is None
            else:
                assert lc.gdn_state is not None
                expected_state_matrices += 1
                if cfg.layer_uses_integral_state(idx):
                    assert lc.integral_state is not None
                    expected_state_matrices += 1
                else:
                    assert lc.integral_state is None
        expected_mib = (
            expected_state_matrices * ids.shape[0] * cfg.num_kv_heads * cfg.head_dim * cfg.head_dim * 4
        ) / (1024.0 ** 2)
        assert cache.memory_stats()["gdn_state_mib"] == pytest.approx(expected_mib, rel=1e-6)

    # Verify Stage 1 & Stage 3 actually update integral_lambda_logit, integral_gate_proj, integral_scale
    int_layer_idx = integral_layers[0] if integral_layers else 0
    m_int = model.layers[int_layer_idx].mixer
    lam_before = m_int.integral_lambda_logit.detach().clone()
    gate_before = m_int.integral_gate_proj.bias.detach().clone()
    scale_before = m_int.integral_scale.detach().clone()
    backbone_before = model.embed_tokens.weight.detach().clone()

    batches = [torch.randint(0, cfg.vocab_size, (2, 32)) for _ in range(4)]
    stage1_block_exit_transfer(model, batches[:2], lr=1e-2, max_steps=2)
    stage3_block_exit_kl_recovery(model, batches[2:], lr=1e-2, max_steps=2, grad_accum=1)

    assert not torch.equal(m_int.integral_lambda_logit, lam_before)
    assert not torch.equal(m_int.integral_gate_proj.bias, gate_before)
    assert not torch.equal(m_int.integral_scale, scale_before)
    assert torch.equal(model.embed_tokens.weight, backbone_before)

    # Export in BF16 and verify FP32 preservation for integral_lambda_logit & integral_scale + exact reload
    ad_dir = export_side_adapter(model, tmp_path / "int_adapter", weight_dtype=torch.bfloat16)
    meta = json.loads((ad_dir / "adapter_config.json").read_text())
    assert meta["use_integral_state"] is True
    assert meta["integral_layers"] == list(integral_layers)
    assert meta["keep_reader_layers"] == list(keep_reader_layers)
    assert meta["m3tis_adapter_version"] == 2

    from safetensors.torch import load_file

    raw_sd = load_file(str(ad_dir / "ark_gdn_adapter.safetensors"))
    assert raw_sd[f"layers.{int_layer_idx}.mixer.integral_lambda_logit"].dtype == torch.float32
    assert raw_sd[f"layers.{int_layer_idx}.mixer.integral_scale"].dtype == torch.float32

    # Reload onto fresh clone with same backbone
    clone = BlockExitArkGDNForCausalLM(cfg)
    clone.load_state_dict(model.state_dict())
    with torch.no_grad():
        for p in clone.adapter_state_dict().values():
            p.zero_()
    load_side_adapter(clone, ad_dir)
    assert torch.equal(clone.layers[int_layer_idx].mixer.integral_lambda_logit, m_int.integral_lambda_logit)
    assert torch.equal(clone.layers[int_layer_idx].mixer.integral_scale, m_int.integral_scale)

    # Reject mismatched use_integral_state / integral_layers without mutating target
    bad_target = BlockExitArkGDNForCausalLM(_tiny_cfg(keep_reader_layers=keep_reader_layers, use_integral_state=False))
    snap = {k: v.detach().clone() for k, v in bad_target.state_dict().items()}
    with pytest.raises(ValueError, match="use_integral_state"):
        load_side_adapter(bad_target, ad_dir)
    for k, v_prev in snap.items():
        assert torch.equal(bad_target.state_dict()[k], v_prev)

    if integral_layers:
        bad_subset = BlockExitArkGDNForCausalLM(
            _tiny_cfg(keep_reader_layers=keep_reader_layers, use_integral_state=True, integral_layers=(1,))
        )
        with pytest.raises(ValueError, match="integral_layers"):
            load_side_adapter(bad_subset, ad_dir)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 FLA integral decode parity")
def test_integral_gdn_cuda_bf16_decode_parity() -> None:
    torch.manual_seed(66)
    dev = torch.device("cuda")
    B, T, H_q, H_kv, D = 2, 12, 4, 2, 16
    q = torch.randn(B, T, H_q, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, T, H_kv, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B, T, H_kv, D, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(B, T, H_kv, device=dev, dtype=torch.float32) * 0.3
    beta = torch.sigmoid(torch.randn(B, T, H_kv, device=dev, dtype=torch.bfloat16))
    keep_mask = torch.rand(B, T, H_kv, device=dev) < 0.25
    lam = torch.tensor([0.05, 0.01], device=dev, dtype=torch.float32)

    o_gdn_pf, o_int_pf, final_pf = integral_gdn_prefill(
        q, k, v, g, beta, lam, keep_mask=keep_mask, output_final_state=True
    )
    assert final_pf is not None
    state = (
        torch.zeros(B, H_kv, D, D, device=dev, dtype=torch.float32),
        torch.zeros(B, H_kv, D, D, device=dev, dtype=torch.float32),
    )
    og_steps, oi_steps = [], []
    for t in range(T):
        og, oi, state = integral_gdn_decode_step(
            q[:, t : t + 1],
            k[:, t : t + 1],
            v[:, t : t + 1],
            g[:, t : t + 1],
            beta[:, t : t + 1],
            lam,
            keep_mask=keep_mask[:, t : t + 1],
            state=state,
        )
        og_steps.append(og)
        oi_steps.append(oi)

    assert (o_gdn_pf.float() - torch.cat(og_steps, dim=1).float()).abs().max().item() < 5e-2
    assert (o_int_pf.float() - torch.cat(oi_steps, dim=1).float()).abs().max().item() < 5e-2
    assert (final_pf[0] - state[0]).abs().max().item() < 5e-2
    assert (final_pf[1] - state[1]).abs().max().item() < 5e-2

    # Regression for S1: small nonzero keys (2^-10 and 2^-14) must match FP32 F.normalize parity on CUDA BF16!
    for key_scale in (2.0 ** -10, 2.0 ** -14):
        k_small = (k.float() / k.float().norm(dim=-1, keepdim=True).clamp_min(1e-12) * key_scale).to(torch.bfloat16)
        og_pf_s, oi_pf_s, fin_pf_s = integral_gdn_prefill(
            q, k_small, v, g, beta, lam, keep_mask=keep_mask, output_final_state=True
        )
        assert fin_pf_s is not None
        st_s = (
            torch.zeros(B, H_kv, D, D, device=dev, dtype=torch.float32),
            torch.zeros(B, H_kv, D, D, device=dev, dtype=torch.float32),
        )
        og_s_list, oi_s_list = [], []
        for t in range(T):
            og_t, oi_t, st_s = integral_gdn_decode_step(
                q[:, t : t + 1],
                k_small[:, t : t + 1],
                v[:, t : t + 1],
                g[:, t : t + 1],
                beta[:, t : t + 1],
                lam,
                keep_mask=keep_mask[:, t : t + 1],
                state=st_s,
            )
            og_s_list.append(og_t)
            oi_s_list.append(oi_t)
        assert (og_pf_s.float() - torch.cat(og_s_list, dim=1).float()).abs().max().item() < 5e-2
        assert (oi_pf_s.float() - torch.cat(oi_s_list, dim=1).float()).abs().max().item() < 5e-2
        assert (fin_pf_s[0] - st_s[0]).abs().max().item() < 5e-2
        assert (fin_pf_s[1] - st_s[1]).abs().max().item() < 5e-2

    # Layer-level BF16 CUDA parity with qk_norm=False and tiny projected keys (2^-14) at first eviction
    cfg_small = _tiny_cfg(
        num_hidden_layers=1,
        sink_tokens=1,
        local_window=3,
        block_span=1,
        qk_norm=False,
        attn_output_gate=False,
        use_integral_state=True,
    )
    m_small = BlockExitArkGDNForCausalLM(cfg_small).to(device=dev, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        mix = m_small.layers[0].mixer
        mix.k_proj.weight.mul_(2.0 ** -14)
        mix.router_threshold.fill_(1e6)  # force eviction into GDN + integral state
        mix.mass_proj.bias.fill_(-5.0)
        mix.integral_lambda_logit.fill_(0.0)
        mix.integral_gate_proj.bias.fill_(1.0)
    ids_small = torch.randint(0, cfg_small.vocab_size, (1, 8), device=dev)
    with torch.no_grad():
        pf_logits = m_small(ids_small, routing_policy="threshold", force_routing="learned")
        cache = m_small.create_cache(1, dtype=torch.bfloat16, device=dev, initial_blocks=2)
        out0 = m_small(ids_small[:, :3], cache=cache, routing_policy="threshold", force_routing="learned")
        outs = [out0]
        for pos in range(3, 8):
            outs.append(m_small(ids_small[:, pos : pos + 1], cache=cache, routing_policy="threshold", force_routing="learned"))
        dec_logits = torch.cat(outs, dim=1)
        assert (pf_logits.float() - dec_logits.float()).abs().max().item() < 5e-2


def test_scripts_v4_and_m6_cli_plumbing_and_resume_validation(tmp_path: Path) -> None:
    import importlib.util
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    d_spec = importlib.util.spec_from_file_location("distill_side_adapter_v4m6", repo / "scripts" / "distill_side_adapter.py")
    assert d_spec and d_spec.loader
    d_mod = importlib.util.module_from_spec(d_spec)
    d_spec.loader.exec_module(d_mod)

    e_spec = importlib.util.spec_from_file_location("eval_long_context_v4m6", repo / "scripts" / "eval_long_context.py")
    assert e_spec and e_spec.loader
    e_mod = importlib.util.module_from_spec(e_spec)
    e_spec.loader.exec_module(e_mod)

    # 1. eval_long_context._build_eval_conv_kwargs forwards M6 config fields & validates types
    conv_kw = e_mod._build_eval_conv_kwargs(
        {
            "sink_tokens": 4,
            "local_window": 64,
            "block_span": 16,
            "keep_reader_layers": [28, 24, 24],
            "use_integral_state": True,
            "integral_layers": [12, 8],
        }
    )
    assert conv_kw["keep_reader_layers"] == (24, 28)
    assert conv_kw["use_integral_state"] is True
    assert conv_kw["integral_layers"] == (8, 12)
    with pytest.raises(ValueError, match="use_integral_state must be bool"):
        e_mod._build_eval_conv_kwargs({"use_integral_state": "true"})
    with pytest.raises(ValueError, match="keep_reader_layers entries must be ints"):
        e_mod._build_eval_conv_kwargs({"keep_reader_layers": [True]})

    # 2. _resolve_sentence_end_ids + mix_boundary_repetitions
    class _FakeTok:
        eos_token_id = 99

        def get_vocab(self):
            return {"hello": 1, ".": 2, "world!": 3, "foo?\u0120": 4, "\u010a": 5, "a.b": 6, "bar\u2581": 7}

    end_ids = d_mod._resolve_sentence_end_ids(_FakeTok())
    assert end_ids == (2, 3, 4, 5, 99)

    raw_batch = torch.randint(10, 80, (2, 256), dtype=torch.long)
    raw_batch[:, 20] = 2
    orig_copy = raw_batch.clone()
    aug_batches = list(
        d_mod.mix_boundary_repetitions(iter([raw_batch]), prob=1.0, span_len=32, min_gap=32, sentence_end_ids=end_ids, seed=7)
    )
    assert len(aug_batches) == 1
    assert aug_batches[0].shape == raw_batch.shape
    assert torch.equal(raw_batch, orig_copy), "mix_boundary_repetitions must not mutate input tensor"
    assert not torch.equal(aug_batches[0], orig_copy), "prob=1.0 must inject copied spans"

    # 3. _validate_resume_state checks M6 architecture compatibility & V4 settings
    base_state = {
        "teacher_model": "Qwen/Qwen3-4B",
        "seq_len": 1024,
        "stage3_seq_len": 4096,
        "niah_mix_prob": 0.15,
        "kv_budget": 0.10,
        "batch_size": 1,
        "grad_accum": 4,
    }
    base_kw = dict(
        model_id="Qwen/Qwen3-4B",
        seq_len=1024,
        stage3_seq_len=4096,
        niah_mix_prob=0.15,
        kv_budget=0.10,
        batch_size=1,
        grad_accum=4,
    )
    # Legacy checkpoint without keep_reader_layers cannot resume with --keep-reader-layers 24 28
    with pytest.raises(ValueError, match="Resume keep_reader_layers mismatch"):
        d_mod._validate_resume_state(base_state, keep_reader_layers=[24, 28], **base_kw)
    with pytest.raises(ValueError, match="Resume use_integral_state mismatch"):
        d_mod._validate_resume_state(base_state, use_integral_state=True, **base_kw)
    # Matching M6 + V4 state validates cleanly (order/duplicates normalized)
    v4_state = {
        **base_state,
        "teacher_tlce": True,
        "tlce_threshold": 1.0,
        "tlce_max_weight": 5.0,
        "repeat_mix_prob": 0.10,
        "stage1_repeat_mix_prob": 0.10,
        "repeat_span_len": 64,
        "keep_reader_layers": [24, 28],
        "use_integral_state": False,
        "integral_layers": [],
    }
    d_mod._validate_resume_state(
        v4_state,
        teacher_tlce=True,
        tlce_threshold=1.0,
        tlce_max_weight=5.0,
        repeat_mix_prob=0.10,
        stage1_repeat_mix_prob=0.10,
        repeat_span_len=64,
        keep_reader_layers=[28, 24],
        use_integral_state=False,
        integral_layers=[],
        adapter_config={"keep_reader_layers": [24, 28], "use_integral_state": False, "integral_layers": []},
        **base_kw,
    )
    with pytest.raises(ValueError, match="Resume adapter_config keep_reader_layers mismatch"):
        d_mod._validate_resume_state(
            v4_state,
            keep_reader_layers=[24, 28],
            adapter_config={"keep_reader_layers": [24]},
            **base_kw,
        )

    # 4. CLI fail-fast validation via subprocess (no model download)
    script = str(repo / "scripts" / "distill_side_adapter.py")
    bad_invocations = [
        (["--model", "dummy/m", "--integral-layers", "1"], "--integral-layers requires --use-integral-state"),
        (
            ["--model", "dummy/m", "--keep-reader-layers", "2", "--use-integral-state", "--integral-layers", "2"],
            "cannot overlap --keep-reader-layers",
        ),
        (["--model", "dummy/m", "--unfreeze-moe-routers"], "--unfreeze-moe-routers requires --stage3b-steps > 0"),
        (
            ["--model", "dummy/m", "--stage3b-steps", "3", "--stage3b-kl-weight", "0", "--stage3b-ce-weight", "0"],
            "--stage3b-steps > 0 requires --stage3b-kl-weight > 0 or --stage3b-ce-weight > 0",
        ),
        (["--model", "dummy/m", "--tlce-max-weight", "0.5"], "--tlce-max-weight must be finite and >= 1.0"),
    ]
    for extra_args, expected_err in bad_invocations:
        proc = subprocess.run(
            [sys.executable, script, "--out-dir", str(tmp_path / "bad"), *extra_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"expected failure for {extra_args}"
        assert expected_err in proc.stderr, f"expected {expected_err!r} in stderr, got: {proc.stderr}"

    # 5. S2: _validate_resume_state rejects shrinking completed steps or shifting earlier boundaries
    mid_s3b_state = {**v4_state, "stage": "stage3b", "stage1_step": 10, "stage3_step": 6, "stage3b_step": 3}
    with pytest.raises(ValueError, match="cannot shrink --stage3b-steps=0 below completed stage3b_step=3"):
        d_mod._validate_resume_state(mid_s3b_state, stage1_steps=10, stage3_steps=6, stage3b_steps=0, **base_kw)
    with pytest.raises(ValueError, match="cannot change --stage3-steps=8 after Stage 3b started"):
        d_mod._validate_resume_state(mid_s3b_state, stage1_steps=10, stage3_steps=8, stage3b_steps=5, **base_kw)
    with pytest.raises(ValueError, match="cannot change --stage1-steps=12 after later stages started"):
        d_mod._validate_resume_state(mid_s3b_state, stage1_steps=12, stage3_steps=6, stage3b_steps=5, **base_kw)
    # Valid resume extending active stage3b succeeds
    d_mod._validate_resume_state(mid_s3b_state, stage1_steps=10, stage3_steps=6, stage3b_steps=5, **base_kw)
    # Valid resume extending active stage3 when stage3b hasn't started
    mid_s3_state = {**v4_state, "stage": "stage3", "stage1_step": 10, "stage3_step": 6, "stage3b_step": 0}
    d_mod._validate_resume_state(mid_s3_state, stage1_steps=10, stage3_steps=8, stage3b_steps=4, **base_kw)
    with pytest.raises(ValueError, match="cannot shrink --stage3-steps=4 below completed stage3_step=6"):
        d_mod._validate_resume_state(mid_s3_state, stage1_steps=10, stage3_steps=4, stage3b_steps=0, **base_kw)

    # 6. S6: mix_boundary_repetitions start_batch yields bit-exact resumed batches
    raw_seq = [torch.randint(10, 80, (1, 256), dtype=torch.long) for _ in range(8)]
    for t in raw_seq:
        t[:, 20] = 2
    cont = list(
        d_mod.mix_boundary_repetitions(
            iter(raw_seq), prob=0.5, span_len=32, min_gap=32, sentence_end_ids=end_ids, seed=353, start_batch=0
        )
    )
    resumed = list(
        d_mod.mix_boundary_repetitions(
            iter(raw_seq[5:]), prob=0.5, span_len=32, min_gap=32, sentence_end_ids=end_ids, seed=353, start_batch=5
        )
    )
    assert len(resumed) == 3
    for a, b in zip(cont[5:], resumed):
        assert torch.equal(a, b), "resumed repetition stream must match continuous stream bit-for-bit"


def test_scripts_moe_router_resume_and_eval_teacher_parity_s1_s3_s4(tmp_path: Path) -> None:
    import importlib.util
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from ark_gdn.distill import (
        _with_frozen_router_snapshot,
        convert_hf_to_block_exit_adapter,
        find_bf16_moe_router_params,
        stage3b_kl_anchored_sft,
    )

    repo = Path(__file__).resolve().parents[1]
    e_spec = importlib.util.spec_from_file_location("eval_long_context_moe", repo / "scripts" / "eval_long_context.py")
    assert e_spec and e_spec.loader
    e_mod = importlib.util.module_from_spec(e_spec)
    e_spec.loader.exec_module(e_mod)

    torch.manual_seed(17)
    hf_cfg = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=512,
    )
    hf_orig = Qwen3MoeForCausalLM(hf_cfg).eval()
    orig_sd = {k: v.detach().clone() for k, v in hf_orig.state_dict().items()}

    # Train Stage 3b with unfreeze_moe_routers=True and export sidecar
    student_1 = convert_hf_to_block_exit_adapter(
        hf_orig, sink_tokens=2, local_window=8, block_span=4, gdn_q_lora_rank=8, gdn_k_lora_rank=8, gdn_v_lora_rank=8
    )
    sample = torch.randint(0, 256, (1, 24), dtype=torch.long)
    with torch.no_grad():
        teacher_logits_full = student_1(sample, force_routing="all_kv").detach().clone()
        teacher_logits_loc = student_1(sample, force_routing="window_only").detach().clone()

    stage3b_kl_anchored_sft(
        student_1,
        [sample],
        lr=5e-2,
        max_steps=2,
        grad_accum=1,
        kl_weight=1.0,
        ce_weight=1.0,
        unfreeze_moe_routers=True,
        teacher_tlce=True,
        tlce_threshold=0.0,
        tlce_max_weight=5.0,
    )
    # Amplify router delta so parity & teacher drift are unmistakable
    with torch.no_grad():
        for _, p in find_bf16_moe_router_params(student_1):
            p.add_(0.75)
    ad_dir = tmp_path / "moe_ad"
    export_side_adapter(student_1, ad_dir, weight_dtype=torch.float32, base_model_id="tiny/qwen3-moe")
    assert (ad_dir / "moe_routers.safetensors").is_file()

    # S1: Fresh resume snapshots original routers BEFORE load_side_adapter
    hf_res = Qwen3MoeForCausalLM(hf_cfg).eval()
    hf_res.load_state_dict(orig_sd)
    student_2 = convert_hf_to_block_exit_adapter(
        hf_res, sink_tokens=2, local_window=8, block_span=4, gdn_q_lora_rank=8, gdn_k_lora_rank=8, gdn_v_lora_rank=8
    )
    orig_pairs = [(p, p.detach().clone()) for _, p in find_bf16_moe_router_params(student_2)]
    orig_map = {n: p.detach().clone() for n, p in find_bf16_moe_router_params(student_2)}
    load_side_adapter(student_2, ad_dir)

    with torch.no_grad():
        drifted_all_kv = student_2(sample, force_routing="all_kv")
        assert (drifted_all_kv - teacher_logits_full).abs().max().item() > 1e-2, "loaded routers must visibly shift all_kv"
        with _with_frozen_router_snapshot(orig_pairs):
            restored_all_kv = student_2(sample, force_routing="all_kv")
            restored_loc = student_2(sample, force_routing="window_only")
        assert (restored_all_kv - teacher_logits_full).abs().max().item() < 1e-5
        assert (restored_loc - teacher_logits_loc).abs().max().item() < 1e-5

    # Verify Stage 3b resume with orig_moe_router_state anchors teacher KL/TLCE to original routers
    # while leaving resumed trained routers intact for student forwards (and rejecting bad keys)
    with pytest.raises(ValueError, match="orig_moe_router_state keys mismatch"):
        stage3b_kl_anchored_sft(
            student_2,
            [sample],
            max_steps=1,
            grad_accum=1,
            unfreeze_moe_routers=True,
            orig_moe_router_state={"bogus": torch.zeros(1)},
        )
    seen_teacher_diffs: list[float] = []
    orig_fwd = student_2.forward

    def _spy_fwd(input_ids, *args, **kwargs):
        out = orig_fwd(input_ids, *args, **kwargs)
        if kwargs.get("force_routing") == "all_kv":
            seen_teacher_diffs.append(float((out.detach() - teacher_logits_full).abs().max().item()))
        elif kwargs.get("force_routing") == "window_only":
            seen_teacher_diffs.append(float((out.detach() - teacher_logits_loc).abs().max().item()))
        return out

    student_2.forward = _spy_fwd  # type: ignore[method-assign]
    try:
        stage3b_kl_anchored_sft(
            student_2,
            [sample],
            lr=1e-3,
            max_steps=1,
            grad_accum=1,
            kl_weight=1.0,
            ce_weight=0.5,
            unfreeze_moe_routers=True,
            orig_moe_router_state=orig_map,
            teacher_tlce=True,
            tlce_threshold=0.0,
        )
    finally:
        student_2.forward = orig_fwd  # type: ignore[method-assign]
    assert len(seen_teacher_diffs) >= 2 and max(seen_teacher_diffs) < 1e-5

    # S3 & S4: eval_long_context._run_generate & evaluate_student restore original routers for teacher_all_kv
    # and report true cache.memory_stats() total_cache_frac instead of hardcoded 1.0
    prompt_ids = sample[0, :20].tolist()
    with torch.no_grad():
        with _with_frozen_router_snapshot(orig_pairs):
            expected_t_ids, _, expected_t_tot = e_mod._run_generate(
                student_2, prompt_ids, 4, torch.device("cpu"), force_routing="all_kv"
            )
            # Independently compute memory_stats ratio for the exact prompt + 4 tokens
            inp_t = torch.tensor([prompt_ids], dtype=torch.long)
            _, ref_cache = student_2.generate(inp_t, max_new_tokens=4, temperature=0.0, force_routing="all_kv")
            st_ref = ref_cache.memory_stats()
            ref_ratio = st_ref["total_allocated_mib"] / st_ref["dense_kv_mib"]
    assert abs(expected_t_tot - ref_ratio) < 1e-6, "S4: teacher total_cache_frac must come from memory_stats()"
    assert abs(expected_t_tot - 1.0) > 1e-2, "S4: tiny prompt should expose allocated != 1.0 ratio"

    class _MiniTok:
        bos_token_id = 1
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False):
            return [((ord(c) * 7 + i) % 240) + 10 for i, c in enumerate(text[:12])]

        def decode(self, ids):
            return "".join(chr(65 + (i % 26)) for i in ids)

    # Confirm evaluate_student uses original routers during teacher_all_kv and trained routers during learned arm
    trained_r0 = find_bf16_moe_router_params(student_2)[0][1].detach().clone()
    orig_r0 = orig_pairs[0][1].detach().clone()
    assert not torch.equal(trained_r0, orig_r0)
    seen_arm_routers: dict[str, bool] = {}
    orig_eval_sniah = e_mod.eval_single_niah

    def _spy_sniah(model, tok, filler, ctx_len, device, *, force_routing):
        cur_r0 = find_bf16_moe_router_params(model)[0][1].detach()
        seen_arm_routers[force_routing] = bool(torch.equal(cur_r0, orig_r0))
        pred, kvf, totf = e_mod._run_generate(model, prompt_ids, 2, device, force_routing=force_routing)
        return {"hits": 0, "total": 1, "avg_global_kv": round(kvf, 4), "avg_total_cache_frac": round(totf, 4), "misses": []}

    e_mod.eval_single_niah = _spy_sniah  # type: ignore[assignment]
    try:
        rep = e_mod.evaluate_student(
            student_2,
            _MiniTok(),
            list(range(10, 200)),
            torch.device("cpu"),
            niah_lengths=[32],
            ruler_lengths=[],
            threshold_scales=[1.0],
            include_teacher=True,
            orig_moe_routers=orig_pairs,
        )
    finally:
        e_mod.eval_single_niah = orig_eval_sniah  # type: ignore[assignment]

    assert seen_arm_routers["all_kv"] is True, "S3: teacher_all_kv must run with original teacher routers"
    assert seen_arm_routers["learned"] is False, "S3: learned arm must run with co-adapted routers"
    assert torch.equal(find_bf16_moe_router_params(student_2)[0][1].detach(), trained_r0)
    assert rep["arms"]["teacher_all_kv"]["single_niah"]["32"]["avg_total_cache_frac"] != 1.0


def _make_tiny_qwen4_moe_2full(*, indexer_budget: int = 32, seed: int = 41):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.5,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
        ple_layer_ids=[2],
        hc_count=4,
        hc_lowrank=16,
        ple_embed_dim=32,
        ngram_vocab_size_base=512,
        make_ngram_vocab_size_divisible_by=64,
        split_ngram_parts=1,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=4,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen4MoeForCausalLM(cfg).eval()
    # Non-trivial projections ensure QSA top-k masking materially changes logits past indexer_budget.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "weight" in name and p.ndim >= 2:
                p.normal_(0.0, 0.15)
    return cfg, model


@pytest.mark.parametrize("reader_layer,adapted_layer", [(7, 3), (3, 7)])
def test_qwen4_moe_qsa_kept_reader_past_budget_and_streaming_parity(reader_layer: int, adapted_layer: int) -> None:
    """Kept Reader layers on QSA-indexed Qwen4 models dispatch through native_teacher_attn past indexer_budget."""
    from ark_gdn.block_exit import BlockExitArkCache
    from ark_gdn.distill import (
        convert_hf_to_block_exit_adapter,
        stage1_block_exit_transfer,
        stage3_block_exit_kl_recovery,
        stage3b_kl_anchored_sft,
    )

    _, hf_model = _make_tiny_qwen4_moe_2full(indexer_budget=32)
    student = convert_hf_to_block_exit_adapter(
        hf_model,
        sink_tokens=4,
        local_window=16,
        block_span=4,
        target_global_kv_budget=0.25,
        gdn_q_lora_rank=8,
        gdn_k_lora_rank=8,
        gdn_v_lora_rank=8,
        kv_block_size=8,
        keep_reader_layers=(reader_layer,),
        share_backbone=True,
    ).eval()

    assert student.layers[reader_layer].mixer.is_kept_reader
    assert not student.layers[reader_layer].mixer.is_adapted
    assert student.layers[reader_layer].mixer.native_teacher_attn is hf_model.model.layers[reader_layer].self_attn
    assert student.layers[adapted_layer].mixer.is_adapted
    assert not student.layers[adapted_layer].mixer.is_kept_reader

    # 0. Unit-offset (1 + weight) QK-RMSNorm must be preserved on Qwen4MoeTextRMSNorm (and any unknown
    #    zero-centered RMSNorm via functional probe), so dense path matches HF below indexer_budget!
    from ark_gdn.distill import _is_unit_offset_rmsnorm
    from ark_gdn.layer import RMSNorm

    src_qn = hf_model.model.layers[adapted_layer].self_attn.q_norm
    src_kn = hf_model.model.layers[adapted_layer].self_attn.k_norm
    assert _is_unit_offset_rmsnorm(src_qn) is True
    assert torch.allclose(student.layers[adapted_layer].mixer.q_norm.weight.float(), 1.0 + src_qn.weight.float())
    assert torch.allclose(student.layers[adapted_layer].mixer.k_norm.weight.float(), 1.0 + src_kn.weight.float())
    assert torch.allclose(student.layers[adapted_layer].mixer.q_norm_rec.weight.float(), 1.0 + src_qn.weight.float())
    assert torch.allclose(student.layers[adapted_layer].mixer.k_norm_rec.weight.float(), 1.0 + src_kn.weight.float())

    class _CustomZeroCenteredRMSNorm(torch.nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = torch.nn.Parameter(torch.zeros(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (y * (1.0 + self.weight.float())).type_as(x)

    assert _is_unit_offset_rmsnorm(_CustomZeroCenteredRMSNorm(16)) is True
    assert _is_unit_offset_rmsnorm(RMSNorm(16)) is False
    # S3: non-constant probe rejects biased LayerNorm (e.g. w=0.1, b=1.0)
    ln_biased = torch.nn.LayerNorm(16)
    with torch.no_grad():
        ln_biased.weight.fill_(0.1)
        ln_biased.bias.fill_(1.0)
    assert _is_unit_offset_rmsnorm(ln_biased) is False

    torch.manual_seed(99)
    ids = torch.randint(3, 250, (1, 96), dtype=torch.long)  # 3x indexer_budget=32

    # Below indexer_budget (T=16 <= 32), disabling native_teacher_attn must STILL match HF exact logits
    # (catches any missing +1.0 RMSNorm offset, RoPE mismatch, or gate mismatch on Qwen4Moe).
    with torch.no_grad():
        hf_short = hf_model(ids[:, :16], use_cache=False).logits
        saved_all = [blk.mixer.native_teacher_attn for blk in student.layers]
        for blk in student.layers:
            blk.mixer.native_teacher_attn = None
        dense_short = student(ids[:, :16], force_routing="all_kv")
        for blk, orig in zip(student.layers, saved_all):
            blk.mixer.native_teacher_attn = orig
    assert (hf_short - dense_short).abs().max().item() < 1e-5, (
        "dense all_kv path below indexer_budget must match HF Qwen4Moe exact logits"
    )

    # 1. Kept Reader actually uses QSA indexer under learned & window_only routing (diverges from dense SDPA fallback)
    with torch.no_grad():
        learned_qsa = student(ids, routing_policy="threshold", force_routing="learned")
        win_qsa = student(ids, routing_policy="threshold", force_routing="window_only")
        saved_native = student.layers[reader_layer].mixer.native_teacher_attn
        student.layers[reader_layer].mixer.native_teacher_attn = None
        learned_dense = student(ids, routing_policy="threshold", force_routing="learned")
        win_dense = student(ids, routing_policy="threshold", force_routing="window_only")
        student.layers[reader_layer].mixer.native_teacher_attn = saved_native

    assert (learned_qsa - learned_dense).abs().max().item() > 1e-3, (
        "kept QSA Reader must diverge from unindexed dense SDPA past indexer_budget"
    )
    assert (win_qsa - win_dense).abs().max().item() > 1e-3

    # 2. Streaming prefill (80) + 16 single-token decode steps:
    #    (a) Kept QSA Reader layer's streaming prefill + 16 decode outputs must match an independent
    #        HF `Qwen4MoeTextAttention` + HF `DynamicCache` oracle on the identical pre-attn inputs!
    #    (b) End-to-end prefill (80) matches uncached prefill(80), and for reader_layer=7 (where earlier
    #        indexed layer 3 stays empty in `hf_cache`, guarding `layer_idx=indexed_ref_layer` in
    #        `_teacher_indexed_ctx`), all 16 decode steps match full uncached prefill(96) to < 1e-4!
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_compression_mask

    captured_h: list[torch.Tensor] = []
    captured_o: list[torch.Tensor] = []
    reader_mixer = student.layers[reader_layer].mixer

    def _capture_reader(_mod, inp, out):
        captured_h.append(inp[0].detach().clone())
        captured_o.append(out.detach().clone())

    hook = reader_mixer.register_forward_hook(_capture_reader)
    try:
        with torch.no_grad():
            pre_uncached = student(ids[:, :80], routing_policy="threshold", force_routing="learned")
            cache = student.create_cache(1, dtype=torch.float32, device=ids.device)
            assert cache.layers[reader_layer].is_native_indexed_reader is True
            assert cache.layers[reader_layer].global_kv is None
            assert cache.layers[reader_layer].allocated_bytes() == 0

            captured_h.clear()
            captured_o.clear()
            pre = student(ids[:, :80], cache=cache, routing_policy="threshold", force_routing="learned")
            decs = [pre]
            for pos in range(80, ids.shape[1]):
                decs.append(
                    student(ids[:, pos : pos + 1], cache=cache, routing_policy="threshold", force_routing="learned")
                )
            stream_logits = torch.cat(decs, dim=1)
    finally:
        hook.remove()

    assert (pre - pre_uncached).abs().max().item() < 1e-5
    assert len(captured_h) == 17  # 1 prefill + 16 decode steps

    # Independent HF oracle on the exact same pre-attn hidden states (prefill 80 + 16 decode steps)
    ref_cache = DynamicCache(config=hf_model.config)
    ref_attn = hf_model.model.layers[reader_layer].self_attn
    ref_rot = hf_model.model.rotary_emb
    offset = 0
    with torch.no_grad():
        for step_idx, (h_step, o_student) in enumerate(zip(captured_h, captured_o)):
            step_t = h_step.shape[1]
            pos_ids = (torch.arange(step_t, device=h_step.device) + offset).view(1, 1, -1).expand(3, 1, -1)
            pos_emb = ref_rot(h_step, pos_ids)
            comp_mask = create_compression_mask(
                config=hf_model.config,
                inputs_embeds=h_step[:, :, :1],
                attention_mask=None,
                cache=ref_cache,
                layer_idx=reader_layer,
            )
            o_ref, _ = ref_attn(
                hidden_states=h_step,
                position_embeddings=pos_emb,
                attention_mask=comp_mask,
                cache=ref_cache,
            )
            assert (o_student - o_ref).abs().max().item() < 1e-6, (
                f"kept QSA Reader diverged from HF oracle at step {step_idx} (offset={offset})"
            )
            offset += step_t

    if reader_layer == 7:
        # Guard end-to-end streaming decode parity against full 96-token uncached prefill when earlier
        # indexed layer 3 is adapted (empty in hf_cache).
        assert (stream_logits[:, 80:] - learned_qsa[:, 80:]).abs().max().item() < 1e-4
        assert torch.equal(stream_logits[:, 80:].argmax(dim=-1), learned_qsa[:, 80:].argmax(dim=-1))

    # 3. hf_cache populated ONLY on kept QSA Reader layer (adapted layer stayed empty) + exact memory_stats()
    assert cache.hf_cache.layers[reader_layer].get_seq_length() == 96
    assert cache.hf_cache.layers[adapted_layer].get_seq_length() == 0
    st = cache.memory_stats()
    lay_r = cache.hf_cache.layers[reader_layer]
    idx_b = lay_r.keys.numel() * lay_r.keys.element_size() + lay_r.values.numel() * lay_r.values.element_size()
    idx_b += sum(t.numel() * t.element_size() for t in lay_r.compressed_states.values())
    idx_b += sum(t.numel() * t.element_size() for t in lay_r.compression_tails.values())
    base_ark_b = sum(lc.allocated_bytes() for lc in cache.layers)
    expected_total_mib = (base_ark_b + idx_b) / (1024.0 ** 2) + st["native_recurrent_state_mib"]
    assert abs(st["total_allocated_mib"] - expected_total_mib) < 1e-6

    # Validation guards for explicit native_indexed_reader_layers (S2)
    with pytest.raises(ValueError, match="subset of keep_reader_layers"):
        BlockExitArkCache(
            student.config,
            1,
            dtype=torch.float32,
            device=ids.device,
            hf_text_config=student._hf_text_config,
            native_indexed_reader_layers=(adapted_layer,),
        )
    with pytest.raises(ValueError, match="entries must be ints"):
        BlockExitArkCache(
            student.config,
            1,
            dtype=torch.float32,
            device=ids.device,
            hf_text_config=student._hf_text_config,
            native_indexed_reader_layers=(True,),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="entries must be ints"):
        BlockExitArkCache(
            student.config,
            1,
            dtype=torch.float32,
            device=ids.device,
            hf_text_config=student._hf_text_config,
            native_indexed_reader_layers=(torch.tensor(True),),  # type: ignore[arg-type]
        )
    # Plain full-attention Reader (no 'indexed_attention' in hf_text_config) must be rejected fail-fast
    plain_cfg = _tiny_cfg(keep_reader_layers=(1,))
    with pytest.raises(ValueError, match="must target 'indexed_attention' layers"):
        BlockExitArkCache(
            plain_cfg,
            1,
            dtype=torch.float32,
            device=ids.device,
            hf_text_config=None,
            native_indexed_reader_layers=(1,),
        )
    # Integer-indexable types (e.g. torch scalar / np.int64 via operator.index) are accepted
    c_idx = BlockExitArkCache(
        student.config,
        1,
        dtype=torch.float32,
        device=ids.device,
        hf_text_config=student._hf_text_config,
        native_indexed_reader_layers=(torch.tensor(reader_layer, dtype=torch.int64),),  # type: ignore[arg-type]
    )
    assert c_idx.layers[reader_layer].is_native_indexed_reader is True

    # 4. Stage 1 + Stage 3 (grad_checkpointing=True, teacher_tlce=True) + Stage 3b run cleanly past budget
    #    and propagate finite gradients across the kept QSA Reader layer to the adapted layer.
    batches = [ids, torch.randint(3, 250, (1, 96), dtype=torch.long)]
    m1 = stage1_block_exit_transfer(student, batches, lr=5e-3, max_steps=1)
    assert m1.steps == 1 and torch.isfinite(torch.tensor(m1.end_loss))

    student.set_gradient_checkpointing(True)
    before_w = student.layers[adapted_layer].mixer.gdn_scale.detach().clone()
    m3 = stage3_block_exit_kl_recovery(
        student, batches[:1], teacher=None, lr=2e-3, max_steps=1, grad_accum=1, teacher_tlce=True, tlce_threshold=0.0
    )
    assert m3.steps == 1 and torch.isfinite(torch.tensor(m3.end_loss))
    after_w = student.layers[adapted_layer].mixer.gdn_scale.detach().clone()
    assert not torch.equal(before_w, after_w), "adapted layer must update through checkpointed QSA kept Reader"

    m3b = stage3b_kl_anchored_sft(
        student,
        batches[:1],
        teacher=None,
        lr=1e-3,
        max_steps=1,
        grad_accum=1,
        kl_weight=1.0,
        ce_weight=0.5,
        teacher_tlce=True,
        tlce_threshold=0.0,
    )
    assert m3b.steps == 1 and torch.isfinite(torch.tensor(m3b.end_loss))
    student.set_gradient_checkpointing(False)

    # S1: calibrate_block_exit_thresholds must supply teacher_indexed_ctx on kept QSA Reader layers
    cal_frac = calibrate_block_exit_thresholds(student, batches, target_global_kv_budget=0.25)
    assert 0.0 < cal_frac <= 1.0
    assert torch.isfinite(student.layers[adapted_layer].mixer.router_threshold).all()

    # 5. CUDA BF16 autocast calibration-vs-forward parity (R2-1) and generate() smoke check
    if torch.cuda.is_available():
        _, hf_cuda = _make_tiny_qwen4_moe_2full(indexer_budget=32, seed=42 + reader_layer)
        hf_cuda = hf_cuda.to(device="cuda", dtype=torch.bfloat16).eval()
        st_cuda = convert_hf_to_block_exit_adapter(
            hf_cuda,
            sink_tokens=4,
            local_window=16,
            block_span=4,
            target_global_kv_budget=0.25,
            gdn_q_lora_rank=8,
            gdn_k_lora_rank=8,
            gdn_v_lora_rank=8,
            kv_block_size=8,
            keep_reader_layers=(reader_layer,),
            share_backbone=True,
        ).eval()
        ids_cuda = ids.to("cuda")

        # Record every block's input and output during BF16-autocast calibration and verify exact match
        # against a subsequent BF16-autocast forward pass with the calibrated thresholds.
        cal_io: list[tuple[torch.Tensor, torch.Tensor]] = []
        fwd_io: list[tuple[torch.Tensor, torch.Tensor]] = []
        active_buf = cal_io

        def _make_blk_hook():
            def _hook(_mod, inp, out):
                active_buf.append((inp[0].detach().cpu(), out.detach().cpu()))

            return _hook

        hooks = [blk.register_forward_hook(_make_blk_hook()) for blk in st_cuda.layers]
        try:
            cal_cuda = calibrate_block_exit_thresholds(
                st_cuda, [ids_cuda], target_global_kv_budget=0.25, amp_dtype=torch.bfloat16
            )
            assert 0.0 < cal_cuda <= 1.0
            active_buf = fwd_io
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = st_cuda(ids_cuda, routing_policy="threshold", force_routing="learned")
        finally:
            for h in hooks:
                h.remove()

        assert len(cal_io) == len(st_cuda.layers) and len(fwd_io) == len(st_cuda.layers)
        for li, ((cin, cout), (fin, fout)) in enumerate(zip(cal_io, fwd_io)):
            assert (cin.float() - fin.float()).abs().max().item() == 0.0, (
                f"CUDA BF16 calibration input mismatch vs forward at layer {li} (reader_layer={reader_layer})"
            )
            assert (cout.float() - fout.float()).abs().max().item() == 0.0, (
                f"CUDA BF16 calibration output mismatch vs forward at layer {li} (reader_layer={reader_layer})"
            )

        if reader_layer == 7:
            gen, g_cache = st_cuda.generate(ids_cuda[:, :80], max_new_tokens=6, temperature=0.0, force_routing="learned")
            assert gen.shape == (1, 86)
            assert g_cache.seq_len == 86
            assert g_cache.hf_cache.layers[7].get_seq_length() == 86
            assert g_cache.hf_cache.layers[3].get_seq_length() == 0
            g_st = g_cache.memory_stats()
            assert g_st["total_allocated_mib"] > 0.0 and g_st["dense_kv_mib"] > 0.0


