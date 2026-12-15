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
