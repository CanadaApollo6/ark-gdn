import pytest
import torch

from ark_gdn.config import ArkGDNConfig
from ark_gdn.gdn_branch import gdn_decode_step, gdn_prefill
from ark_gdn.model import ArkGDNForCausalLM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32


@pytest.mark.parametrize(
    "mixer_type,gdn_exclusive_mask",
    [
        ("ark_gdn", False),
        ("ark_gdn", True),
        ("ark_v1", False),
        ("gdn_hybrid", False),
        ("gdn_only", False),
        ("full_attn", False),
    ],
)
def test_prefill_plus_decode_matches_full_forward(mixer_type: str, gdn_exclusive_mask: bool) -> None:
    """Prefill T_p tokens then decode T_d tokens via PagedArkCache matches full T_p+T_d forward."""
    torch.manual_seed(7)
    cfg = ArkGDNConfig.preset(
        "tiny",
        num_hidden_layers=4,
        mixer_type=mixer_type,  # type: ignore[arg-type]
        gdn_exclusive_mask=gdn_exclusive_mask,
        target_kv_budget=0.25,
        router_bias_init=-0.5,
    )
    model = ArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=DTYPE).eval()

    B, T_p, T_d = 2, 24, 6
    ids = torch.randint(0, cfg.vocab_size, (B, T_p + T_d), device=DEVICE)

    with torch.no_grad():
        full_logits = model(ids).logits.float()

        cache = model.create_cache(B, dtype=DTYPE, device=DEVICE, initial_blocks=2)
        prefill_logits = model(ids[:, :T_p], cache=cache).logits.float()
        dec_logits = [prefill_logits]
        for step in range(T_d):
            step_out = model(ids[:, T_p + step : T_p + step + 1], cache=cache)
            dec_logits.append(step_out.logits.float())
        cached_logits = torch.cat(dec_logits, dim=1)

    max_diff = (full_logits - cached_logits).abs().max().item()
    mean_diff = (full_logits - cached_logits).abs().mean().item()
    if DTYPE == torch.bfloat16:
        assert max_diff < 6e-2 and mean_diff < 5e-3, (
            f"{mixer_type}: bf16 prefill->decode max_diff={max_diff}, mean_diff={mean_diff}"
        )
    else:
        assert max_diff < 1e-4, f"{mixer_type}: fp32 prefill->decode max_diff={max_diff}"
    assert cache.seq_len == T_p + T_d


def test_gdn_beta_zero_mask_decays_without_writing() -> None:
    """When keep_mask=True on a token, GDN applies exact decay exp(g) with zero write/erase."""
    torch.manual_seed(0)
    B, H_q, H_kv, D = 2, 8, 2, 32
    q0 = torch.randn((B, 16, H_q, D), device=DEVICE, dtype=DTYPE)
    k0 = torch.randn((B, 16, H_kv, D), device=DEVICE, dtype=DTYPE)
    v0 = torch.randn((B, 16, H_kv, D), device=DEVICE, dtype=DTYPE)
    g0 = -torch.rand((B, 16, H_kv), device=DEVICE, dtype=torch.float32) * 0.2
    b0 = torch.sigmoid(torch.randn((B, 16, H_kv), device=DEVICE, dtype=DTYPE))
    _, state = gdn_prefill(q0, k0, v0, g0, b0, keep_mask=None, output_final_state=True)
    assert state is not None

    q1 = torch.randn((B, 1, H_q, D), device=DEVICE, dtype=DTYPE)
    k1 = torch.randn((B, 1, H_kv, D), device=DEVICE, dtype=DTYPE)
    v1 = torch.randn((B, 1, H_kv, D), device=DEVICE, dtype=DTYPE)
    g1 = -torch.rand((B, 1, H_kv), device=DEVICE, dtype=torch.float32) * 0.15
    b1 = torch.ones((B, 1, H_kv), device=DEVICE, dtype=DTYPE) * 0.9
    keep_all = torch.ones((B, 1, H_kv), device=DEVICE, dtype=torch.bool)

    _, new_state = gdn_decode_step(q1, k1, v1, g1, b1, keep_mask=keep_all, state=state.clone())
    expected = state.float() * torch.exp(g1[:, 0, :, None, None])
    assert (new_state.float() - expected).abs().max().item() < 1e-5


@pytest.mark.parametrize(
    "gdn_exclusive_mask,router_loss_mode",
    [(False, "gdn_residual_kl"), (True, "gdn_residual_kl"), (True, "actual_gdn_kl")],
)
def test_gradient_isolation_between_router_and_backbone(
    gdn_exclusive_mask: bool, router_loss_mode: str
) -> None:
    """Router receives gradient ONLY from aux+budget loss; backbone receives gradient ONLY from LM loss."""
    torch.manual_seed(11)
    cfg = ArkGDNConfig.preset(
        "tiny",
        num_hidden_layers=2,
        mixer_type="ark_gdn",
        gdn_exclusive_mask=gdn_exclusive_mask,
        router_loss_mode=router_loss_mode,  # type: ignore[arg-type]
        detach_router_inputs=True,
        target_kv_budget=0.10,
    )
    model = ArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=torch.float32)
    ids = torch.randint(0, cfg.vocab_size, (2, 32), device=DEVICE)

    # 1. Backward from LM loss alone -> router_proj must have zero/None grad
    out = model(ids, labels=ids, compute_aux=True)
    assert out.lm_loss is not None and out.approx_loss is not None and out.budget_loss is not None
    out.lm_loss.backward()
    for block in model.layers:
        rg = block.mixer.router_proj.weight.grad
        assert rg is None or rg.abs().max().item() == 0.0
    assert model.layers[0].mixer.q_proj.weight.grad.abs().max().item() > 0.0
    assert model.layers[0].mixer.b_proj.weight.grad.abs().max().item() > 0.0
    assert model.layers[0].mixer.mass_proj.weight.grad.abs().max().item() > 0.0

    # 2. Backward from aux+budget loss alone -> router_proj gets nonzero grad, backbone stays 0!
    model.zero_grad(set_to_none=True)
    out2 = model(ids, labels=ids, compute_aux=True)
    (out2.approx_loss + out2.budget_loss).backward()
    for block in model.layers:
        assert block.mixer.router_proj.weight.grad is not None
        assert block.mixer.router_proj.weight.grad.abs().max().item() > 0.0
        qg = block.mixer.q_proj.weight.grad
        assert qg is None or qg.abs().max().item() == 0.0


@pytest.mark.parametrize("mixer_type", ["ark_gdn", "ark_v1"])
def test_multichunk_150tok_prefill_decode_parity_and_guards(mixer_type: str) -> None:
    """Cross the 64-token Ark v1 chunk boundary (150+10) in FP32 and verify S6/S7/S8/S9 fixes."""
    torch.manual_seed(21)
    cfg = ArkGDNConfig.preset(
        "tiny",
        num_hidden_layers=2,
        mixer_type=mixer_type,  # type: ignore[arg-type]
        max_position_embeddings=64,  # force RoPE rebuild past max_position_embeddings (S7)
        target_kv_budget=0.25,
        gdn_allow_neg_eigval=True,   # exercises S8 on CUDA BF16 below
    )
    model = ArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=torch.float32).eval()
    B, T_p, T_d = 1, 150, 10
    ids = torch.randint(0, cfg.vocab_size, (B, T_p + T_d), device=DEVICE)

    with torch.no_grad():
        full_logits = model(ids).logits
        cache = model.create_cache(B, dtype=torch.float32, device=DEVICE, initial_blocks=4)
        outs = [model(ids[:, :T_p], cache=cache).logits]
        for s in range(T_d):
            outs.append(model(ids[:, T_p + s : T_p + s + 1], cache=cache).logits)
        cached_logits = torch.cat(outs, dim=1)
    assert (full_logits - cached_logits).abs().max().item() < 1e-4

    # S6: multi-token forward on non-empty cache must raise ValueError
    with pytest.raises(ValueError, match="multi-token prefill"):
        model(ids[:, :4], cache=cache)

    # S9: forced routing passes must not pollute router_stats
    model.reset_router_stats()
    with torch.no_grad():
        model(ids[:, :16], force_routing="all_kv")
    assert int(model.layers[0].mixer.router_stats.total_tokens.item()) == 0

    # S7 & S8: BF16 model RoPE rebuild + allow_neg_eigval=True on CUDA must run cleanly and accurately
    if DEVICE.type == "cuda":
        m_bf16 = ArkGDNForCausalLM(cfg).to(device=DEVICE, dtype=torch.bfloat16).eval()
        with torch.no_grad():
            if m_bf16.rotary is not None:
                cos_bf16, _ = m_bf16.rotary(160, offset=0, device=DEVICE)
                cos_ref, _ = model.rotary(160, offset=0, device=DEVICE)
                assert (cos_bf16 - cos_ref).abs().max().item() < 1e-5
            out_bf16 = m_bf16(ids[:, :80])
            assert torch.isfinite(out_bf16.logits).all()
