import math

import pytest
import torch

from ark_gdn.packed_attn import pack_retained_kv, packed_causal_attention, packed_causal_attention_ref

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel tests")


@CUDA_REQUIRED
@pytest.mark.parametrize("head_dim", [32, 64, 128])
@pytest.mark.parametrize("use_decay", [False, True])
def test_triton_packed_causal_fwd_and_bwd_matches_ref(head_dim: int, use_decay: bool) -> None:
    """Verify Triton packed attention matches FP32 reference on BOTH dO and dLSE gradients."""
    torch.manual_seed(17 + head_dim + int(use_decay))
    B, T, H_q, H_kv = 2, 137, 8, 2  # non-multiple of BLOCK_Q to test boundary masking
    device = torch.device("cuda")

    q_ref = torch.randn((B, H_q, T, head_dim), device=device, dtype=torch.float32, requires_grad=True)
    k_raw_ref = torch.randn((B, T, H_kv, head_dim), device=device, dtype=torch.float32, requires_grad=True)
    v_raw_ref = torch.randn((B, T, H_kv, head_dim), device=device, dtype=torch.float32, requires_grad=True)
    # Include some leading zeros (frontier == 0) AND an all-empty head to test -inf LSE safety!
    keep_mask = torch.rand((B, T, H_kv), device=device) < 0.22
    keep_mask[:, :7, :] = False
    keep_mask[1, :, 1] = False

    lf_raw_ref = (
        (-torch.rand((B, T, H_kv), device=device, dtype=torch.float32) * 0.08).cumsum(dim=1).detach().requires_grad_(True)
        if use_decay
        else None
    )

    packed_ref = pack_retained_kv(k_raw_ref, v_raw_ref, keep_mask, log_f_cum=lf_raw_ref)
    lfq_ref = lf_raw_ref.transpose(1, 2) if lf_raw_ref is not None else None
    o_ref, lse_ref = packed_causal_attention_ref(
        q_ref, packed_ref.k_pack, packed_ref.v_pack, packed_ref.frontier,
        log_f_q=lfq_ref, log_f_pack=packed_ref.log_f_pack,
    )

    # Same inputs through Triton kernel
    q_tri = q_ref.detach().clone().requires_grad_(True)
    k_raw_tri = k_raw_ref.detach().clone().requires_grad_(True)
    v_raw_tri = v_raw_ref.detach().clone().requires_grad_(True)
    lf_raw_tri = lf_raw_ref.detach().clone().requires_grad_(True) if lf_raw_ref is not None else None

    packed_tri = pack_retained_kv(k_raw_tri, v_raw_tri, keep_mask, log_f_cum=lf_raw_tri)
    lfq_tri = lf_raw_tri.transpose(1, 2) if lf_raw_tri is not None else None
    o_tri, lse_tri = packed_causal_attention(
        q_tri, packed_tri.k_pack, packed_tri.v_pack, packed_tri.frontier,
        log_f_q=lfq_tri, log_f_pack=packed_tri.log_f_pack, use_triton=True,
    )

    # Check forward parity (including exact -inf on empty frontier rows)
    assert torch.allclose(o_tri, o_ref, atol=2e-3, rtol=2e-3)
    finite = torch.isfinite(lse_ref)
    assert torch.equal(torch.isfinite(lse_tri), finite)
    assert torch.allclose(lse_tri[finite], lse_ref[finite], atol=2e-3, rtol=2e-3)

    # Loss combining BOTH o_exp AND sigmoid(lse_exp - s) (the exact Ark-GDN merge gradient path!)
    s = torch.randn((B, H_q, T), device=device, dtype=torch.float32)
    w_o = torch.randn_like(o_ref)

    def combine(o: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
        ok = torch.isfinite(lse)
        safe = torch.where(ok, lse, torch.zeros_like(lse))
        w = torch.where(ok, torch.sigmoid(safe - s), torch.zeros_like(safe))
        return (w.unsqueeze(-1) * o * w_o).sum()

    combine(o_ref, lse_ref).backward()
    combine(o_tri, lse_tri).backward()

    assert not torch.isnan(q_tri.grad).any()
    assert not torch.isnan(k_raw_tri.grad).any()
    assert not torch.isnan(v_raw_tri.grad).any()
    assert torch.allclose(q_tri.grad, q_ref.grad, atol=5e-3, rtol=5e-3)
    assert torch.allclose(k_raw_tri.grad, k_raw_ref.grad, atol=5e-3, rtol=5e-3)
    assert torch.allclose(v_raw_tri.grad, v_raw_ref.grad, atol=5e-3, rtol=5e-3)
    if use_decay:
        assert not torch.isnan(lf_raw_tri.grad).any()
        assert torch.allclose(lf_raw_tri.grad, lf_raw_ref.grad, atol=5e-3, rtol=5e-3)


@CUDA_REQUIRED
def test_triton_packed_empty_pack_is_finite() -> None:
    B, T, H_q, H_kv, D = 2, 32, 4, 2, 64
    device = torch.device("cuda")
    q = torch.randn((B, H_q, T, D), device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((B, T, H_kv, D), device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((B, T, H_kv, D), device=device, dtype=torch.bfloat16, requires_grad=True)
    keep = torch.zeros((B, T, H_kv), device=device, dtype=torch.bool)
    packed = pack_retained_kv(k, v, keep)
    o, lse = packed_causal_attention(q, packed.k_pack, packed.v_pack, packed.frontier, use_triton=True)
    assert (o == 0).all()
    assert torch.isneginf(lse).all()
    o.sum().backward()
    assert (q.grad == 0).all()
    assert k.grad is None or (k.grad == 0).all()
    assert v.grad is None or (v.grad == 0).all()
