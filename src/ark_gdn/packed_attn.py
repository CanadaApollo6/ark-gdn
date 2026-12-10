from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass
class PackedKV:
    """Retained keys and values packed contiguously in original-position order."""

    k_pack: torch.Tensor        # [B, H_kv, N_max, D]
    v_pack: torch.Tensor        # [B, H_kv, N_max, D]
    frontier: torch.Tensor      # [B, H_kv, T] int32: number of retained keys at or before position t
    kv_lens: torch.Tensor       # [B, H_kv] int32: total retained keys per (batch, kv_head)
    pos_pack: torch.Tensor      # [B, H_kv, N_max] int32: original token position of each packed slot
    log_f_pack: torch.Tensor | None = None  # [B, H_kv, N_max] float32: cumulative log-forget at packed slots


def pack_retained_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    keep_mask: torch.Tensor,
    log_f_cum: torch.Tensor | None = None,
) -> PackedKV:
    """Pack retained KV entries in original-position order (differentiable w.r.t. k, v, log_f_cum).

    Args:
        k:         [B, T, H_kv, D] (already RoPE-rotated if using RoPE).
        v:         [B, T, H_kv, D]
        keep_mask: [B, T, H_kv] bool (True => retain in packed KV).
        log_f_cum: optional [B, T, H_kv] float32 cumulative log-forget L(t) for FoX mode.
    """
    B, T, H_kv, D = k.shape
    device = k.device

    # [B, H_kv, T]
    mask_bh = keep_mask.transpose(1, 2).contiguous()
    frontier = mask_bh.to(torch.int32).cumsum(dim=-1)  # 1-based count at or before t
    kv_lens = frontier[:, :, -1]                       # [B, H_kv]
    max_n = int(kv_lens.max().item()) if kv_lens.numel() > 0 else 0

    if max_n == 0:
        empty_k = k.new_zeros((B, H_kv, 0, D))
        empty_v = v.new_zeros((B, H_kv, 0, D))
        empty_pos = torch.zeros((B, H_kv, 0), device=device, dtype=torch.int32)
        empty_lf = (
            torch.zeros((B, H_kv, 0), device=device, dtype=torch.float32)
            if log_f_cum is not None
            else None
        )
        return PackedKV(empty_k, empty_v, frontier, kv_lens, empty_pos, empty_lf)

    # Differentiable scatter: map non-retained tokens to a dummy slot `max_n` and slice it off.
    slot_idx = torch.where(mask_bh, frontier - 1, frontier.new_full((), max_n)).to(torch.long)  # [B, H_kv, T]
    k_bh = k.transpose(1, 2).contiguous()  # [B, H_kv, T, D]
    v_bh = v.transpose(1, 2).contiguous()

    idx_exp = slot_idx.unsqueeze(-1).expand(-1, -1, -1, D)
    k_buf = k.new_zeros((B, H_kv, max_n + 1, D))
    v_buf = v.new_zeros((B, H_kv, max_n + 1, D))
    k_buf = k_buf.scatter(2, idx_exp, k_bh)
    v_buf = v_buf.scatter(2, idx_exp, v_bh)
    k_pack = k_buf[:, :, :max_n, :].contiguous()
    v_pack = v_buf[:, :, :max_n, :].contiguous()

    pos_src = torch.arange(T, device=device, dtype=torch.int32).view(1, 1, T).expand(B, H_kv, T)
    pos_buf = torch.full((B, H_kv, max_n + 1), -1, device=device, dtype=torch.int32)
    pos_buf.scatter_(2, slot_idx, pos_src)
    pos_pack = pos_buf[:, :, :max_n].contiguous()

    log_f_pack = None
    if log_f_cum is not None:
        lf_bh = log_f_cum.transpose(1, 2).float().contiguous()
        lf_buf = lf_bh.new_zeros((B, H_kv, max_n + 1))
        lf_buf = lf_buf.scatter(2, slot_idx, lf_bh)
        log_f_pack = lf_buf[:, :, :max_n].contiguous()

    return PackedKV(k_pack, v_pack, frontier, kv_lens, pos_pack, log_f_pack)


def packed_causal_attention_ref(
    q: torch.Tensor,
    k_pack: torch.Tensor,
    v_pack: torch.Tensor,
    frontier: torch.Tensor,
    log_f_q: torch.Tensor | None = None,
    log_f_pack: torch.Tensor | None = None,
    scale: float | None = None,
    q_chunk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for packed causal attention returning (o_exp, lse_exp).

    Chunks over query positions with zero-copy GQA broadcasting so long-context
    prefill (e.g. T=32K at head_dim=256) uses O(q_chunk * N) transient memory
    instead of materializing a dense [B, H_q, T, N] score matrix.

    Args:
        q:          [B, H_q, T, D]
        k_pack:     [B, H_kv, N, D]
        v_pack:     [B, H_kv, N, D]
        frontier:   [B, H_kv, T] int32 causal upper bound (exclusive slot index)
        log_f_q:    optional [B, H_kv, T] float32 cumulative log-forget at query positions
        log_f_pack: optional [B, H_kv, N] float32 cumulative log-forget at packed slots
        scale:      optional attention scale (default 1/sqrt(D))
        q_chunk:    query chunk size for bounded-memory evaluation

    Returns:
        o_exp:   [B, H_q, T, D] same dtype as q (0 where frontier == 0)
        lse_exp: [B, H_q, T] float32 natural-log denominator (-inf where frontier == 0)
    """
    B, H_q, T, D = q.shape
    H_kv = k_pack.shape[1]
    N = k_pack.shape[2]
    G = H_q // H_kv
    if scale is None:
        scale = D ** -0.5

    if N == 0 or T == 0:
        o = torch.zeros_like(q)
        lse = torch.full((B, H_q, T), -math.inf, device=q.device, dtype=torch.float32)
        return o, lse

    has_decay = log_f_q is not None and log_f_pack is not None
    need_grad = torch.is_grad_enabled() and (
        q.requires_grad
        or k_pack.requires_grad
        or v_pack.requires_grad
        or (has_decay and (log_f_q.requires_grad or log_f_pack.requires_grad))
    )
    k_f = k_pack.float()  # [B, H_kv, N, D]
    v_f = v_pack.float()  # [B, H_kv, N, D]
    lf_k_all = log_f_pack.float() if has_decay else None
    step = max(1, int(q_chunk))

    if not need_grad:
        o_out = torch.empty_like(q)
        lse_out = torch.empty((B, H_q, T), device=q.device, dtype=torch.float32)
    else:
        o_chunks: list[torch.Tensor] = []
        lse_chunks: list[torch.Tensor] = []

    for q0 in range(0, T, step):
        q1 = min(q0 + step, T)
        c_len = q1 - q0
        f_c = frontier[:, :, q0:q1]  # [B, H_kv, C]
        k_end = min(int(f_c.max().item()), N)
        if k_end <= 0 and not need_grad:
            o_out[:, :, q0:q1, :].zero_()
            lse_out[:, :, q0:q1].fill_(-math.inf)
            continue

        k_eff = max(k_end, 1)
        # Flatten (G, c_len) into one matmul dim per KV head so K/V are never broadcast-cloned across G.
        q_c = q[:, :, q0:q1, :].reshape(B, H_kv, G * c_len, D).float()
        k_c = k_f[:, :, :k_eff, :]  # [B, H_kv, k_eff, D]
        v_c = v_f[:, :, :k_eff, :]  # [B, H_kv, k_eff, D]
        scores = (torch.matmul(q_c, k_c.transpose(-2, -1)) * scale).view(B, H_kv, G, c_len, k_eff)
        if has_decay:
            assert log_f_q is not None and lf_k_all is not None
            lf_qc = log_f_q[:, :, q0:q1].float().view(B, H_kv, 1, c_len, 1)
            lf_kc = lf_k_all[:, :, :k_eff].view(B, H_kv, 1, 1, k_eff)
            scores = scores + (lf_qc - lf_kc)

        slot_ids = torch.arange(k_eff, device=q.device, dtype=torch.int32).view(1, 1, 1, 1, k_eff)
        causal = slot_ids < f_c.view(B, H_kv, 1, c_len, 1)  # [B, H_kv, 1, C, k_eff]
        has_any = (f_c > 0).view(B, H_kv, 1, c_len, 1)      # [B, H_kv, 1, C, 1]

        masked = scores.masked_fill(~causal, -math.inf)
        safe_scores = torch.where(has_any, masked, torch.zeros_like(masked))
        row_max = safe_scores.max(dim=-1, keepdim=True).values
        exp_s = torch.where(causal, torch.exp(safe_scores - row_max), torch.zeros_like(safe_scores))
        denom = exp_s.sum(dim=-1, keepdim=True)
        probs = torch.where(has_any, exp_s / denom.clamp_min(1e-30), torch.zeros_like(exp_s))

        o_c = torch.matmul(probs.reshape(B, H_kv, G * c_len, k_eff), v_c).reshape(B, H_q, c_len, D).to(q.dtype)
        lse_c = torch.where(
            has_any.squeeze(-1).expand(B, H_kv, G, c_len),
            row_max.squeeze(-1) + torch.log(denom.squeeze(-1).clamp_min(1e-30)),
            torch.full((B, H_kv, G, c_len), -math.inf, device=q.device, dtype=torch.float32),
        ).reshape(B, H_q, c_len)

        if not need_grad:
            o_out[:, :, q0:q1, :] = o_c
            lse_out[:, :, q0:q1] = lse_c
        else:
            o_chunks.append(o_c)
            lse_chunks.append(lse_c)

    if not need_grad:
        return o_out, lse_out
    return torch.cat(o_chunks, dim=2), torch.cat(lse_chunks, dim=2)


# ---------------------------------------------------------------------------
# Portable Triton Packed Causal Attention (sm_80 / sm_86 / sm_89 / sm_90)
# Supports exact forward + exact backward w.r.t. BOTH dO and dLSE!
# ---------------------------------------------------------------------------

@triton.jit
def _packed_causal_fwd_kernel(
    Q, K, V, Frontier, LfQ, LfK, O, LSE,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_fb, stride_fh, stride_ft,
    stride_lqb, stride_lqh, stride_lqt,
    stride_lkb, stride_lkh, stride_lkn,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_lb, stride_lh, stride_lt,
    H_q, T, N, scale,
    G: tl.constexpr,
    HAS_DECAY: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_q
    h_q = pid_bh % H_q
    h_kv = h_q // G

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_d = tl.arange(0, HEAD_DIM)
    q_valid = offs_q < T

    # Load per-query causal frontier
    f_ptrs = Frontier + b * stride_fb + h_kv * stride_fh + offs_q * stride_ft
    front = tl.load(f_ptrs, mask=q_valid, other=0)
    max_front = tl.max(front, axis=0)
    min_front = tl.min(tl.where(q_valid, front, max_front), axis=0)

    q_ptrs = Q + b * stride_qb + h_q * stride_qh + offs_q[:, None] * stride_qt + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=q_valid[:, None], other=0.0)

    if HAS_DECAY:
        lfq_ptrs = LfQ + b * stride_lqb + h_kv * stride_lqh + offs_q * stride_lqt
        lfq = tl.load(lfq_ptrs, mask=q_valid, other=0.0).to(tl.float32)

    m_i = tl.full((BLOCK_Q,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_Q, HEAD_DIM), dtype=tl.float32)

    k_base = K + b * stride_kb + h_kv * stride_kh
    v_base = V + b * stride_vb + h_kv * stride_vh
    if HAS_DECAY:
        lfk_base = LfK + b * stride_lkb + h_kv * stride_lkh

    # Loop ONLY up to max_front (skipping all future packed key tiles!)
    n_limit = tl.minimum(max_front, N)
    for start_n in range(0, n_limit, BLOCK_K):
        offs_n = start_n + tl.arange(0, BLOCK_K)
        k_valid = offs_n < n_limit

        k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=k_valid[:, None], other=0.0)
        v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=k_valid[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * scale
        if HAS_DECAY:
            lfk = tl.load(lfk_base + offs_n * stride_lkn, mask=k_valid, other=0.0).to(tl.float32)
            qk += lfq[:, None] - lfk[None, :]

        # Interior tiles (start_n + BLOCK_K <= min_front) need no causal mask!
        if start_n + BLOCK_K > min_front:
            causal_mask = (offs_n[None, :] < front[:, None]) & q_valid[:, None]
            qk = tl.where(causal_mask, qk, -float("inf"))
        else:
            qk = tl.where(q_valid[:, None], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        has_new = m_ij > -float("inf")
        has_any = m_new > -float("inf")

        alpha = tl.where(has_any & (m_i > -float("inf")), tl.exp(m_i - m_new), 0.0)
        p = tl.where(has_new[:, None] & (qk > -float("inf")), tl.exp(qk - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee").to(tl.float32)
        m_i = m_new

    has_any = l_i > 0.0
    out = tl.where(has_any[:, None], acc / tl.where(has_any, l_i, 1.0)[:, None], 0.0)
    lse = tl.where(has_any, m_i + tl.log(tl.where(has_any, l_i, 1.0)), -float("inf"))

    o_ptrs = O + b * stride_ob + h_q * stride_oh + offs_q[:, None] * stride_ot + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=q_valid[:, None])
    lse_ptrs = LSE + b * stride_lb + h_q * stride_lh + offs_q * stride_lt
    tl.store(lse_ptrs, lse, mask=q_valid)


@triton.jit
def _packed_causal_bwd_dq_kernel(
    Q, K, V, Frontier, LfQ, LfK, LSE, dO, dLSE, Delta, dQ, dLfQ,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_fb, stride_fh, stride_ft,
    stride_lqb, stride_lqh, stride_lqt,
    stride_lkb, stride_lkh, stride_lkn,
    stride_lb, stride_lh, stride_lt,
    stride_dob, stride_doh, stride_dot, stride_dod,
    stride_dlb, stride_dlh, stride_dlt,
    stride_db, stride_dh, stride_dt,
    stride_dqb, stride_dqh, stride_dqt, stride_dqd,
    stride_dlfqb, stride_dlfqh, stride_dlfqt,
    H_q, T, N, scale,
    G: tl.constexpr,
    HAS_DECAY: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_q
    h_q = pid_bh % H_q
    h_kv = h_q // G

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_d = tl.arange(0, HEAD_DIM)
    q_valid = offs_q < T

    front = tl.load(Frontier + b * stride_fb + h_kv * stride_fh + offs_q * stride_ft, mask=q_valid, other=0)
    max_front = tl.max(front, axis=0)
    n_limit = tl.minimum(max_front, N)

    q = tl.load(Q + b * stride_qb + h_q * stride_qh + offs_q[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=q_valid[:, None], other=0.0)
    do = tl.load(dO + b * stride_dob + h_q * stride_doh + offs_q[:, None] * stride_dot + offs_d[None, :] * stride_dod, mask=q_valid[:, None], other=0.0)
    lse = tl.load(LSE + b * stride_lb + h_q * stride_lh + offs_q * stride_lt, mask=q_valid, other=-float("inf"))
    delta = tl.load(Delta + b * stride_db + h_q * stride_dh + offs_q * stride_dt, mask=q_valid, other=0.0)
    dlse = tl.load(dLSE + b * stride_dlb + h_q * stride_dlh + offs_q * stride_dlt, mask=q_valid, other=0.0)
    # Zero out d_lse where frontier == 0 to avoid 0 * inf or NaN
    dlse = tl.where(front > 0, dlse, 0.0)

    if HAS_DECAY:
        lfq = tl.load(LfQ + b * stride_lqb + h_kv * stride_lqh + offs_q * stride_lqt, mask=q_valid, other=0.0).to(tl.float32)

    dq_acc = tl.zeros((BLOCK_Q, HEAD_DIM), dtype=tl.float32)
    dlfq_acc = tl.zeros((BLOCK_Q,), dtype=tl.float32)

    k_base = K + b * stride_kb + h_kv * stride_kh
    v_base = V + b * stride_vb + h_kv * stride_vh
    if HAS_DECAY:
        lfk_base = LfK + b * stride_lkb + h_kv * stride_lkh

    for start_n in range(0, n_limit, BLOCK_K):
        offs_n = start_n + tl.arange(0, BLOCK_K)
        k_valid = offs_n < n_limit
        k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=k_valid[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=k_valid[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * scale
        if HAS_DECAY:
            lfk = tl.load(lfk_base + offs_n * stride_lkn, mask=k_valid, other=0.0).to(tl.float32)
            qk += lfq[:, None] - lfk[None, :]

        causal_mask = (offs_n[None, :] < front[:, None]) & q_valid[:, None] & (front[:, None] > 0)
        p = tl.where(causal_mask, tl.exp(qk - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee").to(tl.float32)
        ds = p * (dp - delta[:, None] + dlse[:, None])
        dq_acc += tl.dot(ds.to(k.dtype), k, input_precision="ieee").to(tl.float32) * scale
        if HAS_DECAY:
            dlfq_acc += tl.sum(ds, axis=1)

    tl.store(
        dQ + b * stride_dqb + h_q * stride_dqh + offs_q[:, None] * stride_dqt + offs_d[None, :] * stride_dqd,
        dq_acc.to(dQ.dtype.element_ty),
        mask=q_valid[:, None],
    )
    if HAS_DECAY:
        tl.store(
            dLfQ + b * stride_dlfqb + h_q * stride_dlfqh + offs_q * stride_dlfqt,
            dlfq_acc,
            mask=q_valid,
        )


@triton.jit
def _packed_causal_bwd_dkv_kernel(
    Q, K, V, Frontier, LfQ, LfK, LSE, dO, dLSE, Delta, dK, dV, dLfK,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_fb, stride_fh, stride_ft,
    stride_lqb, stride_lqh, stride_lqt,
    stride_lkb, stride_lkh, stride_lkn,
    stride_lb, stride_lh, stride_lt,
    stride_dob, stride_doh, stride_dot, stride_dod,
    stride_dlb, stride_dlh, stride_dlt,
    stride_db, stride_dh, stride_dt,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    stride_dlfkb, stride_dlfkh, stride_dlfkn,
    H_kv, T, N, scale,
    G: tl.constexpr,
    HAS_DECAY: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    # Parallel over (k_block, b * H_kv): loops over the G query heads cleanly without atomics!
    pid_k = tl.program_id(0)
    pid_bhkv = tl.program_id(1)
    b = pid_bhkv // H_kv
    h_kv = pid_bhkv % H_kv

    offs_n = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, HEAD_DIM)
    k_valid = offs_n < N

    k = tl.load(K + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=k_valid[:, None], other=0.0)
    v = tl.load(V + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=k_valid[:, None], other=0.0)
    if HAS_DECAY:
        lfk = tl.load(LfK + b * stride_lkb + h_kv * stride_lkh + offs_n * stride_lkn, mask=k_valid, other=0.0).to(tl.float32)

    dk_acc = tl.zeros((BLOCK_K, HEAD_DIM), dtype=tl.float32)
    dv_acc = tl.zeros((BLOCK_K, HEAD_DIM), dtype=tl.float32)
    dlfk_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)

    f_base = Frontier + b * stride_fb + h_kv * stride_fh
    if HAS_DECAY:
        lfq_base = LfQ + b * stride_lqb + h_kv * stride_lqh

    min_slot = pid_k * BLOCK_K
    for start_q in range(0, T, BLOCK_Q):
        offs_q = start_q + tl.arange(0, BLOCK_Q)
        q_valid = offs_q < T
        front = tl.load(f_base + offs_q * stride_ft, mask=q_valid, other=0)
        # Skip query tiles whose causal frontier has not reached this key block yet!
        if tl.max(front, axis=0) > min_slot:
            if HAS_DECAY:
                lfq = tl.load(lfq_base + offs_q * stride_lqt, mask=q_valid, other=0.0).to(tl.float32)
            causal_mask = (offs_n[None, :] < front[:, None]) & q_valid[:, None] & k_valid[None, :] & (front[:, None] > 0)
            for g_idx in tl.static_range(0, G):
                h_q = h_kv * G + g_idx
                q = tl.load(Q + b * stride_qb + h_q * stride_qh + offs_q[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=q_valid[:, None], other=0.0)
                do = tl.load(dO + b * stride_dob + h_q * stride_doh + offs_q[:, None] * stride_dot + offs_d[None, :] * stride_dod, mask=q_valid[:, None], other=0.0)
                lse = tl.load(LSE + b * stride_lb + h_q * stride_lh + offs_q * stride_lt, mask=q_valid, other=-float("inf"))
                delta = tl.load(Delta + b * stride_db + h_q * stride_dh + offs_q * stride_dt, mask=q_valid, other=0.0)
                dlse = tl.load(dLSE + b * stride_dlb + h_q * stride_dlh + offs_q * stride_dlt, mask=q_valid, other=0.0)
                dlse = tl.where(front > 0, dlse, 0.0)

                qk = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * scale
                if HAS_DECAY:
                    qk += lfq[:, None] - lfk[None, :]
                p = tl.where(causal_mask, tl.exp(qk - lse[:, None]), 0.0)
                dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision="ieee").to(tl.float32)
                dp = tl.dot(do, tl.trans(v), input_precision="ieee").to(tl.float32)
                ds = p * (dp - delta[:, None] + dlse[:, None])
                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision="ieee").to(tl.float32) * scale
                if HAS_DECAY:
                    dlfk_acc -= tl.sum(ds, axis=0)

    tl.store(
        dK + b * stride_dkb + h_kv * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk_acc.to(dK.dtype.element_ty),
        mask=k_valid[:, None],
    )
    tl.store(
        dV + b * stride_dvb + h_kv * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv_acc.to(dV.dtype.element_ty),
        mask=k_valid[:, None],
    )
    if HAS_DECAY:
        tl.store(
            dLfK + b * stride_dlfkb + h_kv * stride_dlfkh + offs_n * stride_dlfkn,
            dlfk_acc,
            mask=k_valid,
        )


class _PackedCausalAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k_pack, v_pack, frontier, log_f_q, log_f_pack, scale: float):
        B, H_q, T, D = q.shape
        H_kv = k_pack.shape[1]
        N = k_pack.shape[2]
        G = H_q // H_kv
        has_decay = log_f_q is not None and log_f_pack is not None

        if N == 0:
            o = torch.zeros_like(q)
            lse = torch.full((B, H_q, T), -math.inf, device=q.device, dtype=torch.float32)
            ctx.save_for_backward(q, k_pack, v_pack, frontier, o, lse)
            ctx.has_decay = has_decay
            ctx.scale = scale
            ctx.empty = True
            return o, lse

        q_c = q.contiguous()
        k_c = k_pack.contiguous()
        v_c = v_pack.contiguous()
        f_c = frontier.to(torch.int32).contiguous()
        lfq_c = log_f_q.float().contiguous() if has_decay else f_c
        lfk_c = log_f_pack.float().contiguous() if has_decay else f_c

        o = torch.empty_like(q_c)
        lse = torch.empty((B, H_q, T), device=q.device, dtype=torch.float32)

        BLOCK_Q = 64 if D <= 64 else 32
        BLOCK_K = 64 if D <= 64 else 32
        grid = (triton.cdiv(T, BLOCK_Q), B * H_q)

        _packed_causal_fwd_kernel[grid](
            q_c, k_c, v_c, f_c, lfq_c, lfk_c, o, lse,
            *q_c.stride(),
            *k_c.stride(),
            *v_c.stride(),
            *f_c.stride(),
            *lfq_c.stride(),
            *lfk_c.stride(),
            *o.stride(),
            *lse.stride(),
            H_q, T, N, scale,
            G=G,
            HAS_DECAY=has_decay,
            BLOCK_Q=BLOCK_Q,
            BLOCK_K=BLOCK_K,
            HEAD_DIM=D,
            num_warps=4,
            num_stages=2,
        )

        if has_decay:
            ctx.save_for_backward(q_c, k_c, v_c, f_c, o, lse, lfq_c, lfk_c)
        else:
            ctx.save_for_backward(q_c, k_c, v_c, f_c, o, lse)
        ctx.has_decay = has_decay
        ctx.scale = scale
        ctx.empty = False
        return o, lse

    @staticmethod
    def backward(ctx, do, dlse):
        has_decay = ctx.has_decay
        if ctx.empty:
            q, k_pack, v_pack, _, _, _ = ctx.saved_tensors
            return (
                torch.zeros_like(q),
                torch.zeros_like(k_pack),
                torch.zeros_like(v_pack),
                None,
                torch.zeros((q.shape[0], k_pack.shape[1], q.shape[2]), device=q.device, dtype=torch.float32) if has_decay else None,
                torch.zeros((q.shape[0], k_pack.shape[1], 0), device=q.device, dtype=torch.float32) if has_decay else None,
                None,
            )

        if has_decay:
            q, k, v, frontier, o, lse, lfq, lfk = ctx.saved_tensors
        else:
            q, k, v, frontier, o, lse = ctx.saved_tensors
            lfq = frontier
            lfk = frontier

        B, H_q, T, D = q.shape
        H_kv = k.shape[1]
        N = k.shape[2]
        G = H_q // H_kv
        scale = ctx.scale

        do_c = do.contiguous() if do is not None else torch.zeros_like(q)
        dlse_c = dlse.float().contiguous() if dlse is not None else torch.zeros_like(lse)
        # Guard against upstream NaN on -inf lse slots (e.g. 0 * -inf from sigmoid backward)
        dlse_c = torch.nan_to_num(dlse_c, nan=0.0, posinf=0.0, neginf=0.0)
        delta = (do_c.float() * o.float()).sum(dim=-1).contiguous()  # [B, H_q, T]

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dlfq_hq = torch.empty((B, H_q, T), device=q.device, dtype=torch.float32) if has_decay else lse
        dlfk = torch.empty((B, H_kv, N), device=q.device, dtype=torch.float32) if has_decay else lfk

        BLOCK_Q = 32
        BLOCK_K = 32
        _packed_causal_bwd_dq_kernel[(triton.cdiv(T, BLOCK_Q), B * H_q)](
            q, k, v, frontier, lfq, lfk, lse, do_c, dlse_c, delta, dq, dlfq_hq,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *frontier.stride(),
            *lfq.stride(),
            *lfk.stride(),
            *lse.stride(),
            *do_c.stride(),
            *dlse_c.stride(),
            *delta.stride(),
            *dq.stride(),
            *dlfq_hq.stride(),
            H_q, T, N, scale,
            G=G,
            HAS_DECAY=has_decay,
            BLOCK_Q=BLOCK_Q,
            BLOCK_K=BLOCK_K,
            HEAD_DIM=D,
            num_warps=4,
            num_stages=2,
        )

        _packed_causal_bwd_dkv_kernel[(triton.cdiv(N, BLOCK_K), B * H_kv)](
            q, k, v, frontier, lfq, lfk, lse, do_c, dlse_c, delta, dk, dv, dlfk,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *frontier.stride(),
            *lfq.stride(),
            *lfk.stride(),
            *lse.stride(),
            *do_c.stride(),
            *dlse_c.stride(),
            *delta.stride(),
            *dk.stride(),
            *dv.stride(),
            *dlfk.stride(),
            H_kv, T, N, scale,
            G=G,
            HAS_DECAY=has_decay,
            BLOCK_Q=BLOCK_Q,
            BLOCK_K=BLOCK_K,
            HEAD_DIM=D,
            num_warps=4,
            num_stages=2,
        )

        dlfq = dlfq_hq.view(B, H_kv, G, T).sum(dim=2) if has_decay else None
        return dq, dk, dv, None, dlfq, (dlfk if has_decay else None), None


def packed_causal_attention(
    q: torch.Tensor,
    k_pack: torch.Tensor,
    v_pack: torch.Tensor,
    frontier: torch.Tensor,
    log_f_q: torch.Tensor | None = None,
    log_f_pack: torch.Tensor | None = None,
    scale: float | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed causal attention over retained keys, returning (o_exp, lse_exp).

    Uses portable Triton kernels (sm_80/86/89/90) on CUDA for power-of-two head_dim in {32, 64, 128}
    and falls back to the exact FP32 reference otherwise (e.g. CPU tests).
    """
    D = q.shape[-1]
    if scale is None:
        scale = D ** -0.5
    if use_triton and q.is_cuda and D in (32, 64, 128):
        return _PackedCausalAttentionFn.apply(q, k_pack, v_pack, frontier, log_f_q, log_f_pack, float(scale))
    return packed_causal_attention_ref(q, k_pack, v_pack, frontier, log_f_q, log_f_pack, scale)
