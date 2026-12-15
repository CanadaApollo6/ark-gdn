from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    HAS_FLA_GDN = True
except ImportError:
    HAS_FLA_GDN = False


def _gdn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    allow_neg_eigval: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 sequential GDN reference supporting native GQA (H_q != H_kv)."""
    B, T, H_q, D = q.shape
    H_kv = k.shape[2]
    G = H_q // H_kv
    scale = D ** -0.5

    q_n = F.normalize(q.float(), p=2, dim=-1) * scale
    k_n = F.normalize(k.float(), p=2, dim=-1)
    v_f = v.float()
    g_f = g.float()
    b_f = beta.float() * (2.0 if allow_neg_eigval else 1.0)

    state = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros((B, H_kv, D, D), device=q.device, dtype=torch.float32)
    )
    outs = []
    for t in range(T):
        decay = torch.exp(g_f[:, t, :])[:, :, None, None]  # [B, H_kv, 1, 1]
        state = state * decay
        kt = k_n[:, t, :, :]       # [B, H_kv, D]
        vt = v_f[:, t, :, :]       # [B, H_kv, D]
        bt = b_f[:, t, :, None]    # [B, H_kv, 1]
        # Delta update: S <- S + beta * outer(k, v - S^T k)
        pred = torch.einsum("bhdk,bhd->bhk", state, kt)
        delta = (vt - pred) * bt
        state = state + torch.einsum("bhd,bhk->bhdk", kt, delta)
        qt = q_n[:, t, :, :].view(B, H_kv, G, D)
        ot = torch.einsum("bhgd,bhdk->bhgk", qt, state).reshape(B, H_q, D)
        outs.append(ot)

    o = torch.stack(outs, dim=1).to(q.dtype)
    return o, state


def gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    keep_mask: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    allow_neg_eigval: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """GQA shared-state GDN prefill/training pass with exclusive Ark masking.

    When keep_mask[b, t, h_kv] is True (token routed to KV cache), setting
    beta_eff = beta * (~keep_mask) causes S_t = exp(g_t) * S_{t-1}: zero write,
    zero erase, exact full-timeline temporal decay.

    Args:
        q:         [B, T, H_q, D]
        k:         [B, T, H_kv, D]
        v:         [B, T, H_kv, D]
        g:         [B, T, H_kv] float32 log-decay (<= 0)
        beta:      [B, T, H_kv] write gate in (0, 1)
        keep_mask: optional [B, T, H_kv] bool (True => retained in KV, excluded from GDN)
        initial_state: optional [B, H_kv, D, D] float32

    Returns:
        o_gdn:       [B, T, H_q, D]
        final_state: [B, H_kv, D, D] float32 if output_final_state else None
    """
    B, T, H_q, D = q.shape
    H_kv = k.shape[2]
    G = H_q // H_kv

    beta_eff = beta if keep_mask is None else beta * (~keep_mask).to(beta.dtype)
    if allow_neg_eigval:
        beta_eff = beta_eff * 2.0

    if HAS_FLA_GDN and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        k_rep = k.repeat_interleave(G, dim=2)
        v_rep = v.repeat_interleave(G, dim=2)
        g_rep = g.float().repeat_interleave(G, dim=2)
        b_rep = beta_eff.repeat_interleave(G, dim=2)
        s0 = initial_state.repeat_interleave(G, dim=1).contiguous() if initial_state is not None else None
        o, final_all = chunk_gated_delta_rule(
            q=q,
            k=k_rep,
            v=v_rep,
            g=g_rep,
            beta=b_rep,
            initial_state=s0,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
        )
        final_kv = final_all.view(B, H_kv, G, D, D)[:, :, 0].contiguous() if output_final_state else None
        return o, final_kv

    o, state = _gdn_ref(q, k, v, g, beta_eff, initial_state=initial_state, allow_neg_eigval=False)
    return o, (state if output_final_state else None)


def gdn_decode_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    keep_mask: torch.Tensor | None,
    state: torch.Tensor,
    allow_neg_eigval: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-token GDN decode updating ONLY H_kv shared states and reading all H_q heads.

    Args:
        q:         [B, 1, H_q, D]
        k:         [B, 1, H_kv, D]
        v:         [B, 1, H_kv, D]
        g:         [B, 1, H_kv] float32 log-decay
        beta:      [B, 1, H_kv] write gate in (0, 1)
        keep_mask: optional [B, 1, H_kv] bool
        state:     [B, H_kv, D, D] float32

    Returns:
        o_gdn:     [B, 1, H_q, D]
        new_state: [B, H_kv, D, D] float32
    """
    B, _, H_q, D = q.shape
    H_kv = k.shape[2]
    G = H_q // H_kv
    beta_eff = beta if keep_mask is None else beta * (~keep_mask).to(beta.dtype)
    if allow_neg_eigval:
        beta_eff = beta_eff * 2.0

    if HAS_FLA_GDN and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        # Update only H_kv states once (using k as dummy query to avoid repeating state G times)
        _, new_state = fused_recurrent_gated_delta_rule(
            q=k,
            k=k,
            v=v,
            g=g.float(),
            beta=beta_eff,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        q_norm = F.normalize(q[:, 0].float(), p=2, dim=-1) * (D ** -0.5)
        o = torch.einsum("bhgd,bhdk->bhgk", q_norm.view(B, H_kv, G, D), new_state.float())
        return o.reshape(B, 1, H_q, D).to(q.dtype), new_state

    return _gdn_ref(q, k, v, g, beta_eff, initial_state=state, allow_neg_eigval=False)


def _integral_gdn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    integral_lambda: torch.Tensor,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    allow_neg_eigval: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Exact FP32 sequential Integral DeltaNet (`arXiv:2611.32063`) supporting native GQA.

    Fast associative state:
        S_t = exp(g_t) * S_{t-1} + beta_t * outer(k_t, v_t - S_{t-1}^T k_t)
    Slow integral EMA state (`lambda_h in [0, 1]`, typically ~1/1024):
        X_t = lambda_h * S_t + (1 - lambda_h) * X_{t-1}
    """
    B, T, H_q, D = q.shape
    H_kv = k.shape[2]
    G = H_q // H_kv
    scale = D ** -0.5

    lam_vec = integral_lambda.to(device=q.device, dtype=torch.float32).reshape(-1)
    if lam_vec.numel() != H_kv:
        raise ValueError(f"integral_lambda must have H_kv={H_kv} elements, got {tuple(integral_lambda.shape)}")
    lam = lam_vec.view(1, H_kv, 1, 1)
    one_minus_lam = 1.0 - lam

    q_n = F.normalize(q.float(), p=2, dim=-1) * scale
    k_n = F.normalize(k.float(), p=2, dim=-1)
    v_f = v.float()
    g_f = g.float()
    b_f = beta.float() * (2.0 if allow_neg_eigval else 1.0)

    if initial_state is not None:
        state_s = initial_state[0].float().clone()
        state_x = initial_state[1].float().clone()
    else:
        state_s = torch.zeros((B, H_kv, D, D), device=q.device, dtype=torch.float32)
        state_x = torch.zeros((B, H_kv, D, D), device=q.device, dtype=torch.float32)

    if T == 0:
        empty = torch.empty((B, 0, H_q, D), device=q.device, dtype=q.dtype)
        return empty, empty.clone(), (state_s, state_x)

    outs_gdn = []
    outs_int = []
    for t in range(T):
        decay = torch.exp(g_f[:, t, :])[:, :, None, None]
        state_s = state_s * decay
        kt = k_n[:, t, :, :]
        vt = v_f[:, t, :, :]
        bt = b_f[:, t, :, None]
        pred = torch.einsum("bhdk,bhd->bhk", state_s, kt)
        delta = (vt - pred) * bt
        state_s = state_s + torch.einsum("bhd,bhk->bhdk", kt, delta)
        state_x = lam * state_s + one_minus_lam * state_x

        qt = q_n[:, t, :, :].view(B, H_kv, G, D)
        outs_gdn.append(torch.einsum("bhgd,bhdk->bhgk", qt, state_s).reshape(B, H_q, D))
        outs_int.append(torch.einsum("bhgd,bhdk->bhgk", qt, state_x).reshape(B, H_q, D))

    return torch.stack(outs_gdn, dim=1).to(q.dtype), torch.stack(outs_int, dim=1).to(q.dtype), (state_s, state_x)


def integral_gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    integral_lambda: torch.Tensor,
    keep_mask: torch.Tensor | None = None,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    allow_neg_eigval: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """GQA shared-state Integral DeltaNet prefill returning `(o_gdn, o_int, final_states)`."""
    beta_eff = beta if keep_mask is None else beta * (~keep_mask).to(beta.dtype)
    if allow_neg_eigval:
        beta_eff = beta_eff * 2.0
    o_gdn, o_int, final_states = _integral_gdn_ref(
        q, k, v, g, beta_eff, integral_lambda, initial_state=initial_state, allow_neg_eigval=False
    )
    return o_gdn, o_int, (final_states if output_final_state else None)


def integral_gdn_decode_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    integral_lambda: torch.Tensor,
    keep_mask: torch.Tensor | None,
    state: tuple[torch.Tensor, torch.Tensor],
    allow_neg_eigval: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Single-token Integral DeltaNet decode step advancing both fast S and slow EMA X states."""
    B, _, H_q, D = q.shape
    H_kv = k.shape[2]
    G = H_q // H_kv
    beta_eff = beta if keep_mask is None else beta * (~keep_mask).to(beta.dtype)
    if allow_neg_eigval:
        beta_eff = beta_eff * 2.0

    state_s, state_x = state
    if HAS_FLA_GDN and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        lam_vec = integral_lambda.to(device=q.device, dtype=torch.float32).reshape(-1)
        if lam_vec.numel() != H_kv:
            raise ValueError(f"integral_lambda must have H_kv={H_kv} elements, got {tuple(integral_lambda.shape)}")
        lam = lam_vec.view(1, H_kv, 1, 1)
        # Pre-normalize k in FP32 to match `_integral_gdn_ref` (`F.normalize`, eps=1e-12) instead of
        # FLA's internal `rsqrt(sum(k^2) + 1e-6)` which diverges for small nonzero keys (S1).
        k_norm = F.normalize(k.float(), p=2, dim=-1).to(k.dtype)
        _, new_s = fused_recurrent_gated_delta_rule(
            q=k_norm,
            k=k_norm,
            v=v,
            g=g.float(),
            beta=beta_eff,
            initial_state=state_s,
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
        )
        new_s_f = new_s.float()
        new_x = lam * new_s_f + (1.0 - lam) * state_x.float()
        q_norm = F.normalize(q[:, 0].float(), p=2, dim=-1) * (D ** -0.5)
        q_v = q_norm.view(B, H_kv, G, D)
        o_gdn = torch.einsum("bhgd,bhdk->bhgk", q_v, new_s_f).reshape(B, 1, H_q, D).to(q.dtype)
        o_int = torch.einsum("bhgd,bhdk->bhgk", q_v, new_x).reshape(B, 1, H_q, D).to(q.dtype)
        return o_gdn, o_int, (new_s_f, new_x)

    return _integral_gdn_ref(
        q, k, v, g, beta_eff, integral_lambda, initial_state=(state_s, state_x), allow_neg_eigval=False
    )


# ---------------------------------------------------------------------------
# Ark v1 scalar-gated normalized linear attention baseline (1 + elu, log-space)
# Used for apples-to-apples Ark v1 vs Ark-GDN ablations on RTX 3090 / Colab.
# ---------------------------------------------------------------------------

def positive_elu_plus_one(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.elu(x.float()) + 1.0 + eps


def ark_v1_linear_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_f: torch.Tensor,
    keep_mask: torch.Tensor,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Chunkwise log-stabilized positive linear attention (Ark v1 Eq. 5-6 & Alg. 4-6).

    Maintains normalized value mean V_bar [B, H_kv, D, D] and log-mass log_z [B, H_kv, D]
    so long contexts never overflow/underflow.

    Returns:
        o_lin:   [B, H_q, T, D] normalized linear-branch output
        lse_lin: [B, H_q, T] float32 log(Z_t^lin)
        state:   (v_bar [B, H_kv, D, D], log_z [B, H_kv, D]) if output_final_state
    """
    B, T, H_q, D = q.shape
    H_kv = k.shape[2]
    G = H_q // H_kv
    scale = D ** -0.5
    log_scale = math.log(scale)

    phi_q = positive_elu_plus_one(q)                       # [B, T, H_q, D]
    phi_k = positive_elu_plus_one(k)                       # [B, T, H_kv, D]
    log_phi_k = torch.where(keep_mask.unsqueeze(-1), torch.full_like(phi_k, -math.inf), torch.log(phi_k))
    v_f = v.float()
    lf = log_f.float()                                     # [B, T, H_kv] <= 0

    if initial_state is not None:
        v_bar, log_z = initial_state[0].float().clone(), initial_state[1].float().clone()
    else:
        v_bar = torch.zeros((B, H_kv, D, D), device=q.device, dtype=torch.float32)
        log_z = torch.full((B, H_kv, D), -math.inf, device=q.device, dtype=torch.float32)

    o_chunks = []
    lse_chunks = []

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        lf_c = lf[:, start:end, :]                         # [B, C, H_kv]
        cum = lf_c.cumsum(dim=1)                           # [B, C, H_kv]
        # Decay from chunk start (0) to local position t: cum[:, t]
        # Decay between j <= t inside chunk: cum[:, t] - cum[:, j]
        # [B, H_kv, C, C]
        cum_bh = cum.transpose(1, 2)
        delta_local = cum_bh.unsqueeze(-1) - cum_bh.unsqueeze(-2)
        causal = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool))
        delta_local = delta_local.masked_fill(~causal, -math.inf)

        # Incoming boundary contribution for each query t in chunk
        # log_z_prev[b, h_kv, t, d] = log_z[b, h_kv, d] + cum[b, h_kv, t]
        log_z_t = log_z.unsqueeze(2) + cum_bh.unsqueeze(-1)              # [B, H_kv, C, D]
        phi_q_c = phi_q[:, start:end].permute(0, 2, 1, 3).view(B, H_kv, G, C, D)
        log_q_c = torch.log(phi_q_c)
        eta = log_q_c + log_z_t.unsqueeze(2)                             # [B, H_kv, G, C, D]
        has_prev = torch.isfinite(eta).any(dim=-1)                       # [B, H_kv, G, C]
        eta_max = torch.where(has_prev, eta.max(dim=-1).values, torch.zeros_like(eta[..., 0]))
        w_prev = torch.where(torch.isfinite(eta), torch.exp(eta - eta_max.unsqueeze(-1)), torch.zeros_like(eta))
        z_prev = w_prev.sum(dim=-1)                                      # [B, H_kv, G, C]
        lse_prev = torch.where(
            z_prev > 0,
            eta_max + torch.log(z_prev.clamp_min(1e-30)),
            torch.full_like(eta_max, -math.inf),
        )
        o_prev = torch.einsum("bhgcd,bhdk->bhgck", w_prev / z_prev.clamp_min(1e-30).unsqueeze(-1), v_bar)

        # Local within-chunk contributions
        # score_local[b, h_kv, g, t, j] = (phi_q . phi_k_masked) * exp(delta_local)
        lpk_c = log_phi_k[:, start:end].transpose(1, 2)                  # [B, H_kv, C, D]
        pk_masked = torch.where(torch.isfinite(lpk_c), torch.exp(lpk_c), torch.zeros_like(lpk_c))
        dot_local = torch.einsum("bhgtd,bhjd->bhgtj", phi_q_c, pk_masked)
        log_dot = torch.where(dot_local > 0, torch.log(dot_local.clamp_min(1e-30)), torch.full_like(dot_local, -math.inf))
        a_local = log_dot + delta_local.unsqueeze(2)                     # [B, H_kv, G, C, C]

        has_loc = torch.isfinite(a_local).any(dim=-1)
        loc_max = torch.where(has_loc, a_local.max(dim=-1).values, torch.zeros_like(a_local[..., 0]))
        w_loc = torch.where(torch.isfinite(a_local), torch.exp(a_local - loc_max.unsqueeze(-1)), torch.zeros_like(a_local))
        z_loc = w_loc.sum(dim=-1)
        lse_loc = torch.where(
            z_loc > 0,
            loc_max + torch.log(z_loc.clamp_min(1e-30)),
            torch.full_like(loc_max, -math.inf),
        )
        v_c = v_f[:, start:end].transpose(1, 2)                          # [B, H_kv, C, D]
        o_loc = torch.einsum("bhgtj,bhjk->bhgtk", w_loc / z_loc.clamp_min(1e-30).unsqueeze(-1), v_c)

        # Stable merge of boundary + local
        m_both = torch.maximum(lse_prev, lse_loc)
        has_both = torch.isfinite(m_both)
        m_safe = torch.where(has_both, m_both, torch.zeros_like(m_both))
        wp = torch.where(torch.isfinite(lse_prev), torch.exp(lse_prev - m_safe), torch.zeros_like(m_safe))
        wl = torch.where(torch.isfinite(lse_loc), torch.exp(lse_loc - m_safe), torch.zeros_like(m_safe))
        zt = (wp + wl).clamp_min(1e-30)
        o_chunk = torch.where(
            has_both.unsqueeze(-1),
            (wp.unsqueeze(-1) * o_prev + wl.unsqueeze(-1) * o_loc) / zt.unsqueeze(-1),
            torch.zeros_like(o_prev),
        )
        lse_chunk = torch.where(
            has_both,
            m_safe + torch.log(zt) + log_scale,
            torch.full_like(m_safe, -math.inf),
        )
        o_chunks.append(o_chunk.reshape(B, H_q, C, D))
        lse_chunks.append(lse_chunk.reshape(B, H_q, C))

        # Update chunk-end state (V_bar, log_z) in log space
        # Decay from each j in chunk to chunk end C-1
        end_decay = (cum_bh[:, :, -1:] - cum_bh)                         # [B, H_kv, C]
        log_k_end = lpk_c + end_decay.unsqueeze(-1)                      # [B, H_kv, C, D]
        has_ck = torch.isfinite(log_k_end).any(dim=2)                    # [B, H_kv, D]
        ck_max = torch.where(has_ck, log_k_end.max(dim=2).values, torch.zeros_like(log_k_end[:, :, 0]))
        w_ck = torch.where(torch.isfinite(log_k_end), torch.exp(log_k_end - ck_max.unsqueeze(2)), torch.zeros_like(log_k_end))
        z_ck = w_ck.sum(dim=2)                                           # [B, H_kv, D]
        log_z_loc = torch.where(z_ck > 0, ck_max + torch.log(z_ck.clamp_min(1e-30)), torch.full_like(ck_max, -math.inf))
        v_bar_loc = torch.einsum("bhcd,bhck->bhdk", w_ck / z_ck.clamp_min(1e-30).unsqueeze(2), v_c)

        log_z_dec = log_z + cum_bh[:, :, -1:]                            # [B, H_kv, D]
        m_st = torch.maximum(log_z_dec, log_z_loc)
        has_st = torch.isfinite(m_st)
        m_st_safe = torch.where(has_st, m_st, torch.zeros_like(m_st))
        w_old = torch.where(torch.isfinite(log_z_dec), torch.exp(log_z_dec - m_st_safe), torch.zeros_like(m_st_safe))
        w_new = torch.where(torch.isfinite(log_z_loc), torch.exp(log_z_loc - m_st_safe), torch.zeros_like(m_st_safe))
        z_st = (w_old + w_new).clamp_min(1e-30)
        v_bar = torch.where(
            has_st.unsqueeze(-1),
            (w_old.unsqueeze(-1) * v_bar + w_new.unsqueeze(-1) * v_bar_loc) / z_st.unsqueeze(-1),
            torch.zeros_like(v_bar),
        )
        log_z = torch.where(has_st, m_st_safe + torch.log(z_st), torch.full_like(m_st_safe, -math.inf))

    o_lin = torch.cat(o_chunks, dim=2).to(q.dtype)
    lse_lin = torch.cat(lse_chunks, dim=2)
    return o_lin, lse_lin, ((v_bar, log_z) if output_final_state else None)


def ark_v1_linear_decode_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_f: torch.Tensor,
    keep_mask: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Single-step Ark v1 decode with exact zero-mean-write cancellation when keep_mask=True."""
    B, _, H_q, D = q.shape
    H_kv = k.shape[2]
    G = H_q // H_kv
    log_scale = math.log(D ** -0.5)

    v_bar, log_z = state[0].float(), state[1].float()
    log_z_dec = log_z + log_f[:, 0, :, None].float()  # [B, H_kv, D]

    phi_k = positive_elu_plus_one(k[:, 0])            # [B, H_kv, D]
    log_bk = torch.where(keep_mask[:, 0, :, None], torch.full_like(phi_k, -math.inf), torch.log(phi_k))

    m = torch.maximum(log_z_dec, log_bk)
    has = torch.isfinite(m)
    m_safe = torch.where(has, m, torch.zeros_like(m))
    w_old = torch.where(torch.isfinite(log_z_dec), torch.exp(log_z_dec - m_safe), torch.zeros_like(m_safe))
    w_new = torch.where(torch.isfinite(log_bk), torch.exp(log_bk - m_safe), torch.zeros_like(m_safe))
    z_tot = (w_old + w_new).clamp_min(1e-30)

    # When keep_mask is True, w_new == 0 and w_old / z_tot == 1 => v_bar unchanged!
    v_new = v[:, 0].float().unsqueeze(2).expand(-1, -1, D, -1)
    v_bar_new = torch.where(
        has.unsqueeze(-1),
        (w_old.unsqueeze(-1) * v_bar + w_new.unsqueeze(-1) * v_new) / z_tot.unsqueeze(-1),
        torch.zeros_like(v_bar),
    )
    log_z_new = torch.where(has, m_safe + torch.log(z_tot), torch.full_like(m_safe, -math.inf))

    phi_q = positive_elu_plus_one(q[:, 0]).view(B, H_kv, G, D)
    eta = torch.log(phi_q) + log_z_new.unsqueeze(2)   # [B, H_kv, G, D]
    has_q = torch.isfinite(eta).any(dim=-1)
    eta_max = torch.where(has_q, eta.max(dim=-1).values, torch.zeros_like(eta[..., 0]))
    w_q = torch.where(torch.isfinite(eta), torch.exp(eta - eta_max.unsqueeze(-1)), torch.zeros_like(eta))
    z_q = w_q.sum(dim=-1)
    o = torch.einsum("bhgd,bhdk->bhgk", w_q / z_q.clamp_min(1e-30).unsqueeze(-1), v_bar_new)
    o = torch.where(has_q.unsqueeze(-1), o, torch.zeros_like(o))
    lse = torch.where(
        z_q > 0,
        eta_max + torch.log(z_q.clamp_min(1e-30)) + log_scale,
        torch.full_like(eta_max, -math.inf),
    )
    return o.reshape(B, H_q, 1, D).to(q.dtype), lse.reshape(B, H_q, 1), (v_bar_new, log_z_new)
