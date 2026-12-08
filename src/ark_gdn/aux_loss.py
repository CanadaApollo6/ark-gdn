from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ark_gdn.gdn_branch import positive_elu_plus_one


def sample_query_indices(
    batch_size: int,
    seq_len: int,
    num_queries: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample |Q| query positions per sequence uniformly with replacement."""
    q_count = min(num_queries, seq_len)
    return torch.randint(0, seq_len, (batch_size, q_count), device=device, dtype=torch.long)


def ark_gdn_router_loss(
    q_exp: torch.Tensor,
    k_exp: torch.Tensor,
    v: torch.Tensor,
    o_gdn_ref: torch.Tensor,
    router_scores: torch.Tensor,
    query_idx: torch.Tensor,
    *,
    log_f_cum: torch.Tensor | None = None,
    teacher_norm: torch.nn.Module | None = None,
    bg_temp: float = 0.25,
    detach_backbone: bool = True,
) -> torch.Tensor:
    """O(|Q| T) GDN-residual-weighted spike-aware KL router loss for Ark-GDN.

    For each sampled query t in Q:
      1. Compute exact causal softmax teacher P_exp[t, j] = softmax(logits) and o_teacher[t].
      2. Form a smooth, position-matched background distribution P_bg = softmax(bg_temp * logits)
         using the exact same positional geometry (RoPE or FoX) as P_exp. On diffuse background
         queries P_exp ~= P_bg so KL is small; on spiky retrieval keys P_exp >> P_bg so KL spikes.
      3. Mix P_tilde[t, j] proportional to r_tilde[j] * P_exp[t, j] + (1 - r_tilde[j]) * P_bg[t, j]
         and compute kl_t = KL(P_exp[t] || P_tilde[t]).
      4. Weight each sampled query by mean-normalized GDN recall error so KV budget concentrates
         on spiky keys that GDN actually fails to recall without inflating loss scale vs L_budget.

    Only `router_scores` receives gradient when `detach_backbone=True`.
    """
    B, H_q, T, D = q_exp.shape
    H_kv = k_exp.shape[1]
    G = H_q // H_kv
    Q = query_idx.shape[1]
    scale = D ** -0.5

    if detach_backbone:
        q_exp = q_exp.detach()
        k_exp = k_exp.detach()
        v = v.detach()
        o_gdn_ref = o_gdn_ref.detach()
        if log_f_cum is not None:
            log_f_cum = log_f_cum.detach()

    idx_q_d = query_idx[:, None, :, None].expand(B, H_q, Q, D)
    q_s = q_exp.float().gather(2, idx_q_d)                         # [B, H_q, Q, D]
    o_gdn_s = o_gdn_ref.float().gather(2, idx_q_d)                 # [B, H_q, Q, D]

    k_rep = k_exp.float().repeat_interleave(G, dim=1)              # [B, H_q, T, D]
    v_rep = v.float().repeat_interleave(G, dim=1)                  # [B, H_q, T, D]

    logits = torch.matmul(q_s, k_rep.transpose(-2, -1)) * scale    # [B, H_q, Q, T]
    key_pos = torch.arange(T, device=q_exp.device).view(1, 1, 1, T)
    causal = key_pos <= query_idx[:, None, :, None]                # [B, 1, Q, T]

    if log_f_cum is not None:
        lf_rep = log_f_cum.float().repeat_interleave(G, dim=1)     # [B, H_q, T]
        lf_q = lf_rep.gather(2, query_idx[:, None, :].expand(B, H_q, Q)).unsqueeze(-1)
        logits = logits + (lf_q - lf_rep.unsqueeze(-2))

    logits_causal = logits.masked_fill(~causal, -math.inf)
    p_exp = torch.softmax(logits_causal, dim=-1)
    p_bg = torch.softmax((bg_temp * logits).masked_fill(~causal, -math.inf), dim=-1)
    o_teacher = torch.matmul(p_exp, v_rep)                         # [B, H_q, Q, D]
    if teacher_norm is not None:
        with torch.no_grad():
            o_teacher = teacher_norm(o_teacher).float()

    # Mean-normalized detached GDN recall error weight per sampled (batch, head, query)
    err_sq = (o_teacher - o_gdn_s).pow(2).sum(dim=-1)
    ref_sq = o_teacher.pow(2).sum(dim=-1).clamp_min(1e-4)
    raw_w = (err_sq / ref_sq).detach().clamp(0.1, 4.0)             # [B, H_q, Q]
    gdn_weight = raw_w / raw_w.mean().clamp_min(1e-4)

    r_rep = router_scores.transpose(1, 2).float().repeat_interleave(G, dim=1).unsqueeze(2)
    mix = (r_rep * p_exp + (1.0 - r_rep) * p_bg).masked_fill(~causal, 0.0)
    p_tilde = mix / mix.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    kl = (p_exp * (torch.log(p_exp.clamp_min(1e-30)) - torch.log(p_tilde.clamp_min(1e-30)))).masked_fill(~causal, 0.0)
    kl_per_query = kl.sum(dim=-1)                                  # [B, H_q, Q]
    return (gdn_weight * kl_per_query).mean()


def ark_v1_router_kl_loss(
    q_exp: torch.Tensor,
    k_exp: torch.Tensor,
    q_lin: torch.Tensor,
    k_lin: torch.Tensor,
    log_f_cum: torch.Tensor,
    router_scores: torch.Tensor,
    query_idx: torch.Tensor,
    *,
    detach_backbone: bool = True,
) -> torch.Tensor:
    """Exact Ark v1 sampled-query KL divergence loss (Eq. 8): KL(P^exp || P_tilde)."""
    B, H_q, T, D = q_exp.shape
    H_kv = k_exp.shape[1]
    G = H_q // H_kv
    Q = query_idx.shape[1]
    scale = D ** -0.5

    if detach_backbone:
        q_exp = q_exp.detach()
        k_exp = k_exp.detach()
        q_lin = q_lin.detach()
        k_lin = k_lin.detach()
        log_f_cum = log_f_cum.detach()

    idx_q_d = query_idx[:, None, :, None].expand(B, H_q, Q, D)
    qe_s = q_exp.float().gather(2, idx_q_d)
    ql_s = positive_elu_plus_one(q_lin.gather(2, idx_q_d))

    ke_rep = k_exp.float().repeat_interleave(G, dim=1)
    kl_rep = positive_elu_plus_one(k_lin.repeat_interleave(G, dim=1))
    lf_rep = log_f_cum.float().repeat_interleave(G, dim=1)
    lf_q = lf_rep.gather(2, query_idx[:, None, :].expand(B, H_q, Q)).unsqueeze(-1)
    decay_log = lf_q - lf_rep.unsqueeze(-2)

    key_pos = torch.arange(T, device=q_exp.device).view(1, 1, 1, T)
    causal = key_pos <= query_idx[:, None, :, None]

    logits_exp = (torch.matmul(qe_s, ke_rep.transpose(-2, -1)) * scale + decay_log).masked_fill(~causal, -math.inf)
    p_exp = torch.softmax(logits_exp, dim=-1)

    dot_lin = torch.matmul(ql_s, kl_rep.transpose(-2, -1)).clamp_min(1e-30)
    logits_lin = (torch.log(dot_lin) + decay_log).masked_fill(~causal, -math.inf)
    p_lin = torch.softmax(logits_lin, dim=-1)

    r_rep = router_scores.transpose(1, 2).float().repeat_interleave(G, dim=1).unsqueeze(2)
    mix = (r_rep * p_exp + (1.0 - r_rep) * p_lin).masked_fill(~causal, 0.0)
    p_tilde = mix / mix.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    kl = (p_exp * (torch.log(p_exp.clamp_min(1e-30)) - torch.log(p_tilde.clamp_min(1e-30)))).masked_fill(~causal, 0.0)
    return kl.sum(dim=-1).mean()


def pooled_budget_loss(
    router_scores_list: list[torch.Tensor],
    keep_masks_list: list[torch.Tensor],
    target_linear_fraction: float,
) -> tuple[torch.Tensor, float]:
    """One-sided STE pooled compression penalty across all layers, KV groups, and positions."""
    if not router_scores_list:
        zero = torch.tensor(0.0)
        return zero, 1.0

    scores = torch.stack(router_scores_list, dim=0).float()
    masks = torch.stack(keep_masks_list, dim=0)
    hard_lin = (~masks).float()
    soft_lin = 1.0 - scores
    ste_lin = soft_lin + (hard_lin - soft_lin).detach()

    seq_lin = ste_lin.mean(dim=(0, 2, 3))
    shortfall = F.relu(target_linear_fraction - seq_lin)
    loss = shortfall.pow(2).mean()
    realized = float(hard_lin.mean().item())
    return loss, realized
