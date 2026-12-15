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


@torch.no_grad()
def sadl_capacity_diagnostics(
    h: torch.Tensor,
    z: torch.Tensor | None = None,
    *,
    snr: float = 10.0,
    ridge: float = 1e-3,
    eps: float = 1e-6,
    dc_warn_threshold: float = 0.05,
    rank_warn_threshold: float = 0.10,
) -> dict[str, float]:
    """SADL (`arXiv:2611.21596`) finite-SNR spectral capacity & collapse diagnostics.

    Measures scale-invariant representation health in FP64 without touching gradients:
      - `centered_energy_fraction`: `tr(Cov(H)) / tr(E[H H^T])` in `[0, 1]`. Drops near 0
        when representations suffer DC-offset collapse (often masked by RMSNorm/LayerNorm).
      - `k_exc`: `logdet(I + (snr / E[||h||^2 / D]) * Cov(H)) / (D * log(1 + snr))` in `[0, 1]`.
        Equals `1.0` for isotropic zero-mean representations and drops near `0.0` under either
        rank collapse or DC-offset collapse.
      - `k_tr` (when target `z` is provided, treated as stop-gradient `sg(Z)`): finite-SNR
        regularized CCA channel capacity `logdet(I + snr * C^T C) / (min(Dh, Dz) * log(1 + snr))`
        in `[0, 1]`, where `C = L_H^{-1} Cov(H, Z) L_Z^{-T}` via Cholesky + triangular solves.
    """
    if not math.isfinite(snr) or snr <= 0.0:
        raise ValueError(f"snr must be finite and > 0, got {snr}")
    if not math.isfinite(ridge) or ridge <= 0.0:
        raise ValueError(f"ridge must be finite and > 0, got {ridge}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    if h.ndim < 2 or h.numel() == 0:
        raise ValueError(f"h must be a non-empty tensor with ndim >= 2, got shape {tuple(h.shape)}")

    h_mat = h.detach().reshape(-1, h.shape[-1]).to(dtype=torch.float64)
    if not torch.isfinite(h_mat).all():
        raise ValueError("sadl_capacity_diagnostics received non-finite values in h")

    n_samples, d_h = h_mat.shape
    device = h_mat.device
    log_denom_1 = math.log1p(snr)

    # Normalize by max absolute entry FIRST (before any sum/mean/matmul so inputs up to 1e308
    # never overflow), then subtract row 0 before removing the residual mean so every constant
    # column cancels to exact bitwise 0.0 regardless of FP64 mean rounding (S7).
    h_scale = float(h_mat.abs().max().item())
    h_cen_norm: torch.Tensor | None = None
    cov_h_norm: torch.Tensor | None = None
    e_cen_norm = 0.0

    if h_scale == 0.0:
        total_energy = 0.0
        centered_energy = 0.0
        centered_energy_fraction = 0.0
        k_exc = 0.0
    else:
        h_unit = h_mat / h_scale
        e_tot_u = float((h_unit * h_unit).mean().item())
        total_energy = e_tot_u * h_scale * h_scale

        h_shifted = h_unit - h_unit[:1]
        h_cen_u = h_shifted - h_shifted.mean(dim=0, keepdim=True)
        hc_scale = float(h_cen_u.abs().max().item())
        if hc_scale == 0.0:
            centered_energy = 0.0
            centered_energy_fraction = 0.0
            k_exc = 0.0
        else:
            h_cen_norm = h_cen_u / hc_scale
            cov_h_norm = (h_cen_norm.T @ h_cen_norm) / float(n_samples)
            cov_h_norm = 0.5 * (cov_h_norm + cov_h_norm.T)
            e_cen_norm = float(cov_h_norm.diagonal().mean().clamp_min(0.0).item())
            centered_energy = e_cen_norm * (hc_scale * h_scale) * (hc_scale * h_scale)

            e_cen_u = e_cen_norm * (hc_scale * hc_scale)
            if e_tot_u <= 0.0 or e_cen_norm <= 0.0:
                centered_energy_fraction = 0.0
                k_exc = 0.0
            else:
                centered_energy_fraction = min(max(e_cen_u / e_tot_u, 0.0), 1.0)
                eye_h = torch.eye(d_h, device=device, dtype=torch.float64)
                m_exc = eye_h + ((snr / e_tot_u) * (hc_scale * hc_scale)) * cov_h_norm
                sign, logabsdet = torch.linalg.slogdet(m_exc)
                if float(sign.item()) <= 0.0 or not math.isfinite(float(logabsdet.item())):
                    k_exc = 0.0
                else:
                    k_exc = min(max(float(logabsdet.item()) / (d_h * log_denom_1), 0.0), 1.0)

    out: dict[str, float] = {
        "k_exc": k_exc,
        "centered_energy_fraction": centered_energy_fraction,
        "total_energy": total_energy,
        "centered_energy": centered_energy,
        "dc_collapse_warning": 1.0 if centered_energy_fraction < dc_warn_threshold else 0.0,
        "rank_collapse_warning": 1.0 if k_exc < rank_warn_threshold else 0.0,
    }

    if z is not None:
        if z.ndim < 2 or z.numel() == 0:
            raise ValueError(f"z must be a non-empty tensor with ndim >= 2, got shape {tuple(z.shape)}")
        z_mat = z.detach().reshape(-1, z.shape[-1]).to(device=device, dtype=torch.float64)
        if z_mat.shape[0] != n_samples:
            raise ValueError(
                f"z sample count ({z_mat.shape[0]}) must match h sample count ({n_samples})"
            )
        if not torch.isfinite(z_mat).all():
            raise ValueError("sadl_capacity_diagnostics received non-finite values in z")

        d_z = z_mat.shape[1]
        d_min = min(d_h, d_z)
        z_scale = float(z_mat.abs().max().item())

        if h_cen_norm is None or cov_h_norm is None or e_cen_norm <= 0.0 or z_scale == 0.0:
            k_tr = 0.0
        else:
            z_unit = z_mat / z_scale
            z_shifted = z_unit - z_unit[:1]
            z_cen_u = z_shifted - z_shifted.mean(dim=0, keepdim=True)
            zc_scale = float(z_cen_u.abs().max().item())
            if zc_scale == 0.0:
                k_tr = 0.0
            else:
                z_cen_norm = z_cen_u / zc_scale
                cov_z_norm = (z_cen_norm.T @ z_cen_norm) / float(n_samples)
                cov_z_norm = 0.5 * (cov_z_norm + cov_z_norm.T)
                e_cen_z_norm = float(cov_z_norm.diagonal().mean().clamp_min(0.0).item())
                if e_cen_z_norm <= 0.0:
                    k_tr = 0.0
                else:
                    # Rescale both centered normalized covariances to unit RMS energy so ridge * I
                    # is invariant to both overall scale and DC-to-variance ratio (S7).
                    cov_h_n = cov_h_norm / e_cen_norm
                    cov_z_n = cov_z_norm / e_cen_z_norm
                    cov_hz_n = ((h_cen_norm.T @ z_cen_norm) / float(n_samples)) / math.sqrt(e_cen_norm * e_cen_z_norm)

                    eye_h = torch.eye(d_h, device=device, dtype=torch.float64)
                    eye_z = torch.eye(d_z, device=device, dtype=torch.float64)
                    reg_h = cov_h_n + ridge * eye_h
                    reg_z = cov_z_n + ridge * eye_z
                    chol_h = torch.linalg.cholesky(reg_h)
                    chol_z = torch.linalg.cholesky(reg_z)
                    # Whitened cross-covariance C = L_h^{-1} Cov(H, Z) L_z^{-T}
                    tmp = torch.linalg.solve_triangular(chol_h, cov_hz_n, upper=False)
                    c_mat = torch.linalg.solve_triangular(chol_z, tmp.T, upper=False).T
                    gram = (c_mat.T @ c_mat) if d_z <= d_h else (c_mat @ c_mat.T)
                    gram = 0.5 * (gram + gram.T)
                    eye_m = torch.eye(d_min, device=device, dtype=torch.float64)
                    sign_tr, logabsdet_tr = torch.linalg.slogdet(eye_m + snr * gram)
                    if float(sign_tr.item()) <= 0.0 or not math.isfinite(float(logabsdet_tr.item())):
                        k_tr = 0.0
                    else:
                        k_tr = min(max(float(logabsdet_tr.item()) / (d_min * log_denom_1), 0.0), 1.0)
        out["k_tr"] = k_tr

    return out
