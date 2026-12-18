"""Block-Routed Window-Exit Ark-GDN (v2) + Frozen-Backbone Side-Adapter.

Partitions the causal history {0..t} at every query position t into two strictly
disjoint sets with exact prefill == autoregressive decode parity in FP32
(approximate in BF16 because hard-threshold block decisions can flip on
near-threshold blocks under BF16 rounding):

  1. Exact RoPE Softmax Set E(t):
       Sinks {0..S-1}  U  Local Ring {max(S, t-W+1)..t}  U  Global Blocks {j <= t-W : keep[block(j)]}
     - Sinks (default S=4) + Local Ring (default W=64) use O(1) memory and O(T*(S+W)) prefill time.
     - Contiguous blocks of size B_span (default 16) are scored causally at block exit using:
         * key novelty:       1 - cos(k_j, running_mean(k_{<j}))   [O(D) state]
         * local window reuse: realized attention received from queries in [j+4, j+W_obs)
         * value norm:        log(||v_j||_2)
         * semantic residual: router_sem_scale * zscore(router_proj(x_j)) [or tanh for legacy v1]
         * hidden novelty:    router_hnov_scale * zscore(1 - cos(x_j, running_mean(x_{<j})))
       with W_obs = W - B_span so every token in block b completes its observation window
       strictly BEFORE the first token of block b exits the W-token local ring.
     - Promoted blocks enter PagedLayerKV and are read by Triton packed/paged kernels.

  2. Complementary Dropped Set D(t) = {S <= j <= t-W : ~keep[block(j)]}:
     - Evicted tokens fold into a W-delayed shared-state Gated DeltaNet (H_kv states)
       with signed V (no SiLU), low-rank q/k/v adapters, and learnable per-channel scale
       initialized to sqrt(head_dim).
     - Merged with (O_E, log Z_E) via decayed partition-ratio gating:
         d_eff(t) = exp(g_{t-W}) * d_eff(t-1) + 1[t-W in D]
         w_E(t)   = sigmoid(ms * (log Z_E(t) - log1p(d_eff(t)) - s_gdn(x_t)))  (d_eff > 1e-6)
         w_E(t)   = 1.0                                                         (otherwise)

All base HF Transformer weights (embed, norms, Q/K/V/O, MLPs, lm_head) can remain 100%
frozen, yielding a tiny (~1-2% parameter) elastic side-adapter that matches the
untouched teacher to floating-point rounding under `force_routing="all_kv"`.
"""
from __future__ import annotations

import math
import operator
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from ark_gdn.cache import PagedLayerKV
from ark_gdn.gdn_branch import (
    gdn_decode_step,
    gdn_prefill,
    integral_gdn_decode_step,
    integral_gdn_prefill,
)
from ark_gdn.layer import RMSNorm, RotaryEmbedding, SwiGLUMLP, apply_rope
from ark_gdn.packed_attn import pack_retained_kv, packed_causal_attention

RoutingPolicy = Literal["threshold", "topk"]
BlockExitForceRouting = Literal["learned", "all_kv", "window_only", "no_gdn"]


def _safe_linear(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Apply `nn.Linear`, casting `x` only when mixed precision runs outside autocast."""
    if not torch.is_autocast_enabled() and x.dtype != layer.weight.dtype:
        return layer(x.to(layer.weight.dtype))
    return layer(x)


def _decayed_evicted_count(
    g_sh: torch.Tensor,
    drop_sh: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact overflow-free chunked recurrence: d_eff[t] = exp(g_sh[t]) * d_eff[t-1] + drop_sh[t].

    Args:
        g_sh:    [B, T, H] float32 log-decay (<= 0; 0 where no token exits)
        drop_sh: [B, T, H] float32 drop indicator (1.0 where evicted token enters GDN, else 0.0)

    Returns:
        d_eff_bh:    [B, H, T] float32
        final_d_eff: [B, H] float32
    """
    B, T, H = g_sh.shape
    device = g_sh.device
    if T == 0:
        z = torch.zeros((B, H), device=device, dtype=torch.float32)
        return torch.zeros((B, H, 0), device=device, dtype=torch.float32), z

    g_bh = g_sh.transpose(1, 2).float()
    u_bh = drop_sh.transpose(1, 2).float()
    C = min(chunk_size, T)
    pad = (C - (T % C)) % C
    if pad > 0:
        g_bh = F.pad(g_bh, (0, pad))
        u_bh = F.pad(u_bh, (0, pad))
    n_chunks = g_bh.shape[-1] // C

    g_blk = g_bh.view(B, H, n_chunks, C)
    u_blk = u_bh.view(B, H, n_chunks, C)
    cs = g_blk.cumsum(dim=-1)  # [B, H, n_chunks, C] (<= 0)
    raw_diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    tril = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool))
    # Mask upper triangle BEFORE exp() so backward never sees 0 * inf = NaN!
    diff_safe = torch.where(tril, raw_diff.clamp(-80.0, 0.0), torch.zeros_like(raw_diff))
    M = torch.where(tril, torch.exp(diff_safe), torch.zeros_like(diff_safe))
    local_d = torch.einsum("bhcij,bhcj->bhci", M, u_blk)  # [B, H, n_chunks, C]
    chunk_decay = torch.exp(cs[:, :, :, -1].clamp(min=-80.0))  # [B, H, n_chunks]

    carry = torch.zeros((B, H), device=device, dtype=torch.float32)
    carries: list[torch.Tensor] = []
    for c in range(n_chunks):
        carries.append(carry)
        carry = carry * chunk_decay[:, :, c] + local_d[:, :, c, -1]
    carry_t = torch.stack(carries, dim=2)  # [B, H, n_chunks]
    d_eff = (local_d + carry_t.unsqueeze(-1) * torch.exp(cs.clamp(min=-80.0))).reshape(B, H, -1)[:, :, :T]
    return d_eff, d_eff[:, :, -1].contiguous()


def _merge_two_softmax(
    o_a: torch.Tensor,
    lse_a: torch.Tensor,
    o_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact log-sum-exp merge of two disjoint softmax branches returning (o_merged, lse_merged)."""
    m = torch.maximum(lse_a, lse_b)
    has = torch.isfinite(m)
    m_safe = torch.where(has, m, torch.zeros_like(m))
    wa = torch.where(torch.isfinite(lse_a), torch.exp(lse_a - m_safe), torch.zeros_like(m_safe))
    wb = torch.where(torch.isfinite(lse_b), torch.exp(lse_b - m_safe), torch.zeros_like(m_safe))
    zt = (wa + wb).clamp_min(1e-30)
    o_ab = torch.where(
        has.unsqueeze(-1),
        (wa.unsqueeze(-1) * o_a.float() + wb.unsqueeze(-1) * o_b.float()) / zt.unsqueeze(-1),
        torch.zeros_like(o_a.float()),
    )
    lse_ab = torch.where(has, m_safe + torch.log(zt), torch.full_like(m_safe, -math.inf))
    return o_ab.to(o_a.dtype), lse_ab


def _running_zscore_causal(sig: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Strictly causal running z-score over the last dimension of `[B, H, N]`.

    Returns `(z, sum_all, sq_sum_all, count)` so decode can continue from exact moments.
    """
    B, H, N = sig.shape
    if N == 0:
        z0 = sig.new_zeros((B, H))
        return sig.clone(), z0, z0.clone(), 0
    s_f = sig.float()
    cnt = torch.arange(1, N + 1, device=sig.device, dtype=torch.float32).view(1, 1, N)
    csum = s_f.cumsum(dim=-1)
    csq = (s_f * s_f).cumsum(dim=-1)
    mean = csum / cnt
    std = (csq / cnt - mean * mean).clamp_min(1e-4).sqrt()
    z = ((s_f - mean) / std).clamp(-4.0, 4.0)
    return z, csum[:, :, -1].contiguous(), csq[:, :, -1].contiguous(), N


def _running_zscore_causal_lag1_prior(
    sig: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
    prior_count: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Strictly causal lag-1 Bayesian-prior z-score over the last dimension of `[B, H, N]`.

    For each position `i`, computes moments from `prior_count` pseudo-observations with
    `(prior_mean, prior_std)` plus all strictly preceding observations `0..i-1`. Eliminates
    both the cold-start `z <= sqrt(n-1)` cap on early blocks and multi-block needle
    self-suppression while converging to exact domain-adaptive running moments as `i >> prior_count`.
    """
    B, H, N = sig.shape
    if N == 0:
        z0 = sig.new_zeros((B, H), dtype=torch.float32)
        return sig.new_empty((B, H, 0), dtype=torch.float32), z0, z0.clone(), 0
    s_f = sig.float()
    mu0 = prior_mean.float().view(1, H, 1)
    sd0 = prior_std.float().clamp_min(1e-2).view(1, H, 1)
    n0 = float(prior_count)
    p_sum = n0 * mu0
    p_sq = n0 * (sd0 * sd0 + mu0 * mu0)

    csum = s_f.cumsum(dim=-1)
    csq = (s_f * s_f).cumsum(dim=-1)
    sum_prev = F.pad(csum[:, :, :-1], (1, 0), value=0.0)
    sq_prev = F.pad(csq[:, :, :-1], (1, 0), value=0.0)
    cnt_eff = n0 + torch.arange(0, N, device=sig.device, dtype=torch.float32).view(1, 1, N)

    mean_eff = (p_sum + sum_prev) / cnt_eff
    std_eff = ((p_sq + sq_prev) / cnt_eff - mean_eff * mean_eff).clamp_min(1e-4).sqrt()
    z = ((s_f - mean_eff) / std_eff).clamp(-4.0, 4.0)
    return z, csum[:, :, -1].contiguous(), csq[:, :, -1].contiguous(), N


def _step_running_zscore_lag1_prior(
    val: torch.Tensor,
    run_sum: torch.Tensor,
    run_sq: torch.Tensor,
    run_cnt: int,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
    prior_count: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Single-step lag-1 Bayesian-prior update matching `_running_zscore_causal_lag1_prior`."""
    vf = val.float()
    H = vf.shape[1]
    mu0 = prior_mean.float().view(1, H)
    sd0 = prior_std.float().clamp_min(1e-2).view(1, H)
    n0 = float(prior_count)
    p_sum = n0 * mu0
    p_sq = n0 * (sd0 * sd0 + mu0 * mu0)

    cnt_eff = n0 + float(run_cnt)
    mean_eff = (p_sum + run_sum) / cnt_eff
    std_eff = ((p_sq + run_sq) / cnt_eff - mean_eff * mean_eff).clamp_min(1e-4).sqrt()
    z = ((vf - mean_eff) / std_eff).clamp(-4.0, 4.0)
    return z, run_sum + vf, run_sq + vf * vf, run_cnt + 1


def _step_running_zscore(
    val: torch.Tensor,
    run_sum: torch.Tensor,
    run_sq: torch.Tensor,
    run_cnt: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Single-step causal update matching `_running_zscore_causal` up to floating-point accumulation."""
    vf = val.float()
    new_cnt = run_cnt + 1
    new_sum = run_sum + vf
    new_sq = run_sq + vf * vf
    mean = new_sum / new_cnt
    std = (new_sq / new_cnt - mean * mean).clamp_min(1e-4).sqrt()
    z = ((vf - mean) / std).clamp(-4.0, 4.0)
    return z, new_sum, new_sq, new_cnt


def _sliding_window_attention_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sliding_window: int,
    scale: float,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Exact causal sliding-window attention (dist < sliding_window) via fused SDPA in O(T * sw)."""
    B, H_q, T, D = q.shape
    G = H_q // k.shape[1]
    k_rep = k.repeat_interleave(G, dim=1)
    v_rep = v.repeat_interleave(G, dim=1)
    if T <= sliding_window:
        return F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True, scale=scale)
    device = q.device
    outs: list[torch.Tensor] = []
    for q0 in range(0, T, chunk_size):
        q1 = min(q0 + chunk_size, T)
        k_lo = max(0, q0 - sliding_window + 1)
        q_pos = torch.arange(q0, q1, device=device)
        k_pos = torch.arange(k_lo, q1, device=device)
        dist = q_pos.unsqueeze(1) - k_pos.unsqueeze(0)
        valid = (dist >= 0) & (dist < sliding_window)
        outs.append(
            F.scaled_dot_product_attention(
                q[:, :, q0:q1, :],
                k_rep[:, :, k_lo:q1, :],
                v_rep[:, :, k_lo:q1, :],
                attn_mask=valid,
                scale=scale,
            )
        )
    return torch.cat(outs, dim=2)


def _base_local_sink_attention_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sink_tokens: int,
    local_window: int,
    win_min_d: int,
    win_obs_w: int,
    scale: float | None = None,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """O(T * (S + W)) exact softmax attention over Sinks U Local(W) + causal win_mid accumulation.

    Args:
        q: [B, H_q, T, D]
        k: [B, H_kv, T, D]
        v: [B, H_kv, T, D]

    Returns:
        o_base:   [B, H_q, T, D]
        lse_base: [B, H_q, T] float32
        win_mid:  [B, H_kv, T] float32 sum of attention key j received from queries t in [j+win_min_d, j+win_obs_w)
    """
    B, H_q, T, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    attn_scale = (D ** -0.5) if scale is None else float(scale)
    device = q.device
    S = min(sink_tokens, T)

    o_out = torch.empty_like(q)
    lse_out = torch.empty((B, H_q, T), device=device, dtype=torch.float32)
    win_mid = torch.zeros((B, H_kv, T), device=device, dtype=torch.float32)

    k_sink = k[:, :, :S, :].repeat_interleave(G, dim=1).float() if S > 0 else None
    v_sink = v[:, :, :S, :].repeat_interleave(G, dim=1).float() if S > 0 else None
    sink_pos = torch.arange(S, device=device) if S > 0 else None

    for q0 in range(0, T, chunk_size):
        q1 = min(q0 + chunk_size, T)
        q_pos = torch.arange(q0, q1, device=device)  # [C]
        q_c = q[:, :, q0:q1, :].float()              # [B, H_q, C, D]

        # Non-sink local keys needed for any query in [q0, q1): [k_lo, q1)
        k_lo = max(S, q0 - local_window + 1)
        has_loc = q1 > k_lo
        if has_loc:
            k_loc = k[:, :, k_lo:q1, :].repeat_interleave(G, dim=1).float()
            v_loc = v[:, :, k_lo:q1, :].repeat_interleave(G, dim=1).float()
            loc_pos = torch.arange(k_lo, q1, device=device)  # [M]

        if S > 0 and has_loc:
            k_cat = torch.cat([k_sink, k_loc], dim=2)  # [B, H_q, S+M, D]
            v_cat = torch.cat([v_sink, v_loc], dim=2)
            key_pos = torch.cat([sink_pos, loc_pos], dim=0)  # [S+M]
        elif S > 0:
            k_cat, v_cat, key_pos = k_sink, v_sink, sink_pos
        else:
            k_cat, v_cat, key_pos = k_loc, v_loc, loc_pos

        dist = q_pos.unsqueeze(1) - key_pos.unsqueeze(0)  # [C, K_c]
        is_sink_key = key_pos.unsqueeze(0) < S
        valid = (dist >= 0) & (is_sink_key | (dist < local_window))

        scores = torch.matmul(q_c, k_cat.transpose(-2, -1)) * attn_scale
        scores = scores.masked_fill(~valid.unsqueeze(0).unsqueeze(0), -math.inf)
        lse_c = torch.logsumexp(scores, dim=-1)  # [B, H_q, C]
        p_c = torch.softmax(scores, dim=-1)      # [B, H_q, C, K_c]
        o_c = torch.matmul(p_c, v_cat)

        o_out[:, :, q0:q1, :] = o_c.to(q.dtype)
        lse_out[:, :, q0:q1] = lse_c

        # Accumulate win_mid ONLY on non-sink local keys with win_min_d <= q_pos - key_pos < win_obs_w
        if has_loc:
            p_loc = p_c[:, :, :, S:] if S > 0 else p_c  # [B, H_q, C, M]
            p_loc_kv = p_loc.view(B, H_kv, G, q1 - q0, q1 - k_lo).mean(dim=2)  # [B, H_kv, C, M]
            dist_loc = q_pos.unsqueeze(1) - loc_pos.unsqueeze(0)  # [C, M]
            obs_band = (dist_loc >= win_min_d) & (dist_loc < win_obs_w)
            contrib = (p_loc_kv * obs_band.unsqueeze(0).unsqueeze(0).float()).sum(dim=2)  # [B, H_kv, M]
            win_mid[:, :, k_lo:q1] += contrib

    return o_out, lse_out, win_mid


@dataclass
class BlockExitConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    max_position_embeddings: int = 32_768
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    qkv_bias: bool = False
    qk_norm: bool = True
    embed_scale: float = 1.0
    attn_scale: float | None = None
    mlp_activation: str = "silu"
    use_post_norms: bool = False
    rope_linear_factor: float = 1.0
    rope_local_theta: float | None = None
    layer_sliding_windows: list[int | None] | None = None

    # Block-Exit Ark-GDN side-adapter hyperparameters
    sink_tokens: int = 4
    local_window: int = 64
    block_span: int = 16
    target_global_kv_budget: float = 0.10
    default_router_threshold: float = 1.25  # z-score threshold for ~10% streaming retention
    router_sem_mode: str = "zscore"  # "zscore" (domain-invariant causal z-score) or "tanh" (legacy v1)
    router_sem_scale: float = 0.6  # weight of semantic router_proj(x) feature
    router_hnov_scale: float = 0.5  # weight of layer-wise causal hidden-state novelty z-score (0.0 disables)
    gdn_q_lora_rank: int = 64
    gdn_k_lora_rank: int = 64
    gdn_v_lora_rank: int = 32
    kv_block_size: int = 32
    rotary_dim: int | None = None
    attn_output_gate: bool = False
    layer_types: list[str] | None = None  # e.g. ["linear_attention", ..., "full_attention"]
    hc_count: int = 1  # > 1 for multi-stream Hyper-Connections (e.g. Qwen4Exp hc_count=4)
    keep_reader_layers: tuple[int, ...] = ()  # Uncompressed full-softmax Reader layers (`arXiv:2611.32063`)
    use_integral_state: bool = False  # Opt-in Integral DeltaNet slow EMA state `X_t` (`arXiv:2611.32063`)
    integral_layers: tuple[int, ...] = ()  # Subset of adapted layers using integral state (empty => all adapted)
    # Ark-GDN V5 upgrades (default to exact V4 behavior when omitted for 100% backward compatibility)
    router_mlp_rank: int = 0  # Residual 2-layer SiLU bottleneck MLP rank in router (`arXiv:2603.22325`); 0 disables
    router_prior_count: float = 0.0  # Lag-1 Bayesian-prior virtual block count (e.g. 16.0); 0.0 uses V4 inclusive z-score
    router_block_carry: float = 0.0  # Causal 2-token block-boundary straddle bridge weight (e.g. 0.25); 0.0 disables
    allow_neg_eigval: bool = False  # Householder reflection GDN (`beta in (0, 2)`) for state/variable tracking

    def __post_init__(self) -> None:
        if self.hc_count < 1:
            raise ValueError(f"hc_count must be >= 1, got {self.hc_count}")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.block_span < 1:
            raise ValueError("block_span must be >= 1")
        if self.local_window <= self.block_span:
            raise ValueError(
                f"local_window ({self.local_window}) must exceed block_span ({self.block_span}) "
                f"so blocks finish local observation strictly before eviction"
            )
        if self.layer_sliding_windows is not None and len(self.layer_sliding_windows) != self.num_hidden_layers:
            raise ValueError(
                f"layer_sliding_windows length ({len(self.layer_sliding_windows)}) must match num_hidden_layers ({self.num_hidden_layers})"
            )
        if self.rotary_dim is not None:
            if self.rotary_dim <= 0 or self.rotary_dim > self.head_dim or (self.rotary_dim % 2 != 0):
                raise ValueError(
                    f"rotary_dim ({self.rotary_dim}) must be an even integer in (0, head_dim={self.head_dim}]"
                )
        if self.layer_types is not None:
            if len(self.layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(self.layer_types)}) must match num_hidden_layers ({self.num_hidden_layers})"
                )
            valid_types = {"full_attention", "sliding_attention", "linear_attention"}
            bad = [lt for lt in self.layer_types if lt not in valid_types]
            if bad:
                raise ValueError(f"Unsupported layer_types entries: {sorted(set(bad))}")
            if "full_attention" not in self.layer_types:
                raise ValueError("layer_types must include at least one 'full_attention' layer")
        if self.router_sem_mode not in ("zscore", "tanh"):
            raise ValueError(f"router_sem_mode must be 'zscore' or 'tanh', got {self.router_sem_mode!r}")
        if self.router_sem_scale <= 0.0:
            raise ValueError(f"router_sem_scale must be > 0, got {self.router_sem_scale}")
        if self.router_hnov_scale < 0.0:
            raise ValueError(f"router_hnov_scale must be >= 0, got {self.router_hnov_scale}")
        if isinstance(self.router_mlp_rank, bool) or not isinstance(self.router_mlp_rank, int) or self.router_mlp_rank < 0:
            raise ValueError(f"router_mlp_rank must be a non-negative int, got {self.router_mlp_rank!r}")
        def _validate_nonneg_f32(val: object, field_name: str) -> None:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or float(val) < 0.0:
                raise ValueError(f"{field_name} must be finite and >= 0, got {val!r}")
            f = float(val)
            try:
                f32 = struct.unpack("<f", struct.pack("<f", f))[0]
            except OverflowError as exc:
                raise ValueError(f"{field_name} ({val!r}) overflows float32") from exc
            if not math.isfinite(f32) or (f > 0.0 and f32 == 0.0):
                raise ValueError(f"{field_name} ({val!r}) overflows or underflows float32")

        _validate_nonneg_f32(self.router_prior_count, "router_prior_count")
        _validate_nonneg_f32(self.router_block_carry, "router_block_carry")
        if not isinstance(self.allow_neg_eigval, bool):
            raise ValueError(f"allow_neg_eigval must be a bool, got {self.allow_neg_eigval!r}")

        def _normalize_layer_indices(raw: object, field_name: str) -> tuple[int, ...]:
            if isinstance(raw, (str, bytes)) or not hasattr(raw, "__iter__"):
                raise ValueError(f"{field_name} must be an iterable of integer layer indices, got {raw!r}")
            vals: list[int] = []
            for item in raw:  # type: ignore[union-attr]
                if isinstance(item, bool) or not isinstance(item, int):
                    raise ValueError(f"{field_name} entries must be integers, got {item!r}")
                if item < 0 or item >= self.num_hidden_layers:
                    raise ValueError(
                        f"{field_name} index {item} out of range [0, {self.num_hidden_layers})"
                    )
                vals.append(item)
            return tuple(sorted(set(vals)))

        self.keep_reader_layers = _normalize_layer_indices(self.keep_reader_layers, "keep_reader_layers")
        self.integral_layers = _normalize_layer_indices(self.integral_layers, "integral_layers")
        if not isinstance(self.use_integral_state, bool):
            raise ValueError(f"use_integral_state must be a bool, got {self.use_integral_state!r}")
        if self.layer_types is not None:
            for idx, lt in enumerate(self.layer_types):
                sw = self.layer_sliding_windows[idx] if self.layer_sliding_windows is not None else None
                if lt == "sliding_attention" and sw is None:
                    raise ValueError(
                        f"layer_types[{idx}]='sliding_attention' requires a non-None layer_sliding_windows[{idx}]"
                    )
                if lt != "sliding_attention" and sw is not None:
                    raise ValueError(
                        f"layer_sliding_windows[{idx}]={sw} is only valid when layer_types[{idx}]='sliding_attention', got {lt!r}"
                    )

        for idx in self.keep_reader_layers:
            if self.layer_types is not None and self.layer_types[idx] != "full_attention":
                raise ValueError(
                    f"keep_reader_layers[{idx}] must target a full_attention layer, got {self.layer_types[idx]!r}"
                )
            if self.layer_sliding_windows is not None and self.layer_sliding_windows[idx] is not None:
                raise ValueError(
                    f"keep_reader_layers[{idx}] cannot target a sliding_window layer"
                )

        if not self.use_integral_state and self.integral_layers:
            raise ValueError("integral_layers must be empty when use_integral_state=False")
        reader_set = set(self.keep_reader_layers)
        n_adapted = 0
        for idx in range(self.num_hidden_layers):
            if idx in reader_set:
                continue
            if self.layer_types is not None and self.layer_types[idx] != "full_attention":
                continue
            if self.layer_sliding_windows is not None and self.layer_sliding_windows[idx] is not None:
                continue
            n_adapted += 1
        if n_adapted == 0:
            raise ValueError(
                "keep_reader_layers leaves zero adapted full_attention layers; "
                "use force_routing='all_kv' instead of keeping every full-attention layer"
            )
        for idx in self.integral_layers:
            if idx in reader_set:
                raise ValueError(f"integral_layers[{idx}] overlaps keep_reader_layers")
            if self.layer_types is not None and self.layer_types[idx] != "full_attention":
                raise ValueError(
                    f"integral_layers[{idx}] must target an adapted full_attention layer, got {self.layer_types[idx]!r}"
                )
            if self.layer_sliding_windows is not None and self.layer_sliding_windows[idx] is not None:
                raise ValueError(f"integral_layers[{idx}] cannot target a sliding_window layer")

    def layer_uses_integral_state(self, layer_idx: int) -> bool:
        if not self.use_integral_state:
            return False
        if layer_idx in self.keep_reader_layers:
            return False
        if self.layer_types is not None and self.layer_types[layer_idx] != "full_attention":
            return False
        if self.layer_sliding_windows is not None and self.layer_sliding_windows[layer_idx] is not None:
            return False
        return (not self.integral_layers) or (layer_idx in self.integral_layers)

    @property
    def effective_rotary_dim(self) -> int:
        return self.head_dim if self.rotary_dim is None else self.rotary_dim

    @property
    def num_kv_groups(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def win_obs_window(self) -> int:
        return self.local_window - self.block_span

    @property
    def win_min_d(self) -> int:
        return min(4, max(1, self.win_obs_window - 1))

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["keep_reader_layers"] = list(self.keep_reader_layers)
        d["integral_layers"] = list(self.integral_layers)
        return d


class BlockExitLayerCache:
    """Exact streaming cache for one BlockExitArkGDNLayer with prefill == decode parity."""

    def __init__(
        self,
        batch_size: int,
        config: BlockExitConfig,
        *,
        dtype: torch.dtype,
        device: torch.device,
        initial_blocks: int = 8,
        sliding_window: int | None = None,
        is_native_recurrent: bool = False,
        is_kept_reader: bool = False,
        is_native_indexed_reader: bool = False,
        use_integral_state: bool = False,
    ) -> None:
        B = batch_size
        H_kv = config.num_kv_heads
        D = config.head_dim
        S = config.sink_tokens
        W = config.local_window

        self.batch_size = B
        self.config = config
        self.dtype = dtype
        self.device = device
        self.sliding_window = sliding_window
        self.is_native_recurrent = bool(is_native_recurrent)
        self.is_kept_reader = bool(is_kept_reader)
        self.is_native_indexed_reader = bool(is_kept_reader and is_native_indexed_reader)
        self.use_integral_state = bool(use_integral_state)
        self.integral_state: torch.Tensor | None = None

        if self.is_native_recurrent:
            self.sliding_window = None
            self.global_kv = None
            self.gdn_state = None
            return

        if sliding_window is not None:
            # Frozen exact sliding-window layer (e.g. Gemma 3 local layers): O(1) ring buffer only
            self.ring_k_exp = torch.zeros((B, H_kv, sliding_window, D), device=device, dtype=dtype)
            self.ring_v = torch.zeros((B, H_kv, sliding_window, D), device=device, dtype=dtype)
            self.ring_count = 0
            self.global_kv = None
            self.gdn_state = None
            return

        if self.is_kept_reader:
            if self.is_native_indexed_reader:
                # Uncompressed QSA-indexed Reader layer: KV and compressed indexer states live in `hf_cache`.
                self.global_kv = None
                self.gdn_state = None
                return
            # Uncompressed full-softmax Reader layer (`arXiv:2611.32063`): paged full KV only, no GDN/router state
            self.global_kv = PagedLayerKV(
                B, H_kv, D, block_size=config.kv_block_size, dtype=dtype, device=device, initial_blocks=initial_blocks
            )
            self.gdn_state = None
            return

        # 1. Sink KV slots: [B, H_kv, S, D]
        self.sink_k = torch.zeros((B, H_kv, S, D), device=device, dtype=dtype)
        self.sink_v = torch.zeros((B, H_kv, S, D), device=device, dtype=dtype)
        self.sink_len = 0

        # 2. Local W-token ring buffer (non-sink tokens j >= S)
        self.ring_k_exp = torch.zeros((B, H_kv, W, D), device=device, dtype=dtype)
        self.ring_v = torch.zeros((B, H_kv, W, D), device=device, dtype=dtype)
        self.ring_k_r = torch.zeros((B, H_kv, W, D), device=device, dtype=dtype)
        self.ring_v_r = torch.zeros((B, H_kv, W, D), device=device, dtype=dtype)
        self.ring_g = torch.zeros((B, H_kv, W), device=device, dtype=torch.float32)
        self.ring_beta = torch.zeros((B, H_kv, W), device=device, dtype=dtype)
        self.ring_pos = torch.full((W,), -1, device=device, dtype=torch.int64)
        self.ring_win_mid = torch.zeros((B, H_kv, W), device=device, dtype=torch.float32)
        # Pre-eviction partial token score: router_sem_scale*tanh(router_proj(h)) + w0*z(k_nov) + w2*z(v_norm)
        self.ring_partial_score = torch.zeros((B, H_kv, W), device=device, dtype=torch.float32)
        self.ring_count = 0  # number of active entries in ring (<= W)

        # 3. Dynamically paged global KV pool (promoted blocks only!)
        self.global_kv = PagedLayerKV(
            B, H_kv, D, block_size=config.kv_block_size, dtype=dtype, device=device, initial_blocks=initial_blocks
        )

        # 4. Shared-state GDN matrix [B, H_kv, D, D] + optional Integral EMA state + decayed count d_eff
        self.gdn_state = torch.zeros((B, H_kv, D, D), device=device, dtype=torch.float32)
        if self.use_integral_state:
            self.integral_state = torch.zeros((B, H_kv, D, D), device=device, dtype=torch.float32)
        self.d_eff = torch.zeros((B, H_kv), device=device, dtype=torch.float32)

        # 5. O(D) streaming causal router statistics (over non-sink tokens j >= S)
        self.k_sum = torch.zeros((B, H_kv, D), device=device, dtype=torch.float32)
        self.knov_sum = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        self.knov_sq = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        self.vnorm_sum = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        self.vnorm_sq = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        self.rp_sum = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        self.rp_sq = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        self.h_sum = (
            torch.zeros((B, config.hidden_size), device=device, dtype=torch.float32)
            if config.router_hnov_scale > 0.0
            else None
        )
        self.hnov_sum = torch.zeros((B, 1), device=device, dtype=torch.float32) if config.router_hnov_scale > 0.0 else None
        self.hnov_sq = torch.zeros((B, 1), device=device, dtype=torch.float32) if config.router_hnov_scale > 0.0 else None
        self.write_non_sink_cnt = 0

        self.wmid_sum = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        self.wmid_sq = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        self.wmid_cnt = 0

        # Causal running moments for block scores so streaming threshold is invariant to domain & length
        self.blk_sum = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        self.blk_sq = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        self.blk_cnt = 0

        # Current block decision carried across its B_span eviction steps + prior block's boundary tail score
        self.pending_keep_block = torch.zeros((B, H_kv), device=device, dtype=torch.bool)
        self.prev_blk_tail = torch.zeros((B, H_kv), device=device, dtype=torch.float32)

    def allocated_bytes(self) -> int:
        if self.is_native_recurrent:
            return 0
        elem = torch.tensor([], dtype=self.dtype).element_size()
        B, H_kv, D = self.batch_size, self.config.num_kv_heads, self.config.head_dim
        if self.sliding_window is not None:
            return 2 * B * H_kv * self.sliding_window * D * elem
        if self.is_kept_reader:
            if self.is_native_indexed_reader:
                return 0
            assert self.global_kv is not None
            return self.global_kv.allocated_bytes()
        S, W = self.config.sink_tokens, self.config.local_window
        sink_bytes = 2 * B * H_kv * S * D * elem
        ring_bytes = (4 * B * H_kv * W * D * elem) + (B * H_kv * W * (4 + elem + 4 + 4))
        assert self.gdn_state is not None and self.global_kv is not None
        gdn_bytes = self.gdn_state.numel() * self.gdn_state.element_size()
        if self.integral_state is not None:
            gdn_bytes += self.integral_state.numel() * self.integral_state.element_size()
        stats_bytes = self.k_sum.numel() * 4 + (12 if self.config.router_block_carry > 0.0 else 11) * B * H_kv * 4
        if self.h_sum is not None:
            stats_bytes += self.h_sum.numel() * 4 + 2 * B * 4
        return sink_bytes + ring_bytes + self.global_kv.allocated_bytes() + gdn_bytes + stats_bytes


def _hf_cache_bytes(hf_cache: object | None) -> tuple[int, int]:
    """Return `(native_recurrent_bytes, native_indexed_kv_bytes)` for an HF `DynamicCache`."""
    if hf_cache is None:
        return 0, 0
    rec_total = 0
    idx_total = 0
    seen: set[int] = set()

    def _add(val: object) -> int:
        n = 0
        if isinstance(val, torch.Tensor):
            if id(val) not in seen:
                seen.add(id(val))
                n += val.numel() * val.element_size()
        elif isinstance(val, dict):
            for t in val.values():
                if isinstance(t, torch.Tensor) and id(t) not in seen:
                    seen.add(id(t))
                    n += t.numel() * t.element_size()
        elif isinstance(val, (list, tuple)):
            for t in val:
                if isinstance(t, torch.Tensor) and id(t) not in seen:
                    seen.add(id(t))
                    n += t.numel() * t.element_size()
        return n

    for layer in getattr(hf_cache, "layers", ()):
        for attr in ("conv_states", "recurrent_states", "conv_state", "recurrent_state"):
            rec_total += _add(getattr(layer, attr, None))
        for attr in (
            "keys",
            "values",
            "compressed_states",
            "compression_tails",
            "compressed_state",
            "compression_tail",
        ):
            idx_total += _add(getattr(layer, attr, None))
    return rec_total, idx_total


class BlockExitArkCache:
    """Multi-layer streaming cache for BlockExitArkGDNForCausalLM."""

    def __init__(
        self,
        config: BlockExitConfig,
        batch_size: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        initial_blocks: int = 8,
        hf_text_config: object | None = None,
        native_indexed_reader_layers: Iterable[int] | None = None,
    ) -> None:
        self.config = config
        self.batch_size = batch_size
        self.dtype = dtype
        self.device = torch.device(device)
        self.seq_len = 0
        sws = config.layer_sliding_windows
        ltypes = config.layer_types
        has_native_rec = ltypes is not None and any(lt == "linear_attention" for lt in ltypes)
        has_ple = bool(getattr(hf_text_config, "ple_layer_ids", None)) if hf_text_config is not None else False
        raw_hf_ltypes = getattr(hf_text_config, "layer_types", None) if hf_text_config is not None else None
        has_indexed = raw_hf_ltypes is not None and any(lt == "indexed_attention" for lt in raw_hf_ltypes)
        if native_indexed_reader_layers is None:
            indexed_reader_set = (
                {
                    i
                    for i in config.keep_reader_layers
                    if raw_hf_ltypes is not None and i < len(raw_hf_ltypes) and raw_hf_ltypes[i] == "indexed_attention"
                }
            )
        else:
            if isinstance(native_indexed_reader_layers, (str, bytes)):
                raise ValueError(
                    f"native_indexed_reader_layers must be an iterable of integer layer indices, got {native_indexed_reader_layers!r}"
                )
            indexed_reader_set = set()
            for item in native_indexed_reader_layers:
                if isinstance(item, bool) or (isinstance(item, torch.Tensor) and item.dtype == torch.bool):
                    raise ValueError(f"native_indexed_reader_layers entries must be ints, got {item!r}")
                try:
                    idx_int = operator.index(item)
                except TypeError as exc:
                    raise ValueError(
                        f"native_indexed_reader_layers entries must be ints, got {item!r}"
                    ) from exc
                indexed_reader_set.add(idx_int)
            bad_idx = sorted(i for i in indexed_reader_set if i not in config.keep_reader_layers)
            if bad_idx:
                raise ValueError(
                    f"native_indexed_reader_layers {bad_idx} must be a subset of keep_reader_layers {config.keep_reader_layers}"
                )
            non_indexed = sorted(
                i
                for i in indexed_reader_set
                if raw_hf_ltypes is None or i >= len(raw_hf_ltypes) or raw_hf_ltypes[i] != "indexed_attention"
            )
            if non_indexed:
                raise ValueError(
                    f"native_indexed_reader_layers {non_indexed} must target 'indexed_attention' layers in hf_text_config"
                )
        if has_native_rec or has_ple or has_indexed or indexed_reader_set:
            if hf_text_config is None:
                raise ValueError(
                    "BlockExitArkCache requires `hf_text_config` for models with native linear_attention, indexed_attention, or PLE layers"
                )
            from transformers.cache_utils import DynamicCache

            self.hf_cache: object | None = DynamicCache(config=hf_text_config)
        else:
            self.hf_cache = None

        self.layers = [
            BlockExitLayerCache(
                batch_size,
                config,
                dtype=dtype,
                device=self.device,
                initial_blocks=initial_blocks,
                sliding_window=(sws[i] if sws is not None else None),
                is_native_recurrent=(ltypes is not None and ltypes[i] == "linear_attention"),
                is_kept_reader=(i in config.keep_reader_layers),
                is_native_indexed_reader=(i in indexed_reader_set),
                use_integral_state=config.layer_uses_integral_state(i),
            )
            for i in range(config.num_hidden_layers)
        ]

    def memory_stats(self) -> dict[str, float]:
        native_rec_b, native_idx_b = _hf_cache_bytes(self.hf_cache)
        total_b = sum(lc.allocated_bytes() for lc in self.layers) + native_rec_b + native_idx_b
        global_kv_b = sum(lc.global_kv.allocated_bytes() for lc in self.layers if lc.global_kv is not None)
        gdn_b = sum(
            (lc.gdn_state.numel() * lc.gdn_state.element_size() if lc.gdn_state is not None else 0)
            + (lc.integral_state.numel() * lc.integral_state.element_size() if lc.integral_state is not None else 0)
            for lc in self.layers
        )
        elem = torch.tensor([], dtype=self.dtype).element_size()
        seq_t = max(self.seq_len, 1)
        # Fair dense baseline: sliding layers cap at min(T, sw); global layers hold all T tokens;
        # native linear_attention layers hold the same O(1) recurrent state in both baselines.
        dense_toks_sum = sum(
            0
            if lc.is_native_recurrent
            else (min(seq_t, lc.sliding_window) if lc.sliding_window is not None else seq_t)
            for lc in self.layers
        )
        dense_b = (
            dense_toks_sum * 2 * self.batch_size * self.config.num_kv_heads * self.config.head_dim * elem
            + native_rec_b
        )
        adapted_layers = [lc for lc in self.layers if lc.global_kv is not None and not lc.is_kept_reader]
        total_global_toks = sum(int(lc.global_kv.kv_lens.sum().item()) for lc in adapted_layers)
        total_evicted_slots = (
            max(len(adapted_layers), 1)
            * self.batch_size
            * self.config.num_kv_heads
            * max(self.seq_len - self.config.sink_tokens - self.config.local_window, 1)
        )
        return {
            "seq_len": float(self.seq_len),
            "total_allocated_mib": total_b / (1024.0 ** 2),
            "global_paged_kv_mib": global_kv_b / (1024.0 ** 2),
            "gdn_state_mib": gdn_b / (1024.0 ** 2),
            "native_recurrent_state_mib": native_rec_b / (1024.0 ** 2),
            "dense_kv_mib": dense_b / (1024.0 ** 2),
            "vram_savings_x": dense_b / max(total_b, 1),
            "global_retained_fraction": total_global_toks / max(total_evicted_slots, 1),
        }


class BlockExitArkGDNLayer(nn.Module):
    """Frozen pretrained RoPE attention backbone + lightweight Block-Exit Ark-GDN side-adapter."""

    def __init__(self, config: BlockExitConfig, layer_idx: int, *, defer_backbone: bool = False) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.attn_scale = (self.head_dim ** -0.5) if config.attn_scale is None else float(config.attn_scale)
        self.sliding_window = (
            config.layer_sliding_windows[layer_idx] if config.layer_sliding_windows is not None else None
        )
        layer_type = config.layer_types[layer_idx] if config.layer_types is not None else None
        self.is_native_recurrent = layer_type == "linear_attention"
        self.is_sliding_only = (self.sliding_window is not None) and not self.is_native_recurrent
        self.is_kept_reader = (layer_idx in config.keep_reader_layers) and not self.is_native_recurrent and not self.is_sliding_only
        self.has_integral_state = config.layer_uses_integral_state(layer_idx)
        self.native_teacher_attn: nn.Module | None = None

        if self.is_native_recurrent:
            # Frozen native linear-attention / GDN layer (e.g. Qwen3.5 / Ornith): delegate verbatim to HF module
            self.native_recurrent: nn.Module = nn.Identity()
            self.q_proj = None  # type: ignore[assignment]
            self.k_proj = None  # type: ignore[assignment]
            self.v_proj = None  # type: ignore[assignment]
            self.o_proj = None  # type: ignore[assignment]
            self.q_norm = None
            self.k_norm = None
            self.q_norm_rec = None
            self.k_norm_rec = None
            return

        # Frozen pretrained base attention projections (1:1 HF Llama / Qwen2 / Qwen3 / Gemma 3 / Qwen3.5)
        q_out_dim = self.q_dim * 2 if config.attn_output_gate else self.q_dim
        if defer_backbone:
            self.q_proj = None  # type: ignore[assignment]
            self.k_proj = None  # type: ignore[assignment]
            self.v_proj = None  # type: ignore[assignment]
            self.o_proj = None  # type: ignore[assignment]
        else:
            self.q_proj = nn.Linear(self.hidden_size, q_out_dim, bias=config.qkv_bias)
            self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=config.qkv_bias)
            self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=config.qkv_bias)
            self.o_proj = nn.Linear(self.q_dim, self.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None

        if self.is_sliding_only or self.is_kept_reader:
            # Native O(1) sliding-window layer or uncompressed full-softmax Reader layer: no side-adapter needed
            self.q_norm_rec = None
            self.k_norm_rec = None
            return

        # ---- Lightweight Ark-GDN Side-Adapter (~1-2% of model params) ----
        # 1. Low-rank q/k/v adapters (zero-init B so step 0 starts at exact pretrained projections)
        self.q_rec_lora_a = nn.Linear(self.hidden_size, config.gdn_q_lora_rank, bias=False)
        self.q_rec_lora_b = nn.Linear(config.gdn_q_lora_rank, self.q_dim, bias=False)
        self.k_rec_lora_a = nn.Linear(self.hidden_size, config.gdn_k_lora_rank, bias=False)
        self.k_rec_lora_b = nn.Linear(config.gdn_k_lora_rank, self.kv_dim, bias=False)
        self.v_rec_lora_a = nn.Linear(self.hidden_size, config.gdn_v_lora_rank, bias=False)
        self.v_rec_lora_b = nn.Linear(config.gdn_v_lora_rank, self.kv_dim, bias=False)
        nn.init.zeros_(self.q_rec_lora_b.weight)
        nn.init.zeros_(self.k_rec_lora_b.weight)
        nn.init.zeros_(self.v_rec_lora_b.weight)

        self.q_norm_rec = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.k_norm_rec = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None

        # 2. GDN decay + Householder write gate + signed per-channel output scale (initialized to sqrt(D))
        self.a_proj = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False)
        A = torch.empty(self.num_kv_heads, dtype=torch.float32).uniform_(1.0, 16.0)
        self.A_log = nn.Parameter(torch.log(A))
        dt_min, dt_max = 0.001, 0.1
        dt = torch.exp(torch.rand(self.num_kv_heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.b_proj = nn.Linear(self.hidden_size, self.num_kv_heads, bias=True)
        if config.allow_neg_eigval:
            # Start safely inside (0, 1): 2 * sigmoid(-1.0) ~= 0.538 so step-0 dynamics stay gentle,
            # while heads that need Householder reflections can learn beta in (1, 2).
            nn.init.constant_(self.b_proj.bias, -1.0)
        self.gdn_scale = nn.Parameter(torch.full((1, self.num_heads, 1, self.head_dim), math.sqrt(self.head_dim)))

        # 3. Causal Block-Exit Router: semantic linear + optional V5 2-layer SiLU bottleneck MLP
        self.router_proj = nn.Linear(self.hidden_size, self.num_kv_heads, bias=True)
        nn.init.zeros_(self.router_proj.weight)
        nn.init.zeros_(self.router_proj.bias)
        if config.router_mlp_rank > 0:
            self.router_mlp_a: nn.Linear | None = nn.Linear(self.hidden_size, config.router_mlp_rank, bias=False)
            self.router_mlp_b: nn.Linear | None = nn.Linear(config.router_mlp_rank, self.num_kv_heads, bias=False)
            nn.init.zeros_(self.router_mlp_b.weight)
        else:
            self.router_mlp_a = None
            self.router_mlp_b = None
        self.router_stat_weights = nn.Parameter(
            torch.tensor([[1.0, 0.5, 0.3]] * self.num_kv_heads, dtype=torch.float32)
        )
        self.router_threshold = nn.Parameter(
            torch.full((self.num_kv_heads,), config.default_router_threshold, dtype=torch.float32)
        )
        if config.router_prior_count > 0.0:
            self.router_blk_prior_mean: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.num_kv_heads,), dtype=torch.float32)
            )
            self.router_blk_prior_std: nn.Parameter | None = nn.Parameter(
                torch.ones((self.num_kv_heads,), dtype=torch.float32)
            )
        else:
            self.router_blk_prior_mean = None
            self.router_blk_prior_std = None

        # 4. Exact partition-ratio merge gate: w_E = sigmoid(ms * (lse_E - log(|D(t)|) - s_gdn))
        self.mass_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
        nn.init.zeros_(self.mass_proj.weight)
        nn.init.constant_(self.mass_proj.bias, -2.5)
        self.raw_mass_scale = nn.Parameter(torch.full((self.num_heads,), 0.54132485, dtype=torch.float32))

        # 5. Optional Integral DeltaNet slow EMA state (`arXiv:2611.32063`):
        #    X_t = lambda_h * S_t + (1 - lambda_h) * X_{t-1}, lambda_h ~ 1/1024, gated readout blend
        if self.has_integral_state:
            self.integral_lambda_logit = nn.Parameter(
                torch.full((self.num_kv_heads,), -math.log(1023.0), dtype=torch.float32)
            )
            self.integral_gate_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
            nn.init.zeros_(self.integral_gate_proj.weight)
            nn.init.constant_(self.integral_gate_proj.bias, -4.0)
            self.integral_scale = nn.Parameter(
                torch.full((1, self.num_heads, 1, self.head_dim), math.sqrt(self.head_dim))
            )

    @property
    def is_adapted(self) -> bool:
        return not self.is_sliding_only and not self.is_native_recurrent and not self.is_kept_reader

    @staticmethod
    def adapter_param_prefixes() -> tuple[str, ...]:
        return (
            "q_rec_lora_",
            "k_rec_lora_",
            "v_rec_lora_",
            "q_norm_rec",
            "k_norm_rec",
            "a_proj",
            "A_log",
            "dt_bias",
            "b_proj",
            "gdn_scale",
            "router_proj",
            "router_mlp_",
            "router_stat_weights",
            "router_threshold",
            "router_blk_prior_",
            "mass_proj",
            "raw_mass_scale",
            "integral_",
        )

    def _project_q_and_gate(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return `(q_raw [B, T, q_dim], gate [B, T, q_dim] | None)` matching HF Qwen3.5 `attn_output_gate`."""
        B, T, _ = x.shape
        q_full = self.q_proj(x)
        if not self.config.attn_output_gate:
            return q_full, None
        q_part, gate = torch.chunk(q_full.view(B, T, self.num_heads, self.head_dim * 2), 2, dim=-1)
        return q_part.reshape(B, T, self.q_dim), gate.reshape(B, T, self.q_dim)

    def _finish_attn_out(self, o_bh: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor:
        B, _, T, _ = o_bh.shape
        out = o_bh.transpose(1, 2).reshape(B, T, self.q_dim)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_proj(out)

    def _compute_log_decay(self, x: torch.Tensor) -> torch.Tensor:
        a = _safe_linear(self.a_proj, x).float()
        return -torch.exp(self.A_log.float()) * F.softplus(a + self.dt_bias.float())

    def _compute_raw_router_sem(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw per-KV-head semantic router logits `[B, T, H_kv]` in FP32."""
        raw = _safe_linear(self.router_proj, x)
        if self.router_mlp_a is not None and self.router_mlp_b is not None:
            mid = F.silu(_safe_linear(self.router_mlp_a, x))
            raw = raw + _safe_linear(self.router_mlp_b, mid)
        return raw.float()

    def _project_gdn_qkv(
        self, x: torch.Tensor, q_raw: torch.Tensor, k_raw: torch.Tensor, v_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        dq = _safe_linear(self.q_rec_lora_b, _safe_linear(self.q_rec_lora_a, x)).to(q_raw.dtype)
        dk = _safe_linear(self.k_rec_lora_b, _safe_linear(self.k_rec_lora_a, x)).to(k_raw.dtype)
        dv = _safe_linear(self.v_rec_lora_b, _safe_linear(self.v_rec_lora_a, x)).to(v_raw.dtype)
        q_r = (q_raw + dq).view(B, T, self.num_heads, self.head_dim)
        k_r = (k_raw + dk).view(B, T, self.num_kv_heads, self.head_dim)
        v_r = (v_raw + dv).view(B, T, self.num_kv_heads, self.head_dim)
        if self.q_norm_rec is not None and self.k_norm_rec is not None:
            q_r = self.q_norm_rec(q_r)
            k_r = self.k_norm_rec(k_r)
        return q_r, k_r, v_r

    def _score_and_mask_blocks(
        self,
        partial_scores: torch.Tensor,
        win_mid: torch.Tensor,
        *,
        routing_policy: RoutingPolicy,
        global_kv_budget: float | None,
        return_raw_blk_scores: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        torch.Tensor,
        torch.Tensor,
        int,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Score every block that has started exiting (`j_0 + W <= T`) using strictly causal features.

        Args:
            partial_scores: [B, H_kv, T] float32 (already contains semantic + w0*z(k_nov) + w2*z(v_norm) + h_nov)
            win_mid:        [B, H_kv, T] float32 realized attention mass received from [j+win_min_d, j+win_obs_w)

        Returns:
            keep_global:    [B, H_kv, T] bool (True ONLY for promoted tokens in exited blocks j <= T - 1 - W)
            z_blk_scores:   [B, H_kv, n_decided_blocks] float32 causally z-normalized block scores (or raw when `return_raw_blk_scores=True`)
            wmid_sum:       [B, H_kv] float32 running sum over finalized tokens in decided blocks
            wmid_sq:        [B, H_kv] float32 running sq sum over finalized tokens in decided blocks
            wmid_cnt:       int number of tokens in decided blocks
            blk_sum:        [B, H_kv] float32 running sum over decided block scores
            blk_sq:         [B, H_kv] float32 running sq sum over decided block scores
            blk_cnt:        int number of decided blocks
            last_keep_blk:  [B, H_kv] bool decision of the last decided block (for mid-block prefill->decode handoff)
            last_blk_tail:  [B, H_kv] float32 clamped max boundary tail score of the last decided block
        """
        B, H_kv, T = partial_scores.shape
        device = partial_scores.device
        S = self.config.sink_tokens
        W = self.config.local_window
        B_span = self.config.block_span

        keep_global = torch.zeros((B, H_kv, T), device=device, dtype=torch.bool)
        zero_stat = torch.zeros((B, H_kv), device=device, dtype=torch.float32)
        last_keep = torch.zeros((B, H_kv), device=device, dtype=torch.bool)

        # A block b covering [S + b*B_span .. S + (b+1)*B_span - 1] is decided when its FIRST token
        # exits the W-token local ring, i.e., S + b*B_span + W <= T - 1 (at least 1 token evicted!).
        evict_end = T - W  # exclusive upper bound on evicted token index j (j <= T - 1 - W)
        if evict_end <= S:
            return (
                keep_global,
                torch.empty((B, H_kv, 0), device=device),
                zero_stat,
                zero_stat.clone(),
                0,
                zero_stat.clone(),
                zero_stat.clone(),
                0,
                last_keep,
                zero_stat.clone(),
            )

        n_evicted = evict_end - S
        n_decided_blocks = (n_evicted + B_span - 1) // B_span
        decided_end = S + n_decided_blocks * B_span
        # Every decided block fits inside T because S + (n_decided_blocks - 1)*B_span + W <= T - 1
        # and W > B_span => S + n_decided_blocks*B_span <= T - 1 - (W - B_span) < T!
        assert decided_end <= T, f"decided_end={decided_end} > T={T}"

        wmid_decided = torch.log(win_mid[:, :, S:decided_end] + 1e-4)  # [B, H_kv, n_decided_blocks * B_span]
        z_wmid, wmid_sum, wmid_sq, wmid_cnt = _running_zscore_causal(wmid_decided)
        w1 = self.router_stat_weights[:, 1].float().view(1, H_kv, 1)
        tok_scores = partial_scores[:, :, S:decided_end] + w1 * z_wmid

        # Contiguous B_span block score = top-2 mean within each block + optional causal 2-token straddle bridge.
        blk_views = tok_scores.view(B, H_kv, n_decided_blocks, B_span)
        k_pool = min(2, B_span)
        blk_scores = blk_views.topk(k_pool, dim=-1).values.mean(dim=-1)  # [B, H_kv, n_decided_blocks]
        tail_hi = blk_views[:, :, :, -k_pool:].amax(dim=-1).clamp_min(0.0)  # [B, H_kv, n_decided_blocks]
        last_blk_tail = tail_hi[:, :, -1].contiguous()
        if self.config.router_block_carry > 0.0:
            prev_tail = F.pad(tail_hi[:, :, :-1], (1, 0), value=0.0)
            blk_scores = blk_scores + float(self.config.router_block_carry) * prev_tail

        if self.config.router_prior_count > 0.0:
            assert self.router_blk_prior_mean is not None and self.router_blk_prior_std is not None
            z_blk, blk_sum, blk_sq, blk_cnt = _running_zscore_causal_lag1_prior(
                blk_scores,
                self.router_blk_prior_mean,
                self.router_blk_prior_std,
                self.config.router_prior_count,
            )
        else:
            z_blk, blk_sum, blk_sq, blk_cnt = _running_zscore_causal(blk_scores)

        if routing_policy == "topk":
            frac = self.config.target_global_kv_budget if global_kv_budget is None else global_kv_budget
            k_blks = max(1, int(round(frac * n_decided_blocks))) if frac > 0.0 else 0
            k_blks = min(k_blks, n_decided_blocks)
            keep_blks = torch.zeros((B, H_kv, n_decided_blocks), device=device, dtype=torch.bool)
            if k_blks > 0:
                idx = blk_scores.topk(k_blks, dim=-1).indices
                keep_blks.scatter_(2, idx, True)
        else:
            thr = self.router_threshold.float().view(1, H_kv, 1)
            keep_blks = z_blk >= thr

        last_keep = keep_blks[:, :, -1].contiguous()
        # Expand block decisions back to token positions [S : evict_end] (only tokens that actually exited!)
        expanded = keep_blks.unsqueeze(-1).expand(B, H_kv, n_decided_blocks, B_span).reshape(B, H_kv, -1)
        keep_global[:, :, S:evict_end] = expanded[:, :, :n_evicted]
        out_scores = blk_scores if return_raw_blk_scores else z_blk
        return (
            keep_global,
            out_scores,
            wmid_sum,
            wmid_sq,
            wmid_cnt,
            blk_sum,
            blk_sq,
            blk_cnt,
            last_keep,
            last_blk_tail,
        )

    def _forward_decode(
        self,
        x: torch.Tensor,
        rotary: RotaryEmbedding,
        lc: BlockExitLayerCache,
        offset: int,
        *,
        force_routing: BlockExitForceRouting,
    ) -> torch.Tensor:
        """Single-token decode step (exact prefill parity in FP32 under routing_policy='threshold';
        approximate in BF16 when near-threshold block scores flip under rounding)."""
        B, _, _ = x.shape
        H_q, H_kv, G, D = self.num_heads, self.num_kv_heads, self.num_kv_groups, self.head_dim
        S, W, B_span = self.config.sink_tokens, self.config.local_window, self.config.block_span
        scale = self.attn_scale
        gdn_q_scale = D ** -0.5

        q_raw, q_gate = self._project_q_and_gate(x)
        k_raw = self.k_proj(x)
        v_raw = self.v_proj(x)
        v = v_raw.view(B, 1, H_kv, D)
        k_norope = k_raw.view(B, 1, H_kv, D)
        q_exp = q_raw.view(B, 1, H_q, D)
        if self.q_norm is not None and self.k_norm is not None:
            q_exp = self.q_norm(q_exp)
            k_norope = self.k_norm(k_norope)
        cos, sin = rotary(1, offset=offset, device=x.device)
        q_exp = apply_rope(q_exp, cos, sin)
        k_exp = apply_rope(k_norope, cos, sin)
        q_bh = q_exp.transpose(1, 2)  # [B, H_q, 1, D]

        if self.is_sliding_only:
            assert self.sliding_window is not None
            sw = self.sliding_window
            slot = offset % sw
            lc.ring_k_exp[:, :, slot, :] = k_exp[:, 0].to(lc.dtype)
            lc.ring_v[:, :, slot, :] = v[:, 0].to(lc.dtype)
            lc.ring_count = min(lc.ring_count + 1, sw)
            k_s = lc.ring_k_exp[:, :, : lc.ring_count, :].repeat_interleave(G, dim=1).float()
            v_s = lc.ring_v[:, :, : lc.ring_count, :].repeat_interleave(G, dim=1).float()
            sc = torch.matmul(q_bh.float(), k_s.transpose(-2, -1)) * scale
            o_bh = torch.matmul(torch.softmax(sc, dim=-1), v_s).to(x.dtype)
            return self._finish_attn_out(o_bh, q_gate)

        if self.is_kept_reader or force_routing == "all_kv":
            assert lc.global_kv is not None
            lc.global_kv.append_decode_step(k_exp, v, torch.ones((B, 1, H_kv), device=x.device, dtype=torch.bool))
            o_bh, _ = lc.global_kv.decode_attention(q_bh, scale=scale)
            return self._finish_attn_out(o_bh, q_gate)

        # 1. If still inside sink prefix (offset < S), write straight to sink slots!
        if offset < S:
            lc.sink_k[:, :, offset, :] = k_exp[:, 0].to(lc.dtype)
            lc.sink_v[:, :, offset, :] = v[:, 0].to(lc.dtype)
            lc.sink_len = offset + 1
            k_s = lc.sink_k[:, :, : lc.sink_len, :].repeat_interleave(G, dim=1).float()
            v_s = lc.sink_v[:, :, : lc.sink_len, :].repeat_interleave(G, dim=1).float()
            sc = torch.matmul(q_bh.float(), k_s.transpose(-2, -1)) * scale
            o_bh = torch.matmul(torch.softmax(sc, dim=-1), v_s).to(x.dtype)
            return self._finish_attn_out(o_bh, q_gate)

        # 2. Check if token j_evict = offset - W is exiting the local ring buffer!
        if offset >= S + W:
            j_evict = offset - W
            if (j_evict - S) % B_span == 0:
                # Decide the contiguous B_span block [j_evict .. j_evict + B_span - 1] right before j_evict exits!
                w1 = self.router_stat_weights[:, 1].float().view(1, H_kv)
                blk_tok_scores = []
                for bi in range(B_span):
                    slot_bi = (j_evict + bi - S) % W
                    wm_log = torch.log(lc.ring_win_mid[:, :, slot_bi] + 1e-4)
                    z_wm, lc.wmid_sum, lc.wmid_sq, lc.wmid_cnt = _step_running_zscore(
                        wm_log, lc.wmid_sum, lc.wmid_sq, lc.wmid_cnt
                    )
                    blk_tok_scores.append(lc.ring_partial_score[:, :, slot_bi] + w1 * z_wm)
                blk_t = torch.stack(blk_tok_scores, dim=-1)  # [B, H_kv, B_span]
                k_pool = min(2, B_span)
                blk_score = blk_t.topk(k_pool, dim=-1).values.mean(dim=-1)  # [B, H_kv]
                if self.config.router_block_carry > 0.0:
                    blk_score = blk_score + float(self.config.router_block_carry) * lc.prev_blk_tail
                lc.prev_blk_tail = blk_t[:, :, -k_pool:].amax(dim=-1).clamp_min(0.0)
                if self.config.router_prior_count > 0.0:
                    assert self.router_blk_prior_mean is not None and self.router_blk_prior_std is not None
                    z_blk, lc.blk_sum, lc.blk_sq, lc.blk_cnt = _step_running_zscore_lag1_prior(
                        blk_score,
                        lc.blk_sum,
                        lc.blk_sq,
                        lc.blk_cnt,
                        self.router_blk_prior_mean,
                        self.router_blk_prior_std,
                        self.config.router_prior_count,
                    )
                else:
                    z_blk, lc.blk_sum, lc.blk_sq, lc.blk_cnt = _step_running_zscore(
                        blk_score, lc.blk_sum, lc.blk_sq, lc.blk_cnt
                    )
                if force_routing == "window_only":
                    lc.pending_keep_block.zero_()
                else:
                    lc.pending_keep_block = z_blk >= self.router_threshold.float().view(1, H_kv)

            ev_slot = (j_evict - S) % W
            keep_j = lc.pending_keep_block  # [B, H_kv]
            k_ev = lc.ring_k_exp[:, :, ev_slot, :].unsqueeze(1)  # [B, 1, H_kv, D]
            v_ev = lc.ring_v[:, :, ev_slot, :].unsqueeze(1)
            lc.global_kv.append_decode_step(k_ev, v_ev, keep_j.unsqueeze(1))

            # Advance GDN state on the exiting token j_evict (exact beta=0 decay if keep_j=True!)
            k_r_ev = lc.ring_k_r[:, :, ev_slot, :].unsqueeze(1)  # [B, 1, H_kv, D]
            v_r_ev = lc.ring_v_r[:, :, ev_slot, :].unsqueeze(1)
            g_ev = lc.ring_g[:, :, ev_slot].unsqueeze(1)         # [B, 1, H_kv]
            b_ev = lc.ring_beta[:, :, ev_slot].unsqueeze(1)      # [B, 1, H_kv]
            # Dummy query k_r_ev repeated to H_q just to advance the H_kv shared GDN (+ optional Integral) state!
            q_dummy = k_r_ev.repeat_interleave(G, dim=2)
            if self.has_integral_state:
                assert lc.gdn_state is not None and lc.integral_state is not None
                lam_h = torch.sigmoid(self.integral_lambda_logit.float())
                _, _, (lc.gdn_state, lc.integral_state) = integral_gdn_decode_step(
                    q_dummy,
                    k_r_ev,
                    v_r_ev,
                    g_ev,
                    b_ev,
                    lam_h,
                    keep_mask=keep_j.unsqueeze(1),
                    state=(lc.gdn_state, lc.integral_state),
                    allow_neg_eigval=self.config.allow_neg_eigval,
                )
            else:
                _, lc.gdn_state = gdn_decode_step(
                    q_dummy,
                    k_r_ev,
                    v_r_ev,
                    g_ev,
                    b_ev,
                    keep_mask=keep_j.unsqueeze(1),
                    state=lc.gdn_state,
                    allow_neg_eigval=self.config.allow_neg_eigval,
                )
            lc.d_eff = lc.d_eff * torch.exp(g_ev[:, 0].float().clamp(min=-80.0)) + (~keep_j).to(torch.float32)

        # 3. Compute current token's GDN projections & causal write-time router features (k_nov, v_norm, router_proj)
        q_r, k_r, v_r = self._project_gdn_qkv(x, q_raw, k_raw, v_raw)
        g_cur = self._compute_log_decay(x)                # [B, 1, H_kv]
        beta_cur = torch.sigmoid(_safe_linear(self.b_proj, x)).to(x.dtype)  # [B, 1, H_kv]

        k_hat = F.normalize(k_norope[:, 0].float(), dim=-1)  # [B, H_kv, D]
        if lc.write_non_sink_cnt > 0:
            k_prev = F.normalize(lc.k_sum, dim=-1)
            knov_cur = (1.0 - (k_hat * k_prev).sum(dim=-1)).clamp_min(1e-4)
        else:
            knov_cur = torch.full((B, H_kv), 1e-4, device=x.device, dtype=torch.float32)
        lc.k_sum = lc.k_sum + k_hat
        z_knov, lc.knov_sum, lc.knov_sq, new_wcnt = _step_running_zscore(
            knov_cur, lc.knov_sum, lc.knov_sq, lc.write_non_sink_cnt
        )
        vnorm_log = torch.log(v[:, 0].float().norm(dim=-1) + 1e-4)
        z_vnorm, lc.vnorm_sum, lc.vnorm_sq, _ = _step_running_zscore(
            vnorm_log, lc.vnorm_sum, lc.vnorm_sq, lc.write_non_sink_cnt
        )
        raw_rp = self._compute_raw_router_sem(x.detach())[:, 0]
        if self.config.router_sem_mode == "zscore":
            z_rp, lc.rp_sum, lc.rp_sq, _ = _step_running_zscore(
                raw_rp, lc.rp_sum, lc.rp_sq, lc.write_non_sink_cnt
            )
            r_sem = self.config.router_sem_scale * z_rp
        else:
            r_sem = self.config.router_sem_scale * torch.tanh(raw_rp)

        r_hnov: torch.Tensor | float = 0.0
        if self.config.router_hnov_scale > 0.0:
            assert lc.h_sum is not None and lc.hnov_sum is not None and lc.hnov_sq is not None
            h_hat = F.normalize(x[:, 0].float(), dim=-1)  # [B, H]
            if lc.write_non_sink_cnt > 0:
                h_prev = F.normalize(lc.h_sum, dim=-1)
                hnov_cur = (1.0 - (h_hat * h_prev).sum(dim=-1, keepdim=True)).clamp_min(1e-4)
            else:
                hnov_cur = torch.full((B, 1), 1e-4, device=x.device, dtype=torch.float32)
            lc.h_sum = lc.h_sum + h_hat
            z_hnov, lc.hnov_sum, lc.hnov_sq, _ = _step_running_zscore(
                hnov_cur, lc.hnov_sum, lc.hnov_sq, lc.write_non_sink_cnt
            )
            r_hnov = self.config.router_hnov_scale * z_hnov

        lc.write_non_sink_cnt = new_wcnt
        ws = self.router_stat_weights.float()
        partial_cur = r_sem + ws[:, 0].view(1, H_kv) * z_knov + ws[:, 2].view(1, H_kv) * z_vnorm + r_hnov

        # Write token `offset` into local ring buffer
        cur_slot = (offset - S) % W
        lc.ring_k_exp[:, :, cur_slot, :] = k_exp[:, 0].to(lc.dtype)
        lc.ring_v[:, :, cur_slot, :] = v[:, 0].to(lc.dtype)
        lc.ring_k_r[:, :, cur_slot, :] = k_r[:, 0].to(lc.dtype)
        lc.ring_v_r[:, :, cur_slot, :] = v_r[:, 0].to(lc.dtype)
        lc.ring_g[:, :, cur_slot] = g_cur[:, 0].float()
        lc.ring_beta[:, :, cur_slot] = beta_cur[:, 0].to(lc.dtype)
        lc.ring_pos[cur_slot] = offset
        lc.ring_win_mid[:, :, cur_slot] = 0.0
        lc.ring_partial_score[:, :, cur_slot] = partial_cur
        lc.ring_count = min(lc.ring_count + 1, W)

        # 4. Exact base softmax attention over Sinks U Active Local Ring + accumulate win_mid
        n_ring = lc.ring_count
        k_ring_active = lc.ring_k_exp[:, :, :n_ring, :]
        v_ring_active = lc.ring_v[:, :, :n_ring, :]
        if lc.sink_len > 0:
            k_base = torch.cat([lc.sink_k[:, :, : lc.sink_len, :], k_ring_active], dim=2)
            v_base = torch.cat([lc.sink_v[:, :, : lc.sink_len, :], v_ring_active], dim=2)
        else:
            k_base, v_base = k_ring_active, v_ring_active

        k_base_rep = k_base.repeat_interleave(G, dim=1).float()
        v_base_rep = v_base.repeat_interleave(G, dim=1).float()
        sc_base = torch.matmul(q_bh.float(), k_base_rep.transpose(-2, -1)) * scale  # [B, H_q, 1, S+n_ring]
        lse_base = torch.logsumexp(sc_base, dim=-1)                                 # [B, H_q, 1]
        p_base = torch.softmax(sc_base, dim=-1)
        o_base = torch.matmul(p_base, v_base_rep).to(x.dtype)

        # Accumulate win_mid for active ring slots within [win_min_d, win_obs_window)
        p_ring = p_base[:, :, 0, lc.sink_len :]  # [B, H_q, n_ring]
        p_ring_kv = p_ring.view(B, H_kv, G, n_ring).mean(dim=2)  # [B, H_kv, n_ring]
        ring_dists = offset - lc.ring_pos[:n_ring]
        obs_mask = (ring_dists >= self.config.win_min_d) & (ring_dists < self.config.win_obs_window)
        lc.ring_win_mid[:, :, :n_ring] += p_ring_kv * obs_mask.view(1, 1, n_ring).float()

        # 5. Global attention over PagedLayerKV + exact LSE merge -> (o_E, lse_E)
        if force_routing == "window_only":
            o_E, lse_E = o_base, lse_base
        else:
            assert lc.global_kv is not None
            o_glob, lse_glob = lc.global_kv.decode_attention(q_bh, scale=scale)
            o_E, lse_E = _merge_two_softmax(o_base, lse_base, o_glob, lse_glob)

        # 6. Complementary GDN (+ optional Integral EMA) readout + decayed partition-ratio merge!
        if force_routing in ("window_only", "no_gdn") or float(lc.d_eff.max().item()) <= 1e-6:
            o_merged = o_E
        else:
            assert lc.gdn_state is not None
            q_norm = F.normalize(q_r[:, 0].float(), p=2, dim=-1) * gdn_q_scale  # [B, H_q, D]
            q_v = q_norm.view(B, H_kv, G, D)
            o_gdn = torch.einsum("bhgd,bhdk->bhgk", q_v, lc.gdn_state.float())
            o_rec_bh = o_gdn.reshape(B, H_q, 1, D) * self.gdn_scale.float()
            if self.has_integral_state:
                assert lc.integral_state is not None
                o_int = torch.einsum("bhgd,bhdk->bhgk", q_v, lc.integral_state.float())
                o_int_bh = o_int.reshape(B, H_q, 1, D) * self.integral_scale.float()
                g_int = torch.sigmoid(_safe_linear(self.integral_gate_proj, x)).transpose(1, 2).float()
                o_rec_bh = (1.0 - g_int.unsqueeze(-1)) * o_rec_bh + g_int.unsqueeze(-1) * o_int_bh

            s_gdn = _safe_linear(self.mass_proj, x).transpose(1, 2).float()  # [B, H_q, 1]
            ms = F.softplus(self.raw_mass_scale).view(1, H_q, 1)
            d_rep = lc.d_eff.repeat_interleave(G, dim=1).unsqueeze(-1)  # [B, H_q, 1]
            has_D = d_rep > 1e-6
            log_d = torch.log1p(d_rep.clamp_min(0.0))
            w_E = torch.where(has_D, torch.sigmoid(ms * (lse_E - log_d - s_gdn)), torch.ones_like(lse_E))
            o_merged = (w_E.unsqueeze(-1) * o_E.float() + (1.0 - w_E.unsqueeze(-1)) * o_rec_bh).to(x.dtype)

        return self._finish_attn_out(o_merged, q_gate)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rotary: RotaryEmbedding,
        cache: BlockExitArkCache | None = None,
        routing_policy: RoutingPolicy = "threshold",
        global_kv_budget: float | None = None,
        force_routing: BlockExitForceRouting = "learned",
        teacher_indexed_ctx: tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        offset = cache.seq_len if cache is not None else 0
        if cache is not None and offset > 0 and T != 1:
            raise ValueError(f"multi-token prefill on non-empty cache is unsupported (offset={offset}, T={T})")

        if self.is_native_recurrent:
            hf_cache = cache.hf_cache if cache is not None else None
            # Pass (hidden_states, cache) positionally for compatibility with both
            # transformers 5.8.x (`cache_params`) and 5.27+ (`cache`).
            return self.native_recurrent(x, hf_cache)

        if (force_routing == "all_kv" or self.is_kept_reader) and self.native_teacher_attn is not None:
            if teacher_indexed_ctx is None:
                raise ValueError(
                    "native_teacher_attn requires teacher_indexed_ctx when force_routing='all_kv' or is_kept_reader=True"
                )
            pos_emb, comp_mask = teacher_indexed_ctx
            hf_cache = cache.hf_cache if cache is not None else None
            out, _ = self.native_teacher_attn(
                hidden_states=x,
                position_embeddings=pos_emb,
                attention_mask=comp_mask,
                cache=hf_cache,
            )
            return out

        lc = cache.layers[self.layer_idx] if cache is not None else None
        if lc is not None and offset > 0 and T == 1:
            if routing_policy != "threshold":
                raise ValueError(
                    f"Single-token cached decode requires routing_policy='threshold', got {routing_policy!r}"
                )
            return self._forward_decode(x, rotary, lc, offset, force_routing=force_routing)

        H_q, H_kv, G, D = self.num_heads, self.num_kv_heads, self.num_kv_groups, self.head_dim
        S, W, B_span = self.config.sink_tokens, self.config.local_window, self.config.block_span

        q_raw, q_gate = self._project_q_and_gate(x)
        k_raw = self.k_proj(x)
        v_raw = self.v_proj(x)
        v = v_raw.view(B, T, H_kv, D)
        k_norope = k_raw.view(B, T, H_kv, D)
        q_exp = q_raw.view(B, T, H_q, D)
        if self.q_norm is not None and self.k_norm is not None:
            q_exp = self.q_norm(q_exp)
            k_norope = self.k_norm(k_norope)
        cos, sin = rotary(T, offset=0, device=x.device)
        q_exp = apply_rope(q_exp, cos, sin)
        k_exp = apply_rope(k_norope, cos, sin)
        q_bh = q_exp.transpose(1, 2)  # [B, H_q, T, D]
        k_bh = k_exp.transpose(1, 2)  # [B, H_kv, T, D]
        v_bh = v.transpose(1, 2)      # [B, H_kv, T, D]

        # Exact frozen sliding-window layer (e.g. Gemma 3 local layers)
        if self.is_sliding_only:
            assert self.sliding_window is not None
            sw = self.sliding_window
            o_bh = _sliding_window_attention_prefill(
                q_bh, k_bh, v_bh, sliding_window=sw, scale=self.attn_scale
            )
            if lc is not None:
                ring_start = max(0, T - sw)
                lc.ring_count = T - ring_start
                slots = torch.arange(ring_start, T, device=x.device) % sw
                lc.ring_k_exp[:, :, slots, :] = k_bh[:, :, ring_start:T, :].to(lc.dtype)
                lc.ring_v[:, :, slots, :] = v_bh[:, :, ring_start:T, :].to(lc.dtype)
            return self._finish_attn_out(o_bh, q_gate)

        # Uncompressed full-softmax Reader layer or dense teacher parity mode
        if self.is_kept_reader or force_routing == "all_kv":
            if lc is not None:
                assert lc.global_kv is not None
                kv_lens = torch.full((B, H_kv), T, device=x.device, dtype=torch.int32)
                lc.global_kv.append_packed_prefill(k_bh.contiguous(), v_bh.contiguous(), kv_lens)
            k_rep = k_bh.repeat_interleave(G, dim=1)
            v_rep = v_bh.repeat_interleave(G, dim=1)
            o_bh = F.scaled_dot_product_attention(q_bh, k_rep, v_rep, is_causal=True, scale=self.attn_scale)
            return self._finish_attn_out(o_bh, q_gate)

        # 1. O(T * (S + W)) Exact Base Softmax over Sinks U Local(W) + causal win_mid accumulation
        o_base, lse_base, win_mid = _base_local_sink_attention_prefill(
            q_bh, k_bh, v_bh,
            sink_tokens=S, local_window=W,
            win_min_d=self.config.win_min_d, win_obs_w=self.config.win_obs_window,
            scale=self.attn_scale,
        )

        # 2. Causal write-time router features (k_nov, v_norm, router_proj, optional h_nov) over non-sink tokens [S..T)
        S_eff = min(S, T)
        partial_scores = torch.zeros((B, H_kv, T), device=x.device, dtype=torch.float32)
        k_sum_end = torch.zeros((B, H_kv, D), device=x.device, dtype=torch.float32)
        knov_sum_end = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
        knov_sq_end = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
        vnorm_sum_end = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
        vnorm_sq_end = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
        rp_sum_end = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
        rp_sq_end = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
        h_sum_end = torch.zeros((B, self.hidden_size), device=x.device, dtype=torch.float32) if self.config.router_hnov_scale > 0.0 else None
        hnov_sum_end = torch.zeros((B, 1), device=x.device, dtype=torch.float32) if self.config.router_hnov_scale > 0.0 else None
        hnov_sq_end = torch.zeros((B, 1), device=x.device, dtype=torch.float32) if self.config.router_hnov_scale > 0.0 else None
        non_sink_n = T - S_eff

        if non_sink_n > 0:
            kn = F.normalize(k_norope[:, S_eff:].transpose(1, 2).float(), dim=-1)  # [B, H_kv, non_sink_n, D]
            kc = kn.cumsum(dim=2)
            k_sum_end = kc[:, :, -1, :].contiguous()
            kp = torch.zeros_like(kn)
            if non_sink_n > 1:
                kp[:, :, 1:] = F.normalize(kc[:, :, :-1], dim=-1)
            knov = (1.0 - (kn * kp).sum(dim=-1)).clamp_min(1e-4)
            knov[:, :, 0] = 1e-4  # matches decode step when write_non_sink_cnt == 0
            z_knov, knov_sum_end, knov_sq_end, _ = _running_zscore_causal(knov)

            vnorm_log = torch.log(v_bh[:, :, S_eff:].float().norm(dim=-1) + 1e-4)
            z_vnorm, vnorm_sum_end, vnorm_sq_end, _ = _running_zscore_causal(vnorm_log)

            ws = self.router_stat_weights.float()
            raw_rp = self._compute_raw_router_sem(x[:, S_eff:].detach()).transpose(1, 2)
            if self.config.router_sem_mode == "zscore":
                z_rp, rp_sum_end, rp_sq_end, _ = _running_zscore_causal(raw_rp)
                r_sem = self.config.router_sem_scale * z_rp
            else:
                r_sem = self.config.router_sem_scale * torch.tanh(raw_rp)

            r_hnov_pre: torch.Tensor | float = 0.0
            if self.config.router_hnov_scale > 0.0:
                h_sum = torch.zeros((B, self.hidden_size), device=x.device, dtype=torch.float32)
                hnov = torch.empty((B, non_sink_n), device=x.device, dtype=torch.float32)
                h_chunk = 1024
                for c0 in range(0, non_sink_n, h_chunk):
                    c1 = min(c0 + h_chunk, non_sink_n)
                    hn = F.normalize(x[:, S_eff + c0 : S_eff + c1].float(), dim=-1)
                    hc = hn.cumsum(dim=1) + h_sum.unsqueeze(1)
                    hp = torch.empty_like(hn)
                    if c0 == 0:
                        hp[:, 0].zero_()
                    else:
                        hp[:, 0] = F.normalize(h_sum, dim=-1)
                    if c1 - c0 > 1:
                        hp[:, 1:] = F.normalize(hc[:, :-1], dim=-1)
                    hnov[:, c0:c1] = (1.0 - (hn * hp).sum(dim=-1)).clamp_min(1e-4)
                    h_sum = hc[:, -1, :].contiguous()
                hnov[:, 0] = 1e-4
                h_sum_end = h_sum
                z_hnov, hnov_sum_end, hnov_sq_end, _ = _running_zscore_causal(hnov.unsqueeze(1))
                r_hnov_pre = self.config.router_hnov_scale * z_hnov

            partial_scores[:, :, S_eff:] = (
                r_sem + ws[:, 0].view(1, H_kv, 1) * z_knov + ws[:, 2].view(1, H_kv, 1) * z_vnorm + r_hnov_pre
            )

        # 3. Score exited contiguous B_span blocks
        if force_routing == "window_only":
            keep_global = torch.zeros((B, H_kv, T), device=x.device, dtype=torch.bool)
            wmid_sum = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
            wmid_sq = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
            wmid_cnt = 0
            blk_sum = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
            blk_sq = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
            blk_cnt = 0
            last_keep_blk = torch.zeros((B, H_kv), device=x.device, dtype=torch.bool)
            last_blk_tail = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
        else:
            (
                keep_global,
                _,
                wmid_sum,
                wmid_sq,
                wmid_cnt,
                blk_sum,
                blk_sq,
                blk_cnt,
                last_keep_blk,
                last_blk_tail,
            ) = self._score_and_mask_blocks(
                partial_scores, win_mid, routing_policy=routing_policy, global_kv_budget=global_kv_budget
            )

        # 4. Global packed RoPE attention strictly over promoted keys j <= t - W!
        if force_routing == "window_only" or T <= S + W:
            o_E, lse_E = o_base, lse_base
            packed = None
        else:
            # keep_global is already False for j >= T - W, so pack_retained_kv packs ONLY exited promoted keys!
            packed = pack_retained_kv(k_exp, v, keep_global.transpose(1, 2))
            frontier_delayed = torch.zeros_like(packed.frontier)
            frontier_delayed[:, :, W:] = packed.frontier[:, :, :-W]
            o_glob, lse_glob = packed_causal_attention(
                q_bh, packed.k_pack, packed.v_pack, frontier_delayed, scale=self.attn_scale
            )
            o_E, lse_E = _merge_two_softmax(o_base, lse_base, o_glob, lse_glob)

        # 5. Complementary W-delayed Signed-V GDN over D(t) = {S <= j <= t - W : ~keep_global[j]}
        q_r, k_r, v_r = self._project_gdn_qkv(x, q_raw, k_raw, v_raw)
        g_raw = self._compute_log_decay(x)                # [B, T, H_kv]
        beta_raw = torch.sigmoid(_safe_linear(self.b_proj, x)).to(x.dtype)  # [B, T, H_kv]

        drop_mask = torch.zeros((B, H_kv, T), device=x.device, dtype=torch.bool)
        if T > S + W:
            drop_mask[:, :, S : T - W] = ~keep_global[:, :, S : T - W]

        final_gdn_state: torch.Tensor | None = None
        final_int_state: torch.Tensor | None = None
        final_d_eff = torch.zeros((B, H_kv), device=x.device, dtype=torch.float32)
        if T > S + W and (force_routing not in ("window_only", "no_gdn") or lc is not None):
            # Shift K, V, g, beta right by W for exact W-delayed GDN!
            # Note: tokens j < S stay zero-decay/zero-write; promoted keys j in [S, T-W) get beta=0 exact decay!
            k_sh = torch.zeros_like(k_r)
            v_sh = torch.zeros_like(v_r)
            g_sh = torch.zeros_like(g_raw)
            b_sh = torch.zeros_like(beta_raw)
            drop_sh = torch.zeros((B, T, H_kv), device=x.device, dtype=torch.float32)
            evict_end = T - W
            drop_ev_bth = drop_mask[:, :, S:evict_end].transpose(1, 2)
            k_sh[:, S + W :] = k_r[:, S:evict_end]
            v_sh[:, S + W :] = v_r[:, S:evict_end]
            g_sh[:, S + W :] = g_raw[:, S:evict_end]
            b_sh[:, S + W :] = beta_raw[:, S:evict_end] * drop_ev_bth.to(beta_raw.dtype)
            drop_sh[:, S + W :] = drop_ev_bth.to(torch.float32)

            d_eff_bh, final_d_eff = _decayed_evicted_count(g_sh.detach(), drop_sh)
            o_int: torch.Tensor | None = None
            if self.has_integral_state:
                lam_h = torch.sigmoid(self.integral_lambda_logit.float())
                o_gdn, o_int, final_pair = integral_gdn_prefill(
                    q_r,
                    k_sh,
                    v_sh,
                    g_sh,
                    b_sh,
                    lam_h,
                    keep_mask=None,
                    output_final_state=(lc is not None),
                    allow_neg_eigval=self.config.allow_neg_eigval,
                )
                if final_pair is not None:
                    final_gdn_state, final_int_state = final_pair
            else:
                o_gdn, final_gdn_state = gdn_prefill(
                    q_r,
                    k_sh,
                    v_sh,
                    g_sh,
                    b_sh,
                    keep_mask=None,
                    output_final_state=(lc is not None),
                    allow_neg_eigval=self.config.allow_neg_eigval,
                )
            if force_routing in ("window_only", "no_gdn"):
                o_merged = o_E
            else:
                o_rec_bh = o_gdn.transpose(1, 2).float() * self.gdn_scale.float()
                if self.has_integral_state:
                    assert o_int is not None
                    o_int_bh = o_int.transpose(1, 2).float() * self.integral_scale.float()
                    g_int = torch.sigmoid(_safe_linear(self.integral_gate_proj, x)).transpose(1, 2).float()
                    o_rec_bh = (1.0 - g_int.unsqueeze(-1)) * o_rec_bh + g_int.unsqueeze(-1) * o_int_bh
                s_gdn = _safe_linear(self.mass_proj, x).transpose(1, 2).float()
                ms = F.softplus(self.raw_mass_scale).view(1, H_q, 1)
                d_rep = d_eff_bh.repeat_interleave(G, dim=1)
                has_D = d_rep > 1e-6
                log_d = torch.log1p(d_rep.clamp_min(0.0))
                w_E = torch.where(has_D, torch.sigmoid(ms * (lse_E - log_d - s_gdn)), torch.ones_like(lse_E))
                o_merged = (w_E.unsqueeze(-1) * o_E.float() + (1.0 - w_E.unsqueeze(-1)) * o_rec_bh).to(x.dtype)
        else:
            o_merged = o_E

        # 6. Populate streaming cache for exact autoregressive continuation!
        if lc is not None:
            if S_eff > 0:
                lc.sink_k[:, :, :S_eff, :] = k_bh[:, :, :S_eff, :].to(lc.dtype)
                lc.sink_v[:, :, :S_eff, :] = v_bh[:, :, :S_eff, :].to(lc.dtype)
                lc.sink_len = S_eff
            if packed is not None:
                lc.global_kv.append_packed_prefill(packed.k_pack, packed.v_pack, packed.kv_lens)
            if final_gdn_state is not None:
                lc.gdn_state.copy_(final_gdn_state.float())
            if final_int_state is not None and lc.integral_state is not None:
                lc.integral_state.copy_(final_int_state.float())
            if T > 0:
                lc.d_eff.copy_(final_d_eff)

            lc.k_sum.copy_(k_sum_end)
            lc.knov_sum.copy_(knov_sum_end)
            lc.knov_sq.copy_(knov_sq_end)
            lc.vnorm_sum.copy_(vnorm_sum_end)
            lc.vnorm_sq.copy_(vnorm_sq_end)
            lc.rp_sum.copy_(rp_sum_end)
            lc.rp_sq.copy_(rp_sq_end)
            if lc.h_sum is not None and h_sum_end is not None and lc.hnov_sum is not None and hnov_sum_end is not None and lc.hnov_sq is not None and hnov_sq_end is not None:
                lc.h_sum.copy_(h_sum_end)
                lc.hnov_sum.copy_(hnov_sum_end)
                lc.hnov_sq.copy_(hnov_sq_end)
            lc.write_non_sink_cnt = non_sink_n
            lc.wmid_sum.copy_(wmid_sum)
            lc.wmid_sq.copy_(wmid_sq)
            lc.wmid_cnt = wmid_cnt
            lc.blk_sum.copy_(blk_sum)
            lc.blk_sq.copy_(blk_sq)
            lc.blk_cnt = blk_cnt
            lc.pending_keep_block.copy_(last_keep_blk)
            lc.prev_blk_tail.copy_(last_blk_tail)

            # Populate W-slot ring buffer with the last min(non_sink_n, W) non-sink tokens!
            if non_sink_n > 0:
                ring_start = max(S, T - W)
                lc.ring_count = T - ring_start
                for j in range(ring_start, T):
                    slot = (j - S) % W
                    lc.ring_k_exp[:, :, slot, :] = k_bh[:, :, j, :].to(lc.dtype)
                    lc.ring_v[:, :, slot, :] = v_bh[:, :, j, :].to(lc.dtype)
                    lc.ring_k_r[:, :, slot, :] = k_r[:, j].to(lc.dtype)
                    lc.ring_v_r[:, :, slot, :] = v_r[:, j].to(lc.dtype)
                    lc.ring_g[:, :, slot] = g_raw[:, j].float()
                    lc.ring_beta[:, :, slot] = beta_raw[:, j].to(lc.dtype)
                    lc.ring_pos[slot] = j
                    lc.ring_win_mid[:, :, slot] = win_mid[:, :, j]
                    lc.ring_partial_score[:, :, slot] = partial_scores[:, :, j]

        return self._finish_attn_out(o_merged, q_gate)


class BlockExitArkGDNBlock(nn.Module):
    def __init__(self, config: BlockExitConfig, layer_idx: int, *, defer_backbone: bool = False) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = BlockExitArkGDNLayer(config, layer_idx, defer_backbone=defer_backbone)
        self.post_attn_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if config.use_post_norms else None
        )
        self.mlp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp: nn.Module = (
            nn.Identity()
            if defer_backbone
            else SwiGLUMLP(config.hidden_size, config.intermediate_size, activation=config.mlp_activation)
        )
        self.post_mlp_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if config.use_post_norms else None
        )
        # Optional frozen HF Hyper-Connections + Per-Layer Embedding (e.g. Qwen4Exp)
        self.ple: nn.Module | None = None
        self.attn_hc: nn.Module | None = None
        self.mlp_hc: nn.Module | None = None

    def pre_attn_input(
        self,
        x: torch.Tensor,
        *,
        input_ids: torch.Tensor | None = None,
        cache: BlockExitArkCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute normalized attention input `h` (plus optional HC residual/injection tensors)."""
        if self.ple is not None:
            if input_ids is None:
                raise ValueError("Block with Per-Layer Embedding (PLE) requires `input_ids`")
            hf_cache = cache.hf_cache if cache is not None else None
            x = x + self.ple(x, input_ids, hf_cache)
        if self.attn_hc is not None:
            h, hyper_input, injection_weights = self.attn_hc(x)
            return h, hyper_input, injection_weights
        return self.attn_norm(x), None, None

    def forward_with_pre_attn(
        self,
        x: torch.Tensor,
        *,
        rotary: RotaryEmbedding,
        cache: BlockExitArkCache | None = None,
        routing_policy: RoutingPolicy = "threshold",
        global_kv_budget: float | None = None,
        force_routing: BlockExitForceRouting = "learned",
        input_ids: torch.Tensor | None = None,
        teacher_indexed_ctx: tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, hyper_input, injection_weights = self.pre_attn_input(x, input_ids=input_ids, cache=cache)
        attn_out = self.mixer(
            h,
            rotary=rotary,
            cache=cache,
            routing_policy=routing_policy,
            global_kv_budget=global_kv_budget,
            force_routing=force_routing,
            teacher_indexed_ctx=teacher_indexed_ctx,
        )
        if self.attn_hc is not None:
            assert hyper_input is not None and injection_weights is not None and self.mlp_hc is not None
            injection = attn_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
            x = hyper_input + injection.flatten(-2)
            mlp_in, mlp_hyper, mlp_inj = self.mlp_hc(x)
            mlp_out = self.mlp(mlp_in)
            if isinstance(mlp_out, tuple):
                mlp_out = mlp_out[0]
            mlp_injection = mlp_out.unsqueeze(-2) * mlp_inj.unsqueeze(-1)
            x = mlp_hyper + mlp_injection.flatten(-2)
            return x, h

        if self.post_attn_norm is not None:
            attn_out = self.post_attn_norm(attn_out)
        x = x + attn_out
        mlp_out = self.mlp(self.mlp_norm(x))
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        if self.post_mlp_norm is not None:
            mlp_out = self.post_mlp_norm(mlp_out)
        x = x + mlp_out
        return x, h

    def forward(
        self,
        x: torch.Tensor,
        *,
        rotary: RotaryEmbedding,
        cache: BlockExitArkCache | None = None,
        routing_policy: RoutingPolicy = "threshold",
        global_kv_budget: float | None = None,
        force_routing: BlockExitForceRouting = "learned",
        input_ids: torch.Tensor | None = None,
        teacher_indexed_ctx: tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x_next, _ = self.forward_with_pre_attn(
            x,
            rotary=rotary,
            cache=cache,
            routing_policy=routing_policy,
            global_kv_budget=global_kv_budget,
            force_routing=force_routing,
            input_ids=input_ids,
            teacher_indexed_ctx=teacher_indexed_ctx,
        )
        return x_next


class BlockExitArkGDNForCausalLM(nn.Module):
    """Pretrained RoPE CausalLM equipped with a Frozen-Backbone Block-Exit Ark-GDN Side-Adapter."""

    def __init__(self, config: BlockExitConfig, *, defer_backbone: bool = False) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens: nn.Module = (
            nn.Identity() if defer_backbone else nn.Embedding(config.vocab_size, config.hidden_size)
        )
        self.rotary = RotaryEmbedding(
            config.effective_rotary_dim,
            config.max_position_embeddings,
            config.rope_theta,
            linear_factor=config.rope_linear_factor,
        )
        self.rotary_local = (
            RotaryEmbedding(config.effective_rotary_dim, config.max_position_embeddings, config.rope_local_theta)
            if config.rope_local_theta is not None
            else None
        )
        self.layers = nn.ModuleList(
            [BlockExitArkGDNBlock(config, i, defer_backbone=defer_backbone) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.final_hc_mixer: nn.Module | None = None
        self.lm_head: nn.Module = (
            nn.Identity() if defer_backbone else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )
        if not defer_backbone and config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.register_buffer("_embed_scale", torch.tensor(float(config.embed_scale), dtype=torch.float32), persistent=False)
        self.gradient_checkpointing: bool = False
        self._hf_text_config: object | None = None
        self._hf_rotary_emb: nn.Module | None = None

    def _teacher_indexed_ctx(
        self,
        x: torch.Tensor,
        *,
        cache: BlockExitArkCache | None = None,
        layer_idx: int | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None:
        if self._hf_rotary_emb is None or self._hf_text_config is None:
            return None
        B, T = x.shape[0], x.shape[1]
        offset = cache.seq_len if cache is not None else 0
        pos_ids = (torch.arange(T, device=x.device) + offset).view(1, 1, -1).expand(3, B, -1)
        emb_w = getattr(self.embed_tokens, "weight", None)
        ref_dtype = emb_w.dtype if isinstance(emb_w, torch.Tensor) and emb_w.is_floating_point() else x.dtype
        x_ref = x[:, :, :1].to(dtype=ref_dtype)
        pos_emb = self._hf_rotary_emb(x_ref, pos_ids)
        from transformers.masking_utils import create_compression_mask

        hf_cache = cache.hf_cache if cache is not None else None
        comp_mask = create_compression_mask(
            config=self._hf_text_config,
            inputs_embeds=x_ref,
            attention_mask=None,
            cache=hf_cache,
            layer_idx=layer_idx,
        )
        return pos_emb, comp_mask

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        if self.config.embed_scale != 1.0:
            x = x * self._embed_scale.to(dtype=x.dtype)
        if self.config.hc_count > 1:
            x = x.repeat(1, 1, self.config.hc_count)
        return x

    def _rotary_for_block(self, blk: BlockExitArkGDNBlock) -> RotaryEmbedding:
        if blk.mixer.is_sliding_only and self.rotary_local is not None:
            return self.rotary_local
        return self.rotary

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = bool(enabled)

    def freeze_backbone(self) -> list[nn.Parameter]:
        """Freeze 100% of pretrained backbone weights; return ONLY trainable side-adapter parameters."""
        prefixes = BlockExitArkGDNLayer.adapter_param_prefixes()
        adapted_ids = {i for i, blk in enumerate(self.layers) if blk.mixer.is_adapted}
        trainable: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            is_adapter = False
            if name.startswith("layers.") and ".mixer." in name:
                parts = name.split(".", 3)
                if len(parts) >= 4 and parts[1].isdigit() and int(parts[1]) in adapted_ids:
                    is_adapter = any(parts[3].startswith(pref) for pref in prefixes)
            p.requires_grad_(is_adapter)
            if is_adapter:
                trainable.append(p)
        return trainable

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract ONLY the lightweight side-adapter tensors (~0.1-2% of model size)."""
        prefixes = BlockExitArkGDNLayer.adapter_param_prefixes()
        adapted_ids = {i for i, blk in enumerate(self.layers) if blk.mixer.is_adapted}
        out: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if k.startswith("layers.") and ".mixer." in k:
                parts = k.split(".", 3)
                if len(parts) >= 4 and parts[1].isdigit() and int(parts[1]) in adapted_ids:
                    if any(parts[3].startswith(pref) for pref in prefixes):
                        out[k] = v.detach().cpu().contiguous()
        return out

    def create_cache(
        self,
        batch_size: int,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        initial_blocks: int = 8,
    ) -> BlockExitArkCache:
        ref = next(self.parameters())
        native_indexed_readers = tuple(
            i
            for i, blk in enumerate(self.layers)
            if blk.mixer.is_kept_reader and blk.mixer.native_teacher_attn is not None
        )
        return BlockExitArkCache(
            self.config,
            batch_size,
            dtype=dtype if dtype is not None else ref.dtype,
            device=device if device is not None else ref.device,
            initial_blocks=initial_blocks,
            hf_text_config=self._hf_text_config,
            native_indexed_reader_layers=native_indexed_readers,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        cache: BlockExitArkCache | None = None,
        routing_policy: RoutingPolicy = "threshold",
        global_kv_budget: float | None = None,
        force_routing: BlockExitForceRouting = "learned",
        last_only: bool = False,
    ) -> torch.Tensor:
        if cache is not None and cache.seq_len > 0:
            T = input_ids.shape[1]
            if T != 1:
                raise ValueError(
                    f"multi-token prefill on non-empty cache is unsupported (offset={cache.seq_len}, T={T})"
                )
            if routing_policy != "threshold":
                raise ValueError(
                    f"Single-token cached decode requires routing_policy='threshold', got {routing_policy!r}"
                )
        x = self._embed(input_ids)
        if force_routing == "all_kv":
            indexed_ref_layer = next(
                (i for i, blk in enumerate(self.layers) if blk.mixer.native_teacher_attn is not None),
                None,
            )
        else:
            indexed_ref_layer = next(
                (
                    i
                    for i, blk in enumerate(self.layers)
                    if blk.mixer.is_kept_reader and blk.mixer.native_teacher_attn is not None
                ),
                None,
            )
        teacher_ctx = (
            self._teacher_indexed_ctx(x, cache=cache, layer_idx=indexed_ref_layer)
            if indexed_ref_layer is not None
            else None
        )
        use_ckpt = self.training and self.gradient_checkpointing and cache is None and torch.is_grad_enabled()
        for blk in self.layers:
            rot = self._rotary_for_block(blk)
            if use_ckpt:
                x = _grad_checkpoint(
                    lambda h, _blk=blk, _rot=rot: _blk(
                        h,
                        rotary=_rot,
                        cache=None,
                        routing_policy=routing_policy,
                        global_kv_budget=global_kv_budget,
                        force_routing=force_routing,
                        input_ids=input_ids,
                        teacher_indexed_ctx=teacher_ctx,
                    ),
                    x,
                    use_reentrant=False,
                )
            else:
                x = blk(
                    x,
                    rotary=rot,
                    cache=cache,
                    routing_policy=routing_policy,
                    global_kv_budget=global_kv_budget,
                    force_routing=force_routing,
                    input_ids=input_ids,
                    teacher_indexed_ctx=teacher_ctx,
                )
        if cache is not None:
            cache.seq_len += input_ids.shape[1]
        if last_only:
            x = x[:, -1:, :]
        x_final = self.final_hc_mixer(x) if self.final_hc_mixer is not None else self.norm(x)
        return self.lm_head(x_final)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        routing_policy: RoutingPolicy = "threshold",
        global_kv_budget: float | None = None,
        force_routing: BlockExitForceRouting = "learned",
    ) -> tuple[torch.Tensor, BlockExitArkCache]:
        """Autoregressive generation backed by BlockExitArkCache.

        `routing_policy` applies to prompt prefill (allowing elastic `"topk"` prefill
        evaluation at any `global_kv_budget`); single-token decode steps always route
        causally via `router_threshold`.
        """
        B = input_ids.shape[0]
        amp_dtype = torch.bfloat16 if input_ids.is_cuda else torch.float32
        cache = self.create_cache(B, dtype=amp_dtype, device=input_ids.device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=input_ids.is_cuda):
            logits = self.forward(
                input_ids,
                cache=cache,
                routing_policy=routing_policy,
                global_kv_budget=global_kv_budget,
                force_routing=force_routing,
                last_only=True,
            )
        next_logits = logits[:, -1, :]
        generated = [input_ids]
        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_tok = torch.multinomial(F.softmax(next_logits.float() / temperature, dim=-1), num_samples=1)
            generated.append(next_tok)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=input_ids.is_cuda):
                logits = self.forward(
                    next_tok,
                    cache=cache,
                    routing_policy="threshold",
                    global_kv_budget=global_kv_budget,
                    force_routing=force_routing,
                )
            next_logits = logits[:, -1, :]
        return torch.cat(generated, dim=1), cache
