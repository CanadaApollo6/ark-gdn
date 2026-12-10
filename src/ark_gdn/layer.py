from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ark_gdn.aux_loss import ark_gdn_router_loss, ark_v1_router_kl_loss
from ark_gdn.cache import PagedArkCache
from ark_gdn.config import ArkGDNConfig
from ark_gdn.gdn_branch import (
    ark_v1_linear_decode_step,
    ark_v1_linear_prefill,
    gdn_decode_step,
    gdn_prefill,
)
from ark_gdn.packed_attn import pack_retained_kv, packed_causal_attention
from ark_gdn.routing import RouterStats, compute_routing

ForceRouting = Literal["learned", "all_kv", "all_recurrent"]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class CausalShortConv1d(nn.Module):
    """Depthwise causal Conv1d + SiLU (width 4) matching Gated DeltaNet / Qwen3-Next."""

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            groups=channels,
            padding=kernel_size - 1,
            bias=True,
        )

    def forward_prefill(
        self, x: torch.Tensor, *, return_state: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: [B, T, C]
        B, T, C = x.shape
        xt = x.transpose(1, 2)  # [B, C, T]
        y = F.silu(self.conv(xt)[..., :T]).transpose(1, 2)
        if not return_state:
            return y, None
        need = self.kernel_size - 1
        if T >= need:
            state = xt[:, :, -need:].contiguous()
        else:
            pad = xt.new_zeros((B, C, need - T))
            state = torch.cat([pad, xt], dim=-1)
        return y, state

    def forward_decode(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 1, C], state: [B, C, K-1]
        xt = x.transpose(1, 2)                           # [B, C, 1]
        window = torch.cat([state, xt], dim=-1)          # [B, C, K]
        w = self.conv.weight.squeeze(1).float()          # [C, K]
        out = (window.float() * w.unsqueeze(0)).sum(dim=-1)
        if self.conv.bias is not None:
            out = out + self.conv.bias.float().unsqueeze(0)
        y = F.silu(out).to(x.dtype).unsqueeze(1)         # [B, 1, C]
        new_state = window[:, :, 1:].contiguous()        # [B, C, K-1]
        return y, new_state


class RotaryEmbedding(nn.Module):
    """Standard half-split RoPE matching Hugging Face Llama / Qwen2 / Qwen3 / Gemma 3."""

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 8_192,
        theta: float = 10_000.0,
        linear_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = float(theta)
        self.linear_factor = float(linear_factor)
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self.register_buffer("_cos", torch.empty(0), persistent=False)
        self.register_buffer("_sin", torch.empty(0), persistent=False)
        self._build_cache(max_position_embeddings, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        # Always recompute inv_freq in FP32 so .to(bfloat16) never degrades long-context RoPE frequencies.
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        t = torch.arange(seq_len, device=device, dtype=torch.float32) / self.linear_factor
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos = emb.cos()
        self._sin = emb.sin()
        self._cached_len = seq_len

    def forward(self, seq_len: int, offset: int = 0, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        need = offset + seq_len
        target_dev = torch.device(device) if device is not None else self.inv_freq.device
        if target_dev.type == "cuda" and target_dev.index is None:
            target_dev = torch.device("cuda", torch.cuda.current_device())
        if need > self._cached_len or self._cos.device != target_dev:
            new_len = max(need, self._cached_len * 2) if need > self._cached_len else max(need, self._cached_len)
            self._build_cache(new_len, target_dev)
        return self._cos[offset:need], self._sin[offset:need]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    c = cos.view(1, -1, 1, rotary_dim).to(x.dtype)
    s = sin.view(1, -1, 1, rotary_dim).to(x.dtype)
    if rotary_dim == x.shape[-1]:
        return (x * c) + (_rotate_half(x) * s)
    x_rot = x[..., :rotary_dim]
    return torch.cat(((x_rot * c) + (_rotate_half(x_rot) * s), x[..., rotary_dim:]), dim=-1)


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, activation: str = "silu") -> None:
        super().__init__()
        if activation not in ("silu", "gelu_pytorch_tanh"):
            raise ValueError(f"Unsupported MLP activation {activation!r}")
        self.activation = activation
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        act = F.gelu(gate, approximate="tanh") if self.activation == "gelu_pytorch_tanh" else F.silu(gate)
        return self.down_proj(act * self.up_proj(x))


@dataclass
class LayerOutput:
    hidden_states: torch.Tensor
    router_scores: torch.Tensor | None = None
    keep_mask: torch.Tensor | None = None
    approx_loss: torch.Tensor | None = None


def _merge_exp_and_gdn(
    o_exp: torch.Tensor,
    lse_exp: torch.Tensor,
    retained_count: torch.Tensor,
    o_gdn: torch.Tensor,
    s_gdn: torch.Tensor,
    mass_scale: torch.Tensor,
    force_routing: ForceRouting = "learned",
) -> torch.Tensor:
    """Merge packed exponential output with GDN readout via length-invariant log-mean-exp gating.

    Subtracting log(n_t) from lse_exp converts log-sum-exp (which grows as log(T)) into
    log-mean-exp: 0.0 under null attention at ANY sequence length T (16 to 1M), and sharply
    positive whenever a retained KV key strongly matches the query.

    Args:
        o_exp:          [B, H_q, T, D]
        lse_exp:        [B, H_q, T] float32 (-inf where retained_count == 0)
        retained_count: [B, H_kv, T] int32 causal retained key count n_t = |R(t)|
        o_gdn:          [B, H_q, T, D]
        s_gdn:          [B, H_q, T] float32 learned query-dependent GDN threshold
        mass_scale:     [H_q] float32 positive temperature on lse_excess
    """
    if force_routing == "all_kv":
        return o_exp
    if force_routing == "all_recurrent":
        return o_gdn

    G = o_exp.shape[1] // retained_count.shape[1]
    n_rep = retained_count.repeat_interleave(G, dim=1)          # [B, H_q, T]
    has_exp = (n_rep > 0) & torch.isfinite(lse_exp)
    log_n = torch.log(n_rep.float().clamp_min(1.0))
    lse_excess = torch.where(has_exp, lse_exp - log_n, torch.zeros_like(lse_exp))

    ms = mass_scale.float().view(1, -1, 1)
    w_exp = torch.where(has_exp, torch.sigmoid(ms * lse_excess - s_gdn.float()), torch.zeros_like(lse_excess))
    w_exp_d = w_exp.unsqueeze(-1)
    merged = w_exp_d * o_exp.float() + (1.0 - w_exp_d) * o_gdn.float()
    return merged.to(o_exp.dtype)


def _merge_by_shared_lse(
    o_exp: torch.Tensor,
    lse_exp: torch.Tensor,
    o_lin: torch.Tensor,
    lse_lin: torch.Tensor,
) -> torch.Tensor:
    """Exact Ark v1 Eq. (12) merge over (log Z_lin, log Z_exp)."""
    m = torch.maximum(lse_exp, lse_lin)
    has = torch.isfinite(m)
    m_safe = torch.where(has, m, torch.zeros_like(m))
    we = torch.where(torch.isfinite(lse_exp), torch.exp(lse_exp - m_safe), torch.zeros_like(m_safe))
    wl = torch.where(torch.isfinite(lse_lin), torch.exp(lse_lin - m_safe), torch.zeros_like(m_safe))
    zt = (we + wl).clamp_min(1e-30)
    out = torch.where(
        has.unsqueeze(-1),
        (we.unsqueeze(-1) * o_exp.float() + wl.unsqueeze(-1) * o_lin.float()) / zt.unsqueeze(-1),
        torch.zeros_like(o_exp.float()),
    )
    return out.to(o_exp.dtype)


class ArkGDNLayer(nn.Module):
    """Unified mixer supporting Ark-GDN (v2), Ark v1, GDN-only, and full softmax attention."""

    def __init__(self, config: ArkGDNConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.mixer_type = config.layer_mixer_type(layer_idx)
        self.pos_encoding = config.pos_encoding

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim

        # Base Q/K/V/O projections (1:1 compatible with HF Llama / Qwen2 / Qwen3 for Path B!)
        self.q_proj = nn.Linear(self.hidden_size, self.q_dim, bias=config.qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=config.qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=config.qkv_bias)
        self.o_proj = nn.Linear(self.q_dim, self.hidden_size, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None

        self.use_output_gate = config.use_output_gate
        self.use_output_norm = config.use_output_norm
        self.g_proj = nn.Linear(self.hidden_size, self.q_dim, bias=False) if self.use_output_gate else None
        self.o_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if self.use_output_norm else None

        self.has_recurrent = self.mixer_type in ("ark_gdn", "ark_v1", "gdn_only")
        self.has_router = self.mixer_type in ("ark_gdn", "ark_v1")
        self.use_gdn_short_conv = (
            config.use_gdn_short_conv and self.mixer_type in ("ark_gdn", "gdn_only")
        )

        if self.has_recurrent:
            r = config.gdn_lora_rank if self.has_router else 0
            if r > 0:
                self.q_rec_lora_a = nn.Linear(self.hidden_size, r, bias=False)
                self.q_rec_lora_b = nn.Linear(r, self.q_dim, bias=False)
                self.k_rec_lora_a = nn.Linear(self.hidden_size, r, bias=False)
                self.k_rec_lora_b = nn.Linear(r, self.kv_dim, bias=False)
                nn.init.zeros_(self.q_rec_lora_b.weight)
                nn.init.zeros_(self.k_rec_lora_b.weight)
            else:
                self.q_rec_lora_a = None
                self.q_rec_lora_b = None
                self.k_rec_lora_a = None
                self.k_rec_lora_b = None

            if self.use_gdn_short_conv:
                self.q_conv = CausalShortConv1d(self.q_dim, kernel_size=config.conv_kernel_size)
                self.k_conv = CausalShortConv1d(self.kv_dim, kernel_size=config.conv_kernel_size)
                self.v_conv = CausalShortConv1d(self.kv_dim, kernel_size=config.conv_kernel_size)
            else:
                self.q_conv = None
                self.k_conv = None
                self.v_conv = None

            self.q_norm_rec = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if (config.qk_norm and self.has_router) else None
            self.k_norm_rec = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if (config.qk_norm and self.has_router) else None

            self.a_proj = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False)
            A = torch.empty(self.num_kv_heads, dtype=torch.float32).uniform_(1.0, 16.0)
            self.A_log = nn.Parameter(torch.log(A))
            dt_min, dt_max = 0.001, 0.1
            dt = torch.exp(torch.rand(self.num_kv_heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias = nn.Parameter(inv_dt)
            self.A_log._no_weight_decay = True
            self.dt_bias._no_weight_decay = True

            if self.mixer_type in ("ark_gdn", "gdn_only"):
                self.b_proj = nn.Linear(self.hidden_size, self.num_kv_heads, bias=True)
                self.gdn_branch_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
                self.exp_branch_norm = (
                    RMSNorm(self.head_dim, eps=config.rms_norm_eps)
                    if (self.mixer_type == "ark_gdn" and self.use_output_norm)
                    else None
                )
            else:
                self.b_proj = None
                self.gdn_branch_norm = None
                self.exp_branch_norm = None

        if self.has_router:
            self.router_proj = nn.Linear(self.hidden_size, self.num_kv_heads, bias=config.router_bias)
            nn.init.normal_(self.router_proj.weight, std=0.02)
            self.router_proj.weight._no_weight_decay = True
            if self.router_proj.bias is not None:
                nn.init.constant_(self.router_proj.bias, config.router_bias_init)
                self.router_proj.bias._no_weight_decay = True
            self.router_stats = RouterStats(self.num_kv_heads)

            if self.mixer_type == "ark_gdn":
                self.mass_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
                nn.init.zeros_(self.mass_proj.weight)
                nn.init.constant_(self.mass_proj.bias, config.init_mass_bias)
                self.raw_mass_scale = nn.Parameter(torch.full((self.num_heads,), 0.54132485, dtype=torch.float32))
                self.raw_mass_scale._no_weight_decay = True
            else:
                self.mass_proj = None
                self.raw_mass_scale = None
        else:
            self.router_proj = None
            self.router_stats = None
            self.mass_proj = None
            self.raw_mass_scale = None

    def _compute_log_decay(self, x: torch.Tensor) -> torch.Tensor:
        a = self.a_proj(x).float()
        return -torch.exp(self.A_log.float()) * F.softplus(a + self.dt_bias.float())

    def _project_rec_qkv(
        self,
        x: torch.Tensor,
        q_base: torch.Tensor,
        k_base: torch.Tensor,
        v_base: torch.Tensor,
        *,
        cache: PagedArkCache | None,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q_r = q_base
        k_r = k_base
        v_r = v_base
        if self.q_rec_lora_a is not None:
            q_r = q_r + self.q_rec_lora_b(self.q_rec_lora_a(x))
            k_r = k_r + self.k_rec_lora_b(self.k_rec_lora_a(x))

        if self.q_conv is not None and self.k_conv is not None and self.v_conv is not None:
            if cache is not None and is_decode:
                cs = cache.conv_states[self.layer_idx]
                assert cs is not None
                q_r, qs = self.q_conv.forward_decode(q_r, cs[0])
                k_r, ks = self.k_conv.forward_decode(k_r, cs[1])
                v_r, vs = self.v_conv.forward_decode(v_r, cs[2])
                cache.conv_states[self.layer_idx] = (qs, ks, vs)
            else:
                ret_st = cache is not None
                q_r, qs = self.q_conv.forward_prefill(q_r, return_state=ret_st)
                k_r, ks = self.k_conv.forward_prefill(k_r, return_state=ret_st)
                v_r, vs = self.v_conv.forward_prefill(v_r, return_state=ret_st)
                if cache is not None:
                    assert qs is not None and ks is not None and vs is not None
                    cache.conv_states[self.layer_idx] = (qs, ks, vs)

        q_r = q_r.view(B, T, self.num_heads, self.head_dim)
        k_r = k_r.view(B, T, self.num_kv_heads, self.head_dim)
        v_r = v_r.view(B, T, self.num_kv_heads, self.head_dim)
        if self.q_norm_rec is not None:
            q_r = self.q_norm_rec(q_r)
            k_r = self.k_norm_rec(k_r)
        elif self.q_norm is not None:
            q_r = self.q_norm(q_r)
            k_r = self.k_norm(k_r)
        return q_r, k_r, v_r

    def _finalize(self, o_bh: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B, H_q, T, D = o_bh.shape
        o = o_bh.transpose(1, 2).contiguous()
        if self.o_norm is not None:
            o = self.o_norm(o)
        if self.g_proj is not None:
            gate = self.g_proj(x).view(B, T, H_q, D)
            o = o * F.silu(gate)
        return self.o_proj(o.reshape(B, T, H_q * D))

    def forward(
        self,
        x: torch.Tensor,
        *,
        rotary: RotaryEmbedding | None = None,
        cache: PagedArkCache | None = None,
        query_idx: torch.Tensor | None = None,
        force_routing: ForceRouting = "learned",
        return_aux: bool = False,
        return_teacher_out: bool = False,
    ) -> LayerOutput | tuple[LayerOutput, torch.Tensor]:
        B, T, _ = x.shape
        offset = cache.seq_len if cache is not None else 0
        if cache is not None and offset > 0 and T != 1:
            raise ValueError(
                f"multi-token prefill on a non-empty cache is unsupported (offset={offset}, T={T})"
            )
        is_decode = cache is not None and T == 1 and offset > 0

        q_raw = self.q_proj(x)
        k_raw = self.k_proj(x)
        v_raw = self.v_proj(x)
        v = v_raw.view(B, T, self.num_kv_heads, self.head_dim)

        q_exp = q_raw.view(B, T, self.num_heads, self.head_dim)
        k_exp = k_raw.view(B, T, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q_exp = self.q_norm(q_exp)
            k_exp = self.k_norm(k_exp)

        if self.pos_encoding == "rope" and rotary is not None:
            cos, sin = rotary(T, offset=offset, device=x.device)
            q_exp = apply_rope(q_exp, cos, sin)
            k_exp = apply_rope(k_exp, cos, sin)

        # ---- Pure full softmax attention baseline ----
        if self.mixer_type == "full_attn":
            if cache is not None:
                kv_layer = cache.kv_layers[self.layer_idx]
                assert kv_layer is not None
                all_keep = torch.ones((B, T, self.num_kv_heads), device=x.device, dtype=torch.bool)
                if not is_decode:
                    packed = pack_retained_kv(k_exp, v, all_keep)
                    o_bh, _ = packed_causal_attention(
                        q_exp.transpose(1, 2), packed.k_pack, packed.v_pack, packed.frontier
                    )
                    kv_layer.append_packed_prefill(packed.k_pack, packed.v_pack, packed.kv_lens)
                else:
                    kv_layer.append_decode_step(k_exp, v, all_keep)
                    o_bh, _ = kv_layer.decode_attention(q_exp.transpose(1, 2))
            else:
                q_bh = q_exp.transpose(1, 2)
                k_bh = k_exp.transpose(1, 2).repeat_interleave(self.num_kv_groups, dim=1)
                v_bh = v.transpose(1, 2).repeat_interleave(self.num_kv_groups, dim=1)
                o_bh = F.scaled_dot_product_attention(q_bh, k_bh, v_bh, is_causal=True)
            out = LayerOutput(self._finalize(o_bh, x))
            return (out, o_bh.detach()) if return_teacher_out else out

        # ---- Pure GDN baseline ----
        if self.mixer_type == "gdn_only":
            q_r, k_r, v_r = self._project_rec_qkv(x, q_raw, k_raw, v_raw, cache=cache, is_decode=is_decode)
            g = self._compute_log_decay(x)
            beta = torch.sigmoid(self.b_proj(x))
            if cache is not None and is_decode:
                st = cache.recurrent_states[self.layer_idx]
                assert isinstance(st, torch.Tensor)
                o_gdn, new_st = gdn_decode_step(
                    q_r, k_r, v_r, g, beta, keep_mask=None, state=st,
                    allow_neg_eigval=self.config.gdn_allow_neg_eigval,
                )
                cache.recurrent_states[self.layer_idx] = new_st
            else:
                init_st = cache.recurrent_states[self.layer_idx] if cache is not None else None
                o_gdn, new_st = gdn_prefill(
                    q_r, k_r, v_r, g, beta, keep_mask=None, initial_state=init_st,
                    output_final_state=(cache is not None),
                    allow_neg_eigval=self.config.gdn_allow_neg_eigval,
                )
                if cache is not None:
                    cache.recurrent_states[self.layer_idx] = new_st
            o_gdn = self.gdn_branch_norm(o_gdn)
            o_bh = o_gdn.transpose(1, 2)
            out = LayerOutput(self._finalize(o_bh, x))
            return (out, o_bh.detach()) if return_teacher_out else out

        # ---- Routed mixers: ark_gdn (v2) or ark_v1 ----
        router_in = x.detach() if self.config.detach_router_inputs else x
        router_logits = self.router_proj(router_in)
        router_scores, keep_mask = compute_routing(router_logits, self.config.router_threshold)
        if force_routing == "all_kv":
            keep_mask = torch.ones_like(keep_mask)
        elif force_routing == "all_recurrent":
            keep_mask = torch.zeros_like(keep_mask)

        if self.router_stats is not None and force_routing == "learned":
            self.router_stats.update(router_scores, keep_mask)

        q_r, k_r, v_r = self._project_rec_qkv(x, q_raw, k_raw, v_raw, cache=cache, is_decode=is_decode)
        log_f = self._compute_log_decay(x)

        use_fox = self.pos_encoding == "fox"
        if use_fox:
            if cache is not None and is_decode:
                prev_cum = cache.cum_log_f[self.layer_idx]
                assert prev_cum is not None
                log_f_cum = prev_cum.unsqueeze(1) + log_f
                cache.cum_log_f[self.layer_idx] = log_f_cum[:, -1]
            else:
                log_f_cum = log_f.cumsum(dim=1)
                if cache is not None:
                    cache.cum_log_f[self.layer_idx] = log_f_cum[:, -1]
        else:
            log_f_cum = None

        # 1. Exponential branch (packed causal attention over keep_mask == True)
        q_exp_bh = q_exp.transpose(1, 2)
        if cache is not None and is_decode:
            kv_layer = cache.kv_layers[self.layer_idx]
            assert kv_layer is not None
            kv_layer.append_decode_step(k_exp, v, keep_mask, log_f_cur=log_f_cum)
            lfq_bh = log_f_cum.transpose(1, 2) if log_f_cum is not None else None
            o_exp_bh, lse_exp = kv_layer.decode_attention(q_exp_bh, log_f_q=lfq_bh)
            retained_count = kv_layer.kv_lens.unsqueeze(-1)  # [B, H_kv, 1]
        else:
            packed = pack_retained_kv(k_exp, v, keep_mask, log_f_cum=log_f_cum)
            lfq_bh = log_f_cum.transpose(1, 2) if log_f_cum is not None else None
            o_exp_bh, lse_exp = packed_causal_attention(
                q_exp_bh, packed.k_pack, packed.v_pack, packed.frontier,
                log_f_q=lfq_bh, log_f_pack=packed.log_f_pack,
            )
            retained_count = packed.frontier                  # [B, H_kv, T]
            if cache is not None:
                kv_layer = cache.kv_layers[self.layer_idx]
                assert kv_layer is not None
                kv_layer.append_packed_prefill(
                    packed.k_pack, packed.v_pack, packed.kv_lens, log_f_pack=packed.log_f_pack
                )

        # 2. Recurrent branch + merge + auxiliary router loss
        approx_loss: torch.Tensor | None = None

        if self.mixer_type == "ark_v1":
            if cache is not None and is_decode:
                st = cache.recurrent_states[self.layer_idx]
                assert isinstance(st, tuple)
                o_lin_bh, lse_lin, new_st = ark_v1_linear_decode_step(q_r, k_r, v_r, log_f, keep_mask, st)
                cache.recurrent_states[self.layer_idx] = new_st
            else:
                init_st = cache.recurrent_states[self.layer_idx] if cache is not None else None
                o_lin_bh, lse_lin, new_st = ark_v1_linear_prefill(
                    q_r, k_r, v_r, log_f, keep_mask,
                    initial_state=init_st, output_final_state=(cache is not None),
                )
                if cache is not None:
                    cache.recurrent_states[self.layer_idx] = new_st

            o_bh = _merge_by_shared_lse(o_exp_bh, lse_exp, o_lin_bh, lse_lin)
            if return_aux and query_idx is not None:
                assert log_f_cum is not None
                approx_loss = ark_v1_router_kl_loss(
                    q_exp_bh, k_exp.transpose(1, 2), q_r.transpose(1, 2), k_r.transpose(1, 2),
                    log_f_cum.transpose(1, 2), router_scores, query_idx,
                    detach_backbone=self.config.detach_router_inputs,
                )
        else:
            beta = torch.sigmoid(self.b_proj(x))
            gdn_mask = keep_mask if self.config.gdn_exclusive_mask else None
            if cache is not None and is_decode:
                st = cache.recurrent_states[self.layer_idx]
                assert isinstance(st, torch.Tensor)
                o_gdn, new_st = gdn_decode_step(
                    q_r, k_r, v_r, log_f, beta, keep_mask=gdn_mask, state=st,
                    allow_neg_eigval=self.config.gdn_allow_neg_eigval,
                )
                cache.recurrent_states[self.layer_idx] = new_st
            else:
                init_st = cache.recurrent_states[self.layer_idx] if cache is not None else None
                o_gdn, new_st = gdn_prefill(
                    q_r, k_r, v_r, log_f, beta, keep_mask=gdn_mask, initial_state=init_st,
                    output_final_state=(cache is not None),
                    allow_neg_eigval=self.config.gdn_allow_neg_eigval,
                )
                if cache is not None:
                    cache.recurrent_states[self.layer_idx] = new_st

            o_gdn_norm = self.gdn_branch_norm(o_gdn)
            o_gdn_bh = o_gdn_norm.transpose(1, 2)
            o_exp_merged = self.exp_branch_norm(o_exp_bh) if self.exp_branch_norm is not None else o_exp_bh
            s_gdn = self.mass_proj(x).transpose(1, 2).float()
            mass_scale = F.softplus(self.raw_mass_scale)

            o_bh = _merge_exp_and_gdn(
                o_exp_merged, lse_exp, retained_count, o_gdn_bh, s_gdn, mass_scale, force_routing=force_routing
            )

            if return_aux and query_idx is not None:
                if self.config.router_loss_mode == "gdn_residual_kl" and self.config.gdn_exclusive_mask:
                    with torch.no_grad():
                        o_gdn_full, _ = gdn_prefill(
                            q_r.detach(), k_r.detach(), v_r.detach(), log_f.detach(), beta.detach(),
                            keep_mask=None, output_final_state=False,
                            allow_neg_eigval=self.config.gdn_allow_neg_eigval,
                        )
                        o_gdn_ref = self.gdn_branch_norm(o_gdn_full).transpose(1, 2)
                else:
                    o_gdn_ref = o_gdn_bh

                lf_bh = log_f_cum.transpose(1, 2) if log_f_cum is not None else None
                approx_loss = ark_gdn_router_loss(
                    q_exp_bh, k_exp.transpose(1, 2), v.transpose(1, 2),
                    o_gdn_ref, router_scores, query_idx,
                    log_f_cum=lf_bh,
                    teacher_norm=self.exp_branch_norm,
                    detach_backbone=self.config.detach_router_inputs,
                )

        out = LayerOutput(
            hidden_states=self._finalize(o_bh, x),
            router_scores=router_scores,
            keep_mask=keep_mask,
            approx_loss=approx_loss,
        )
        return (out, o_bh.detach()) if return_teacher_out else out
