from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import struct
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ark_gdn.aux_loss import sadl_capacity_diagnostics

from ark_gdn.block_exit import (
    BlockExitArkGDNForCausalLM,
    BlockExitArkGDNLayer,
    BlockExitConfig,
    _base_local_sink_attention_prefill,
    _decayed_evicted_count,
    _running_zscore_causal,
    _safe_linear,
)
from ark_gdn.config import ArkGDNConfig
from ark_gdn.gdn_branch import gdn_prefill, integral_gdn_prefill
from ark_gdn.layer import apply_rope
from ark_gdn.model import ArkGDNForCausalLM
from ark_gdn.routing import AdaptiveBudgetController


def _copy_linear(dst: nn.Linear, src: nn.Linear) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight.to(dtype=dst.weight.dtype))
        if dst.bias is not None and src.bias is not None:
            dst.bias.copy_(src.bias.to(dtype=dst.bias.dtype))


_UNIT_OFFSET_RMSNORM_NAMES = (
    "GemmaRMSNorm",
    "Gemma2RMSNorm",
    "Gemma3RMSNorm",
    "Qwen3_5RMSNorm",
    "Qwen3_5MoeRMSNorm",
    "Qwen3NextRMSNorm",
    "Qwen4TextRMSNorm",
    "Qwen4ExpTextRMSNorm",
    "Qwen4MoeTextRMSNorm",
)


def _is_unit_offset_rmsnorm(mod: nn.Module) -> bool:
    """Return True for zero-centered RMSNorm layers that compute `norm(x) * (1 + weight)`."""
    if type(mod).__name__ in _UNIT_OFFSET_RMSNORM_NAMES:
        return True
    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 1 or w.numel() == 0 or w.is_meta or not w.is_floating_point():
        return False
    try:
        with torch.no_grad():
            n = w.numel()
            if n >= 2:
                signs = torch.where((torch.arange(n, device=w.device) & 1) == 0, 1.0, -1.0)
            else:
                signs = torch.ones((1,), device=w.device, dtype=torch.float32)
            x = signs.to(dtype=w.dtype).unsqueeze(0)
            y = mod(x).float().reshape(-1)
            if y.shape != w.shape or not torch.isfinite(y).all():
                return False
            y_signed = y * signs
            wf = w.detach().float()
            eps = float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))
            inv_rms = 1.0 / math.sqrt(1.0 + max(eps, 0.0))
            sel = wf.abs() < 16.0
            if not bool(sel.any().item()):
                return False
            err_plain = (y_signed[sel] - wf[sel] * inv_rms).abs().max().item()
            err_unit = (y_signed[sel] - (1.0 + wf[sel]) * inv_rms).abs().max().item()
            return err_unit < 0.25 and err_unit < err_plain * 0.5
    except Exception:
        return False


def _copy_rmsnorm(dst: nn.Module, src: nn.Module) -> None:
    with torch.no_grad():
        if _is_unit_offset_rmsnorm(src):
            # Keep +1-shifted Gemma RMSNorm weights in FP32 so small offsets near 0 don't quantize in BF16.
            val = (1.0 + src.weight.detach().float()).to(device=dst.weight.device)
            if dst.weight.dtype != torch.float32:
                dst.weight.data = val
            else:
                dst.weight.copy_(val)
        else:
            dst.weight.copy_(src.weight.to(device=dst.weight.device, dtype=dst.weight.dtype))


def _extract_block_exit_rope(hc, head_dim: int) -> tuple[float, float, float | None, int | None]:
    """Validate and extract `(rope_theta, rope_linear_factor, rope_local_theta, rotary_dim)` for Block-Exit conversion.

    Supports:
      - Standard single-RoPE models (Llama / Qwen2 / Qwen3) with `default` or `linear` scaling.
      - Hybrid sliding/global RoPE models (Gemma 3) with `rope_parameters = {'sliding_attention': ..., 'full_attention': ...}`
        or legacy `rope_local_base_freq` + `rope_scaling`.
      - Partial RoPE / text-axis M-RoPE models (Qwen3.5 / Ornith) with `partial_rotary_factor` in `(0, 1]`.
    """
    rope_params = getattr(hc, "rope_parameters", None)
    rope_scaling = getattr(hc, "rope_scaling", None)
    default_partial = getattr(hc, "partial_rotary_factor", None)

    def _resolve_rotary_dim(partial: float | None) -> int | None:
        if partial is None:
            return None
        pf = float(partial)
        if pf <= 0.0 or pf > 1.0 + 1e-6:
            raise ValueError(f"unsupported partial_rotary_factor={partial!r} (expected in (0, 1])")
        if abs(pf - 1.0) <= 1e-6:
            return None
        rdim = int(head_dim * pf)
        if rdim <= 0 or rdim > head_dim or (rdim % 2 != 0):
            raise ValueError(
                f"partial_rotary_factor={partial!r} with head_dim={head_dim} yields invalid rotary_dim={rdim}"
            )
        return rdim

    def _parse_single(
        d: dict, *, allow_linear: bool, fallback_theta: float | None = None
    ) -> tuple[float, float, int | None]:
        partial = d.get("partial_rotary_factor", default_partial)
        rdim = _resolve_rotary_dim(partial)
        rtype = d.get("rope_type") or d.get("type")
        if rtype in (None, "default"):
            factor = 1.0
        elif rtype == "linear" and allow_linear:
            factor = float(d.get("factor", 1.0))
        else:
            raise ValueError(
                f"unsupported HF rope_type={rtype!r} (Block-Exit supports default and linear RoPE)"
            )
        theta = d.get("rope_theta", fallback_theta)
        return float(10_000.0 if theta is None else theta), factor, rdim

    # Gemma 3 transformers 5.x nested per-layer-type rope_parameters
    if isinstance(rope_params, dict) and ("full_attention" in rope_params or "sliding_attention" in rope_params):
        full_cfg = rope_params.get("full_attention")
        if not isinstance(full_cfg, dict):
            raise ValueError("HF rope_parameters missing 'full_attention' entry")
        rope_theta, linear_factor, rotary_dim = _parse_single(
            full_cfg, allow_linear=True, fallback_theta=getattr(hc, "rope_theta", None)
        )
        local_theta: float | None = None
        slide_cfg = rope_params.get("sliding_attention")
        if isinstance(slide_cfg, dict):
            local_theta, _, slide_rdim = _parse_single(
                slide_cfg, allow_linear=False, fallback_theta=getattr(hc, "rope_local_base_freq", None)
            )
            if slide_rdim != rotary_dim:
                raise ValueError(
                    f"mismatched partial rotary_dim between full_attention ({rotary_dim}) and sliding_attention ({slide_rdim})"
                )
        return rope_theta, linear_factor, local_theta, rotary_dim

    # Single-RoPE or legacy transformers 4.x layout
    base_theta = getattr(hc, "rope_theta", None)
    linear_factor = 1.0
    rotary_dim = _resolve_rotary_dim(default_partial)
    for cfg_obj in (rope_scaling, rope_params):
        if isinstance(cfg_obj, dict):
            parsed_theta, parsed_factor, parsed_rdim = _parse_single(
                cfg_obj, allow_linear=True, fallback_theta=base_theta
            )
            base_theta = parsed_theta
            if parsed_factor != 1.0:
                linear_factor = parsed_factor
            if parsed_rdim is not None:
                rotary_dim = parsed_rdim
    local_base = getattr(hc, "rope_local_base_freq", None)
    rope_local_theta = float(local_base) if local_base is not None else None
    return float(10_000.0 if base_theta is None else base_theta), linear_factor, rope_local_theta, rotary_dim


def _check_supported_rope(hc) -> float:
    """Validate that the HF model uses standard unscaled RoPE and return rope_theta."""
    rope_scaling = getattr(hc, "rope_scaling", None)
    rope_params = getattr(hc, "rope_parameters", None)
    for cfg_obj in (rope_scaling, rope_params):
        if isinstance(cfg_obj, dict):
            rtype = cfg_obj.get("rope_type") or cfg_obj.get("type")
            if rtype not in (None, "default"):
                raise ValueError(
                    f"unsupported HF rope_type={rtype!r} (only standard unscaled RoPE is supported; "
                    f"Llama 3.1/3.2 or YaRN scaled RoPE requires matching frequency scaling)"
                )
    rope_theta = getattr(hc, "rope_theta", None)
    if rope_theta is None and isinstance(rope_params, dict):
        rope_theta = rope_params.get("rope_theta")
    return float(10_000.0 if rope_theta is None else rope_theta)


def convert_hf_causal_lm(
    hf_model: nn.Module,
    *,
    target_kv_budget: float = 0.10,
    gdn_lora_rank: int = 32,
    router_loss_mode: str = "gdn_residual_kl",
    use_gdn_short_conv: bool = True,
    kv_block_size: int = 32,
) -> ArkGDNForCausalLM:
    """Convert a pretrained HF Llama / Qwen2 / Qwen3 CausalLM into an ArkGDNForCausalLM.

    Preserves pretrained RoPE Q/K/V/O weights, QK-RMSNorm (if present, e.g. Qwen3),
    RMSNorms, SwiGLU MLPs, embeddings, and lm_head verbatim. Master weights are kept
    in FP32 so AdamW updates are never quantized out under BF16 mixed precision.
    Setting `force_routing="all_kv"` reproduces the teacher model's exact forward pass at step 0.
    """
    hc = hf_model.config
    inner = hf_model.model
    first_attn = inner.layers[0].self_attn
    has_qkv_bias = first_attn.q_proj.bias is not None
    has_qk_norm = hasattr(first_attn, "q_norm") and first_attn.q_norm is not None

    head_dim = getattr(hc, "head_dim", None) or (hc.hidden_size // hc.num_attention_heads)
    rope_theta = _check_supported_rope(hc)

    cfg = ArkGDNConfig(
        vocab_size=int(hc.vocab_size),
        hidden_size=int(hc.hidden_size),
        intermediate_size=int(hc.intermediate_size),
        num_hidden_layers=int(hc.num_hidden_layers),
        num_heads=int(hc.num_attention_heads),
        num_kv_heads=int(getattr(hc, "num_key_value_heads", hc.num_attention_heads)),
        head_dim=int(head_dim),
        max_position_embeddings=int(getattr(hc, "max_position_embeddings", 8_192)),
        rope_theta=float(rope_theta),
        rms_norm_eps=float(getattr(hc, "rms_norm_eps", 1e-6)),
        tie_word_embeddings=bool(getattr(hc, "tie_word_embeddings", False)),
        mixer_type="ark_gdn",
        pos_encoding="rope",
        target_kv_budget=target_kv_budget,
        router_loss_mode=router_loss_mode,  # type: ignore[arg-type]
        qkv_bias=has_qkv_bias,
        qk_norm=has_qk_norm,
        gdn_lora_rank=gdn_lora_rank,
        use_gdn_short_conv=use_gdn_short_conv,
        use_output_gate=False,
        use_output_norm=False,
        kv_block_size=kv_block_size,
    )

    ref_param = next(hf_model.parameters())
    # Keep FP32 master weights on the teacher's device; training stages run under BF16 autocast.
    student = ArkGDNForCausalLM(cfg).to(device=ref_param.device, dtype=torch.float32)

    with torch.no_grad():
        student.embed_tokens.weight.copy_(inner.embed_tokens.weight.float())
        student.norm.weight.copy_(inner.norm.weight.float())
        if not cfg.tie_word_embeddings:
            student.lm_head.weight.copy_(hf_model.lm_head.weight.float())

        for layer_idx, (dst_block, src_layer) in enumerate(zip(student.layers, inner.layers)):
            dst_block.attn_norm.weight.copy_(src_layer.input_layernorm.weight.float())
            dst_block.mlp_norm.weight.copy_(src_layer.post_attention_layernorm.weight.float())
            _copy_linear(dst_block.mlp.gate_proj, src_layer.mlp.gate_proj)
            _copy_linear(dst_block.mlp.up_proj, src_layer.mlp.up_proj)
            _copy_linear(dst_block.mlp.down_proj, src_layer.mlp.down_proj)

            src_attn = src_layer.self_attn
            dst_mix = dst_block.mixer
            _copy_linear(dst_mix.q_proj, src_attn.q_proj)
            _copy_linear(dst_mix.k_proj, src_attn.k_proj)
            _copy_linear(dst_mix.v_proj, src_attn.v_proj)
            _copy_linear(dst_mix.o_proj, src_attn.o_proj)

            if has_qk_norm and dst_mix.q_norm is not None and dst_mix.k_norm is not None:
                dst_mix.q_norm.weight.copy_(src_attn.q_norm.weight.float())
                dst_mix.k_norm.weight.copy_(src_attn.k_norm.weight.float())
                if dst_mix.q_norm_rec is not None and dst_mix.k_norm_rec is not None:
                    dst_mix.q_norm_rec.weight.copy_(src_attn.q_norm.weight.float())
                    dst_mix.k_norm_rec.weight.copy_(src_attn.k_norm.weight.float())

    return student


class _ChunkedLogitKL(torch.autograd.Function):
    """Exact token-mean (or weighted) KL + optional causal CE without materializing full FP32 [B, T, V]."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        ce_targets: torch.Tensor | None,
        norm_token_weights: torch.Tensor | None,
        kl_weight: float,
        ce_weight: float = 1.0,
        kl_denom: float | None = None,
        ce_denom: float | None = None,
        chunk_tokens: int = 256,
    ) -> torch.Tensor:
        s_flat = student_logits.reshape(-1, student_logits.shape[-1])
        t_flat = teacher_logits.reshape(-1, teacher_logits.shape[-1])
        y_flat = ce_targets.reshape(-1) if ce_targets is not None else None
        w_flat = norm_token_weights.reshape(-1).float() if norm_token_weights is not None else None
        n_kl = s_flat.shape[0]
        n_ce = int((y_flat != -100).sum().item()) if y_flat is not None else 0

        eff_kl_denom = 1.0 if w_flat is not None else (float(max(n_kl, 1)) if kl_denom is None else float(kl_denom))
        eff_ce_denom = float(n_ce) if ce_denom is None else float(ce_denom)

        kl_sum = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        ce_sum = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        for start in range(0, n_kl, chunk_tokens):
            end = min(start + chunk_tokens, n_kl)
            log_q = F.log_softmax(s_flat[start:end].float(), dim=-1)
            if kl_weight != 0.0:
                p = F.softmax(t_flat[start:end].float(), dim=-1)
                if w_flat is None:
                    kl_sum = kl_sum + F.kl_div(log_q, p, reduction="sum")
                else:
                    kl_tok = F.kl_div(log_q, p, reduction="none").sum(dim=-1)
                    kl_sum = kl_sum + (kl_tok * w_flat[start:end]).sum()
            if y_flat is not None and n_ce > 0 and ce_weight != 0.0:
                ce_sum = ce_sum + F.nll_loss(log_q, y_flat[start:end], ignore_index=-100, reduction="sum")

        ctx.save_for_backward(student_logits, teacher_logits, ce_targets, norm_token_weights)
        ctx.kl_weight = kl_weight
        ctx.ce_weight = ce_weight
        ctx.eff_kl_denom = eff_kl_denom
        ctx.eff_ce_denom = eff_ce_denom
        ctx.n_ce = n_ce
        ctx.chunk_tokens = chunk_tokens
        total = kl_weight * (kl_sum / eff_kl_denom)
        if y_flat is not None and n_ce > 0 and ce_weight != 0.0:
            total = total + ce_weight * (ce_sum / eff_ce_denom)
        return total

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        student_logits, teacher_logits, ce_targets, norm_token_weights = ctx.saved_tensors
        chunk_tokens = ctx.chunk_tokens
        s_flat = student_logits.reshape(-1, student_logits.shape[-1])
        t_flat = teacher_logits.reshape(-1, teacher_logits.shape[-1])
        y_flat = ce_targets.reshape(-1) if ce_targets is not None else None
        w_flat = norm_token_weights.reshape(-1).float() if norm_token_weights is not None else None
        n_kl = s_flat.shape[0]
        n_ce = ctx.n_ce

        grad_flat = torch.empty_like(s_flat)
        g = grad_output.float()
        kl_scale = g * ctx.kl_weight / ctx.eff_kl_denom
        ce_scale = (g * ctx.ce_weight / ctx.eff_ce_denom) if (n_ce > 0 and ctx.ce_weight != 0.0) else None

        for start in range(0, n_kl, chunk_tokens):
            end = min(start + chunk_tokens, n_kl)
            q = F.softmax(s_flat[start:end].float(), dim=-1)
            if ctx.kl_weight != 0.0:
                p = F.softmax(t_flat[start:end].float(), dim=-1)
                if w_flat is None:
                    grad_c = (q - p) * kl_scale
                else:
                    grad_c = (q - p) * (kl_scale * w_flat[start:end].unsqueeze(-1))
            else:
                grad_c = torch.zeros_like(q)
            if y_flat is not None and ce_scale is not None:
                y_c = y_flat[start:end]
                valid = y_c != -100
                if valid.any():
                    idx = valid.nonzero(as_tuple=True)[0]
                    grad_c[idx] += q[idx] * ce_scale
                    grad_c[idx, y_c[idx]] -= ce_scale
            grad_flat[start:end] = grad_c.to(s_flat.dtype)
        return grad_flat.view_as(student_logits), None, None, None, None, None, None, None, None


def chunked_logit_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    labels: torch.Tensor | None = None,
    kl_weight: float = 1.0,
    ce_weight: float = 1.0,
    token_weights: torch.Tensor | None = None,
    kl_denom: float | None = None,
    ce_denom: float | None = None,
    chunk_tokens: int = 256,
) -> torch.Tensor:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student_logits shape {tuple(student_logits.shape)} != teacher_logits shape {tuple(teacher_logits.shape)}"
        )
    if kl_denom is not None and (not math.isfinite(kl_denom) or kl_denom <= 0.0):
        raise ValueError(f"kl_denom must be finite and > 0, got {kl_denom}")
    if ce_denom is not None and (not math.isfinite(ce_denom) or ce_denom <= 0.0):
        raise ValueError(f"ce_denom must be finite and > 0, got {ce_denom}")
    ce_targets: torch.Tensor | None = None
    if labels is not None:
        if labels.shape != student_logits.shape[:2]:
            raise ValueError(
                f"labels shape {tuple(labels.shape)} != logits prefix shape {tuple(student_logits.shape[:2])}"
            )
        ce_targets = torch.full_like(labels, -100)
        ce_targets[:, :-1] = labels[:, 1:]
    w_normed: torch.Tensor | None = None
    if token_weights is not None:
        if token_weights.shape != student_logits.shape[:2]:
            raise ValueError(
                f"token_weights shape {tuple(token_weights.shape)} != logits prefix shape {tuple(student_logits.shape[:2])}"
            )
        w_f64 = token_weights.detach().to(device=student_logits.device, dtype=torch.float64)
        if not torch.isfinite(w_f64).all() or bool((w_f64 < 0.0).any().item()):
            raise ValueError("token_weights must be finite and non-negative")
        # Normalize in FP64 before FP32 multiply so extreme finite weights (up to 1e38+) never overflow.
        if kl_denom is not None:
            w_normed = (w_f64 / float(kl_denom)).to(dtype=torch.float32)
        else:
            w_max = float(w_f64.max().item()) if w_f64.numel() > 0 else 0.0
            if w_max <= 0.0:
                raise ValueError("token_weights sum must be finite and > 0, got 0.0")
            w_rel = w_f64 / w_max
            w_normed = (w_rel / w_rel.sum()).to(dtype=torch.float32)
    return _ChunkedLogitKL.apply(  # type: ignore[return-value]
        student_logits,
        teacher_logits.detach(),
        ce_targets,
        w_normed,
        float(kl_weight),
        float(ce_weight),
        kl_denom,
        ce_denom,
        chunk_tokens,
    )


@torch.no_grad()
def compute_teacher_tlce_weights(
    full_logits: torch.Tensor,
    local_logits: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    local_window: int,
    threshold: float = 1.0,
    max_weight: float = 5.0,
    chunk_tokens: int = 256,
) -> torch.Tensor:
    """Teacher-TLCE (`arXiv:2611.32969`) per-token KL importance weights.

    Computes the full-vs-local teacher next-token log-probability gain
    `Delta_i = log p_full(y_i | x_{<=i}) - log p_local(y_i | x_{<=i})` in chunks of
    `chunk_tokens` without materializing `[B, T, V]` FP32 intermediates.
    Positions strictly outside the local window (`i >= local_window`, `i < T - 1`) with
    `Delta_i > threshold` receive `w_i = min(exp(Delta_i), max_weight)`; all other positions
    receive `1.0`.
    """
    if full_logits.ndim != 3 or full_logits.shape != local_logits.shape:
        raise ValueError(
            f"full_logits {tuple(full_logits.shape)} and local_logits {tuple(local_logits.shape)} must be matching [B, T, V]"
        )
    if input_ids.shape != full_logits.shape[:2]:
        raise ValueError(
            f"input_ids shape {tuple(input_ids.shape)} != logits prefix shape {tuple(full_logits.shape[:2])}"
        )
    if local_window < 0:
        raise ValueError(f"local_window must be >= 0, got {local_window}")
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"tlce_threshold must be finite and >= 0, got {threshold}")
    if not math.isfinite(max_weight) or max_weight < 1.0:
        raise ValueError(f"tlce_max_weight must be finite and >= 1.0, got {max_weight}")
    if chunk_tokens < 1:
        raise ValueError(f"chunk_tokens must be >= 1, got {chunk_tokens}")

    B, T, _ = full_logits.shape
    out_dtype = torch.float64 if max_weight > 3e38 else torch.float32
    weights = torch.ones((B, T), device=full_logits.device, dtype=out_dtype)
    start_pos = min(local_window, max(T - 1, 0))
    if T <= 1 or start_pos >= T - 1:
        return weights

    log_max_w = math.log(max_weight)
    for t0 in range(start_pos, T - 1, chunk_tokens):
        t1 = min(t0 + chunk_tokens, T - 1)
        targets = input_ids[:, t0 + 1 : t1 + 1].to(device=full_logits.device, dtype=torch.long).unsqueeze(-1)
        lp_full = F.log_softmax(full_logits[:, t0:t1, :].float(), dim=-1).gather(-1, targets).squeeze(-1)
        lp_local = F.log_softmax(local_logits[:, t0:t1, :].float(), dim=-1).gather(-1, targets).squeeze(-1)
        delta = (lp_full - lp_local).double()
        w_chunk = torch.where(
            delta > threshold,
            torch.exp(delta.clamp(max=log_max_w)),
            torch.ones_like(delta),
        ).to(dtype=out_dtype)
        weights[:, t0:t1] = w_chunk
    return weights


def inject_mixed_boundary_repetitions(
    batch_ids: torch.Tensor,
    *,
    ratio: float = 0.10,
    span_len: int = 64,
    min_gap: int = 64,
    sentence_end_ids: tuple[int, ...] = (),
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inject mixed-boundary in-context span repetitions (`arXiv:2611.32969`).

    Does not mutate `batch_ids`. Selects sequences independently with probability `ratio`
    and copies a `span_len`-token span from an earlier offset to a uniformly sampled
    early/mid/late destination `dst_start in [span_len + min_gap, T - span_len]`.
    When `sentence_end_ids` is provided, mixes ~50% sentence-aligned source starts
    (immediately following a token in `sentence_end_ids`) with ~50% arbitrary non-boundary
    source starts so linear/recurrent recall learns both semantic and arbitrary KV boundaries.

    Returns:
        `(augmented_ids, copy_mask)` where `copy_mask[b, pos]` is `True` on injected target spans.
    """
    if batch_ids.ndim != 2 or batch_ids.shape[0] == 0 or batch_ids.shape[1] == 0:
        raise ValueError(f"batch_ids must be a non-empty 2D tensor [B, T], got {tuple(batch_ids.shape)}")
    if not math.isfinite(ratio) or not (0.0 <= ratio <= 1.0):
        raise ValueError(f"ratio must be in [0, 1], got {ratio}")
    if span_len < 1:
        raise ValueError(f"span_len must be >= 1, got {span_len}")
    if min_gap < 0:
        raise ValueError(f"min_gap must be >= 0, got {min_gap}")

    B, T = batch_ids.shape
    out = batch_ids.clone()
    copy_mask = torch.zeros((B, T), device=batch_ids.device, dtype=torch.bool)
    min_dst = span_len + min_gap
    max_dst = T - span_len
    if ratio == 0.0 or max_dst < min_dst:
        return out, copy_mask

    rng_dev = generator.device if generator is not None else torch.device("cpu")
    select_draws = torch.rand(B, device=rng_dev, generator=generator).tolist()
    mode_draws = torch.rand(B, device=rng_dev, generator=generator).tolist()
    end_set = frozenset(int(tid) for tid in sentence_end_ids)

    for b in range(B):
        if select_draws[b] >= ratio:
            continue
        dst_start = int(torch.randint(min_dst, max_dst + 1, (1,), device=rng_dev, generator=generator).item())
        max_src = dst_start - min_gap - span_len

        want_sentence = bool(end_set) and (mode_draws[b] < 0.5)
        src_start: int | None = None
        if end_set and max_src >= 1:
            row_prefix = out[b, :max_src].detach().cpu().tolist()
            sent_starts = [p for p in range(1, max_src + 1) if int(row_prefix[p - 1]) in end_set]
            if want_sentence and sent_starts:
                pick = int(torch.randint(0, len(sent_starts), (1,), device=rng_dev, generator=generator).item())
                src_start = sent_starts[pick]
            elif not want_sentence:
                sent_set = set(sent_starts)
                arb_starts = [p for p in range(0, max_src + 1) if p not in sent_set]
                if arb_starts:
                    pick = int(torch.randint(0, len(arb_starts), (1,), device=rng_dev, generator=generator).item())
                    src_start = arb_starts[pick]

        if src_start is None:
            src_start = int(torch.randint(0, max_src + 1, (1,), device=rng_dev, generator=generator).item())

        out[b, dst_start : dst_start + span_len] = out[b, src_start : src_start + span_len].clone()
        copy_mask[b, dst_start : dst_start + span_len] = True

    return out, copy_mask


_MOE_ROUTER_PARENT_NAMES = frozenset(
    {"mlp", "moe", "block_sparse_moe", "sparse_moe", "feed_forward", "ffn", "shared_moe"}
)
_MOE_ROUTER_LEAF_NAMES = frozenset({"gate", "router"})
_MOE_ROUTER_CLASS_SUFFIXES = ("TopKRouter", "TopkRouter", "MoEGate", "MoeGate", "Router")
_QUANT_MARKERS = (
    "quant_state",
    "qweight",
    "weight_q",
    "scales",
    "qzeros",
    "CB",
    "SCB",
    "quant_type",
    "compress_statistics",
)
_TRANSIENT_BUFFER_LEAVES = frozenset({"_cos", "_sin", "total_tokens", "kept_per_head", "mean_score_sum"})


def _is_unquantized_router_param(p: object) -> bool:
    """Return True iff `p` is a plain unquantized BF16/FP32 `nn.Parameter` (excludes FP16 & quant wrappers)."""
    if type(p) is not nn.Parameter:
        return False
    if any(hasattr(p, attr) for attr in _QUANT_MARKERS):
        return False
    if p.is_meta or p.dtype not in (torch.bfloat16, torch.float32):
        return False
    return True


def find_bf16_moe_router_params(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Return unquantized `bf16`/`fp32` 2D MoE router parameters safe to co-adapt.

    Recognizes both `nn.Linear` MoE gates and HF custom MoE router modules (e.g.
    `Qwen3_5MoeTopKRouter`, `Qwen3MoeTopKRouter`, `Qwen4ExpTextTopKRouter`, `MixtralTopKRouter`).
    Explicitly excludes:
      - Ark-GDN `.mixer.` modules and non-MoE dense MLP blocks (parent must be an MoE container),
      - quantized modules or parameter-level quantized weights (`quant_state`, `qweight`, etc.),
      - unsupported `float16` router parameters (which overflow unscaled AdamW without GradScaler),
      - any router parameter tied to or sharing storage with a non-router frozen backbone parameter.
    Deduplicates returned parameters by parameter identity and storage so shared gates are optimized once.
    """
    # Enumerate duplicate module paths (remove_duplicate=False) so legitimately shared gate modules
    # are discovered at every alias path instead of being falsely rejected as backbone aliases (S2).
    named_mods_list = list(model.named_modules(remove_duplicate=False))
    named_mods = dict(named_mods_list)

    # Build complete identity & storage ownership maps over ALL parameters and buffers (including aliases).
    id_owners: dict[int, set[str]] = {}
    ptr_param_ids: dict[tuple[torch.device, int], set[int]] = {}
    for pname, p in model.named_parameters(remove_duplicate=False):
        id_owners.setdefault(id(p), set()).add(pname)
        if not p.is_meta:
            try:
                st = p.untyped_storage()
                if st.nbytes() > 0:
                    ptr_param_ids.setdefault((p.device, st.data_ptr()), set()).add(id(p))
            except Exception:
                pass

    buffer_ptrs: set[tuple[torch.device, int]] = set()
    for _, buf in model.named_buffers(remove_duplicate=False):
        if not buf.is_meta:
            try:
                st = buf.untyped_storage()
                if st.nbytes() > 0:
                    buffer_ptrs.add((buf.device, st.data_ptr()))
            except Exception:
                pass

    raw_candidates: list[tuple[str, nn.Parameter]] = []
    for mod_name, mod in named_mods_list:
        if not mod_name or ".mixer." in mod_name or mod_name.endswith(".mixer"):
            continue
        parts = mod_name.split(".")
        if len(parts) < 2 or parts[-1] not in _MOE_ROUTER_LEAF_NAMES:
            continue
        if parts[-2] not in _MOE_ROUTER_PARENT_NAMES:
            continue

        parent_name = mod_name.rpartition(".")[0]
        parent = named_mods.get(parent_name)
        if parent is None:
            continue
        parent_cls = type(parent).__name__.lower()
        if not (hasattr(parent, "experts") or ("moe" in parent_cls)):
            continue

        mod_cls = type(mod).__name__
        if type(mod) is not nn.Linear and not mod_cls.endswith(_MOE_ROUTER_CLASS_SUFFIXES):
            continue
        if any(hasattr(mod, attr) for attr in _QUANT_MARKERS):
            continue

        w = getattr(mod, "weight", None)
        if not _is_unquantized_router_param(w) or w.ndim != 2:  # type: ignore[union-attr]
            continue
        raw_candidates.append((f"{mod_name}.weight", w))  # type: ignore[arg-type]

        b = getattr(mod, "bias", None)
        if b is not None and _is_unquantized_router_param(b) and b.ndim == 1:
            raw_candidates.append((f"{mod_name}.bias", b))

    candidate_names = {pname for pname, _ in raw_candidates}
    found: list[tuple[str, nn.Parameter]] = []
    seen_ids: set[int] = set()
    for pname, p in raw_candidates:
        # Reject if the parameter is referenced anywhere outside the validated router candidate set.
        if not id_owners.get(id(p), {pname}).issubset(candidate_names):
            continue
        # Reject if storage overlaps any buffer OR any distinct nn.Parameter object (S2).
        if not p.is_meta:
            try:
                st = p.untyped_storage()
                if st.nbytes() > 0:
                    ptr_key = (p.device, st.data_ptr())
                    if ptr_key in buffer_ptrs:
                        continue
                    if len(ptr_param_ids.get(ptr_key, {id(p)})) > 1:
                        continue
            except Exception:
                continue
        if id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        found.append((pname, p))
    return found


def _normalize_step_tlce_weights(raw_weights: list[torch.Tensor]) -> tuple[list[torch.Tensor], float]:
    """Rescale microbatch TLCE weights in FP64 by global max so FP32 multiply never overflows (S4)."""
    w_f64 = [w.detach().to(device="cpu", dtype=torch.float64) for w in raw_weights]
    g_max = max(float(w.max().item()) for w in w_f64 if w.numel() > 0)
    if not math.isfinite(g_max) or g_max <= 0.0:
        raise ValueError(f"step TLCE weights max must be finite and > 0, got {g_max}")
    rel = [w / g_max for w in w_f64]
    total_rel = sum(float(w.sum().item()) for w in rel)
    return [w.to(dtype=torch.float32) for w in rel], total_rel


def _forward_local_teacher_logits(
    local_teacher: nn.Module | None,
    teacher: nn.Module | None,
    student: BlockExitArkGDNForCausalLM,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Run the matching local-window teacher forward pass, forcing `window_only` on BlockExit models (S6)."""
    if local_teacher is not None:
        if isinstance(local_teacher, BlockExitArkGDNForCausalLM):
            return local_teacher(input_ids, force_routing="window_only").detach()
        return _extract_model_logits(local_teacher(input_ids)).detach()
    if teacher is not None:
        assert isinstance(teacher, BlockExitArkGDNForCausalLM)
        return teacher(input_ids, force_routing="window_only").detach()
    return student(input_ids, force_routing="window_only").detach()


def _resolve_tlce_local_window(
    student: BlockExitArkGDNForCausalLM,
    teacher: nn.Module | None,
    local_teacher: nn.Module | None,
    tlce_local_window: int | None = None,
) -> int:
    if tlce_local_window is not None:
        if tlce_local_window < 0:
            raise ValueError(f"tlce_local_window must be >= 0, got {tlce_local_window}")
        return int(tlce_local_window)
    if isinstance(local_teacher, BlockExitArkGDNForCausalLM):
        return int(local_teacher.config.local_window)
    if isinstance(teacher, BlockExitArkGDNForCausalLM):
        return int(teacher.config.local_window)
    return int(student.config.local_window)


def _extract_model_logits(out: object) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    logits = getattr(out, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    raise TypeError(f"Expected Tensor or output with `.logits`, got {type(out).__name__}")


def _validate_tlce_teacher_pair(
    teacher: nn.Module | None,
    local_teacher: nn.Module | None,
    teacher_tlce: bool,
    tlce_threshold: float,
    tlce_max_weight: float,
) -> None:
    if not teacher_tlce:
        return
    if not math.isfinite(tlce_threshold) or tlce_threshold < 0.0:
        raise ValueError(f"tlce_threshold must be finite and >= 0, got {tlce_threshold}")
    if not math.isfinite(tlce_max_weight) or tlce_max_weight < 1.0:
        raise ValueError(f"tlce_max_weight must be finite and >= 1.0, got {tlce_max_weight}")
    if teacher is not None and local_teacher is None and not isinstance(teacher, BlockExitArkGDNForCausalLM):
        raise ValueError(
            "teacher_tlce=True with an external non-BlockExit teacher requires an explicit matching "
            "`local_teacher` (cannot compare external teacher logits against student window_only logits)"
        )


def _tensor_sha256(t: torch.Tensor) -> str:
    """Bit-exact SHA-256 digest of a tensor's shape, dtype, and raw bytes in bounded CPU chunks."""
    h = hashlib.sha256()
    h.update(f"{tuple(t.shape)}|{t.dtype}|".encode("ascii"))
    flat = t.detach().reshape(-1)
    chunk_elems = 16 * 1024 * 1024
    for start in range(0, flat.numel(), chunk_elems):
        part = flat[start : start + chunk_elems].to(device="cpu").contiguous()
        h.update(part.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _snapshot_frozen_digests(model: nn.Module) -> dict[str, str]:
    """Compute SHA-256 checksums for every frozen parameter (`requires_grad=False`) and weight buffer."""
    digests: dict[str, str] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        if not p.requires_grad:
            digests[f"param:{name}"] = _tensor_sha256(p)
    for name, buf in model.named_buffers(remove_duplicate=False):
        leaf = name.rsplit(".", 1)[-1]
        if buf.numel() == 0 or leaf in _TRANSIENT_BUFFER_LEAVES:
            continue
        digests[f"buffer:{name}"] = _tensor_sha256(buf)
    return digests


@contextmanager
def _with_frozen_router_snapshot(orig_router_state: list[tuple[nn.Parameter, torch.Tensor]]):
    """Temporarily restore original MoE router weights during no-grad teacher passes."""
    if not orig_router_state:
        yield
        return
    saved_live = [(p, p.detach().clone()) for p, _ in orig_router_state]
    with torch.no_grad():
        for p, orig in orig_router_state:
            p.data.copy_(orig)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, live in saved_live:
                p.data.copy_(live)


def _format_sadl_summary(diag: dict[str, float]) -> str:
    parts = [f"k_exc={diag['k_exc']:.3f}", f"cen={diag['centered_energy_fraction']:.3f}"]
    if "k_tr" in diag:
        parts.append(f"k_tr={diag['k_tr']:.3f}")
    if diag.get("dc_collapse_warning", 0.0) > 0.0:
        parts.append("WARN:dc_collapse")
    if diag.get("rank_collapse_warning", 0.0) > 0.0:
        parts.append("WARN:rank_collapse")
    return " ".join(parts)


def _set_trainable(model: ArkGDNForCausalLM, patterns: tuple[str, ...]) -> list[nn.Parameter]:
    model.zero_grad(set_to_none=True)
    params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        keep = any(pat in name for pat in patterns)
        p.requires_grad_(keep)
        if keep:
            params.append(p)
    return params


@dataclass
class DistillStageMetrics:
    stage: str
    steps: int
    start_loss: float
    end_loss: float
    realized_kv_fraction: float
    sadl_history: list[dict[str, float]] = field(default_factory=list)


def stage1_gdn_transfer(
    student: ArkGDNForCausalLM,
    batches: Iterable[torch.Tensor],
    *,
    lr: float = 3e-3,
    max_steps: int = 200,
    amp_dtype: torch.dtype | None = None,
) -> DistillStageMetrics:
    """Stage 1 (MOHAWK/RAD-style attention transfer): train GDN branch to match full softmax per layer.

    Backbone MLPs, embeddings, and base Q/K/V/O stay frozen. Each layer's hidden input is taken
    from the teacher trajectory (student with force_routing='all_kv') so all layers align in parallel.
    """
    params = _set_trainable(
        student,
        (
            "q_rec_lora_",
            "k_rec_lora_",
            "q_conv",
            "k_conv",
            "v_conv",
            "q_norm_rec",
            "k_norm_rec",
            "a_proj",
            "A_log",
            "dt_bias",
            "b_proj",
            "gdn_branch_norm",
        ),
    )
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    student.train()
    device = next(student.parameters()).device
    use_amp = amp_dtype is not None and device.type == "cuda"

    first_loss = 0.0
    last_loss = 0.0
    steps = 0

    for input_ids in batches:
        if steps >= max_steps:
            break
        input_ids = input_ids.to(device)
        opt.zero_grad(set_to_none=True)

        # Collect teacher inputs & attention outputs once under no_grad
        teacher_inputs: list[torch.Tensor] = []
        teacher_attn_outs: list[torch.Tensor] = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            x = student.embed_tokens(input_ids)
            for block in student.layers:
                h_in = block.attn_norm(x)
                teacher_inputs.append(h_in)
                lo = block.mixer(h_in, rotary=student.rotary, force_routing="all_kv")
                teacher_attn_outs.append(lo.hidden_states)
                x = x + lo.hidden_states
                x = x + block.mlp(block.mlp_norm(x))

        # Train every layer's GDN branch (force_routing='all_recurrent') to match teacher attention output
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            layer_losses = []
            for block, h_in, target in zip(student.layers, teacher_inputs, teacher_attn_outs):
                lo_rec = block.mixer(h_in, rotary=student.rotary, force_routing="all_recurrent")
                pred = lo_rec.hidden_states.float()
                tgt = target.float()
                err = (pred - tgt).pow(2).sum(dim=-1)
                norm = tgt.pow(2).sum(dim=-1).clamp_min(1e-4)
                layer_losses.append((err / norm).mean())
            loss = torch.stack(layer_losses).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        val = float(loss.item())
        del teacher_inputs, teacher_attn_outs, layer_losses, loss
        if steps == 0:
            first_loss = val
        last_loss = val
        steps += 1

    student.zero_grad(set_to_none=True)
    return DistillStageMetrics("stage1_gdn_transfer", steps, first_loss, last_loss, realized_kv_fraction=0.0)


def stage2_router_calibration(
    student: ArkGDNForCausalLM,
    batches: Iterable[torch.Tensor],
    *,
    lr: float = 5e-3,
    max_steps: int = 200,
    amp_dtype: torch.dtype | None = None,
) -> DistillStageMetrics:
    """Stage 2: train per-token router + mass gate to hit target_kv_budget while preserving teacher outputs."""
    params = _set_trainable(student, ("router_proj", "mass_proj", "raw_mass_scale"))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ctrl = AdaptiveBudgetController(
        target_linear_fraction=student.config.target_linear_fraction,
        lambda_budget=student.config.budget_lambda_init,
        lr=student.config.budget_lambda_lr,
        lambda_max=student.config.budget_lambda_max,
        ema_momentum=student.config.budget_ema_momentum,
    )
    student.train()
    device = next(student.parameters()).device
    use_amp = amp_dtype is not None and device.type == "cuda"

    first_loss = 0.0
    last_loss = 0.0
    last_kv = 1.0
    steps = 0

    for input_ids in batches:
        if steps >= max_steps:
            break
        input_ids = input_ids.to(device)
        opt.zero_grad(set_to_none=True)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            teacher_logits = student(input_ids, force_routing="all_kv").logits.detach()

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = student(
                input_ids,
                lambda_budget=ctrl.lambda_budget,
                force_routing="learned",
                compute_aux=True,
            )
            kl_logits = chunked_logit_kl(out.logits, teacher_logits)
            loss = kl_logits + (out.total_loss if out.total_loss is not None else 0.0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if out.realized_linear_fraction is not None:
            ctrl.step(out.realized_linear_fraction)
            last_kv = 1.0 - out.realized_linear_fraction

        val = float(loss.item())
        del teacher_logits, out, kl_logits, loss
        if steps == 0:
            first_loss = val
        last_loss = val
        steps += 1

    student.zero_grad(set_to_none=True)
    return DistillStageMetrics("stage2_router_calibration", steps, first_loss, last_loss, realized_kv_fraction=last_kv)


def stage3_e2e_recovery(
    student: ArkGDNForCausalLM,
    batches: Iterable[torch.Tensor],
    *,
    teacher: nn.Module | None = None,
    lr: float = 2e-4,
    max_steps: int = 200,
    unfreeze_mlp: bool = False,
    kl_weight: float = 0.5,
    amp_dtype: torch.dtype | None = None,
) -> DistillStageMetrics:
    """Stage 3: end-to-end KL + CE recovery tuning mixer/GDN/router (optionally MLP).

    Pass the frozen original teacher model as `teacher` so KL targets stay stationary
    while mixer Q/K/V/O weights adapt. Falls back to `student(force_routing='all_kv')`
    only when `teacher` is None.
    """
    if unfreeze_mlp:
        student.zero_grad(set_to_none=True)
        for p in student.parameters():
            p.requires_grad_(True)
    else:
        _set_trainable(student, (".mixer.", ".attn_norm."))

    opt = torch.optim.AdamW(student.param_groups(weight_decay=0.01), lr=lr)
    ctrl = AdaptiveBudgetController(
        target_linear_fraction=student.config.target_linear_fraction,
        lambda_budget=student.config.budget_lambda_init,
        lr=student.config.budget_lambda_lr,
        lambda_max=student.config.budget_lambda_max,
        ema_momentum=student.config.budget_ema_momentum,
    )
    student.train()
    if teacher is not None:
        teacher.eval()
    device = next(student.parameters()).device
    use_amp = amp_dtype is not None and device.type == "cuda"

    first_loss = 0.0
    last_loss = 0.0
    last_kv = 1.0
    steps = 0

    for input_ids in batches:
        if steps >= max_steps:
            break
        input_ids = input_ids.to(device)
        opt.zero_grad(set_to_none=True)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            if teacher is not None:
                teacher_logits = teacher(input_ids).logits.detach()
            else:
                teacher_logits = student(input_ids, force_routing="all_kv").logits.detach()

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = student(
                input_ids,
                lambda_budget=ctrl.lambda_budget,
                force_routing="learned",
                compute_aux=True,
            )
            distill_loss = chunked_logit_kl(
                out.logits, teacher_logits, labels=input_ids, kl_weight=kl_weight
            )
            loss = distill_loss + (out.total_loss if out.total_loss is not None else 0.0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        if out.realized_linear_fraction is not None:
            ctrl.step(out.realized_linear_fraction)
            last_kv = 1.0 - out.realized_linear_fraction

        val = float(loss.item())
        del teacher_logits, out, distill_loss, loss
        if steps == 0:
            first_loss = val
        last_loss = val
        steps += 1

    student.zero_grad(set_to_none=True)
    return DistillStageMetrics("stage3_e2e_recovery", steps, first_loss, last_loss, realized_kv_fraction=last_kv)


def export_for_m3tis(model: ArkGDNForCausalLM, out_dir: str | Path) -> Path:
    """Export Ark-GDN config and weights in clean safetensors format ready for M3TiS ingestion."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    meta = model.config.to_dict()
    meta["architectures"] = ["ArkGDNForCausalLM"]
    meta["model_type"] = "ark_gdn"
    meta["m3tis_export_version"] = 2
    (out_path / "config.json").write_text(json.dumps(meta, indent=2) + "\n")

    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if model.config.tie_word_embeddings and "lm_head.weight" in state and "embed_tokens.weight" in state:
        # Avoid shared-storage safetensors error when tied
        state.pop("lm_head.weight")

    try:
        from safetensors.torch import save_file

        save_file(state, str(out_path / "model.safetensors"))
    except ImportError:
        torch.save(state, out_path / "model.pt")
    return out_path


# ---------------------------------------------------------------------------
# Block-Routed Window-Exit Ark-GDN Frozen-Backbone Side-Adapter (Path B v2)
# ---------------------------------------------------------------------------


def convert_hf_to_block_exit_adapter(
    hf_model: nn.Module,
    *,
    sink_tokens: int = 4,
    local_window: int = 64,
    block_span: int = 16,
    target_global_kv_budget: float = 0.10,
    router_sem_mode: str = "zscore",
    router_sem_scale: float = 0.6,
    router_hnov_scale: float = 0.5,
    gdn_q_lora_rank: int = 64,
    gdn_k_lora_rank: int = 64,
    gdn_v_lora_rank: int = 32,
    kv_block_size: int = 32,
    keep_reader_layers: tuple[int, ...] | list[int] = (),
    use_integral_state: bool = False,
    integral_layers: tuple[int, ...] | list[int] = (),
    router_mlp_rank: int = 0,
    router_prior_count: float = 0.0,
    router_block_carry: float = 0.0,
    allow_neg_eigval: bool = False,
    share_backbone: bool = False,
) -> BlockExitArkGDNForCausalLM:
    """Wrap a pretrained HF Llama / Qwen2 / Qwen3 / Gemma 3 CausalLM with a frozen-backbone Block-Exit Ark-GDN side-adapter.

    100% of pretrained backbone weights stay frozen in `hf_model`'s dtype (e.g. BF16 on CUDA) to
    minimize VRAM and guarantee zero catastrophic forgetting; ONLY the ~0.15-2% trainable side-adapter
    parameters are held in FP32 master precision for exact AdamW updates under BF16 autocast.
    Hybrid sliding/global models (e.g. Gemma 3) keep native sliding layers frozen and O(1), attaching
    the Block-Exit Ark-GDN side-adapter only to global full-attention layers.
    """
    if hasattr(hf_model.config, "text_config") and hasattr(hf_model.model, "language_model"):
        hc = hf_model.config.text_config
        inner = hf_model.model.language_model
    else:
        hc = hf_model.config
        inner = hf_model.model

    if getattr(hc, "attn_logit_softcapping", None) is not None or getattr(hc, "final_logit_softcapping", None) is not None:
        raise ValueError("HF models with attention or final logit softcapping (e.g. Gemma 2) are not supported yet")

    raw_layer_types = getattr(hc, "layer_types", None)
    sliding_window = getattr(hc, "sliding_window", None)
    layer_sliding_windows: list[int | None] | None = None
    cfg_layer_types: list[str] | None = None
    has_native_recurrent = False
    has_indexed_attn = False
    is_indexed_layer: list[bool] = [False] * int(hc.num_hidden_layers)
    first_full_idx = 0
    if raw_layer_types is not None:
        # Qwen4ExpTextConfig uses "indexed_attention" for QSA global layers; map to
        # "full_attention" in BlockExitConfig while preserving native indexed attention for teacher paths.
        is_indexed_layer = [lt == "indexed_attention" for lt in raw_layer_types]
        has_indexed_attn = any(is_indexed_layer)
        ltypes = ["full_attention" if lt == "indexed_attention" else lt for lt in raw_layer_types]
        if len(ltypes) != int(hc.num_hidden_layers):
            raise ValueError(
                f"HF layer_types length ({len(ltypes)}) does not match num_hidden_layers ({hc.num_hidden_layers})"
            )
        valid_ltypes = {"full_attention", "sliding_attention", "linear_attention"}
        bad_ltypes = [lt for lt in ltypes if lt not in valid_ltypes]
        if bad_ltypes:
            raise ValueError(f"Unsupported HF layer_types entries: {sorted(set(bad_ltypes))}")
        full_indices = [i for i, lt in enumerate(ltypes) if lt == "full_attention"]
        if not full_indices:
            raise ValueError("HF model has no full_attention layers to adapt with Block-Exit Ark-GDN")
        first_full_idx = full_indices[0]
        has_native_recurrent = any(lt == "linear_attention" for lt in ltypes)
        if has_native_recurrent:
            cfg_layer_types = ltypes
        if any(lt == "sliding_attention" for lt in ltypes):
            if sliding_window is None:
                raise ValueError("HF config specifies sliding_attention layers but sliding_window is None")
            layer_sliding_windows = [
                int(sliding_window) if lt == "sliding_attention" else None
                for lt in ltypes
            ]

    first_layer = inner.layers[first_full_idx]
    first_attn = first_layer.self_attn
    if first_attn.o_proj.bias is not None:
        raise ValueError("HF models with o_proj bias are not supported yet")
    has_qkv_bias = first_attn.q_proj.bias is not None
    has_qk_norm = hasattr(first_attn, "q_norm") and first_attn.q_norm is not None
    has_hc = hasattr(first_layer, "attn_hyper_connection") and hasattr(first_layer, "mlp_hyper_connection")
    hc_count = int(getattr(hc, "hc_count", 1)) if has_hc else 1
    if has_hc and hc_count < 1:
        raise ValueError(f"Unsupported hc_count={hc_count} on hyper-connection model")
    use_post_norms = (not has_hc) and hasattr(first_layer, "pre_feedforward_layernorm") and hasattr(
        first_layer, "post_feedforward_layernorm"
    )

    head_dim = int(getattr(hc, "head_dim", None) or (hc.hidden_size // hc.num_attention_heads))
    rope_theta, rope_linear_factor, rope_local_theta, rotary_dim = _extract_block_exit_rope(hc, head_dim)

    expected_q_dim = int(hc.num_attention_heads) * head_dim
    q_out_dim = int(getattr(first_attn.q_proj, "out_features", first_attn.q_proj.weight.shape[0]))
    if q_out_dim == expected_q_dim:
        attn_output_gate = False
    elif q_out_dim == 2 * expected_q_dim:
        attn_output_gate = True
    else:
        raise ValueError(
            f"Unexpected q_proj out_features={q_out_dim} (expected {expected_q_dim} or {2 * expected_q_dim})"
        )

    embed_scale = 1.0
    if hasattr(inner.embed_tokens, "scalar_embed_scale"):
        embed_scale = float(inner.embed_tokens.scalar_embed_scale)
    elif hasattr(inner.embed_tokens, "embed_scale"):
        es = inner.embed_tokens.embed_scale
        embed_scale = float(es.item() if isinstance(es, torch.Tensor) else es)

    q_pre_scalar = getattr(hc, "query_pre_attn_scalar", None)
    attn_scale = (float(q_pre_scalar) ** -0.5) if q_pre_scalar is not None else None

    raw_act = getattr(hc, "hidden_activation", None) or getattr(hc, "hidden_act", "silu")
    if raw_act == "silu":
        mlp_activation = "silu"
    elif raw_act in ("gelu_pytorch_tanh", "gelu_new"):
        mlp_activation = "gelu_pytorch_tanh"
    else:
        raise ValueError(f"Unsupported HF MLP activation: {raw_act!r}")

    cfg_tie = bool(
        getattr(hc, "tie_word_embeddings", getattr(hf_model.config, "tie_word_embeddings", False))
    )
    tie_word_embeddings = cfg_tie and (
        hf_model.lm_head.weight.untyped_storage().data_ptr()
        == inner.embed_tokens.weight.untyped_storage().data_ptr()
    )
    intermediate_size = int(
        getattr(hc, "intermediate_size", None) or getattr(hc, "moe_intermediate_size", 0)
    )
    is_moe = not (
        hasattr(first_layer.mlp, "gate_proj")
        and hasattr(first_layer.mlp, "up_proj")
        and hasattr(first_layer.mlp, "down_proj")
    )

    cfg = BlockExitConfig(
        vocab_size=int(hc.vocab_size),
        hidden_size=int(hc.hidden_size),
        intermediate_size=intermediate_size,
        num_hidden_layers=int(hc.num_hidden_layers),
        num_heads=int(hc.num_attention_heads),
        num_kv_heads=int(getattr(hc, "num_key_value_heads", hc.num_attention_heads)),
        head_dim=head_dim,
        max_position_embeddings=int(getattr(hc, "max_position_embeddings", 32_768)),
        rope_theta=float(rope_theta),
        rms_norm_eps=float(getattr(hc, "rms_norm_eps", 1e-6)),
        tie_word_embeddings=tie_word_embeddings,
        qkv_bias=has_qkv_bias,
        qk_norm=has_qk_norm,
        embed_scale=embed_scale,
        attn_scale=attn_scale,
        mlp_activation=mlp_activation,
        use_post_norms=use_post_norms,
        rope_linear_factor=float(rope_linear_factor),
        rope_local_theta=rope_local_theta,
        rotary_dim=rotary_dim,
        attn_output_gate=attn_output_gate,
        layer_types=cfg_layer_types,
        hc_count=hc_count,
        layer_sliding_windows=layer_sliding_windows,
        sink_tokens=sink_tokens,
        local_window=local_window,
        block_span=block_span,
        target_global_kv_budget=target_global_kv_budget,
        router_sem_mode=router_sem_mode,
        router_sem_scale=router_sem_scale,
        router_hnov_scale=router_hnov_scale,
        gdn_q_lora_rank=gdn_q_lora_rank,
        gdn_k_lora_rank=gdn_k_lora_rank,
        gdn_v_lora_rank=gdn_v_lora_rank,
        kv_block_size=kv_block_size,
        keep_reader_layers=keep_reader_layers,  # type: ignore[arg-type]
        use_integral_state=use_integral_state,
        integral_layers=integral_layers,  # type: ignore[arg-type]
        router_mlp_rank=router_mlp_rank,
        router_prior_count=router_prior_count,
        router_block_carry=router_block_carry,
        allow_neg_eigval=allow_neg_eigval,
    )

    ref_param = inner.embed_tokens.weight
    backbone_dtype = ref_param.dtype
    device = ref_param.device
    is_quantized = hasattr(first_attn.q_proj.weight, "quant_state") or type(first_attn.q_proj).__name__ != "Linear"
    reuse_backbone = bool(share_backbone or is_quantized or has_native_recurrent or is_moe or has_hc or has_indexed_attn)

    student = BlockExitArkGDNForCausalLM(cfg, defer_backbone=reuse_backbone).to(device=device, dtype=backbone_dtype)
    student._hf_text_config = hc
    if has_indexed_attn and hasattr(inner, "rotary_emb"):
        student._hf_rotary_emb = inner.rotary_emb

    # Promote ONLY the lightweight trainable side-adapter parameters to FP32 master weights!
    prefixes = BlockExitArkGDNLayer.adapter_param_prefixes()
    for blk in student.layers:
        if not blk.mixer.is_adapted:
            continue
        for name, mod in blk.mixer.named_modules():
            if any(name == pref or name.startswith(pref) for pref in prefixes):
                mod.to(dtype=torch.float32)
        for name, p in blk.mixer.named_parameters(recurse=False):
            if any(name.startswith(pref) for pref in prefixes):
                p.data = p.data.float()

    with torch.no_grad():
        if reuse_backbone:
            # Share embedding weight tensor via plain nn.Embedding so scaled HF embeddings
            # (e.g. Gemma3ScaledWordEmbedding) are never double-scaled by `_embed`.
            emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size, device="meta")
            emb.weight = inner.embed_tokens.weight
            student.embed_tokens = emb
            student.lm_head = hf_model.lm_head
        else:
            student.embed_tokens.weight.copy_(inner.embed_tokens.weight.to(dtype=backbone_dtype))
            if not cfg.tie_word_embeddings:
                student.lm_head.weight.copy_(hf_model.lm_head.weight.to(dtype=backbone_dtype))
        if has_hc:
            if not hasattr(inner, "hyper_connection_mixer"):
                raise ValueError("Hyper-connection HF model missing `hyper_connection_mixer`")
            student.final_hc_mixer = inner.hyper_connection_mixer
        else:
            _copy_rmsnorm(student.norm, inner.norm)

        for layer_idx, (dst_block, src_layer) in enumerate(zip(student.layers, inner.layers)):
            if has_hc:
                dst_block.ple = getattr(src_layer, "ple", None)
                dst_block.attn_hc = src_layer.attn_hyper_connection
                dst_block.mlp_hc = src_layer.mlp_hyper_connection
            else:
                _copy_rmsnorm(dst_block.attn_norm, src_layer.input_layernorm)
                if use_post_norms:
                    assert dst_block.post_attn_norm is not None and dst_block.post_mlp_norm is not None
                    _copy_rmsnorm(dst_block.post_attn_norm, src_layer.post_attention_layernorm)
                    _copy_rmsnorm(dst_block.mlp_norm, src_layer.pre_feedforward_layernorm)
                    _copy_rmsnorm(dst_block.post_mlp_norm, src_layer.post_feedforward_layernorm)
                else:
                    _copy_rmsnorm(dst_block.mlp_norm, src_layer.post_attention_layernorm)

            dst_mix = dst_block.mixer
            if reuse_backbone:
                dst_block.mlp = src_layer.mlp
            else:
                _copy_linear(dst_block.mlp.gate_proj, src_layer.mlp.gate_proj)
                _copy_linear(dst_block.mlp.up_proj, src_layer.mlp.up_proj)
                _copy_linear(dst_block.mlp.down_proj, src_layer.mlp.down_proj)

            if dst_mix.is_native_recurrent:
                dst_mix.native_recurrent = src_layer.linear_attn
                continue

            src_attn = src_layer.self_attn
            if is_indexed_layer[layer_idx]:
                dst_mix.native_teacher_attn = src_attn
            if reuse_backbone:
                dst_mix.q_proj = src_attn.q_proj
                dst_mix.k_proj = src_attn.k_proj
                dst_mix.v_proj = src_attn.v_proj
                dst_mix.o_proj = src_attn.o_proj
            else:
                _copy_linear(dst_mix.q_proj, src_attn.q_proj)
                _copy_linear(dst_mix.k_proj, src_attn.k_proj)
                _copy_linear(dst_mix.v_proj, src_attn.v_proj)
                _copy_linear(dst_mix.o_proj, src_attn.o_proj)

            if has_qk_norm and dst_mix.q_norm is not None and dst_mix.k_norm is not None:
                _copy_rmsnorm(dst_mix.q_norm, src_attn.q_norm)
                _copy_rmsnorm(dst_mix.k_norm, src_attn.k_norm)
                if dst_mix.q_norm_rec is not None and dst_mix.k_norm_rec is not None:
                    _copy_rmsnorm(dst_mix.q_norm_rec, src_attn.q_norm)
                    _copy_rmsnorm(dst_mix.k_norm_rec, src_attn.k_norm)

    student.freeze_backbone()
    return student


def _chunked_value_impact_oracle(
    q_exp: torch.Tensor,
    k_exp: torch.Tensor,
    v_bh: torch.Tensor,
    *,
    sink_tokens: int,
    local_window: int,
    scale: float,
    query_weights: torch.Tensor | None = None,
    value_weighted: bool = True,
    sel_mask: torch.Tensor | None = None,
    chunk_q: int = 256,
) -> torch.Tensor:
    """Compute O(T * chunk_q) max causal oracle importance `[B, H_kv, T]` over queries strictly outside S U W.

    When `value_weighted=True`, multiplies key attention by clamped relative value norm
    `clamp(||v_j||_2 / mean(||v||_2), 0.1, 4.0)` so low-norm quasi-sink punctuation dumps never
    steal global KV slots from high-impact needles and variable bindings. When `query_weights`
    (`[B, T]` float32, e.g. Teacher-TLCE) is provided, weights each query's attention mass so
    recall/retrieval queries dominate the block oracle.
    """
    B, H_q, T, _ = q_exp.shape
    H_kv = k_exp.shape[1]
    G = H_q // H_kv
    device = q_exp.device
    k_rep = k_exp.repeat_interleave(G, dim=1)
    imp_max = torch.zeros((B, H_kv, T), device=device, dtype=torch.float32)

    if query_weights is not None:
        qw = query_weights.to(device=device, dtype=torch.float32)
        if qw.shape[1] == T - 1:
            qw = F.pad(qw, (0, 1), value=1.0)
        elif qw.shape[1] != T:
            raise ValueError(f"query_weights seq len {qw.shape[1]} must match T={T} or T-1={T - 1}")
        qw = qw.clamp_min(0.0)
    else:
        qw = None

    for q0 in range(0, T, chunk_q):
        q1 = min(q0 + chunk_q, T)
        if q1 <= sink_tokens + local_window:
            continue
        q_c = q_exp[:, :, q0:q1, :].float()
        k_c = k_rep[:, :, :q1, :].float()
        q_pos = torch.arange(q0, q1, device=device)
        k_pos = torch.arange(0, q1, device=device)
        dist = q_pos.unsqueeze(1) - k_pos.unsqueeze(0)
        causal_c = dist >= 0
        sc = (torch.matmul(q_c, k_c.transpose(-2, -1)) * scale).masked_fill(~causal_c, -math.inf)
        if sel_mask is not None:
            sc = sc.masked_fill(~sel_mask[:, :, q0:q1, :q1], -math.inf)
        p_c = torch.softmax(sc, dim=-1)
        p_kv_max = p_c.view(B, H_kv, G, q1 - q0, q1).max(dim=2).values
        old_c = (k_pos.unsqueeze(0) >= sink_tokens) & (dist >= local_window)
        p_old = p_kv_max * old_c.unsqueeze(0).unsqueeze(0).float()
        if qw is not None:
            p_old = p_old * qw[:, q0:q1].view(B, 1, q1 - q0, 1)
        chunk_imp = p_old.max(dim=2).values
        imp_max[:, :, :q1] = torch.maximum(imp_max[:, :, :q1], chunk_imp)

    if value_weighted and T > 0:
        v_norm = v_bh.float().norm(dim=-1)
        v_rel = (v_norm / v_norm.mean(dim=-1, keepdim=True).clamp_min(1e-4)).clamp(0.1, 4.0)
        imp_max = imp_max * v_rel
    return imp_max


def _router_ranking_and_bce_loss(
    r_blk: torch.Tensor,
    raw_rp: torch.Tensor,
    imp_blk_score: torch.Tensor,
    oracle_blks: torch.Tensor,
    *,
    tau_0: float,
    pos_w: torch.Tensor,
    listnet_weight: float,
) -> torch.Tensor:
    """Shift/scale-invariant centered BCE + optional ListNet ranking KL over decided blocks."""
    r_mean = r_blk.mean(dim=-1, keepdim=True)
    r_std = r_blk.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-3)
    z_r = (r_blk - r_mean) / r_std
    loss_r = (
        F.binary_cross_entropy_with_logits(2.0 * (z_r - tau_0), oracle_blks.float(), pos_weight=pos_w)
        + 1e-3 * raw_rp.pow(2).mean()
    )
    if listnet_weight > 0.0 and r_blk.shape[-1] >= 2:
        has_sig = imp_blk_score.amax(dim=-1) > 1e-8
        if bool(has_sig.any().item()):
            imp_log = torch.log(imp_blk_score.clamp_min(1e-6))
            imp_mean = imp_log.mean(dim=-1, keepdim=True)
            imp_std = imp_log.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-3)
            imp_z = (imp_log - imp_mean) / imp_std
            p_oracle = torch.softmax(imp_z / 0.5, dim=-1)
            log_p_r = torch.log_softmax(z_r / 0.5, dim=-1)
            kl_per_head = F.kl_div(log_p_r, p_oracle, reduction="none").sum(dim=-1)
            loss_r = loss_r + float(listnet_weight) * kl_per_head[has_sig].mean()
    return loss_r


_CALIBRATED_ROUTER_STAT_SUFFIXES = (
    "router_threshold",
    "router_blk_prior_mean",
    "router_blk_prior_std",
)

_ALL_ROUTER_PARAM_SUBSTRS = (
    "router_proj",
    "router_mlp_",
    "router_stat_weights",
    "router_threshold",
    "router_blk_prior_",
)


def _clamp_router_stat_weights(student: BlockExitArkGDNForCausalLM) -> None:
    with torch.no_grad():
        for blk in student.layers:
            if not blk.mixer.is_adapted:
                continue
            blk.mixer.router_stat_weights[:, 0].clamp_(0.3, 2.0)
            blk.mixer.router_stat_weights[:, 1].clamp_(0.0, 1.5)
            blk.mixer.router_stat_weights[:, 2].clamp_(0.0, 1.5)


def stage1_block_exit_transfer(
    student: BlockExitArkGDNForCausalLM,
    batches: Iterable[torch.Tensor],
    *,
    lr: float = 4e-3,
    max_steps: int = 200,
    amp_dtype: torch.dtype | None = None,
    start_step: int = 0,
    log_every: int = 0,
    sadl_diag_every: int = 0,
    value_weighted_oracle: bool = False,
    router_listnet_weight: float = 0.0,
    on_step_end: Callable[[int, float], None] | None = None,
) -> DistillStageMetrics:
    """Stage 1: O(1)-layer-VRAM parallel per-layer distillation of the Block-Exit Ark-GDN side-adapter.

    Backbone stays 100% frozen. On each layer, directly supervises:
      1. Bounded Block-Exit router against Oracle MAX block importance (or V5 value-weighted impact + ListNet).
      2. Complementary W-delayed signed-V GDN against exact teacher dropped-set output `O_D(t)`.
      3. Exact partition-ratio merge gate against full teacher attention output `O_full(t)`.
    """
    if sadl_diag_every < 0:
        raise ValueError(f"sadl_diag_every must be >= 0, got {sadl_diag_every}")
    if not math.isfinite(router_listnet_weight) or router_listnet_weight < 0.0:
        raise ValueError(f"router_listnet_weight must be finite and >= 0, got {router_listnet_weight}")
    cfg = student.config
    if start_step >= max_steps:
        return DistillStageMetrics(
            "stage1_block_exit_transfer", 0, 0.0, 0.0, realized_kv_fraction=cfg.target_global_kv_budget
        )

    student.freeze_backbone()
    # router_threshold and router_blk_prior_* are calibrated directly in Stage 2, not via AdamW
    train_params = [
        p
        for n, p in student.named_parameters()
        if p.requires_grad and not n.endswith(_CALIBRATED_ROUTER_STAT_SUFFIXES)
    ]
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.0)
    student.train()

    device = next(student.parameters()).device
    use_amp = amp_dtype is not None and device.type == "cuda"
    n_adapted = sum(1 for blk in student.layers if blk.mixer.is_adapted)
    if n_adapted == 0:
        raise ValueError("stage1_block_exit_transfer requires at least one adapted global layer")
    H_q, H_kv, G, D = cfg.num_heads, cfg.num_kv_heads, cfg.num_kv_groups, cfg.head_dim
    S, W, B_span = cfg.sink_tokens, cfg.local_window, cfg.block_span

    first_loss = 0.0
    last_loss = 0.0
    steps = 0
    sadl_history: list[dict[str, float]] = []
    t_start = time.perf_counter()

    for input_ids in itertools.islice(batches, max_steps - start_step):
        input_ids = input_ids.to(device)
        B, T = input_ids.shape
        if T <= S + W:
            raise ValueError(f"stage1_block_exit_transfer requires seq_len T={T} > S+W={S + W}")

        opt.zero_grad(set_to_none=True)
        next_global_step = start_step + steps + 1
        want_sadl = sadl_diag_every > 0 and (next_global_step % sadl_diag_every == 0 or next_global_step == max_steps)
        sadl_pair: tuple[torch.Tensor, torch.Tensor] | None = None

        # Collect exact teacher trajectory once under no_grad
        h_ins: list[torch.Tensor | None] = []
        teacher_ctx = None
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            x = student._embed(input_ids)
            teacher_ctx = student._teacher_indexed_ctx(x, cache=None)
            for blk in student.layers:
                x, h_in = blk.forward_with_pre_attn(
                    x,
                    rotary=student._rotary_for_block(blk),
                    force_routing="all_kv",
                    input_ids=input_ids,
                    teacher_indexed_ctx=teacher_ctx,
                )
                h_ins.append(None if not blk.mixer.is_adapted else h_in.detach())

        pos = torch.arange(T, device=device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        causal = dist >= 0
        sink_2d = pos.unsqueeze(0) < S
        base_2d = causal & (sink_2d | (dist < W))
        old_2d = dist >= W
        cos, sin = student.rotary(T, offset=0, device=device)

        evict_end = T - W
        n_evicted = evict_end - S
        n_decided_blocks = (n_evicted + B_span - 1) // B_span
        decided_end = S + n_decided_blocks * B_span
        k_blks = max(1, int(round(cfg.target_global_kv_budget * n_decided_blocks)))
        k_blks = min(k_blks, n_decided_blocks)
        pos_w = torch.tensor(max((1.0 - cfg.target_global_kv_budget) / max(cfg.target_global_kv_budget, 1e-3), 1.0), device=device)
        tau_arg = max(min(1.0 - 2.0 * cfg.target_global_kv_budget, 0.999), -0.999)
        tau_0 = float(math.sqrt(2.0) * torch.erfinv(torch.tensor(tau_arg)).item())

        step_loss = 0.0
        for blk, h in zip(student.layers, h_ins):
            m = blk.mixer
            if not m.is_adapted or h is None:
                continue
            scale = m.attn_scale
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                with torch.no_grad():
                    q_raw, _ = m._project_q_and_gate(h)
                    k_raw, v_raw = m.k_proj(h), m.v_proj(h)
                    v = v_raw.view(B, T, H_kv, D)
                    k_norope = k_raw.view(B, T, H_kv, D)
                    q_exp = q_raw.view(B, T, H_q, D)
                    if m.q_norm is not None and m.k_norm is not None:
                        q_exp = m.q_norm(q_exp)
                        k_norope = m.k_norm(k_norope)
                    q_exp = apply_rope(q_exp, cos, sin).transpose(1, 2)
                    k_exp = apply_rope(k_norope, cos, sin).transpose(1, 2)
                    v_bh = v.transpose(1, 2)
                    k_rep = k_exp.repeat_interleave(G, dim=1)
                    v_rep = v_bh.repeat_interleave(G, dim=1)

                    scores_dense = (torch.matmul(q_exp.float(), k_rep.float().transpose(-2, -1)) * scale).masked_fill(
                        ~causal, -math.inf
                    )
                    sel_mask: torch.Tensor | None = None
                    if m.native_teacher_attn is not None and teacher_ctx is not None:
                        t_pos_emb, t_comp_mask = teacher_ctx
                        topk_idx = m.native_teacher_attn.indexer(
                            hidden_states=h,
                            position_embeddings=t_pos_emb,
                            attention_mask=t_comp_mask,
                            cache=None,
                        )
                        from transformers.masking_utils import build_selection_mask

                        sel_mask = build_selection_mask(topk_idx, T).unsqueeze(1)
                        scores_teacher = scores_dense.masked_fill(~sel_mask, -math.inf)
                    else:
                        scores_teacher = scores_dense
                    p_full = torch.softmax(scores_teacher, dim=-1)
                    o_full = torch.matmul(p_full, v_rep.float())

                    # Oracle MAX block importance over queries strictly outside Sinks U Local(W)
                    p_kv_max = p_full.view(B, H_kv, G, T, T).max(dim=2).values
                    imp_max = (p_kv_max * (causal & (~base_2d)).unsqueeze(0).unsqueeze(0).float()).max(dim=2).values
                    if value_weighted_oracle:
                        v_norm = v_bh.float().norm(dim=-1)
                        v_rel = (v_norm / v_norm.mean(dim=-1, keepdim=True).clamp_min(1e-4)).clamp(0.1, 4.0)
                        imp_max = imp_max * v_rel
                    imp_blk = imp_max[:, :, S:decided_end].view(B, H_kv, n_decided_blocks, B_span)
                    imp_blk_score = imp_blk.topk(min(2, B_span), dim=-1).values.mean(dim=-1)
                    oracle_blks = torch.zeros((B, H_kv, n_decided_blocks), device=device, dtype=torch.bool)
                    oracle_blks.scatter_(2, imp_blk_score.topk(k_blks, dim=-1).indices, True)

                    # Exact O(T*(S+W)) win_mid matching inference bit-for-bit!
                    _, _, win_mid = _base_local_sink_attention_prefill(
                        q_exp, k_exp, v_bh,
                        sink_tokens=S, local_window=W,
                        win_min_d=cfg.win_min_d, win_obs_w=cfg.win_obs_window,
                        scale=scale,
                    )
                    kn = F.normalize(k_norope[:, S:].transpose(1, 2).float(), dim=-1)
                    kc = kn.cumsum(dim=2)
                    kp = torch.zeros_like(kn)
                    if T - S > 1:
                        kp[:, :, 1:] = F.normalize(kc[:, :, :-1], dim=-1)
                    knov = (1.0 - (kn * kp).sum(dim=-1)).clamp_min(1e-4)
                    knov[:, :, 0] = 1e-4
                    z_knov, _, _, _ = _running_zscore_causal(knov)
                    z_vnorm, _, _, _ = _running_zscore_causal(torch.log(v_bh[:, :, S:].float().norm(dim=-1) + 1e-4))
                    z_wmid, _, _, _ = _running_zscore_causal(torch.log(win_mid[:, :, S:decided_end] + 1e-4))
                    if cfg.router_hnov_scale > 0.0:
                        hn = F.normalize(h[:, S:decided_end].float(), dim=-1)
                        hc = hn.cumsum(dim=1)
                        hp = torch.zeros_like(hn)
                        if decided_end - S > 1:
                            hp[:, 1:] = F.normalize(hc[:, :-1], dim=-1)
                        hnov = (1.0 - (hn * hp).sum(dim=-1)).clamp_min(1e-4)
                        hnov[:, 0] = 1e-4
                        z_hnov, _, _, _ = _running_zscore_causal(hnov.unsqueeze(1))
                        r_hnov: torch.Tensor | float = cfg.router_hnov_scale * z_hnov
                    else:
                        r_hnov = 0.0

                ws = m.router_stat_weights.float()
                raw_rp = m._compute_raw_router_sem(h[:, S:decided_end].detach()).transpose(1, 2)
                if cfg.router_sem_mode == "zscore":
                    z_rp, _, _, _ = _running_zscore_causal(raw_rp)
                    r_sem = cfg.router_sem_scale * z_rp
                else:
                    r_sem = cfg.router_sem_scale * torch.tanh(raw_rp)
                r_tok = (
                    r_sem
                    + ws[:, 0].view(1, H_kv, 1) * z_knov[:, :, : decided_end - S]
                    + ws[:, 1].view(1, H_kv, 1) * z_wmid
                    + ws[:, 2].view(1, H_kv, 1) * z_vnorm[:, :, : decided_end - S]
                    + r_hnov
                )
                r_views = r_tok.view(B, H_kv, n_decided_blocks, B_span)
                k_pool = min(2, B_span)
                r_blk = r_views.topk(k_pool, dim=-1).values.mean(dim=-1)
                if cfg.router_block_carry > 0.0:
                    r_tail = r_views[:, :, :, -k_pool:].amax(dim=-1).clamp_min(0.0)
                    r_blk = r_blk + float(cfg.router_block_carry) * F.pad(r_tail[:, :, :-1], (1, 0), value=0.0)
                # Shift- and scale-invariant centered BCE (+ optional ListNet ranking KL).
                loss_r = _router_ranking_and_bce_loss(
                    r_blk,
                    raw_rp,
                    imp_blk_score,
                    oracle_blks,
                    tau_0=tau_0,
                    pos_w=pos_w,
                    listnet_weight=router_listnet_weight,
                )

                with torch.no_grad():
                    keep_blks = torch.zeros((B, H_kv, n_decided_blocks), device=device, dtype=torch.bool)
                    keep_blks.scatter_(2, r_blk.detach().topk(k_blks, dim=-1).indices, True)
                    exp_keep = keep_blks.unsqueeze(-1).expand(B, H_kv, n_decided_blocks, B_span).reshape(B, H_kv, -1)
                    keep_glob = torch.zeros((B, H_kv, T), device=device, dtype=torch.bool)
                    keep_glob[:, :, S:evict_end] = exp_keep[:, :, :n_evicted]

                    keep_rep = keep_glob.repeat_interleave(G, dim=1).unsqueeze(2)
                    E_mask = base_2d.unsqueeze(0).unsqueeze(0) | (old_2d.unsqueeze(0).unsqueeze(0) & keep_rep)
                    D_mask = causal.unsqueeze(0).unsqueeze(0) & (~E_mask)
                    has_D_mask = D_mask.sum(dim=-1) > 0

                    scores_E = scores_dense.masked_fill(~E_mask, -math.inf)
                    lse_E = torch.logsumexp(scores_E, dim=-1)
                    o_E = torch.matmul(torch.softmax(scores_E, dim=-1), v_rep.float())

                    D_teacher_mask = (D_mask & sel_mask) if sel_mask is not None else D_mask
                    has_D_teacher = D_teacher_mask.sum(dim=-1) > 0
                    scores_D = scores_teacher.masked_fill(~D_teacher_mask, -math.inf)
                    p_D = torch.where(
                        has_D_teacher.unsqueeze(-1),
                        torch.softmax(
                            torch.where(has_D_teacher.unsqueeze(-1), scores_D, torch.zeros_like(scores_D)),
                            dim=-1,
                        ),
                        torch.zeros_like(scores_D),
                    )
                    o_D = torch.matmul(p_D, v_rep.float())

                # Complementary W-delayed signed-V GDN
                q_r, k_r, v_r = m._project_gdn_qkv(h, q_raw, k_raw, v_raw)
                g_raw = m._compute_log_decay(h)
                beta_raw = torch.sigmoid(_safe_linear(m.b_proj, h)).to(h.dtype)
                drop_ev = (~keep_glob[:, :, S:evict_end]).transpose(1, 2)

                k_sh = torch.zeros_like(k_r); k_sh[:, S + W :] = k_r[:, S:evict_end]
                v_sh = torch.zeros_like(v_r); v_sh[:, S + W :] = v_r[:, S:evict_end]
                g_sh = torch.zeros_like(g_raw); g_sh[:, S + W :] = g_raw[:, S:evict_end]
                b_sh = torch.zeros_like(beta_raw); b_sh[:, S + W :] = beta_raw[:, S:evict_end] * drop_ev.to(beta_raw.dtype)
                drop_sh = torch.zeros((B, T, H_kv), device=device, dtype=torch.float32)
                drop_sh[:, S + W :] = drop_ev.to(torch.float32)

                d_eff_bh, _ = _decayed_evicted_count(g_sh.detach(), drop_sh)
                o_int: torch.Tensor | None = None
                if m.has_integral_state:
                    lam_h = torch.sigmoid(m.integral_lambda_logit.float())
                    o_gdn, o_int, _ = integral_gdn_prefill(
                        q_r, k_sh, v_sh, g_sh, b_sh, lam_h, keep_mask=None, allow_neg_eigval=cfg.allow_neg_eigval
                    )
                else:
                    o_gdn, _ = gdn_prefill(
                        q_r, k_sh, v_sh, g_sh, b_sh, keep_mask=None, allow_neg_eigval=cfg.allow_neg_eigval
                    )
                o_rec_bh = o_gdn.transpose(1, 2).float() * m.gdn_scale.float()
                if m.has_integral_state:
                    assert o_int is not None
                    o_int_bh = o_int.transpose(1, 2).float() * m.integral_scale.float()
                    g_int = torch.sigmoid(_safe_linear(m.integral_gate_proj, h)).transpose(1, 2).float()
                    o_rec_bh = (1.0 - g_int.unsqueeze(-1)) * o_rec_bh + g_int.unsqueeze(-1) * o_int_bh

                err_D = (o_rec_bh - o_D).pow(2).sum(dim=-1)
                norm_D = o_D.pow(2).sum(dim=-1).clamp_min(1e-4)
                has_any_D_teacher = bool(has_D_teacher.any().item())
                loss_g = (
                    (err_D[has_D_teacher] / norm_D[has_D_teacher]).mean()
                    if has_any_D_teacher
                    else h.new_zeros((), dtype=torch.float32)
                )

                s_gdn = _safe_linear(m.mass_proj, h).transpose(1, 2).float()
                ms = F.softplus(m.raw_mass_scale).view(1, H_q, 1)
                d_rep = d_eff_bh.repeat_interleave(G, dim=1)
                has_D = d_rep > 1e-6
                log_d = torch.log1p(d_rep.clamp_min(0.0))
                w_E = torch.where(has_D, torch.sigmoid(ms * (lse_E - log_d - s_gdn)), torch.ones_like(lse_E))
                o_merged = w_E.unsqueeze(-1) * o_E + (1.0 - w_E.unsqueeze(-1)) * o_rec_bh
                err_f = (o_merged - o_full).pow(2).sum(dim=-1)
                norm_f = o_full.pow(2).sum(dim=-1).clamp_min(1e-4)
                has_any_D = bool(has_D_mask.any().item())
                loss_o = (err_f[has_D_mask] / norm_f[has_D_mask]).mean() if has_any_D else h.new_zeros((), dtype=torch.float32)

                layer_loss = (0.3 * loss_r + 0.5 * loss_g + 2.0 * loss_o) / n_adapted

            if want_sadl:
                sadl_pair = (
                    o_merged.detach().transpose(1, 2).reshape(-1, H_q * D),
                    o_full.detach().transpose(1, 2).reshape(-1, H_q * D),
                )
            layer_loss.backward()
            step_loss += float(layer_loss.item())
            del scores_dense, scores_teacher, p_full, o_full, o_E, o_D, o_gdn, o_int, o_rec_bh, o_merged, layer_loss

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        # Keep router stat weights bounded on O(1) scale with a gentle key-novelty floor (0.3) so
        # inverted heads can rely on semantic/hidden novelty while OOD passkey heads stay anchored.
        _clamp_router_stat_weights(student)

        del h_ins
        if steps == 0:
            first_loss = step_loss
        last_loss = step_loss
        steps += 1
        global_step = start_step + steps
        sadl_msg = ""
        if want_sadl and sadl_pair is not None:
            diag = sadl_capacity_diagnostics(sadl_pair[0], sadl_pair[1])
            sadl_history.append({"step": float(global_step), **diag})
            sadl_msg = f" | sadl({_format_sadl_summary(diag)})"
            del sadl_pair
        if log_every > 0 and (global_step % log_every == 0 or global_step == max_steps):
            print(
                f"  [Stage 1] step {global_step}/{max_steps} | loss={step_loss:.4f}{sadl_msg} | {time.perf_counter() - t_start:.1f}s",
                flush=True,
            )
        if on_step_end is not None:
            on_step_end(global_step, step_loss)

    student.zero_grad(set_to_none=True)
    return DistillStageMetrics(
        "stage1_block_exit_transfer",
        steps,
        first_loss,
        last_loss,
        realized_kv_fraction=cfg.target_global_kv_budget,
        sadl_history=sadl_history,
    )


def _stage3_router_layer_aux_loss(
    student: BlockExitArkGDNForCausalLM,
    blk: BlockExitArkGDNBlock,
    h: torch.Tensor,
    *,
    query_weights: torch.Tensor | None,
    value_weighted_oracle: bool,
    router_listnet_weight: float,
    teacher_ctx: tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute O(T * chunk_q) auxiliary Teacher-TLCE value-impact router loss on one adapted layer."""
    m = blk.mixer
    cfg = student.config
    B, T, _ = h.shape
    H_q, H_kv, D = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
    S, W, B_span = cfg.sink_tokens, cfg.local_window, cfg.block_span
    device = h.device
    evict_end = T - W
    if evict_end <= S:
        return h.new_zeros((), dtype=torch.float32)

    n_evicted = evict_end - S
    n_decided_blocks = (n_evicted + B_span - 1) // B_span
    decided_end = S + n_decided_blocks * B_span
    k_blks = max(1, int(round(cfg.target_global_kv_budget * n_decided_blocks)))
    k_blks = min(k_blks, n_decided_blocks)
    pos_w = torch.tensor(
        max((1.0 - cfg.target_global_kv_budget) / max(cfg.target_global_kv_budget, 1e-3), 1.0),
        device=device,
    )
    tau_arg = max(min(1.0 - 2.0 * cfg.target_global_kv_budget, 0.999), -0.999)
    tau_0 = float(math.sqrt(2.0) * torch.erfinv(torch.tensor(tau_arg)).item())

    rot = student._rotary_for_block(blk)
    with torch.no_grad():
        cos, sin = rot(T, offset=0, device=device)
        q_raw, _ = m._project_q_and_gate(h)
        k_raw, v_raw = m.k_proj(h), m.v_proj(h)
        v = v_raw.view(B, T, H_kv, D)
        k_norope = k_raw.view(B, T, H_kv, D)
        q_exp = q_raw.view(B, T, H_q, D)
        if m.q_norm is not None and m.k_norm is not None:
            q_exp = m.q_norm(q_exp)
            k_norope = m.k_norm(k_norope)
        q_bh = apply_rope(q_exp, cos, sin).transpose(1, 2)
        k_bh = apply_rope(k_norope, cos, sin).transpose(1, 2)
        v_bh = v.transpose(1, 2)

        sel_mask: torch.Tensor | None = None
        if m.native_teacher_attn is not None and teacher_ctx is not None:
            t_pos_emb, t_comp_mask = teacher_ctx
            topk_idx = m.native_teacher_attn.indexer(
                hidden_states=h,
                position_embeddings=t_pos_emb,
                attention_mask=t_comp_mask,
                cache=None,
            )
            from transformers.masking_utils import build_selection_mask

            sel_mask = build_selection_mask(topk_idx, T).unsqueeze(1)

        imp_max = _chunked_value_impact_oracle(
            q_bh,
            k_bh,
            v_bh,
            sink_tokens=S,
            local_window=W,
            scale=m.attn_scale,
            query_weights=query_weights,
            value_weighted=value_weighted_oracle,
            sel_mask=sel_mask,
        )
        imp_blk = imp_max[:, :, S:decided_end].view(B, H_kv, n_decided_blocks, B_span)
        imp_blk_score = imp_blk.topk(min(2, B_span), dim=-1).values.mean(dim=-1)
        oracle_blks = torch.zeros((B, H_kv, n_decided_blocks), device=device, dtype=torch.bool)
        oracle_blks.scatter_(2, imp_blk_score.topk(k_blks, dim=-1).indices, True)

        _, _, win_mid = _base_local_sink_attention_prefill(
            q_bh,
            k_bh,
            v_bh,
            sink_tokens=S,
            local_window=W,
            win_min_d=cfg.win_min_d,
            win_obs_w=cfg.win_obs_window,
            scale=m.attn_scale,
        )
        kn = F.normalize(k_norope[:, S:decided_end].transpose(1, 2).float(), dim=-1)
        kc = kn.cumsum(dim=2)
        kp = torch.zeros_like(kn)
        if decided_end - S > 1:
            kp[:, :, 1:] = F.normalize(kc[:, :, :-1], dim=-1)
        knov = (1.0 - (kn * kp).sum(dim=-1)).clamp_min(1e-4)
        knov[:, :, 0] = 1e-4
        z_knov, _, _, _ = _running_zscore_causal(knov)
        z_vnorm, _, _, _ = _running_zscore_causal(torch.log(v_bh[:, :, S:decided_end].float().norm(dim=-1) + 1e-4))
        z_wmid, _, _, _ = _running_zscore_causal(torch.log(win_mid[:, :, S:decided_end] + 1e-4))
        if cfg.router_hnov_scale > 0.0:
            hn = F.normalize(h[:, S:decided_end].float(), dim=-1)
            hc = hn.cumsum(dim=1)
            hp = torch.zeros_like(hn)
            if decided_end - S > 1:
                hp[:, 1:] = F.normalize(hc[:, :-1], dim=-1)
            hnov = (1.0 - (hn * hp).sum(dim=-1)).clamp_min(1e-4)
            hnov[:, 0] = 1e-4
            z_hnov, _, _, _ = _running_zscore_causal(hnov.unsqueeze(1))
            r_hnov: torch.Tensor | float = cfg.router_hnov_scale * z_hnov
        else:
            r_hnov = 0.0

    ws = m.router_stat_weights.float()
    raw_rp = m._compute_raw_router_sem(h[:, S:decided_end].detach()).transpose(1, 2)
    if cfg.router_sem_mode == "zscore":
        z_rp, _, _, _ = _running_zscore_causal(raw_rp)
        r_sem = cfg.router_sem_scale * z_rp
    else:
        r_sem = cfg.router_sem_scale * torch.tanh(raw_rp)
    r_tok = (
        r_sem
        + ws[:, 0].view(1, H_kv, 1) * z_knov
        + ws[:, 1].view(1, H_kv, 1) * z_wmid
        + ws[:, 2].view(1, H_kv, 1) * z_vnorm
        + r_hnov
    )
    r_views = r_tok.view(B, H_kv, n_decided_blocks, B_span)
    k_pool = min(2, B_span)
    r_blk = r_views.topk(k_pool, dim=-1).values.mean(dim=-1)
    if cfg.router_block_carry > 0.0:
        r_tail = r_views[:, :, :, -k_pool:].amax(dim=-1).clamp_min(0.0)
        r_blk = r_blk + float(cfg.router_block_carry) * F.pad(r_tail[:, :, :-1], (1, 0), value=0.0)

    return _router_ranking_and_bce_loss(
        r_blk,
        raw_rp,
        imp_blk_score,
        oracle_blks,
        tau_0=tau_0,
        pos_w=pos_w,
        listnet_weight=router_listnet_weight,
    )


def stage3_block_exit_kl_recovery(
    student: BlockExitArkGDNForCausalLM,
    batches: Iterable[torch.Tensor],
    *,
    teacher: nn.Module | None = None,
    local_teacher: nn.Module | None = None,
    lr: float = 1.5e-3,
    max_steps: int = 60,
    grad_accum: int = 4,
    teacher_tlce: bool = False,
    tlce_threshold: float = 1.0,
    tlce_max_weight: float = 5.0,
    router_loss_weight: float = 0.0,
    router_layers_per_step: int = 4,
    value_weighted_oracle: bool = True,
    router_listnet_weight: float = 0.5,
    amp_dtype: torch.dtype | None = None,
    start_step: int = 0,
    log_every: int = 0,
    sadl_diag_every: int = 0,
    on_step_end: Callable[[int, float], None] | None = None,
) -> DistillStageMetrics:
    """Stage 3: Pure-KL end-to-end recovery of the side-adapter (backbone 100% frozen).

    Uses cosine LR decay, exact effective-batch gradient accumulation, and pure teacher KL (`labels=None`)
    so the student recovers the teacher's exact distribution without domain-shift forgetting.
    When `teacher_tlce=True`, weights per-token KL by Teacher-TLCE (`arXiv:2611.32969`).
    When `router_loss_weight > 0.0` (Ark-GDN V5), co-trains the router (`router_proj`, `router_mlp_*`,
    `router_stat_weights`) on a round-robin subset of `router_layers_per_step` adapted layers per
    microbatch using the student's live hidden states and Teacher-TLCE value-impact oracle at `T_stage3`.
    """
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if sadl_diag_every < 0:
        raise ValueError(f"sadl_diag_every must be >= 0, got {sadl_diag_every}")
    if not math.isfinite(router_loss_weight) or router_loss_weight < 0.0:
        raise ValueError(f"router_loss_weight must be finite and >= 0, got {router_loss_weight}")
    if router_layers_per_step < 1:
        raise ValueError(f"router_layers_per_step must be >= 1, got {router_layers_per_step}")
    if not math.isfinite(router_listnet_weight) or router_listnet_weight < 0.0:
        raise ValueError(f"router_listnet_weight must be finite and >= 0, got {router_listnet_weight}")
    _validate_tlce_teacher_pair(teacher, local_teacher, teacher_tlce, tlce_threshold, tlce_max_weight)
    if start_step >= max_steps:
        return DistillStageMetrics(
            "stage3_block_exit_kl_recovery",
            0,
            0.0,
            0.0,
            realized_kv_fraction=student.config.target_global_kv_budget,
        )

    student.freeze_backbone()
    train_router_s3 = router_loss_weight > 0.0
    gdn_params: list[nn.Parameter] = []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(_CALIBRATED_ROUTER_STAT_SUFFIXES):
            p.requires_grad_(False)
        elif (not train_router_s3) and any(k in name for k in _ALL_ROUTER_PARAM_SUBSTRS):
            p.requires_grad_(False)
        else:
            gdn_params.append(p)

    adapted_layer_ids = [i for i, blk in enumerate(student.layers) if blk.mixer.is_adapted]
    if adapted_layer_ids:
        n_pick_init = min(router_layers_per_step, len(adapted_layer_ids))
        router_cursor = (start_step * grad_accum * n_pick_init) % len(adapted_layer_ids)
    else:
        router_cursor = 0

    opt = torch.optim.AdamW(gdn_params, lr=lr, weight_decay=0.0)
    student.train()
    if teacher is not None:
        teacher.eval()
    if local_teacher is not None:
        local_teacher.eval()

    device = next(student.parameters()).device
    use_amp = amp_dtype is not None and device.type == "cuda"
    batch_iter = iter(batches)
    norm_mod = student.final_hc_mixer if student.final_hc_mixer is not None else student.norm

    first_loss = 0.0
    last_loss = 0.0
    steps = 0
    sadl_history: list[dict[str, float]] = []
    t_start = time.perf_counter()

    for step in range(start_step + 1, max_steps + 1):
        step_batches: list[torch.Tensor] = []
        for _ in range(grad_accum):
            try:
                step_batches.append(next(batch_iter))
            except StopIteration:
                break
        if not step_batches:
            break

        lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(max_steps, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        want_sadl = sadl_diag_every > 0 and (step % sadl_diag_every == 0 or step == max_steps)
        sadl_captured: dict[str, torch.Tensor] = {}
        capture_mode = [""]

        def _capture_hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            mode = capture_mode[0]
            if mode:
                sadl_captured[mode] = out.detach()

        total_unweighted_tokens = float(sum(b.numel() for b in step_batches))
        tlce_window = _resolve_tlce_local_window(student, teacher, local_teacher)

        # For multi-microbatch Teacher-TLCE, precompute and FP64-normalize weights across the full
        # step before backward so extreme weights (up to 1e38+) never overflow FP32 (S4).
        precomputed_tlce: list[torch.Tensor] | None = None
        precomputed_tlce_denom: float | None = None
        if teacher_tlce and len(step_batches) > 1:
            raw_ws: list[torch.Tensor] = []
            for raw_ids in step_batches:
                inp_d = raw_ids.to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if teacher is not None:
                        if isinstance(teacher, BlockExitArkGDNForCausalLM):
                            t_l = teacher(inp_d, force_routing="all_kv").detach()
                        else:
                            t_l = _extract_model_logits(teacher(inp_d)).detach()
                    else:
                        t_l = student(inp_d, force_routing="all_kv").detach()
                    loc_l = _forward_local_teacher_logits(local_teacher, teacher, student, inp_d)
                    raw_ws.append(
                        compute_teacher_tlce_weights(
                            t_l,
                            loc_l,
                            inp_d,
                            local_window=tlce_window,
                            threshold=tlce_threshold,
                            max_weight=tlce_max_weight,
                        )
                    )
                    del t_l, loc_l
            precomputed_tlce, precomputed_tlce_denom = _normalize_step_tlce_weights(raw_ws)
            del raw_ws

        acc_kl = 0.0
        any_backward = False
        hook_handle = norm_mod.register_forward_hook(_capture_hook) if want_sadl else None
        try:
            for micro_idx, raw_ids in enumerate(step_batches):
                input_ids = raw_ids.to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if teacher is not None:
                        if isinstance(teacher, BlockExitArkGDNForCausalLM):
                            t_logits = teacher(input_ids, force_routing="all_kv").detach()
                        else:
                            t_logits = _extract_model_logits(teacher(input_ids)).detach()
                    else:
                        capture_mode[0] = "teacher" if (want_sadl and micro_idx == 0) else ""
                        t_logits = student(input_ids, force_routing="all_kv").detach()
                        capture_mode[0] = ""
                    if teacher_tlce:
                        if precomputed_tlce is not None:
                            token_weights: torch.Tensor | None = precomputed_tlce[micro_idx].to(device)
                        else:
                            local_logits = _forward_local_teacher_logits(local_teacher, teacher, student, input_ids)
                            token_weights = compute_teacher_tlce_weights(
                                t_logits,
                                local_logits,
                                input_ids,
                                local_window=tlce_window,
                                threshold=tlce_threshold,
                                max_weight=tlce_max_weight,
                            )
                            del local_logits
                    else:
                        token_weights = None
                router_captured: dict[int, torch.Tensor] = {}
                router_handles: list[object] = []
                sel_router_layers: list[int] = []
                if train_router_s3 and adapted_layer_ids:
                    n_pick = min(router_layers_per_step, len(adapted_layer_ids))
                    for k_pick in range(n_pick):
                        lid = adapted_layer_ids[(router_cursor + k_pick) % len(adapted_layer_ids)]
                        sel_router_layers.append(lid)
                    router_cursor = (router_cursor + n_pick) % len(adapted_layer_ids)
                    for lid in sel_router_layers:
                        def _make_r_hook(_lid: int):
                            def _r_pre_hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                                if _lid not in router_captured and inp:
                                    router_captured[_lid] = inp[0].detach()
                            return _r_pre_hook
                        router_handles.append(
                            student.layers[lid].mixer.register_forward_pre_hook(_make_r_hook(lid))
                        )
                try:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        capture_mode[0] = "student" if (want_sadl and micro_idx == 0) else ""
                        s_logits = student(input_ids, routing_policy="topk", force_routing="learned")
                        capture_mode[0] = ""
                        kl_den = precomputed_tlce_denom if teacher_tlce else total_unweighted_tokens
                        loss = chunked_logit_kl(
                            s_logits,
                            t_logits,
                            labels=None,
                            kl_weight=1.0,
                            token_weights=token_weights,
                            kl_denom=kl_den,
                        )
                    if loss.requires_grad:
                        loss.backward()
                        any_backward = True
                    acc_kl += float(loss.item())
                finally:
                    for rh in router_handles:
                        rh.remove()  # type: ignore[attr-defined]
                del t_logits, s_logits, loss

                if router_captured:
                    need_tctx = any(
                        student.layers[lid].mixer.native_teacher_attn is not None
                        for lid in sel_router_layers
                        if lid in router_captured
                    )
                    s3_tctx = None
                    if need_tctx:
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            s3_tctx = student._teacher_indexed_ctx(student._embed(input_ids), cache=None)
                    n_micro = max(len(step_batches), 1)
                    n_cap = max(len(router_captured), 1)
                    r_scale = float(router_loss_weight) / float(n_micro * n_cap)
                    for lid in sel_router_layers:
                        h_cap = router_captured.pop(lid, None)
                        if h_cap is None:
                            continue
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            r_loss = _stage3_router_layer_aux_loss(
                                student,
                                student.layers[lid],
                                h_cap,
                                query_weights=token_weights,
                                value_weighted_oracle=value_weighted_oracle,
                                router_listnet_weight=router_listnet_weight,
                                teacher_ctx=s3_tctx,
                            )
                            r_scaled = r_scale * r_loss
                        if r_scaled.requires_grad:
                            r_scaled.backward()
                            any_backward = True
                        del h_cap, r_loss, r_scaled
                    del s3_tctx
                del token_weights
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        if any_backward and any(p.grad is not None for p in gdn_params):
            torch.nn.utils.clip_grad_norm_(gdn_params, 1.0)
            opt.step()
            if train_router_s3:
                _clamp_router_stat_weights(student)

        if steps == 0:
            first_loss = acc_kl
        last_loss = acc_kl
        steps += 1
        sadl_msg = ""
        if want_sadl and "student" in sadl_captured:
            diag = sadl_capacity_diagnostics(sadl_captured["student"], sadl_captured.get("teacher"))
            sadl_history.append({"step": float(step), **diag})
            sadl_msg = f" | sadl({_format_sadl_summary(diag)})"
        if log_every > 0 and (step % log_every == 0 or step == max_steps):
            print(
                f"  [Stage 3] step {step}/{max_steps} | teacher_kl={acc_kl:.4f} | lr={lr_now:.2e}{sadl_msg} | {time.perf_counter() - t_start:.1f}s",
                flush=True,
            )
        if on_step_end is not None:
            on_step_end(step, acc_kl)

    student.zero_grad(set_to_none=True)
    return DistillStageMetrics(
        "stage3_block_exit_kl_recovery",
        steps,
        first_loss,
        last_loss,
        realized_kv_fraction=student.config.target_global_kv_budget,
        sadl_history=sadl_history,
    )


def stage3b_kl_anchored_sft(
    student: BlockExitArkGDNForCausalLM,
    batches: Iterable[torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
    *,
    teacher: nn.Module | None = None,
    local_teacher: nn.Module | None = None,
    lr: float = 5e-4,
    moe_router_lr: float | None = None,
    max_steps: int = 60,
    grad_accum: int = 4,
    kl_weight: float = 1.0,
    ce_weight: float = 1.0,
    unfreeze_moe_routers: bool = False,
    orig_moe_router_state: dict[str, torch.Tensor] | None = None,
    teacher_tlce: bool = False,
    tlce_threshold: float = 1.0,
    tlce_max_weight: float = 5.0,
    verify_frozen_checksums: bool = True,
    amp_dtype: torch.dtype | None = None,
    start_step: int = 0,
    log_every: int = 0,
    sadl_diag_every: int = 0,
    on_step_end: Callable[[int, float], None] | None = None,
) -> DistillStageMetrics:
    """Stage 3b: KL-anchored multi-domain SFT (`arXiv:2612.10105`) with optional BF16 MoE router co-adaptation.

    Minimizes `ce_weight * L_CE(s_logits, labels) + kl_weight * KL(p_teacher || p_student)`
    (with optional Teacher-TLCE KL weighting) normalized exactly across the effective accumulated batch
    (S4). Accepts either raw `input_ids` tensors (causal next-token SFT on all tokens) or
    `(input_ids, labels)` tuples (with `-100` prompt masking).

    When `unfreeze_moe_routers=True`, unfreezes ONLY unquantized BF16/FP32 2D MoE router weights
    (`find_bf16_moe_router_params`), excluding tied/shared frozen weights, quantized modules/params,
    and FP16 weights. When `teacher is None`, snapshots original MoE router weights so teacher
    (`all_kv`) and TLCE local (`window_only`) targets stay anchored to the immutable original model.
    When `verify_frozen_checksums=True`, verifies bit-exact SHA-256 invariance of every frozen
    backbone parameter and quantized expert buffer in a `finally:` guard.
    """
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if not math.isfinite(kl_weight) or kl_weight < 0.0:
        raise ValueError(f"kl_weight must be finite and >= 0, got {kl_weight}")
    if not math.isfinite(ce_weight) or ce_weight < 0.0:
        raise ValueError(f"ce_weight must be finite and >= 0, got {ce_weight}")
    if sadl_diag_every < 0:
        raise ValueError(f"sadl_diag_every must be >= 0, got {sadl_diag_every}")
    _validate_tlce_teacher_pair(teacher, local_teacher, teacher_tlce, tlce_threshold, tlce_max_weight)
    if start_step >= max_steps:
        return DistillStageMetrics(
            "stage3b_kl_anchored_sft",
            0,
            0.0,
            0.0,
            realized_kv_fraction=student.config.target_global_kv_budget,
        )

    student.freeze_backbone()
    gdn_params: list[nn.Parameter] = []
    seen_train_ids: set[int] = set()
    for name, p in student.named_parameters():
        if p.requires_grad and any(k in name for k in _ALL_ROUTER_PARAM_SUBSTRS):
            p.requires_grad_(False)
        elif p.requires_grad and id(p) not in seen_train_ids:
            seen_train_ids.add(id(p))
            gdn_params.append(p)

    moe_router_params: list[nn.Parameter] = []
    orig_router_state: list[tuple[nn.Parameter, torch.Tensor]] = []
    if unfreeze_moe_routers or orig_moe_router_state:
        discovered_routers = find_bf16_moe_router_params(student)
        if orig_moe_router_state is not None:
            discovered_names = {pname for pname, _ in discovered_routers}
            missing_r = sorted(discovered_names - set(orig_moe_router_state.keys()))
            extra_r = sorted(set(orig_moe_router_state.keys()) - discovered_names)
            if missing_r or extra_r:
                raise ValueError(
                    f"orig_moe_router_state keys mismatch: missing={missing_r[:5]}, unexpected={extra_r[:5]}"
                )
        for pname, p in discovered_routers:
            if orig_moe_router_state is not None:
                orig_t = orig_moe_router_state[pname]
                if tuple(orig_t.shape) != tuple(p.shape):
                    raise ValueError(
                        f"orig_moe_router_state[{pname!r}] shape {tuple(orig_t.shape)} != param shape {tuple(p.shape)}"
                    )
                anchor_t = orig_t.detach().to(device=p.device, dtype=p.dtype).clone()
            else:
                anchor_t = p.detach().clone()
            orig_router_state.append((p, anchor_t))
            if unfreeze_moe_routers and id(p) not in seen_train_ids:
                p.requires_grad_(True)
                seen_train_ids.add(id(p))
                moe_router_params.append(p)

    all_train_params = gdn_params + moe_router_params
    if not all_train_params:
        raise ValueError("stage3b_kl_anchored_sft has no trainable parameters")

    before_digests = _snapshot_frozen_digests(student) if verify_frozen_checksums else None

    router_lr = lr if moe_router_lr is None else moe_router_lr
    param_groups: list[dict[str, object]] = []
    if gdn_params:
        param_groups.append({"params": gdn_params, "lr": lr, "base_lr": lr})
    if moe_router_params:
        param_groups.append({"params": moe_router_params, "lr": router_lr, "base_lr": router_lr})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    student.train()
    if teacher is not None:
        teacher.eval()
    if local_teacher is not None:
        local_teacher.eval()

    device = next(student.parameters()).device
    use_amp = amp_dtype is not None and device.type == "cuda"
    batch_iter = iter(batches)
    norm_mod = student.final_hc_mixer if student.final_hc_mixer is not None else student.norm

    first_loss = 0.0
    last_loss = 0.0
    steps = 0
    opt_steps = 0
    sadl_history: list[dict[str, float]] = []
    t_start = time.perf_counter()

    def _compute_teacher_and_local_logits(
        inp: torch.Tensor, capture_teacher: bool, capture_mode_ref: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            with _with_frozen_router_snapshot(orig_router_state):
                if teacher is not None:
                    if isinstance(teacher, BlockExitArkGDNForCausalLM):
                        t_l = teacher(inp, force_routing="all_kv").detach()
                    else:
                        t_l = _extract_model_logits(teacher(inp)).detach()
                else:
                    capture_mode_ref[0] = "teacher" if capture_teacher else ""
                    t_l = student(inp, force_routing="all_kv").detach()
                    capture_mode_ref[0] = ""
                if teacher_tlce and kl_weight > 0.0:
                    loc_l: torch.Tensor | None = _forward_local_teacher_logits(local_teacher, teacher, student, inp)
                else:
                    loc_l = None
        return t_l, loc_l

    try:
        for step in range(start_step + 1, max_steps + 1):
            step_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for _ in range(grad_accum):
                try:
                    batch = next(batch_iter)
                except StopIteration:
                    break
                if isinstance(batch, (tuple, list)):
                    if len(batch) != 2:
                        raise ValueError(f"expected (input_ids, labels) pair, got tuple of len {len(batch)}")
                    inp_cpu, lbl_cpu = batch[0], batch[1]
                else:
                    inp_cpu = batch
                    lbl_cpu = batch
                if lbl_cpu.shape != inp_cpu.shape:
                    raise ValueError(
                        f"labels shape {tuple(lbl_cpu.shape)} != input_ids shape {tuple(inp_cpu.shape)}"
                    )
                step_pairs.append((inp_cpu, lbl_cpu))
            if not step_pairs:
                break

            decay = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(max_steps, 1)))
            for pg in opt.param_groups:
                pg["lr"] = float(pg["base_lr"]) * decay
            opt.zero_grad(set_to_none=True)

            total_ce_tokens = sum(
                int((lbl[:, 1:] != -100).sum().item()) if lbl.shape[1] > 1 else 0
                for _, lbl in step_pairs
            )
            has_ce_signal = ce_weight > 0.0 and total_ce_tokens > 0
            has_kl_signal = kl_weight > 0.0

            # Skip all-masked CE-only optimizer steps so Adam momentum never mutates weights (S5).
            if not has_ce_signal and not has_kl_signal:
                if steps == 0:
                    first_loss = 0.0
                last_loss = 0.0
                steps += 1
                if on_step_end is not None:
                    on_step_end(step, 0.0)
                continue

            # Precompute and FP64-normalize effective-batch TLCE weights across >1 microbatch
            # (both KL+CE and KL-only) so extreme finite weights (1e38+) never overflow FP32 (S4).
            tlce_window = _resolve_tlce_local_window(student, teacher, local_teacher)
            precomputed_tlce: list[torch.Tensor] | None = None
            total_kl_weight_f64: float | None = float(sum(inp.numel() for inp, _ in step_pairs))
            if has_kl_signal and teacher_tlce and len(step_pairs) > 1:
                raw_ws: list[torch.Tensor] = []
                dummy_mode = [""]
                for inp_cpu, _ in step_pairs:
                    inp_d = inp_cpu.to(device)
                    t_l, loc_l = _compute_teacher_and_local_logits(inp_d, False, dummy_mode)
                    assert loc_l is not None
                    raw_ws.append(
                        compute_teacher_tlce_weights(
                            t_l,
                            loc_l,
                            inp_d,
                            local_window=tlce_window,
                            threshold=tlce_threshold,
                            max_weight=tlce_max_weight,
                        )
                    )
                    del t_l, loc_l
                precomputed_tlce, total_kl_weight_f64 = _normalize_step_tlce_weights(raw_ws)
                del raw_ws

            want_sadl = sadl_diag_every > 0 and (step % sadl_diag_every == 0 or step == max_steps)
            sadl_captured: dict[str, torch.Tensor] = {}
            capture_mode = [""]

            def _capture_hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                mode = capture_mode[0]
                if mode:
                    sadl_captured[mode] = out.detach()

            acc_loss = 0.0
            any_backward = False
            hook_handle = norm_mod.register_forward_hook(_capture_hook) if want_sadl else None
            try:
                for micro_idx, (inp_cpu, lbl_cpu) in enumerate(step_pairs):
                    input_ids = inp_cpu.to(device)
                    labels = lbl_cpu.to(device)
                    micro_ce_tokens = int((labels[:, 1:] != -100).sum().item()) if labels.shape[1] > 1 else 0
                    micro_has_signal = has_kl_signal or (has_ce_signal and micro_ce_tokens > 0)

                    t_logits: torch.Tensor | None = None
                    token_weights: torch.Tensor | None = None
                    if has_kl_signal or (want_sadl and micro_idx == 0 and teacher is None):
                        need_loc = has_kl_signal and teacher_tlce and precomputed_tlce is None
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            with _with_frozen_router_snapshot(orig_router_state):
                                if teacher is not None:
                                    if isinstance(teacher, BlockExitArkGDNForCausalLM):
                                        t_logits = teacher(input_ids, force_routing="all_kv").detach()
                                    else:
                                        t_logits = _extract_model_logits(teacher(input_ids)).detach()
                                else:
                                    capture_mode[0] = "teacher" if (want_sadl and micro_idx == 0) else ""
                                    t_logits = student(input_ids, force_routing="all_kv").detach()
                                    capture_mode[0] = ""
                                if need_loc:
                                    local_logits = _forward_local_teacher_logits(
                                        local_teacher, teacher, student, input_ids
                                    )
                                    token_weights = compute_teacher_tlce_weights(
                                        t_logits,
                                        local_logits,
                                        input_ids,
                                        local_window=tlce_window,
                                        threshold=tlce_threshold,
                                        max_weight=tlce_max_weight,
                                    )
                                    del local_logits
                    if precomputed_tlce is not None:
                        token_weights = precomputed_tlce[micro_idx].to(device)

                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        capture_mode[0] = "student" if (want_sadl and micro_idx == 0) else ""
                        s_logits = student(input_ids, routing_policy="topk", force_routing="learned")
                        capture_mode[0] = ""
                        t_ref = t_logits if t_logits is not None else s_logits.detach()
                        kl_den = (
                            None
                            if (has_kl_signal and teacher_tlce and len(step_pairs) == 1)
                            else (total_kl_weight_f64 if has_kl_signal else None)
                        )
                        ce_den = float(total_ce_tokens) if has_ce_signal else None
                        loss = chunked_logit_kl(
                            s_logits,
                            t_ref,
                            labels=(labels if has_ce_signal else None),
                            kl_weight=(kl_weight if has_kl_signal else 0.0),
                            ce_weight=(ce_weight if has_ce_signal else 0.0),
                            token_weights=token_weights,
                            kl_denom=kl_den,
                            ce_denom=ce_den,
                        )
                    # Skip backward on individually unsupervised CE-only microbatches so zero grads
                    # do not activate Adam momentum when combined with a short bypass microbatch (S5).
                    if micro_has_signal and loss.requires_grad:
                        loss.backward()
                        any_backward = True
                    acc_loss += float(loss.item())
                    del t_logits, s_logits, loss, token_weights
            finally:
                if hook_handle is not None:
                    hook_handle.remove()

            if any_backward and any(p.grad is not None for p in all_train_params):
                torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
                opt.step()
                opt_steps += 1
                if moe_router_params:
                    # Mark immediately after optimizer step so mid-training on_step_end exports include routers (S8).
                    student._has_coadapted_moe_routers = True  # type: ignore[attr-defined]

            if steps == 0:
                first_loss = acc_loss
            last_loss = acc_loss
            steps += 1
            sadl_msg = ""
            if want_sadl and "student" in sadl_captured:
                diag = sadl_capacity_diagnostics(sadl_captured["student"], sadl_captured.get("teacher"))
                sadl_history.append({"step": float(step), **diag})
                sadl_msg = f" | sadl({_format_sadl_summary(diag)})"
            if log_every > 0 and (step % log_every == 0 or step == max_steps):
                print(
                    f"  [Stage 3b] step {step}/{max_steps} | loss={acc_loss:.4f} | lr={lr * decay:.2e}{sadl_msg} | {time.perf_counter() - t_start:.1f}s",
                    flush=True,
                )
            if on_step_end is not None:
                on_step_end(step, acc_loss)
    finally:
        student.zero_grad(set_to_none=True)
        if before_digests is not None:
            after_digests = _snapshot_frozen_digests(student)
            changed = [
                k
                for k, old_h in before_digests.items()
                if after_digests.get(k) != old_h
            ]
            if changed:
                raise RuntimeError(
                    f"Frozen backbone/expert parameter(s) mutated during stage3b_kl_anchored_sft: {changed[:8]}"
                )

    if moe_router_params and opt_steps > 0:
        student._has_coadapted_moe_routers = True  # type: ignore[attr-defined]

    return DistillStageMetrics(
        "stage3b_kl_anchored_sft",
        steps,
        first_loss,
        last_loss,
        realized_kv_fraction=student.config.target_global_kv_budget,
        sadl_history=sadl_history,
    )


@torch.no_grad()
def calibrate_block_exit_thresholds(
    student: BlockExitArkGDNForCausalLM,
    batches: Iterable[torch.Tensor],
    *,
    target_global_kv_budget: float | None = None,
    amp_dtype: torch.dtype | None = None,
) -> float:
    """Calibrate per-KV-head `router_threshold` quantiles sequentially under true streaming `learned` routing.

    Runs layer-by-layer in O(T * (S + W)) memory per layer (zero O(T^2) allocation) over causally
    z-normalized block scores `z_blk`, propagating each layer's calibrated threshold forward so
    downstream layers see exact post-GDN hidden states. Returns the in-sample quantile retention
    fraction on `batches`.
    """
    student.eval()
    device = next(student.parameters()).device
    use_amp = amp_dtype is not None and device.type == "cuda"
    cfg = student.config
    budget = cfg.target_global_kv_budget if target_global_kv_budget is None else target_global_kv_budget
    S, W = cfg.sink_tokens, cfg.local_window
    H_q, H_kv, D = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim

    xs_cpu: list[torch.Tensor] = []
    ids_cpu: list[torch.Tensor] = []
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        for input_ids in batches:
            if input_ids.shape[1] <= S + W:
                continue
            ids_cpu.append(input_ids.cpu())
            xs_cpu.append(student._embed(input_ids.to(device)).cpu())
    if not xs_cpu:
        if cfg.router_prior_count > 0.0:
            raise ValueError(
                f"calibrate_block_exit_thresholds: no calibration batch had length > S+W ({S + W}); "
                f"cannot calibrate V5 Bayesian priors (router_prior_count={cfg.router_prior_count})"
            )
        return 0.0

    kept_total = 0
    cand_total = 0
    q_level = min(max(1.0 - budget, 0.0), 1.0)

    for blk in student.layers:
        m = blk.mixer
        rot = student._rotary_for_block(blk)
        if m.is_adapted:
            layer_scores: list[torch.Tensor] = []
            cached_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                for x_cpu, id_cpu in zip(xs_cpu, ids_cpu):
                    x = x_cpu.to(device)
                    ids = id_cpu.to(device)
                    B, T, _ = x.shape
                    cos, sin = rot(T, offset=0, device=device)
                    h, _, _ = blk.pre_attn_input(x, input_ids=ids, cache=None)
                    q_raw, _ = m._project_q_and_gate(h)
                    k_raw, v_raw = m.k_proj(h), m.v_proj(h)
                    v = v_raw.view(B, T, H_kv, D)
                    k_norope = k_raw.view(B, T, H_kv, D)
                    q_exp = q_raw.view(B, T, H_q, D)
                    if m.q_norm is not None and m.k_norm is not None:
                        q_exp = m.q_norm(q_exp)
                        k_norope = m.k_norm(k_norope)
                    q_bh = apply_rope(q_exp, cos, sin).transpose(1, 2)
                    k_bh = apply_rope(k_norope, cos, sin).transpose(1, 2)
                    v_bh = v.transpose(1, 2)
                    _, _, win_mid = _base_local_sink_attention_prefill(
                        q_bh, k_bh, v_bh,
                        sink_tokens=S, local_window=W,
                        win_min_d=cfg.win_min_d, win_obs_w=cfg.win_obs_window,
                        scale=m.attn_scale,
                    )
                    kn = F.normalize(k_norope[:, S:].transpose(1, 2).float(), dim=-1)
                    kc = kn.cumsum(dim=2)
                    kp = torch.zeros_like(kn)
                    if T - S > 1:
                        kp[:, :, 1:] = F.normalize(kc[:, :, :-1], dim=-1)
                    knov = (1.0 - (kn * kp).sum(dim=-1)).clamp_min(1e-4)
                    knov[:, :, 0] = 1e-4
                    z_knov, _, _, _ = _running_zscore_causal(knov)
                    z_vnorm, _, _, _ = _running_zscore_causal(torch.log(v_bh[:, :, S:].float().norm(dim=-1) + 1e-4))
                    ws = m.router_stat_weights.float()
                    raw_rp = m._compute_raw_router_sem(h[:, S:]).transpose(1, 2)
                    if cfg.router_sem_mode == "zscore":
                        z_rp, _, _, _ = _running_zscore_causal(raw_rp)
                        r_sem = cfg.router_sem_scale * z_rp
                    else:
                        r_sem = cfg.router_sem_scale * torch.tanh(raw_rp)
                    r_hnov_cal: torch.Tensor | float = 0.0
                    if cfg.router_hnov_scale > 0.0:
                        hn = F.normalize(h[:, S:].float(), dim=-1)
                        hc = hn.cumsum(dim=1)
                        hp = torch.zeros_like(hn)
                        if T - S > 1:
                            hp[:, 1:] = F.normalize(hc[:, :-1], dim=-1)
                        hnov = (1.0 - (hn * hp).sum(dim=-1)).clamp_min(1e-4)
                        hnov[:, 0] = 1e-4
                        z_hnov, _, _, _ = _running_zscore_causal(hnov.unsqueeze(1))
                        r_hnov_cal = cfg.router_hnov_scale * z_hnov
                    partial = torch.zeros((B, H_kv, T), device=device, dtype=torch.float32)
                    partial[:, :, S:] = r_sem + ws[:, 0].view(1, H_kv, 1) * z_knov + ws[:, 2].view(1, H_kv, 1) * z_vnorm + r_hnov_cal
                    if cfg.router_prior_count > 0.0:
                        cached_inputs.append((partial.cpu(), win_mid.cpu()))
                    else:
                        _, z_blk, _, _, _, _, _, _, _, _ = m._score_and_mask_blocks(
                            partial, win_mid, routing_policy="threshold", global_kv_budget=budget
                        )
                        if z_blk.numel() > 0:
                            layer_scores.append(z_blk.transpose(0, 1).reshape(H_kv, -1).cpu())

            if cfg.router_prior_count > 0.0 and cached_inputs:
                assert m.router_blk_prior_mean is not None and m.router_blk_prior_std is not None
                raw_blk_list: list[torch.Tensor] = []
                for p_cpu, w_cpu in cached_inputs:
                    _, raw_blk, _, _, _, _, _, _, _, _ = m._score_and_mask_blocks(
                        p_cpu.to(device),
                        w_cpu.to(device),
                        routing_policy="threshold",
                        global_kv_budget=budget,
                        return_raw_blk_scores=True,
                    )
                    if raw_blk.numel() > 0:
                        raw_blk_list.append(raw_blk.transpose(0, 1).reshape(H_kv, -1).cpu())
                if raw_blk_list:
                    raw_cat = torch.cat(raw_blk_list, dim=-1)
                    p_mean = raw_cat.mean(dim=-1)
                    p_std = raw_cat.std(dim=-1, unbiased=False).clamp_min(0.05)
                    m.router_blk_prior_mean.data.copy_(p_mean.to(device=device, dtype=m.router_blk_prior_mean.dtype))
                    m.router_blk_prior_std.data.copy_(p_std.to(device=device, dtype=m.router_blk_prior_std.dtype))
                for p_cpu, w_cpu in cached_inputs:
                    _, z_blk, _, _, _, _, _, _, _, _ = m._score_and_mask_blocks(
                        p_cpu.to(device),
                        w_cpu.to(device),
                        routing_policy="threshold",
                        global_kv_budget=budget,
                    )
                    if z_blk.numel() > 0:
                        layer_scores.append(z_blk.transpose(0, 1).reshape(H_kv, -1).cpu())
                del cached_inputs

            if layer_scores:
                cat = torch.cat(layer_scores, dim=-1)  # [H_kv, N_total]
                thrs = torch.quantile(cat, q_level, dim=-1)
                m.router_threshold.data.copy_(thrs.to(device=device, dtype=m.router_threshold.dtype))
                kept_total += int((cat >= thrs.unsqueeze(-1)).sum().item())
                cand_total += int(cat.numel())

        # Propagate using this layer's newly calibrated streaming threshold + GDN (or frozen Reader / sliding window)!
        need_indexed_ctx = m.is_kept_reader and m.native_teacher_attn is not None
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            for idx in range(len(xs_cpu)):
                x = xs_cpu[idx].to(device)
                ids = ids_cpu[idx].to(device)
                t_ctx = student._teacher_indexed_ctx(x, cache=None) if need_indexed_ctx else None
                x = blk(
                    x,
                    rotary=rot,
                    routing_policy="threshold",
                    force_routing="learned",
                    input_ids=ids,
                    teacher_indexed_ctx=t_ctx,
                )
                xs_cpu[idx] = x.cpu()

    return kept_total / max(cand_total, 1)


def export_side_adapter(
    model: BlockExitArkGDNForCausalLM,
    out_dir: str | Path,
    *,
    weight_dtype: torch.dtype = torch.bfloat16,
    base_model_id: str | None = None,
    peft_lora: str | None = None,
    peft_lora_sha256: str | None = None,
    peft_lora_revision: str | None = None,
    include_moe_routers: bool | None = None,
) -> Path:
    """Export the lightweight (~2%) Block-Exit Ark-GDN side-adapter weights for M3TiS / HF reuse.

    When `include_moe_routers` is `True` (or `None` after Stage 3b co-adapted MoE routers), also
    persists co-adapted MoE router weights in a dedicated `moe_routers.safetensors` sidecar file
    so `ark_gdn_adapter.safetensors` remains backward-compatible and `load_side_adapter` restores
    exact bit-level parity (S8).
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    meta = model.config.to_dict()
    meta["adapter_type"] = "block_exit_ark_gdn"
    is_v5 = (
        model.config.router_mlp_rank > 0
        or model.config.router_prior_count > 0.0
        or model.config.router_block_carry > 0.0
        or model.config.allow_neg_eigval
    )
    is_v3_or_extended = (
        model.config.router_sem_mode != "tanh"
        or model.config.router_hnov_scale > 0.0
        or abs(model.config.router_sem_scale - 0.4) > 1e-6
        or model.config.rotary_dim is not None
        or model.config.attn_output_gate
        or model.config.layer_types is not None
        or model.config.hc_count != 1
        or bool(model.config.keep_reader_layers)
        or model.config.use_integral_state
    )
    meta["m3tis_adapter_version"] = 3 if is_v5 else (2 if is_v3_or_extended else 1)
    if base_model_id is not None:
        meta["base_model_id"] = base_model_id
    if peft_lora is not None:
        meta["peft_lora"] = peft_lora
    if peft_lora_sha256 is not None:
        meta["peft_lora_sha256"] = peft_lora_sha256
    if peft_lora_revision is not None:
        meta["peft_lora_revision"] = peft_lora_revision

    save_routers = (
        bool(getattr(model, "_has_coadapted_moe_routers", False))
        if include_moe_routers is None
        else bool(include_moe_routers)
    )
    router_state: dict[str, torch.Tensor] = {}
    if save_routers:
        router_state = {
            name: p.detach().cpu().contiguous()
            for name, p in find_bf16_moe_router_params(model)
        }
        if router_state:
            meta["has_moe_routers"] = True
            meta["moe_router_keys"] = sorted(router_state.keys())

    fp32_keep = (
        "A_log",
        "dt_bias",
        "raw_mass_scale",
        "router_threshold",
        "router_blk_prior_mean",
        "router_blk_prior_std",
        "router_stat_weights",
        "gdn_scale",
        "q_norm_rec",
        "k_norm_rec",
        "integral_lambda_logit",
        "integral_scale",
    )
    raw_state = model.adapter_state_dict()
    state = {
        k: (v.float() if any(s in k for s in fp32_keep) else v.to(dtype=weight_dtype)).contiguous()
        for k, v in raw_state.items()
    }
    try:
        from safetensors.torch import save_file

        w_tmp = out_path / "ark_gdn_adapter.safetensors.tmp"
        save_file(state, str(w_tmp))
        os.replace(w_tmp, out_path / "ark_gdn_adapter.safetensors")
        if router_state:
            r_tmp = out_path / "moe_routers.safetensors.tmp"
            save_file(router_state, str(r_tmp))
            os.replace(r_tmp, out_path / "moe_routers.safetensors")
            stale_pt = out_path / "moe_routers.pt"
            if stale_pt.exists():
                stale_pt.unlink()
        else:
            for stale in (out_path / "moe_routers.safetensors", out_path / "moe_routers.pt"):
                if stale.exists():
                    stale.unlink()
    except ImportError:
        w_tmp = out_path / "ark_gdn_adapter.pt.tmp"
        torch.save(state, w_tmp)
        os.replace(w_tmp, out_path / "ark_gdn_adapter.pt")
        if router_state:
            r_tmp = out_path / "moe_routers.pt.tmp"
            torch.save(router_state, r_tmp)
            os.replace(r_tmp, out_path / "moe_routers.pt")
            stale_st = out_path / "moe_routers.safetensors"
            if stale_st.exists():
                stale_st.unlink()
        else:
            for stale in (out_path / "moe_routers.safetensors", out_path / "moe_routers.pt"):
                if stale.exists():
                    stale.unlink()

    cfg_tmp = out_path / "adapter_config.json.tmp"
    cfg_tmp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(cfg_tmp, out_path / "adapter_config.json")
    return out_path


def load_side_adapter(
    model: BlockExitArkGDNForCausalLM,
    adapter_dir: str | Path,
    *,
    load_moe_routers: bool = True,
) -> None:
    """Load an exported Block-Exit Ark-GDN side-adapter (and optional co-adapted MoE routers) onto a backbone."""
    ad_path = Path(adapter_dir)
    cfg_file = ad_path / "adapter_config.json"
    meta: dict[str, object] = {}
    pending_router_cfg: tuple[str, float, float] | None = None
    if not cfg_file.exists():
        if (
            model.config.hc_count != 1
            or model.config.keep_reader_layers
            or model.config.use_integral_state
            or model.config.router_mlp_rank > 0
            or model.config.router_prior_count > 0.0
            or model.config.router_block_carry > 0.0
            or model.config.allow_neg_eigval
        ):
            raise ValueError(
                f"Side-adapter {ad_path} is missing adapter_config.json, which is required "
                f"for extended models (hc_count={model.config.hc_count}, "
                f"keep_reader_layers={model.config.keep_reader_layers}, "
                f"use_integral_state={model.config.use_integral_state}, "
                f"router_mlp_rank={model.config.router_mlp_rank}, "
                f"router_prior_count={model.config.router_prior_count}, "
                f"router_block_carry={model.config.router_block_carry}, "
                f"allow_neg_eigval={model.config.allow_neg_eigval})"
            )
    else:
        meta = json.loads(cfg_file.read_text())
        if "m3tis_adapter_version" in meta:
            raw_ver = meta["m3tis_adapter_version"]
            if isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or not (1 <= raw_ver <= 3):
                raise ValueError(
                    f"Side-adapter unsupported m3tis_adapter_version={raw_ver!r} (expected integer in 1..=3)"
                )
            adapter_version = raw_ver
        else:
            # Legacy v1 adapters predate m3tis_adapter_version; V5 fields are still gated on version >= 3.
            adapter_version = 1
        for key in ("sink_tokens", "local_window", "block_span"):
            if key in meta and int(meta[key]) != int(getattr(model.config, key)):  # type: ignore[arg-type]
                raise ValueError(
                    f"Side-adapter {key}={meta[key]} does not match model.config.{key}={getattr(model.config, key)}"
                )
        for key, legacy_default in (("rotary_dim", None), ("attn_output_gate", False), ("layer_types", None), ("hc_count", 1)):
            val = meta.get(key, legacy_default)
            if val != getattr(model.config, key):
                raise ValueError(
                    f"Side-adapter {key}={val!r} does not match model.config.{key}={getattr(model.config, key)!r}"
                )
        raw_use_integral = meta.get("use_integral_state", False)
        if not isinstance(raw_use_integral, bool):
            raise ValueError(f"Side-adapter use_integral_state must be bool, got {raw_use_integral!r}")
        if raw_use_integral != model.config.use_integral_state:
            raise ValueError(
                f"Side-adapter use_integral_state={raw_use_integral!r} does not match "
                f"model.config.use_integral_state={model.config.use_integral_state!r}"
            )
        raw_mlp_rank = meta.get("router_mlp_rank", 0)
        if isinstance(raw_mlp_rank, bool) or not isinstance(raw_mlp_rank, int) or raw_mlp_rank < 0:
            raise ValueError(f"Side-adapter router_mlp_rank must be a non-negative int, got {raw_mlp_rank!r}")
        if raw_mlp_rank != model.config.router_mlp_rank:
            raise ValueError(
                f"Side-adapter router_mlp_rank={raw_mlp_rank!r} does not match "
                f"model.config.router_mlp_rank={model.config.router_mlp_rank!r}"
            )
        def _parse_nonneg_f32(raw_v: object, name: str) -> float:
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(raw_v) or float(raw_v) < 0.0:
                raise ValueError(f"Side-adapter {name} must be finite and >= 0, got {raw_v!r}")
            f = float(raw_v)
            try:
                f32 = struct.unpack("<f", struct.pack("<f", f))[0]
            except OverflowError as exc:
                raise ValueError(f"Side-adapter {name} ({raw_v!r}) overflows float32") from exc
            if not math.isfinite(f32) or (f > 0.0 and f32 == 0.0):
                raise ValueError(f"Side-adapter {name} ({raw_v!r}) overflows or underflows float32")
            return f

        raw_prior_cnt = _parse_nonneg_f32(meta.get("router_prior_count", 0.0), "router_prior_count")
        if abs(raw_prior_cnt - float(model.config.router_prior_count)) > 1e-6:
            raise ValueError(
                f"Side-adapter router_prior_count={raw_prior_cnt!r} does not match "
                f"model.config.router_prior_count={model.config.router_prior_count!r}"
            )
        raw_carry = _parse_nonneg_f32(meta.get("router_block_carry", 0.0), "router_block_carry")
        if abs(raw_carry - float(model.config.router_block_carry)) > 1e-6:
            raise ValueError(
                f"Side-adapter router_block_carry={raw_carry!r} does not match "
                f"model.config.router_block_carry={model.config.router_block_carry!r}"
            )
        raw_neg_eig = meta.get("allow_neg_eigval", False)
        if not isinstance(raw_neg_eig, bool):
            raise ValueError(f"Side-adapter allow_neg_eigval must be bool, got {raw_neg_eig!r}")
        if raw_neg_eig != model.config.allow_neg_eigval:
            raise ValueError(
                f"Side-adapter allow_neg_eigval={raw_neg_eig!r} does not match "
                f"model.config.allow_neg_eigval={model.config.allow_neg_eigval!r}"
            )
        if adapter_version < 3 and (raw_mlp_rank > 0 or raw_prior_cnt > 0.0 or raw_carry > 0.0 or raw_neg_eig):
            raise ValueError(
                f"Side-adapter V5 fields require m3tis_adapter_version >= 3, got {adapter_version}"
            )
        for key in ("keep_reader_layers", "integral_layers"):
            raw_list = meta.get(key, ())
            if isinstance(raw_list, (str, bytes)) or not isinstance(raw_list, (list, tuple)):
                raise ValueError(f"Side-adapter {key} must be a list of ints, got {raw_list!r}")
            if any(isinstance(i, bool) or not isinstance(i, int) for i in raw_list):
                raise ValueError(f"Side-adapter {key} entries must be ints, got {raw_list!r}")
            norm_tuple = tuple(sorted(set(raw_list)))
            if norm_tuple != getattr(model.config, key):
                raise ValueError(
                    f"Side-adapter {key}={norm_tuple!r} does not match model.config.{key}={getattr(model.config, key)!r}"
                )
        # Defer routing config mutation until ALL weight & router sidecar files validate cleanly (S8).
        if "router_sem_mode" in meta:
            pending_router_cfg = (
                str(meta["router_sem_mode"]),
                float(meta.get("router_sem_scale", 0.6)),  # type: ignore[arg-type]
                float(meta.get("router_hnov_scale", 0.0)),  # type: ignore[arg-type]
            )
        else:
            pending_router_cfg = (
                "tanh",
                float(meta.get("router_sem_scale", 0.4)),  # type: ignore[arg-type]
                0.0,
            )
    st_file = ad_path / "ark_gdn_adapter.safetensors"
    pt_file = ad_path / "ark_gdn_adapter.pt"
    device = next(model.parameters()).device
    if st_file.exists():
        from safetensors.torch import load_file

        sd = load_file(str(st_file), device=str(device))
    elif pt_file.exists():
        sd = torch.load(pt_file, map_location=device, weights_only=True)
    else:
        raise FileNotFoundError(f"No side-adapter weights found in {ad_path}")

    expected = set(model.adapter_state_dict().keys())
    loaded = set(sd.keys())
    missing = sorted(expected - loaded)
    extra = sorted(loaded - expected)
    if missing or extra:
        raise ValueError(
            f"Side-adapter key mismatch: {len(missing)} missing (first 5: {missing[:5]}), "
            f"{len(extra)} unexpected (first 5: {extra[:5]})"
        )

    # Validate every main adapter tensor shape & calibration finiteness BEFORE mutating anything (S8).
    named_params = dict(model.named_parameters())
    for k, v in sd.items():
        if k not in named_params:
            raise ValueError(f"Side-adapter key {k!r} not found in model parameters")
        if tuple(v.shape) != tuple(named_params[k].shape):
            raise ValueError(
                f"Side-adapter key {k!r} shape {tuple(v.shape)} != target {tuple(named_params[k].shape)}"
            )
        if k.endswith(_CALIBRATED_ROUTER_STAT_SUFFIXES) and not bool(torch.isfinite(v).all().item()):
            raise ValueError(f"Side-adapter key {k!r} contains non-finite values")

    # Validate optional co-adapted MoE router sidecar BEFORE mutating model weights.
    r_sd: dict[str, torch.Tensor] | None = None
    router_map: dict[str, nn.Parameter] = {}
    if load_moe_routers:
        r_st = ad_path / "moe_routers.safetensors"
        r_pt = ad_path / "moe_routers.pt"
        has_meta_routers = bool(meta.get("has_moe_routers", False))
        if r_st.exists():
            from safetensors.torch import load_file

            r_sd = load_file(str(r_st), device=str(device))
        elif r_pt.exists():
            r_sd = torch.load(r_pt, map_location=device, weights_only=True)
        elif has_meta_routers:
            raise FileNotFoundError(
                f"Side-adapter {ad_path} declares has_moe_routers=True but moe_routers.safetensors/.pt is missing"
            )
        if r_sd is not None:
            router_map = dict(find_bf16_moe_router_params(model))
            meta_keys = meta.get("moe_router_keys")
            if isinstance(meta_keys, list) and sorted(r_sd.keys()) != sorted(str(k) for k in meta_keys):
                raise ValueError(
                    f"MoE router sidecar keys {sorted(r_sd.keys())} do not match adapter_config.json moe_router_keys"
                )
            for k, v in r_sd.items():
                if k not in router_map:
                    raise ValueError(f"MoE router key {k!r} not found among unquantized MoE routers on target model")
                if tuple(v.shape) != tuple(router_map[k].shape):
                    raise ValueError(
                        f"MoE router key {k!r} shape {tuple(v.shape)} != target {tuple(router_map[k].shape)}"
                    )

    with torch.no_grad():
        if pending_router_cfg is not None:
            model.config.router_sem_mode, model.config.router_sem_scale, model.config.router_hnov_scale = (
                pending_router_cfg
            )
        for k, v in sd.items():
            named_params[k].copy_(v.to(device=named_params[k].device, dtype=named_params[k].dtype))
        if r_sd is not None:
            for k, v in r_sd.items():
                p = router_map[k]
                p.copy_(v.to(device=p.device, dtype=p.dtype))
            model._has_coadapted_moe_routers = True  # type: ignore[attr-defined]


def _pack_int4_3d(w: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-wise INT4 pack for 3D MoE expert tensors `[E, Out, In]`."""
    if w.ndim != 3:
        raise ValueError(f"Expected 3D expert tensor [E, Out, In], got {tuple(w.shape)}")
    e_cnt, out_dim, in_dim = w.shape
    if group_size <= 0 or group_size % 2 != 0 or in_dim % group_size != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by positive even group_size={group_size}")
    wg = w.float().reshape(e_cnt, out_dim, in_dim // group_size, group_size)
    scale = (wg.abs().amax(dim=-1) / 7.0).clamp(min=1e-8)
    q = torch.round(wg / scale.unsqueeze(-1)).clamp(-7, 7).to(torch.int8) + 8
    q2 = q.reshape(e_cnt, out_dim, in_dim // 2, 2).to(torch.uint8)
    packed = (q2[..., 0] & 0x0F) | ((q2[..., 1] & 0x0F) << 4)
    return packed.contiguous(), scale.to(torch.bfloat16).contiguous()


try:
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _dequant_int4_bf16_kernel(
        packed_ptr,
        scale_ptr,
        out_ptr,
        n_bytes,
        half_gs: _tl.constexpr,
        BLOCK_BYTES: _tl.constexpr,
    ):
        pid = _tl.program_id(0).to(_tl.int64)
        offs = pid * BLOCK_BYTES + _tl.arange(0, BLOCK_BYTES).to(_tl.int64)
        mask = offs < n_bytes
        b = _tl.load(packed_ptr + offs, mask=mask, other=0).to(_tl.int32)
        lo = ((b & 0x0F) - 8).to(_tl.bfloat16)
        hi = (((b >> 4) & 0x0F) - 8).to(_tl.bfloat16)
        sc = _tl.load(scale_ptr + (offs // half_gs), mask=mask, other=0.0).to(_tl.bfloat16)
        _tl.store(out_ptr + offs * 2, lo * sc, mask=mask)
        _tl.store(out_ptr + offs * 2 + 1, hi * sc, mask=mask)

    _HAS_TRITON_INT4_DEQUANT = True
except Exception:
    _dequant_int4_bf16_kernel = None
    _HAS_TRITON_INT4_DEQUANT = False


def _dequant_int4_3d(packed: torch.Tensor, scale: torch.Tensor, group_size: int) -> torch.Tensor:
    """Unpack symmetric INT4 `[K, Out, In // 2]` uint8 + `[K, Out, In // gs]` bf16 -> `[K, Out, In]` bf16."""
    k_cnt, out_dim, half_in = packed.shape
    in_dim = half_in * 2
    if (
        _HAS_TRITON_INT4_DEQUANT
        and packed.is_cuda
        and scale.is_cuda
        and scale.dtype == torch.bfloat16
        and packed.numel() > 0
        and group_size > 0
        and group_size % 2 == 0
        and in_dim % group_size == 0
    ):
        p_c = packed.contiguous()
        s_c = scale.contiguous()
        out = torch.empty((k_cnt, out_dim, in_dim), dtype=torch.bfloat16, device=packed.device)
        n_bytes = p_c.numel()
        block = 1024
        grid = ((n_bytes + block - 1) // block,)
        _dequant_int4_bf16_kernel[grid](p_c, s_c, out, n_bytes, group_size // 2, block)
        return out
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = (packed >> 4).to(torch.int8) - 8
    q = torch.stack((lo, hi), dim=-1).reshape(k_cnt, out_dim, in_dim // group_size, group_size)
    return (q.to(scale.dtype) * scale.unsqueeze(-1)).reshape(k_cnt, out_dim, in_dim)


def _gather_dequant_int4_3d(
    q: torch.Tensor,
    s: torch.Tensor,
    hit_ids: torch.Tensor,
    c_start: int,
    c_end: int,
    *,
    all_hit: bool,
    group_size: int,
    out_device: torch.device,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if all_hit:
        q_sel = q[c_start:c_end]
        s_sel = s[c_start:c_end]
    else:
        chunk_ids = hit_ids[c_start:c_end]
        q_sel = q.index_select(0, chunk_ids)
        s_sel = s.index_select(0, chunk_ids)
    if q_sel.device != out_device:
        nb_q = all_hit and out_device.type == "cuda" and q.is_pinned()
        nb_s = all_hit and out_device.type == "cuda" and s.is_pinned()
        q_sel = q_sel.to(device=out_device, non_blocking=nb_q)
        s_sel = s_sel.to(device=out_device, non_blocking=nb_s)
    return _dequant_int4_3d(q_sel, s_sel, group_size).to(out_dtype)


def _build_inv_order(order: torch.Tensor, total_slots: int) -> torch.Tensor:
    active_total = order.numel()
    if active_total == total_slots:
        inv_order = torch.empty(total_slots, device=order.device, dtype=torch.long)
    else:
        inv_order = torch.full((total_slots,), active_total, device=order.device, dtype=torch.long)
    inv_order[order] = torch.arange(active_total, device=order.device, dtype=torch.long)
    return inv_order


def _unsort_slots(sorted_t: torch.Tensor, inv_order: torch.Tensor, active_total: int, total_slots: int) -> torch.Tensor:
    if active_total == total_slots:
        return sorted_t.index_select(0, inv_order)
    pad_shape = (1, *sorted_t.shape[1:])
    padded = torch.cat([sorted_t, sorted_t.new_zeros(pad_shape)], dim=0)
    return padded.index_select(0, inv_order)


def _run_int4_moe_forward_chunked(
    hidden_states: torch.Tensor,
    order: torch.Tensor,
    top_k: int,
    wt_sorted: torch.Tensor,
    hit_ids: torch.Tensor,
    offsets: list[tuple[int, int]],
    gu_q: torch.Tensor,
    gu_s: torch.Tensor,
    dn_q: torch.Tensor,
    dn_s: torch.Tensor,
    *,
    all_hit: bool,
    group_size: int,
    expert_chunk: int,
    act_fn,
) -> torch.Tensor:
    num_tokens, hidden_dim = hidden_states.shape
    total_slots = num_tokens * top_k
    active_total = order.numel()
    # Gather via the [N, K] permutation instead of index_add_ so both forward and backward
    # reduce across top_k deterministically with zero CUDA BF16 atomicAdd nondeterminism.
    h_sorted = (
        hidden_states.unsqueeze(1)
        .expand(num_tokens, top_k, hidden_dim)
        .reshape(total_slots, hidden_dim)
        .index_select(0, order)
    )
    out_chunks: list[torch.Tensor] = []
    n_hit = len(offsets)
    for c_start in range(0, n_hit, expert_chunk):
        c_end = min(c_start + expert_chunk, n_hit)
        w_gu = _gather_dequant_int4_3d(
            gu_q,
            gu_s,
            hit_ids,
            c_start,
            c_end,
            all_hit=all_hit,
            group_size=group_size,
            out_device=hidden_states.device,
            out_dtype=hidden_states.dtype,
        )
        w_dn = _gather_dequant_int4_3d(
            dn_q,
            dn_s,
            hit_ids,
            c_start,
            c_end,
            all_hit=all_hit,
            group_size=group_size,
            out_device=hidden_states.device,
            out_dtype=hidden_states.dtype,
        )
        for local_i, (off, end) in enumerate(offsets[c_start:c_end]):
            cur = h_sorted[off:end]
            gate, up = F.linear(cur, w_gu[local_i]).chunk(2, dim=-1)
            cur = F.linear(act_fn(gate) * up, w_dn[local_i])
            out_chunks.append(cur * wt_sorted[off:end])
        del w_gu, w_dn
    out_sorted = torch.cat(out_chunks, dim=0)
    inv_order = _build_inv_order(order, total_slots)
    unsorted = _unsort_slots(out_sorted, inv_order, active_total, total_slots)
    return unsorted.view(num_tokens, top_k, hidden_dim).sum(dim=1, dtype=torch.float32).to(hidden_states.dtype)


class _Int4FrozenMoeExpertsFn(torch.autograd.Function):
    """Memory-bounded autograd wrapper for frozen INT4 3D MoE experts (never pins dequantized weights)."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gu_q: torch.Tensor,
        gu_s: torch.Tensor,
        dn_q: torch.Tensor,
        dn_s: torch.Tensor,
        num_experts: int,
        group_size: int,
        expert_chunk: int,
        act_fn,
    ) -> torch.Tensor:
        with torch.no_grad():
            k = top_k_index.shape[1]
            flat_e = top_k_index.reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e.index_select(0, order)
            counts_all = torch.bincount(sorted_e, minlength=num_experts + 1)
            counts_cpu = counts_all[:num_experts].tolist()
            active_total = sum(counts_cpu)
            if active_total == 0:
                ctx.active_total = 0
                ctx.w_shape = top_k_weights.shape
                ctx.w_dtype = top_k_weights.dtype
                ctx.w_device = top_k_weights.device
                return torch.zeros_like(hidden_states)
            order = order[:active_total]
            wt_sorted = top_k_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
            hit_list: list[int] = []
            offsets: list[tuple[int, int]] = []
            off = 0
            for e_idx, cnt in enumerate(counts_cpu):
                if cnt > 0:
                    hit_list.append(e_idx)
                    offsets.append((off, off + cnt))
                    off += cnt
            all_hit = len(hit_list) == num_experts
            hit_ids = torch.tensor(hit_list, device=gu_q.device, dtype=torch.long)
            out = _run_int4_moe_forward_chunked(
                hidden_states,
                order,
                k,
                wt_sorted,
                hit_ids,
                offsets,
                gu_q,
                gu_s,
                dn_q,
                dn_s,
                all_hit=all_hit,
                group_size=group_size,
                expert_chunk=expert_chunk,
                act_fn=act_fn,
            )

        ctx.active_total = active_total
        ctx.top_k = k
        ctx.offsets = offsets
        ctx.all_hit = all_hit
        ctx.group_size = group_size
        ctx.expert_chunk = expert_chunk
        ctx.act_fn = act_fn
        ctx.device_type = hidden_states.device.type
        ctx.autocast_enabled = torch.is_autocast_enabled(ctx.device_type) if ctx.device_type in ("cuda", "cpu") else False
        ctx.autocast_dtype = torch.get_autocast_dtype(ctx.device_type) if ctx.autocast_enabled else None
        ctx.save_for_backward(hidden_states, top_k_weights, order, hit_ids, gu_q, gu_s, dn_q, dn_s)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.active_total == 0:
            return (
                torch.zeros_like(grad_out) if ctx.needs_input_grad[0] else None,
                None,
                torch.zeros(ctx.w_shape, dtype=ctx.w_dtype, device=ctx.w_device) if ctx.needs_input_grad[2] else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[2]
        if not need_h and not need_w:
            return (None,) * 11

        hidden_states, top_k_weights, order, hit_ids, gu_q, gu_s, dn_q, dn_s = ctx.saved_tensors
        num_tokens, hidden_dim = hidden_states.shape
        k = ctx.top_k
        total_slots = num_tokens * k
        active_total = ctx.active_total
        with torch.no_grad():
            h_sorted = (
                hidden_states.unsqueeze(1)
                .expand(num_tokens, k, hidden_dim)
                .reshape(total_slots, hidden_dim)
                .index_select(0, order)
            )
            wt_sorted = top_k_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
            grad_out_sorted_f32 = (
                grad_out.to(torch.float32)
                .unsqueeze(1)
                .expand(num_tokens, k, hidden_dim)
                .reshape(total_slots, hidden_dim)
                .index_select(0, order)
            )

        amp_ctx = (
            torch.amp.autocast(ctx.device_type, dtype=ctx.autocast_dtype, enabled=True)
            if ctx.autocast_enabled
            else torch.amp.autocast(ctx.device_type if ctx.device_type in ("cuda", "cpu") else "cpu", enabled=False)
        )
        grad_h_chunks: list[torch.Tensor] = []
        grad_wt_chunks: list[torch.Tensor] = []
        n_hit = len(ctx.offsets)
        for c_start in range(0, n_hit, ctx.expert_chunk):
            c_end = min(c_start + ctx.expert_chunk, n_hit)
            c_tok_start = ctx.offsets[c_start][0]
            c_tok_end = ctx.offsets[c_end - 1][1]
            with torch.no_grad():
                w_gu = _gather_dequant_int4_3d(
                    gu_q,
                    gu_s,
                    hit_ids,
                    c_start,
                    c_end,
                    all_hit=ctx.all_hit,
                    group_size=ctx.group_size,
                    out_device=hidden_states.device,
                    out_dtype=hidden_states.dtype,
                )
                w_dn = _gather_dequant_int4_3d(
                    dn_q,
                    dn_s,
                    hit_ids,
                    c_start,
                    c_end,
                    all_hit=ctx.all_hit,
                    group_size=ctx.group_size,
                    out_device=hidden_states.device,
                    out_dtype=hidden_states.dtype,
                )
            with torch.enable_grad(), amp_ctx:
                h_c = h_sorted[c_tok_start:c_tok_end].detach().requires_grad_(need_h)
                wt_c = wt_sorted[c_tok_start:c_tok_end].detach().requires_grad_(need_w)
                out_parts: list[torch.Tensor] = []
                for local_i, (off, end) in enumerate(ctx.offsets[c_start:c_end]):
                    lo, hi = off - c_tok_start, end - c_tok_start
                    cur = h_c[lo:hi]
                    gate, up = F.linear(cur, w_gu[local_i]).chunk(2, dim=-1)
                    cur = F.linear(ctx.act_fn(gate) * up, w_dn[local_i])
                    out_parts.append(cur * wt_c[lo:hi])
                chunk_out = torch.cat(out_parts, dim=0)
                chunk_grad_out = grad_out_sorted_f32[c_tok_start:c_tok_end].to(chunk_out.dtype)
                targets = [t for t, need in ((h_c, need_h), (wt_c, need_w)) if need]
                grads = torch.autograd.grad(chunk_out, targets, chunk_grad_out)
            it = iter(grads)
            if need_h:
                grad_h_chunks.append(next(it))
            if need_w:
                grad_wt_chunks.append(next(it))
            del w_gu, w_dn, chunk_out, out_parts, h_c, wt_c, grads

        with torch.no_grad():
            inv_order = _build_inv_order(order, total_slots)
            if need_h:
                gh_sorted = torch.cat(grad_h_chunks, dim=0)
                gh_unsorted = _unsort_slots(gh_sorted, inv_order, active_total, total_slots)
                grad_h = gh_unsorted.view(num_tokens, k, hidden_dim).sum(dim=1, dtype=torch.float32).to(hidden_states.dtype)
            else:
                grad_h = None
            if need_w:
                gw_sorted = torch.cat(grad_wt_chunks, dim=0).squeeze(-1)
                gw_unsorted = _unsort_slots(gw_sorted, inv_order, active_total, total_slots)
                grad_w = gw_unsorted.view(num_tokens, k).to(top_k_weights.dtype)
            else:
                grad_w = None
        return grad_h, None, grad_w, None, None, None, None, None, None, None, None


class Int4FrozenMoeExperts(nn.Module):
    """Drop-in frozen symmetric INT4 (group_size=32) replacement for 3D `Qwen3_5MoeExperts`."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn,
        gu_q: torch.Tensor,
        gu_s: torch.Tensor,
        dn_q: torch.Tensor,
        dn_s: torch.Tensor,
        group_size: int = 32,
        expert_chunk: int = 32,
    ) -> None:
        super().__init__()
        if expert_chunk <= 0:
            raise ValueError(f"expert_chunk must be > 0, got {expert_chunk}")
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.group_size = group_size
        self.expert_chunk = int(expert_chunk)
        self.register_buffer("gu_q", gu_q, persistent=False)
        self.register_buffer("gu_s", gu_s, persistent=False)
        self.register_buffer("dn_q", dn_q, persistent=False)
        self.register_buffer("dn_s", dn_s, persistent=False)

    @classmethod
    @torch.no_grad()
    def from_bf16_module(
        cls,
        experts_mod: nn.Module,
        *,
        device: torch.device,
        group_size: int = 32,
        chunk_experts: int = 64,
        storage_device: torch.device | None = None,
        pin_cpu: bool = False,
        expert_chunk: int = 32,
    ) -> "Int4FrozenMoeExperts":
        gu = experts_mod.gate_up_proj.data
        dn = experts_mod.down_proj.data
        e_cnt, gu_out, hidden_dim = gu.shape
        _, _, inter_dim = dn.shape
        store_dev = device if storage_device is None else storage_device
        want_pin = bool(pin_cpu and store_dev.type == "cpu" and device.type == "cuda")
        gu_q = _alloc_expert_buf((e_cnt, gu_out, hidden_dim // 2), torch.uint8, store_dev, want_pin)
        gu_s = _alloc_expert_buf((e_cnt, gu_out, hidden_dim // group_size), torch.bfloat16, store_dev, want_pin)
        dn_q = _alloc_expert_buf((e_cnt, hidden_dim, inter_dim // 2), torch.uint8, store_dev, want_pin)
        dn_s = _alloc_expert_buf((e_cnt, hidden_dim, inter_dim // group_size), torch.bfloat16, store_dev, want_pin)
        for s in range(0, e_cnt, chunk_experts):
            e = min(s + chunk_experts, e_cnt)
            pq, sc = _pack_int4_3d(gu[s:e].to(device=device, non_blocking=False), group_size=group_size)
            gu_q[s:e].copy_(pq)
            gu_s[s:e].copy_(sc)
            del pq, sc
            pq, sc = _pack_int4_3d(dn[s:e].to(device=device, non_blocking=False), group_size=group_size)
            dn_q[s:e].copy_(pq)
            dn_s[s:e].copy_(sc)
            del pq, sc
        return cls(
            num_experts=e_cnt,
            hidden_dim=hidden_dim,
            intermediate_dim=inter_dim,
            act_fn=experts_mod.act_fn,
            gu_q=gu_q,
            gu_s=gu_s,
            dn_q=dn_q,
            dn_s=dn_s,
            group_size=group_size,
            expert_chunk=expert_chunk,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad):
            return _Int4FrozenMoeExpertsFn.apply(
                hidden_states,
                top_k_index,
                top_k_weights,
                self.gu_q,
                self.gu_s,
                self.dn_q,
                self.dn_s,
                self.num_experts,
                self.group_size,
                self.expert_chunk,
                self.act_fn,
            )
        k = top_k_index.shape[1]
        flat_e = top_k_index.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e.index_select(0, order)
        counts_cpu = torch.bincount(sorted_e, minlength=self.num_experts + 1)[: self.num_experts].tolist()
        active_total = sum(counts_cpu)
        if active_total == 0:
            return torch.zeros_like(hidden_states)
        order = order[:active_total]
        wt_sorted = top_k_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
        hit_list: list[int] = []
        offsets: list[tuple[int, int]] = []
        off = 0
        for e_idx, cnt in enumerate(counts_cpu):
            if cnt > 0:
                hit_list.append(e_idx)
                offsets.append((off, off + cnt))
                off += cnt
        all_hit = len(hit_list) == self.num_experts
        hit_ids = torch.tensor(hit_list, device=self.gu_q.device, dtype=torch.long)
        return _run_int4_moe_forward_chunked(
            hidden_states,
            order,
            k,
            wt_sorted,
            hit_ids,
            offsets,
            self.gu_q,
            self.gu_s,
            self.dn_q,
            self.dn_s,
            all_hit=all_hit,
            group_size=self.group_size,
            expert_chunk=self.expert_chunk,
            act_fn=self.act_fn,
        )


def _alloc_expert_buf(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    pin_memory: bool,
) -> torch.Tensor:
    if pin_memory and device.type == "cpu":
        try:
            return torch.empty(shape, dtype=dtype, device=device, pin_memory=True)
        except RuntimeError:
            pass
    return torch.empty(shape, dtype=dtype, device=device)


def _rmtree_private_dir(path: str, *, raise_on_error: bool = True) -> None:
    """Recursively delete a private per-shard staging dir, handling read-only blobs (e.g. 0o444 Xet store)."""
    import os
    import shutil
    import stat
    import sys

    if not os.path.exists(path):
        return

    def _chmod_and_retry(func, target_path: str, _exc) -> None:
        try:
            parent_dir = os.path.dirname(target_path)
            if parent_dir and os.path.exists(parent_dir):
                os.chmod(parent_dir, os.stat(parent_dir).st_mode | stat.S_IWUSR | stat.S_IXUSR)
            if os.path.exists(target_path) and not os.path.islink(target_path):
                mode = os.stat(target_path).st_mode
                os.chmod(target_path, mode | stat.S_IWUSR | (stat.S_IXUSR if os.path.isdir(target_path) else 0))
            func(target_path)
        except OSError:
            if raise_on_error:
                raise

    try:
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=_chmod_and_retry)
        else:
            shutil.rmtree(path, onerror=_chmod_and_retry)
    except OSError:
        if raise_on_error:
            raise


def _make_private_hf_shard_dir() -> str:
    """Create an exclusive per-shard temporary cache dir on the HF cache filesystem when writable."""
    import os
    import tempfile

    try:
        from huggingface_hub import constants as hf_const

        hub_cache = Path(hf_const.HF_HUB_CACHE).expanduser().resolve(strict=False)
        parent = hub_cache.parent
        candidates: list[Path] = []
        if hub_cache.is_dir() and parent != hub_cache:
            try:
                if os.stat(hub_cache).st_dev != os.stat(parent).st_dev:
                    candidates.append(hub_cache)
                else:
                    candidates.extend([parent, hub_cache])
            except OSError:
                candidates.extend([parent, hub_cache])
        elif parent != hub_cache:
            candidates.extend([parent, hub_cache])
        elif hub_cache.is_dir():
            candidates.append(hub_cache)
        for base in candidates:
            try:
                base.mkdir(parents=True, exist_ok=True)
                return tempfile.mkdtemp(prefix=".ark_gdn_shard_tmp_", dir=str(base))
            except OSError:
                continue
    except Exception:
        pass
    return tempfile.mkdtemp(prefix="ark_gdn_shard_tmp_")


def _download_remote_shard(
    hf_hub_download_fn,
    model_id: str,
    filename: str,
    *,
    revision: str | None = None,
    evict: bool = False,
) -> tuple[str, str | None]:
    """Fetch a remote HF shard, using an exclusive per-shard cache dir when `evict` is True.

    Pre-existing shards in the user's shared HF Hub cache are read in place and never modified or
    deleted. Newly fetched Hub shard files land in a private `cache_dir` owned solely by this call
    so both classic blobs and HF Hub 2.7 Xet shared-store payloads are reclaimed immediately after
    streaming without racing concurrent Hub processes (the Xet runtime may still maintain its own
    bounded `HF_XET_CACHE` chunk/log state).
    """
    base_kw: dict = {"revision": revision} if revision is not None else {}
    if not evict:
        return hf_hub_download_fn(model_id, filename, **base_kw), None

    try:
        return hf_hub_download_fn(model_id, filename, local_files_only=True, **base_kw), None
    except (FileNotFoundError, OSError):
        pass

    shard_tmp = _make_private_hf_shard_dir()
    try:
        sh_path = hf_hub_download_fn(model_id, filename, cache_dir=shard_tmp, **base_kw)
    except BaseException:
        _rmtree_private_dir(shard_tmp, raise_on_error=False)
        raise
    return sh_path, shard_tmp


def _pack_int8_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 pack for 2D frozen embedding tables `[Rows, Dim]`."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D embedding tensor [Rows, Dim], got {tuple(w.shape)}")
    wf = w.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.to(torch.bfloat16).contiguous()


class Int8FrozenEmbedding(nn.Module):
    """Drop-in CPU-resident per-row INT8 replacement for huge frozen PLE n-gram tables."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.out_dtype = out_dtype
        dev = torch.device(device)
        self.register_buffer(
            "q_weight",
            torch.empty((self.num_embeddings, self.embedding_dim), dtype=torch.int8, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "scale",
            torch.empty((self.num_embeddings, 1), dtype=torch.bfloat16, device=dev),
            persistent=False,
        )

    @property
    def weight(self) -> torch.Tensor:
        return self.q_weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        q = F.embedding(input_ids, self.q_weight)
        s = F.embedding(input_ids, self.scale)
        return (q.float() * s.float()).to(self.out_dtype)


def _is_no_placement_param(full_name: str, suffixes: tuple[str, ...]) -> bool:
    return any(full_name == suf or full_name.endswith("." + suf) for suf in suffixes)


def _move_block_preserving_cpu_embeds(blk: nn.Module, device: torch.device, no_place: tuple[str, ...]) -> None:
    if not no_place:
        blk.to(device)
        return
    saved: list[tuple[nn.Module, str, nn.Parameter]] = []
    try:
        for mod_name, mod in blk.named_modules():
            for pname, p in list(mod.named_parameters(recurse=False)):
                full = f"{mod_name}.{pname}" if mod_name else pname
                if _is_no_placement_param(full, no_place):
                    saved.append((mod, pname, p))
                    setattr(mod, pname, None)
        blk.to(device)
        replacements = [
            p
            if p.device.type == "cpu"
            else nn.Parameter(p.detach().to(device="cpu"), requires_grad=p.requires_grad)
            for _, _, p in saved
        ]
    except BaseException:
        for mod, pname, p in saved:
            setattr(mod, pname, p)
        raise
    for (mod, pname, _), rep in zip(saved, replacements):
        setattr(mod, pname, rep)


@torch.no_grad()
def quantize_moe_experts_int4(
    hf_model: nn.Module,
    *,
    device: torch.device,
    group_size: int = 32,
    chunk_experts: int = 64,
) -> int:
    """Replace frozen 3D MoE `experts` blocks layer-by-layer with `Int4FrozenMoeExperts` on `device`.

    Moves the rest of the backbone (attention, linear_attention, norms, embeddings, lm_head)
    to `device` in its original dtype (BF16/FP32), while keeping `_no_placement_params`
    (e.g. huge Qwen4Exp PLE n-gram tables) on CPU RAM. Returns the number of quantized MoE layers.
    """
    import gc

    if hasattr(hf_model, "hf_device_map"):
        try:
            from accelerate.hooks import remove_hook_from_module

            remove_hook_from_module(hf_model, recurse=True)
        except Exception:
            pass
        try:
            delattr(hf_model, "hf_device_map")
        except Exception:
            pass

    no_place = tuple(getattr(hf_model, "_no_placement_params", ()) or ())
    lm = hf_model.model.language_model if hasattr(hf_model.model, "language_model") else hf_model.model
    n_quant = 0
    for blk in lm.layers:
        mlp = getattr(blk, "mlp", None)
        exp = getattr(mlp, "experts", None) if mlp is not None else None
        if (
            exp is not None
            and isinstance(getattr(exp, "gate_up_proj", None), nn.Parameter)
            and isinstance(getattr(exp, "down_proj", None), nn.Parameter)
            and exp.gate_up_proj.ndim == 3
            and exp.down_proj.ndim == 3
        ):
            q_exp = Int4FrozenMoeExperts.from_bf16_module(
                exp,
                device=device,
                group_size=group_size,
                chunk_experts=chunk_experts,
            )
            mlp.experts = q_exp
            del exp
            n_quant += 1
        _move_block_preserving_cpu_embeds(blk, device, no_place)
        if device.type == "cuda" and (n_quant % 8 == 0):
            torch.cuda.empty_cache()

    lm.embed_tokens.to(device)
    if hasattr(lm, "norm"):
        lm.norm.to(device)
    if hasattr(lm, "hyper_connection_mixer"):
        lm.hyper_connection_mixer.to(device)
    if hasattr(lm, "rotary_emb"):
        lm.rotary_emb.to(device)
    if hasattr(hf_model, "lm_head"):
        hf_model.lm_head.to(device)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return n_quant


@torch.no_grad()
def load_hf_moe_int4_streaming(
    model_id: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
    group_size: int = 32,
    chunk_experts: int = 64,
    moe_gpu_layers: int | None = None,
    evict_hf_shards: bool = False,
    expert_chunk: int = 32,
    ple_int8: bool = False,
) -> tuple[nn.Module, int]:
    """Stream-load a HF 3D-MoE CausalLM shard-by-shard, quantizing experts to INT4.

    Never materializes the full BF16 expert tensors in CPU RAM or GPU VRAM (peak CPU RAM ~2-4 GB
    when all experts stay on GPU). When `moe_gpu_layers` is set, the first `moe_gpu_layers` MoE
    layers live on `device` and the remaining MoE layers live in CPU RAM (pinned when `device`
    is CUDA, with pageable fallback), while attention, linear_attention, norms, embeddings, and
    `lm_head` stay on `device` in `dtype`. Huge `_no_placement_params` embedding tables (e.g.
    Qwen4Exp PLE n-gram tables) stay on CPU RAM (BF16 by default, or per-row INT8 when
    `ple_int8=True`), supporting both monolithic and `shard_0..N-1` checkpoints. When
    `evict_hf_shards` is True on remote HF Hub repos, uncached `.safetensors` shards are staged
    in an exclusive per-shard temporary cache directory and deleted immediately after streaming
    (leaving pre-existing shared HF cache files untouched).
    """
    import gc
    import json
    from collections import defaultdict
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    if moe_gpu_layers is not None and (isinstance(moe_gpu_layers, bool) or moe_gpu_layers < 0):
        raise ValueError(f"moe_gpu_layers must be None or a non-negative int, got {moe_gpu_layers!r}")
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even int, got {group_size!r}")
    if chunk_experts <= 0:
        raise ValueError(f"chunk_experts must be > 0, got {chunk_experts!r}")
    if expert_chunk <= 0:
        raise ValueError(f"expert_chunk must be > 0, got {expert_chunk!r}")

    cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = getattr(cfg, "text_config", cfg)
    if hasattr(text_cfg, "dtype"):
        text_cfg.dtype = dtype

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text_cfg)

    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    no_place = tuple(getattr(model, "_no_placement_params", ()) or ())
    split_ngram_parts = int(getattr(text_cfg, "split_ngram_parts", 1) or 1)

    # Replace 3D MoE experts with INT4 shells allocated on `device` (first `moe_gpu_layers`) or CPU RAM
    expert_shells: dict[str, tuple[Int4FrozenMoeExperts, str]] = {}
    layer_experts: dict[int, Int4FrozenMoeExperts] = {}
    n_quant = 0
    n_gpu_layers = 0
    n_cpu_layers = 0
    n_cpu_pinned = 0
    for idx, blk in enumerate(lm.layers):
        mlp = getattr(blk, "mlp", None)
        exp = getattr(mlp, "experts", None) if mlp is not None else None
        if (
            exp is not None
            and isinstance(getattr(exp, "gate_up_proj", None), nn.Parameter)
            and isinstance(getattr(exp, "down_proj", None), nn.Parameter)
            and exp.gate_up_proj.ndim == 3
            and exp.down_proj.ndim == 3
        ):
            e_cnt, gu_out, hidden_dim = exp.gate_up_proj.shape
            _, _, inter_dim = exp.down_proj.shape
            on_gpu = (moe_gpu_layers is None) or (n_quant < moe_gpu_layers)
            exp_dev = device if on_gpu else torch.device("cpu")
            want_pin = exp_dev.type == "cpu" and device.type == "cuda"
            gu_q = _alloc_expert_buf((e_cnt, gu_out, hidden_dim // 2), torch.uint8, exp_dev, want_pin)
            gu_s = _alloc_expert_buf((e_cnt, gu_out, hidden_dim // group_size), torch.bfloat16, exp_dev, want_pin)
            dn_q = _alloc_expert_buf((e_cnt, hidden_dim, inter_dim // 2), torch.uint8, exp_dev, want_pin)
            dn_s = _alloc_expert_buf((e_cnt, hidden_dim, inter_dim // group_size), torch.bfloat16, exp_dev, want_pin)
            q_exp = Int4FrozenMoeExperts(
                num_experts=e_cnt,
                hidden_dim=hidden_dim,
                intermediate_dim=inter_dim,
                act_fn=exp.act_fn,
                gu_q=gu_q,
                gu_s=gu_s,
                dn_q=dn_q,
                dn_s=dn_s,
                group_size=group_size,
                expert_chunk=expert_chunk,
            )
            mlp.experts = q_exp
            prefix = f"model.layers.{idx}.mlp.experts"
            expert_shells[f"{prefix}.gate_up_proj"] = (q_exp, "gu")
            expert_shells[f"{prefix}.down_proj"] = (q_exp, "dn")
            layer_experts[idx] = q_exp
            n_quant += 1
            if exp_dev.type == "cuda":
                n_gpu_layers += 1
            elif device.type == "cuda":
                n_cpu_layers += 1
                if gu_q.is_pinned() and gu_s.is_pinned() and dn_q.is_pinned() and dn_s.is_pinned():
                    n_cpu_pinned += 1

    if n_quant == 0:
        raise ValueError(f"load_hf_moe_int4_streaming: no 3D MoE expert modules found in {model_id}")

    # Keep huge `_no_placement_params` embedding tables (e.g. Qwen4Exp PLE n-gram table) on CPU RAM
    cpu_embed_shells: dict[str, tuple[nn.Module, int, int, int]] = {}
    if no_place:
        for parent_name, parent_mod in list(model.named_modules()):
            for child_name, child_mod in list(parent_mod.named_children()):
                if not isinstance(child_mod, nn.Embedding):
                    continue
                mod_full = f"{parent_name}.{child_name}" if parent_name else child_name
                w_key = f"{mod_full}.weight"
                if not _is_no_placement_param(w_key, no_place):
                    continue
                n_rows, emb_dim = int(child_mod.num_embeddings), int(child_mod.embedding_dim)
                if ple_int8:
                    shell: nn.Module = Int8FrozenEmbedding(
                        n_rows, emb_dim, out_dtype=dtype, device=torch.device("cpu")
                    )
                    setattr(parent_mod, child_name, shell)
                else:
                    child_mod.weight = nn.Parameter(
                        torch.empty((n_rows, emb_dim), dtype=dtype, device="cpu"),
                        requires_grad=False,
                    )
                    shell = child_mod
                cpu_embed_shells[w_key] = (shell, n_rows, emb_dim, split_ngram_parts)

    # Materialize remaining compact non-expert parameters and persistent buffers on `device`
    param_map: dict[str, nn.Parameter] = {}
    buffer_map: dict[str, torch.Tensor] = {}
    for mod_name, mod in model.named_modules():
        for pname, p in list(mod.named_parameters(recurse=False)):
            full_name = f"{mod_name}.{pname}" if mod_name else pname
            if full_name in cpu_embed_shells:
                continue
            if p.device.type == "meta":
                p_dev = torch.device("cpu") if _is_no_placement_param(full_name, no_place) else device
                if p.dtype == torch.float32 and (full_name.endswith(".A_log") or full_name.endswith(".dt_bias")):
                    p_dtype = torch.float32
                else:
                    p_dtype = dtype if p.is_floating_point() else p.dtype
                new_p = nn.Parameter(
                    torch.empty(p.shape, dtype=p_dtype, device=p_dev),
                    requires_grad=False,
                )
                setattr(mod, pname, new_p)
                param_map[full_name] = new_p
            else:
                p.requires_grad_(False)
                param_map[full_name] = p
        non_pers = getattr(mod, "_non_persistent_buffers_set", set())
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf is None or bname in non_pers or buf.device.type != "meta":
                continue
            full_name = f"{mod_name}.{bname}" if mod_name else bname
            new_b = torch.empty(buf.shape, dtype=buf.dtype, device=device)
            mod.register_buffer(bname, new_b, persistent=True)
            buffer_map[full_name] = new_b

    # Re-instantiate rotary_emb on real `device` so non-persistent `inv_freq` buffers are materialized
    if hasattr(lm, "rotary_emb"):
        lm.rotary_emb = type(lm.rotary_emb)(text_cfg).to(device)

    # Resolve safetensors shard map (local dir or HF Hub)
    local_dir = Path(model_id)
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    hf_hub_download_fn = None
    pinned_rev: str | None = None
    single_shard_tmp: str | None = None
    loaded_params: set[str] = set()
    loaded_buffers: set[str] = set()
    loaded_experts: set[str] = set()
    loaded_embeds: set[str] = set()
    split_seen: dict[tuple[int, str], set[int]] = defaultdict(set)
    embed_shard_seen: dict[str, set[int]] = defaultdict(set)

    def _canonical_key(raw_key: str) -> str:
        if raw_key.startswith("model.language_model."):
            return "model." + raw_key[len("model.language_model.") :]
        return raw_key

    def _parse_split_expert_key(ck: str) -> tuple[int, int, str] | None:
        # Matches `model.layers.{l}.mlp.experts.{e}.{gate_proj|up_proj|down_proj}.weight`
        if not ck.startswith("model.layers.") or not ck.endswith(".weight"):
            return None
        parts = ck.split(".")
        if len(parts) == 8 and parts[3] == "mlp" and parts[4] == "experts" and parts[6] in ("gate_proj", "up_proj", "down_proj"):
            l_idx, e_idx = int(parts[2]), int(parts[5])
            if l_idx in layer_experts:
                return l_idx, e_idx, parts[6]
        return None

    def _parse_split_embed_key(ck: str) -> tuple[str, int] | None:
        # Matches `...ngram_embedding.shard_{k}.weight` -> (`...ngram_embedding.weight`, k)
        if not cpu_embed_shells or not ck.endswith(".weight") or ".shard_" not in ck:
            return None
        base, tail = ck.rsplit(".shard_", 1)
        idx_str = tail[: -len(".weight")]
        if not idx_str.isdigit():
            return None
        target_key = f"{base}.weight"
        if target_key in cpu_embed_shells:
            return target_key, int(idx_str)
        return None

    def _stream_embed_rows(
        shell: nn.Module,
        t_slice,
        dst_row_start: int,
        n_rows_part: int,
        chunk_rows: int = 262_144,
    ) -> None:
        for r0 in range(0, n_rows_part, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows_part)
            chunk_t = t_slice[r0:r1]
            if isinstance(shell, Int8FrozenEmbedding):
                src_dev = chunk_t.to(device=device, non_blocking=False)
                q_c, s_c = _pack_int8_rows(src_dev)
                shell.q_weight[dst_row_start + r0 : dst_row_start + r1].copy_(q_c)
                shell.scale[dst_row_start + r0 : dst_row_start + r1].copy_(s_c)
                del src_dev, q_c, s_c
            else:
                shell.weight[dst_row_start + r0 : dst_row_start + r1].copy_(
                    chunk_t.to(device="cpu", dtype=shell.weight.dtype)
                )
            del chunk_t

    try:
        if local_dir.is_dir():
            idx_file = local_dir / "model.safetensors.index.json"
            if idx_file.is_file():
                wm = json.loads(idx_file.read_text())["weight_map"]
                for k, sh in wm.items():
                    shard_to_keys[str((local_dir / sh).resolve())].append(k)
            else:
                sf = (local_dir / "model.safetensors").resolve()
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    shard_to_keys[str(sf)] = list(f.keys())
            fetch_per_shard = False
        else:
            from huggingface_hub import hf_hub_download as hf_hub_download_fn

            try:
                idx_path = hf_hub_download_fn(model_id, "model.safetensors.index.json")
                pinned_rev = _extract_hf_snapshot_revision(Path(idx_path))
                wm = json.loads(Path(idx_path).read_text())["weight_map"]
                for k, sh in wm.items():
                    shard_to_keys[Path(sh).as_posix()].append(k)
                fetch_per_shard = True
            except Exception:
                sf_path, single_shard_tmp = _download_remote_shard(
                    hf_hub_download_fn, model_id, "model.safetensors", evict=evict_hf_shards
                )
                with safe_open(sf_path, framework="pt", device="cpu") as f:
                    shard_to_keys[sf_path] = list(f.keys())
                fetch_per_shard = False

        needed_shards: list[tuple[str, list[tuple[str, str]]]] = []
        for sh, keys in sorted(shard_to_keys.items()):
            pairs = []
            for raw_k in keys:
                ck = _canonical_key(raw_k)
                if (
                    ck in param_map
                    or ck in buffer_map
                    or ck in expert_shells
                    or ck in cpu_embed_shells
                    or _parse_split_expert_key(ck) is not None
                    or _parse_split_embed_key(ck) is not None
                ):
                    pairs.append((raw_k, ck))
            if pairs:
                needed_shards.append((sh, pairs))

        n_shards = len(needed_shards)
        for sh_idx, (sh, pairs) in enumerate(needed_shards, 1):
            shard_tmp: str | None = None
            shard_ok = False
            try:
                if fetch_per_shard:
                    assert hf_hub_download_fn is not None
                    sh_path, shard_tmp = _download_remote_shard(
                        hf_hub_download_fn,
                        model_id,
                        sh,
                        revision=pinned_rev,
                        evict=evict_hf_shards,
                    )
                else:
                    sh_path = sh
                    shard_tmp = single_shard_tmp
                    single_shard_tmp = None
                with safe_open(sh_path, framework="pt", device="cpu") as f:
                    for raw_k, ck in pairs:
                        if ck in expert_shells:
                            q_exp, kind = expert_shells[ck]
                            t_slice = f.get_slice(raw_k)
                            e_cnt = q_exp.num_experts
                            dst_q = q_exp.gu_q if kind == "gu" else q_exp.dn_q
                            dst_s = q_exp.gu_s if kind == "gu" else q_exp.dn_s
                            for s in range(0, e_cnt, chunk_experts):
                                e = min(s + chunk_experts, e_cnt)
                                chunk_t = t_slice[s:e].to(device=device, non_blocking=False)
                                pq, sc = _pack_int4_3d(chunk_t, group_size=group_size)
                                dst_q[s:e].copy_(pq)
                                dst_s[s:e].copy_(sc)
                                del chunk_t, pq, sc
                            del t_slice
                            loaded_experts.add(ck)
                        elif (sp := _parse_split_expert_key(ck)) is not None:
                            l_idx, e_idx, proj = sp
                            q_exp = layer_experts[l_idx]
                            if not (0 <= e_idx < q_exp.num_experts):
                                raise ValueError(
                                    f"Split expert key {raw_k!r} has out-of-range expert index {e_idx} "
                                    f"(expected 0 <= e < {q_exp.num_experts})"
                                )
                            seen_set = split_seen[(l_idx, proj)]
                            if e_idx in seen_set:
                                raise ValueError(
                                    f"Duplicate split expert tensor for layer {l_idx} expert {e_idx} {proj}: {raw_k!r}"
                                )
                            t = f.get_tensor(raw_k).to(device=device, non_blocking=False).unsqueeze(0)
                            pq, sc = _pack_int4_3d(t, group_size=group_size)
                            inter = q_exp.intermediate_dim
                            if proj == "gate_proj":
                                q_exp.gu_q[e_idx : e_idx + 1, :inter].copy_(pq)
                                q_exp.gu_s[e_idx : e_idx + 1, :inter].copy_(sc)
                            elif proj == "up_proj":
                                q_exp.gu_q[e_idx : e_idx + 1, inter:].copy_(pq)
                                q_exp.gu_s[e_idx : e_idx + 1, inter:].copy_(sc)
                            else:
                                q_exp.dn_q[e_idx : e_idx + 1].copy_(pq)
                                q_exp.dn_s[e_idx : e_idx + 1].copy_(sc)
                            del t, pq, sc
                            seen_set.add(e_idx)
                            if (
                                len(split_seen[(l_idx, "gate_proj")]) == q_exp.num_experts
                                and len(split_seen[(l_idx, "up_proj")]) == q_exp.num_experts
                            ):
                                loaded_experts.add(f"model.layers.{l_idx}.mlp.experts.gate_up_proj")
                            if len(split_seen[(l_idx, "down_proj")]) == q_exp.num_experts:
                                loaded_experts.add(f"model.layers.{l_idx}.mlp.experts.down_proj")
                        elif ck in cpu_embed_shells:
                            if embed_shard_seen[ck]:
                                raise ValueError(f"Checkpoint mixes monolithic and sharded embedding keys for {ck!r}")
                            shell, n_rows, emb_dim, _ = cpu_embed_shells[ck]
                            t_slice = f.get_slice(raw_k)
                            t_shape = tuple(t_slice.get_shape())
                            if t_shape != (n_rows, emb_dim):
                                raise ValueError(
                                    f"Embedding {raw_k!r} shape {t_shape} does not match expected {(n_rows, emb_dim)}"
                                )
                            _stream_embed_rows(shell, t_slice, 0, n_rows)
                            del t_slice
                            loaded_embeds.add(ck)
                        elif (esp := _parse_split_embed_key(ck)) is not None:
                            target_key, shard_part = esp
                            if target_key in loaded_embeds and not embed_shard_seen[target_key]:
                                raise ValueError(
                                    f"Checkpoint mixes monolithic and sharded embedding keys for {target_key!r}"
                                )
                            shell, n_rows, emb_dim, n_parts = cpu_embed_shells[target_key]
                            if not (0 <= shard_part < n_parts):
                                raise ValueError(
                                    f"Sharded embedding key {raw_k!r} has out-of-range shard index {shard_part} "
                                    f"(expected 0 <= k < {n_parts})"
                                )
                            seen_e = embed_shard_seen[target_key]
                            if shard_part in seen_e:
                                raise ValueError(f"Duplicate sharded embedding key {raw_k!r}")
                            if n_rows % n_parts != 0:
                                raise ValueError(
                                    f"Embedding {target_key!r} rows={n_rows} not divisible by split_ngram_parts={n_parts}"
                                )
                            part_rows = n_rows // n_parts
                            t_slice = f.get_slice(raw_k)
                            t_shape = tuple(t_slice.get_shape())
                            if t_shape != (part_rows, emb_dim):
                                raise ValueError(
                                    f"Sharded embedding {raw_k!r} shape {t_shape} != expected {(part_rows, emb_dim)}"
                                )
                            _stream_embed_rows(shell, t_slice, shard_part * part_rows, part_rows)
                            del t_slice
                            seen_e.add(shard_part)
                            if len(seen_e) == n_parts:
                                loaded_embeds.add(target_key)
                        elif ck in buffer_map:
                            buf = buffer_map[ck]
                            t = f.get_tensor(raw_k)
                            buf.copy_(t.to(device=buf.device, dtype=buf.dtype))
                            del t
                            loaded_buffers.add(ck)
                        else:
                            p = param_map[ck]
                            t = f.get_tensor(raw_k)
                            p.copy_(t.to(device=p.device, dtype=p.dtype))
                            del t
                            loaded_params.add(ck)
                shard_ok = True
            finally:
                if shard_tmp is not None:
                    _rmtree_private_dir(shard_tmp, raise_on_error=shard_ok)
            if device.type == "cuda" and (sh_idx % 4 == 0 or sh_idx == n_shards):
                torch.cuda.empty_cache()
            if n_shards >= 16 and (sh_idx % 10 == 0 or sh_idx == n_shards):
                print(f"  [moe-int4] streamed shard {sh_idx}/{n_shards}", flush=True)
    finally:
        if single_shard_tmp is not None:
            _rmtree_private_dir(single_shard_tmp, raise_on_error=False)

    if "lm_head.weight" in param_map and "lm_head.weight" not in loaded_params and getattr(text_cfg, "tie_word_embeddings", False):
        model.tie_weights()
        loaded_params.add("lm_head.weight")

    missing_p = sorted(set(param_map.keys()) - loaded_params)
    missing_b = sorted(set(buffer_map.keys()) - loaded_buffers)
    missing_e = sorted(set(expert_shells.keys()) - loaded_experts)
    missing_emb = sorted(set(cpu_embed_shells.keys()) - loaded_embeds)
    if missing_p or missing_b or missing_e or missing_emb:
        raise RuntimeError(
            f"Streaming INT4 MoE load missing {len(missing_p)} params ({missing_p[:5]}), "
            f"{len(missing_b)} buffers ({missing_b[:5]}), "
            f"{len(missing_e)} expert tensors ({missing_e[:5]}), "
            f"and {len(missing_emb)} CPU embeddings ({missing_emb[:5]})"
        )

    if cpu_embed_shells:
        mode = "INT8" if ple_int8 else str(dtype).replace("torch.", "")
        print(
            f"  [moe-int4] kept {len(cpu_embed_shells)} CPU-resident embedding table(s) ({mode}).",
            flush=True,
        )
    if n_cpu_layers > 0:
        print(
            f"  [moe-int4] placement: {n_gpu_layers} MoE layers on {device}, "
            f"{n_cpu_layers} on CPU ({n_cpu_pinned} pinned, {n_cpu_layers - n_cpu_pinned} pageable).",
            flush=True,
        )

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model.eval(), n_quant


class _FrozenLoraLinear(nn.Module):
    """Frozen additive LoRA wrapper for quantized Linear layers (e.g. bitsandbytes NF4)."""

    def __init__(
        self,
        base_layer: nn.Module,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scale: float,
        *,
        compute_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        dev = base_layer.weight.device
        self.register_buffer("lora_a", lora_a.to(device=dev, dtype=compute_dtype).contiguous())
        self.register_buffer("lora_b", lora_b.to(device=dev, dtype=compute_dtype).contiguous())
        self.scale = float(scale)

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return getattr(self.base_layer, "bias", None)

    @property
    def in_features(self) -> int:
        return int(self.base_layer.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base_layer.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        delta = F.linear(F.linear(x.to(dtype=self.lora_a.dtype), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(dtype=out.dtype)


def _match_peft_pattern(pattern: dict | None, module_name: str, default_val: float | int):
    """Match PEFT `rank_pattern` / `alpha_pattern` using PEFT's exact `get_pattern_key` rule."""
    if not pattern:
        return default_val
    for key, val in pattern.items():
        if re.match(rf"(.*\.)?({key})$", module_name) is not None:
            return val
    return default_val


def _is_commit_sha(rev: str | None) -> bool:
    return isinstance(rev, str) and len(rev) == 40 and all(c in "0123456789abcdefABCDEF" for c in rev)


def _extract_hf_snapshot_revision(path: Path) -> str | None:
    parts = path.parts
    for i, part in enumerate(parts[:-1]):
        if part == "snapshots":
            rev = parts[i + 1]
            if _is_commit_sha(rev):
                return rev
    return None


def _resolve_peft_lora_files(
    peft_lora_id: str | Path,
    *,
    revision: str | None = None,
) -> tuple[Path, Path, bool, str | None, str]:
    local_dir = Path(peft_lora_id)
    if local_dir.is_dir():
        for sub in ("", "vllm"):
            base = (local_dir / sub if sub else local_dir).resolve()
            cfg_p = base / "adapter_config.json"
            w_p = base / "adapter_model.safetensors"
            if cfg_p.is_file() and w_p.is_file():
                return cfg_p, w_p, True, None, str(base)
        raise FileNotFoundError(
            f"PEFT LoRA files (adapter_config.json + adapter_model.safetensors) not found in {local_dir}"
        )

    from huggingface_hub import HfApi, hf_hub_download

    repo_id = str(peft_lora_id)
    pinned_rev: str | None = revision if _is_commit_sha(revision) else None
    if pinned_rev is None:
        try:
            info_kw: dict = {"revision": revision} if revision else {}
            sha = getattr(HfApi().model_info(repo_id, **info_kw), "sha", None)
            if _is_commit_sha(sha):
                pinned_rev = sha
        except Exception:
            pinned_rev = None

    last_err: Exception | None = None
    for sub in ("", "vllm/"):
        try:
            cfg_rev_arg = pinned_rev or revision
            dl_cfg_kw: dict = {"revision": cfg_rev_arg} if cfg_rev_arg else {}
            cfg_p = Path(hf_hub_download(repo_id, f"{sub}adapter_config.json", **dl_cfg_kw))
            file_rev = pinned_rev or _extract_hf_snapshot_revision(cfg_p)
            w_rev_arg = file_rev or revision
            dl_w_kw: dict = {"revision": w_rev_arg} if w_rev_arg else {}
            w_p = Path(hf_hub_download(repo_id, f"{sub}adapter_model.safetensors", **dl_w_kw))
            resolved_rev = file_rev or _extract_hf_snapshot_revision(w_p) or (revision if _is_commit_sha(revision) else None)
            return cfg_p, w_p, False, resolved_rev, repo_id
        except Exception as err:
            last_err = err
    raise FileNotFoundError(
        f"Failed to download PEFT LoRA adapter_config.json + adapter_model.safetensors from {repo_id!r}: {last_err}"
    ) from last_err


def _sha256_peft_lora_bytes(cfg_bytes: bytes, weights_bytes: bytes) -> str:
    h = hashlib.sha256()
    h.update(cfg_bytes)
    h.update(b"\0")
    h.update(weights_bytes)
    h.update(b"\0")
    return h.hexdigest()


def _sha256_peft_lora_files(cfg_path: Path, weights_path: Path) -> str:
    h = hashlib.sha256()
    for p in (cfg_path, weights_path):
        with p.open("rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def resolve_peft_lora_identity(
    peft_lora_id: str | Path,
    *,
    revision: str | None = None,
) -> dict[str, str | None]:
    """Resolve canonical source dir / pinned Hub commit and content SHA-256 for a PEFT LoRA adapter."""
    cfg_path, weights_path, _, resolved_rev, source = _resolve_peft_lora_files(peft_lora_id, revision=revision)
    return {
        "source": source,
        "sha256": _sha256_peft_lora_files(cfg_path, weights_path),
        "revision": resolved_rev,
        "cfg_path": str(cfg_path),
        "weights_path": str(weights_path),
    }


def merge_peft_lora_into_hf_model(
    model: nn.Module,
    peft_lora_id: str | Path,
    *,
    compute_dtype: torch.dtype | None = None,
    revision: str | None = None,
    expected_sha256: str | None = None,
) -> tuple[int, int]:
    """Apply a PEFT LoRA adapter onto an HF teacher model without requiring the `peft` package.

    Validates the full adapter (config, digest, every target module, pair completeness, and shapes)
    against immutable file bytes before mutating any module. Floating-point `nn.Linear` layers are
    merged with FP32 accumulation (`W + scale * B @ A`), cloning any weight shared with another
    module (e.g. tied `lm_head` / `embed_tokens`) so the tied peer is never mutated. Quantized
    linear layers (e.g. bitsandbytes NF4 `Linear4bit`) are wrapped with `_FrozenLoraLinear`.
    """
    from safetensors.torch import load as load_safetensors_bytes

    cfg_path, weights_path, _, _, _ = _resolve_peft_lora_files(peft_lora_id, revision=revision)
    cfg_bytes = cfg_path.read_bytes()
    weights_bytes = weights_path.read_bytes()
    actual_sha256 = _sha256_peft_lora_bytes(cfg_bytes, weights_bytes)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"PEFT LoRA content changed before merge for {peft_lora_id!r}: "
            f"expected sha256 {expected_sha256!r}, got {actual_sha256!r}"
        )

    cfg = json.loads(cfg_bytes.decode("utf-8"))
    del cfg_bytes

    peft_type = str(cfg.get("peft_type", "")).upper()
    if peft_type != "LORA":
        raise ValueError(f"Unsupported PEFT adapter type {peft_type!r} in {peft_lora_id!r} (expected 'LORA')")
    init_w = cfg.get("init_lora_weights", True)
    if not (type(init_w) is bool or init_w == "gaussian"):
        raise ValueError(
            f"Unsupported PEFT LoRA `init_lora_weights={init_w!r}` in {peft_lora_id!r} "
            "(only additive True/False/'gaussian' initializers are supported; convert PiSSA/OLoRA adapters first)"
        )
    for bad_flag in (
        "use_dora",
        "fan_in_fan_out",
        "lora_bias",
        "use_qalora",
        "alora_invocation_tokens",
        "trainable_token_indices",
        "use_bdlora",
        "corda_config",
        "eva_config",
        "loftq_config",
        "megatron_config",
        "arrow_config",
        "layer_replication",
        "ensure_weight_tying",
    ):
        if cfg.get(bad_flag):
            raise ValueError(f"Unsupported PEFT LoRA option `{bad_flag}={cfg[bad_flag]!r}` in {peft_lora_id!r}")
    if cfg.get("modules_to_save"):
        raise ValueError(f"Unsupported PEFT LoRA `modules_to_save` in {peft_lora_id!r}: {cfg['modules_to_save']!r}")
    if cfg.get("target_parameters"):
        raise ValueError(
            f"Unsupported PEFT LoRA `target_parameters` in {peft_lora_id!r}: {cfg['target_parameters']!r}"
        )

    base_r = int(cfg["r"])
    base_alpha = float(cfg["lora_alpha"])
    if base_r <= 0:
        raise ValueError(f"Invalid PEFT LoRA rank r={base_r} in {peft_lora_id!r}")
    use_rslora = bool(cfg.get("use_rslora", False))
    rank_pattern = cfg.get("rank_pattern") or {}
    alpha_pattern = cfg.get("alpha_pattern") or {}

    named_modules = dict(model.named_modules())

    def _resolve_target_name(raw_prefix: str) -> str:
        name = raw_prefix
        while name.startswith("base_model.model."):
            name = name[len("base_model.model.") :]
        candidates = [name]
        if name.startswith("model.language_model."):
            candidates.append("model." + name[len("model.language_model.") :])
        elif name.startswith("model."):
            candidates.append("model.language_model." + name[len("model.") :])
        for cand in candidates:
            if cand in named_modules:
                return cand
        raise ValueError(f"PEFT LoRA target module not found in model: {raw_prefix!r} (tried {candidates})")

    # Load immutable verified tensor bytes once, then validate the entire plan before any mutation.
    tensors = load_safetensors_bytes(weights_bytes)
    del weights_bytes

    pairs: dict[str, dict[str, str]] = {}
    for k in tensors.keys():
        if k.endswith(".lora_A.weight"):
            mod_raw, kind = k[: -len(".lora_A.weight")], "A"
        elif k.endswith(".lora_B.weight"):
            mod_raw, kind = k[: -len(".lora_B.weight")], "B"
        elif k.endswith(".lora_A.default.weight"):
            mod_raw, kind = k[: -len(".lora_A.default.weight")], "A"
        elif k.endswith(".lora_B.default.weight"):
            mod_raw, kind = k[: -len(".lora_B.default.weight")], "B"
        else:
            raise ValueError(f"Unexpected tensor key in PEFT LoRA {peft_lora_id!r}: {k!r}")
        slot = pairs.setdefault(mod_raw, {})
        if kind in slot:
            raise ValueError(f"Duplicate PEFT LoRA {kind} tensor for module {mod_raw!r}")
        slot[kind] = k

    if not pairs:
        raise ValueError(f"PEFT LoRA {peft_lora_id!r} contains no LoRA A/B weight pairs")

    # Phase 1: Full pre-flight validation (zero model mutation if anything fails)
    plan: list[tuple[str, str, str, float, str]] = []
    seen_targets: set[str] = set()
    for mod_raw, ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            raise ValueError(f"Incomplete PEFT LoRA pair for module {mod_raw!r}: has {sorted(ab.keys())}")
        stripped_raw = mod_raw
        while stripped_raw.startswith("base_model.model."):
            stripped_raw = stripped_raw[len("base_model.model.") :]
        target_name = _resolve_target_name(mod_raw)
        if target_name in seen_targets:
            raise ValueError(f"Duplicate PEFT LoRA entries targeting the same module {target_name!r}")
        seen_targets.add(target_name)
        mod = named_modules[target_name]

        # Match PEFT rank/alpha patterns against the adapter's original module name (not remapped path)
        r_mod = int(_match_peft_pattern(rank_pattern, stripped_raw, base_r))
        alpha_mod = float(_match_peft_pattern(alpha_pattern, stripped_raw, base_alpha))
        if r_mod <= 0:
            raise ValueError(f"Invalid PEFT LoRA rank {r_mod} for {target_name!r}")
        scale = alpha_mod / (math.sqrt(r_mod) if use_rslora else float(r_mod))

        a = tensors[ab["A"]]
        b = tensors[ab["B"]]
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(
                f"Expected 2D PEFT LoRA tensors for {target_name!r}, got A={tuple(a.shape)}, B={tuple(b.shape)}"
            )
        if a.shape[0] != r_mod or b.shape[1] != r_mod:
            raise ValueError(
                f"PEFT LoRA rank mismatch for {target_name!r}: expected r={r_mod}, "
                f"got A={tuple(a.shape)}, B={tuple(b.shape)}"
            )

        in_f = getattr(mod, "in_features", None)
        out_f = getattr(mod, "out_features", None)
        if in_f is None or out_f is None:
            raise TypeError(f"PEFT LoRA target {target_name!r} ({type(mod).__name__}) is not a Linear module")
        if a.shape[1] != int(in_f) or b.shape[0] != int(out_f):
            raise ValueError(
                f"PEFT LoRA shape mismatch for {target_name!r}: module is ({out_f}, {in_f}), "
                f"got A={tuple(a.shape)}, B={tuple(b.shape)}"
            )

        if (
            isinstance(mod, nn.Linear)
            and mod.weight.is_floating_point()
            and not hasattr(mod.weight, "quant_state")
        ):
            mode = "merge"
        elif hasattr(mod, "weight") and hasattr(mod.weight, "quant_state"):
            mode = "wrap"
        else:
            raise TypeError(
                f"PEFT LoRA target {target_name!r} ({type(mod).__name__}, dtype={getattr(getattr(mod, 'weight', None), 'dtype', None)}) "
                "cannot be merged or wrapped"
            )
        plan.append((target_name, ab["A"], ab["B"], scale, mode))

    # Phase 2a: Compute and stage ALL dense merged weights (on CPU when GPU-backed so VRAM stays O(1)),
    # untied/independent clones, and quantized wrappers BEFORE publishing any mutation to `model`.
    # If any allocation or BLAS workspace call fails (e.g. CUDA OOM on target k), `model` stays 100% untouched.
    def _has_internal_overlap(t: torch.Tensor) -> bool:
        if t.is_contiguous():
            return False
        dims = [(abs(int(st)), int(sz)) for sz, st in zip(t.shape, t.stride()) if int(sz) > 1]
        if not dims:
            return False
        if any(st == 0 for st, _ in dims):
            return True
        dims.sort(key=lambda pair: pair[0])
        max_offset = 0
        for st, sz in dims:
            if st <= max_offset:
                return True
            max_offset += (sz - 1) * st
        return False

    storage_owners: dict[int, set[str]] = {}
    for pname, p in model.named_parameters(remove_duplicate=False):
        try:
            ptr = p.untyped_storage().data_ptr()
        except Exception:
            continue
        storage_owners.setdefault(ptr, set()).add(pname)

    max_w_elems: dict[torch.device, int] = {}
    max_a_elems: dict[torch.device, int] = {}
    max_b_elems: dict[torch.device, int] = {}
    staged_untied: dict[str, nn.Parameter] = {}
    staged_wrapped: dict[str, _FrozenLoraLinear] = {}
    staged_merged: dict[str, torch.Tensor] = {}
    staged_owners_sim: dict[int, set[str]] = {ptr: set(names) for ptr, names in storage_owners.items()}

    with torch.no_grad():
        for target_name, a_key, b_key, scale, mode in plan:
            mod = named_modules[target_name]
            a = tensors[a_key]
            b = tensors[b_key]
            if mode == "merge":
                w = mod.weight
                dev = w.device
                max_w_elems[dev] = max(max_w_elems.get(dev, 0), w.numel())
                max_a_elems[dev] = max(max_a_elems.get(dev, 0), a.numel())
                max_b_elems[dev] = max(max_b_elems.get(dev, 0), b.numel())
                ptr = w.untyped_storage().data_ptr()
                owners = staged_owners_sim.get(ptr, set())
                if len(owners) > 1 or _has_internal_overlap(w):
                    w_key = f"{target_name}.weight" if target_name else "weight"
                    owners.discard(w_key)
                    staged_untied[target_name] = nn.Parameter(
                        torch.empty(w.shape, device=w.device, dtype=w.dtype),
                        requires_grad=w.requires_grad,
                    )
            else:
                c_dtype = compute_dtype if compute_dtype is not None else torch.bfloat16
                staged_wrapped[target_name] = _FrozenLoraLinear(mod, a, b, scale, compute_dtype=c_dtype)

        scratch_by_dev: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {
            dev: (
                torch.empty(max_w_elems[dev], device=dev, dtype=torch.float32),
                torch.empty(max_a_elems[dev], device=dev, dtype=torch.float32),
                torch.empty(max_b_elems[dev], device=dev, dtype=torch.float32),
            )
            for dev in max_w_elems
        }

        for target_name, a_key, b_key, scale, mode in plan:
            if mode != "merge":
                continue
            mod = named_modules[target_name]
            w = mod.weight
            out_f, in_f = w.shape
            a = tensors[a_key]
            b = tensors[b_key]
            r_mod = a.shape[0]
            s_w, s_a, s_b = scratch_by_dev[w.device]
            buf_w = s_w[: out_f * in_f].view(out_f, in_f)
            buf_a = s_a[: r_mod * in_f].view(r_mod, in_f)
            buf_b = s_b[: out_f * r_mod].view(out_f, r_mod)
            buf_w.copy_(w)
            buf_a.copy_(a)
            buf_b.copy_(b)
            buf_w.addmm_(buf_b, buf_a, beta=1.0, alpha=scale)
            # Stage finished weight in host RAM (`copy=True` so CPU FP32 never aliases `scratch_by_dev`),
            # except noncontiguous untied GPU weights which stage on `w.device` so Phase 2b `copy_` never allocates.
            stage_dev = (
                w.device
                if (w.device.type != "cpu" and not w.is_contiguous() and target_name not in staged_untied)
                else "cpu"
            )
            staged_merged[target_name] = buf_w.to(device=stage_dev, dtype=w.dtype, copy=True).contiguous()

        scratch_by_dev.clear()
        tensors.clear()

        # Phase 2b: Atomic publish (zero remaining matmuls or scratch allocations)
        n_merged = 0
        n_wrapped = 0
        for target_name, _, _, _, mode in plan:
            mod = named_modules[target_name]
            if mode == "merge":
                merged_cpu = staged_merged.pop(target_name)
                if target_name in staged_untied:
                    new_param = staged_untied.pop(target_name)
                    new_param.data.copy_(merged_cpu)
                    mod.weight = new_param
                else:
                    mod.weight.data.copy_(merged_cpu)
                del merged_cpu
                n_merged += 1
            else:
                parent_name, _, child_name = target_name.rpartition(".")
                parent = named_modules[parent_name] if parent_name else model
                wrapped = staged_wrapped.pop(target_name)
                setattr(parent, child_name, wrapped)
                named_modules[target_name] = wrapped
                n_wrapped += 1

    return n_merged, n_wrapped
