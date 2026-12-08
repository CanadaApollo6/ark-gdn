from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ark_gdn.config import ArkGDNConfig
from ark_gdn.model import ArkGDNForCausalLM
from ark_gdn.routing import AdaptiveBudgetController


def _copy_linear(dst: nn.Linear, src: nn.Linear) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight.to(dtype=dst.weight.dtype))
        if dst.bias is not None and src.bias is not None:
            dst.bias.copy_(src.bias.to(dtype=dst.bias.dtype))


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

        for dst_block, src_layer in zip(student.layers, inner.layers):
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
    """Exact token-mean KL + optional causal CE without materializing full FP32 [B, T, V] intermediates."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        ce_targets: torch.Tensor | None,
        kl_weight: float,
        chunk_tokens: int = 256,
    ) -> torch.Tensor:
        s_flat = student_logits.reshape(-1, student_logits.shape[-1])
        t_flat = teacher_logits.reshape(-1, teacher_logits.shape[-1])
        y_flat = ce_targets.reshape(-1) if ce_targets is not None else None
        n_kl = s_flat.shape[0]
        n_ce = int((y_flat != -100).sum().item()) if y_flat is not None else 0

        kl_sum = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        ce_sum = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        for start in range(0, n_kl, chunk_tokens):
            end = min(start + chunk_tokens, n_kl)
            log_q = F.log_softmax(s_flat[start:end].float(), dim=-1)
            p = F.softmax(t_flat[start:end].float(), dim=-1)
            kl_sum = kl_sum + F.kl_div(log_q, p, reduction="sum")
            if y_flat is not None and n_ce > 0:
                ce_sum = ce_sum + F.nll_loss(log_q, y_flat[start:end], ignore_index=-100, reduction="sum")

        ctx.save_for_backward(student_logits, teacher_logits, ce_targets)
        ctx.kl_weight = kl_weight
        ctx.n_ce = n_ce
        ctx.chunk_tokens = chunk_tokens
        total = kl_weight * (kl_sum / max(n_kl, 1))
        if y_flat is not None and n_ce > 0:
            total = total + (ce_sum / n_ce)
        return total

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        student_logits, teacher_logits, ce_targets = ctx.saved_tensors
        chunk_tokens = ctx.chunk_tokens
        s_flat = student_logits.reshape(-1, student_logits.shape[-1])
        t_flat = teacher_logits.reshape(-1, teacher_logits.shape[-1])
        y_flat = ce_targets.reshape(-1) if ce_targets is not None else None
        n_kl = s_flat.shape[0]
        n_ce = ctx.n_ce

        grad_flat = torch.empty_like(s_flat)
        g = grad_output.float()
        kl_scale = g * ctx.kl_weight / max(n_kl, 1)
        ce_scale = g / n_ce if n_ce > 0 else None

        for start in range(0, n_kl, chunk_tokens):
            end = min(start + chunk_tokens, n_kl)
            q = F.softmax(s_flat[start:end].float(), dim=-1)
            p = F.softmax(t_flat[start:end].float(), dim=-1)
            grad_c = (q - p) * kl_scale
            if y_flat is not None and ce_scale is not None:
                y_c = y_flat[start:end]
                valid = y_c != -100
                if valid.any():
                    idx = valid.nonzero(as_tuple=True)[0]
                    grad_c[idx] += q[idx] * ce_scale
                    grad_c[idx, y_c[idx]] -= ce_scale
            grad_flat[start:end] = grad_c.to(s_flat.dtype)
        return grad_flat.view_as(student_logits), None, None, None, None


def chunked_logit_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    labels: torch.Tensor | None = None,
    kl_weight: float = 1.0,
    chunk_tokens: int = 256,
) -> torch.Tensor:
    ce_targets: torch.Tensor | None = None
    if labels is not None:
        ce_targets = torch.full_like(labels, -100)
        ce_targets[:, :-1] = labels[:, 1:]
    return _ChunkedLogitKL.apply(  # type: ignore[return-value]
        student_logits, teacher_logits.detach(), ce_targets, float(kl_weight), chunk_tokens
    )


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
