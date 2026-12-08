from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


def logit_threshold(probability: float) -> float:
    """Convert a routing probability threshold tau in (0, 1) to logit space."""
    p = float(probability)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"router threshold must be in [0, 1], got {p}")
    if p == 0.0:
        return -math.inf
    if p == 1.0:
        return math.inf
    return math.log(p) - math.log1p(-p)


def compute_routing(
    router_logits: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable router retention scores and hard binary KV masks.

    Args:
        router_logits: [B, T, H_kv] raw router logits.
        threshold: probability threshold tau; tokens with sigmoid(logit) > tau stay in KV.

    Returns:
        scores:    [B, T, H_kv] float32 retention probabilities r_tilde in (0, 1).
        keep_mask: [B, T, H_kv] bool hard decision (True => keep in KV, False => fold into GDN).
    """
    logits_f32 = router_logits.float()
    scores = torch.sigmoid(logits_f32)
    keep_mask = logits_f32 > logit_threshold(threshold)
    return scores, keep_mask


class RouterStats(nn.Module):
    """Running per-KV-head retention statistics for telemetry."""

    def __init__(self, num_kv_heads: int) -> None:
        super().__init__()
        self.num_kv_heads = num_kv_heads
        self.register_buffer("total_tokens", torch.zeros(1, dtype=torch.long), persistent=False)
        self.register_buffer("kept_per_head", torch.zeros(num_kv_heads, dtype=torch.long), persistent=False)
        self.register_buffer("mean_score_sum", torch.zeros(num_kv_heads, dtype=torch.float64), persistent=False)

    @torch.no_grad()
    def update(self, scores: torch.Tensor, keep_mask: torch.Tensor) -> None:
        # scores, keep_mask: [B, T, H_kv]
        n = keep_mask.shape[0] * keep_mask.shape[1]
        if n == 0:
            return
        self.total_tokens.add_(n)
        self.kept_per_head.add_(keep_mask.sum(dim=(0, 1), dtype=torch.long))
        self.mean_score_sum.add_(scores.detach().double().sum(dim=(0, 1)))

    @torch.no_grad()
    def reset(self) -> None:
        self.total_tokens.zero_()
        self.kept_per_head.zero_()
        self.mean_score_sum.zero_()

    @torch.no_grad()
    def summary(self) -> dict[str, float | list[float]]:
        total = max(int(self.total_tokens.item()), 1)
        head_kv = (self.kept_per_head.double() / total).tolist()
        head_score = (self.mean_score_sum / total).tolist()
        return {
            "kv_fraction": sum(head_kv) / len(head_kv),
            "linear_fraction": 1.0 - (sum(head_kv) / len(head_kv)),
            "head_kv_fraction": head_kv,
            "head_mean_score": head_score,
        }


@dataclass
class AdaptiveBudgetController:
    """Adaptive dual-ascent penalty weight lambda_budget (Ark Eq. 9).

    Grows lambda_budget when the batch's realized linear (compressed) fraction
    falls short of target_linear_fraction, and shrinks it once compressed enough.
    """

    target_linear_fraction: float = 0.90
    lambda_budget: float = 0.5
    lr: float = 0.05
    lambda_max: float = 100.0
    ema_momentum: float = 0.9
    ema_shortfall: float = 0.0
    initialized: bool = False

    def step(self, realized_linear_fraction: float) -> float:
        shortfall = self.target_linear_fraction - float(realized_linear_fraction)
        if not self.initialized:
            self.ema_shortfall = shortfall
            self.initialized = True
        else:
            m = self.ema_momentum
            self.ema_shortfall = m * self.ema_shortfall + (1.0 - m) * shortfall
        self.lambda_budget = min(max(self.lambda_budget + self.lr * self.ema_shortfall, 0.0), self.lambda_max)
        return self.lambda_budget
