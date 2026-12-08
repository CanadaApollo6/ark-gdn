from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

MixerType = Literal["ark_gdn", "ark_v1", "gdn_hybrid", "gdn_only", "full_attn"]
PosEncoding = Literal["rope", "fox", "nope"]
RouterLossMode = Literal["gdn_residual_kl", "actual_gdn_kl", "ark_v1_kl"]


@dataclass
class ArkGDNConfig:
    """Configuration for Ark-GDN and matched ablation baselines.

    mixer_type selects the attention/recurrence family behind one shared backbone:
      - "ark_gdn":    Per-token routed Gated DeltaNet + packed exponential attention (Ark v2).
      - "ark_v1":     Per-token routed scalar (1+elu) linear + packed FoX attention (Ark v1 baseline).
      - "gdn_hybrid": Fixed layer hybrid interleaving full attention every `hybrid_attn_every` layers.
      - "gdn_only":   Pure Gated DeltaNet in every layer.
      - "full_attn":  Standard GQA softmax Transformer in every layer.
    """

    vocab_size: int = 32_000
    hidden_size: int = 768
    intermediate_size: int = 2_048
    num_hidden_layers: int = 12
    num_heads: int = 12
    num_kv_heads: int = 4
    head_dim: int = 64
    max_position_embeddings: int = 8_192
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    # Mixer & positional encoding
    mixer_type: MixerType = "ark_gdn"
    pos_encoding: PosEncoding = "rope"
    hybrid_attn_every: int = 4

    # Ark routing & budget
    router_threshold: float = 0.5
    router_bias: bool = True
    router_bias_init: float = 0.0
    target_kv_budget: float = 0.10
    num_aux_queries: int = 10
    # Note: actual_gdn_kl only differs from gdn_residual_kl when gdn_exclusive_mask=True
    # (when False, the forward GDN output is already unmasked).
    router_loss_mode: RouterLossMode = "gdn_residual_kl"
    detach_router_inputs: bool = True
    alignment_weight: float = 1.0
    budget_lambda_init: float = 0.5
    budget_lambda_lr: float = 0.05
    budget_lambda_max: float = 100.0
    budget_ema_momentum: float = 0.9

    # Branch design
    qkv_bias: bool = False
    qk_norm: bool = True
    gdn_lora_rank: int = 32
    use_gdn_short_conv: bool = True
    conv_kernel_size: int = 4
    # Continuous GDN (False) avoids punching non-commutative holes in the delta-rule state
    # and eliminates the extra unmasked GDN pass in router loss; set True to ablate exclusive masking.
    gdn_exclusive_mask: bool = False
    use_output_gate: bool = True
    use_output_norm: bool = True
    init_mass_bias: float = 1.0
    gdn_allow_neg_eigval: bool = False

    # Paged KV cache block size (for inference)
    kv_block_size: int = 32

    def __post_init__(self) -> None:
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if not 0.0 <= self.target_kv_budget <= 1.0:
            raise ValueError(f"target_kv_budget must be in [0, 1], got {self.target_kv_budget}")
        if not 0.0 < self.router_threshold < 1.0:
            raise ValueError(f"router_threshold must be in (0, 1), got {self.router_threshold}")
        if self.mixer_type == "ark_v1":
            # Ark v1 requires positive linear attention + temporal decay (no RoPE, no conv per Table 8).
            self.pos_encoding = "fox"
            self.router_loss_mode = "ark_v1_kl"
            self.use_gdn_short_conv = False

    @property
    def num_kv_groups(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def target_linear_fraction(self) -> float:
        return 1.0 - self.target_kv_budget

    def layer_mixer_type(self, layer_idx: int) -> Literal["ark_gdn", "ark_v1", "gdn_only", "full_attn"]:
        if self.mixer_type == "gdn_hybrid":
            if (layer_idx + 1) % self.hybrid_attn_every == 0:
                return "full_attn"
            return "gdn_only"
        return self.mixer_type

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load_json(cls, path: str | Path) -> "ArkGDNConfig":
        return cls(**json.loads(Path(path).read_text()))

    @classmethod
    def preset(cls, name: str, **overrides) -> "ArkGDNConfig":
        presets = {
            # Fast synthetic multi-key bakeoff (~8M params, trains in minutes on RTX 3090 / Colab T4)
            "tiny": dict(
                vocab_size=512,
                hidden_size=256,
                intermediate_size=688,
                num_hidden_layers=4,
                num_heads=8,
                num_kv_heads=2,
                head_dim=32,
                max_position_embeddings=4_096,
                gdn_lora_rank=16,
            ),
            # 150M prototype (3B-5B tokens on 3090 / Colab L4/A100)
            "150m": dict(
                vocab_size=32_000,
                hidden_size=768,
                intermediate_size=2_048,
                num_hidden_layers=12,
                num_heads=12,
                num_kv_heads=4,
                head_dim=64,
                max_position_embeddings=8_192,
                gdn_lora_rank=32,
            ),
            # 400M scale matching Ark paper Table 1 / Table 11 (24L, d=1024, 16Q/4KV, head_dim=64)
            "400m": dict(
                vocab_size=32_000,
                hidden_size=1_024,
                intermediate_size=2_816,
                num_hidden_layers=24,
                num_heads=16,
                num_kv_heads=4,
                head_dim=64,
                max_position_embeddings=8_192,
                gdn_lora_rank=64,
            ),
        }
        if name not in presets:
            raise ValueError(f"unknown preset {name!r}; expected one of {sorted(presets)}")
        params = dict(presets[name])
        params.update(overrides)
        return cls(**params)
