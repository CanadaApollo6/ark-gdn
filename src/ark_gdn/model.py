from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ark_gdn.aux_loss import pooled_budget_loss, sample_query_indices
from ark_gdn.cache import PagedArkCache
from ark_gdn.config import ArkGDNConfig
from ark_gdn.layer import ArkGDNLayer, ForceRouting, RMSNorm, RotaryEmbedding, SwiGLUMLP


@dataclass
class ModelOutput:
    logits: torch.Tensor
    lm_loss: torch.Tensor | None = None
    approx_loss: torch.Tensor | None = None
    budget_loss: torch.Tensor | None = None
    total_loss: torch.Tensor | None = None
    realized_linear_fraction: float | None = None
    cache: PagedArkCache | None = None


class ArkGDNBlock(nn.Module):
    def __init__(self, config: ArkGDNConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = ArkGDNLayer(config, layer_idx)
        self.mlp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rotary: RotaryEmbedding | None = None,
        cache: PagedArkCache | None = None,
        query_idx: torch.Tensor | None = None,
        force_routing: ForceRouting = "learned",
        return_aux: bool = False,
    ):
        layer_out = self.mixer(
            self.attn_norm(x),
            rotary=rotary,
            cache=cache,
            query_idx=query_idx,
            force_routing=force_routing,
            return_aux=return_aux,
        )
        x = x + layer_out.hidden_states
        x = x + self.mlp(self.mlp_norm(x))
        return x, layer_out


class ArkGDNForCausalLM(nn.Module):
    def __init__(self, config: ArkGDNConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary = (
            RotaryEmbedding(config.head_dim, config.max_position_embeddings, config.rope_theta)
            if config.pos_encoding == "rope"
            else None
        )
        self.layers = nn.ModuleList([ArkGDNBlock(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_std = std / ((2 * self.config.num_hidden_layers) ** 0.5)
        for name, module in self.named_modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Linear):
                if name.endswith(("q_rec_lora_b", "k_rec_lora_b", "mass_proj")):
                    continue
                if name.endswith("router_proj"):
                    continue
                s = residual_std if name.endswith(("o_proj", "down_proj")) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def create_cache(
        self,
        batch_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        initial_blocks: int = 8,
    ) -> PagedArkCache:
        p = next(self.parameters())
        cache = PagedArkCache(
            num_layers=self.config.num_hidden_layers,
            batch_size=batch_size,
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            block_size=self.config.kv_block_size,
            dtype=dtype if dtype is not None else p.dtype,
            device=device if device is not None else p.device,
            store_log_f=(self.config.pos_encoding == "fox"),
            initial_blocks=initial_blocks,
        )
        # Drop KV pool on pure-GDN layers so hybrids pay zero KV memory for recurrent layers
        for i, block in enumerate(self.layers):
            if block.mixer.mixer_type == "gdn_only":
                cache.kv_layers[i] = None
        return cache

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        cache: PagedArkCache | None = None,
        lambda_budget: float | None = None,
        force_routing: ForceRouting = "learned",
        compute_aux: bool = False,
    ) -> ModelOutput:
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)

        has_routed = any(b.mixer.has_router for b in self.layers)
        use_aux = compute_aux and has_routed and cache is None and force_routing == "learned"
        query_idx = (
            sample_query_indices(B, T, self.config.num_aux_queries, input_ids.device)
            if use_aux
            else None
        )

        router_scores_list: list[torch.Tensor] = []
        keep_masks_list: list[torch.Tensor] = []
        approx_losses: list[torch.Tensor] = []

        for block in self.layers:
            x, lo = block(
                x,
                rotary=self.rotary,
                cache=cache,
                query_idx=query_idx,
                force_routing=force_routing,
                return_aux=use_aux,
            )
            if lo.router_scores is not None and lo.keep_mask is not None:
                router_scores_list.append(lo.router_scores)
                keep_masks_list.append(lo.keep_mask)
            if lo.approx_loss is not None:
                approx_losses.append(lo.approx_loss)

        if cache is not None:
            cache.seq_len += T

        logits = self.lm_head(self.norm(x))

        lm_loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        approx_loss = None
        budget_loss = None
        realized_lin = None
        total_loss = lm_loss

        if use_aux and router_scores_list:
            approx_loss = torch.stack(approx_losses).mean()
            budget_loss, realized_lin = pooled_budget_loss(
                router_scores_list, keep_masks_list, self.config.target_linear_fraction
            )
            lb = self.config.budget_lambda_init if lambda_budget is None else lambda_budget
            router_total = self.config.alignment_weight * approx_loss + lb * budget_loss
            total_loss = router_total if lm_loss is None else (lm_loss + router_total)
        elif keep_masks_list:
            realized_lin = float(torch.stack(keep_masks_list).logical_not().float().mean().item())

        return ModelOutput(
            logits=logits,
            lm_loss=lm_loss,
            approx_loss=approx_loss,
            budget_loss=budget_loss,
            total_loss=total_loss,
            realized_linear_fraction=realized_lin,
            cache=cache,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        force_routing: ForceRouting = "learned",
    ) -> tuple[torch.Tensor, PagedArkCache]:
        """Autoregressive generation backed by PagedArkCache."""
        B = input_ids.shape[0]
        cache = self.create_cache(B, dtype=next(self.parameters()).dtype, device=input_ids.device)
        out = self.forward(input_ids, cache=cache, force_routing=force_routing)
        next_logits = out.logits[:, -1, :]
        generated = [input_ids]

        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits.float() / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            generated.append(next_tok)
            out = self.forward(next_tok, cache=cache, force_routing=force_routing)
            next_logits = out.logits[:, -1, :]

        return torch.cat(generated, dim=1), cache

    def param_groups(self, weight_decay: float = 0.1) -> list[dict]:
        """Separate decay/no-decay parameter groups honoring Ark router & decay policies."""
        decay, no_decay = [], []
        seen = set()
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if getattr(p, "_no_weight_decay", False) or p.ndim < 2 or "norm" in name or name.endswith(".bias"):
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def reset_router_stats(self) -> None:
        for block in self.layers:
            if block.mixer.router_stats is not None:
                block.mixer.router_stats.reset()

    def collect_router_stats(self) -> dict[str, dict]:
        return {
            f"layer_{i}": block.mixer.router_stats.summary()
            for i, block in enumerate(self.layers)
            if block.mixer.router_stats is not None
        }
