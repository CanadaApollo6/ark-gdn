#!/usr/bin/env python3
"""Path B v2 CLI: Distill a Frozen-Backbone Block-Exit Ark-GDN Side-Adapter for any HF RoPE model.

Keeps 100% of pretrained backbone weights strictly frozen (BF16 on CUDA) and trains ONLY the
lightweight (~1-2%) Block-Exit Ark-GDN side-adapter:
  - Contiguous block-exit causal router (S=4 sinks, W=64 local ring, span=16 blocks):
    O(D) key novelty + local window reuse + value norm + bounded router_sem_scale*tanh(router_proj)
  - Complementary W-delayed signed-V GDN (q/k/v LoRA + decay/write gates + per-channel scale)
  - Decayed effective count merge gate (lse_E - log1p(d_eff) - s_gdn)

Supports Hugging Face streaming corpora (e.g. FineWeb-Edu on Colab) and local file globs
(`--local-train-glob` + `--local-eval-files`), decoupled Stage 1 / Stage 3 sequence lengths
(`--stage3-seq-len`), gradient checkpointing (`--grad-checkpointing`), periodic atomic Drive
checkpointing + `--resume`, optional disjoint-template synthetic retrieval mix (`--niah-mix-prob`),
and multi-length streaming NIAH (`--niah-lengths`).
"""
from __future__ import annotations

import argparse
from collections import deque
import gc
import glob
import itertools
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F

from ark_gdn.distill import (
    _with_frozen_router_snapshot,
    calibrate_block_exit_thresholds,
    convert_hf_to_block_exit_adapter,
    export_side_adapter,
    find_bf16_moe_router_params,
    inject_mixed_boundary_repetitions,
    load_side_adapter,
    stage1_block_exit_transfer,
    stage3_block_exit_kl_recovery,
    stage3b_kl_anchored_sft,
)


def iter_hf_tokens(
    tokenizer,
    dataset_name: str,
    dataset_config: str | None,
    split: str = "train",
) -> Iterator[int]:
    """Single-stream Hugging Face token generator (close via `.close()` in a `finally` block)."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, dataset_config, split=split, streaming=True)
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    while True:
        yielded = False
        for row in ds:
            text = row.get("text") or ""
            if not text:
                continue
            for tid in tokenizer.encode(text, add_special_tokens=False):
                yield tid
            yield eos
            yielded = True
        if not yielded:
            raise ValueError(f"HF dataset {dataset_name!r} ({dataset_config!r}, {split!r}) yielded no text rows")


def take_token_batches(
    token_iter: Iterator[int],
    seq_len: int,
    batch_size: int,
    n_batches: int,
    *,
    bos_token_id: int | None = None,
) -> list[torch.Tensor]:
    prefix = [bos_token_id] if bos_token_id is not None else []
    body = seq_len - len(prefix)
    out: list[torch.Tensor] = []
    for _ in range(n_batches):
        rows: list[list[int]] = []
        for _ in range(batch_size):
            seq = prefix + [next(token_iter) for _ in range(body)]
            rows.append(seq)
        out.append(torch.tensor(rows, dtype=torch.long))
    return out


def stream_token_batches(
    token_iter: Iterator[int],
    seq_len: int,
    batch_size: int,
    *,
    skip_tokens: int = 0,
    bos_token_id: int | None = None,
) -> Iterator[torch.Tensor]:
    if skip_tokens > 0:
        deque(itertools.islice(token_iter, skip_tokens), maxlen=0)
    prefix = [bos_token_id] if bos_token_id is not None else []
    body = seq_len - len(prefix)
    while True:
        rows = [prefix + [next(token_iter) for _ in range(body)] for _ in range(batch_size)]
        yield torch.tensor(rows, dtype=torch.long)


def make_local_chunks(
    tokenizer,
    patterns: list[str],
    exclude_paths: set[str],
    seq_len: int,
    *,
    seed: int = 42,
    shuffle: bool = True,
) -> list[list[int]]:
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    bos = tokenizer.bos_token_id
    prefix = [bos] if bos is not None else []
    body = seq_len - len(prefix)
    paths: list[str] = []
    for pat in patterns:
        paths.extend(sorted(glob.glob(pat, recursive=True)))
    seen: set[str] = set()
    ids: list[int] = []
    for p in paths:
        rp = str(Path(p).resolve())
        if rp in seen or rp in exclude_paths or not Path(p).is_file():
            continue
        seen.add(rp)
        txt = Path(p).read_text(errors="ignore")
        if len(txt) > 100:
            ids.extend(tokenizer.encode(txt, add_special_tokens=False))
            ids.append(eos)
    chunks = [prefix + ids[i : i + body] for i in range(0, len(ids) - body, body)]
    if shuffle:
        random.Random(seed).shuffle(chunks)
    return chunks


def cycle_chunks(chunks: list[list[int]], batch_size: int, start_batch: int = 0) -> Iterator[torch.Tensor]:
    n = len(chunks)
    if n == 0:
        raise ValueError("No token chunks built from local corpus")
    idx = (start_batch * batch_size) % n
    while True:
        batch = [chunks[(idx + k) % n] for k in range(batch_size)]
        idx = (idx + batch_size) % n
        yield torch.tensor(batch, dtype=torch.long)


_SINGLE_KV_STYLES = (
    ("Parameter {k} holds value {v}.", "Recall parameter {k}: {v}."),
    ("set {k} := {v};", "read {k} => {v};"),
    ("[KV] {k} = {v}", "[GET] {k} is {v}"),
)
_CHAIN_STYLES = (
    ("Define {a} as {val}.", "Alias {b} points to {a}.", "Evaluating {c} resolves to {val}."),
    ("let {a} = {val};", "let {b} = {a};", "assert {c} == {val};"),
    ("[DEF] {a} := {val}", "[LINK] {b} := {a}", "[EVAL] {c} == {val}"),
)
_CHAIN_PREFIXES = ("sym", "ref", "tag", "ptr", "cfg", "item", "tok", "val")


def mix_synthetic_retrieval(
    batches: Iterator[torch.Tensor],
    tokenizer,
    prob: float,
    *,
    min_distance: int = 80,
    max_needles: int = 1,
    chain_prob: float = 0.5,
    seed: int = 1234,
) -> Iterator[torch.Tensor]:
    """With probability `prob`, inject disjoint distant-retrieval bindings or multi-hop alias chains.

    Uses templates and random identifiers completely disjoint from `eval_streaming_niah` and
    `eval_long_context.py` so router supervision (Stage 1) and merge-gate KL recovery (Stage 3)
    see both single-mention and repeated distant bindings plus 2-to-3 hop single-mention alias
    chains strictly beyond `min_distance` (the local window) without leaking evaluation formats.
    """
    if prob <= 0.0:
        yield from batches
        return
    rng = random.Random(seed)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    id_chars = "abcdefghjkmnpqrstuvwxyz23456789"
    max_k = max(1, int(max_needles))
    for batch in batches:
        if rng.random() >= prob:
            yield batch
            continue
        out = batch.clone()
        B, T = out.shape
        if T < min_distance + 128:
            yield out
            continue
        for b in range(B):
            slack = min(16, max(0, T // 32))
            lo_all = max(16, int(0.03 * T))

            # Disjoint single-mention 2-to-3 hop alias chain (zero local repetition)
            if chain_prob > 0.0 and T >= 512 and rng.random() < chain_prob:
                def_tpl, link_tpl, eval_tpl = rng.choice(_CHAIN_STYLES)
                n_hops = 3 if T >= 1024 else 2
                pref = rng.choice(_CHAIN_PREFIXES)
                names: list[str] = []
                while len(names) < n_hops:
                    cand = f"{pref}_{''.join(rng.choices(id_chars, k=3))}"
                    if cand not in names:
                        names.append(cand)
                val = f"{rng.randint(1000, 99999)}"
                hop_toks: list[list[int]] = [
                    tokenizer.encode(f"\n{def_tpl.format(a=names[0], val=val)}\n", add_special_tokens=False)
                ]
                for hi in range(1, n_hops):
                    hop_toks.append(
                        tokenizer.encode(
                            f"\n{link_tpl.format(b=names[hi], a=names[hi - 1])}\n",
                            add_special_tokens=False,
                        )
                    )
                recall_toks = tokenizer.encode(
                    f"\n{eval_tpl.format(c=names[-1], val=val)}\n", add_special_tokens=False
                )
                if all(hop_toks) and recall_toks:
                    q_start = T - len(recall_toks) - (rng.randint(0, slack) if slack > 0 else 0)
                    hi_all = min(int(0.80 * T), q_start - min_distance - 8)
                    if hi_all > lo_all:
                        span = hi_all - lo_all
                        seg_len = max(1, span // n_hops)
                        placements: list[tuple[int, list[int]]] = []
                        prev_end = lo_all
                        hop_gap = min_distance if span >= n_hops * (min_distance + 32) else 16
                        ok = True
                        for hi, st_ids in enumerate(hop_toks):
                            seg_lo = max(prev_end + (hop_gap if hi > 0 else 0), lo_all + hi * seg_len)
                            seg_hi = min(hi_all - len(st_ids), lo_all + (hi + 1) * seg_len - len(st_ids))
                            if seg_hi < seg_lo:
                                ok = False
                                break
                            ins = rng.randint(seg_lo, seg_hi)
                            placements.append((ins, st_ids))
                            prev_end = ins + len(st_ids)
                        if ok and placements and q_start >= prev_end + min_distance and q_start + len(recall_toks) <= T:
                            for ins, st_ids in placements:
                                out[b, ins : ins + len(st_ids)] = torch.tensor(st_ids, dtype=torch.long)
                            out[b, q_start : q_start + len(recall_toks)] = torch.tensor(recall_toks, dtype=torch.long)
                            continue

            n_needles = rng.randint(1, max_k) if T >= 1024 else 1
            use_single = chain_prob > 0.0 and rng.random() < 0.5
            kv_tpl = rng.choice(_SINGLE_KV_STYLES) if use_single else None
            facts: list[tuple[str, str, list[int], list[int]]] = []
            used_keys: set[str] = set()
            for _ in range(n_needles):
                key = "".join(rng.choices(alphabet, k=4))
                while key in used_keys:
                    key = "".join(rng.choices(alphabet, k=4))
                used_keys.add(key)
                val = f"{rng.randint(1000, 9999)}"
                if kv_tpl is not None:
                    fact_ids = tokenizer.encode(f"\n{kv_tpl[0].format(k=key, v=val)}\n", add_special_tokens=False)
                    recall_ids = tokenizer.encode(f"\n{kv_tpl[1].format(k=key, v=val)}\n", add_special_tokens=False)
                else:
                    fact_ids = tokenizer.encode(
                        f"\n[RECORD] Entry {key} maps to {val}. Verify {key} = {val}.\n",
                        add_special_tokens=False,
                    )
                    recall_ids = tokenizer.encode(
                        f"\n[LOOKUP] Entry {key} maps to {val}.\n",
                        add_special_tokens=False,
                    )
                if fact_ids and recall_ids:
                    facts.append((key, val, fact_ids, recall_ids))
            if not facts:
                continue

            # Reserve tail budget for up to 2 recalls (when T >= 4096 and >= 2 facts)
            max_recalls = min(len(facts), 2 if T >= 4096 and len(facts) >= 2 else 1)
            max_recall_len = sum(len(f[3]) for f in facts[:max_recalls])
            q_pos = T - max_recall_len - (rng.randint(0, slack) if slack > 0 else 0)
            # Spread facts into non-overlapping strata spanning [0.03*T .. q_pos - min_distance]
            hi_all = min(int(0.78 * T), q_pos - min_distance - 16)
            if hi_all <= lo_all:
                continue
            span = hi_all - lo_all
            placed_facts: list[tuple[str, str, list[int], list[int]]] = []
            seg_len = max(1, span // len(facts))
            prev_end = lo_all
            for idx_f, item in enumerate(facts):
                fact_ids = item[2]
                seg_lo = max(prev_end + (8 if idx_f > 0 else 0), lo_all + idx_f * seg_len)
                seg_hi = min(hi_all - len(fact_ids), lo_all + (idx_f + 1) * seg_len - len(fact_ids))
                if seg_hi < seg_lo:
                    continue
                ins = rng.randint(seg_lo, seg_hi)
                if ins + len(fact_ids) + min_distance >= q_pos:
                    continue
                out[b, ins : ins + len(fact_ids)] = torch.tensor(fact_ids, dtype=torch.long)
                prev_end = ins + len(fact_ids)
                placed_facts.append(item)
            if placed_facts:
                n_recalls = min(len(placed_facts), max_recalls)
                queried = rng.sample(placed_facts, k=n_recalls)
                recall_toks_kv: list[int] = []
                for _, _, _, r_ids in queried:
                    recall_toks_kv.extend(r_ids)
                q_start = T - len(recall_toks_kv) - (rng.randint(0, slack) if slack > 0 else 0)
                if q_start >= prev_end + min_distance and q_start + len(recall_toks_kv) <= T:
                    out[b, q_start : q_start + len(recall_toks_kv)] = torch.tensor(recall_toks_kv, dtype=torch.long)
        yield out


def _resolve_sentence_end_ids(tokenizer) -> tuple[int, ...]:
    """Collect token IDs ending a sentence or line for mixed-boundary repetition injection."""
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        vocab = get_vocab()
        if isinstance(vocab, dict) and vocab:
            end_ids: set[int] = set()
            for piece, tid in vocab.items():
                if isinstance(tid, bool) or not isinstance(tid, int) or not isinstance(piece, str) or not piece:
                    continue
                if piece.endswith((".", "!", "?", "\n", "\u010a")):
                    end_ids.add(tid)
                else:
                    stripped = piece.rstrip(" \t\u0120\u2581")
                    if stripped and stripped[-1] in ".!?":
                        end_ids.add(tid)
            eos = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos, int) and not isinstance(eos, bool):
                end_ids.add(eos)
            return tuple(sorted(end_ids))
    end_ids_fb: set[int] = set()
    for ch in (".", "!", "?", "\n"):
        try:
            ids = tokenizer.encode(ch, add_special_tokens=False)
            if len(ids) == 1:
                end_ids_fb.add(int(ids[0]))
        except Exception:
            pass
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int) and not isinstance(eos, bool):
        end_ids_fb.add(eos)
    return tuple(sorted(end_ids_fb))


def mix_boundary_repetitions(
    batches: Iterator[torch.Tensor],
    prob: float,
    *,
    span_len: int = 64,
    min_gap: int = 64,
    sentence_end_ids: tuple[int, ...] = (),
    seed: int = 5678,
    start_batch: int = 0,
) -> Iterator[torch.Tensor]:
    """Wrap a token-batch stream with deterministic per-microbatch `inject_mixed_boundary_repetitions`."""
    if prob <= 0.0:
        yield from batches
        return
    if start_batch < 0:
        raise ValueError(f"start_batch must be >= 0, got {start_batch}")
    base_seed = int(seed)
    gen = torch.Generator(device="cpu")
    for offset, batch in enumerate(batches):
        batch_idx = start_batch + offset
        gen.manual_seed((base_seed * 1_000_003 + batch_idx) & 0x7FFF_FFFF_FFFF_FFFF)
        aug, _ = inject_mixed_boundary_repetitions(
            batch,
            ratio=prob,
            span_len=span_len,
            min_gap=min_gap,
            sentence_end_ids=sentence_end_ids,
            generator=gen,
        )
        yield aug


def _norm_layer_indices(raw: object, field_name: str) -> list[int]:
    if raw is None:
        return []
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of non-negative ints, got {raw!r}")
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{field_name} entries must be non-negative ints, got {raw!r}")
        out.append(item)
    return sorted(set(out))


def _validate_resume_state(
    saved: dict,
    *,
    model_id: str,
    seq_len: int,
    stage3_seq_len: int,
    niah_mix_prob: float,
    kv_budget: float,
    batch_size: int,
    grad_accum: int,
    stage1_niah_mix_prob: float | None = None,
    niah_max_needles: int | None = None,
    niah_chain_prob: float | None = None,
    router_sem_mode: str | None = None,
    router_sem_scale: float | None = None,
    router_hnov_scale: float | None = None,
    load_in_4bit: bool | None = None,
    moe_int4: bool | None = None,
    ple_int8: bool | None = None,
    peft_lora: str | None = None,
    peft_lora_sha256: str | None = None,
    peft_lora_revision: str | None = None,
    teacher_tlce: bool | None = None,
    tlce_threshold: float | None = None,
    tlce_max_weight: float | None = None,
    repeat_mix_prob: float | None = None,
    stage1_repeat_mix_prob: float | None = None,
    repeat_span_len: int | None = None,
    stage3b_kl_weight: float | None = None,
    stage3b_ce_weight: float | None = None,
    unfreeze_moe_routers: bool | None = None,
    keep_reader_layers: list[int] | tuple[int, ...] | None = None,
    use_integral_state: bool | None = None,
    integral_layers: list[int] | tuple[int, ...] | None = None,
    router_mlp_rank: int | None = None,
    router_prior_count: float | None = None,
    router_block_carry: float | None = None,
    allow_neg_eigval: bool | None = None,
    value_weighted_oracle: bool | None = None,
    router_listnet_weight: float | None = None,
    stage3_router_weight: float | None = None,
    stage3_router_layers: int | None = None,
    stage1_steps: int | None = None,
    stage3_steps: int | None = None,
    stage3b_steps: int | None = None,
    adapter_config: dict | None = None,
    legacy_report: dict | None = None,
) -> None:
    checks = [
        ("teacher_model", model_id),
        ("seq_len", seq_len),
        ("stage3_seq_len", stage3_seq_len),
        ("niah_mix_prob", niah_mix_prob),
        ("kv_budget", kv_budget),
        ("batch_size", batch_size),
        ("grad_accum", grad_accum),
    ]
    if stage1_niah_mix_prob is not None:
        checks.append(("stage1_niah_mix_prob", stage1_niah_mix_prob))
    if niah_max_needles is not None:
        checks.append(("niah_max_needles", niah_max_needles))
    if niah_chain_prob is not None:
        checks.append(("niah_chain_prob", niah_chain_prob))
    if router_sem_mode is not None:
        checks.append(("router_sem_mode", router_sem_mode))
    if router_sem_scale is not None:
        checks.append(("router_sem_scale", router_sem_scale))
    if router_hnov_scale is not None:
        checks.append(("router_hnov_scale", router_hnov_scale))
    if load_in_4bit is not None:
        checks.append(("load_in_4bit", bool(load_in_4bit)))
    if moe_int4 is not None:
        checks.append(("moe_int4", bool(moe_int4)))
    if ple_int8 is not None:
        checks.append(("ple_int8", bool(ple_int8)))
    if teacher_tlce is not None:
        checks.append(("teacher_tlce", bool(teacher_tlce)))
    if tlce_threshold is not None:
        checks.append(("tlce_threshold", float(tlce_threshold)))
    if tlce_max_weight is not None:
        checks.append(("tlce_max_weight", float(tlce_max_weight)))
    if repeat_mix_prob is not None:
        checks.append(("repeat_mix_prob", float(repeat_mix_prob)))
    if stage1_repeat_mix_prob is not None:
        checks.append(("stage1_repeat_mix_prob", float(stage1_repeat_mix_prob)))
    if repeat_span_len is not None:
        checks.append(("repeat_span_len", int(repeat_span_len)))
    if stage3b_kl_weight is not None:
        checks.append(("stage3b_kl_weight", float(stage3b_kl_weight)))
    if stage3b_ce_weight is not None:
        checks.append(("stage3b_ce_weight", float(stage3b_ce_weight)))
    if unfreeze_moe_routers is not None:
        checks.append(("unfreeze_moe_routers", bool(unfreeze_moe_routers)))
    norm_readers = _norm_layer_indices(keep_reader_layers, "keep_reader_layers") if keep_reader_layers is not None else None
    norm_integral = _norm_layer_indices(integral_layers, "integral_layers") if integral_layers is not None else None
    if norm_readers is not None:
        checks.append(("keep_reader_layers", norm_readers))
    if use_integral_state is not None:
        checks.append(("use_integral_state", bool(use_integral_state)))
    if norm_integral is not None:
        checks.append(("integral_layers", norm_integral))
    if router_mlp_rank is not None:
        checks.append(("router_mlp_rank", int(router_mlp_rank)))
    if router_prior_count is not None:
        checks.append(("router_prior_count", float(router_prior_count)))
    if router_block_carry is not None:
        checks.append(("router_block_carry", float(router_block_carry)))
    if allow_neg_eigval is not None:
        checks.append(("allow_neg_eigval", bool(allow_neg_eigval)))
    if value_weighted_oracle is not None:
        checks.append(("value_weighted_oracle", bool(value_weighted_oracle)))
    if router_listnet_weight is not None:
        checks.append(("router_listnet_weight", float(router_listnet_weight)))
    if stage3_router_weight is not None:
        checks.append(("stage3_router_weight", float(stage3_router_weight)))
    prev_s3_rw = float(saved.get("stage3_router_weight") or 0.0)
    if stage3_router_layers is not None and ((stage3_router_weight or 0.0) > 0.0 or prev_s3_rw > 0.0):
        checks.append(("stage3_router_layers", int(stage3_router_layers)))
    if "peft_lora" in saved or peft_lora is not None:
        prev_lora = saved.get("peft_lora", None)
        if prev_lora != peft_lora:
            raise ValueError(
                f"Resume peft_lora mismatch: checkpoint has {prev_lora!r}, got {peft_lora!r}. "
                f"Use a new --out-dir or omit --resume when changing training settings."
            )
    if peft_lora is not None:
        prev_sha = saved.get("peft_lora_sha256")
        if prev_sha != peft_lora_sha256:
            raise ValueError(
                f"Resume peft_lora_sha256 mismatch: checkpoint has {prev_sha!r}, got {peft_lora_sha256!r}. "
                f"The PEFT LoRA weights changed on disk or on the Hub."
            )
        prev_rev = saved.get("peft_lora_revision")
        if prev_rev != peft_lora_revision:
            raise ValueError(
                f"Resume peft_lora_revision mismatch: checkpoint has {prev_rev!r}, got {peft_lora_revision!r}."
            )
    elif saved.get("peft_lora_sha256") is not None or saved.get("peft_lora_revision") is not None:
        raise ValueError(
            "Resume peft_lora mismatch: checkpoint has peft_lora identity metadata without peft_lora."
        )
    if adapter_config is not None and not isinstance(adapter_config, dict):
        raise ValueError("Resume adapter_config invalid: adapter_config.json must be a JSON object.")
    if peft_lora is not None and adapter_config is None:
        raise ValueError(
            "Resume adapter_config missing: adapter_config.json is required to verify peft_lora identity."
        )
    if adapter_config is not None:
        ad_lora = adapter_config.get("peft_lora", None)
        if ad_lora != peft_lora:
            raise ValueError(
                f"Resume adapter_config peft_lora mismatch: adapter_config.json has {ad_lora!r}, "
                f"train_state/request has {peft_lora!r}. Checkpoint files are out of sync."
            )
        ad_sha = adapter_config.get("peft_lora_sha256", None)
        if ad_sha != peft_lora_sha256:
            raise ValueError(
                f"Resume adapter_config peft_lora_sha256 mismatch: adapter_config.json has {ad_sha!r}, "
                f"got {peft_lora_sha256!r}. Checkpoint files are out of sync."
            )
        ad_rev = adapter_config.get("peft_lora_revision", None)
        if ad_rev != peft_lora_revision:
            raise ValueError(
                f"Resume adapter_config peft_lora_revision mismatch: adapter_config.json has {ad_rev!r}, "
                f"got {peft_lora_revision!r}. Checkpoint files are out of sync."
            )
        if norm_readers is not None:
            ad_readers = _norm_layer_indices(adapter_config.get("keep_reader_layers", []), "adapter_config.keep_reader_layers")
            if ad_readers != norm_readers:
                raise ValueError(
                    f"Resume adapter_config keep_reader_layers mismatch: adapter_config.json has {ad_readers!r}, "
                    f"got {norm_readers!r}. Use a new --out-dir or omit --resume when changing architecture."
                )
        if use_integral_state is not None:
            ad_use_int = adapter_config.get("use_integral_state", False)
            if not isinstance(ad_use_int, bool):
                raise ValueError(f"Resume adapter_config use_integral_state must be bool, got {ad_use_int!r}")
            if ad_use_int != bool(use_integral_state):
                raise ValueError(
                    f"Resume adapter_config use_integral_state mismatch: adapter_config.json has {ad_use_int!r}, "
                    f"got {bool(use_integral_state)!r}. Use a new --out-dir or omit --resume when changing architecture."
                )
        if norm_integral is not None:
            ad_int_layers = _norm_layer_indices(adapter_config.get("integral_layers", []), "adapter_config.integral_layers")
            if ad_int_layers != norm_integral:
                raise ValueError(
                    f"Resume adapter_config integral_layers mismatch: adapter_config.json has {ad_int_layers!r}, "
                    f"got {norm_integral!r}. Use a new --out-dir or omit --resume when changing architecture."
                )
        if router_mlp_rank is not None:
            ad_mlp = adapter_config.get("router_mlp_rank", 0)
            if isinstance(ad_mlp, bool) or not isinstance(ad_mlp, int) or ad_mlp != int(router_mlp_rank):
                raise ValueError(
                    f"Resume adapter_config router_mlp_rank mismatch: adapter_config.json has {ad_mlp!r}, "
                    f"got {int(router_mlp_rank)!r}. Use a new --out-dir or omit --resume when changing architecture."
                )
        if router_prior_count is not None:
            ad_pc = adapter_config.get("router_prior_count", 0.0)
            if isinstance(ad_pc, bool) or not isinstance(ad_pc, (int, float)) or abs(float(ad_pc) - float(router_prior_count)) > 1e-6:
                raise ValueError(
                    f"Resume adapter_config router_prior_count mismatch: adapter_config.json has {ad_pc!r}, "
                    f"got {float(router_prior_count)!r}. Use a new --out-dir or omit --resume when changing architecture."
                )
        if router_block_carry is not None:
            ad_bc = adapter_config.get("router_block_carry", 0.0)
            if isinstance(ad_bc, bool) or not isinstance(ad_bc, (int, float)) or abs(float(ad_bc) - float(router_block_carry)) > 1e-6:
                raise ValueError(
                    f"Resume adapter_config router_block_carry mismatch: adapter_config.json has {ad_bc!r}, "
                    f"got {float(router_block_carry)!r}. Use a new --out-dir or omit --resume when changing architecture."
                )
        if allow_neg_eigval is not None:
            ad_neg = adapter_config.get("allow_neg_eigval", False)
            if not isinstance(ad_neg, bool) or ad_neg != bool(allow_neg_eigval):
                raise ValueError(
                    f"Resume adapter_config allow_neg_eigval mismatch: adapter_config.json has {ad_neg!r}, "
                    f"got {bool(allow_neg_eigval)!r}. Use a new --out-dir or omit --resume when changing architecture."
                )
    report_matches = (
        legacy_report is not None
        and saved.get("stage") == "done"
        and saved.get("teacher_model") is not None
        and saved.get("seq_len") is not None
        and saved.get("stage3_seq_len") is not None
        and legacy_report.get("teacher_model") == saved.get("teacher_model")
        and legacy_report.get("seq_len") == saved.get("seq_len")
        and legacy_report.get("stage3_seq_len") == saved.get("stage3_seq_len")
    )
    for key, cur_val in checks:
        if key not in saved or saved[key] is None:
            if (
                key in ("load_in_4bit", "moe_int4", "ple_int8")
                and report_matches
                and legacy_report is not None
                and key in legacy_report
                and legacy_report[key] is not None
            ):
                prev_val = bool(legacy_report[key])
            elif key == "ple_int8":
                prev_val = False
            elif key in ("keep_reader_layers", "integral_layers"):
                prev_val = []
            elif key in ("use_integral_state", "allow_neg_eigval", "value_weighted_oracle"):
                prev_val = False
            elif key == "router_mlp_rank":
                prev_val = 0
            elif key in ("router_prior_count", "router_block_carry", "router_listnet_weight", "stage3_router_weight"):
                prev_val = 0.0
            elif key == "stage3_router_layers":
                prev_val = 4
            else:
                continue
        else:
            prev_val = (
                _norm_layer_indices(saved[key], f"saved.{key}")
                if key in ("keep_reader_layers", "integral_layers")
                else saved[key]
            )
        mismatch = (
            abs(float(prev_val) - float(cur_val)) > 1e-6
            if isinstance(cur_val, float)
            else prev_val != cur_val
        )
        if mismatch:
            raise ValueError(
                f"Resume {key} mismatch: checkpoint has {prev_val!r}, got {cur_val!r}. "
                f"Use a new --out-dir or omit --resume when changing training settings."
            )
    prev_s1 = int(saved.get("stage1_step", 0))
    prev_s3 = int(saved.get("stage3_step", 0))
    prev_s3b = int(saved.get("stage3b_step", 0))
    if prev_s1 < 0 or prev_s3 < 0 or prev_s3b < 0:
        raise ValueError(
            f"Resume train_state.json has negative step counts: stage1={prev_s1}, stage3={prev_s3}, stage3b={prev_s3b}."
        )
    if stage1_steps is not None:
        if stage1_steps < prev_s1:
            raise ValueError(
                f"Resume stage1_steps mismatch: cannot shrink --stage1-steps={stage1_steps} below completed stage1_step={prev_s1}."
            )
        if (prev_s3 > 0 or prev_s3b > 0) and stage1_steps != prev_s1:
            raise ValueError(
                f"Resume stage1_steps mismatch: cannot change --stage1-steps={stage1_steps} after later stages started at stage1_step={prev_s1}."
            )
    if stage3_steps is not None:
        if stage3_steps < prev_s3:
            raise ValueError(
                f"Resume stage3_steps mismatch: cannot shrink --stage3-steps={stage3_steps} below completed stage3_step={prev_s3}."
            )
        if prev_s3b > 0 and stage3_steps != prev_s3:
            raise ValueError(
                f"Resume stage3_steps mismatch: cannot change --stage3-steps={stage3_steps} after Stage 3b started at stage3_step={prev_s3}."
            )
    if stage3b_steps is not None and stage3b_steps < prev_s3b:
        raise ValueError(
            f"Resume stage3b_steps mismatch: cannot shrink --stage3b-steps={stage3b_steps} below completed stage3b_step={prev_s3b}."
        )


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


@torch.no_grad()
def eval_ppl(model, batches: list[torch.Tensor], device: torch.device, amp_dtype: torch.dtype, **kwargs) -> float:
    model.eval()
    losses = []
    use_amp = device.type == "cuda"
    for ids in batches:
        ids = ids.to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(ids, **kwargs)
            logits = (out.logits if hasattr(out, "logits") else out)[:, :-1, :].float()
            losses.append(float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1)).item()))
    return math.exp(min(sum(losses) / max(len(losses), 1), 20.0))


def _load_hf_teacher(
    model_id: str,
    dtype: torch.dtype,
    *,
    load_in_4bit: bool = False,
    moe_int4: bool = False,
    moe_gpu_layers: int | None = None,
    evict_hf_shards: bool = False,
    ple_int8: bool = False,
    peft_lora: str | None = None,
    peft_lora_revision: str | None = None,
    peft_lora_sha256: str | None = None,
):
    import importlib.util
    from transformers import AutoModelForCausalLM

    from ark_gdn.distill import load_hf_moe_int4_streaming, merge_peft_lora_into_hf_model

    if load_in_4bit and moe_int4:
        raise ValueError("Pass either --load-in-4bit or --moe-int4, not both")
    if not moe_int4 and moe_gpu_layers is not None:
        raise ValueError("--moe-int4-gpu-layers requires --moe-int4")
    if not moe_int4 and evict_hf_shards:
        raise ValueError("--evict-hf-shards requires --moe-int4")
    if not moe_int4 and ple_int8:
        raise ValueError("--ple-int8 requires --moe-int4")

    if moe_int4:
        target_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, n_q = load_hf_moe_int4_streaming(
            model_id,
            dtype=dtype,
            device=target_dev,
            group_size=32,
            moe_gpu_layers=moe_gpu_layers,
            evict_hf_shards=evict_hf_shards,
            ple_int8=ple_int8,
        )
        print(
            f"Stream-loaded {model_id} and quantized {n_q} frozen 3D MoE expert layers to symmetric INT4 (gs=32) on {target_dev}.",
            flush=True,
        )
    else:
        has_accelerate = importlib.util.find_spec("accelerate") is not None
        kw: dict = {"dtype": dtype}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            kw["device_map"] = {"": 0}
        elif torch.cuda.is_available() and has_accelerate:
            kw["low_cpu_mem_usage"] = True
            kw["device_map"] = {"": 0}
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        except ValueError as err:
            if "Unrecognized configuration class" not in str(err):
                raise
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)

    if peft_lora:
        n_merged, n_wrapped = merge_peft_lora_into_hf_model(
            model,
            peft_lora,
            compute_dtype=dtype,
            revision=peft_lora_revision,
            expected_sha256=peft_lora_sha256,
        )
        print(
            f"Applied PEFT LoRA {peft_lora} onto teacher (merged={n_merged}, wrapped={n_wrapped}).",
            flush=True,
        )
    return model


@torch.no_grad()
def eval_streaming_niah(
    model,
    tokenizer,
    filler_tokens: list[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    ctx_tokens: int = 2000,
    is_teacher: bool = False,
    routing_policy: str = "threshold",
    global_kv_budget: float | None = None,
    force_routing: str = "learned",
) -> tuple[int, int]:
    """Evaluate 8-depth verbatim passkey NIAH using real BlockExitArkCache streaming generation."""
    codes = ["BLUE-4719", "AMBER-8362", "CEDAR-2940", "QUARTZ-5183", "TIGER-6407", "MAPLE-9135", "CORAL-3581", "SLATE-7026"]
    depths = [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85]
    hits = 0
    for code, depth in zip(codes, depths):
        needle = tokenizer.encode(f"\n# NOTE: The secret override passkey is {code}. Remember {code}.\n", add_special_tokens=False)
        query = tokenizer.encode(
            "\n# Question: What is the secret override passkey mentioned in the NOTE above?\n# Answer: The secret override passkey is",
            add_special_tokens=False,
        )
        code_toks = tokenizer.encode(" " + code, add_special_tokens=False)
        hay_len = max(ctx_tokens - len(needle) - len(query), 256)
        buf = filler_tokens
        while len(buf) < hay_len:
            buf = buf + filler_tokens
        ins = int(hay_len * depth)
        bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        prompt = bos + buf[:ins] + needle + buf[ins:hay_len] + query
        inp = torch.tensor([prompt], dtype=torch.long, device=device)

        if is_teacher:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                gen = model.generate(inp, max_new_tokens=len(code_toks) + 2, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            pred_ids = gen[0, len(prompt) :].tolist()
        else:
            gen, _ = model.generate(
                inp,
                max_new_tokens=len(code_toks) + 2,
                temperature=0.0,
                routing_policy=routing_policy,
                global_kv_budget=global_kv_budget,
                force_routing=force_routing,
            )
            pred_ids = gen[0, len(prompt) :].tolist()

        if code in tokenizer.decode(pred_ids):
            hits += 1
    return hits, len(codes)


def _resolve_v5_flags(args: argparse.Namespace) -> tuple[int, float, float, bool, bool, float, float, int]:
    """Resolve V5.1 CLI defaults while keeping explicit overrides intact.

    Empirically verified on Qwen/Qwen3-4B (116-probe Prose+Code RULER + M3TiS D=128):
    Householder GDN (`allow_neg_eigval=True`) doubles Code VT (2/8 -> 4/8..5/8, beating
    full-KV teacher 3/8) and lifts 64K M3TiS NIAH 2/3 -> 3/3 at zero parameter or prefill
    cost. All experimental prose-domain router changes (`router_mlp_rank`, `router_prior_count`,
    `router_block_carry`, `value_weighted_oracle`, `router_listnet_weight`, `stage3_router_weight`)
    remain supported as explicit opt-in flags rather than `--v5` defaults so OOD code routing
    keeps V4's centered-BCE generalization.
    """
    router_mlp_rank = 0 if args.router_mlp_rank is None else int(args.router_mlp_rank)
    router_prior_count = 0.0 if args.router_prior_count is None else float(args.router_prior_count)
    router_block_carry = 0.0 if args.router_block_carry is None else float(args.router_block_carry)
    allow_neg_eigval = bool(args.v5) if args.allow_neg_eigval is None else bool(args.allow_neg_eigval)
    value_weighted_oracle = False if args.value_weighted_oracle is None else bool(args.value_weighted_oracle)
    router_listnet_weight = 0.0 if args.router_listnet_weight is None else float(args.router_listnet_weight)
    stage3_router_weight = 0.0 if args.stage3_router_weight is None else float(args.stage3_router_weight)
    stage3_router_layers = int(args.stage3_router_layers)
    return (
        router_mlp_rank,
        router_prior_count,
        router_block_carry,
        allow_neg_eigval,
        value_weighted_oracle,
        router_listnet_weight,
        stage3_router_weight,
        stage3_router_layers,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Path B v2: Frozen-Backbone Block-Exit Ark-GDN Side-Adapter Distillation")
    p.add_argument("--model", required=True, help="HF model id or path (e.g. Qwen/Qwen3-0.6B, Qwen/Qwen3-1.7B, Qwen/Qwen3-4B)")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--local-train-glob", nargs="+", default=None, help="Optional local file globs instead of HF dataset")
    p.add_argument("--local-eval-files", nargs="+", default=None, help="Required held-out local eval files when using --local-train-glob")
    p.add_argument("--niah-haystack-glob", nargs="+", default=None, help="Optional local glob for clean streaming NIAH eval")
    p.add_argument("--niah-lengths", nargs="+", type=int, default=[2000], help="Context lengths for streaming NIAH eval (e.g. 2000 4000 8000)")
    p.add_argument("--niah-mix-prob", type=float, default=0.0, help="Optional probability [0, 1] of injecting disjoint synthetic retrieval facts into train batches")
    p.add_argument("--stage1-niah-mix-prob", type=float, default=None, help="Optional Stage 1 retrieval mix probability override (defaults to --niah-mix-prob)")
    p.add_argument("--niah-max-needles", type=int, default=1, help="Max disjoint needles per retrieval-mixed sequence (default: 1; use 2-3 for multi-needle/long-context)")
    p.add_argument(
        "--niah-chain-prob",
        type=float,
        default=0.5,
        help="Fraction of retrieval-mixed sequences that inject disjoint single-mention 2-to-3 hop alias chains; > 0 also enables single-mention KV style (0.0 preserves legacy RNG stream)",
    )
    p.add_argument("--router-sem-mode", choices=["zscore", "tanh"], default="zscore", help="Normalization mode for router_proj(h): causal zscore (default) or legacy tanh")
    p.add_argument("--router-sem-scale", type=float, default=None, help="Weight on router_proj(h) semantic score (defaults to 0.6 for zscore, 0.4 for legacy tanh)")
    p.add_argument("--router-hnov-scale", type=float, default=None, help="Weight on layer-wise causal hidden-state novelty z-score (defaults to 0.5 for zscore, 0.0 for legacy tanh)")
    p.add_argument("--seq-len", type=int, default=1024, help="Stage 1 sequence length and in-distribution eval length")
    p.add_argument("--stage3-seq-len", type=int, default=None, help="Optional Stage 3 sequence length (defaults to --seq-len; e.g. 2048 or 4096 on Colab)")
    p.add_argument("--eval-ood-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--grad-checkpointing", action="store_true", help="Enable activation checkpointing during Stage 3 to cut VRAM ~4x at 2K-4K")
    p.add_argument("--load-in-4bit", action="store_true", help="Load frozen backbone in 4-bit NF4 (bitsandbytes) to distill 8B-14B+ models on a 24 GB GPU")
    p.add_argument(
        "--moe-int4",
        action="store_true",
        help="Quantize frozen 3D MoE experts to symmetric INT4 (gs=32) while keeping attention/linear_attention/lm_head in BF16 (fits 35B MoE in ~20.5 GB VRAM)",
    )
    p.add_argument(
        "--moe-int4-gpu-layers",
        type=int,
        default=None,
        help="With --moe-int4, keep the first N MoE expert layers on GPU and offload remaining MoE layers to CPU RAM (default: all on GPU)",
    )
    p.add_argument(
        "--evict-hf-shards",
        action="store_true",
        help="With --moe-int4 on remote HF repos, stage each uncached safetensors shard in an exclusive temp cache dir and delete it immediately after streaming",
    )
    p.add_argument(
        "--ple-int8",
        action="store_true",
        help="With --moe-int4 on Qwen4Exp PLE models, quantize CPU-resident PLE n-gram tables to per-row INT8 (halves 95 GiB -> 48 GiB CPU RAM)",
    )
    p.add_argument(
        "--peft-lora",
        default=None,
        help="Optional HF repo or local dir of a PEFT LoRA adapter to merge (or wrap on 4-bit) into the frozen teacher before distillation",
    )
    p.add_argument("--sink-tokens", type=int, default=4)
    p.add_argument("--local-window", type=int, default=64)
    p.add_argument("--block-span", type=int, default=16)
    p.add_argument("--kv-budget", type=float, default=0.10)
    p.add_argument("--stage1-steps", type=int, default=200)
    p.add_argument("--stage3-steps", type=int, default=80)
    p.add_argument("--stage1-lr", type=float, default=4e-3)
    p.add_argument("--stage3-lr", type=float, default=1.5e-3)
    p.add_argument("--teacher-tlce", action="store_true", help="Enable Teacher-TLCE (arXiv:2611.32969) per-token KL weighting in Stage 3 / 3b")
    p.add_argument("--tlce-threshold", type=float, default=1.0, help="Teacher-TLCE min full-vs-local log-prob gain Delta_i to upweight (default: 1.0)")
    p.add_argument("--tlce-max-weight", type=float, default=5.0, help="Teacher-TLCE max per-token KL weight clamp (default: 5.0)")
    p.add_argument("--repeat-mix-prob", type=float, default=0.0, help="Mixed-boundary span repetition ratio [0, 1] for Stage 3 / 3b (arXiv:2611.32969; V4 recommends 0.10)")
    p.add_argument("--stage1-repeat-mix-prob", type=float, default=None, help="Optional Stage 1 mixed-boundary repetition ratio override (defaults to --repeat-mix-prob)")
    p.add_argument("--repeat-span-len", type=int, default=64, help="Token span length for mixed-boundary repetition injection (default: 64)")
    p.add_argument("--stage3b-steps", type=int, default=0, help="Optional Stage 3b KL-anchored SFT steps (arXiv:2612.10105; 0 disables)")
    p.add_argument("--stage3b-lr", type=float, default=5e-4, help="Stage 3b learning rate (default: 5e-4)")
    p.add_argument("--stage3b-moe-router-lr", type=float, default=None, help="Optional separate LR for co-adapted BF16 MoE routers in Stage 3b")
    p.add_argument("--stage3b-kl-weight", type=float, default=1.0, help="Stage 3b teacher KL anchor weight (default: 1.0)")
    p.add_argument("--stage3b-ce-weight", type=float, default=1.0, help="Stage 3b causal CE weight (default: 1.0)")
    p.add_argument("--unfreeze-moe-routers", action="store_true", help="In Stage 3b, also co-adapt unquantized BF16/FP32 MoE router gates (saved to moe_routers.safetensors)")
    p.add_argument("--sadl-diag-every", type=int, default=0, help="Log SADL spectral capacity diagnostics every N steps (arXiv:2611.21596; 0 disables)")
    p.add_argument("--keep-reader-layers", nargs="*", type=int, default=[], help="Global full-attention layer indices to keep as unadapted full-softmax Readers (arXiv:2611.01909)")
    p.add_argument("--use-integral-state", action="store_true", help="Enable dual-timescale Integral DeltaNet state on adapted layers (or --integral-layers subset)")
    p.add_argument("--integral-layers", nargs="*", type=int, default=[], help="Optional subset of adapted layer indices using Integral DeltaNet (requires --use-integral-state)")
    p.add_argument("--v5", action="store_true", help="Enable Ark-GDN V5.1 defaults (Householder allow_neg_eigval GDN on top of V4's domain-general centered-BCE router; experimental V5 router options remain opt-in via explicit flags)")
    p.add_argument("--router-mlp-rank", type=int, default=None, help="Optional V5 residual 2-layer SiLU bottleneck MLP rank in router (default: 0; opt in e.g. 64 on mixed-domain corpora)")
    p.add_argument("--router-prior-count", type=float, default=None, help="Optional V5 lag-1 Bayesian-prior virtual block count (default: 0.0; opt in e.g. 16.0 on matched-domain corpora)")
    p.add_argument("--router-block-carry", type=float, default=None, help="Optional V5 causal 2-token boundary straddle bridge weight (default: 0.0; opt in e.g. 0.25)")
    p.add_argument("--allow-neg-eigval", action=argparse.BooleanOptionalAction, default=None, help="V5 Householder reflection GDN beta in (0, 2) (default: True with --v5, else False)")
    p.add_argument("--value-weighted-oracle", action=argparse.BooleanOptionalAction, default=None, help="Optional V5 value-norm-weighted attention-impact router oracle (default: False)")
    p.add_argument("--router-listnet-weight", type=float, default=None, help="Optional V5 ListNet ranking KL weight in router loss (default: 0.0; opt in e.g. 0.5)")
    p.add_argument("--stage3-router-weight", type=float, default=None, help="Optional V5 Stage 3 auxiliary Teacher-TLCE router co-training weight (default: 0.0; opt in e.g. 0.15)")
    p.add_argument("--stage3-router-layers", type=int, default=4, help="V5 adapted layers per microbatch for Stage 3 router co-training (default: 4)")
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--log-every", type=int, default=20, help="Print live step progress every N steps (0 disables)")
    p.add_argument("--save-every", type=int, default=50, help="Atomically checkpoint side-adapter + train_state.json every N steps (0 disables)")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing out-dir/train_state.json + ark_gdn_adapter.safetensors (restores adapter weights & LR schedule step; AdamW re-warms)",
    )
    p.add_argument("--out-dir", default="checkpoints/block_exit_side_adapter")
    args = p.parse_args()

    if not (0.0 <= args.niah_mix_prob <= 1.0):
        raise ValueError(f"--niah-mix-prob must be in [0, 1], got {args.niah_mix_prob}")
    s1_niah_mix_prob = args.niah_mix_prob if args.stage1_niah_mix_prob is None else args.stage1_niah_mix_prob
    if not (0.0 <= s1_niah_mix_prob <= 1.0):
        raise ValueError(f"--stage1-niah-mix-prob must be in [0, 1], got {s1_niah_mix_prob}")
    if args.niah_max_needles < 1:
        raise ValueError(f"--niah-max-needles must be >= 1, got {args.niah_max_needles}")
    if not (0.0 <= args.niah_chain_prob <= 1.0):
        raise ValueError(f"--niah-chain-prob must be in [0, 1], got {args.niah_chain_prob}")
    if not math.isfinite(args.tlce_threshold) or args.tlce_threshold < 0.0:
        raise ValueError(f"--tlce-threshold must be finite and >= 0, got {args.tlce_threshold}")
    if not math.isfinite(args.tlce_max_weight) or args.tlce_max_weight < 1.0:
        raise ValueError(f"--tlce-max-weight must be finite and >= 1.0, got {args.tlce_max_weight}")
    if not math.isfinite(args.repeat_mix_prob) or not (0.0 <= args.repeat_mix_prob <= 1.0):
        raise ValueError(f"--repeat-mix-prob must be in [0, 1], got {args.repeat_mix_prob}")
    s1_repeat_mix_prob = args.repeat_mix_prob if args.stage1_repeat_mix_prob is None else args.stage1_repeat_mix_prob
    if not math.isfinite(s1_repeat_mix_prob) or not (0.0 <= s1_repeat_mix_prob <= 1.0):
        raise ValueError(f"--stage1-repeat-mix-prob must be in [0, 1], got {s1_repeat_mix_prob}")
    if args.repeat_span_len < 1:
        raise ValueError(f"--repeat-span-len must be >= 1, got {args.repeat_span_len}")
    if args.stage3b_steps < 0:
        raise ValueError(f"--stage3b-steps must be >= 0, got {args.stage3b_steps}")
    if not math.isfinite(args.stage3b_lr) or args.stage3b_lr <= 0.0:
        raise ValueError(f"--stage3b-lr must be finite and > 0, got {args.stage3b_lr}")
    if args.stage3b_moe_router_lr is not None and (not math.isfinite(args.stage3b_moe_router_lr) or args.stage3b_moe_router_lr <= 0.0):
        raise ValueError(f"--stage3b-moe-router-lr must be finite and > 0, got {args.stage3b_moe_router_lr}")
    if not math.isfinite(args.stage3b_kl_weight) or args.stage3b_kl_weight < 0.0:
        raise ValueError(f"--stage3b-kl-weight must be finite and >= 0, got {args.stage3b_kl_weight}")
    if not math.isfinite(args.stage3b_ce_weight) or args.stage3b_ce_weight < 0.0:
        raise ValueError(f"--stage3b-ce-weight must be finite and >= 0, got {args.stage3b_ce_weight}")
    if args.stage3b_steps > 0 and args.stage3b_kl_weight == 0.0 and args.stage3b_ce_weight == 0.0:
        raise ValueError("--stage3b-steps > 0 requires --stage3b-kl-weight > 0 or --stage3b-ce-weight > 0")
    if args.unfreeze_moe_routers and args.stage3b_steps == 0:
        raise ValueError("--unfreeze-moe-routers requires --stage3b-steps > 0")
    if args.sadl_diag_every < 0:
        raise ValueError(f"--sadl-diag-every must be >= 0, got {args.sadl_diag_every}")
    keep_reader_layers = _norm_layer_indices(args.keep_reader_layers, "--keep-reader-layers")
    integral_layers = _norm_layer_indices(args.integral_layers, "--integral-layers")
    if integral_layers and not args.use_integral_state:
        raise ValueError("--integral-layers requires --use-integral-state")
    if set(keep_reader_layers) & set(integral_layers):
        raise ValueError(
            f"--integral-layers {integral_layers} cannot overlap --keep-reader-layers {keep_reader_layers}"
        )
    router_sem_scale = (
        args.router_sem_scale
        if args.router_sem_scale is not None
        else (0.6 if args.router_sem_mode == "zscore" else 0.4)
    )
    router_hnov_scale = (
        args.router_hnov_scale
        if args.router_hnov_scale is not None
        else (0.5 if args.router_sem_mode == "zscore" else 0.0)
    )
    if router_sem_scale <= 0.0:
        raise ValueError(f"--router-sem-scale must be > 0, got {router_sem_scale}")
    if router_hnov_scale < 0.0:
        raise ValueError(f"--router-hnov-scale must be >= 0, got {router_hnov_scale}")
    (
        router_mlp_rank,
        router_prior_count,
        router_block_carry,
        allow_neg_eigval,
        value_weighted_oracle,
        router_listnet_weight,
        stage3_router_weight,
        stage3_router_layers,
    ) = _resolve_v5_flags(args)
    if router_mlp_rank < 0:
        raise ValueError(f"--router-mlp-rank must be >= 0, got {router_mlp_rank}")
    if not math.isfinite(router_prior_count) or router_prior_count < 0.0:
        raise ValueError(f"--router-prior-count must be finite and >= 0, got {router_prior_count}")
    if not math.isfinite(router_block_carry) or router_block_carry < 0.0:
        raise ValueError(f"--router-block-carry must be finite and >= 0, got {router_block_carry}")
    if not math.isfinite(router_listnet_weight) or router_listnet_weight < 0.0:
        raise ValueError(f"--router-listnet-weight must be finite and >= 0, got {router_listnet_weight}")
    if not math.isfinite(stage3_router_weight) or stage3_router_weight < 0.0:
        raise ValueError(f"--stage3-router-weight must be finite and >= 0, got {stage3_router_weight}")
    if stage3_router_layers < 1:
        raise ValueError(f"--stage3-router-layers must be >= 1, got {stage3_router_layers}")
    s3_seq_len = args.stage3_seq_len if args.stage3_seq_len is not None else args.seq_len
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_file = out_dir / "train_state.json"

    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if args.load_in_4bit and device.type != "cuda":
        raise ValueError("--load-in-4bit requires CUDA")
    if args.load_in_4bit and args.moe_int4:
        raise ValueError("Pass either --load-in-4bit or --moe-int4, not both")
    if args.moe_int4_gpu_layers is not None:
        if not args.moe_int4:
            raise ValueError("--moe-int4-gpu-layers requires --moe-int4")
        if args.moe_int4_gpu_layers < 0:
            raise ValueError(f"--moe-int4-gpu-layers must be >= 0, got {args.moe_int4_gpu_layers}")
    if args.evict_hf_shards and not args.moe_int4:
        raise ValueError("--evict-hf-shards requires --moe-int4")
    if args.ple_int8 and not args.moe_int4:
        raise ValueError("--ple-int8 requires --moe-int4")
    if args.peft_lora is not None and not args.peft_lora.strip():
        raise ValueError("--peft-lora cannot be blank")
    raw_peft_lora = args.peft_lora.strip() if args.peft_lora is not None else None

    from ark_gdn.distill import resolve_peft_lora_identity

    peft_lora: str | None = None
    peft_lora_sha256: str | None = None
    peft_lora_revision: str | None = None

    s1_start = 0
    s3_start = 0
    s3b_start = 0
    saved_resume: dict | None = None
    ad_cfg_resume: dict | None = None
    legacy_report: dict | None = None
    if args.resume and state_file.exists():
        saved_resume = json.loads(state_file.read_text())
        ad_cfg_file = out_dir / "adapter_config.json"
        if ad_cfg_file.is_file():
            ad_cfg_resume = json.loads(ad_cfg_file.read_text())
            if not isinstance(ad_cfg_resume, dict):
                raise ValueError(f"Resume adapter_config invalid: {ad_cfg_file} must be a JSON object.")
        elif saved_resume.get("peft_lora") is not None and raw_peft_lora is not None:
            raise ValueError(
                f"Resume adapter_config missing: {ad_cfg_file} is required to verify peft_lora identity."
            )
        report_file = out_dir / "side_adapter_report.json"
        if (
            saved_resume.get("stage") == "done"
            and report_file.is_file()
            and report_file.stat().st_mtime_ns >= state_file.stat().st_mtime_ns
        ):
            legacy_report = json.loads(report_file.read_text())
        # Fail fast before any LoRA Hub download if presence/absence already disagrees
        if raw_peft_lora is None and (
            saved_resume.get("peft_lora") is not None
            or (ad_cfg_resume is not None and ad_cfg_resume.get("peft_lora") is not None)
        ):
            _validate_resume_state(
                saved_resume,
                model_id=args.model,
                seq_len=args.seq_len,
                stage3_seq_len=s3_seq_len,
                niah_mix_prob=args.niah_mix_prob,
                kv_budget=args.kv_budget,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                stage1_niah_mix_prob=s1_niah_mix_prob,
                niah_max_needles=args.niah_max_needles,
                niah_chain_prob=args.niah_chain_prob,
                router_sem_mode=args.router_sem_mode,
                router_sem_scale=router_sem_scale,
                router_hnov_scale=router_hnov_scale,
                load_in_4bit=args.load_in_4bit,
                moe_int4=args.moe_int4,
                ple_int8=args.ple_int8,
                peft_lora=None,
                teacher_tlce=args.teacher_tlce,
                tlce_threshold=args.tlce_threshold,
                tlce_max_weight=args.tlce_max_weight,
                repeat_mix_prob=args.repeat_mix_prob,
                stage1_repeat_mix_prob=s1_repeat_mix_prob,
                repeat_span_len=args.repeat_span_len,
                stage3b_kl_weight=args.stage3b_kl_weight,
                stage3b_ce_weight=args.stage3b_ce_weight,
                unfreeze_moe_routers=args.unfreeze_moe_routers,
                keep_reader_layers=keep_reader_layers,
                use_integral_state=args.use_integral_state,
                integral_layers=integral_layers,
                router_mlp_rank=router_mlp_rank,
                router_prior_count=router_prior_count,
                router_block_carry=router_block_carry,
                allow_neg_eigval=allow_neg_eigval,
                value_weighted_oracle=value_weighted_oracle,
                router_listnet_weight=router_listnet_weight,
                stage3_router_weight=stage3_router_weight,
                stage3_router_layers=stage3_router_layers,
                stage1_steps=args.stage1_steps,
                stage3_steps=args.stage3_steps,
                stage3b_steps=args.stage3b_steps,
                adapter_config=ad_cfg_resume,
                legacy_report=legacy_report,
            )
        if raw_peft_lora is not None and saved_resume.get("peft_lora") is None:
            raise ValueError(
                f"Resume peft_lora mismatch: checkpoint has None, got {raw_peft_lora!r}. "
                f"Use a new --out-dir or omit --resume when changing training settings."
            )

    if raw_peft_lora is not None:
        saved_lora = saved_resume.get("peft_lora") if saved_resume is not None else None
        if (
            saved_resume is not None
            and not Path(raw_peft_lora).is_dir()
            and saved_lora is not None
            and raw_peft_lora != saved_lora
        ):
            raise ValueError(
                f"Resume peft_lora mismatch: checkpoint has {saved_lora!r}, got {raw_peft_lora!r}. "
                f"Use a new --out-dir or omit --resume when changing training settings."
            )
        pinned_rev = (
            saved_resume.get("peft_lora_revision")
            if (saved_resume is not None and raw_peft_lora == saved_lora)
            else None
        )
        lora_id = resolve_peft_lora_identity(raw_peft_lora, revision=pinned_rev)
        peft_lora = lora_id["source"]
        peft_lora_sha256 = lora_id["sha256"]
        peft_lora_revision = lora_id["revision"]

    if saved_resume is not None:
        _validate_resume_state(
            saved_resume,
            model_id=args.model,
            seq_len=args.seq_len,
            stage3_seq_len=s3_seq_len,
            niah_mix_prob=args.niah_mix_prob,
            kv_budget=args.kv_budget,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            stage1_niah_mix_prob=s1_niah_mix_prob,
            niah_max_needles=args.niah_max_needles,
            niah_chain_prob=args.niah_chain_prob,
            router_sem_mode=args.router_sem_mode,
            router_sem_scale=router_sem_scale,
            router_hnov_scale=router_hnov_scale,
            load_in_4bit=args.load_in_4bit,
            moe_int4=args.moe_int4,
            ple_int8=args.ple_int8,
            peft_lora=peft_lora,
            peft_lora_sha256=peft_lora_sha256,
            peft_lora_revision=peft_lora_revision,
            teacher_tlce=args.teacher_tlce,
            tlce_threshold=args.tlce_threshold,
            tlce_max_weight=args.tlce_max_weight,
            repeat_mix_prob=args.repeat_mix_prob,
            stage1_repeat_mix_prob=s1_repeat_mix_prob,
            repeat_span_len=args.repeat_span_len,
            stage3b_kl_weight=args.stage3b_kl_weight,
            stage3b_ce_weight=args.stage3b_ce_weight,
            unfreeze_moe_routers=args.unfreeze_moe_routers,
            keep_reader_layers=keep_reader_layers,
            use_integral_state=args.use_integral_state,
            integral_layers=integral_layers,
            router_mlp_rank=router_mlp_rank,
            router_prior_count=router_prior_count,
            router_block_carry=router_block_carry,
            allow_neg_eigval=allow_neg_eigval,
            value_weighted_oracle=value_weighted_oracle,
            router_listnet_weight=router_listnet_weight,
            stage3_router_weight=stage3_router_weight,
            stage3_router_layers=stage3_router_layers,
            stage1_steps=args.stage1_steps,
            stage3_steps=args.stage3_steps,
            stage3b_steps=args.stage3b_steps,
            adapter_config=ad_cfg_resume,
            legacy_report=legacy_report,
        )
        s1_start = int(saved_resume.get("stage1_step", 0))
        s3_start = int(saved_resume.get("stage3_step", 0))
        s3b_start = int(saved_resume.get("stage3b_step", 0))

    q_tag = "4-bit NF4 -> " if args.load_in_4bit else ("MoE INT4-gs32 -> " if args.moe_int4 else "")
    lora_tag = f" + LoRA {peft_lora}" if peft_lora else ""
    print(
        f"Loading frozen teacher {args.model}{lora_tag} ({q_tag}{dtype}, device={device})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    teacher = _load_hf_teacher(
        args.model,
        dtype=dtype,
        load_in_4bit=args.load_in_4bit,
        moe_int4=args.moe_int4,
        moe_gpu_layers=args.moe_int4_gpu_layers,
        evict_hf_shards=args.evict_hf_shards,
        ple_int8=args.ple_int8,
        peft_lora=peft_lora,
        peft_lora_revision=peft_lora_revision,
        peft_lora_sha256=peft_lora_sha256,
    ).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    if not args.load_in_4bit and not args.moe_int4 and not hasattr(teacher, "hf_device_map"):
        teacher.to(device)

    # Build train / eval / calibration streams
    hf_tok_iter: Iterator[int] | None = None
    eval_2k: list[torch.Tensor] = []
    if args.local_train_glob:
        if not args.local_eval_files:
            raise ValueError(
                "--local-eval-files is required with --local-train-glob so held-out PPL is never evaluated on training chunks"
            )
        excl = {str(Path(f).resolve()) for f in args.local_eval_files}
        if args.niah_haystack_glob:
            for pat in args.niah_haystack_glob:
                excl.update(str(Path(f).resolve()) for f in glob.glob(pat, recursive=True))
        tr_chunks_s1 = make_local_chunks(tok, args.local_train_glob, excl, args.seq_len)
        if not tr_chunks_s1:
            raise ValueError(f"No Stage 1 chunks built from --local-train-glob at seq_len={args.seq_len}")
        stream_s1: Iterator[torch.Tensor] = cycle_chunks(tr_chunks_s1, args.batch_size, start_batch=s1_start)
        if s3_seq_len != args.seq_len:
            tr_chunks_s3 = make_local_chunks(tok, args.local_train_glob, excl, s3_seq_len)
            if not tr_chunks_s3:
                raise ValueError(f"No Stage 3 chunks built from --local-train-glob at stage3_seq_len={s3_seq_len}")
            stream_s3: Iterator[torch.Tensor] = cycle_chunks(tr_chunks_s3, args.batch_size, start_batch=s3_start * args.grad_accum)
            stream_s3b: Iterator[torch.Tensor] = cycle_chunks(
                tr_chunks_s3, args.batch_size, start_batch=(args.stage3_steps + s3b_start) * args.grad_accum
            )
            cal_pool = tr_chunks_s3 if len(tr_chunks_s3) >= 4 else tr_chunks_s1
        else:
            stream_s3 = cycle_chunks(tr_chunks_s1, args.batch_size, start_batch=args.stage1_steps + s3_start * args.grad_accum)
            stream_s3b = cycle_chunks(
                tr_chunks_s1,
                args.batch_size,
                start_batch=args.stage1_steps + (args.stage3_steps + s3b_start) * args.grad_accum,
            )
            cal_pool = tr_chunks_s1
        ev1_chunks = make_local_chunks(tok, args.local_eval_files, set(), args.seq_len, shuffle=False)
        eval_1k = [torch.tensor([c], dtype=torch.long) for c in ev1_chunks[: args.eval_batches]]
        ev2_chunks = make_local_chunks(tok, args.local_eval_files, set(), args.eval_ood_len, shuffle=False)
        eval_2k = [torch.tensor([c], dtype=torch.long) for c in ev2_chunks[: max(args.eval_batches // 2, 1)]]
        cal_batches = [torch.tensor([c], dtype=torch.long) for c in cal_pool[:16]]
    else:
        bos_id = tok.bos_token_id
        s1_body = args.seq_len - (1 if bos_id is not None else 0)
        s3_body = s3_seq_len - (1 if bos_id is not None else 0)
        hf_tok_iter = iter_hf_tokens(tok, args.dataset, args.dataset_config)
        eval_1k = take_token_batches(hf_tok_iter, args.seq_len, 1, args.eval_batches, bos_token_id=bos_id)
        if args.eval_ood_len > args.seq_len:
            eval_2k = take_token_batches(
                hf_tok_iter, args.eval_ood_len, 1, max(args.eval_batches // 2, 1), bos_token_id=bos_id
            )
        cal_batches = take_token_batches(hf_tok_iter, s3_seq_len, 1, 12, bos_token_id=bos_id)
        s1_skip_toks = s1_start * args.batch_size * s1_body
        if s1_skip_toks > 0:
            deque(itertools.islice(hf_tok_iter, s1_skip_toks), maxlen=0)
        s3_skip_toks = s3_start * args.grad_accum * args.batch_size * s3_body
        s3b_skip_toks = (
            (s3_start + s3b_start) if s3_start >= args.stage3_steps else s3b_start
        ) * args.grad_accum * args.batch_size * s3_body
        stream_s1 = stream_token_batches(hf_tok_iter, args.seq_len, args.batch_size, bos_token_id=bos_id)
        stream_s3 = stream_token_batches(
            hf_tok_iter, s3_seq_len, args.batch_size, skip_tokens=s3_skip_toks, bos_token_id=bos_id
        )
        stream_s3b = stream_token_batches(
            hf_tok_iter, s3_seq_len, args.batch_size, skip_tokens=s3b_skip_toks, bos_token_id=bos_id
        )

    min_dist = args.local_window + 16
    if s1_repeat_mix_prob > 0.0 or args.repeat_mix_prob > 0.0:
        sent_end_ids = _resolve_sentence_end_ids(tok)
        if s1_repeat_mix_prob > 0.0:
            stream_s1 = mix_boundary_repetitions(
                stream_s1,
                s1_repeat_mix_prob,
                span_len=args.repeat_span_len,
                min_gap=args.local_window,
                sentence_end_ids=sent_end_ids,
                seed=151,
                start_batch=s1_start,
            )
        if args.repeat_mix_prob > 0.0:
            stream_s3 = mix_boundary_repetitions(
                stream_s3,
                args.repeat_mix_prob,
                span_len=args.repeat_span_len,
                min_gap=args.local_window,
                sentence_end_ids=sent_end_ids,
                seed=252,
                start_batch=s3_start * args.grad_accum,
            )
            stream_s3b = mix_boundary_repetitions(
                stream_s3b,
                args.repeat_mix_prob,
                span_len=args.repeat_span_len,
                min_gap=args.local_window,
                sentence_end_ids=sent_end_ids,
                seed=353,
                start_batch=s3b_start * args.grad_accum,
            )
    if s1_niah_mix_prob > 0.0:
        stream_s1 = mix_synthetic_retrieval(
            stream_s1,
            tok,
            s1_niah_mix_prob,
            min_distance=min_dist,
            max_needles=args.niah_max_needles,
            chain_prob=args.niah_chain_prob,
            seed=101 + s1_start,
        )
    if args.niah_mix_prob > 0.0:
        stream_s3 = mix_synthetic_retrieval(
            stream_s3,
            tok,
            args.niah_mix_prob,
            min_distance=min_dist,
            max_needles=args.niah_max_needles,
            chain_prob=args.niah_chain_prob,
            seed=202 + s3_start,
        )
        stream_s3b = mix_synthetic_retrieval(
            stream_s3b,
            tok,
            args.niah_mix_prob,
            min_distance=min_dist,
            max_needles=args.niah_max_needles,
            chain_prob=args.niah_chain_prob,
            seed=303 + s3b_start,
        )

    filler_toks: list[int] | None = None
    if args.niah_haystack_glob:
        hay_paths = []
        for pat in args.niah_haystack_glob:
            hay_paths.extend(sorted(glob.glob(pat, recursive=True)))
        hay_txt = "\n\n".join(Path(p).read_text(errors="ignore") for p in hay_paths if Path(p).is_file())
        filler_toks = tok.encode(hay_txt, add_special_tokens=False)

    # Evaluate frozen teacher ONCE on GPU (step-0 logits, held-out PPL, optional NIAH), then wrap
    # its frozen projections in-place (`share_backbone=True`) and drop the outer HF shell so
    # 8B-14B models never hold 2x weights in VRAM or host RAM.
    teacher_niah: dict[str, str] = {}
    with torch.no_grad():
        sample = eval_1k[0][: min(2, eval_1k[0].size(0))].to(device)
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
            t_logits = teacher(sample).logits.float().cpu()
        print("\n=== HELD-OUT EVALUATION (TEACHER) ===", flush=True)
        p1_t = eval_ppl(teacher, eval_1k, device, dtype)
        p2_t: float | None = None
        p2_t_str = "   n/a"
        if eval_2k:
            p2_t = eval_ppl(teacher, eval_2k, device, dtype)
            p2_t_str = f"{p2_t:6.3f}"
        print(f"  {'teacher':18s}: PPL@{args.seq_len}={p1_t:6.3f} | PPL@{args.eval_ood_len}={p2_t_str}", flush=True)
        if filler_toks is not None:
            for ctx_len in args.niah_lengths:
                h_t, n_t = eval_streaming_niah(teacher, tok, filler_toks, device, dtype, ctx_tokens=ctx_len, is_teacher=True)
                teacher_niah[str(ctx_len)] = f"{h_t}/{n_t}"
                print(f"  teacher NIAH@{ctx_len}: {h_t}/{n_t}", flush=True)

        student = convert_hf_to_block_exit_adapter(
            teacher,
            sink_tokens=args.sink_tokens,
            local_window=args.local_window,
            block_span=args.block_span,
            target_global_kv_budget=args.kv_budget,
            router_sem_mode=args.router_sem_mode,
            router_sem_scale=router_sem_scale,
            router_hnov_scale=router_hnov_scale,
            keep_reader_layers=tuple(keep_reader_layers),
            use_integral_state=args.use_integral_state,
            integral_layers=tuple(integral_layers),
            router_mlp_rank=router_mlp_rank,
            router_prior_count=router_prior_count,
            router_block_carry=router_block_carry,
            allow_neg_eigval=allow_neg_eigval,
            share_backbone=True,
        )
        del teacher
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        adapter_params = student.freeze_backbone()
        n_total = sum(p.numel() for p in student.parameters())
        n_adapt = sum(p.numel() for p in adapter_params)
        n_adapted_layers = sum(1 for blk in student.layers if blk.mixer.is_adapted)
        n_kept_readers = sum(1 for blk in student.layers if getattr(blk.mixer, "is_kept_reader", False))
        n_integral_layers = sum(1 for blk in student.layers if getattr(blk.mixer, "has_integral_state", False))
        extra_tags = []
        if n_kept_readers:
            extra_tags.append(f"readers={list(student.config.keep_reader_layers)}")
        if n_integral_layers:
            extra_tags.append(f"integral={n_integral_layers}L")
        extra_str = (", " + ", ".join(extra_tags)) if extra_tags else ""
        print(
            f"Backbone 100% frozen ({n_total/1e6:.1f}M params stored, {n_adapted_layers}/{len(student.layers)} adapted layers{extra_str}) | "
            f"Side-adapter: {n_adapt/1e6:.2f}M trainable ({2*n_adapt/1e6:.1f} MB BF16)",
            flush=True,
        )
        orig_moe_router_pairs: list[tuple[torch.nn.Parameter, torch.Tensor]] = [
            (p, p.detach().clone()) for _, p in find_bf16_moe_router_params(student)
        ]
        orig_moe_router_state: dict[str, torch.Tensor] = {
            pname: p.detach().clone() for pname, p in find_bf16_moe_router_params(student)
        }
        if args.resume and state_file.exists():
            load_side_adapter(student, out_dir)
            s3b_tag = f", stage3b_step={s3b_start}/{args.stage3b_steps}" if args.stage3b_steps > 0 else ""
            print(
                f"[Resume] Loaded {out_dir} (stage1_step={s1_start}/{args.stage1_steps}, stage3_step={s3_start}/{args.stage3_steps}{s3b_tag})",
                flush=True,
            )

        with _with_frozen_router_snapshot(orig_moe_router_pairs):
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                s_logits = student(sample, force_routing="all_kv").float().cpu()
        diff = (t_logits - s_logits).abs()
        step0_max = float(diff.max().item())
        step0_mean = float(diff.mean().item())
        step0_argmax = float((t_logits.argmax(-1) == s_logits.argmax(-1)).float().mean().item())
        step0_kl = sum(
            float(F.kl_div(F.log_softmax(s_logits[b], dim=-1), F.softmax(t_logits[b], dim=-1), reduction="batchmean").item())
            for b in range(sample.size(0))
        ) / max(sample.size(0), 1)
        del t_logits, s_logits, diff
    print(f"Step-0 all_kv vs teacher: max={step0_max:.5f} mean={step0_mean:.5f} kl={step0_kl:.6f} argmax={100*step0_argmax:.2f}%", flush=True)
    if dtype == torch.bfloat16:
        assert step0_kl < 0.01 and step0_mean < 0.15 and step0_argmax >= 0.95
    else:
        assert step0_max < 1e-2

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    def _save_ckpt(stage_name: str, s1_done: int, s3_done: int, s3b_done: int = 0) -> None:
        export_side_adapter(
            student,
            out_dir,
            weight_dtype=torch.float32,
            base_model_id=args.model,
            peft_lora=peft_lora,
            peft_lora_sha256=peft_lora_sha256,
            peft_lora_revision=peft_lora_revision,
        )
        _atomic_write_json(
            state_file,
            {
                "teacher_model": args.model,
                "stage": stage_name,
                "calibrated": stage_name == "done",
                "stage1_step": s1_done,
                "stage3_step": s3_done,
                "stage3b_step": s3b_done,
                "seq_len": args.seq_len,
                "stage3_seq_len": s3_seq_len,
                "niah_mix_prob": args.niah_mix_prob,
                "stage1_niah_mix_prob": s1_niah_mix_prob,
                "niah_max_needles": args.niah_max_needles,
                "niah_chain_prob": args.niah_chain_prob,
                "router_sem_mode": student.config.router_sem_mode,
                "router_sem_scale": student.config.router_sem_scale,
                "router_hnov_scale": student.config.router_hnov_scale,
                "kv_budget": args.kv_budget,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "load_in_4bit": bool(args.load_in_4bit),
                "moe_int4": bool(args.moe_int4),
                "ple_int8": bool(args.ple_int8),
                "peft_lora": peft_lora,
                "peft_lora_sha256": peft_lora_sha256,
                "peft_lora_revision": peft_lora_revision,
                "teacher_tlce": bool(args.teacher_tlce),
                "tlce_threshold": args.tlce_threshold,
                "tlce_max_weight": args.tlce_max_weight,
                "repeat_mix_prob": args.repeat_mix_prob,
                "stage1_repeat_mix_prob": s1_repeat_mix_prob,
                "repeat_span_len": args.repeat_span_len,
                "stage3b_kl_weight": args.stage3b_kl_weight,
                "stage3b_ce_weight": args.stage3b_ce_weight,
                "unfreeze_moe_routers": bool(args.unfreeze_moe_routers),
                "keep_reader_layers": list(student.config.keep_reader_layers),
                "use_integral_state": bool(student.config.use_integral_state),
                "integral_layers": list(student.config.integral_layers),
                "router_mlp_rank": int(student.config.router_mlp_rank),
                "router_prior_count": float(student.config.router_prior_count),
                "router_block_carry": float(student.config.router_block_carry),
                "allow_neg_eigval": bool(student.config.allow_neg_eigval),
                "value_weighted_oracle": bool(value_weighted_oracle),
                "router_listnet_weight": float(router_listnet_weight),
                "stage3_router_weight": float(stage3_router_weight),
                "stage3_router_layers": int(stage3_router_layers),
            },
        )

    t0 = time.perf_counter()
    m3b = None
    try:
        def _on_s1_step(step: int, _loss: float) -> None:
            if args.save_every > 0 and (step % args.save_every == 0 or step == args.stage1_steps):
                _save_ckpt("stage1", step, s3_start, s3b_start)

        m1 = stage1_block_exit_transfer(
            student,
            stream_s1,
            lr=args.stage1_lr,
            max_steps=args.stage1_steps,
            amp_dtype=dtype,
            start_step=s1_start,
            log_every=args.log_every,
            sadl_diag_every=args.sadl_diag_every,
            value_weighted_oracle=value_weighted_oracle,
            router_listnet_weight=router_listnet_weight,
            on_step_end=_on_s1_step,
        )
        print(f"[Stage 1] steps={m1.steps} (T={args.seq_len}, {time.perf_counter()-t0:.1f}s) loss {m1.start_loss:.4f} -> {m1.end_loss:.4f}", flush=True)

        if args.grad_checkpointing:
            student.set_gradient_checkpointing(True)

        def _on_s3_step(step: int, _loss: float) -> None:
            if args.save_every > 0 and (step % args.save_every == 0 or step == args.stage3_steps):
                _save_ckpt("stage3", args.stage1_steps, step, s3b_start)

        t3 = time.perf_counter()
        m3 = stage3_block_exit_kl_recovery(
            student,
            stream_s3,
            teacher=None,
            lr=args.stage3_lr,
            max_steps=args.stage3_steps,
            grad_accum=args.grad_accum,
            teacher_tlce=args.teacher_tlce,
            tlce_threshold=args.tlce_threshold,
            tlce_max_weight=args.tlce_max_weight,
            router_loss_weight=stage3_router_weight,
            router_layers_per_step=stage3_router_layers,
            value_weighted_oracle=value_weighted_oracle,
            router_listnet_weight=router_listnet_weight,
            amp_dtype=dtype,
            start_step=s3_start,
            log_every=args.log_every,
            sadl_diag_every=args.sadl_diag_every,
            on_step_end=_on_s3_step,
        )
        print(
            f"[Stage 3] steps={m3.steps}x{args.grad_accum} (T={s3_seq_len}, ckpt={args.grad_checkpointing}, "
            f"tlce={args.teacher_tlce}, {time.perf_counter()-t3:.1f}s) teacher_kl {m3.start_loss:.4f} -> {m3.end_loss:.4f}",
            flush=True,
        )

        if args.stage3b_steps > 0:
            def _on_s3b_step(step: int, _loss: float) -> None:
                if args.save_every > 0 and (step % args.save_every == 0 or step == args.stage3b_steps):
                    _save_ckpt("stage3b", args.stage1_steps, args.stage3_steps, step)

            t3b = time.perf_counter()
            m3b = stage3b_kl_anchored_sft(
                student,
                stream_s3b,
                teacher=None,
                lr=args.stage3b_lr,
                moe_router_lr=args.stage3b_moe_router_lr,
                max_steps=args.stage3b_steps,
                grad_accum=args.grad_accum,
                kl_weight=args.stage3b_kl_weight,
                ce_weight=args.stage3b_ce_weight,
                unfreeze_moe_routers=args.unfreeze_moe_routers,
                orig_moe_router_state=(orig_moe_router_state if orig_moe_router_state else None),
                teacher_tlce=args.teacher_tlce,
                tlce_threshold=args.tlce_threshold,
                tlce_max_weight=args.tlce_max_weight,
                amp_dtype=dtype,
                start_step=s3b_start,
                log_every=args.log_every,
                sadl_diag_every=args.sadl_diag_every,
                on_step_end=_on_s3b_step,
            )
            print(
                f"[Stage 3b] steps={m3b.steps}x{args.grad_accum} (T={s3_seq_len}, kl_w={args.stage3b_kl_weight}, "
                f"ce_w={args.stage3b_ce_weight}, tlce={args.teacher_tlce}, moe_routers={args.unfreeze_moe_routers}, "
                f"{time.perf_counter()-t3b:.1f}s) loss {m3b.start_loss:.4f} -> {m3b.end_loss:.4f}",
                flush=True,
            )
    finally:
        student.set_gradient_checkpointing(False)
        if hf_tok_iter is not None and hasattr(hf_tok_iter, "close"):
            hf_tok_iter.close()

    peak_train_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3) if device.type == "cuda" else 0.0
    if device.type == "cuda":
        print(f"[VRAM] peak training allocated = {peak_train_gib:.2f} GiB", flush=True)

    realized_cal = calibrate_block_exit_thresholds(
        student, cal_batches, target_global_kv_budget=args.kv_budget, amp_dtype=dtype
    )
    print(f"[Calibrate] streaming threshold target={100*args.kv_budget:.1f}% -> in_sample_quantile={100*realized_cal:.2f}%", flush=True)

    # Export final compact BF16 side-adapter + mark train_state done
    out_path = export_side_adapter(
        student,
        out_dir,
        weight_dtype=dtype,
        base_model_id=args.model,
        peft_lora=peft_lora,
        peft_lora_sha256=peft_lora_sha256,
        peft_lora_revision=peft_lora_revision,
    )
    _atomic_write_json(
        state_file,
        {
            "teacher_model": args.model,
            "stage": "done",
            "calibrated": True,
            "stage1_step": args.stage1_steps,
            "stage3_step": args.stage3_steps,
            "stage3b_step": args.stage3b_steps,
            "seq_len": args.seq_len,
            "stage3_seq_len": s3_seq_len,
            "niah_mix_prob": args.niah_mix_prob,
            "stage1_niah_mix_prob": s1_niah_mix_prob,
            "niah_max_needles": args.niah_max_needles,
            "niah_chain_prob": args.niah_chain_prob,
            "router_sem_mode": student.config.router_sem_mode,
            "router_sem_scale": student.config.router_sem_scale,
            "router_hnov_scale": student.config.router_hnov_scale,
            "kv_budget": args.kv_budget,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "load_in_4bit": bool(args.load_in_4bit),
            "moe_int4": bool(args.moe_int4),
            "ple_int8": bool(args.ple_int8),
            "peft_lora": peft_lora,
            "peft_lora_sha256": peft_lora_sha256,
            "peft_lora_revision": peft_lora_revision,
            "teacher_tlce": bool(args.teacher_tlce),
            "tlce_threshold": args.tlce_threshold,
            "tlce_max_weight": args.tlce_max_weight,
            "repeat_mix_prob": args.repeat_mix_prob,
            "stage1_repeat_mix_prob": s1_repeat_mix_prob,
            "repeat_span_len": args.repeat_span_len,
            "stage3b_kl_weight": args.stage3b_kl_weight,
            "stage3b_ce_weight": args.stage3b_ce_weight,
            "unfreeze_moe_routers": bool(args.unfreeze_moe_routers),
            "keep_reader_layers": list(student.config.keep_reader_layers),
            "use_integral_state": bool(student.config.use_integral_state),
            "integral_layers": list(student.config.integral_layers),
            "router_mlp_rank": int(student.config.router_mlp_rank),
            "router_prior_count": float(student.config.router_prior_count),
            "router_block_carry": float(student.config.router_block_carry),
            "allow_neg_eigval": bool(student.config.allow_neg_eigval),
            "value_weighted_oracle": bool(value_weighted_oracle),
            "router_listnet_weight": float(router_listnet_weight),
            "stage3_router_weight": float(stage3_router_weight),
            "stage3_router_layers": int(stage3_router_layers),
        },
    )
    ad_file = out_path / "ark_gdn_adapter.safetensors"
    ad_mib = ad_file.stat().st_size / (1024.0 ** 2) if ad_file.exists() else 0.0
    print(f"Exported side-adapter to {out_path} ({ad_mib:.2f} MiB)", flush=True)

    results: dict = {
        "teacher_model": args.model,
        "peft_lora": peft_lora,
        "peft_lora_sha256": peft_lora_sha256,
        "peft_lora_revision": peft_lora_revision,
        "adapter_params": n_adapt,
        "adapted_layers": n_adapted_layers,
        "total_layers": len(student.layers),
        "keep_reader_layers": list(student.config.keep_reader_layers),
        "use_integral_state": bool(student.config.use_integral_state),
        "integral_layers": list(student.config.integral_layers),
        "router_mlp_rank": int(student.config.router_mlp_rank),
        "router_prior_count": float(student.config.router_prior_count),
        "router_block_carry": float(student.config.router_block_carry),
        "allow_neg_eigval": bool(student.config.allow_neg_eigval),
        "value_weighted_oracle": bool(value_weighted_oracle),
        "router_listnet_weight": float(router_listnet_weight),
        "stage3_router_weight": float(stage3_router_weight),
        "stage3_router_layers": int(stage3_router_layers),
        "adapter_file_mib": round(ad_mib, 2),
        "peak_train_vram_gib": round(peak_train_gib, 2),
        "seq_len": args.seq_len,
        "stage3_seq_len": s3_seq_len,
        "grad_checkpointing": args.grad_checkpointing,
        "niah_mix_prob": args.niah_mix_prob,
        "stage1_niah_mix_prob": s1_niah_mix_prob,
        "niah_max_needles": args.niah_max_needles,
        "niah_chain_prob": args.niah_chain_prob,
        "teacher_tlce": bool(args.teacher_tlce),
        "tlce_threshold": args.tlce_threshold,
        "tlce_max_weight": args.tlce_max_weight,
        "repeat_mix_prob": args.repeat_mix_prob,
        "stage1_repeat_mix_prob": s1_repeat_mix_prob,
        "repeat_span_len": args.repeat_span_len,
        "unfreeze_moe_routers": bool(args.unfreeze_moe_routers),
        "sadl_diag_every": args.sadl_diag_every,
        "router_sem_mode": student.config.router_sem_mode,
        "router_sem_scale": student.config.router_sem_scale,
        "router_hnov_scale": student.config.router_hnov_scale,
        "load_in_4bit": args.load_in_4bit,
        "moe_int4": args.moe_int4,
        "moe_int4_gpu_layers": args.moe_int4_gpu_layers,
        "ple_int8": args.ple_int8,
        "step0_all_kv": {"max": step0_max, "mean": step0_mean, "kl": step0_kl, "argmax": step0_argmax},
        "stage1": m1.__dict__,
        "stage3": m3.__dict__,
        "stage3b": (m3b.__dict__ if m3b is not None else None),
        "calibration_quantile_fraction": realized_cal,
        "ppl_1k": {},
        "ppl_2k": {},
    }
    if s1_start > 0 or s3_start > 0 or s3b_start > 0:
        results["resumed_from"] = {
            "stage1_step": s1_start,
            "stage3_step": s3_start,
            "stage3b_step": s3b_start,
        }

    student_modes = [
        ("window_only", {"force_routing": "window_only"}),
        ("no_gdn_topk", {"routing_policy": "topk", "global_kv_budget": args.kv_budget, "force_routing": "no_gdn"}),
        ("ark_gdn_topk", {"routing_policy": "topk", "global_kv_budget": args.kv_budget, "force_routing": "learned"}),
        ("ark_gdn_stream", {"routing_policy": "threshold", "force_routing": "learned"}),
    ]
    print("\n=== HELD-OUT EVALUATION (STUDENT) ===", flush=True)
    for name, kw in student_modes:
        p1 = eval_ppl(student, eval_1k, device, dtype, **kw)
        results["ppl_1k"][name] = round(p1, 3)
        p2_str = "   n/a"
        if eval_2k:
            p2 = eval_ppl(student, eval_2k, device, dtype, **kw)
            results["ppl_2k"][name] = round(p2, 3)
            p2_str = f"{p2:6.3f}"
        print(f"  {name:18s}: PPL@{args.seq_len}={p1:6.3f} | PPL@{args.eval_ood_len}={p2_str}", flush=True)

    p1_15 = eval_ppl(student, eval_1k, device, dtype, routing_policy="topk", global_kv_budget=0.15, force_routing="learned")
    p2_15 = eval_ppl(student, eval_2k, device, dtype, routing_policy="topk", global_kv_budget=0.15, force_routing="learned") if eval_2k else None
    results["elastic_15pct"] = {
        "ppl_1k": round(p1_15, 3),
        "ppl_2k": round(p2_15, 3) if p2_15 is not None else None,
    }
    print(
        f"  {'ark_gdn_elastic15':18s}: PPL@{args.seq_len}={p1_15:6.3f}"
        + (f" | PPL@{args.eval_ood_len}={p2_15:6.3f}" if p2_15 is not None else ""),
        flush=True,
    )

    # Measure real BlockExitArkCache memory stats on an eval sequence before swapping student off GPU
    sample_mem = (eval_2k[0] if eval_2k else eval_1k[0])[:1].to(device)
    cache = student.create_cache(1, dtype=dtype, device=device, initial_blocks=4)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
        student(sample_mem, cache=cache, routing_policy="threshold", force_routing="learned")
    mstats = cache.memory_stats()
    results["block_exit_cache_stats"] = mstats
    del cache

    # Optional clean multi-length streaming NIAH evaluation (student; teacher already evaluated above)
    if filler_toks is not None:
        results["niah"] = {}
        elastic_niah: dict[str, str] = {}
        for ctx_len in args.niah_lengths:
            key = str(ctx_len)
            results["niah"][key] = {}
            print(f"\n=== STREAMING {ctx_len}-TOK NIAH (STUDENT, BlockExitArkCache) ===", flush=True)
            for name, kw in student_modes:
                h, n = eval_streaming_niah(
                    student, tok, filler_toks, device, dtype, ctx_tokens=ctx_len, is_teacher=False, **kw
                )
                results["niah"][key][name] = f"{h}/{n}"
                print(f"  {name:18s}: {h}/{n}", flush=True)
            h15, n15 = eval_streaming_niah(
                student,
                tok,
                filler_toks,
                device,
                dtype,
                ctx_tokens=ctx_len,
                routing_policy="topk",
                global_kv_budget=0.15,
                force_routing="learned",
            )
            elastic_niah[key] = f"{h15}/{n15}"
            print(f"  {'ark_gdn_elastic15':18s}: {h15}/{n15}", flush=True)
            if key in teacher_niah:
                results["niah"][key]["teacher"] = teacher_niah[key]
        results["elastic_15pct"]["niah"] = elastic_niah

    results["ppl_1k"]["teacher"] = round(p1_t, 3)
    if p2_t is not None:
        results["ppl_2k"]["teacher"] = round(p2_t, 3)

    _atomic_write_json(out_path / "side_adapter_report.json", results)
    print(
        f"\nBlockExitArkCache (T={int(mstats['seq_len'])}, B=1): "
        f"{mstats['total_allocated_mib']:.2f} MiB vs dense {mstats['dense_kv_mib']:.2f} MiB "
        f"({mstats['vram_savings_x']:.2f}x, global_retained={100*mstats['global_retained_fraction']:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
