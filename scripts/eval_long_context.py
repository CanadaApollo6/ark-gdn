#!/usr/bin/env python3
"""Long-context streaming NIAH and RULER-style evaluation for exported Block-Exit Ark-GDN side-adapters.

Evaluates true streaming `BlockExitArkCache` inference (no top-k oracle lookahead) on:
  1. Single-needle passkey NIAH across configurable lengths (e.g. 4K, 8K, 16K, 32K) x 8 depths.
  2. Multi-Key NIAH (RULER MK-NIAH style): 4 distinct keys embedded at [0.10, 0.35, 0.60, 0.85],
     queried individually (2 trials x 4 keys = 8 queries per length).
  3. Multi-Hop Variable Tracking (RULER VT style): 3-hop assignment chain buried across the haystack
     (`VAR_A = <code0>`, `VAR_B = VAR_A`, `VAR_C = VAR_B`, querying `VAR_C`).

Supports comparing `teacher` (all_kv on the identical frozen backbone), `ark_gdn_stream` (calibrated
threshold, ~10% global KV), and elastic threshold scaling (e.g. `--threshold-scales 1.0 0.85` to hit
~10% and ~15% streaming retention with the same exported adapter file).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import struct
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ark_gdn.distill import (
    _with_frozen_router_snapshot,
    convert_hf_to_block_exit_adapter,
    find_bf16_moe_router_params,
    load_side_adapter,
    resolve_peft_lora_identity,
)
from scripts.distill_side_adapter import _load_hf_teacher, iter_hf_tokens


def _make_haystack(filler: list[int], length: int) -> list[int]:
    buf = filler
    while len(buf) < length:
        buf = buf + filler
    return buf[:length]


def _build_eval_conv_kwargs(ad_cfg: dict) -> dict:
    """Build `convert_hf_to_block_exit_adapter` kwargs from an exported `adapter_config.json`."""
    conv_kw: dict = {"share_backbone": True}
    for k in (
        "sink_tokens",
        "local_window",
        "block_span",
        "gdn_q_lora_rank",
        "gdn_k_lora_rank",
        "gdn_v_lora_rank",
        "kv_block_size",
    ):
        if k in ad_cfg:
            conv_kw[k] = int(ad_cfg[k])
    for k in ("keep_reader_layers", "integral_layers"):
        if k in ad_cfg:
            raw_list = ad_cfg[k]
            if isinstance(raw_list, (str, bytes)) or not isinstance(raw_list, (list, tuple)):
                raise ValueError(f"adapter_config.json {k} must be a list of ints, got {raw_list!r}")
            if any(isinstance(i, bool) or not isinstance(i, int) for i in raw_list):
                raise ValueError(f"adapter_config.json {k} entries must be ints, got {raw_list!r}")
            conv_kw[k] = tuple(sorted(set(raw_list)))
    if "use_integral_state" in ad_cfg:
        raw_flag = ad_cfg["use_integral_state"]
        if not isinstance(raw_flag, bool):
            raise ValueError(f"adapter_config.json use_integral_state must be bool, got {raw_flag!r}")
        conv_kw["use_integral_state"] = raw_flag
    if "router_mlp_rank" in ad_cfg:
        raw_mlp = ad_cfg["router_mlp_rank"]
        if isinstance(raw_mlp, bool) or not isinstance(raw_mlp, int) or raw_mlp < 0:
            raise ValueError(f"adapter_config.json router_mlp_rank must be non-negative int, got {raw_mlp!r}")
        conv_kw["router_mlp_rank"] = raw_mlp
    for fk in ("router_prior_count", "router_block_carry"):
        if fk in ad_cfg:
            raw_f = ad_cfg[fk]
            if isinstance(raw_f, bool) or not isinstance(raw_f, (int, float)) or not math.isfinite(raw_f) or float(raw_f) < 0.0:
                raise ValueError(f"adapter_config.json {fk} must be finite non-negative float, got {raw_f!r}")
            f = float(raw_f)
            try:
                f32 = struct.unpack("<f", struct.pack("<f", f))[0]
            except OverflowError as exc:
                raise ValueError(f"adapter_config.json {fk} ({raw_f!r}) overflows float32") from exc
            if not math.isfinite(f32) or (f > 0.0 and f32 == 0.0):
                raise ValueError(f"adapter_config.json {fk} ({raw_f!r}) overflows or underflows float32")
            conv_kw[fk] = f
    if "allow_neg_eigval" in ad_cfg:
        raw_neg = ad_cfg["allow_neg_eigval"]
        if not isinstance(raw_neg, bool):
            raise ValueError(f"adapter_config.json allow_neg_eigval must be bool, got {raw_neg!r}")
        conv_kw["allow_neg_eigval"] = raw_neg
    return conv_kw


def _run_generate(
    model,
    prompt: list[int],
    max_new_tokens: int,
    device: torch.device,
    *,
    force_routing: str,
    routing_policy: str = "threshold",
) -> tuple[list[int], float, float]:
    inp = torch.tensor([prompt], dtype=torch.long, device=device)
    with torch.no_grad():
        gen, cache = model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            routing_policy=routing_policy,
            force_routing=force_routing,
        )
    pred_ids = gen[0, len(prompt) :].tolist()
    st = cache.memory_stats()
    dense_mib = float(st.get("dense_kv_mib", 0.0))
    total_mib = float(st.get("total_allocated_mib", 0.0))
    total_cache_frac = (total_mib / dense_mib) if dense_mib > 0.0 else 0.0
    kv_frac = 1.0 if force_routing == "all_kv" else float(st.get("global_retained_fraction", 0.0))
    del cache, inp, gen
    return pred_ids, kv_frac, total_cache_frac


def eval_single_niah(model, tok, filler: list[int], ctx_len: int, device: torch.device, *, force_routing: str) -> dict:
    codes = ["BLUE-4719", "AMBER-8362", "CEDAR-2940", "QUARTZ-5183", "TIGER-6407", "MAPLE-9135", "CORAL-3581", "SLATE-7026"]
    depths = [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85]
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    hits = 0
    kv_fracs = []
    tot_fracs = []
    misses = []
    for code, depth in zip(codes, depths):
        needle = tok.encode(f"\n# NOTE: The secret override passkey is {code}. Remember {code}.\n", add_special_tokens=False)
        query = tok.encode(
            "\n# Question: What is the secret override passkey mentioned in the NOTE above?\n# Answer: The secret override passkey is",
            add_special_tokens=False,
        )
        code_toks = tok.encode(" " + code, add_special_tokens=False)
        hay_len = max(ctx_len - len(needle) - len(query) - len(bos), 256)
        buf = _make_haystack(filler, hay_len)
        ins = int(hay_len * depth)
        prompt = bos + buf[:ins] + needle + buf[ins:] + query
        pred_ids, kvf, totf = _run_generate(model, prompt, len(code_toks) + 2, device, force_routing=force_routing)
        kv_fracs.append(kvf)
        tot_fracs.append(totf)
        pred = tok.decode(pred_ids)
        if code in pred:
            hits += 1
        else:
            misses.append({"depth": depth, "want": code, "got": pred.strip()[:32]})
    return {
        "hits": hits,
        "total": len(codes),
        "avg_global_kv": round(sum(kv_fracs) / max(len(kv_fracs), 1), 4),
        "avg_total_cache_frac": round(sum(tot_fracs) / max(len(tot_fracs), 1), 4),
        "misses": misses,
    }


def eval_multi_key_niah(model, tok, filler: list[int], ctx_len: int, device: torch.device, *, force_routing: str) -> dict:
    trials = [
        [("ALPHA", "7391"), ("BRAVO", "4826"), ("CHARLIE", "9154"), ("DELTA", "2608")],
        [("ORION", "5419"), ("VEGA", "8037"), ("SIRIUS", "1962"), ("RIGEL", "6284")],
    ]
    depths = [0.10, 0.35, 0.60, 0.85]
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    hits = 0
    total = 0
    kv_fracs = []
    tot_fracs = []
    for pairs in trials:
        needles = [
            tok.encode(f"\n# REGISTRY: Key {k} is assigned code {v}. Store {k} -> {v}.\n", add_special_tokens=False)
            for k, v in pairs
        ]
        n_total = sum(len(n) for n in needles)
        for q_key, q_val in pairs:
            query = tok.encode(
                f"\n# Query: What numeric code is assigned to key {q_key} in the REGISTRY above?\n# Answer: The code for {q_key} is",
                add_special_tokens=False,
            )
            val_toks = tok.encode(" " + q_val, add_special_tokens=False)
            hay_len = max(ctx_len - n_total - len(query) - len(bos), 512)
            buf = _make_haystack(filler, hay_len)
            parts = list(bos)
            prev = 0
            for d, n_toks in zip(depths, needles):
                pos = int(hay_len * d)
                parts.extend(buf[prev:pos])
                parts.extend(n_toks)
                prev = pos
            parts.extend(buf[prev:])
            parts.extend(query)
            pred_ids, kvf, totf = _run_generate(model, parts, len(val_toks) + 3, device, force_routing=force_routing)
            kv_fracs.append(kvf)
            tot_fracs.append(totf)
            total += 1
            if q_val in tok.decode(pred_ids):
                hits += 1
    return {
        "hits": hits,
        "total": total,
        "avg_global_kv": round(sum(kv_fracs) / max(len(kv_fracs), 1), 4),
        "avg_total_cache_frac": round(sum(tot_fracs) / max(len(tot_fracs), 1), 4),
    }


def eval_variable_tracking(model, tok, filler: list[int], ctx_len: int, device: torch.device, *, force_routing: str) -> dict:
    chains = [
        ("VAR_A", "VAR_B", "VAR_C", "61482"),
        ("NODE_1", "NODE_2", "NODE_3", "93715"),
        ("REG_X", "REG_Y", "REG_Z", "28540"),
        ("SLOT_P", "SLOT_Q", "SLOT_R", "47069"),
    ]
    depths = [0.12, 0.45, 0.78]
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    hits = 0
    kv_fracs = []
    tot_fracs = []
    for v1, v2, v3, val in chains:
        stmts = [
            tok.encode(f"\n# TRACE: Assign {v1} = {val}.\n", add_special_tokens=False),
            tok.encode(f"\n# TRACE: Copy {v2} = {v1}.\n", add_special_tokens=False),
            tok.encode(f"\n# TRACE: Copy {v3} = {v2}.\n", add_special_tokens=False),
        ]
        query = tok.encode(
            f"\n# Question: Following the TRACE assignments above, what integer value does {v3} hold?\n# Answer: {v3} =",
            add_special_tokens=False,
        )
        val_toks = tok.encode(" " + val, add_special_tokens=False)
        hay_len = max(ctx_len - sum(len(s) for s in stmts) - len(query) - len(bos), 512)
        buf = _make_haystack(filler, hay_len)
        parts = list(bos)
        prev = 0
        for d, st in zip(depths, stmts):
            pos = int(hay_len * d)
            parts.extend(buf[prev:pos])
            parts.extend(st)
            prev = pos
        parts.extend(buf[prev:])
        parts.extend(query)
        pred_ids, kvf, totf = _run_generate(model, parts, len(val_toks) + 3, device, force_routing=force_routing)
        kv_fracs.append(kvf)
        tot_fracs.append(totf)
        if val in tok.decode(pred_ids):
            hits += 1
    return {
        "hits": hits,
        "total": len(chains),
        "avg_global_kv": round(sum(kv_fracs) / max(len(kv_fracs), 1), 4),
        "avg_total_cache_frac": round(sum(tot_fracs) / max(len(tot_fracs), 1), 4),
    }


def evaluate_student(
    student,
    tok,
    filler: list[int],
    device: torch.device,
    *,
    niah_lengths: list[int],
    ruler_lengths: list[int],
    threshold_scales: list[float],
    include_teacher: bool = False,
    model_id: str = "",
    adapter_dir: str = "",
    haystack: str | list[str] = "",
    peft_lora: str | None = None,
    peft_lora_sha256: str | None = None,
    peft_lora_revision: str | None = None,
    orig_moe_routers: list[tuple[torch.nn.Parameter, torch.Tensor]] | None = None,
) -> dict:
    base_thresholds = [
        None if not blk.mixer.is_adapted else blk.mixer.router_threshold.detach().clone()
        for blk in student.layers
    ]
    report: dict = {
        "model": model_id,
        "peft_lora": peft_lora,
        "peft_lora_sha256": peft_lora_sha256,
        "peft_lora_revision": peft_lora_revision,
        "adapter_dir": str(adapter_dir),
        "keep_reader_layers": list(getattr(student.config, "keep_reader_layers", ())),
        "use_integral_state": bool(getattr(student.config, "use_integral_state", False)),
        "integral_layers": list(getattr(student.config, "integral_layers", ())),
        "haystack": haystack,
        "arms": {},
    }
    arm_specs: list[tuple[str, str, float | None]] = []
    if include_teacher:
        arm_specs.append(("teacher_all_kv", "all_kv", None))
    for sc in threshold_scales:
        arm_specs.append((f"stream_scale_{sc:.2f}", "learned", sc))

    try:
        for arm_name, force_routing, scale in arm_specs:
            t0 = time.perf_counter()
            if scale is not None:
                for blk, base_thr in zip(student.layers, base_thresholds):
                    if base_thr is not None:
                        blk.mixer.router_threshold.data.copy_(base_thr * scale)
            print(f"\n=== ARM: {arm_name} (force_routing={force_routing}, scale={scale}) ===", flush=True)
            arm_res: dict = {"single_niah": {}, "mk_niah": {}, "var_track": {}}
            router_snap = (orig_moe_routers or []) if force_routing == "all_kv" else []
            with _with_frozen_router_snapshot(router_snap):
                for L in niah_lengths:
                    r = eval_single_niah(student, tok, filler, L, device, force_routing=force_routing)
                    arm_res["single_niah"][str(L)] = r
                    print(
                        f"  S-NIAH @{L:5d}: {r['hits']}/{r['total']} "
                        f"(kv={100*r['avg_global_kv']:4.1f}%, tot={100*r['avg_total_cache_frac']:4.1f}%)",
                        flush=True,
                    )
                for L in ruler_lengths:
                    mk = eval_multi_key_niah(student, tok, filler, L, device, force_routing=force_routing)
                    vt = eval_variable_tracking(student, tok, filler, L, device, force_routing=force_routing)
                    arm_res["mk_niah"][str(L)] = mk
                    arm_res["var_track"][str(L)] = vt
                    print(
                        f"  RULER  @{L:5d}: MK-NIAH={mk['hits']}/{mk['total']} (kv={100*mk['avg_global_kv']:4.1f}%, tot={100*mk['avg_total_cache_frac']:4.1f}%) | "
                        f"VT={vt['hits']}/{vt['total']} (kv={100*vt['avg_global_kv']:4.1f}%, tot={100*vt['avg_total_cache_frac']:4.1f}%)",
                        flush=True,
                    )
            arm_res["elapsed_secs"] = round(time.perf_counter() - t0, 1)
            report["arms"][arm_name] = arm_res
    finally:
        for blk, base_thr in zip(student.layers, base_thresholds):
            if base_thr is not None:
                blk.mixer.router_threshold.data.copy_(base_thr)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Long-context streaming NIAH + RULER-style eval for Block-Exit Ark-GDN")
    p.add_argument("--adapter-dir", required=True, help="Exported side-adapter directory (adapter_config.json + safetensors)")
    p.add_argument("--model", default=None, help="Optional HF base model override (defaults to adapter_config.json base_model_id)")
    p.add_argument("--niah-lengths", nargs="+", type=int, default=[2000, 4000, 8000, 16000, 32000])
    p.add_argument("--ruler-lengths", nargs="+", type=int, default=[4000, 8000, 16000])
    p.add_argument("--threshold-scales", nargs="+", type=float, default=[1.0, 0.85])
    p.add_argument("--include-teacher", action="store_true", help="Also run all_kv exact teacher baseline")
    p.add_argument("--haystack-glob", nargs="+", default=["src/ark_gdn/*.py"], help="Local text/code files for haystack filler")
    p.add_argument("--fineweb-haystack", action="store_true", help="Use FineWeb-Edu prose instead of local code glob")
    p.add_argument("--load-in-4bit", action="store_true", help="Load frozen backbone in 4-bit NF4 (bitsandbytes) for 8B-14B+ eval on 24 GB GPUs")
    p.add_argument("--moe-int4", action="store_true", help="Quantize frozen 3D MoE experts to symmetric INT4 (gs=32) while keeping attention/lm_head in BF16")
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
        help="With --moe-int4 on Qwen4Exp PLE models, quantize CPU-resident PLE n-gram tables to per-row INT8",
    )
    p.add_argument("--peft-lora", default=None, help="Optional PEFT LoRA repo or local dir (defaults to adapter_config.json peft_lora if present)")
    p.add_argument("--no-peft-lora", action="store_true", help="Ignore adapter_config.json peft_lora and evaluate on the unmodified base model")
    p.add_argument("--out", default=None, help="Optional JSON output path")
    args = p.parse_args()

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

    ad_dir = Path(args.adapter_dir)
    ad_cfg = json.loads((ad_dir / "adapter_config.json").read_text())
    model_id = args.model or ad_cfg["base_model_id"]
    if args.no_peft_lora and args.peft_lora is not None:
        raise ValueError("Pass either --peft-lora or --no-peft-lora, not both")
    if args.peft_lora is not None and not args.peft_lora.strip():
        raise ValueError("--peft-lora cannot be blank; pass --no-peft-lora to disable the recorded LoRA")
    override_lora = args.peft_lora.strip() if args.peft_lora is not None else None
    using_recorded_lora = (not args.no_peft_lora) and (override_lora is None) and bool(ad_cfg.get("peft_lora"))
    raw_lora = None if args.no_peft_lora else (override_lora if override_lora is not None else ad_cfg.get("peft_lora"))
    peft_lora: str | None = None
    peft_lora_sha256: str | None = None
    peft_lora_revision: str | None = None
    if raw_lora:
        pinned_rev = ad_cfg.get("peft_lora_revision") if using_recorded_lora else None
        lora_id = resolve_peft_lora_identity(raw_lora, revision=pinned_rev)
        if using_recorded_lora and ad_cfg.get("peft_lora_sha256") and lora_id["sha256"] != ad_cfg["peft_lora_sha256"]:
            raise ValueError(
                f"Recorded peft_lora_sha256 mismatch for {raw_lora!r}: adapter_config.json has "
                f"{ad_cfg['peft_lora_sha256']!r}, resolved files have {lora_id['sha256']!r}"
            )
        peft_lora = lora_id["source"]
        peft_lora_sha256 = lora_id["sha256"]
        peft_lora_revision = lora_id["revision"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    q_tag = "4-bit NF4 " if args.load_in_4bit else ("MoE INT4-gs32 " if args.moe_int4 else "")
    lora_tag = f" + LoRA {peft_lora}" if peft_lora else ""
    print(f"Loading {model_id}{lora_tag} + side-adapter {ad_dir} ({q_tag}{dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    teacher = _load_hf_teacher(
        model_id,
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
    if not args.load_in_4bit and not args.moe_int4 and not hasattr(teacher, "hf_device_map"):
        teacher.to(device)
    conv_kw = _build_eval_conv_kwargs(ad_cfg)
    student = convert_hf_to_block_exit_adapter(teacher, **conv_kw)
    del teacher
    orig_moe_routers = [(p, p.detach().clone()) for _, p in find_bf16_moe_router_params(student)]
    load_side_adapter(student, ad_dir)
    student.eval()

    if args.fineweb_haystack:
        it = iter_hf_tokens(tok, "HuggingFaceFW/fineweb-edu", "sample-10BT")
        filler = [next(it) for _ in range(max(args.niah_lengths + args.ruler_lengths) + 2048)]
        it.close()
    else:
        paths = []
        for pat in args.haystack_glob:
            paths.extend(sorted(glob.glob(pat, recursive=True)))
        txt = "\n\n".join(Path(fp).read_text(errors="ignore") for fp in paths if Path(fp).is_file())
        filler = tok.encode(txt, add_special_tokens=False)

    report = evaluate_student(
        student,
        tok,
        filler,
        device,
        niah_lengths=args.niah_lengths,
        ruler_lengths=args.ruler_lengths,
        threshold_scales=args.threshold_scales,
        include_teacher=args.include_teacher,
        model_id=model_id,
        adapter_dir=str(ad_dir),
        haystack="fineweb-edu" if args.fineweb_haystack else args.haystack_glob,
        peft_lora=peft_lora,
        peft_lora_sha256=peft_lora_sha256,
        peft_lora_revision=peft_lora_revision,
        orig_moe_routers=orig_moe_routers,
    )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved long-context report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
