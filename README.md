# ark-gdn

Research codebase for **Ark v2 (Ark-GDN)**, extending Attention Routing Kernels ([arXiv:2612.06276](https://arxiv.org/abs/2612.06276)) from scalar linear attention to Gated DeltaNet (GDN), RoPE-compatible exponential routing, dynamically paged KV allocation, and 3-stage post-training distillation of pretrained Hugging Face models for M3TiS.

## Core design

Ark v1 routes each `(layer, kv_head, token)` entry either to a packed exponential KV cache or to a positive linear-attention state (`1 + elu`). Because linear weights are strictly positive, both branches share one scalar partition function `Z = Z_exp + Z_lin` and one probability simplex for KL router distillation.

Gated DeltaNet uses a signed Householder overwrite step `S_t = exp(g_t) S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T`. It has no positive scalar partition function `Z_gdn` and no simplex distribution `P_gdn`. This repository adapts Ark to GDN with five changes:

1. **Continuous GDN with routed KV overflow (`gdn_exclusive_mask=False` default).** Hard-masking `beta_eff = beta * (1 - keep_mask)` preserves exact decay (`5.96e-8` max FP32 error) and remains selectable via `gdn_exclusive_mask=True` (`ark_gdn_excl` in the bakeoff). Keeping GDN continuous across all tokens while routing ~10 to 20% of tokens to packed RoPE KV avoids an extra unmasked GDN pass in the router loss (the `n = 3` 3.1M smoke comparison is high-variance; see below).
2. **Symmetric branch normalization and length-invariant log-mean-exp gating.** Both branches pass through per-head `RMSNorm` (`exp_branch_norm`, `gdn_branch_norm`) when `use_output_norm=True` so neither dominates by scale. The merge gate compares `lse_excess = lse_exp - log(max(|R(t)|, 1))` against a learned query-conditioned threshold `s_gdn`. `lse_excess` equals `0.0` under null attention at any context length and rises when a retained key matches the query.
3. **GDN-residual-weighted spike-aware KL router loss.** On `|Q|` sampled queries per sequence, the router minimizes `gdn_weight * KL(P_exp || r_tilde P_exp + (1 - r_tilde) P_bg)` where `P_bg = softmax(0.25 * logits)` shares the positional geometry (RoPE or FoX) of `P_exp`, and `gdn_weight` is the mean-normalized detached GDN output error.
4. **Portable Ampere/Ada/Hopper kernels and true paged KV.** All prefill and decode kernels run on `sm_80`, `sm_86` (RTX 3090), `sm_89` (L4), and `sm_90` (H100). `PagedArkCache` allocates fixed-size KV blocks lazily per `(batch, kv_head)` instead of preallocating 100% of `max_seq_len` like `StaticArkCache`.
5. **RoPE preservation for Path B distillation.** Dropping the positive linear simplex keeps standard unscaled RoPE on the exponential branch, so `convert_hf_causal_lm` initializes directly from pretrained HF Llama, Qwen2, and Qwen3 weights (FP32 master weights under BF16 autocast, rejecting unsupported `rope_scaling` types). On `Qwen/Qwen3-0.6B` (`T = 1024`, `force_routing="all_kv"`), step-0 parity is `0.00138` max / `6e-6` mean / `100.0%` argmax in FP32, and `0.0449` mean / `0.00116 to 0.00124` KL / `97.7%` argmax under BF16 autocast (~1.6x the teacher's own FP32-vs-BF16 noise floor of `0.0398` mean / `0.00075` KL / `97.5 to 98.0%` argmax).

## Repository layout

| Path | Role |
| --- | --- |
| `src/ark_gdn/config.py` | `ArkGDNConfig` presets (`tiny`, `150m`, `400m`) and mixer switcher (`ark_gdn`, `ark_v1`, `gdn_hybrid`, `gdn_only`, `full_attn`). |
| `src/ark_gdn/routing.py` | Causal write-time router, logit thresholding, `RouterStats`, and `AdaptiveBudgetController` (Ark Eq. 9). |
| `src/ark_gdn/packed_attn.py` | Portable Triton packed causal attention with exact forward and backward gradients w.r.t. both `dO` and `dLSE` (RoPE and FoX). |
| `src/ark_gdn/gdn_branch.py` | GQA shared-state GDN via `fla` (`H_kv` states stored at inference) plus log-space `1 + elu` Ark v1 baseline. |
| `src/ark_gdn/cache.py` | Dynamic `PagedLayerKV` and `PagedArkCache` with Triton paged decode kernel and `ShortConv` ring buffers. |
| `src/ark_gdn/aux_loss.py` | `O(|Q| T)` Ark-GDN residual-KL loss, Ark v1 KL loss, and STE pooled budget penalty. |
| `src/ark_gdn/layer.py` | Unified `ArkGDNLayer` block, `CausalShortConv1d`, RoPE, and SwiGLU MLP. |
| `src/ark_gdn/model.py` | `ArkGDNForCausalLM` with prefill/decode caching, `generate()`, and parameter weight-decay policies. |
| `src/ark_gdn/distill.py` | Path B converter (`convert_hf_causal_lm`), memory-chunked logit KL/CE, 3-stage MOHAWK/RAD distillation, and M3TiS v2 safetensors export. |
| `scripts/bench_multikey.py` | Path A leak-free vectorized multi-key associative recall bakeoff with multi-seed summary, exact no-binding floor, and branch interventions. |
| `scripts/train_lm.py` | Path A FineWeb-Edu streaming LM trainer for Colab A100/H100 and local RTX 3090 with resume and checkpoint rotation. |
| `scripts/distill_hf.py` | Path B CLI to convert HF Llama, Qwen2, or Qwen3 models into Ark-GDN and export for M3TiS. |
| `scripts/bench_cache_vram.py` | Benchmarks `PagedArkCache` allocated VRAM and eager decode latency vs fair GQA dense SDPA. |
| `notebooks/01_path_a_ark_gdn_colab.ipynb` | Colab notebook for Path A bakeoff, VRAM benchmark, and 150M/400M LM training. |
| `notebooks/02_path_b_distill_qwen_colab.ipynb` | Colab notebook for Path B 3-stage distillation of pretrained Qwen3 models. |

## Install and verify

On a CUDA machine (Python 3.10+, PyTorch 2.5+, Triton 3.0+, `flash-linear-attention` 0.5 to 0.6):

```bash
pip install -e ".[dev]"
pytest -v
```

The 25-test suite verifies Triton packed causal attention forward and backward parity (including `dLSE`, FoX decay, and multi-K-tile interior fast paths with over 600 retained keys), prefill-to-decode parity across all mixer modes and both `gdn_exclusive_mask` settings (including Ark v1's 64-token chunk boundary at 150 tokens), `beta = 0` GDN decay exactness, router vs backbone gradient isolation, `PagedArkCache` parity and VRAM compression, `chunked_logit_kl` forward/backward parity, scaled-RoPE rejection, and BF16-teacher to FP32-master-weight 3-stage distillation on HF `Qwen3ForCausalLM`.

## Measured RTX 3090 results

### PagedArkCache real VRAM vs fair GQA dense KV

Measured on one NVIDIA RTX 3090 (`sm_86`, BF16 KV, FP32 GDN state, `B = 4`, `L = 28`, `20Q / 4KV`, `D = 128`, heterogeneous per-head retention averaging `10%`). Reproducible with `python scripts/bench_cache_vram.py`.

| Context | Ark-GDN allocated (MiB) | Dense GQA KV (MiB) | VRAM gain | Ark eager ms/L | Dense GQA SDPA ms/L | Attn gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 84.03 | 448.00 | 5.33x | 0.157 | 0.032 | 0.20x |
| 8,192 | 252.11 | 1,792.00 | 7.11x | 0.155 | 0.092 | 0.59x |
| 16,384 | 476.22 | 3,584.00 | 7.53x | 0.153 | 0.166 | 1.08x |
| 32,768 | 924.44 | 7,168.00 | 7.75x | 0.245 | 0.318 | 1.30x |
| 65,536 | 1,820.88 | 14,336.00 | 7.87x | 0.424 | 0.622 | 1.47x |

At 64K context and `B = 4`, `PagedArkCache` saves `12.5 GiB` of real VRAM compared to dense GQA KV. Decode latency above is eager PyTorch/Triton without split-K or CUDA Graphs.

### Path A 3-seed leak-free multi-key recall bakeoff (`tiny` 3.1M, 800 steps)

One 3-seed sample (`42, 43, 44`) on RTX 3090 with answer tokens hidden behind a fixed placeholder token in `input_ids` so earlier queries cannot eliminate values for later queries (`T = 128` train with 8 distinct pairs, exact no-binding floor `12.5%`; `T = 256` OOD with 12 distinct pairs, exact floor `8.3%`; `batch = 64`, `lr = 1.5e-3`, `kv_budget = 18%`). Re-run with `python scripts/bench_multikey.py --steps 800 --seeds 42 43 44` (outcomes vary run to run even at a fixed seed due to non-deterministic GPU reductions and grokking variance at 800 steps).

| Arm | Pos | Params | ID Acc per seed (floor 12.5%) | Mean ID | OOD Acc per seed (floor 8.3%) | Mean OOD | KV kept | Needle KV | Noise KV | All-Rec (mean) | All-KV (mean) | Mean time |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ark_gdn` | RoPE | 3.18M | 100.0 / 99.3 / 13.1% | 70.8% | 99.5 / 97.0 / 8.8% | 68.4% | 21.4% | 49.2% | 20.2% | 65.3% | 12.4% | 39.9s |
| `ark_gdn_excl` | RoPE | 3.18M | 18.5 / 99.5 / 12.6% | 43.5% | 14.2 / 96.2 / 8.2% | 39.6% | 22.0% | 37.6% | 23.0% | 39.1% | 11.2% | 41.6s |
| `ark_v1` | FoX | 3.16M | 12.3 / 7.7 / 7.3% | 9.1% | 8.3 / 5.9 / 6.5% | 6.9% | 20.9% | 52.2% | 17.2% | 3.5% | 9.1% | 57.3s |
| `gdn_hybrid` (1:4) | RoPE/GDN | 3.11M | 13.5 / 3.2 / 99.9% | 38.9% | 11.4 / 3.3 / 98.8% | 37.8% | 25.0% | n/a | n/a | n/a | n/a | 24.0s |
| `gdn_only` | GDN | 3.11M | 99.9 / 7.6 / 73.5% | 60.3% | 98.6 / 6.6 / 57.1% | 54.1% | 0.0% | n/a | n/a | n/a | n/a | 25.6s |
| `full_attn` | RoPE | 3.10M | 12.3 / 12.7 / 12.7% | 12.6% | 8.4 / 8.1 / 8.1% | 8.2% | 100.0% | n/a | n/a | n/a | n/a | 18.0s |

Measured observations and limits of this 3.1M smoke run:

- **High run-to-run and seed variance at 800 steps:** every GDN-bearing arm shows binary grokking (`~100%` or floor) and can flip across re-runs even at the same seed, so per-arm means at `n = 3` are noisy and do not rank `ark_gdn`, `ark_gdn_excl`, `gdn_hybrid`, and `gdn_only`. Across repeated 3-seed runs, `ark_v1` and `full_attn` consistently stay at or below the floor at 800 steps.
- **GDN carries most of the 8-pair recall:** whenever `ark_gdn` snaps to `~99 to 100%` ID, forcing `all_recurrent` already retains `91.9% to 99.7%`, while `all_kv` stays near the `12.5%` floor (`12.1% to 12.6%`). Needle-vs-noise KV ratios vary widely across seeds and runs and do not establish selective KV recall on this 8-pair task.
- **Throughput:** `ark_gdn` trains `~1.3x to 1.4x` faster than `ark_v1` on Ampere `sm_86` (`39.9s` vs `57.3s` uncontended above; `39.5s` vs `51.6s` under GPU contention).
- **Open hypothesis for Colab scale:** 8 pairs fit inside GDN's `32 x 32` per-head state (`tiny` `head_dim = 32`) without saturating it. Testing whether routed exponential KV separates `ark_gdn` from `gdn_only` once associative load exceeds GDN state capacity (larger pair counts and 150M/400M FineWeb-Edu + RULER) is the next step on Colab.

## Colab workflow (Path A to Path B)

1. Open `notebooks/01_path_a_ark_gdn_colab.ipynb` on a Colab A100/H100 runtime to run the 3-seed multi-key bakeoff, VRAM benchmark, and 150M/400M FineWeb-Edu training (`B = 4 x grad-accum = 16` uses `~28 GiB` allocated / `~33 GiB` reserved with Qwen's 151K vocab, fitting a 40 GB A100).
2. Open `notebooks/02_path_b_distill_qwen_colab.ipynb` to run 3-stage distillation on `Qwen/Qwen3-0.6B` (default `--batch-size 1` peaks at `12.53 GiB` allocated / `12.95 GiB` reserved; `--batch-size 2` requires `~19 to 20 GiB` free VRAM on a dedicated 24 GB GPU; `--batch-size 4` fits a 40 GB A100) or `Qwen/Qwen3-1.7B` and export `config.json` + `model.safetensors` (`m3tis_export_version: 2`) for M3TiS.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
